"""
entrenar.py — entrena un modelo de modelos.CONFIGS sobre CIFAR-100, con KD opcional.

Uso:
    uv run python entrenar.py resnet56 --epocas 200                       # baseline
    uv run python entrenar.py resnet20 --epocas 200 --teacher baseline_resnet56.pth  # con KD

Guarda en salidas/ (o en --salidas): <nombre>.pth (state_dict + cfg), <nombre>.onnx (entrada
[1,3,32,32]) del mejor checkpoint en val, y <nombre>.log.json con la historia de val.
--tail-epocas agrega épocas a LR constante después de OneCycleLR.

Receta por defecto: SGD (momentum 0.9, nesterov), lr 0.1 con cosine, weight decay 5e-4,
batch 128, crop+flip, AMP. Con --teacher: pérdida de Hinton,
alpha·T²·KL(softmax(t/T) || softmax(s/T)) + (1−alpha)·CE.
Optimizadores opcionales: AdamW y MuonConv + AdamW.
Registra CE/accuracy de train y val, y de un subconjunto fijo de train sin augment.
Opcionales: padding reflect, Cutout, dropout y recalibración BN post-entrenamiento.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from datos import augment, batches, cargar_splits, normalizar
from modelos import CONFIGS, construir, exportar_onnx

SALIDAS = Path(__file__).resolve().parent / "salidas"  # default de --salidas


@torch.no_grad()
def metricas(modelo, x, y, bs=1000):
    """Accuracy y CE de evaluación; conserva AMP del evaluador original."""
    modelo.eval()
    stats = torch.zeros(2, device=x.device, dtype=torch.float32)
    for xb, yb in batches(x, y, bs, shuffle=False):
        with torch.autocast("cuda", dtype=torch.float16, enabled=xb.is_cuda):
            logits = modelo(xb)
        stats[0].add_((logits.argmax(1) == yb).sum())
        stats[1].add_(F.cross_entropy(logits.float(), yb, reduction="sum"))
    ok, ce = stats.cpu().tolist()
    return ok / len(x), ce / len(x)


def evaluar(modelo, x, y, bs=1000):
    return metricas(modelo, x, y, bs)[0]


@torch.no_grad()
def recalibrar_bn(modelo, x, bs=100):
    """Reestima estadísticas BN con train sin augment, sin dropout ni gradientes.

    Conserva parámetros, momentum y modos originales; modifica sólo buffers BN.
    Usa medias acumulativas de batches (FP32).
    """
    bns = [m for m in modelo.modules()
           if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.track_running_stats]
    if not bns:
        return
    modos = [(m, m.training) for m in modelo.modules()]
    momentos = [(m, m.momentum) for m in bns]
    try:
        modelo.eval()
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        for xb in x.split(bs):
            modelo(xb.contiguous(memory_format=torch.channels_last))
    finally:
        for m, momentum in momentos:
            m.momentum = momentum
        for m, modo in modos:
            m.training = modo


class MuonConv(torch.optim.Optimizer):
    """Muon local, single-device: aplana Conv2d como [Cout, Cin/grupos*k*k].
    Newton-Schulz en FP32, LR ajustado para aproximar RMS de AdamW.
    No es una copia bit a bit de torch.optim.Muon (que usa BF16 y matrices 2D).
    """
    def __init__(self, params, lr, weight_decay, momentum=0.95, ns_steps=5):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay,
                                     momentum=momentum, ns_steps=ns_steps))
        for group in self.param_groups:
            if any(p.ndim not in (2, 4) for p in group["params"]):
                raise ValueError("MuonConv acepta solo matrices y kernels Conv2d")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                beta = group["momentum"]
                buf.lerp_(g, 1 - beta)
                x = g.lerp(buf, beta).reshape(p.shape[0], -1)
                rows, cols = x.shape
                transposed = rows > cols
                if transposed:
                    x = x.T
                x = x / x.norm().clamp_min(1e-7)
                for _ in range(group["ns_steps"]):
                    a = x @ x.T
                    b = torch.addmm(a, a, a, beta=-4.7750, alpha=2.0315)
                    x = torch.addmm(x, b, x, beta=3.4445)
                if transposed:
                    x = x.T
                lr = group["lr"]
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(x.reshape_as(p), alpha=-lr * 0.2 * math.sqrt(max(rows, cols)))
        return loss



class HybridOptimizer(torch.optim.Optimizer):
    """Una operacion AMP atomica (respecto a overflow), dos optimizadores reales.

    Comparte los grupos con SGD/AdamW/Muon subyacentes; el scheduler modifica
    esos mismos grupos. No serializa estados: cada run empieza de cero.
    """
    def __init__(self, optimizers):
        self.optimizers = optimizers
        groups = [g for opt in optimizers for g in opt.param_groups]
        super().__init__(groups, {})
        self.param_groups = groups

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("HybridOptimizer no usa closures")
        for opt in self.optimizers:
            opt.step()


def crear_optimizador(modelo, args):
    if args.optimizer == "sgd":
        return torch.optim.SGD(modelo.parameters(), lr=args.lr, momentum=0.9,
                               nesterov=True, weight_decay=args.wd)

    # AdamW: aplicar decay sólo a matrices/kernels, no a bias ni BatchNorm.
    # Muon: convoluciones internas densas (no stem, clasificador ni depthwise).
    muon_ids = set()
    if args.optimizer == "muon":
        for m in modelo.modules():
            if isinstance(m, nn.Conv2d) and m is not modelo.features[0][0] and m.groups == 1:
                muon_ids.add(id(m.weight))
    params = [p for p in modelo.parameters() if p.requires_grad]
    muon = [p for p in params if id(p) in muon_ids]
    resto = [p for p in params if id(p) not in muon_ids]
    lr_adam = args.adam_lr if args.optimizer == "muon" else args.lr
    wd_adam = args.adam_wd if args.optimizer == "muon" else args.wd
    grupos = [dict(params=[p for p in resto if p.ndim > 1], weight_decay=wd_adam),
              dict(params=[p for p in resto if p.ndim <= 1], weight_decay=0.0)]
    grupos = [g for g in grupos if g["params"]]
    adam = torch.optim.AdamW(grupos, lr=lr_adam)
    if args.optimizer == "muon":
        if not muon:
            raise ValueError("Muon requiere convoluciones internas densas")
        return HybridOptimizer([MuonConv(muon, args.lr, args.wd), adam])
    return adam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modelo", choices=sorted(CONFIGS))
    ap.add_argument("--epocas", type=int, default=200)
    ap.add_argument("--optimizer", choices=("sgd", "adamw", "muon"), default="sgd")
    ap.add_argument("--lr", type=float, default=None,
                    help="LR pico: default SGD 0.1; AdamW/Muon 0.001")
    ap.add_argument("--adam-lr", type=float, default=0.001,
                    help="LR pico del AdamW auxiliar de Muon")
    ap.add_argument("--adam-wd", type=float, default=0.01,
                    help="weight decay del AdamW auxiliar de Muon")
    ap.add_argument("--train-eval-n", type=int, default=5000,
                    help="subconjunto fijo train sin augment para diagnóstico (0 desactiva)")
    ap.add_argument("--final-div-factor", type=float, default=1000,
                    help="divisor del LR inicial para obtener el LR mínimo de OneCycle")
    ap.add_argument("--tail-epocas", type=int, default=0,
                    help="épocas adicionales a LR mínimo constante después de OneCycle")
    ap.add_argument("--wd", type=float, default=None,
                    help="default SGD 5e-4; AdamW/Muon 0.01")
    ap.add_argument("--pad-mode", choices=("constant", "reflect"), default="constant")
    ap.add_argument("--cutout-size", type=int, default=0,
                    help="lado del cuadrado Cutout; 0 desactiva")
    ap.add_argument("--cutout-p", type=float, default=0.5,
                    help="probabilidad Cutout por imagen")
    ap.add_argument("--dropout", type=float, default=None,
                    help="override del dropout de cfg; 0 desactiva")
    ap.add_argument("--recalibrate-bn", action="store_true",
                    help="recalibra BN del mejor checkpoint con 5000 imágenes de train; conserva sólo si mejora val")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--teacher", type=Path, default=None)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nombre", default=None, help="nombre de salida (default: el del modelo)")
    ap.add_argument("--salidas", type=Path, default=SALIDAS, help="carpeta de salida")
    args = ap.parse_args()
    if args.lr is None:
        args.lr = 0.1 if args.optimizer == "sgd" else 0.001
    if args.wd is None:
        args.wd = 5e-4 if args.optimizer == "sgd" else 0.01
    if args.epocas < 1 or args.bs < 1 or args.train_eval_n < 0:
        ap.error("epocas y bs deben ser positivos; train-eval-n debe ser >= 0")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.adam_lr)):
        ap.error("LR debe ser positivo y finito")
    if not all(math.isfinite(x) and x >= 0 for x in (args.wd, args.adam_wd)):
        ap.error("weight decay debe ser no negativo y finito")
    if not 0 < args.final_div_factor < float("inf"):
        ap.error("--final-div-factor debe ser positivo y finito")
    if args.tail_epocas < 0:
        ap.error("--tail-epocas debe ser >= 0")

    if not 0 <= args.cutout_size <= 32 or not 0 <= args.cutout_p <= 1:
        ap.error("Cutout requiere tamaño en [0, 32] y probabilidad en [0, 1]")
    if args.dropout is not None and not 0 <= args.dropout < 1:
        ap.error("--dropout debe estar en [0, 1)")

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.salidas.mkdir(parents=True, exist_ok=True)
    nombre = args.nombre or args.modelo

    d = cargar_splits()
    xtr, ytr = normalizar(d["train"][0].to(dev)), d["train"][1].to(dev)
    xva, yva = normalizar(d["val"][0].to(dev)), d["val"][1].to(dev)

    # RNG independiente para no alterar inicialización, orden ni augmentación.
    if args.train_eval_n:
        idx = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(args.seed))[:args.train_eval_n].to(dev)
        xtr_eval, ytr_eval = xtr[idx], ytr[idx]

    cfg = dict(CONFIGS[args.modelo])
    if args.dropout is not None:
        cfg["dropout"] = args.dropout
    modelo = construir(cfg).to(dev).to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in modelo.parameters())
    print(f"[{nombre}] parámetros: {n_params:,}")

    teacher = None
    if args.teacher:
        ck = torch.load(args.teacher, map_location=dev)
        teacher = construir(ck["cfg"]).to(dev).to(memory_format=torch.channels_last)
        teacher.load_state_dict(ck["state_dict"])
        teacher.eval()
        print(f"[{nombre}] KD desde {args.teacher.name} (val {evaluar(teacher, xva, yva):.4f})")

    opt = crear_optimizador(modelo, args)
    print(f"[{nombre}] optimizer: {args.optimizer}, lr pico: {args.lr:g}, wd: {args.wd:g}")
    pasos = args.epocas * ((len(xtr) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=pasos,
                                                pct_start=0.05, anneal_strategy="cos",
                                                div_factor=10, final_div_factor=args.final_div_factor,
                                                cycle_momentum=args.optimizer == "sgd")
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    hist, mejor, t0 = [], -1.0, time.time()
    mejor_epoca, mejor_estado = None, None
    total_epocas = args.epocas + args.tail_epocas
    for ep in range(1, total_epocas + 1):
        modelo.train()
        if ep == args.epocas + 1:
            # OneCycle termina: mantener el LR mínimo de cada grupo y el estado del optimizador.
            for group in opt.param_groups:
                group["lr"] = group["min_lr"]
        stats = torch.zeros(3, device=dev, dtype=torch.float32)
        n_vistos = 0
        for xb, yb in batches(xtr, ytr, args.bs, shuffle=True):
            xb = augment(xb, pad_mode=args.pad_mode, cutout_size=args.cutout_size,
                         cutout_p=args.cutout_p).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                s = modelo(xb)
                ce = F.cross_entropy(s, yb)
                loss = ce
                if teacher is not None:
                    with torch.no_grad():
                        t = teacher(xb)
                    kd = F.kl_div(F.log_softmax(s.float() / args.T, 1), F.softmax(t.float() / args.T, 1),
                                  reduction="batchmean") * args.T ** 2
                    loss = args.alpha * kd + (1 - args.alpha) * loss
            with torch.no_grad():
                stats[0].add_(ce.detach().float() * len(yb))
                stats[1].add_((s.detach().argmax(1) == yb).sum())
                stats[2].add_(loss.detach().float() * len(yb))
            n_vistos += len(yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            lrs = [g["lr"] for g in opt.param_groups]  # último batch, antes de sched.step()
            lr = lrs[0]
            scaler.step(opt)
            scaler.update()
            if ep <= args.epocas:
                sched.step()
        if ep % 5 == 0 or ep in (args.epocas, total_epocas):
            train_ce, train_ok, train_loss = (stats / n_vistos).cpu().tolist()
            acc, val_loss = metricas(modelo, xva, yva)
            row = {"epoca": ep, "val": acc, "lr": lr,
                   "lrs": lrs, "train_acc": train_ok, "train_ce": train_ce,
                   "train_loss": train_loss, "val_loss": val_loss}
            extra = ""
            if args.train_eval_n:
                train_eval_acc, train_eval_loss = metricas(modelo, xtr_eval, ytr_eval)
                row.update(train_eval_acc=train_eval_acc, train_eval_loss=train_eval_loss)
                extra = f"  train_eval {train_eval_acc:.4f}"
            if acc > mejor:
                mejor, mejor_epoca = acc, ep
                mejor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
            row["seg"] = round(time.time() - t0)
            hist.append(row)
            print(f"[{nombre}] ep {ep:3d}  val {acc:.4f}  best {mejor:.4f}  lr {lr:.3g}  "
                  f"train {train_ok:.4f}  CE {train_ce:.4f}  val_CE {val_loss:.4f}{extra}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    modelo.load_state_dict(mejor_estado)
    modelo = modelo.float().to(memory_format=torch.contiguous_format)
    val_exportada = mejor
    bn_recalibration = None
    if args.recalibrate_bn:
        # RNG independiente; exclusivamente train, sin augment ni gradientes.
        idx_bn = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(args.seed))[:5000].to(dev)
        antes, loss_antes = metricas(modelo, xva, yva)
        recalibrar_bn(modelo, xtr[idx_bn])
        despues, loss_despues = metricas(modelo, xva, yva)
        aceptada = despues > antes
        if not aceptada:
            modelo.load_state_dict(mejor_estado)
        val_exportada = despues if aceptada else antes
        bn_recalibration = {"n": len(idx_bn), "val_antes": antes, "val_despues": despues,
                            "loss_antes": loss_antes, "loss_despues": loss_despues,
                            "aceptada": aceptada}
        print(f"[{nombre}] BN recalibration: val {antes:.4f} -> {despues:.4f}; "
              f"{'aceptada' if aceptada else 'descartada'}", flush=True)
    regularizacion = {"pad_mode": args.pad_mode, "cutout_size": args.cutout_size,
                      "cutout_p": args.cutout_p, "dropout": cfg.get("dropout"),
                      "recalibrate_bn": args.recalibrate_bn, "bn_recalibration": bn_recalibration}
    torch.save({"cfg": cfg, "state_dict": modelo.state_dict(), "regularizacion": regularizacion},
               args.salidas / f"{nombre}.pth")
    exportar_onnx(modelo, args.salidas / f"{nombre}.onnx")
    (args.salidas / f"{nombre}.log.json").write_text(json.dumps(
        {"modelo": args.modelo, "args": {k: str(v) for k, v in vars(args).items()},
         "parametros": n_params, "val_final": hist[-1]["val"],
         "val_mejor": mejor, "mejor_epoca": mejor_epoca, "val_exportada": val_exportada,
         "dropout": cfg.get("dropout"), "bn_recalibration": bn_recalibration, "historia": hist}, indent=2))
    print(f"[{nombre}] listo: val mejor {mejor:.4f} (ep {mejor_epoca}), "
          f"val final {hist[-1]['val']:.4f}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
