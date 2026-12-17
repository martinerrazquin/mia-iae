"""
entrenar.py — entrena un modelo de modelos.CONFIGS sobre CIFAR-100, con KD opcional.

Uso:
    uv run python entrenar.py config.json

La configuración es un objeto JSON plano. Ver config_ejemplo.json.
Guarda al finalizar <nombre>.pth, <nombre>.onnx y <nombre>.log.json.
El lanzador de Colab archiva una copia exacta del JSON de entrada.
Las rutas relativas de teacher, init_from y salidas se resuelven respecto al JSON de entrada.
init_from permite inicializar pesos y buffers desde un .pth propio, sin restaurar
el optimizador ni el scheduler; null entrena desde cero.
El mejor checkpoint en val se conserva en RAM hasta finalizar el entrenamiento.

Receta por defecto: SGD (momentum 0.9, nesterov), OneCycleLR, LR pico 0.1,
weight decay 5e-4, batch 128, crop+flip, AMP. KD, AdamW, MuonConv,
Cutout, padding reflect, dropout y recalibración BN opcionales.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from datos import augment, batches, cargar_splits, normalizar
from modelos import CONFIGS, construir, exportar_onnx

SALIDAS = Path(__file__).resolve().parent / "salidas"  # default de salidas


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


@dataclass
class ConfigEntrenamiento:
    modelo: str
    cfg: dict | None = None
    epocas: int = 200
    optimizer: str = "sgd"
    lr: float | None = None
    adam_lr: float = 0.001
    adam_wd: float = 0.01
    train_eval_n: int = 5000
    final_div_factor: float = 1000
    tail_epocas: int = 0
    wd: float | None = None
    pad_mode: str = "constant"
    cutout_size: int = 0
    cutout_p: float = 0.5
    dropout: float | None = None
    recalibrate_bn: bool = False
    bs: int = 128
    teacher: Path | None = None
    init_from: Path | None = None
    alpha: float = 0.9
    T: float = 4.0
    seed: int = 0
    nombre: str | None = None
    salidas: Path = SALIDAS


def cargar_config(ruta: Path) -> ConfigEntrenamiento:
    """Carga y valida JSON; resuelve defaults y rutas antes de entrenar."""
    ruta = ruta.resolve()
    raw = json.loads(ruta.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("La configuración debe ser un objeto JSON")
    desconocidos = raw.keys() - ConfigEntrenamiento.__dataclass_fields__.keys()
    if desconocidos:
        raise ValueError(f"Campos desconocidos: {', '.join(sorted(desconocidos))}")
    if "modelo" not in raw:
        raise ValueError("Falta el campo modelo")
    args = ConfigEntrenamiento(**raw)

    for k in ("epocas", "bs", "train_eval_n", "tail_epocas", "cutout_size", "seed"):
        if type(getattr(args, k)) is not int:
            raise ValueError(f"{k} debe ser un entero")
    for k in ("lr", "wd", "dropout", "adam_lr", "adam_wd", "final_div_factor", "cutout_p", "alpha", "T"):
        v = getattr(args, k)
        if v is None and k in ("lr", "wd", "dropout"):
            continue
        if type(v) not in (int, float) or not math.isfinite(v):
            raise ValueError(f"{k} debe ser un número finito")
    if type(args.recalibrate_bn) is not bool:
        raise ValueError("recalibrate_bn debe ser true o false")
    if not isinstance(args.modelo, str) or not args.modelo or (args.cfg is None and args.modelo not in CONFIGS):
        raise ValueError(f"Modelo desconocido: {args.modelo!r}")
    if args.cfg is not None and not isinstance(args.cfg, dict):
        raise ValueError("cfg debe ser un objeto JSON o null")
    if args.optimizer not in ("sgd", "adamw", "muon"):
        raise ValueError("optimizer debe ser sgd, adamw o muon")
    if args.pad_mode not in ("constant", "reflect"):
        raise ValueError("pad_mode debe ser constant o reflect")

    if args.lr is None:
        args.lr = 0.1 if args.optimizer == "sgd" else 0.001
    if args.wd is None:
        args.wd = 5e-4 if args.optimizer == "sgd" else 0.01
    if args.epocas < 1 or args.bs < 1 or args.train_eval_n < 0:
        raise ValueError("epocas y bs deben ser positivos; train_eval_n debe ser >= 0")
    if args.lr <= 0 or args.adam_lr <= 0:
        raise ValueError("LR debe ser positivo")
    if args.wd < 0 or args.adam_wd < 0:
        raise ValueError("weight decay debe ser no negativo")
    if args.final_div_factor <= 0:
        raise ValueError("final_div_factor debe ser positivo")
    if args.tail_epocas < 0:
        raise ValueError("tail_epocas debe ser >= 0")
    if not 0 <= args.cutout_size <= 32 or not 0 <= args.cutout_p <= 1:
        raise ValueError("Cutout requiere tamaño en [0, 32] y probabilidad en [0, 1]")
    if args.dropout is not None and not 0 <= args.dropout < 1:
        raise ValueError("dropout debe estar en [0, 1)")
    if not 0 <= args.alpha <= 1 or args.T <= 0:
        raise ValueError("KD requiere alpha en [0, 1] y T > 0")
    if not -(2**63) <= args.seed <= 2**64 - 1:
        raise ValueError("seed fuera del rango de torch.manual_seed")

    if args.nombre is None or args.nombre == "":
        args.nombre = args.modelo
    if (not isinstance(args.nombre, str) or args.nombre in (".", "..")
            or any(c in args.nombre for c in ("/", "\\", "\x00"))):
        raise ValueError("nombre debe ser un nombre de archivo sin directorios")
    for k in ("teacher", "init_from", "salidas"):
        v = getattr(args, k)
        if k in ("teacher", "init_from") and v is None:
            continue
        if not isinstance(v, (str, Path)) or not str(v).strip():
            raise ValueError(f"{k} debe ser una ruta no vacía")
        setattr(args, k, (ruta.parent / Path(v).expanduser()).resolve())
    if args.teacher is not None and not args.teacher.is_file():
        raise ValueError(f"Teacher inexistente: {args.teacher}")
    if args.init_from is not None:
        if not args.init_from.is_file():
            raise ValueError(f"Checkpoint inexistente: {args.init_from}")
        if args.init_from == (args.salidas / f"{args.nombre}.pth").resolve():
            raise ValueError("init_from no puede ser el checkpoint de salida; use otro nombre")
    return args


def inicializar_desde(modelo, cfg, ruta: Path):
    """Carga estricta de pesos y buffers de un checkpoint del proyecto."""
    ck = torch.load(ruta, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or not isinstance(ck.get("cfg"), dict) or "state_dict" not in ck:
        raise ValueError(f"Checkpoint inválido (se requiere cfg y state_dict): {ruta}")

    def arquitectura(c):
        # Dropout no tiene parámetros ni buffers y puede cambiar en fine-tuning.
        stem = list(c["stem"])
        if len(stem) == 2:
            stem.append(3)
        return json.dumps({"stem": stem, "stages": c["stages"],
                           "head": c.get("head") or None}, sort_keys=True)

    if arquitectura(ck["cfg"]) != arquitectura(cfg):
        raise ValueError(f"Arquitectura del checkpoint incompatible con el modelo: {ruta}")
    modelo.load_state_dict(ck["state_dict"], strict=True)


def main():
    ap = argparse.ArgumentParser(description="Entrenamiento desde una configuración JSON")
    ap.add_argument("config", type=Path, help="Ruta al JSON de configuración")
    cli = ap.parse_args()
    try:
        args = cargar_config(cli.config)
    except (OSError, ValueError, TypeError) as exc:
        ap.error(str(exc))

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.salidas.mkdir(parents=True, exist_ok=True)
    nombre = args.nombre or args.modelo
    print(f"[{nombre}]", flush=True)

    d = cargar_splits()
    xtr, ytr = normalizar(d["train"][0].to(dev)), d["train"][1].to(dev)
    xva, yva = normalizar(d["val"][0].to(dev)), d["val"][1].to(dev)

    # RNG independiente para no alterar inicialización, orden ni augmentación.
    if args.train_eval_n:
        idx = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(args.seed))[:args.train_eval_n].to(dev)
        xtr_eval, ytr_eval = xtr[idx], ytr[idx]

    cfg = dict(CONFIGS[args.modelo] if args.cfg is None else args.cfg)
    if args.dropout is not None:
        cfg["dropout"] = args.dropout
    modelo = construir(cfg).to(dev).to(memory_format=torch.channels_last)
    args.dropout = cfg.get("dropout")  # valor efectivo para reproducir el run
    if args.init_from is not None:
        inicializar_desde(modelo, cfg, args.init_from)
        print(f"Fine-tuning desde {args.init_from.name} "
              f"(val inicial {evaluar(modelo, xva, yva):.4f})", flush=True)
    n_params = sum(p.numel() for p in modelo.parameters())
    print(f"parámetros: {n_params:,}")

    teacher = None
    if args.teacher:
        ck = torch.load(args.teacher, map_location=dev)
        teacher = construir(ck["cfg"]).to(dev).to(memory_format=torch.channels_last)
        teacher.load_state_dict(ck["state_dict"])
        teacher.eval()
        print(f"KD desde {args.teacher.name} (val {evaluar(teacher, xva, yva):.4f})")

    opt = crear_optimizador(modelo, args)
    print(f"optimizer: {args.optimizer}, lr pico: {args.lr:g}, wd: {args.wd:g}")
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
            print(f"ep {ep:3d}  val {acc:.4f}  best {mejor:.4f}  lr {lr:.3g}  "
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
        print(f"BN recalibration: val {antes:.4f} -> {despues:.4f}; "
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
