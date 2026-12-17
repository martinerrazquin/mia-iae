"""Pruning manual de anchos internos UIB. Sin dependencias nuevas.
    python podar.py inspect parent.pth --remove 16
    python podar.py prune parent.pth --block 6 --width 128 --output p1.pth
Índices = modelo.features (stem=0). Ranking en train; ablación en val[512:].
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from modelos import UIB, construir, exportar_onnx
from datos import cargar_splits, normalizar


def blocks(model):
    return {i: b for i, b in enumerate(model.features)
            if isinstance(b, UIB) and b.expansion is not None}


@torch.no_grad()
def ranks(model, x, bs=128):
    sums, counts, handles = {}, {}, []
    def hook(i):
        def f(_, inputs):
            a = inputs[0].float()
            v = a.square().sum((0, 2, 3))
            sums[i] = sums.get(i, 0) + v
            counts[i] = counts.get(i, 0) + a.shape[0]*a.shape[2]*a.shape[3]
        return f
    try:
        for i, b in blocks(model).items():
            handles.append(b.projection[0].register_forward_pre_hook(hook(i)))
        for xb in x.split(bs):
            model(xb)
    finally:
        for h in handles: h.remove()
    result = {}
    for i, b in blocks(model).items():
        conv, bn = b.projection[0], b.projection[1]
        scale = bn.weight / (bn.running_var + bn.eps).sqrt()
        w = conv.weight[:, :, 0, 0] * scale[:, None]
        importance = (sums[i]/counts[i]).sqrt() * w.norm(dim=0)
        result[i] = importance.argsort().cpu()
    return result


def mask_channels(block, remove):
    def hook(_, inputs):
        a = inputs[0].clone()
        a[:, remove.to(a.device)] = 0
        return (a,)
    return block.projection[0].register_forward_pre_hook(hook)


@torch.no_grad()
def metrics(model, x, y, bs=128):
    total = torch.zeros(2, device=x.device)
    for xb, yb in zip(x.split(bs), y.split(bs)):
        z = model(xb)
        total[0] += (z.argmax(1) == yb).sum()
        total[1] += F.cross_entropy(z, yb, reduction='sum')
    return tuple((total/len(x)).cpu().tolist())


def pruned_model(model, cfg, index, keep):
    """Reconstruye arquitectura y copia pesos; soporta stages UIB con n=1."""
    cfg = copy.deepcopy(cfg)
    offset = 1
    for j, stage in enumerate(cfg['stages']):
        if offset <= index < offset + stage[2]:
            if stage[0] != 'uib' or stage[2] != 1:
                raise ValueError('El stage a podar debe ser UIB con n=1')
            stage = list(stage)
            stage[4] = len(keep)
            cfg['stages'][j] = stage
            break
        offset += stage[2]
    else:
        raise ValueError('Índice de bloque inválido')
    if index not in blocks(model):
        raise ValueError('Bloque sin expansión')
    new = construir(cfg).to(next(model.parameters()).device).eval()
    state = model.state_dict()
    prefix = f'features.{index}.'
    for name, value in list(state.items()):
        if not name.startswith(prefix): continue
        key = name[len(prefix):]
        idx = keep.to(value.device)
        if key == 'projection.0.weight':
            state[name] = value.index_select(1, idx)
        elif key.startswith(('expansion.', 'middle_dw.')) and value.ndim > 0:
            state[name] = value.index_select(0, idx)
    new.load_state_dict(state, strict=True)
    return new, cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['inspect','prune'])
    ap.add_argument('parent', type=Path)
    ap.add_argument('--remove', type=int, default=16)
    ap.add_argument('--block', type=int)
    ap.add_argument('--width', type=int)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--rank-n', type=int, default=1024)
    ap.add_argument('--export-onnx', action='store_true')
    a = ap.parse_args()
    if a.rank_n < 1 or a.remove < 1: ap.error('rank-n y remove deben ser positivos')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(a.parent, map_location='cpu', weights_only=True)
    cfg = ck['cfg']
    model = construir(cfg).to(dev).eval()
    model.load_state_dict(ck['state_dict'], strict=True)
    candidates = blocks(model)
    if not candidates: ap.error('No hay UIB con expansión')
    if a.mode == 'prune':
        if a.block not in candidates or a.width is None or a.output is None:
            ap.error('prune requiere --block, --width, --output')
        if not 0 < a.width < candidates[a.block].expansion[0].out_channels:
            ap.error('width debe ser menor al ancho actual y positivo')
        if a.output.suffix != '.pth': ap.error('output debe terminar en .pth')
        outputs = [a.output, a.output.with_suffix('.cfg.json'), a.output.with_suffix('.prune.json')]
        if a.export_onnx: outputs.append(a.output.with_suffix('.onnx'))
        if any(p.exists() or p.resolve() == a.parent.resolve() for p in outputs):
            ap.error('No se sobrescriben archivos existentes')
    d = cargar_splits()
    xt = d['train'][0]
    idx = torch.randperm(len(xt), generator=torch.Generator().manual_seed(0))[:a.rank_n]
    x = normalizar(xt[idx].to(dev))
    xv = normalizar(d['val'][0][512:].to(dev)); yv = d['val'][1][512:].to(dev)
    order = ranks(model, x)
    base_acc, base_ce = metrics(model, xv, yv)
    print(f'Parent: acc={base_acc:.4f} CE={base_ce:.4f} (val sin calibración)', flush=True)
    if a.mode == 'inspect':
        for i, rank in order.items():
            if len(rank) <= a.remove: continue
            h = mask_channels(candidates[i], rank[:a.remove])
            try: acc, ce = metrics(model, xv, yv)
            finally: h.remove()
            print(f'features[{i}] {len(rank)} -> {len(rank)-a.remove}: acc={acc:.4f} '
                  f'delta_acc={100*(acc-base_acc):+.2f}pp delta_CE={ce-base_ce:+.4f}', flush=True)
        return
    rank = order[a.block]; remove = rank[:len(rank)-a.width]; keep = rank[len(rank)-a.width:].sort().values
    new, new_cfg = pruned_model(model, cfg, a.block, keep)
    h = mask_channels(candidates[a.block], remove)
    try:
        with torch.no_grad():
            torch.testing.assert_close(new(x[:32]), model(x[:32]), rtol=1e-4, atol=1e-4)
        masked_acc, masked_ce = metrics(model, xv, yv)
    finally: h.remove()
    acc, ce = metrics(new, xv, yv)
    print(f'Masked: {masked_acc:.4f}, CE={masked_ce:.4f}; pruned: {acc:.4f}, CE={ce:.4f}')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(parent=str(a.parent.resolve()), block=a.block, old_width=len(rank), width=a.width,
                keep=keep.tolist(), remove=remove.tolist(), rank_n=len(x), rank_seed=0,
                parent_acc=base_acc, parent_ce=base_ce, masked_acc=masked_acc, masked_ce=masked_ce,
                pruned_acc=acc, pruned_ce=ce)
    torch.save(dict(cfg=new_cfg,state_dict=new.cpu().state_dict(), pruning=meta), a.output)
    a.output.with_suffix('.cfg.json').write_text(json.dumps(new_cfg, indent=2)+'\n')
    a.output.with_suffix('.prune.json').write_text(json.dumps(meta, indent=2)+'\n')
    if a.export_onnx: exportar_onnx(new, a.output.with_suffix('.onnx'))
    print(f'Saved {a.output}')

if __name__ == '__main__': main()
