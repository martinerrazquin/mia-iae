"""Calcula tamaño .espdl y score sin entrenar ni medir accuracy.

Uso (desde el directorio del TP):
    uv run python calc_score.py resnet56
    uv run python calc_score.py baseline_resnet56.onnx
    uv run python calc_score.py resnet20 --seed 0 --json res.json
    uv run python calc_score.py resnet20 --espdl resnet20_untrained.espdl

Acepta un nombre de modelos.CONFIGS (inicialización aleatoria) o un ONNX
existente. Usa las mismas métricas y cuantización que evaluar.py, en CPU.
Los niveles informados son potenciales: falta verificar la accuracy int8.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import onnx
import torch

from modelos import CONFIGS, construir, exportar_onnx
from evaluar import (
    N_CALIB,
    NIVELES,
    _shapes,
    contar_macs,
    contar_parametros,
    cuantizar,
    fijar_hashseed,
    kb,
    ops_no_permitidos,
    pico_activaciones,
    score,
    silencio,
    simplificar,
    verificar_interfaz,
)


def niveles_potenciales(r: dict) -> list[str]:
    """Cumplimiento de pesos, RAM y MACs, sin asumir una accuracy medida."""
    return [
        nombre
        for nombre, pmax, amax, mmax, _ in NIVELES
        if r["pesos_bytes"] <= pmax
        and r["pico_activaciones_bytes"] <= amax
        and r["macs"] <= mmax
    ]


def main() -> int:
    fijar_hashseed()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modelo", help="nombre de modelos.CONFIGS o ruta a un .onnx existente")
    ap.add_argument("--seed", type=int, default=0, help="semilla de inicialización (default: 0)")
    ap.add_argument("--json", type=Path, help="guardar resultados en JSON")
    ap.add_argument("--espdl", type=Path, help="guardar el .espdl (default: archivo temporal)")
    ap.add_argument("--verbose", action="store_true", help="mostrar el log de esp-ppq")
    args = ap.parse_args()

    desde_config = args.modelo in CONFIGS
    entrada = Path(args.modelo)
    if not desde_config and not (entrada.is_file() and entrada.suffix.lower() == ".onnx"):
        ap.error(f"modelo desconocido: {args.modelo}. CONFIGS: {', '.join(sorted(CONFIGS))}; "
                 "también se acepta un archivo .onnx existente")
    if args.espdl is not None and args.espdl.suffix.lower() != ".espdl":
        ap.error("--espdl debe terminar en .espdl")
    if args.json is not None and args.json.suffix.lower() != ".json":
        ap.error("--json debe terminar en .json")

    torch.manual_seed(args.seed)

    with tempfile.TemporaryDirectory(prefix="calc_score_") as tmp:
        tmp = Path(tmp)
        if desde_config:
            # Igual que entrenar.py, pero sin optimizador ni épocas de entrenamiento.
            ruta_onnx = tmp / f"{args.modelo}.onnx"
            modelo = construir(args.modelo).float().to(memory_format=torch.contiguous_format)
            exportar_onnx(modelo, ruta_onnx)
        else:
            ruta_onnx = entrada

        # Mismo análisis estático que evaluar.py.
        modelo = onnx.load(str(ruta_onnx))
        errores = verificar_interfaz(modelo)
        modelo = simplificar(modelo)
        malos = ops_no_permitidos(modelo)
        if malos:
            errores.append(f"ops no permitidos: {sorted(malos)}")
        shapes = _shapes(modelo)

        r = {
            "modelo": ruta_onnx.name,
            "origen": "sin_entrenar" if desde_config else "onnx_existente",
            "seed": args.seed if desde_config else None,
            "device": "cpu",
            "parametros": contar_parametros(modelo),
            "macs": contar_macs(modelo, shapes),
        }
        r["pico_activaciones_bytes"], r["pico_en"] = pico_activaciones(modelo, shapes)

        print(f"\n=== {ruta_onnx.name} ===")
        if desde_config:
            print(f"Inicialización:        sin entrenar (seed={args.seed})")
        print(f"Parámetros:            {r['parametros']:,}  (~{kb(r['parametros'])} en int8)")
        print(f"MACs:                  {r['macs'] / 1e6:.2f} M")
        print(f"Pico de activaciones:  {kb(r['pico_activaciones_bytes'])}  (en {r['pico_en']})")

        if errores:
            r["errores"] = errores
            for e in errores:
                print(f"[ERROR] {e}")
        else:
            from datos import cargar_splits, normalizar

            # Misma calibración que evaluar.py: 512 imágenes de val, batch 32.
            # No se prepara ni se evalúa el conjunto de test.
            d = cargar_splits()
            xv = normalizar(d["val"][0][:N_CALIB])
            calib = [xv[i:i + 32] for i in range(0, N_CALIB, 32)]

            ruta_simpl = tmp / "simpl.onnx"
            onnx.save(modelo, str(ruta_simpl))
            ruta_espdl = args.espdl or (tmp / ruta_onnx.with_suffix(".espdl").name)
            if args.espdl is not None:
                ruta_espdl.parent.mkdir(parents=True, exist_ok=True)

            print("Cuantizando a int8 con esp-ppq...", flush=True)
            with silencio(not args.verbose):
                cuantizar(ruta_simpl, ruta_espdl, calib, "cpu")
                r["pesos_bytes"] = ruta_espdl.stat().st_size

            destino = str(ruta_espdl) if args.espdl is not None else "archivo temporal"
            print(f"Pesos (.espdl):        {kb(r['pesos_bytes'])}  "
                  f"({r['pesos_bytes']:,} bytes; {destino})")
            print("Accuracy float:        no calculada")
            print("Accuracy int8 (sim):   no calculada")
            r["acc_float"] = None
            r["acc_int8"] = None

            if NIVELES:
                r["niveles_potenciales"] = niveles_potenciales(r)
                print("Niveles potenciales:   "
                      f"{', '.join(r['niveles_potenciales']) or 'ninguno'}")
                # evaluar.py define la competencia mediante el primer nivel (Bronce).
                nombre, _, _, _, acc_min = NIVELES[0]
                posible = nombre in r["niveles_potenciales"]
                r["compite"] = None if posible else False
                r["compite_potencial"] = posible
                if posible:
                    print(f"Compite:               pendiente de accuracy (>= {100 * acc_min:g} %)")
                else:
                    print(f"Compite:               no (no cumple los recursos de {nombre})")

            s = score(r)
            if s is not None:
                r["score"] = s
                print(f"Score:                 {s:.4f}  (menor es mejor)")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    return 1 if errores else 0


if __name__ == "__main__":
    raise SystemExit(main())

