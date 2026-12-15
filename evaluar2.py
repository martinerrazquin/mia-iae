"""
evaluar.py — evaluador oficial del TP final (competencia CIFAR-100, ESP32-S3).

Uso:
    uv run python evaluar.py modelo.onnx                 # evaluación completa
    uv run python evaluar.py modelo.onnx --rapido        # sólo métricas estáticas (sin cuantizar)
    uv run python evaluar.py modelo.onnx --json          # resultados/modelo.json
    uv run python evaluar.py modelo.onnx --val           # validación (sin imágenes de calibración)

Qué hace, en orden:
  1. Verifica la interfaz: una entrada float [1,3,32,32] (RGB normalizado, ver
     datos.py) y una salida de 100 logits.
  2. Simplifica el grafo (onnxsim) y verifica que todos los ops estén en la
     lista OPS_PERMITIDOS (ops que ESP-DL soporta).
  3. Calcula MACs y pico de activaciones sobre el grafo (ver más abajo).
  4. Cuantiza a int8 con esp-ppq para el ESP32-S3 (PTQ, configuración fija,
     calibración con las primeras 512 imágenes de val) y exporta el .espdl.
     Tamaño de pesos = tamaño del archivo .espdl (lo que va a la flash).
  5. Mide (en CPU: en GPU la simulación int8 da décimas distintas) la accuracy
     top-1 del modelo int8 SIMULADO sobre el test oficial
     (10 000 imágenes) y, como referencia, la del modelo float (onnxruntime).
     Con --val, mide sobre validación excluyendo las 512 imágenes de calibración.
  6. Informa qué niveles cumple (son independientes: puntos de la frontera de
     Pareto; un modelo puede cumplir más de uno), si compite (cumple la fila de
     Bronce) y el score.

Definiciones (son las reglas del juego; no pretenden ser idénticas al
consumo real de ESP-DL, sino una medida simple y reproducible):

  MACs: sólo Conv, Gemm y MatMul. Conv = elementos de salida × (Cin/grupos) × kh × kw.

  Pico de activaciones: se recorre el grafo en orden; en cada nodo se suman los
  bytes (int8, 1 byte por valor, batch 1) de todos los tensores "vivos" (ya
  producidos y que algún nodo posterior todavía consume, incluida la entrada
  del modelo) más los que produce ese nodo. Las activaciones elementwise
  (Relu, Clip, Sigmoid, ...), BatchNorm y los reshapes se cuentan en el lugar
  (no ocupan un buffer nuevo). El pico es el máximo sobre todos los nodos.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

# ---------------------------------------------------------------------------
# Reglas del TP
# ---------------------------------------------------------------------------

# Las reglas numéricas (baseline, niveles) viven en reglas.json.
REGLAS_JSON = Path(__file__).resolve().parent / "reglas.json"
_reglas = json.loads(REGLAS_JSON.read_text()) if REGLAS_JSON.exists() else {}
BASE_BYTES = _reglas.get("base_bytes")
BASE_MACS = _reglas.get("base_macs")
# Niveles: (nombre, pesos_max_bytes, activ_max_bytes, macs_max, acc_min)
NIVELES: list[tuple[str, int, int, int, float]] = [
    (n["nombre"], n["pesos_max"], n["activ_max"], n["macs_max"], n["acc_min"])
    for n in _reglas.get("niveles", [])]

OPS_PERMITIDOS = {
    "Conv", "Gemm", "MatMul", "Add", "Sub", "Mul",
    "Relu", "Clip", "LeakyRelu", "PRelu", "Sigmoid", "HardSigmoid", "HardSwish", "Tanh",
    "MaxPool", "AveragePool", "GlobalAveragePool",
    "Concat", "Flatten", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Pad",
    "Softmax", "BatchNormalization", "Identity",
}

# Ops que no ocupan buffer nuevo (se cuentan "en el lugar").
OPS_EN_LUGAR = {
    "Relu", "Clip", "LeakyRelu", "PRelu", "Sigmoid", "HardSigmoid", "HardSwish", "Tanh",
    "BatchNormalization", "Identity", "Flatten", "Reshape", "Squeeze", "Unsqueeze", "Dropout",
}

N_CALIB = 512


# ---------------------------------------------------------------------------
# Análisis estático del grafo
# ---------------------------------------------------------------------------

def simplificar(modelo: onnx.ModelProto) -> onnx.ModelProto:
    try:
        from onnxsim import simplify
        m, ok = simplify(modelo)
        if ok:
            return m
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] onnxsim falló ({e}); sigo con el grafo original")
    return modelo


def _shapes(modelo: onnx.ModelProto) -> dict[str, list[int]]:
    m = shape_inference.infer_shapes(modelo)
    out = {}
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        dims = [d.dim_value if d.dim_value > 0 else 1 for d in vi.type.tensor_type.shape.dim]
        out[vi.name] = dims
    return out


def verificar_interfaz(modelo: onnx.ModelProto) -> list[str]:
    errores = []
    inits = {i.name for i in modelo.graph.initializer}
    entradas = [i for i in modelo.graph.input if i.name not in inits]
    if len(entradas) != 1:
        errores.append(f"se espera 1 entrada, hay {len(entradas)}")
    else:
        dims = [d.dim_value for d in entradas[0].type.tensor_type.shape.dim]
        if dims[1:] != [3, 32, 32] or dims[0] not in (0, 1):
            errores.append(f"la entrada debe ser [1,3,32,32], es {dims}")
    if len(modelo.graph.output) != 1:
        errores.append(f"se espera 1 salida, hay {len(modelo.graph.output)}")
    else:
        dims = [d.dim_value for d in modelo.graph.output[0].type.tensor_type.shape.dim]
        if dims[-1] != 100:
            errores.append(f"la salida debe tener 100 logits, es {dims}")
    return errores


def ops_no_permitidos(modelo: onnx.ModelProto) -> set[str]:
    return {n.op_type for n in modelo.graph.node} - OPS_PERMITIDOS


def contar_macs(modelo: onnx.ModelProto, shapes: dict) -> int:
    inits = {i.name: numpy_helper.to_array(i) for i in modelo.graph.initializer}
    total = 0
    for n in modelo.graph.node:
        if n.op_type == "Conv":
            w = inits.get(n.input[1])
            wshape = list(w.shape) if w is not None else shapes[n.input[1]]
            out = shapes[n.output[0]]
            total += int(np.prod(out[1:])) * int(np.prod(wshape[1:]))
        elif n.op_type in ("Gemm", "MatMul"):
            a = shapes[n.input[0]]
            out = shapes[n.output[0]]
            k = a[-1]
            if n.op_type == "Gemm":
                trans_a = next((at.i for at in n.attribute if at.name == "transA"), 0)
                if trans_a:
                    k = a[0]
            total += int(np.prod(out)) * int(k)
    return total


def pico_activaciones(modelo: onnx.ModelProto, shapes: dict) -> tuple[int, str]:
    """Pico de bytes vivos (int8, batch 1). Devuelve (bytes, nodo donde ocurre)."""
    g = modelo.graph
    inits = {i.name for i in g.initializer} | {
        o for n in g.node if n.op_type == "Constant" for o in n.output}
    nodos = [n for n in g.node if n.op_type != "Constant"]

    def tam(t):
        return int(np.prod(shapes.get(t, [0])))

    # Raíz de buffer: los ops "en el lugar" reutilizan el buffer de su 1.ª entrada.
    raiz: dict[str, str] = {}
    for inp in g.input:
        if inp.name not in inits:
            raiz[inp.name] = inp.name
    for n in nodos:
        for o in n.output:
            if n.op_type in OPS_EN_LUGAR and n.input and n.input[0] in raiz:
                raiz[o] = raiz[n.input[0]]
            else:
                raiz[o] = o

    # Último uso de cada buffer raíz.
    ultimo: dict[str, int] = {}
    for i, n in enumerate(nodos):
        for t in n.input:
            if t in raiz:
                ultimo[raiz[t]] = max(ultimo.get(raiz[t], -1), i)
    for o in g.output:
        ultimo[raiz[o.name]] = len(nodos)

    definido: dict[str, int] = {r: -1 for r in raiz if raiz[r] == r and r not in {
        o for n in nodos for o in n.output}}
    for i, n in enumerate(nodos):
        for o in n.output:
            if raiz[o] == o:
                definido[o] = i

    pico, donde = 0, ""
    for i, n in enumerate(nodos):
        if n.op_type in OPS_EN_LUGAR:
            continue
        vivos = sum(tam(b) for b, d in definido.items() if d < i and ultimo.get(b, -1) >= i)
        nuevos = sum(tam(o) for o in n.output if raiz[o] == o)
        if vivos + nuevos > pico:
            pico, donde = vivos + nuevos, f"{n.op_type} {n.name}"
    return pico, donde


def contar_parametros(modelo: onnx.ModelProto) -> int:
    return int(sum(np.prod(i.dims) for i in modelo.graph.initializer if len(i.dims) > 0))


# ---------------------------------------------------------------------------
# Cuantización y accuracy
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def silencio(activo: bool = True):
    """Manda a un archivo temporal todo lo que se imprima (también lo que
    escriben esp-ppq, tqdm y las bibliotecas en C). Si algo falla, muestra el
    log capturado para poder ver el error."""
    if not activo:
        yield
        return
    sys.stdout.flush()
    sys.stderr.flush()
    with tempfile.TemporaryFile(mode="w+b") as log:
        guardados = [os.dup(1), os.dup(2)]
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            yield
        except BaseException:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(guardados[0], 1)
            os.dup2(guardados[1], 2)
            log.seek(0)
            sys.stderr.write(log.read().decode(errors="replace"))
            raise
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(guardados[0], 1)
            os.dup2(guardados[1], 2)
            for fd in guardados:
                os.close(fd)


def cuantizar(ruta_onnx: Path, ruta_espdl: Path, calib: list, device: str):
    from esp_ppq.api import espdl_quantize_onnx
    graph = espdl_quantize_onnx(
        onnx_import_file=str(ruta_onnx),
        espdl_export_file=str(ruta_espdl),
        calib_dataloader=calib,
        calib_steps=len(calib),
        input_shape=[1, 3, 32, 32],
        target="esp32s3",
        num_of_bits=8,
        collate_fn=lambda x: x.to(device),
        device=device,
        error_report=False,
        export_test_values=False,
        verbose=0,
    )
    return graph


def accuracy_ppq(graph, x_test, y_test, device: str, bs: int = 250) -> float:
    import torch
    from esp_ppq.executor import TorchExecutor
    ex = TorchExecutor(graph=graph, device=device)
    correctos = 0
    try:
        for i in range(0, len(x_test), bs):
            xb = x_test[i:i + bs].to(device)
            out = ex.forward(inputs=xb)[0]
            correctos += (out.argmax(1).cpu() == y_test[i:i + bs]).sum().item()
    except Exception:  # noqa: BLE001 — grafo con batch fijo: se cae a batch 1
        correctos = 0
        with torch.no_grad():
            for i in range(len(x_test)):
                out = ex.forward(inputs=x_test[i:i + 1].to(device))[0]
                correctos += int(out.argmax(1).item() == y_test[i].item())
    return correctos / len(x_test)


def accuracy_float(ruta_onnx: Path, x_test, y_test) -> float:
    import onnxruntime as ort
    s = ort.InferenceSession(str(ruta_onnx), providers=["CPUExecutionProvider"])
    nombre = s.get_inputs()[0].name
    x = x_test.numpy()
    correctos = 0
    for i in range(len(x)):
        out = s.run(None, {nombre: x[i:i + 1]})[0]
        correctos += int(out.argmax() == int(y_test[i]))
    return correctos / len(x)


# ---------------------------------------------------------------------------
# Reglas: requisitos, nivel y score
# ---------------------------------------------------------------------------

def cumple(r: dict, nivel: tuple) -> bool:
    _, pmax, amax, mmax, accmin = nivel
    return (r["pesos_bytes"] <= pmax and r["pico_activaciones_bytes"] <= amax
            and r["macs"] <= mmax and r["acc_int8"] >= accmin)


def niveles_cumplidos(r: dict) -> list[str]:
    """Niveles independientes (puntos de la frontera de Pareto): todos aquellos
    cuya fila completa se cumple, aunque no se cumplan los anteriores."""
    return [nivel[0] for nivel in NIVELES if cumple(r, nivel)]


def compite(r: dict) -> bool:
    """Compiten sólo las entregas que cumplen la fila de Bronce
    (incluida su accuracy mínima)."""
    return bool(NIVELES) and cumple(r, NIVELES[0])


def score(r: dict) -> float | None:
    if BASE_BYTES is None or BASE_MACS is None:
        return None
    return 0.5 * r["pesos_bytes"] / BASE_BYTES + 0.5 * r["macs"] / BASE_MACS


def kb(b):
    return f"{b / 1024:.1f} KB"


def fijar_hashseed() -> None:
    """esp-ppq recorre sets al exportar: con la aleatorización de hashes de
    Python, el .espdl cambia unas decenas de bytes de una corrida a otra.
    Con PYTHONHASHSEED=0 sale idéntico byte a byte (se relanza el proceso,
    porque la semilla sólo se puede fijar al arrancar el intérprete)."""
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)


def evaluar(
    ruta_onnx: str | Path,
    *,
    split: str = "val",
    rapido: bool = False,
    device: str = "cpu",
    n_eval: int | None = None,
    medir_float: bool = True,
    verbose: bool = False,
    ruta_espdl: str | Path | None = None,
    datos: dict | None = None,
) -> dict:
    """Evalúa un ONNX y devuelve las métricas, sin escribir JSON.

    Por defecto usa validación (excluidas las primeras N_CALIB imágenes),
    y genera el .espdl en un directorio temporal. Pasar ruta_espdl para
    conservarlo. datos permite reutilizar los splits de cargar_splits().
    n_eval limita las imágenes de evaluación, no las de calibración.
    Los niveles y compite en val son estimaciones, no resultados oficiales.
    Para reproducibilidad, iniciar Python con PYTHONHASHSEED=0; esta función
    no relanza el intérprete. Los errores de interfaz se devuelven en r["errores"].
    """
    if split not in ("val", "test"):
        raise ValueError("split debe ser 'val' o 'test'")
    if n_eval is not None and n_eval <= 0:
        raise ValueError("n_eval debe ser positivo")
    ruta_onnx = Path(ruta_onnx)
    ruta_espdl = Path(ruta_espdl) if ruta_espdl is not None else None

    modelo = onnx.load(str(ruta_onnx))
    errores = verificar_interfaz(modelo)
    modelo = simplificar(modelo)
    malos = ops_no_permitidos(modelo)
    if malos:
        errores.append(f"ops no permitidos: {sorted(malos)}")
    shapes = _shapes(modelo)

    r: dict = {"modelo": ruta_onnx.name}
    r["parametros"] = contar_parametros(modelo)
    r["macs"] = contar_macs(modelo, shapes)
    r["pico_activaciones_bytes"], r["pico_en"] = pico_activaciones(modelo, shapes)

    print(f"\n=== {ruta_onnx.name} ===")
    print(f"Parámetros:            {r['parametros']:,}  (~{kb(r['parametros'])} en int8)")
    print(f"MACs:                  {r['macs'] / 1e6:.2f} M")
    print(f"Pico de activaciones:  {kb(r['pico_activaciones_bytes'])}  (en {r['pico_en']})")

    if errores:
        r["errores"] = errores
        for e in errores:
            print(f"[ERROR] {e}")

    if not rapido and not errores:
        import torch
        from datos import cargar_splits, normalizar
        d = cargar_splits() if datos is None else datos
        xv = normalizar(d["val"][0][:N_CALIB])
        calib = [xv[i:i + 32] for i in range(0, N_CALIB, 32)]
        x_eval, y_eval = d[split]
        if split == "val":
            x_eval, y_eval = x_eval[N_CALIB:], y_eval[N_CALIB:]
        x_eval, y_eval = x_eval[:n_eval], y_eval[:n_eval]
        if len(x_eval) == 0:
            raise ValueError("No hay imágenes para evaluar")
        xt, yt = normalizar(x_eval), y_eval
        r["split"], r["n_eval"] = split, len(xt)
        if split == "val":
            print("[VAL] Evaluación no oficial; se excluyen las imágenes de calibración.")
        with tempfile.TemporaryDirectory() as tmp:
            ruta_simpl = Path(tmp) / "simpl.onnx"
            destino_espdl = ruta_espdl if ruta_espdl is not None else Path(tmp) / ruta_onnx.with_suffix(".espdl").name
            onnx.save(modelo, str(ruta_simpl))
            print(f"Cuantizando a int8 con esp-ppq y midiendo accuracy en {len(xt)} imágenes de {split}...",
                  flush=True)
            with silencio(not verbose):
                graph = cuantizar(ruta_simpl, destino_espdl, calib, device)
                r["pesos_bytes"] = destino_espdl.stat().st_size
                r["acc_int8"] = accuracy_ppq(graph, xt, yt, device)
                if medir_float:
                    r["acc_float"] = accuracy_float(ruta_simpl, xt, yt)

        print(f"Pesos (.espdl):        {kb(r['pesos_bytes'])}  "
              f"({ruta_espdl if ruta_espdl is not None else 'temporal'})")
        if "acc_float" in r:
            print(f"Accuracy float:        {100 * r['acc_float']:.2f} %")
        print(f"Accuracy int8 (sim):   {100 * r['acc_int8']:.2f} %"
              + ("" if device == "cpu" else f"  (en {device}: NO oficial, el oficial es en CPU)"))

        if NIVELES:
            r["niveles"] = niveles_cumplidos(r)
            r["nivel"] = r["niveles"][-1] if r["niveles"] else None  # el más alto
            r["compite"] = compite(r)
            sufijo = " (estimación en val)" if split == "val" else ""
            print(f"Niveles que cumple:    {', '.join(r['niveles']) or 'ninguno'}{sufijo}")
            print(f"Compite:               {'sí' if r['compite'] else 'no (hay que cumplir la fila de Bronce)'}{sufijo}")
        s = score(r)
        if s is not None:
            r["score"] = s
            print(f"Score:                 {s:.4f}  (menor es mejor)")

    return r


def main() -> int:
    fijar_hashseed()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx", type=Path)
    modos = ap.add_mutually_exclusive_group()
    modos.add_argument("--rapido", action="store_true", help="sólo métricas estáticas, sin cuantizar")
    modos.add_argument("--json", action="store_true", help="guardar resultados en resultados/<modelo>.json (o <modelo>.val.json con --val)")
    ap.add_argument("--val", action="store_true", help="evaluar sobre validación, sin imágenes de calibración (no oficial)")
    ap.add_argument("--espdl", type=Path, help="dónde guardar el .espdl (default: junto al .onnx; temporal con --val)")
    ap.add_argument("--n-eval", "--n-test", dest="n_eval", type=int, default=None,
                    help="máximo de imágenes de evaluación (default: todas; --n-test es un alias)")
    ap.add_argument("--sin-float", action="store_true", help="no medir la accuracy float")
    ap.add_argument("--device", default="cpu",
                    help="cpu (default, el oficial) o cuda: en GPU es más rápido pero la accuracy int8 "
                         "difiere en décimas; el resultado oficial es el de CPU")
    ap.add_argument("--verbose", action="store_true", help="mostrar el log completo de esp-ppq")
    args = ap.parse_args()
    if args.val and args.rapido:
        ap.error("--val no se puede combinar con --rapido")
    if args.n_eval is not None and args.n_eval <= 0:
        ap.error("--n-eval debe ser positivo")

    ruta_json = None
    sobrescribir = False
    if args.json:
        sufijo = ".val.json" if args.val else ".json"
        ruta_json = Path("resultados") / (args.onnx.stem + sufijo)
        if ruta_json.exists() or ruta_json.is_symlink():
            if not ruta_json.is_file():
                ap.error(f"{ruta_json} no es un archivo regular")
            print(f"[WARN] El archivo {ruta_json} ya existe.")
            try:
                respuesta = input("¿Sobrescribirlo y continuar? [s/N]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                respuesta = ""
            if respuesta not in ("s", "sí", "si", "y", "yes"):
                print("Evaluación cancelada.")
                return 1
            sobrescribir = True
        ruta_json.parent.mkdir(parents=True, exist_ok=True)

    r = evaluar(
        args.onnx,
        split="val" if args.val else "test",
        rapido=args.rapido,
        device=args.device,
        n_eval=args.n_eval,
        medir_float=not args.sin_float,
        verbose=args.verbose,
        ruta_espdl=args.espdl if args.val else (args.espdl or args.onnx.with_suffix(".espdl")),
    )
    if ruta_json is not None:
        try:
            with ruta_json.open("w" if sobrescribir else "x", encoding="utf-8") as f:
                f.write(json.dumps(r, indent=2, ensure_ascii=False))
        except FileExistsError:
            print(f"[ERROR] {ruta_json} se creó durante la evaluación; no se sobrescribe.", file=sys.stderr)
            return 1
        print(f"Resultados guardados en {ruta_json}")
    return 1 if "errores" in r else 0


if __name__ == "__main__":
    sys.exit(main())
