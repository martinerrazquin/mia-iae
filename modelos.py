"""
Modelos del TP.

`construir(cfg)` arma una CNN a partir de una configuración declarativa, para
describir arquitecturas sin escribir una clase por modelo.

    cfg = {
        "stem": (canales, stride, kernel),         # kernel opcional (default 3)
        "stages": [
            (tipo, canales, n_bloques, stride, expansion),  # bloques originales
            ("uib", cout, n, stride, mid, k_start, k_mid, downsample, expand),
        ],
        "head": canales | None,                     # conv 1x1 antes del pooling (opcional)
        "dropout": 0.1,                             # opcional, antes del clasificador
    }

Tipos de bloque:
  - "basic": bloque residual de ResNet (conv3x3-BN-ReLU-conv3x3-BN + atajo).
             El atajo es una conv 1x1 + BN cuando cambia la forma (opción B:
             ESP-DL no tiene el zero-padding por canales de la opción A).
  - "ir":    inverted residual de MobileNetV2 (1x1 expand → dw3x3 → 1x1 project).
  - "dws":   depthwise separable (dw3x3 → 1x1), sin atajo.
  - "uib":   Universal Inverted Bottleneck (MobileNetV4), con DW inicial y
             DW intermedia opcionales (kernel 0 = sin DW). Usa mid absoluto,
             no factor de expansión. downsample="middle" por defecto;
             k_start=0, k_mid=3, expand=True por defecto (incluso si mid == cin).
             Con expand=False se omite la primera PW y se requiere mid == cin.
             El stride sólo se aplica al primer bloque de cada stage.
             mid es fijo para todos los bloques de un stage UIB.

Pueden usar cualquier arquitectura: esto es sólo una ayuda. El baseline
(ResNet-56) está definido acá.
"""

from __future__ import annotations

from numbers import Integral

import torch
import torch.nn as nn


def conv_bn(cin, cout, k=3, s=1, g=1, act=True):
    capas = [nn.Conv2d(cin, cout, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(cout)]
    if act:
        capas.append(nn.ReLU(inplace=True))
    return nn.Sequential(*capas)


class Basic(nn.Module):
    def __init__(self, cin, cout, s, exp=1):
        super().__init__()
        self.c1 = conv_bn(cin, cout, 3, s)
        self.c2 = conv_bn(cout, cout, 3, 1, act=False)
        self.atajo = None if (s == 1 and cin == cout) else conv_bn(cin, cout, 1, s, act=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        r = x if self.atajo is None else self.atajo(x)
        return self.relu(self.c2(self.c1(x)) + r)


class InvRes(nn.Module):
    def __init__(self, cin, cout, s, exp=4):
        super().__init__()
        mid = cin * exp
        capas = []
        if exp != 1:
            capas.append(conv_bn(cin, mid, 1))
        capas += [conv_bn(mid, mid, 3, s, g=mid), conv_bn(mid, cout, 1, act=False)]
        self.f = nn.Sequential(*capas)
        self.res = s == 1 and cin == cout

    def forward(self, x):
        y = self.f(x)
        return x + y if self.res else y


class DWS(nn.Module):
    def __init__(self, cin, cout, s, exp=1):
        super().__init__()
        self.f = nn.Sequential(conv_bn(cin, cin, 3, s, g=cin), conv_bn(cin, cout, 1))

    def forward(self, x):
        return self.f(x)


class UIB(nn.Module):
    """DW inicial → PW expansión → DW intermedia → PW proyección.

    Las DW son opcionales; la expansión es explícita e independiente de mid.
    Variante adaptada al TP: BN y ReLU como en InvRes, sin layer scale.
    """
    def __init__(self, cin, cout, s, mid, k_start=0, k_mid=3,
                 downsample="middle", expand=True):
        super().__init__()
        if isinstance(mid, bool) or not isinstance(mid, Integral) or mid < 1:
            raise ValueError("UIB: mid debe ser un entero positivo")
        for k in (k_start, k_mid):
            if (isinstance(k, bool) or not isinstance(k, Integral)
                    or k < 0 or (k != 0 and k % 2 == 0)):
                raise ValueError("UIB: kernels DW deben ser 0 o enteros impares positivos")
        if isinstance(s, bool) or not isinstance(s, Integral) or s not in (1, 2):
            raise ValueError("UIB: stride debe ser 1 o 2")
        if downsample not in ("start", "middle"):
            raise ValueError("UIB: downsample debe ser 'start' o 'middle'")
        if not isinstance(expand, bool):
            raise ValueError("UIB: expand debe ser booleano")
        if not expand and mid != cin:
            raise ValueError("UIB: sin expansión se requiere mid == cin")
        if not expand and not (k_start or k_mid):
            raise ValueError("UIB: sin expansión se requiere al menos una DW")
        if s > 1 and not (k_start if downsample == "start" else k_mid):
            raise ValueError("UIB: el downsampling requiere una DW en la posición indicada")

        s_start = s if downsample == "start" else 1
        s_mid = s if downsample == "middle" else 1

        # La primera DW es lineal, salvo si es la única fuente de no linealidad.
        self.start_dw = (conv_bn(cin, cin, k_start, s_start, g=cin,
                                 act=not expand and not k_mid) if k_start else None)
        self.expansion = conv_bn(cin, mid, 1) if expand else None
        self.middle_dw = conv_bn(mid, mid, k_mid, s_mid, g=mid) if k_mid else None
        self.projection = conv_bn(mid, cout, 1, act=False)
        self.res = s == 1 and cin == cout

    def forward(self, x):
        y = x
        if self.start_dw is not None:
            y = self.start_dw(y)
        if self.expansion is not None:
            y = self.expansion(y)
        if self.middle_dw is not None:
            y = self.middle_dw(y)
        y = self.projection(y)
        return x + y if self.res else y


BLOQUES = {"basic": Basic, "ir": InvRes, "dws": DWS, "uib": UIB}


class Red(nn.Module):
    def __init__(self, cfg: dict, num_clases: int = 100):
        super().__init__()
        stem = cfg["stem"]
        if len(stem) == 2:
            c, s = stem
            k = 3
        else:
            c, s, k = stem
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 1 or k % 2 == 0:
            raise ValueError("stem: kernel debe ser un entero impar positivo")
        capas = [conv_bn(3, c, k, s)]
        for tipo, cout, n, stride, ancho, *opciones in cfg["stages"]:
            for i in range(n):
                capas.append(BLOQUES[tipo](c, cout, stride if i == 0 else 1,
                                           ancho, *opciones))
                c = cout
        if cfg.get("head"):
            capas.append(conv_bn(c, cfg["head"], 1))
            c = cfg["head"]
        self.features = nn.Sequential(*capas)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c, num_clases)
        p = cfg.get("dropout")
        if p is not None and not 0 <= p < 1:
            raise ValueError("dropout debe estar en [0, 1)")
        self.dropout = nn.Dropout(p) if p else None

    def forward(self, x):
        x = torch.flatten(self.pool(self.features(x)), 1)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.fc(x)


def resnet_cifar(n: int, anchos=(16, 32, 64)) -> dict:
    """ResNet de He et al. para CIFAR: profundidad 6n+2."""
    a, b, c = anchos
    return {"stem": (a, 1), "stages": [("basic", a, n, 1, 1), ("basic", b, n, 2, 1), ("basic", c, n, 2, 1)]}


CONFIGS: dict[str, dict] = {
    # Baseline provisto (y teacher para KD).
    "resnet56": resnet_cifar(9),
    "resnet20": resnet_cifar(3),

    ### MODELOS PROPIOS
    "mobilenetv2_v1": {
        "stem": (16, 1),
        "stages": [
            # type, channels, blocks, stride, expansion
            ("ir",  24, 1, 2, 1),
            ("ir",  24, 1, 1, 1),
            ("ir",  32, 2, 2, 2),
            ("ir",  48, 2, 1, 3),
            ("ir",  64, 2, 2, 2),
            ("ir",  96, 1, 1, 2),
        ],
        "head": 96,
    },

    "mobilenetv2_v2": {
        "stem": (16, 1),
        "stages": [
            ("ir", 24, 1, 2, 1),
            ("ir", 24, 1, 1, 1),
            ("ir", 32, 2, 2, 2),
            ("ir", 48, 2, 1, 3),
            ("ir", 64, 2, 2, 2),
            ("ir", 80, 1, 1, 2),
        ],
        "head": None,
    },

    "mobilenetv2_v3": {
        "stem": (16, 1),
        "stages": [
            ("ir", 24, 1, 2, 1),
            ("ir", 24, 1, 1, 1),
            ("ir", 32, 2, 2, 2),
            ("ir", 48, 2, 1, 3),
            ("ir", 64, 2, 2, 2),
            ("ir", 72, 1, 1, 2),
        ],
        "head": None,
    },

    "mobilenetv2_gold_v1": {
        "stem": (12, 1),
        "stages": [
            # type, channels, blocks, stride, expansion
            ("ir", 16, 1, 2, 1),
            ("ir", 16, 1, 1, 1),
            ("ir", 24, 2, 2, 2),
            ("ir", 32, 1, 1, 2),
            ("ir", 48, 1, 2, 2),
            ("ir", 64, 1, 1, 1),
        ],
        "head": None,
    },

    # Arquitecturas experimentales UIB.
    "uib_v1": {
        "stem": (24, 2, 5),
        "stages": [
            # tipo, cout, n, stride, mid, k_start, k_mid, downsample, expand
            # 16x16
            ("uib", 24, 1, 1, 24, 0, 3, "middle", False),
            # 8x8
            ("uib", 32, 1, 2, 48, 5, 0, "start", True),
            ("uib", 32, 1, 1, 64, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 80, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 96, 0, 3, "middle", True),
            # 4x4
            ("uib", 64, 1, 2, 64, 5, 0, "start", True),
            ("uib", 64, 1, 1, 64, 0, 3, "middle", False),
        ],
        "head": None,
    },
    "uib_v1_pruned_light": {
        "stem": (24, 2, 5),
        "stages": [
            ("uib", 24, 1, 1, 24, 0, 3, "middle", False),
            ("uib", 32, 1, 2, 48, 5, 0, "start", True),
            ("uib", 32, 1, 1, 64, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 72, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 80, 0, 3, "middle", True),
            ("uib", 64, 1, 2, 56, 5, 0, "start", True),
            ("uib", 64, 1, 1, 64, 0, 3, "middle", False),
        ],
        "head": None,
    },

    "uib_v1_pruned_moderate": {
        "stem": (24, 2, 5),
        "stages": [
            ("uib", 24, 1, 1, 24, 0, 3, "middle", False),
            ("uib", 32, 1, 2, 48, 5, 0, "start", True),
            ("uib", 32, 1, 1, 64, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 64, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 72, 0, 3, "middle", True),
            ("uib", 64, 1, 2, 48, 5, 0, "start", True),
            ("uib", 64, 1, 1, 64, 0, 3, "middle", False),
        ],
        "head": None,
    },

    "uib_v1_pruned_aggressive": {
        "stem": (24, 2, 5),
        "stages": [
            ("uib", 24, 1, 1, 24, 0, 3, "middle", False),
            ("uib", 32, 1, 2, 40, 5, 0, "start", True),
            ("uib", 32, 1, 1, 48, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 56, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 64, 0, 3, "middle", True),
            ("uib", 64, 1, 2, 40, 5, 0, "start", True),
            ("uib", 64, 1, 1, 64, 0, 3, "middle", False),
        ],
        "head": None,
    },

    "uib_v2a": {
        "stem": (16, 1, 3),
        "stages": [
            ("uib", 24, 1, 2, 16, 0, 3, "middle", False),
            ("uib", 32, 1, 2, 48, 5, 0, "start", True),
            ("uib", 32, 1, 1, 64, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 80, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 96, 0, 3, "middle", True),
            ("uib", 64, 1, 2, 64, 5, 0, "start", True),
            ("uib", 64, 1, 1, 64, 0, 3, "middle", False),
        ],
        "head": None,
    },

    "uib_v2b": {
        "stem": (16, 1, 3),
        "stages": [
            ("uib", 24, 1, 2, 16, 0, 3, "middle", False),
            ("uib", 24, 1, 1, 24, 0, 3, "middle", False),
            ("uib", 32, 1, 2, 48, 5, 0, "start", True),
            ("uib", 32, 1, 1, 64, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 80, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 96, 0, 3, "middle", True),
            ("uib", 64, 1, 2, 64, 5, 0, "start", True),
            ("uib", 64, 1, 1, 64, 0, 3, "middle", False),
        ],
        "head": None,
    },

    "uib_v2c": {
        "stem": (16, 1, 3),
        "stages": [
            ("uib", 24, 1, 2, 16, 0, 3, "middle", False),
            ("uib", 24, 1, 1, 24, 0, 3, "middle", False),
            ("uib", 32, 1, 2, 48, 5, 3, "start", True),
            ("uib", 32, 1, 1, 64, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 80, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 96, 0, 3, "middle", True),
            ("uib", 64, 1, 2, 64, 5, 3, "start", True),
            ("uib", 64, 1, 1, 64, 0, 3, "middle", False),
        ],
        "head": None,
    },

    "uib_v2d": {
        "stem": (16, 1, 3),
        "stages": [
            ("uib", 24, 1, 2, 16, 0, 3, "middle", False),
            ("uib", 24, 1, 1, 24, 0, 3, "middle", False),
            ("uib", 32, 1, 2, 48, 0, 3, "middle", True),
            ("uib", 32, 1, 1, 64, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 80, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 96, 0, 3, "middle", True),
            ("uib", 64, 1, 2, 64, 0, 3, "middle", True),
            ("uib", 64, 1, 1, 64, 0, 3, "middle", False),
        ],
        "head": None,
    },

    "uib_v1b": {
        "stem": (24, 2, 5),
        "stages": [
            ("uib", 24, 1, 1, 24, 0, 3, "middle", False),
            ("uib", 32, 1, 2, 48, 5, 0, "start", True),
            ("uib", 32, 1, 1, 64, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 80, 0, 3, "middle", True),
            ("uib", 48, 1, 1, 96, 0, 3, "middle", True),
            ("uib", 64, 1, 2, 64, 5, 0, "start", True),
            ("uib", 64, 1, 1, 64, 0, 3, "middle", False),
            ("uib", 64, 1, 1, 64, 0, 3, "middle", False),
        ],
        "head": None,
    },
}


def construir(nombre_o_cfg, num_clases: int = 100) -> Red:
    cfg = CONFIGS[nombre_o_cfg] if isinstance(nombre_o_cfg, str) else nombre_o_cfg
    return Red(cfg, num_clases)


def exportar_onnx(modelo: nn.Module, ruta, opset: int = 13) -> None:
    """Exporta con la entrada fija [1,3,32,32], como la espera evaluar.py."""
    modelo = modelo.eval().cpu()
    x = torch.randn(1, 3, 32, 32)
    torch.onnx.export(modelo, x, str(ruta), input_names=["input"], output_names=["logits"],
                      opset_version=opset, do_constant_folding=True, dynamo=False)
