# Inteligencia Artificial Embebida - TP final

Repositorio para TP final de IA Embebida - Maestría en Inteligencia Artificial (FIUBA).

## Documentación

Los documentos relativos al desarrollo del trabajo se encuentran, junto con el enunciado, en el subdircetorio [docs](/docs/).

## Utils

Se agregaron algunos scripts de utilidad.

### Estimación de score

El uso de `evaluar.py --rapido` no permite el cálculo del score porque no hace la etapa de cuantización. Sin embargo, el cuello de botella de correr la versión no-rápida es el cálculo de accuracy sobre test, no la cuantización. Además, para el cálculo del score no se tiene en cuenta el accuracy, entonces si se asume que este requerimiento se va a cumplir, se puede obtener el score que daría ese modelo. Ejemplo con baseline:

```bash
uv run calc_score.py baseline_resnet56.onnx
```

Más aún, el cálculo de MACs y picos de activación depende de la arquitectura del modelo, no de sus pesos. El único que podría depender de los pesos es el archivo final por el cálculo de escalas al cuantizar. Aún así, si la diferencia en los pesos producidos utilizando el modelo sin entrenar es suficientemente baja, se puede hacer una buena estimación del score final sin necesidad de entrenar, directo desde el config. Ejemplo con baseline:

```bash
uv run calc_score.py resnet56
```

Como comparación de gaps en estimación de pesos finales, se tienen los siguientes casos:

config | archivo ONNX | peso estimado (kB) | peso real (kB) | gap pesos (%)
------ | ------------ | ------------------ | -------------- | -------------
`resnet56` | `baseline_resnet56.onnx` | 945 | 949 | 0.42
`mobilenetv2_gold_v1` | `mobilenetv2_gold_v1_ce_400.onnx` | 50.9 | 50.9 | 0
`mobilenetv2_v3` | `mobilenetv2_v3_ce_200.onnx` | 126.7 | 128 | 1.01

A partir de ellos se comprobó que las diferencias entre pesos y scores reales y estimados son de 3° cifra significativa. Esto permitió iterar sobre el diseño de las arquitecturas y poder determinar cuáles valía la pena entrenar.