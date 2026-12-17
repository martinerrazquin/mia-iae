# Inteligencia Artificial Embebida - TP final

Repositorio para TP final de IA Embebida - Maestría en Inteligencia Artificial (FIUBA).

## Documentación

Los documentos relativos al desarrollo del trabajo se encuentran, junto con el enunciado, en el subdircetorio [docs](/docs/).

Los resultados (output de `evaluar.py` sobre test) de los principales modelos se pueden encontrar en el subdir [resultados](/resultados/). Estos están en formato JSON, aunque son simples y resultan fáciles de leer al ojo humano.

Parte del material y resultados intermedios generados durante el desarrollo del trabajo se pueden encontrar en el subdir de [artefactos](/artifacts2/).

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


## Entregas Finales

Los ONNX correspondientes a entregas finales se pueden encontrar en el subdirectorio [salidas/entrega_final](/salidas/entrega_final/).
Los identificadores de cada uno son:

* **bronce** y **plata**: `uib_wide_p6_kd50.onnx` (alias `plata.onnx`)
* **oro**: `uib_gold_v1_ce_200_LR0.05_fdf10_padreflect_cutout8p0.25.onnx` (alias `oro.onnx`)

Ambos se pueden reproducir desde el [Notebook exportado de Colab](/IAE_training_pruning_v2.ipynb). El modelo de oro es un entrenamiento desde 0, sin KD. El modelo de bronce/plata es el resultado de un pruning iterativo con self-KD para recuperación de performance desde el modelo `uib_v2d_wide_ce_300_LR0.05_fdf10_padreflect_cutout8p0.5_drop0.1.onnx`.

La frontera de Pareto aproximada es la siguiente:

![](figures/pareto_competition.png)

Aunque puede resultar más fácil de leer el siguiente gráfico:

![](figures/pareto_accuracy.png)
