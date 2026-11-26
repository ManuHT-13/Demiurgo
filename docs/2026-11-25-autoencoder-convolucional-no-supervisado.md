# Autoencoder convolucional no supervisado para 3D Shapes

**Fecha:** 2026-11-25

## Qué se ha creado

Se integró un entrenamiento separado para el autoencoder convolucional de 64 dimensiones. Optimiza la reconstrucción con MSE y Adam, registra MSE de entrenamiento y validación por época, conserva el mejor checkpoint por validación y guarda una cuadrícula de originales y reconstrucciones. El split es reproducible y no estratificado; los factores latentes no intervienen en el split, la entrada, la pérdida ni la optimización.

## Por qué (relación con el TFG)

Este es el régimen no supervisado del estudio: aprende una representación comprimida a partir de las imágenes y permite estudiar posteriormente el embedding sin introducir las etiquetas de factores en el objetivo de entrenamiento.

## Archivos creados y modificados

- `src/demiurgo/models/conv_autoencoder.py`: modelo convolucional independiente ya presente en el espacio de trabajo; no se modificó.
- `tests/test_conv_autoencoder.py`: prueba del modelo ya presente; no se modificó.
- `src/demiurgo/data/shapes3d.py`: añade una opción opt-in para devolver únicamente imágenes; el comportamiento con etiquetas se mantiene por defecto.
- `src/demiurgo/training/train_3dshapes_autoencoder.py`: split por índices sin estratificación, loaders sin etiquetas, entrenamiento, registro, checkpoint y visualización.
- `configs/config_3dshapes_autoencoder.yaml`: hiperparámetros y rutas separadas del experimento.
- `tests/test_autoencoder_training.py`: prueba del modo sin etiquetas y persistencia reproducible del split.
- Copia de seguridad generada: `.backups/src/demiurgo/data/shapes3d__2026-11-25_181737.py`.

## Cómo funciona

El HDF5 contiene imágenes `uint8` con forma `(N, 64, 64, 3)`. El Dataset convierte cada imagen a `float32`, la reorganiza a `CHW` y la escala a `[0, 1]`, compatible con la Sigmoid de salida. El loader del autoencoder no devuelve etiquetas.

El split 70/15/15 se genera permutando índices con la semilla configurada. Sus metadatos se guardan en un NPZ propio; si el archivo existente no concuerda con la configuración, se produce un error explícito. No se lee el conjunto test durante el entrenamiento.

El modelo codifica la imagen en `z` de dimensión 64 y la decodifica sin conexiones skip. Se minimiza `MSE(x, decode(encode(x)))`. Cada época evalúa train y validación y el checkpoint `best_model.pt` se sustituye solo cuando baja la pérdida de validación.

Los checkpoints, logs y resultados están en rutas distintas a las de los experimentos supervisados. `--smoke` usa una época y limita el número de batches; guarda sus artefactos bajo subdirectorios `smoke/`.

La ResNet-18 supervisada no se reutiliza como encoder: sus bloques residuales, downsampling y salida clasificadora no corresponden a la pila de cuatro convoluciones transcrita para este autoencoder. El encoder solicitado permanece separado, por lo que las definiciones supervisadas no cambian.

## Cómo ejecutarlo

Desde la raíz del proyecto:

```powershell
$env:PYTHONPATH = 'src'
python -m demiurgo.training.train_3dshapes_autoencoder --config configs/config_3dshapes_autoencoder.yaml --smoke
python -m demiurgo.training.train_3dshapes_autoencoder --config configs/config_3dshapes_autoencoder.yaml
```

La primera orden es una comprobación corta con el dataset local; la segunda inicia el entrenamiento configurado de 50 épocas. Para ejecutar las pruebas:

```powershell
$env:PYTHONPATH = 'src'
python -m pytest -q tests/test_conv_autoencoder.py tests/test_autoencoder_training.py
```

## Decisiones de diseño y supuestos

- Se mantiene la arquitectura convolucional separada en lugar de modificar la ResNet-18 supervisada.
- El split no estratifica por factores para no usar indirectamente las etiquetas del dataset.
- Se mantiene el Dataset HDF5 perezoso; no se carga el tensor completo de imágenes en memoria.
- Adam usa `learning_rate: 0.001`, `latent_dim: 64` y batch size 64 por defecto. Se puede seleccionar `device: auto`, CPU o CUDA desde la configuración.
- `.backups/` no está excluido por `.gitignore`; conviene decidir si se añade antes de incluir las copias en Git. No se modificó `.gitignore`.

## Limitaciones y problemas conocidos

- La prueba de entrenamiento usa un HDF5 sintético y no constituye una evaluación de calidad sobre todas las imágenes de 3D Shapes.
- No se ejecutó el entrenamiento completo; la pérdida, duración y calidad de reconstrucción todavía no se han medido sobre el experimento real.
- `--smoke` escribe un checkpoint y figuras de diagnóstico, pero su pérdida parcial no debe interpretarse como resultado experimental.

## Siguientes pasos

1. Revisar la cuadrícula generada por `--smoke`.
2. Confirmar presupuesto de GPU/tiempo y ejecutar el entrenamiento completo.
3. Comparar embeddings, reconstrucción y métricas posteriores usando el mismo split por índices.
