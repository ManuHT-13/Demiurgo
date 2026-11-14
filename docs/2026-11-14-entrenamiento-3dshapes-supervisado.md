# Entrenamiento supervisado en 3D Shapes

**Fecha:** 2026-11-14

## Qué se ha creado

Se añadió una ruta reproducible para descargar e inspeccionar 3D Shapes, cargar imágenes HDF5 bajo demanda, convertir un factor latente configurable a índices de clase y entrenar ResNet-18 desde cero. El factor predeterminado es `shape`.

El dataset no está descargado en el proyecto. Por tanto, no se ha inspeccionado un HDF5 local ni se ha ejecutado la descarga.

## Por qué (relación con el TFG)

Este experimento implementa el régimen supervisado con etiquetas correctas que servirá de referencia para comparar los otros objetivos del TFG. El índice de split queda guardado para que los regímenes con etiquetas aleatorias, ruido o entrenamiento no supervisado puedan reutilizar exactamente las mismas muestras.

## Archivos creados y modificados

- `scripts/download_3dshapes.py`: descarga el objeto oficial sin sobrescribir archivos existentes.
- `src/demiurgo/data/shapes3d.py`: inspección de estructura y rangos, codificación del factor, split estratificado y Dataset HDF5 perezoso.
- `src/demiurgo/training/train_3dshapes.py`: entrenamiento, validación, evaluación por clase y guardado de métricas/checkpoints.
- `configs/config_3dshapes_supervised.yaml`: hiperparámetros y rutas del experimento.
- `tests/test_3dshapes_smoke.py`: prueba sintética del loader, persistencia del split, paso de optimización y métricas de ResNet-18.
- `pyproject.toml` y `requirements.txt`: incorporan `h5py`.
- Copias de seguridad generadas: `.backups/pyproject__2026-11-14_182649.toml`, `.backups/requirements__2026-11-14_182649.txt` y `.backups/docs/2026-11-14-entrenamiento-3dshapes-supervisado__2026-11-14_183808.md`.

## Cómo funciona

La búsqueda local no encontró `3dshapes.h5` ni un loader de 3D Shapes. El README del repositorio oficial describe `images` con forma `(480000, 64, 64, 3)` y tipo `uint8`, y `labels` con forma `(480000, 6)` y tipo `float64`. Describe seis factores: `floor_hue`, `wall_hue`, `object_hue`, `scale`, `shape` y `orientation`. Sus valores son, respectivamente, 10, 10, 10, 8, 4 y 15 niveles; `shape` toma `[0, 1, 2, 3]`, y `orientation` cubre `[-30, 30]`. Estos son datos leídos de la documentación oficial, no de un archivo local.

El factor se codifica ordenando sus valores únicos y asignando índices contiguos desde cero. Por defecto, `shape` produce cuatro clases. La inspección posterior a la descarga comprobará la forma, el tipo de imágenes y los valores observados de cada columna.

El split es estratificado por factor, con 70% train, 15% validación y 15% test, semilla 42. Las tres listas de índices y sus metadatos se guardan en `data/processed/3dshapes_shape_split_seed42.npz`. Si los metadatos no coinciden al reutilizarlo, el programa falla en vez de regenerar silenciosamente otro split. Los otros regímenes deben apuntar al mismo archivo de split y conservar el mismo factor, semilla y proporciones.

El tensor completo de imágenes ocupa `480000 × 64 × 64 × 3 = 5.898.240.000` bytes (aproximadamente 5,49 GiB) una vez descomprimido. En la medición del equipo había 31,71 GiB de RAM total y 14,69 GiB libres. Aunque cargarlo entero podría caber en esa medición, se eligió lectura por índice con HDF5 y handles independientes por worker para reducir la reserva fija de memoria y dejar margen a PyTorch, al sistema operativo y a otros procesos.

Se reutiliza `get_resnet18` de `src/demiurgo/models/resnet.py`: esa definición ya usa convolución inicial 3×3 con stride 1 y elimina el max-pooling inicial para imágenes pequeñas. Para entradas de 64×64 no hace falta otra modificación arquitectónica. El clasificador se configura con el número de valores del factor y `pretrained: false`.

La normalización inicial usa media y desviación estándar 0,5 por canal, por lo que transforma aproximadamente `[0, 1]` a `[-1, 1]`. Es una elección fija de configuración, no una estadística medida de 3D Shapes. La accuracy global se registra en cada época; el informe final guarda accuracy global y por clase en validación y, en un entrenamiento completo, también en test. Test no se evalúa durante la selección del checkpoint.

## Cómo ejecutarlo

La fuente consultada es el repositorio oficial [google-deepmind/3d-shapes](https://github.com/google-deepmind/3d-shapes), cuyo README remite al bucket [Google Cloud Storage 3d-shapes](https://console.cloud.google.com/storage/browser/3d-shapes). No se descargó el archivo durante este trabajo.

Tras decidir descargarlo, desde la raíz del proyecto:

```powershell
python scripts/download_3dshapes.py
python -m pip install -e .
python -m demiurgo.training.train_3dshapes --config configs/config_3dshapes_supervised.yaml --inspect-only
```

La descarga se guarda en `data/raw/3dshapes.h5`; el script se niega a sobrescribir un destino ya existente. La inspección real del HDF5 se realiza después de descargarlo. Para un smoke test pequeño sobre ese archivo:

```powershell
python -m demiurgo.training.train_3dshapes --config configs/config_3dshapes_supervised.yaml --smoke
```

`--smoke` usa hasta 32 muestras de train y validación, entrena una época y no evalúa test. Para el entrenamiento completo, sin `--smoke`:

```powershell
python -m demiurgo.training.train_3dshapes --config configs/config_3dshapes_supervised.yaml
```

La prueba automatizada con HDF5 sintético se ejecuta desde Windows con:

```powershell
$env:PYTHONPATH = 'src'
python -m pytest -q -s tests/test_3dshapes_smoke.py
```

El checkpoint incluye estado del modelo, configuración, semilla y factor; los logs y métricas se escriben en las rutas de `output` del YAML.

## Decisiones de diseño y supuestos

- El split se estratifica por el factor elegido, no por una partición oficial: el dataset no proporciona una.
- La lectura por demanda evita mantener las 480.000 imágenes descomprimidas en RAM.
- La prueba automatizada crea un HDF5 diminuto sintético; no usa ni modifica datos crudos.
- El factory de ResNet existente se reutiliza sin cambiarlo y el modelo se inicializa desde cero.
- `data/raw/` ya está excluido por `.gitignore`. `.backups/` no está excluido: conviene añadirlo a `.gitignore` antes de incluir cambios en Git, pero no se modificó esa regla en esta tarea.

## Limitaciones y problemas conocidos

- No se pudo comprobar el contenido de un HDF5 local porque el dataset no está descargado. Los rangos indicados arriba proceden del README oficial; `--inspect-only` permitirá verificar los valores reales después de la descarga.
- No se ejecutó la descarga ni el entrenamiento completo.
- El test focal con HDF5 sintético terminó con `1 passed, 1 warning in 5.46s`. El aviso procede de que el plugin de `anyio` importa el alias `CallSpec2`, que pytest 9 marca como obsoleto; no hizo fallar la prueba.
- El smoke test automatizado usa datos sintéticos; no sustituye al smoke test solicitado con imágenes reales de 3D Shapes.
- No se estimó la duración del entrenamiento completo. Se detectó una NVIDIA GeForce RTX 5060 Laptop GPU, pero hay que confirmar que se usará esa GPU y acordar épocas y presupuesto de tiempo antes de lanzarlo.
- Los archivos `.npz` de split en `data/processed/` no están actualmente cubiertos por una regla de `.gitignore`.

## Siguientes pasos

1. Confirmar si se autoriza descargar `3dshapes.h5` con el script incluido.
2. Tras la descarga, ejecutar `--inspect-only` y comprobar las formas y rangos reales.
3. Ejecutar el smoke test con una pequeña porción de las imágenes reales y revisar la salida antes de cualquier entrenamiento largo.
4. Confirmar GPU, número de épocas y tiempo máximo disponible para el entrenamiento completo.