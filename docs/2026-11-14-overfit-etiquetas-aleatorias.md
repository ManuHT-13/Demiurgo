# Prueba de overfit con etiquetas aleatorias

**Fecha:** 2026-11-14

Amplía el régimen aleatorio descrito en [Resultados y exportación del régimen aleatorio](2026-11-14-resultados-y-exportacion-aleatorias.md). Esta es una configuración nueva; no modifica ni sustituye los resultados de 336.000 muestras.

## Qué se ha creado

Se añadió una config de experimento con 512 imágenes de train elegidas de forma determinista del split original, 100 épocas y evaluación de la accuracy del train subset después de cada época. El runner compartido guarda también la accuracy online durante updates, para distinguirla de la medida final sobre todo el subset.

No se ejecutó el benchmark ni el entrenamiento. Por tanto, aún no hay un resultado de overfit ni se afirma que la accuracy vaya a alcanzar el 100%.

## Por qué (relación con el TFG)

La prueba comprueba si el encoder puede memorizar targets aleatorios al reducir el número de ejemplos. La validación y el test conservan las etiquetas correctas de `shape`; una accuracy alta en train y cercana al azar en esos splits sería la señal buscada de memorización sin generalización a `shape`.

## Archivos creados y modificados

- `configs/config_3dshapes_supervised_random_labels_overfit.yaml`: 512 muestras, batch 32, 100 épocas, semilla independiente para el subset y rutas nuevas de salida.
- `src/demiurgo/data/shapes3d.py`: selección/relectura atómica de índices de subset con metadatos de semilla y hash del train original.
- `src/demiurgo/training/train_3dshapes.py`: usa el subset solo en train, evalúa train contra sus targets tras cada época y registra accuracy online y post-época por separado. Val/test siguen completos y usan labels correctas.
- `tests/test_3dshapes_smoke.py`: comprueba tamaño, unicidad, pertenencia al split train y determinismo del subset.
- Copias de seguridad: `.backups/src/demiurgo/data/shapes3d__2026-11-14_201458.py`, `.backups/src/demiurgo/training/train_3dshapes__2026-11-14_201458.py` y `.backups/tests/test_3dshapes_smoke__2026-11-14_201458.py`.

## Cómo funciona

El split completo permanece en `data/processed/3dshapes_shape_split_seed42.npz` (70% train, 15% validación y 15% test). La muestra de 512 índices se guarda aparte en `data/processed/3dshapes_shape_train_subset_seed43_n512.npz`; el archivo se crea al ejecutar benchmark/train y se rechaza si sus metadatos no coinciden. Las targets aleatorias siguen viniendo de `data/processed/3dshapes_shape_random_train_labels_seed420.npz`, sin modificar el HDF5 ni las labels de validación/test.

El CSV tendrá `train_accuracy`, calculada tras el epoch completo sobre el subset, y `train_step_accuracy`, promedio de predicciones durante los updates. En este config la primera es la métrica para comprobar si se aproxima a 100% de aciertos contra los targets aleatorios. `train_eval_loss` y su tiempo también quedan separados. El coste del pase adicional se incluye en el benchmark y en la guardia del presupuesto.

ResNet-18 conserva el stem estándar usado en 3D Shapes, SGD, mixed precision y las mismas normalizaciones. El batch baja a 32 y el subset a 512; ambos reducen coste de iteración y hacen más viable memorizar targets aleatorios. La elección de 100 épocas es un presupuesto de prueba, no una garantía de alcanzar 100%.

## Cómo ejecutarlo

Desde la raíz del proyecto en PowerShell, primero mide el coste y confirma que el benchmark dice `Fits 60-minute budget: True`:

```powershell
$env:PYTHONPATH = 'src'
python -m demiurgo.training.train_3dshapes --config configs/config_3dshapes_supervised_random_labels_overfit.yaml --benchmark
```

Después ejecuta el entrenamiento:

```powershell
$env:PYTHONPATH = 'src'
python -m demiurgo.training.train_3dshapes --config configs/config_3dshapes_supervised_random_labels_overfit.yaml
```

El comando normal se niega a empezar si el benchmark estima que el presupuesto de 60 minutos se excederá. Al completar, el trainer evalúa test una vez y exporta los resultados a `results/3dshapes_resnet18_random_labels_overfit_512/`.

## Decisiones de diseño y supuestos

- Se conserva el split original y se submuestrea solo su partición train; no se crea un split nuevo.
- Se reutiliza el trainer común para los tres modos y se aísla este experimento en nuevas rutas de checkpoints, logs y resultados.
- No se cambia el tamaño de validación/test: las métricas de generalización siguen siendo comparables con los otros regímenes.

## Limitaciones y problemas conocidos

- No se midió el benchmark de esta config y no se ejecutó entrenamiento; duración y accuracy final están pendientes.
- El subset aleatorio puede contener una proporción de targets distinta de 25% por clase. Las etiquetas generadas en el conjunto train completo sí son reproducibles y balanceadas globalmente.
- Si 100 épocas no bastan para memorizar 512 ejemplos, primero se debe revisar `train_accuracy` frente a `train_step_accuracy`; después se puede reducir `train_sample_size` o aumentar épocas manteniendo el benchmark como gate de tiempo.
- Con el split aleatorio de la rejilla, validación/test miden principalmente interpolación entre combinaciones.
- `.backups/` no está excluido en `.gitignore`; conviene añadirlo antes de incluir las copias en Git.

## Siguientes pasos

Ejecutar el benchmark de la config y, solo si cabe en el presupuesto, correr las 100 épocas. Revisar si `train_accuracy` post-época se aproxima a 100% mientras validación/test permanecen alrededor del azar.