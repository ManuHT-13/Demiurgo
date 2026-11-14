# Optimización y entrenamiento de 3D Shapes

**Fecha:** 2026-11-14

Esta iteración amplía el trabajo inicial documentado en [Entrenamiento supervisado en 3D Shapes](2026-11-14-entrenamiento-3dshapes-supervisado.md).

## Qué se ha creado

Se cambió el entrenamiento a lectura secuencial de `images` desde HDF5 en un tensor `uint8` de CPU compartido por los datasets. Cada batch se convierte a `float32` y se normaliza al transferirse a CUDA. Se añadió un modo benchmark que mide train y validación por batches, informa progreso cada 20 batches y estima una época completa.

El entrenamiento completo de 10 épocas se inició tras la medición, porque la estimación conservadora fue inferior a 60 minutos. En el momento de redactar este documento se habían completado dos épocas; el entrenamiento y la evaluación final de test aún no habían terminado.

## Por qué (relación con el TFG)

El cambio elimina lecturas aleatorias repetidas del HDF5 durante cada época y evita la creación de workers que estaban bloqueados en Windows. Mantiene el split fijo para que las comparaciones posteriores entre regímenes usen las mismas muestras.

## Archivos creados y modificados

- `src/demiurgo/data/shapes3d.py`: preflight de RAM, carga secuencial del tensor de imágenes `uint8` y Dataset sobre memoria.
- `src/demiurgo/training/train_3dshapes.py`: transferencia y normalización en CUDA, progreso por batches, benchmark, guardia de tiempo, logging por época y evaluación final de test.
- `src/demiurgo/models/resnet.py`: nuevo parámetro `small_input`; se conserva el comportamiento CIFAR por defecto y se permite el stem estándar en 64×64.
- `configs/config_3dshapes_supervised.yaml`: batch 128, `num_workers: 0`, 10 épocas, límite 60 minutos y límites del benchmark.
- `tests/test_3dshapes_smoke.py`: comprueba carga en memoria, imágenes `uint8` y el stem estándar.
- Copias de seguridad de esta iteración: `.backups/src/demiurgo/data/shapes3d__2026-11-14_190345.py`, `.backups/src/demiurgo/training/train_3dshapes__2026-11-14_190345.py`, `.backups/src/demiurgo/models/resnet__2026-11-14_190345.py`, `.backups/configs/config_3dshapes_supervised__2026-11-14_190345.yaml` y `.backups/tests/test_3dshapes_smoke__2026-11-14_190345.py`.

El archivo `data/raw/3dshapes.h5` no se modificó.

## Cómo funciona

La medición de memoria dio 15,3 GiB de RAM libre y 6,88 GiB de VRAM libre (7,96 GiB total). El tensor de imágenes `uint8` ocupa 5.898.240.000 bytes, aproximadamente 5,49 GiB, así que cabe en RAM con margen. No se carga todo el tensor en VRAM: se transfieren batches, se convierten a `float32` y se normalizan allí. El loader usa batch 128 y `num_workers=0`; en Windows evita duplicar el tensor de varios GiB en procesos hijos.

El smoke anterior se había quedado esperando datos en `DataLoader._get_data` con `num_workers=2`. Se interrumpió con Ctrl-C; no se reutilizaron sus salidas como resultados.

Se reutiliza ResNet-18 desde cero (`weights=None`). Para 64×64 se mantiene el stem estándar de torchvision: convolución 7×7 con stride 2 y max-pooling inicial. Frente a la variante CIFAR del proyecto (convolución 3×3, stride 1 y sin max-pooling), reduce antes la resolución espacial y el cómputo. La única adaptación de tarea es una cabeza de cuatro clases para `shape`.

El split es estratificado y persistente: 70% train, 15% validación y 15% test, semilla 42, en `data/processed/3dshapes_shape_split_seed42.npz`. El dataset contiene todas las combinaciones de factores; por ello, un split aleatorio mezcla combinaciones vecinas y mide sobre todo interpolación. No se implementó un split alternativo.

El benchmark real en RTX 5060 Laptop midió 50 batches de train en 1,31 s y 20 batches de validación en 0,224 s. La carga secuencial de las imágenes tardó 26,29 s. Extrapoló a 68,81 s de train y 6,31 s de validación por época, 75,12 s por época completa. Incluyendo 10 épocas, carga inicial y una evaluación final estimada de test, el total proyectado fue 783,78 s (13,1 min), dentro del máximo de 60 min.

La primera época completa tardó 66,20 s (59,38 s train y 6,82 s validación): train loss 0,1132, train accuracy 95,36%, val loss 0,00144 y val accuracy 100%. La segunda época tardó 65,89 s; train loss 0,000398, val loss 0,000771 y val accuracy 100%. La validación fue 100% en las cuatro clases en ambas épocas. Estos valores son resultados observados de validación, no test.

El CSV `runs/3dshapes_resnet18_supervised_shape/logs/training_log.csv` guarda por época train loss, val loss, val accuracy global, train accuracy, tiempos y una columna de val accuracy para cada clase. Los checkpoints guardan configuración, semilla y métricas de validación. El test no se usa durante entrenamiento ni selección del mejor checkpoint; su evaluación se ejecuta una sola vez después de las 10 épocas.

## Cómo ejecutarlo

El benchmark medido se puede repetir con:

```powershell
$env:PYTHONPATH = 'src'
python -m demiurgo.training.train_3dshapes --config configs/config_3dshapes_supervised.yaml --benchmark
```

El entrenamiento completo requiere primero un benchmark guardado y se inicia con:

```powershell
$env:PYTHONPATH = 'src'
python -m demiurgo.training.train_3dshapes --config configs/config_3dshapes_supervised.yaml
```

## Decisiones de diseño y supuestos

- Se conserva el factor `shape`, el split 70/15/15 y la semilla 42 del trabajo anterior.
- Se mantiene el batch 128 porque el benchmark corrió correctamente con CUDA y 7,96 GiB de VRAM.
- El máximo de 60 minutos incluye la época de validación, la carga inicial y una estimación de la única evaluación test.
- La extrapolación se basa en 50 batches de entrenamiento y 20 de validación; se contrasta con el tiempo real de las primeras épocas.
- `.backups/` continúa sin estar excluido en `.gitignore`; conviene añadirlo antes de incluir los backups en Git.

## Limitaciones y problemas conocidos

- El benchmark extrapola el tiempo de batches medidos; el throughput puede cambiar por temperatura, frecuencia GPU, procesos concurrentes o variación de E/S.
- El 100% de validación con split aleatorio no demuestra generalización a combinaciones de factores no vistas.
- El entrenamiento completo seguía en curso al redactar esta nota; las épocas posteriores, checkpoint final y evaluación test aún no se habían verificado.
- El smoke anterior con workers HDF5 se interrumpió; el test sintético actualizado pasó (`1 passed`).
- El test real aún no se había evaluado.

## Siguientes pasos

1. Dejar finalizar las 10 épocas y comprobar que el checkpoint final y el CSV tienen 10 registros.
2. Revisar la métrica final de test y conservarla separada de las métricas de validación.
3. Interpretar la exactitud junto con la limitación de interpolación del split aleatorio.