# Resultados finales de 3D Shapes

**Fecha:** 2026-11-14

Complementa [Optimización y entrenamiento de 3D Shapes](2026-11-14-optimizacion-y-entrenamiento-3dshapes.md), que describía el experimento mientras seguía ejecutándose.

## Qué se ha completado

Terminó el entrenamiento supervisado de ResNet-18 desde cero, con el factor `shape`, semilla 42, batch 128, `num_workers=0` y 10 épocas en CUDA. El archivo HDF5 no se modificó.

La medición real acumulada de las diez épocas fue 751,58 s para train y validación. La última época tardó 80,79 s: train loss 0,000526, val loss 0,000384 y val accuracy 100%.

## Resultados

- Validación: 100% (72.000/72.000), con 100% en cada clase (18.000 muestras por clase).
- Test, evaluado una vez al final: 100% (72.000/72.000), con 100% en cada clase (18.000 por clase) y loss 0,001429.
- El CSV contiene diez filas de épocas y una columna de accuracy de validación por cada clase.
- El checkpoint `best_model.pt` corresponde a la época 1; `last_model.pt` corresponde a la época 10. El criterio de mejor checkpoint fue accuracy de validación y, al ser 100% en todas las épocas, la primera época quedó como mejor por la comparación estricta `>`.

El split es 70% train, 15% validación y 15% test, estratificado por `shape`, con semilla fija. Como el dataset es una rejilla completa de factores, este split aleatorio mide principalmente interpolación entre combinaciones, no generalización a combinaciones no vistas.

## Dónde están los archivos

- Modelo con mejor accuracy de validación: `experiments/3dshapes_resnet18_supervised_shape/checkpoints/best_model.pt`.
- Estado de la época 10: `experiments/3dshapes_resnet18_supervised_shape/checkpoints/last_model.pt`.
- Métricas finales de validación y test: `runs/3dshapes_resnet18_supervised_shape/logs/final_metrics.json`.
- Loss, accuracy y tiempos de cada época: `runs/3dshapes_resnet18_supervised_shape/logs/training_log.csv`.
- Benchmark de rendimiento: `runs/3dshapes_resnet18_supervised_shape/logs/benchmark/runtime_estimate.json`.
- Índices de split reutilizables: `data/processed/3dshapes_shape_split_seed42.npz`.

Los checkpoints incluyen estado del modelo, configuración, semilla, factor, nombres/valores de clase y métricas de validación. No se generaron figuras ni archivos en `results/` para este experimento.

## Scripts y archivos que conviene conocer

- `scripts/download_3dshapes.py`: descarga el HDF5 oficial; rechaza sobrescribir un destino existente. Ya no hace falta volver a ejecutarlo.
- `src/demiurgo/data/shapes3d.py`: inspecciona el HDF5, lee/codifica factores, crea o reutiliza el split, comprueba RAM y carga imágenes `uint8` en memoria.
- `src/demiurgo/models/resnet.py`: factory compartida de ResNet-18. Para este experimento se eligió el stem estándar de torchvision con `small_input=False`; el default de CIFAR no cambia.
- `src/demiurgo/training/train_3dshapes.py`: entrypoint del experimento. `--inspect-only` inspecciona los datos, `--benchmark` mide throughput sin entrenar diez épocas, y sin flags realiza entrenamiento y evaluación final de test.
- `configs/config_3dshapes_supervised.yaml`: factor, split, batch, seed, optimizador, épocas, tiempo máximo y rutas de salida.
- `tests/test_3dshapes_smoke.py`: test unitario con un HDF5 diminuto sintético; no es una evaluación del dataset real.
- `src/demiurgo/data/prepare_dataset.py` y `src/demiurgo/training/train_supervised.py`: pipeline anterior de CIFAR. No son los entrypoints de 3D Shapes.

Para repetir intencionalmente este entrenamiento, desde la raíz del proyecto:

```powershell
$env:PYTHONPATH = 'src'
python -m demiurgo.training.train_3dshapes --config configs/config_3dshapes_supervised.yaml
```

Este comando vuelve a escribir el CSV y los checkpoints principales, así que no debe ejecutarse solo para consultar resultados existentes.

## Limitaciones

La accuracy perfecta debe interpretarse junto con la estructura del dataset y el split aleatorio: no demuestra extrapolación a regiones de la rejilla excluidas del entrenamiento. El `best_model.pt` es de la época 1 por el criterio de accuracy; `last_model.pt` preserva la época final. Los resultados se pueden reproducir desde la configuración y semilla guardadas en los checkpoints.