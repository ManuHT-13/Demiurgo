# Resultados y exportación del régimen aleatorio

**Fecha:** 2026-11-14

Esta nota amplía [Resultados finales de 3D Shapes](2026-11-14-resultados-finales-3dshapes.md) y [Exportación de resultados de 3D Shapes](2026-11-14-exportacion-resultados-3dshapes.md).

## Qué se ha creado

Se configuraron destinos distintos de `results/` para el régimen supervisado correcto y el supervisado con etiquetas aleatorias. El trainer compartido ahora invoca automáticamente el exportador después de guardar `final_metrics.json`; el benchmark no exporta resultados finales.

La carpeta `results/3dshapes_resnet18_supervised_shape/` existente se regeneró desde su JSON y CSV guardados para mantener el mismo formato. También se creó `results/3dshapes_resnet18_supervised_random_labels_shape/` con artefactos del entrenamiento aleatorio ya completado.

## Por qué (relación con el TFG)

Esta comparación evalúa si un ResNet-18 entrenado con targets aleatorios puede aprender `shape` frente a los targets correctos. Ambas corridas comparten exactamente los índices de split, el modelo, la semilla de inicialización y los hiperparámetros; solo cambia el target usado para optimizar train.

## Archivos creados y modificados

- `configs/config_3dshapes_supervised.yaml`: destino de resultados del régimen correcto.
- `configs/config_3dshapes_supervised_random_labels.yaml`: destino del régimen aleatorio.
- `src/demiurgo/training/train_3dshapes.py`: ejecuta el exportador tras la evaluación final y el guardado de métricas.
- `scripts/export_3dshapes_results.py`: etiqueta explícitamente las curvas y reportes del modo `random_train`.
- `results/3dshapes_resnet18_supervised_random_labels_shape/`: `final_metrics.json`, `training_log.csv` y figuras/reporte en `figures/`.
- Copias de seguridad: `.backups/src/demiurgo/training/train_3dshapes__2026-11-14_200611.py`, `.backups/configs/config_3dshapes_supervised__2026-11-14_200611.yaml`, `.backups/configs/config_3dshapes_supervised_random_labels__2026-11-14_200611.yaml` y `.backups/scripts/export_3dshapes_results__2026-11-14_200611.py`.

## Cómo funciona

El generador guarda targets aleatorios balanceados y reproducibles solo para los índices train en `data/processed/3dshapes_shape_random_train_labels_seed420.npz`. El split estratificado común permanece en `data/processed/3dshapes_shape_split_seed42.npz`. Validación y test conservan las etiquetas correctas de `shape`; los datos crudos no se modifican.

El entrenamiento completó diez épocas en CUDA. El benchmark había estimado 12,6 minutos para entrenamiento y test, con carga incluida. La validación y el test finales obtuvieron 25% global (18.000/72.000), con accuracy por clase `shape=0: 0%`, `shape=1: 0%`, `shape=2: 0%` y `shape=3: 100%`. El train accuracy, medido contra targets aleatorios, terminó en 25,17%. Estos resultados indican rendimiento de azar para `shape` en esta corrida; no demuestran que se haya memorizado el conjunto de targets aleatorios.

El mejor checkpoint se selecciona por accuracy de validación. Al empatar todas las épocas en 25%, se conserva la época 1 en `best_model.pt`; `last_model.pt` corresponde a la época 10.

Las curvas y el reporte se generan a partir de los CSV/JSON ya guardados. La matriz aleatoria no se crea: los agregados por clase no revelan a qué clases se asignaron las predicciones incorrectas. No se volvió a evaluar test para intentar reconstruirla. En el régimen correcto sí se conserva la matriz, pues todas las clases tuvieron `correct == support` y por tanto es exactamente diagonal.

## Cómo ejecutarlo

Desde la raíz del proyecto, el mismo trainer se configura por régimen:

```powershell
$env:PYTHONPATH = 'src'
python -m demiurgo.training.train_3dshapes --config configs/config_3dshapes_supervised.yaml
python -m demiurgo.training.train_3dshapes --config configs/config_3dshapes_supervised_random_labels.yaml
```

Al completar cada entrenamiento, se exporta automáticamente al `results_dir` definido en su config. Para exportar manualmente desde métricas existentes, sin entrenar ni evaluar test:

```powershell
$env:PYTHONPATH = 'src'
python scripts/export_3dshapes_results.py --metrics runs/3dshapes_resnet18_supervised_random_labels_shape/logs/final_metrics.json --training-log runs/3dshapes_resnet18_supervised_random_labels_shape/logs/training_log.csv --output-dir results/3dshapes_resnet18_supervised_random_labels_shape
```

## Decisiones de diseño y supuestos

- Se conserva un solo trainer común, evitando duplicar lógica de split, carga en RAM, checkpointing y test.
- La exportación corre después de la única evaluación final de test, no durante `--benchmark`.
- Los artefactos de presentación se mantienen separados de `runs/` y `experiments/`, que siguen siendo la fuente de logs y checkpoints.

## Limitaciones y problemas conocidos

- Accuracy por clase no basta para reconstruir una matriz de confusión cuando hay errores; se requiere haber guardado la matriz al realizar la evaluación original.
- El test aleatorio mide clasificación con etiquetas correctas, mientras que los targets aleatorios se aplican exclusivamente a train.
- La accuracy de 25% debe interpretarse considerando el split aleatorio de una rejilla completa, que mide principalmente interpolación.
- `.backups/` sigue sin estar excluido en `.gitignore`; conviene añadirlo antes de incluir esas copias en Git.

## Siguientes pasos

Comparar la fila de test de `final_metrics.json` entre `correct` y `random_train`, manteniendo las advertencias del split aleatorio. Para futuras corridas con errores, guardar la matriz de confusión en el evaluador original antes de exportar.