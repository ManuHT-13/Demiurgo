# Exportación de resultados de 3D Shapes

**Fecha:** 2026-11-14

## Qué se ha creado

Se añadió `scripts/export_3dshapes_results.py` para convertir las métricas finales y el log ya existentes en archivos de presentación bajo `results/`. El exportador no carga el checkpoint, no abre el HDF5 y no vuelve a evaluar el conjunto de test.

## Por qué (relación con el TFG)

Organiza los resultados del régimen supervisado en la estructura de `results/` que usa el proyecto, de modo que curvas, métricas agregadas y resultados por clase puedan consultarse junto a los resultados de otras arquitecturas/regímenes.

## Archivos creados y modificados

- `scripts/export_3dshapes_results.py`: lee el JSON final y el CSV por época y genera los artefactos de resultados.
- `results/3dshapes_resnet18_supervised_shape/final_metrics.json`: copia estructurada de las métricas de train/validación/test y del benchmark.
- `results/3dshapes_resnet18_supervised_shape/training_log.csv`: diez filas de métricas por época.
- `results/3dshapes_resnet18_supervised_shape/figures/training_curves.png`: loss y accuracy de train y validación.
- `results/3dshapes_resnet18_supervised_shape/figures/class_accuracy.png`: accuracy por clase en validación y test.
- `results/3dshapes_resnet18_supervised_shape/figures/confusion_matrix.png`: matriz normalizada del test.
- `results/3dshapes_resnet18_supervised_shape/figures/classification_report.txt`: métricas globales y por clase.

No se modificaron archivos existentes ni el dataset; por tanto, no se necesitó generar una copia de seguridad en esta tarea.

## Cómo funciona

El CSV y el JSON se leen desde `runs/3dshapes_resnet18_supervised_shape/logs/`. La matriz de confusión se reconstruye únicamente cuando cada clase tiene `correct == support`; en este resultado las cuatro clases cumplen esa condición, por lo que todas las muestras están en la diagonal y las celdas fuera de ella son cero. El reporte deja constancia de que la matriz deriva de esos agregados y no de volver a ejecutar inferencia.

## Cómo ejecutarlo

Desde la raíz del proyecto en PowerShell:

```powershell
$env:PYTHONPATH = 'src'
python scripts/export_3dshapes_results.py
```

Se pueden cambiar las rutas de origen o destino con `--metrics`, `--training-log` y `--output-dir`.

## Decisiones de diseño y supuestos

- Se reutiliza el formato de resultados del pipeline previo, pero se crea una carpeta propia para 3D Shapes.
- No se genera precision/recall/F1 porque esos valores no se guardaron y no se pueden reconstruir solo con accuracy por clase.
- La matriz se escribe solo si los conteos agregados permiten conocer exactamente todas sus celdas.

## Limitaciones y problemas conocidos

- Las figuras reflejan el split aleatorio estratificado 70/15/15; al ser el dataset una rejilla completa, el resultado mide principalmente interpolación.
- No se guardó ni regeneró una matriz basada en predicciones individuales: se derivó de conteos agregados perfectos.
- Las métricas fuente y los checkpoints originales siguen en `runs/` y `experiments/`; `results/` contiene copias de presentación.

## Siguientes pasos

Reutilizar el exportador con otros experimentos adaptando rutas solo si sus columnas y esquema de métricas coinciden. Para resultados con errores de clasificación, guardar la matriz de confusión durante la evaluación original antes de exportar.