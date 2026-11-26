# Ajuste del presupuesto del autoencoder

**Fecha:** 2026-11-25

## Qué se ha creado

Se canceló el proceso que estaba entrenando 50 épocas. La configuración principal ahora conserva todo el split de entrenamiento, usa una muestra fija de 10.000 imágenes de validación por época, limita el entrenamiento a 10 épocas y detiene antes si la pérdida de validación no mejora durante tres épocas consecutivas. Si se usa la muestra reducida, al final se evalúa el mejor checkpoint sobre todo el split de validación.

## Por qué (relación con el TFG)

Mantener todas las imágenes de entrenamiento conserva cobertura del espacio de datos; reducir la validación repetida y permitir parada temprana limita el coste sin convertir la prueba rápida de 5.000 imágenes en el resultado principal. El límite de 10 épocas coincide con el presupuesto inicial de los experimentos supervisados, aunque la convergencia del autoencoder deberá comprobarse con sus pérdidas.

## Archivos creados y modificados

- `src/demiurgo/training/train_3dshapes_autoencoder.py`: evaluación final completa, parada temprana y métricas de épocas realizadas.
- `configs/config_3dshapes_autoencoder.yaml`: máximo de 10 épocas, validación de 10.000 muestras y paciencia 3.
- `tests/test_autoencoder_training_budget.py`: prueba del subconjunto de validación, parada temprana y evaluación final completa.
- Copias de seguridad generadas: `.backups/src/demiurgo/training/train_3dshapes_autoencoder__2026-11-25_193313.py` y `.backups/configs/config_3dshapes_autoencoder__2026-11-25_193313.yaml`.

## Cómo funciona

Se eligen las 10.000 imágenes de validación con una semilla fija y sin consultar factores. Su MSE selecciona el mejor checkpoint en cada época. Si no mejora durante tres épocas seguidas, el bucle termina. El checkpoint elegido se evalúa entonces una vez sobre las 72.000 imágenes de validación originales. El conjunto test no se usa.

Con 64 imágenes por batch, se mantienen 5.250 batches de entrenamiento por época; validation pasa de 1.125 batches por época a unos 157, más 1.125 batches de validación completa al final. El máximo baja de 50 a 10 épocas. El tiempo real depende del rendimiento del cargador HDF5 y del hardware.

## Cómo ejecutarlo

```powershell
python -m demiurgo.training.train_3dshapes_autoencoder --config configs/config_3dshapes_autoencoder.yaml
```

La configuración anterior de 50 épocas ya no está activa en el archivo principal. El proceso cancelado no se reanuda automáticamente; la nueva ejecución empieza desde cero y guardará métricas y checkpoints en las rutas configuradas.

## Decisiones de diseño y supuestos

- Se conserva todo train para no reducir la cobertura del manifold en el experimento principal.
- Se usa una muestra de validación fija para selección por época y una validación completa al final.
- Se usa paciencia 3 y máximo 10 épocas como presupuesto inicial comparable; no se afirma que 10 épocas basten hasta revisar la curva MSE.
- El proceso con PID 14648 se detuvo por solicitud del usuario. No se borraron su log ni otros artefactos.

## Limitaciones y problemas conocidos

- La parada temprana depende de una muestra de validación de 10.000 imágenes y puede no reflejar perfectamente mejoras pequeñas en el split completo.
- La evaluación completa final todavía añade una pasada de 72.000 imágenes.
- No se ha ejecutado una época real con la nueva configuración; solo se validará el control del flujo con datos sintéticos.
- `.backups/` continúa sin estar excluido por `.gitignore`.

## Siguientes pasos

1. Ejecutar el entrenamiento con la configuración principal actualizada.
2. Revisar `training_log.csv`, el checkpoint de mejor MSE y `reconstructions.png`.
3. Decidir si hace falta continuar más allá de 10 épocas según la curva de validación y el presupuesto acordado.
