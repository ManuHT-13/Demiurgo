# Progreso visible del entrenamiento del autoencoder

**Fecha:** 2026-11-25

## Qué se ha creado

Se añadieron mensajes inmediatos de preparación, dispositivo, tamaño de los splits, inicio de cada época y avance de batches de entrenamiento/validación. El intervalo de progreso se configura con `progress_interval_batches`; por defecto también se informa el primer batch. Los mensajes fuerzan `flush` para que aparezcan en la consola sin esperar al final de la época.

## Por qué (relación con el TFG)

El dataset completo contiene muchas imágenes y una época puede tardar. Mostrar actividad permite distinguir una ejecución en curso de una ejecución detenida sin cambiar el modelo, la función de pérdida ni el presupuesto del experimento.

## Archivos creados y modificados

- `src/demiurgo/training/train_3dshapes_autoencoder.py`: mensajes de estado y progreso durante entrenamiento y validación.
- `configs/config_3dshapes_autoencoder.yaml`: intervalo de progreso predeterminado de 100 batches.
- Copias de seguridad generadas: `.backups/src/demiurgo/training/train_3dshapes_autoencoder__2026-11-25_184116.py` y `.backups/configs/config_3dshapes_autoencoder__2026-11-25_184116.yaml`.
- Copia de seguridad de esta documentación antes de actualizar la verificación: `.backups/docs/2026-11-25-progreso-entrenamiento-autoencoder__2026-11-25_184237.md`.

## Cómo funciona

Al comenzar se imprime la ruta de imágenes; tras crear loaders se informa el dispositivo, el número de imágenes y batches por split. En cada época se imprime el primer batch, cada N batches y el último batch de entrenamiento y validación. Cada línea incluye MSE del batch y tiempo transcurrido. El archivo CSV también se inicializa y vacía a disco antes de empezar la primera época.

## Cómo ejecutarlo

```powershell
$env:PYTHONPATH = 'src'
python -m demiurgo.training.train_3dshapes_autoencoder --config configs/config_3dshapes_autoencoder.yaml
```

Para ajustar la frecuencia, modifica `training.progress_interval_batches` en la configuración. También puede iniciarse en modo reducido:

```powershell
python -m demiurgo.training.train_3dshapes_autoencoder --config configs/config_3dshapes_autoencoder.yaml --smoke
```

## Decisiones de diseño y supuestos

- No se cambia el orden de datos, la optimización ni los criterios del checkpoint.
- `flush=True` hace visibles los mensajes aunque la salida estándar esté almacenada en búfer.
- El primer batch se anuncia siempre para dar confirmación temprana; los siguientes respetan el intervalo configurable.

## Limitaciones y problemas conocidos

- La ejecución que ya estaba activa antes de este cambio no puede adoptar el nuevo código cargado en memoria. Se confirmó que seguía ejecutándose con PID 14648; no se interrumpió. Los mensajes se verán en ejecuciones nuevas.
- El smoke test sintético confirmó los mensajes de progreso y la generación de checkpoint, log y reconstrucciones. No se ejecutó una época completa con el dataset real, por lo que no se reportan resultados experimentales.
- `.backups/` continúa sin estar excluido por `.gitignore`.

## Siguientes pasos

1. Dejar finalizar la ejecución actual o detenerla manualmente en su terminal si no se desea esperar.
2. Para próximas ejecuciones, usar `--smoke` como comprobación rápida y luego iniciar el entrenamiento completo con el progreso visible.
