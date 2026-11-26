# Perfil rápido de entrenamiento del autoencoder

**Fecha:** 2026-11-25

## Qué se ha creado

Se añadió una configuración rápida independiente: entrena tres épocas sobre 5.000 imágenes de train y valida con 1.000 imágenes. Ambos subconjuntos se seleccionan de forma reproducible a partir del split sin etiquetas. Los artefactos se guardan en rutas separadas del entrenamiento completo.

## Por qué (relación con el TFG)

El perfil permite probar el pipeline y observar si la reconstrucción empieza a aprender sin esperar a procesar cientos de miles de imágenes por época. Sus resultados son exploratorios y no sustituyen al entrenamiento completo ni deben usarse como resultados comparativos finales.

## Archivos creados y modificados

- `src/demiurgo/training/train_3dshapes_autoencoder.py`: permite seleccionar subconjuntos reproducibles de train y validación mediante semillas configurables.
- `configs/config_3dshapes_autoencoder_quick.yaml`: tres épocas, 5.000 imágenes de entrenamiento y 1.000 de validación.
- `tests/test_autoencoder_quick_profile.py`: reproducibilidad, pertenencia al split y validación de tamaños.
- Copia de seguridad generada: `.backups/src/demiurgo/training/train_3dshapes_autoencoder__2026-11-25_192036.py`.

## Cómo funciona

La configuración rápida reutiliza exactamente el split 70/15/15 por índices y luego elige sin reemplazo los subconjuntos train y validation con semillas separadas. No se consultan etiquetas. El entrenamiento completo conserva todos los índices cuando no se especifican tamaños de subconjunto. Los checkpoints, CSV y reconstrucciones del perfil rápido se guardan bajo el nombre `3dshapes_conv_autoencoder_quick`.

## Cómo ejecutarlo

```powershell
python -m demiurgo.training.train_3dshapes_autoencoder --config configs/config_3dshapes_autoencoder_quick.yaml
```

El perfil completo sigue disponible sin cambios:

```powershell
python -m demiurgo.training.train_3dshapes_autoencoder --config configs/config_3dshapes_autoencoder.yaml
```

## Decisiones de diseño y supuestos

- Se mantiene separado el perfil rápido para no reducir silenciosamente el presupuesto del experimento completo.
- Se eligieron 5.000/1.000 muestras y tres épocas como punto de partida para una prueba breve, no como presupuesto científicamente validado.
- Los subconjuntos se regeneran determinísticamente desde las semillas; no se usan etiquetas ni se estratifica por factores.

## Limitaciones y problemas conocidos

- El perfil rápido mide entrenamiento sobre una fracción pequeña del conjunto; sus pérdidas y reconstrucciones no son directamente comparables con el entrenamiento completo.
- Una ejecución ya iniciada no adopta cambios de código o configuración. No se interrumpió el proceso activo del perfil completo.
- La duración sigue dependiendo del hardware y de la lectura HDF5; se debe usar el progreso por batches para medir el tiempo real.
- `.backups/` continúa sin estar excluido por `.gitignore`.

## Siguientes pasos

1. Detener manualmente el entrenamiento completo si no se desea esperar a que finalice.
2. Ejecutar el perfil rápido y revisar `reconstructions.png` y las pérdidas registradas.
3. Decidir el presupuesto del entrenamiento completo con tiempos medidos y el objetivo experimental.
