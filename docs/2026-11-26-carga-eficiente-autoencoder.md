# Carga eficiente de 3D Shapes para el autoencoder

**Fecha:** 2026-11-26

## Qué se ha creado

Se sustituyó la lectura aleatoria imagen a imagen del HDF5 por una carga secuencial de `images` a un tensor `uint8` en RAM. Los DataLoaders indexan ese tensor, lo convierten a `CHW` float32 `[0, 1]` y no reciben etiquetas. Se mantiene una comprobación explícita de RAM disponible antes de reservar el dataset.

También se detuvo el proceso antiguo sin época completada para evitar que siguiera consumiendo recursos mientras se prepara una ejecución nueva.

## Por qué (relación con el TFG)

El HDF5 local usa compresión gzip y chunks `(15000, 4, 4, 1)`, que no son adecuados para leer aleatoriamente una imagen completa a la vez. La carga secuencial evita que cada muestra provoque accesos aleatorios repetidos a muchos chunks y permite alimentar al autoencoder desde memoria, manteniendo las mismas imágenes y el mismo split.

## Archivos creados y modificados

- `src/demiurgo/training/train_3dshapes_autoencoder.py`: carga completa de imágenes mediante el loader existente, Dataset en memoria sin etiquetas y mensajes con el tiempo/memoria de carga.
- `configs/config_3dshapes_autoencoder.yaml`: límite de memoria configurable de `0.6` de la RAM disponible.
- `tests/test_autoencoder_inmemory_dataset.py`: forma, dtype y normalización de imágenes sin etiquetas.
- Copias de seguridad generadas: `.backups/src/demiurgo/training/train_3dshapes_autoencoder__2026-11-26_181815.py` y `.backups/configs/config_3dshapes_autoencoder__2026-11-26_181815.yaml`.

## Cómo funciona

El script valida los metadatos de `images` y llama a `load_images_uint8`, que lee el array HDF5 completo en orden secuencial y comprueba el límite de RAM configurado. El dataset en memoria usa índices del split no estratificado ya guardado; los factores latentes no se leen para formar los batches ni para calcular la pérdida.

Las imágenes ocupan aproximadamente 5.5 GiB como `uint8` para 480.000 ejemplos. La máquina tenía aproximadamente 14.7 GiB de RAM libre al preparar este cambio; la comprobación se repite al ejecutar. Si no se cumple el margen configurado, el programa falla explícitamente en vez de empezar una ejecución con riesgo de agotar memoria.

Se conserva el presupuesto principal actualizado: todo train, hasta 10 épocas, 10.000 imágenes de validation por época, paciencia 3 y evaluación completa de validation al final.

## Cómo ejecutarlo

En una terminal nueva, desde la raíz del repositorio:

```powershell
python -m demiurgo.training.train_3dshapes_autoencoder --config configs/config_3dshapes_autoencoder.yaml
```

La consola indicará el tiempo requerido para cargar imágenes y la cantidad de RAM usada antes de empezar la primera época. No se lanzó aquí el entrenamiento real.

## Decisiones de diseño y supuestos

- Se reutiliza `load_images_uint8`, que ya comprueba la memoria disponible y solo accede al dataset `images`.
- Se conserva el conjunto completo de entrenamiento para no reducir la cobertura del manifold.
- `num_workers` permanece en cero: con el tensor en RAM no es necesario crear procesos Windows que puedan duplicar o copiar memoria.
- Se mantiene el archivo HDF5 original intacto; no se reescribe ni se crea una copia procesada persistente.

## Limitaciones y problemas conocidos

- La carga completa requiere alrededor de 5.5 GiB de RAM y añade un tiempo inicial de lectura/descompresión; ese tiempo se imprimirá en la nueva ejecución.
- La mejora de tiempo real no se ha medido todavía con las 480.000 imágenes completas.
- Se detuvo el proceso anterior (PID 22748), que llevaba más de 22 horas sin completar una época ni guardar un checkpoint.
- `.backups/` continúa sin estar excluido por `.gitignore`.

## Siguientes pasos

1. Abrir una terminal nueva y ejecutar el comando anterior.
2. Confirmar que la carga en RAM termina y revisar el tiempo reportado antes de dejar correr el entrenamiento.
3. Usar `training_log.csv` para medir la primera época y revisar el MSE de validation y las reconstrucciones.
