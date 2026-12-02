# E0. Preparación

**Fecha:** 2026-12-02 · **Tiempo:** ~2 min (lectura del h5 69 s, epoch de prueba 48 s)

## Limpieza del intento anterior

El intento anterior del hub es el commit `d9c57d9` de la rama `experiment/demiurge-hub` (mini CNN a 32×32, en CPU).

- **Borrado:** `results/stitching_small_cnn/` (probes.csv, stitching.csv, stitching_por_profundidad.png, test_accuracy.json). Estaba versionado: se recupera con `git checkout -- results/stitching_small_cnn`.
- **Conservado (no son carpetas de salidas):** `scripts/stitch_small_cnn.py`, `scripts/report_stitch_small_cnn.py`, `scripts/unpaired_small_cnn.py`, `src/demiurgo/analysis/stitching.py`, `src/demiurgo/analysis/unpaired.py`, `src/demiurgo/models/small_cnn.py`, `docs/2026-12-02-stitching-rotacion-blanqueada.md`, `interesting/resultado-rotacion-blanqueada.md` y su png.
- **No tocado (trabajo previo de `main`, no de este intento):** `experiments/` (checkpoints ResNet18, SimCLR, decoders), `results/` (3,1 GB, sobre todo manifold walk), `runs/`, `data/` (3dshapes.h5 y particiones), `configs/`, `docs/`, `.backups/`.

## Hardware

| | |
|---|---|
| GPU | GTX 1660 SUPER, 6 GB |
| CPU | Ryzen 5 3600, 12 hilos |
| RAM | 17 GB (≈5 GB libres al medir) |
| Python / torch | 3.13 / 2.13 + CUDA (`miniconda3/python.exe`, la base de conda) |

Detalle en `salidas/resultados/hardware.json`.

## Dimensionado

- **Epoch de prueba:** 48 s para 100.000 imágenes de 64×64 (CNN de 4 bloques, lote 256, fp16). La forma se aprende al 100% en la primera época.
- **Decisión:** resolución completa (64×64), pero **subconjunto de 120.000 imágenes** (25% de la rejilla), aleatorio uniforme con semilla 0: 100.000 de entrenamiento, 10.000 de anclas y 10.000 de evaluación, sin solapar. Las imágenes caben enteras en la GPU como `uint8` (1,5 GB), sin DataLoader.
- **Balance:** el peor cociente mínimo/máximo de cuentas por valor de un factor es 0,85 (en las particiones de 10.000). En entrenamiento es casi exacto.
- **Qué se recorta:** el 75% de la rejilla y las épocas (3 por encoder). Con la GPU no hace falta reducir la resolución ni el tamaño de red, que es lo que limitaba al intento anterior.
- **Estimación del plan:** E1 ~1 h (8 encoders + 14 decoders), E2 ~5 min, E3 ~20 min, E4 ~5 min, E5 ~15 min.

## Estructura

Todo lo nuevo está en `hub/`: `config.yaml` único, scripts `eN_*.py` con argparse, `salidas/` (datos, modelos, embeddings, sondas, resultados, figuras, logs) y `notas/`. Se ejecuta con `python e1_modelos.py` desde `hub/`. Los tiempos por fase se acumulan en `salidas/resultados/tiempos.csv`.

## Problemas

- `torch` solo está en la base de miniconda, no en el Python del sistema.
- Los dos `.md` del plan no estaban en la raíz; se guardaron desde el mensaje.
