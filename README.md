# Demiurgo
Exploración de la hipótesis del manifold a través de Deep Learning y generación de imágenes de máxima activación en CNNs.

# Instalación
Para instalar el entorno de Conda.
- conda env create -f environment.yml

Para instalar bibliotecas que no estuviesen en el entorno.
- pip install requirements.txt

Una sola vez, dentro del entorno, instalar el proyecto:
- pip install -e . --no-deps

Los scripts se ejecutan desde la raíz del proyecto, por ejemplo:
- python src/demiurgo/data/sample_dataset.py 50000
- python src/demiurgo/training/train_simclr.py --config configs/config_3dshapes_simclr_n50000.yaml
- python scripts/walk_3dshapes.py --config configs/config_3dshapes_manifold_walk.yaml
- python scripts/prune_3dshapes.py --config configs/config_3dshapes_prune.yaml
- python scripts/factors_3dshapes.py --config configs/config_3dshapes_prune.yaml

Para entrenar con varias semillas, cambia training.seed y deja fija data.split.seed.
Usa un experiment_name y rutas de output distintos en cada una.

El manifold walk (src/demiurgo/analysis) necesita un decoder ya entrenado. Sus
resultados se ven en notebooks/manifold_walk.ipynb.
La explicación está en docs/2026-12-01-manifold-walk-y-poda.md.
