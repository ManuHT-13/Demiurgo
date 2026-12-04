import argparse
import io
import json
import time

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

from comun import RAIZ, apuntar_tiempo, cargar_config, ruta_salida


def atributos_usados(cfg):
    return [a for grupo in cfg["grupos"].values() for a in grupo]


def leer(cfg, archivo, atributos):
    ruta = hf_hub_download(cfg["repositorio_hf"], archivo, repo_type="dataset", local_dir=RAIZ / cfg["carpeta_raw"])
    tabla = pd.read_parquet(ruta, columns=["image"] + atributos)
    # 128x128 -> 64x64 promediando bloques de 2x2
    imagenes = np.stack([np.asarray(Image.open(io.BytesIO(im["bytes"])).convert("RGB").resize((64, 64), Image.BOX))
                         for im in tabla["image"]])
    etiquetas = (tabla[atributos].to_numpy() > 0).astype(np.int64)
    return imagenes, etiquetas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_celeba.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    t0 = time.time()
    atributos = atributos_usados(cfg)

    img_train, etq_train = leer(cfg, cfg["archivos"]["train"], atributos)
    img_val, etq_val = leer(cfg, cfg["archivos"]["validacion"], atributos)
    print("train", img_train.shape, "validación", img_val.shape, f"{time.time() - t0:.0f}s", flush=True)

    # 0 = train, 1 = anclas, 2 = evaluación (como en 3D Shapes)
    particion_val = np.full(len(img_val), 2, dtype=np.int8)
    particion_val[np.random.default_rng(cfg["semilla"]).permutation(len(img_val))[:cfg["n_anclas"]]] = 1
    particion = np.concatenate([np.zeros(len(img_train), dtype=np.int8), particion_val])

    carpeta = ruta_salida(cfg, "datos", "x").parent
    np.save(carpeta / "imagenes.npy", np.concatenate([img_train, img_val]))
    np.save(carpeta / "etiquetas.npy", np.concatenate([etq_train, etq_val]))
    np.save(carpeta / "particion.npy", particion)
    with open(carpeta / "atributos.json", "w") as f:
        json.dump(atributos, f)
    print("frecuencia de cada atributo:", dict(zip(atributos, etq_train.mean(0).round(3))))
    apuntar_tiempo(cfg, "CelebA preparar", time.time() - t0)


if __name__ == "__main__":
    main()
