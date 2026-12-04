import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from comun import (CAPAS, DISPOSITIVO, SPLITS, Decoder, Encoder, apuntar_tiempo, cargar_config, cargar_datos, fijar_semilla,
                   imagenes_a_gpu, indices_split, lote_float, ruta_salida)


def columnas(cfg, grupo):
    atributos = json.load(open(ruta_salida(cfg, "datos", "atributos.json")))
    return [atributos.index(a) for a in cfg["grupos"][grupo]]


def acierto_balanceado(pred, y):
    return 0.5 * ((pred[y == 1] == 1).float().mean() + (pred[y == 0] == 0).float().mean()).item()


@torch.no_grad()
def evaluar(modelo, grupo, x, y, idx):
    modelo.eval()
    logits = torch.cat([modelo(lote_float(x, idx[i:i + 1000]))[grupo] for i in range(0, len(idx), 1000)])
    modelo.train()
    pred = (logits > 0).long()
    return [round(acierto_balanceado(pred[:, j], y[idx, j]), 4) for j in range(y.shape[1])]


def entrenar(cfg, nombre, spec, x, etiquetas, particion):
    fijar_semilla(spec["semilla"])
    grupo = spec["grupo"]
    y = torch.from_numpy(etiquetas[:, columnas(cfg, grupo)]).float().to(DISPOSITIVO)
    modelo = Encoder({grupo: y.shape[1]}).to(DISPOSITIVO)
    if spec.get("sin_entrenar"):
        return modelo
    train = indices_split(particion, "train")
    evaluacion = torch.from_numpy(indices_split(particion, "eval")).to(DISPOSITIVO)
    # pesos por atributo para que los raros (gafas, sombrero, canas) no se ignoren
    peso_positivo = ((1 - y[train].mean(0)) / y[train].mean(0)).clamp(max=10)
    # autoencoder: la misma CNN, entrenada para reconstruir la imagen desde emb (la cabeza queda sin entrenar)
    decoder = Decoder(128).to(DISPOSITIVO) if spec.get("reconstruccion") else None
    parametros = list(modelo.parameters()) + (list(decoder.parameters()) if decoder else [])
    opt = torch.optim.Adam(parametros, lr=cfg["entrenamiento"]["lr"])
    escalador = torch.amp.GradScaler()
    lote = cfg["entrenamiento"]["lote"]
    for epoca in range(cfg["entrenamiento"]["epocas"]):
        t0 = time.time()
        orden = torch.from_numpy(np.random.permutation(train)).to(DISPOSITIVO)
        for i in range(0, len(orden), lote):
            idx = orden[i:i + lote]
            imgs = lote_float(x, idx)
            # el decoder da NaN en float16, así que el autoencoder se entrena en float32
            with torch.autocast(DISPOSITIVO, dtype=torch.float16, enabled=decoder is None):
                if decoder:
                    salida = decoder(modelo.capas(imgs)["emb"])
                else:
                    logits = modelo(imgs)[grupo]
            if decoder:
                perdida = F.mse_loss(salida.float(), imgs)
            else:
                perdida = F.binary_cross_entropy_with_logits(logits.float(), y[idx], pos_weight=peso_positivo)
            opt.zero_grad(set_to_none=True)
            escalador.scale(perdida).backward()
            escalador.step(opt)
            escalador.update()
        if decoder:
            print(nombre, "época", epoca + 1, f"{time.time() - t0:.0f}s", f"mse del último lote: {perdida.item():.4f}", flush=True)
        else:
            print(nombre, "época", epoca + 1, f"{time.time() - t0:.0f}s", "acierto balanceado en eval:",
                  dict(zip(cfg["grupos"][grupo], evaluar(modelo, grupo, x, y, evaluacion))), flush=True)
    if decoder:
        torch.save(decoder.state_dict(), ruta_salida(cfg, "modelos", f"{nombre}_decoder.pt"))
    return modelo


@torch.no_grad()
def extraer(cfg, nombre, modelo, x, particion):
    modelo.eval()
    for split in SPLITS:
        idx = indices_split(particion, split)
        if split == "train":
            idx = idx[:cfg["n_train_sondas"]]
        trozos = {c: [] for c in CAPAS}
        for i in range(0, len(idx), 1000):
            acts = modelo.capas(lote_float(x, torch.from_numpy(idx[i:i + 1000]).to(DISPOSITIVO)))
            for c in CAPAS:
                trozos[c].append(acts[c].cpu().numpy().astype(np.float16))
        for c in CAPAS:
            np.save(ruta_salida(cfg, "embeddings", nombre, f"{c}_{split}.npy"), np.concatenate(trozos[c]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_celeba.yaml")
    parser.add_argument("--modelos", nargs="*")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    imagenes, etiquetas, particion = cargar_datos(cfg)
    x = imagenes_a_gpu(imagenes)
    for s in SPLITS:
        idx = indices_split(particion, s)
        np.save(ruta_salida(cfg, "embeddings", f"etiquetas_{s}.npy"), etiquetas[idx[:cfg["n_train_sondas"]] if s == "train" else idx])

    for nombre in args.modelos or list(cfg["modelos"]):
        t = time.time()
        ruta = ruta_salida(cfg, "modelos", f"{nombre}.pt")
        spec = cfg["modelos"][nombre]
        if ruta.exists():
            modelo = Encoder({spec["grupo"]: len(cfg["grupos"][spec["grupo"]])}).to(DISPOSITIVO)
            modelo.load_state_dict(torch.load(ruta, map_location=DISPOSITIVO))
        else:
            modelo = entrenar(cfg, nombre, spec, x, etiquetas, particion)
            torch.save(modelo.state_dict(), ruta)
        extraer(cfg, nombre, modelo, x, particion)
        apuntar_tiempo(cfg, f"CelebA modelo {nombre}", time.time() - t)


if __name__ == "__main__":
    main()
