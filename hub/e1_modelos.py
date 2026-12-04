import argparse
import csv
import time

import numpy as np
import torch
import torch.nn.functional as F

from comun import (CAPAS, DISPOSITIVO, FACTORES, SPLITS, Decoder, apuntar_tiempo, cargar_config, cargar_datos, cargar_encoder,
                   crear_encoder, fijar_semilla, imagenes_a_gpu, indices_split, lote_float, ruta_salida)


@torch.no_grad()
def evaluar(modelo, decoder, x, y, idx, factores):
    modelo.eval()
    aciertos = {f: 0 for f in factores}
    mse = 0.0
    for i in range(0, len(idx), 1000):
        b = idx[i:i + 1000]
        imgs = lote_float(x, b)
        if decoder is None:
            salida = modelo(imgs)
            for f in factores:
                aciertos[f] += (salida[f].argmax(1) == y[b, FACTORES.index(f)]).sum().item()
        else:
            decoder.eval()
            mse += F.mse_loss(decoder(modelo.capas(imgs)["emb"]), imgs, reduction="sum").item() / imgs[0].numel()
    modelo.train()
    if decoder is not None:
        decoder.train()
        return {"mse": mse / len(idx)}
    return {f: aciertos[f] / len(idx) for f in factores}


def entrenar(cfg, nombre, spec, x, etiquetas, particion):
    fijar_semilla(spec["semilla"])
    train = indices_split(particion, "train")
    evaluacion = torch.from_numpy(indices_split(particion, "eval")).to(DISPOSITIVO)
    muestra_train = torch.from_numpy(train[:10000]).to(DISPOSITIVO)
    y = torch.from_numpy(etiquetas).to(DISPOSITIVO)

    reconstruir = spec["objetivo"] == "reconstruccion"
    factores = [] if reconstruir else spec["objetivo"]
    y_entreno = y.clone()
    if spec.get("barajar"):
        rng = np.random.default_rng(spec["semilla"])
        y_entreno[train] = y[rng.permutation(train)]

    modelo = crear_encoder(spec).to(DISPOSITIVO)
    decoder = Decoder(128).to(DISPOSITIVO) if reconstruir else None
    parametros = list(modelo.parameters()) + (list(decoder.parameters()) if reconstruir else [])
    opt = torch.optim.Adam(parametros, lr=cfg["entrenamiento"]["lr"])
    escalador = torch.amp.GradScaler()
    lote = cfg["entrenamiento"]["lote"]

    curvas = []
    for epoca in range(cfg["entrenamiento"]["epocas"]):
        t0 = time.time()
        orden = torch.from_numpy(np.random.permutation(train)).to(DISPOSITIVO)
        total = 0.0
        for i in range(0, len(orden), lote):
            idx = orden[i:i + lote]
            imgs = lote_float(x, idx)
            with torch.autocast(DISPOSITIVO, dtype=torch.float16):
                if reconstruir:
                    perdida = F.mse_loss(decoder(modelo.capas(imgs)["emb"]).float(), imgs)
                else:
                    salida = modelo(imgs)
                    perdida = sum(F.cross_entropy(salida[f].float(), y_entreno[idx, FACTORES.index(f)])
                                  for f in factores)
            opt.zero_grad(set_to_none=True)
            escalador.scale(perdida).backward()
            escalador.step(opt)
            escalador.update()
            total += perdida.item() * len(idx)

        fila = {"epoca": epoca + 1, "perdida_train": total / len(orden), "segundos": time.time() - t0}
        for k, v in evaluar(modelo, decoder, x, y_entreno, muestra_train, factores).items():
            fila[f"train_{k}"] = v
        for k, v in evaluar(modelo, decoder, x, y, evaluacion, factores).items():
            fila[f"eval_{k}"] = v
        curvas.append(fila)
        print(nombre, {k: round(v, 4) for k, v in fila.items()}, flush=True)

    with open(ruta_salida(cfg, "resultados", "curvas", f"{nombre}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curvas[0]))
        w.writeheader()
        w.writerows(curvas)
    torch.save(modelo.state_dict(), ruta_salida(cfg, "modelos", f"{nombre}.pt"))
    if reconstruir:
        torch.save(decoder.state_dict(), ruta_salida(cfg, "modelos", f"{nombre}_decoder_propio.pt"))
    return modelo, curvas[-1]


@torch.no_grad()
def extraer_embeddings(cfg, nombre, modelo, x, particion):
    modelo.eval()
    for split in SPLITS:
        idx = indices_split(particion, split)
        trozos = {c: [] for c in CAPAS}
        for i in range(0, len(idx), 1000):
            acts = modelo.capas(lote_float(x, torch.from_numpy(idx[i:i + 1000]).to(DISPOSITIVO)))
            for c in CAPAS:
                trozos[c].append(acts[c].cpu().numpy().astype(np.float16))
        for c in CAPAS:
            np.save(ruta_salida(cfg, "embeddings", nombre, f"{c}_{split}.npy"), np.concatenate(trozos[c]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--modelos", nargs="*", help="por defecto, todos los del config y el juez")
    parser.add_argument("--solo_extraer", action="store_true", help="no entrena; vuelve a extraer los embeddings")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    t0 = time.time()

    specs = dict(cfg["modelos"])
    specs["juez"] = cfg["juez"]
    nombres = args.modelos or list(specs)

    imagenes, etiquetas, particion = cargar_datos(cfg)
    x = imagenes_a_gpu(imagenes)
    for s in SPLITS:
        np.save(ruta_salida(cfg, "embeddings", f"etiquetas_{s}.npy"), etiquetas[indices_split(particion, s)])

    for nombre in nombres:
        t = time.time()
        if "resnet" in specs[nombre] or "autoencoder" in specs[nombre] or (args.solo_extraer and nombre != "juez"):
            extraer_embeddings(cfg, nombre, cargar_encoder(cfg, nombre, specs[nombre]), x, particion)
            apuntar_tiempo(cfg, f"E1 extraer {nombre}", time.time() - t)
            print(nombre, "extraído", flush=True)
            continue
        if ruta_salida(cfg, "modelos", f"{nombre}.pt").exists():
            print(nombre, "ya entrenado, se salta")
            continue
        if specs[nombre].get("sin_entrenar"):
            fijar_semilla(specs[nombre]["semilla"])
            modelo = crear_encoder(specs[nombre]).to(DISPOSITIVO)
            torch.save(modelo.state_dict(), ruta_salida(cfg, "modelos", f"{nombre}.pt"))
        else:
            modelo, _ = entrenar(cfg, nombre, specs[nombre], x, etiquetas, particion)
        if nombre != "juez":
            extraer_embeddings(cfg, nombre, modelo, x, particion)
        apuntar_tiempo(cfg, f"E1 {nombre}", time.time() - t)

    apuntar_tiempo(cfg, "E1 modelos (total)", time.time() - t0)


if __name__ == "__main__":
    main()
