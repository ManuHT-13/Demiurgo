import argparse
import csv
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from comun import (JuezCompuesto, DISPOSITIVO, FACTORES, Decoder, apuntar_tiempo, cargar_config, cargar_datos, cargar_embedding,
                   cargar_encoder, fijar_semilla, imagenes_a_gpu, indices_split, lote_float, ruta_salida, ssim)


@torch.no_grad()
def juzgar(juez, imgs):
    salida = juez(imgs)
    return torch.stack([salida[f].argmax(1) for f in FACTORES], dim=1)


@torch.no_grad()
def evaluar_decoder(decoder, juez, z, x, idx, y):
    mse, s, aciertos = 0.0, 0.0, torch.zeros(len(FACTORES), device=DISPOSITIVO)
    for i in range(0, len(idx), 1000):
        rec = decoder(z[i:i + 1000])
        real = lote_float(x, idx[i:i + 1000])
        mse += F.mse_loss(rec, real, reduction="none").mean(dim=(1, 2, 3)).sum().item()
        s += ssim(rec, real).sum().item()
        aciertos += (juzgar(juez, rec) == y[i:i + 1000]).float().sum(0)
    n = len(idx)
    return mse / n, s / n, (aciertos / n).tolist()


def entrenar_decoder(cfg, z_train, x, idx_train):
    decoder = Decoder(z_train.shape[1]).to(DISPOSITIVO)
    decoder.media.copy_(z_train.mean(0))
    decoder.escala.copy_(z_train.std(0) + 1e-4)
    opt = torch.optim.Adam(decoder.parameters(), lr=cfg["decoder"]["lr"])
    lote = cfg["decoder"]["lote"]
    for epoca in range(cfg["decoder"]["epocas"]):
        orden = torch.randperm(len(idx_train), device=DISPOSITIVO)
        for i in range(0, len(orden), lote):
            b = orden[i:i + lote]
            # fp32: con fp16 sin escalado la pérdida acababa en NaN
            perdida = F.mse_loss(decoder(z_train[b]), lote_float(x, idx_train[b]))
            opt.zero_grad(set_to_none=True)
            perdida.backward()
            opt.step()
        assert torch.isfinite(perdida), "decoder con pérdida no finita"
    return decoder.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--modelos", nargs="*")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    t0 = time.time()

    imagenes, etiquetas, particion = cargar_datos(cfg)
    x = imagenes_a_gpu(imagenes)
    idx_train = torch.from_numpy(indices_split(particion, "train")[:cfg["decoder"]["n_train"]]).to(DISPOSITIVO)
    idx_eval = torch.from_numpy(indices_split(particion, "eval")).to(DISPOSITIVO)
    y_eval = torch.from_numpy(etiquetas[indices_split(particion, "eval")]).to(DISPOSITIVO)
    juez = JuezCompuesto(cfg)

    filas = []
    # Referencia: el juez sobre las imágenes reales
    _, _, acierto_real = evaluar_decoder(lambda z: z, juez, lote_float(x, idx_eval), x, idx_eval, y_eval)
    filas.append({"modelo": "imagen_real", "capa": "-", "mse": 0.0, "ssim": 1.0,
                  **{f"juez_{f}": round(a, 4) for f, a in zip(FACTORES, acierto_real)}})
    print(filas[-1], flush=True)

    ejemplos = {}
    for nombre in args.modelos or list(cfg["modelos"]):
        for capa in cfg["decoder"]["capas"]:
            ruta = ruta_salida(cfg, "modelos", f"decoder_{nombre}_{capa}.pt")
            fijar_semilla(cfg["semilla"])
            t = time.time()
            z_train = torch.from_numpy(cargar_embedding(cfg, nombre, capa, "train")[:cfg["decoder"]["n_train"]]).to(DISPOSITIVO)
            z_eval = torch.from_numpy(cargar_embedding(cfg, nombre, capa, "eval")).to(DISPOSITIVO)
            if ruta.exists():
                decoder = Decoder(z_train.shape[1]).to(DISPOSITIVO)
                decoder.load_state_dict(torch.load(ruta, map_location=DISPOSITIVO))
                decoder.eval()
            else:
                decoder = entrenar_decoder(cfg, z_train, x, idx_train)
                torch.save(decoder.state_dict(), ruta)
            mse, s, aciertos = evaluar_decoder(decoder, juez, z_eval, x, idx_eval, y_eval)
            filas.append({"modelo": nombre, "capa": capa, "mse": round(mse, 5), "ssim": round(s, 4),
                          **{f"juez_{f}": round(a, 4) for f, a in zip(FACTORES, aciertos)}})
            print(filas[-1], f"{time.time() - t:.0f}s", flush=True)
            with torch.no_grad():
                ejemplos[(nombre, capa)] = decoder(z_eval[:8]).cpu()
            apuntar_tiempo(cfg, f"E1 decoder {nombre} {capa}", time.time() - t)

    with open(ruta_salida(cfg, "resultados", "e1_decoders.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    fig, ejes = plt.subplots(len(ejemplos) + 1, 8, figsize=(8, len(ejemplos) + 1))
    reales = lote_float(x, idx_eval[:8]).cpu()
    for j in range(8):
        ejes[0, j].imshow(reales[j].permute(1, 2, 0))
    ejes[0, 0].set_ylabel("real", rotation=0, ha="right", fontsize=7)
    for i, ((nombre, capa), recs) in enumerate(ejemplos.items(), start=1):
        for j in range(8):
            ejes[i, j].imshow(recs[j].permute(1, 2, 0))
        ejes[i, 0].set_ylabel(f"{nombre}\n{capa}", rotation=0, ha="right", fontsize=7)
    for eje in ejes.flat:
        eje.set_xticks([])
        eje.set_yticks([])
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", "e1_reconstrucciones.png"), dpi=120)
    apuntar_tiempo(cfg, "E1 decoders (total)", time.time() - t0)


if __name__ == "__main__":
    main()
