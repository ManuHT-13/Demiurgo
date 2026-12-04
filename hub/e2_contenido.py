import argparse
import csv
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from comun import (CAPAS, DISPOSITIVO, FACTORES, NUM_VALORES, apuntar_tiempo, cargar_config, cargar_embedding,
                   fijar_semilla, ruta_salida)

TONOS = ["floor_hue", "wall_hue", "object_hue"]


def target_ideal(factor, y):
    if factor in TONOS:
        angulo = 2 * np.pi * y / NUM_VALORES[factor]
        return np.stack([np.cos(angulo), np.sin(angulo)], 1)
    if factor == "shape":
        return np.eye(4)[y]
    return y[:, None].astype(np.float64)


def cka_lineal(x, t):
    x = x - x.mean(0)
    t = t - t.mean(0)
    cruzado = (x.T @ t).pow(2).sum()
    return (cruzado / (torch.linalg.norm(x.T @ x) * torch.linalg.norm(t.T @ t))).item()


def entrenar_sonda(x, y, n_clases, pasos=400):
    sonda = torch.nn.Linear(x.shape[1], n_clases).to(DISPOSITIVO)
    opt = torch.optim.Adam(sonda.parameters(), lr=0.02)
    for _ in range(pasos):
        perdida = F.cross_entropy(sonda(x), y) + 1e-4 * sonda.weight.pow(2).sum()
        opt.zero_grad()
        perdida.backward()
        opt.step()
    return sonda


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--n_train", type=int, default=20000)
    parser.add_argument("--permutaciones", type=int, default=200)
    parser.add_argument("--modelos", nargs="*")
    parser.add_argument("--salida", default="contenido_por_capa")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    fijar_semilla(cfg["semilla"])
    t0 = time.time()

    y_train = np.load(ruta_salida(cfg, "embeddings", "etiquetas_train.npy"))[:args.n_train]
    y_eval = np.load(ruta_salida(cfg, "embeddings", "etiquetas_eval.npy"))
    yt = torch.from_numpy(y_train).to(DISPOSITIVO)
    ye = torch.from_numpy(y_eval).to(DISPOSITIVO)
    targets = {f: torch.from_numpy(target_ideal(f, y_eval[:, j])).float().to(DISPOSITIVO)
               for j, f in enumerate(FACTORES)}
    perms = [torch.randperm(len(y_eval), device=DISPOSITIVO) for _ in range(args.permutaciones)]

    filas = []
    modelos = args.modelos or list(cfg["modelos"])
    for modelo in modelos:
        sondas = {}
        for capa in CAPAS:
            xt = torch.from_numpy(cargar_embedding(cfg, modelo, capa, "train")[:args.n_train]).to(DISPOSITIVO)
            xe = torch.from_numpy(cargar_embedding(cfg, modelo, capa, "eval")).to(DISPOSITIVO)
            media, escala = xt.mean(0), xt.std(0) + 1e-4
            xt_n, xe_n = (xt - media) / escala, (xe - media) / escala
            for j, factor in enumerate(FACTORES):
                n = NUM_VALORES[factor]
                sonda = entrenar_sonda(xt_n, yt[:, j], n)
                acierto = (sonda(xe_n).argmax(1) == ye[:, j]).float().mean().item()
                barajada = entrenar_sonda(xt_n, yt[torch.randperm(len(yt), device=DISPOSITIVO), j], n)
                acierto_barajado = (barajada(xe_n).argmax(1) == ye[:, j]).float().mean().item()
                sondas[(capa, factor)] = {"peso": sonda.weight.detach().cpu(), "sesgo": sonda.bias.detach().cpu(),
                                          "media": media.cpu(), "escala": escala.cpu()}

                cka = cka_lineal(xe, targets[factor])
                nulo = np.array([cka_lineal(xe, targets[factor][p]) for p in perms])
                filas.append({"modelo": modelo, "capa": capa, "factor": factor,
                              "sonda": round(acierto, 4), "sonda_barajada": round(acierto_barajado, 4),
                              "azar": round(1 / n, 4), "cka": round(cka, 4),
                              "cka_nulo_media": round(nulo.mean(), 4), "cka_nulo_p99": round(np.quantile(nulo, 0.99), 4)})
            print(modelo, capa, [(f["factor"][:5], f["sonda"], f["cka"]) for f in filas[-6:]], flush=True)
        torch.save(sondas, ruta_salida(cfg, "sondas", f"{modelo}.pt"))

    with open(ruta_salida(cfg, "resultados", f"{args.salida}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    figura(cfg, filas, modelos, args.salida)
    apuntar_tiempo(cfg, "E2", time.time() - t0)


def figura(cfg, filas, modelos, nombre):
    fig, ejes = plt.subplots(2, len(modelos), figsize=(2.3 * len(modelos), 5.5), sharey=True)
    for i, modelo in enumerate(modelos):
        sonda = np.zeros((len(FACTORES), len(CAPAS)))
        cka = np.zeros_like(sonda)
        for fila in filas:
            if fila["modelo"] != modelo:
                continue
            a, b = FACTORES.index(fila["factor"]), CAPAS.index(fila["capa"])
            sonda[a, b] = (fila["sonda"] - fila["azar"]) / (1 - fila["azar"])
            cka[a, b] = fila["cka"] if fila["cka"] > fila["cka_nulo_p99"] else np.nan
        ejes[0, i].imshow(sonda, vmin=0, vmax=1, cmap="viridis")
        ejes[1, i].imshow(cka, vmin=0, vmax=1, cmap="magma")
        ejes[0, i].set_title(modelo, fontsize=8)
        for fila_ejes in (0, 1):
            ejes[fila_ejes, i].set_xticks(range(len(CAPAS)), CAPAS, fontsize=7)
            ejes[fila_ejes, i].set_yticks(range(len(FACTORES)), FACTORES, fontsize=7)
        for a in range(len(FACTORES)):
            for b in range(len(CAPAS)):
                ejes[0, i].text(b, a, f"{sonda[a, b]:.2f}", ha="center", va="center", fontsize=5, color="w")
                if not np.isnan(cka[a, b]):
                    ejes[1, i].text(b, a, f"{cka[a, b]:.2f}", ha="center", va="center", fontsize=5, color="w")
    ejes[0, 0].set_ylabel("sonda lineal\n(0 = azar, 1 = perfecta)", fontsize=8)
    ejes[1, 0].set_ylabel("CKA con el target ideal\n(vacío = no supera p99 del nulo)", fontsize=8)
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", f"e2_{nombre}.png"), dpi=140)


if __name__ == "__main__":
    main()
