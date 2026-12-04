import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from comun import CAPAS, DISPOSITIVO, apuntar_tiempo, cargar_config, cargar_embedding, fijar_semilla, ruta_salida

# Sondas lineales para los 13 atributos a la vez (una salida logística por atributo; las pérdidas son
# independientes, así que equivale a 13 sondas). Se mide el acierto balanceado: los atributos están desequilibrados.


def entrenar_sonda(x, y, pasos=500):
    peso_positivo = ((1 - y.mean(0)) / y.mean(0).clamp(min=1e-3)).clamp(max=20)
    sonda = torch.nn.Linear(x.shape[1], y.shape[1]).to(DISPOSITIVO)
    opt = torch.optim.Adam(sonda.parameters(), lr=0.02)
    for _ in range(pasos):
        perdida = F.binary_cross_entropy_with_logits(sonda(x), y, pos_weight=peso_positivo) + 1e-4 * sonda.weight.pow(2).sum()
        opt.zero_grad()
        perdida.backward()
        opt.step()
    return sonda


def acierto_balanceado(logits, y):
    pred = (logits > 0).float()
    sens = (pred * y).sum(0) / y.sum(0)
    espec = ((1 - pred) * (1 - y)).sum(0) / (1 - y).sum(0)
    return (0.5 * (sens + espec)).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_celeba.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    fijar_semilla(cfg["semilla"])
    t0 = time.time()
    atributos = json.load(open(ruta_salida(cfg, "datos", "atributos.json")))
    yt = torch.from_numpy(np.load(ruta_salida(cfg, "embeddings", "etiquetas_train.npy"))).float().to(DISPOSITIVO)
    ye = torch.from_numpy(np.load(ruta_salida(cfg, "embeddings", "etiquetas_eval.npy"))).float().to(DISPOSITIVO)

    filas = []
    for modelo in cfg["modelos"]:
        sondas = {}
        for capa in CAPAS:
            xt = torch.from_numpy(cargar_embedding(cfg, modelo, capa, "train")).to(DISPOSITIVO)
            xe = torch.from_numpy(cargar_embedding(cfg, modelo, capa, "eval")).to(DISPOSITIVO)
            media, escala = xt.mean(0), xt.std(0) + 1e-4
            sonda = entrenar_sonda((xt - media) / escala, yt)
            with torch.no_grad():
                aciertos = acierto_balanceado(sonda((xe - media) / escala), ye)
            sondas[capa] = {"peso": sonda.weight.detach().cpu(), "sesgo": sonda.bias.detach().cpu(),
                            "media": media.cpu(), "escala": escala.cpu()}
            filas += [{"modelo": modelo, "capa": capa, "atributo": a, "acierto_balanceado": round(v, 4)}
                      for a, v in zip(atributos, aciertos)]
        torch.save(sondas, ruta_salida(cfg, "sondas", f"{modelo}.pt"))
        print(modelo, {c: round(np.mean([f["acierto_balanceado"] for f in filas if f["modelo"] == modelo and f["capa"] == c]), 3)
                       for c in CAPAS}, flush=True)
    contenido = pd.DataFrame(filas)
    contenido.to_csv(ruta_salida(cfg, "resultados", "contenido_por_capa.csv"), index=False)

    # Control de correlación: ¿cuánto de cada atributo se predice solo con las etiquetas de la tarea de un grupo?
    control = []
    for grupo, nombres in cfg["grupos"].items():
        cols = [atributos.index(a) for a in nombres]
        sonda = entrenar_sonda(yt[:, cols] * 2 - 1, yt)
        with torch.no_grad():
            aciertos = acierto_balanceado(sonda(ye[:, cols] * 2 - 1), ye)
        control += [{"grupo_donante": grupo, "atributo": a, "acierto_balanceado": round(v, 4)}
                    for a, v in zip(atributos, aciertos)]
    control = pd.DataFrame(control)
    control.to_csv(ruta_salida(cfg, "resultados", "control_etiquetas.csv"), index=False)
    pd.set_option("display.width", 200)
    print(contenido.pivot_table(index=["modelo", "capa"], columns="atributo", values="acierto_balanceado").round(2).to_string())
    print(control.pivot(index="grupo_donante", columns="atributo", values="acierto_balanceado").round(2).to_string())
    apuntar_tiempo(cfg, "CelebA contenido", time.time() - t0)


if __name__ == "__main__":
    main()
