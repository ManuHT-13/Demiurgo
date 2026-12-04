import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from comun import (CAPAS, DISPOSITIVO, FACTORES, NUM_VALORES, apuntar_tiempo, cargar_config, cargar_datos, cargar_embedding,
                   fijar_semilla, indices_split, ruta_salida)
from mapas import Pca, rango

# E8: ¿hacia qué convergen las redes, hacia el mundo o hacia sesgos compartidos?
#
# En 3D Shapes conocemos el "mundo": los seis factores que generan cada imagen. Eso permite partir la geometría de
# cada representación (sus distancias entre imágenes) en
#   - lo que explica la geometría del mundo (una regresión sobre la distancia en cada factor; el tono es circular), y
#   - un residuo: estructura que no es el mundo.
# Si la convergencia entre redes es platónica, dos redes se parecen porque las dos se parecen al mundo, y sus residuos
# no se parecen entre sí. Si los residuos se parecen, convergen hacia algo compartido que no es el mundo
# (la estadística de los píxeles, los sesgos de la arquitectura...). La distancia en píxeles se mide aparte como
# referencia de "sesgo de los datos".
#
# Todo se hace con rangos (correlaciones de Spearman) sobre los pares de N imágenes de evaluación.

N = 1500
FACTORES_CIRCULARES = ["floor_hue", "wall_hue", "object_hue"]


def a_rangos(v):
    r = torch.empty_like(v)
    r[v.argsort()] = torch.arange(len(v), device=v.device, dtype=v.dtype)
    return (r - r.mean()) / r.std()


def distancias(x, pares):
    return torch.cdist(x, x)[pares[0], pares[1]]


def distancias_mundo(y, pares):
    d = {}
    for j, f in enumerate(FACTORES):
        a, b = y[pares[0], j].float(), y[pares[1], j].float()
        n = NUM_VALORES[f]
        if f in FACTORES_CIRCULARES:
            diferencia = (a - b).abs() % n
            d[f] = torch.minimum(diferencia, n - diferencia) / (n / 2)
        elif f == "shape":
            d[f] = (a != b).float()
        else:
            d[f] = (a - b).abs() / (n - 1)
    return d


def regresion(objetivo, columnas):
    x = torch.stack([torch.ones_like(objetivo)] + columnas, dim=1)
    beta = torch.linalg.lstsq(x, objetivo.unsqueeze(1)).solution.squeeze(1)
    residuo = objetivo - x @ beta
    r2 = 1 - residuo.var() / objetivo.var()
    return beta[1:], r2.item(), residuo


def correlacion(a, b):
    return (((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std())).item()


def circularidad(z, y_tono):
    # ¿Ordena la red los 10 tonos como un círculo o como una recta? Spearman de las distancias entre centroides
    # con la distancia circular menos la misma con la distancia lineal.
    centroides = torch.stack([z[y_tono == v].mean(0) for v in range(10)])
    d = torch.cdist(centroides, centroides)
    i, j = torch.triu_indices(10, 10, 1)
    lineal = (i - j).abs().float().to(z.device)
    circular = torch.minimum(lineal, 10 - lineal)
    d = a_rangos(d[i, j])
    return correlacion(d, a_rangos(circular)) - correlacion(d, a_rangos(lineal))


def tipo(spec):
    if spec.get("sin_entrenar"):
        return "sin_entrenar"
    if "autoencoder" in spec or spec["objetivo"] == "reconstruccion":
        return "autoencoder"
    if spec["objetivo"] == "simclr":
        return "simclr"
    if spec.get("barajar"):
        return "etiquetas_aleatorias"
    return "especialista"


def categoria(cfg, a, b):
    ta, tb = tipo(cfg["modelos"][a]), tipo(cfg["modelos"][b])
    if ta == tb == "especialista":
        return "misma tarea" if cfg["modelos"][a]["objetivo"] == cfg["modelos"][b]["objetivo"] else "tareas distintas"
    return " / ".join(sorted([ta, tb]))


def figura(cfg, fidelidad, pares):
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.5))
    sub = fidelidad[fidelidad.geometria == "cruda"]
    for modelo, grupo in sub.groupby("modelo", sort=False):
        estilo = "--" if tipo(cfg["modelos"][modelo]) != "especialista" else "-"
        ejes[0].plot(grupo.capa, grupo.r2_mundo, estilo, marker="o", ms=3, label=modelo)
    ejes[0].set_title("Geometría explicada por el mundo (R², cruda)", fontsize=9)
    ejes[0].legend(fontsize=6, ncol=2)

    capa = pares[pares.capa == "c3"]
    for (cat, geometria), grupo in capa.groupby(["categoria", "geometria"]):
        eje = ejes[1] if geometria == "cruda" else ejes[2]
        eje.scatter(grupo.rsa_total, grupo.rsa_residuo, s=12, label=cat)
    for eje, titulo in zip(ejes[1:], ["cruda", "blanqueada"]):
        eje.plot([0, 1], [0, 1], color="0.7", lw=0.5)
        eje.axhline(0, color="k", lw=0.5)
        eje.set_xlabel("parecido total entre las dos redes (Spearman de distancias)", fontsize=8)
        eje.set_ylabel("parecido de lo que no es el mundo (residuos)", fontsize=8)
        eje.set_title(f"c3, geometría {titulo}", fontsize=9)
    ejes[2].legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", "e8_platon.png"), dpi=140)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_ronda2.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    fijar_semilla(cfg["semilla"])
    t0 = time.time()

    imagenes, etiquetas, particion = cargar_datos(cfg)
    idx_eval = indices_split(particion, "eval")
    y_eval = np.load(ruta_salida(cfg, "embeddings", "etiquetas_eval.npy"))
    assert (etiquetas[idx_eval] == y_eval).all(), "las etiquetas guardadas no siguen el orden de indices_split"
    elegidas = np.random.default_rng(cfg["semilla"]).choice(len(idx_eval), N, replace=False)
    y = torch.from_numpy(y_eval[elegidas]).to(DISPOSITIVO)
    pares = torch.triu_indices(N, N, 1, device=DISPOSITIVO)

    mundo = {f: a_rangos(d) for f, d in distancias_mundo(y, pares).items()}
    pixeles = torch.from_numpy(imagenes[idx_eval[elegidas]]).float().div(255).flatten(1).to(DISPOSITIVO)
    pixeles = a_rangos(distancias(pixeles, pares))
    _, r2_pixeles, _ = regresion(pixeles, list(mundo.values()))
    print(f"píxeles: R² explicado por el mundo = {r2_pixeles:.3f}", flush=True)

    modelos = list(cfg["modelos"])
    filas_fidelidad, filas_pares = [], []
    for capa in CAPAS:
        residuos, totales = {}, {}
        for m in modelos:
            anclas = torch.from_numpy(cargar_embedding(cfg, m, capa, "anclas")).to(DISPOSITIVO)
            z = torch.from_numpy(cargar_embedding(cfg, m, capa, "eval")[elegidas]).to(DISPOSITIVO)
            pca = Pca(anclas, rango(anclas))
            for geometria, x in [("cruda", z), ("blanqueada", pca.a_k(z) / pca.std)]:
                d = a_rangos(distancias(x, pares))
                beta, r2, residuo = regresion(d, list(mundo.values()))
                _, r2_con_pixeles, _ = regresion(d, list(mundo.values()) + [pixeles])
                fila = {"modelo": m, "tipo": tipo(cfg["modelos"][m]), "capa": capa, "geometria": geometria,
                        "r2_mundo": r2, "r2_mundo_y_pixeles": r2_con_pixeles,
                        "residuo_vs_pixeles": correlacion(residuo, pixeles),
                        "circularidad_tono_objeto": circularidad(x, y[:, FACTORES.index("object_hue")])}
                fila.update({f"peso_{f}": b.item() for f, b in zip(FACTORES, beta)})
                filas_fidelidad.append(fila)
                residuos[m, geometria], totales[m, geometria] = residuo, d
        for i, a in enumerate(modelos):
            for b in modelos[i + 1:]:
                for geometria in ["cruda", "blanqueada"]:
                    filas_pares.append({"A": a, "B": b, "capa": capa, "geometria": geometria, "categoria": categoria(cfg, a, b),
                                        "rsa_total": correlacion(totales[a, geometria], totales[b, geometria]),
                                        "rsa_residuo": correlacion(residuos[a, geometria], residuos[b, geometria])})
        print(capa, f"{time.time() - t0:.0f}s", flush=True)

    fidelidad = pd.DataFrame(filas_fidelidad)
    pares_df = pd.DataFrame(filas_pares)
    # predicción platónica: dos redes se parecen tanto como se parecen las dos al mundo
    r2 = fidelidad.set_index(["modelo", "capa", "geometria"]).r2_mundo
    pares_df["mundo_a_x_mundo_b"] = [np.sqrt(r2[a, c, g] * r2[b, c, g]) for a, b, c, g in
                                     zip(pares_df.A, pares_df.B, pares_df.capa, pares_df.geometria)]
    fidelidad.round(4).to_csv(ruta_salida(cfg, "resultados", "e8_fidelidad.csv"), index=False)
    pares_df.round(4).to_csv(ruta_salida(cfg, "resultados", "e8_pares.csv"), index=False)

    pd.set_option("display.width", 220)
    print(fidelidad.pivot_table(index=["geometria", "modelo"], columns="capa", values="r2_mundo").round(2).to_string())
    print(pares_df.groupby(["geometria", "capa", "categoria"])[["rsa_total", "rsa_residuo", "mundo_a_x_mundo_b"]].mean()
          .round(3).to_string())
    figura(cfg, fidelidad, pares_df)
    apuntar_tiempo(cfg, "E8 platón", time.time() - t0)


if __name__ == "__main__":
    main()
