import argparse
import time

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from comun import (CAPAS, DISPOSITIVO, FACTORES, NUM_VALORES, RAIZ, apuntar_tiempo, cargar_config, cargar_embedding,
                   cargar_encoder, fijar_semilla, ruta_salida)
from e3_figuras import cargar_transferencia
from e8_platon import tipo
from mapas import Pca, rango

# E9: la métrica que cada red induce sobre el manifold del mundo.
#
# El mundo de 3D Shapes es un manifold conocido: seis factores, tres de ellos circulares (los tonos). En un punto del
# mundo se puede mover cada factor continuo un paso adelante y otro atrás (imágenes reales vecinas del h5), y ver en
# qué vector se convierte ese movimiento dentro de una red: J = [dz/df] (d x 5). La matriz G = JᵀJ (5 x 5) es la
# métrica que la red induce sobre el mundo en ese punto: cuánto estira cada factor y qué ángulos forman entre sí.
#
# G no depende de las coordenadas de la red (una rotación de la red no la cambia), así que se compara entre redes sin
# ningún mapa. Preguntas:
#   1. ¿Se acercan las redes a la métrica del propio mundo (isótropa en sus coordenadas) o a la de los píxeles?
#   2. ¿Inducen redes distintas la misma métrica, punto a punto? ¿Están de acuerdo en dónde el mundo se estira?
#   3. ¿Predice el parecido de las métricas la transferencia (E3, ronda 2) mejor que CKA?

CONTINUOS = ["floor_hue", "wall_hue", "object_hue", "scale", "orientation"]
CIRCULARES = ["floor_hue", "wall_hue", "object_hue"]
FORMA_H5 = tuple(NUM_VALORES[f] for f in FACTORES)
M = 400


def crear_vecindarios(cfg):
    # Cada punto: la imagen base y, por cada factor continuo, la de un paso atrás y la de un paso adelante (11 imágenes).
    ruta = ruta_salida(cfg, "datos", f"vecindarios_m{M}.npz")
    if ruta.exists():
        guardado = np.load(ruta)
        return guardado["imagenes"], guardado["bases"]
    rng = np.random.default_rng(cfg["semilla"])
    bases = np.zeros((M, 6), dtype=np.int64)
    for j, f in enumerate(FACTORES):
        n = NUM_VALORES[f]
        # en los factores no circulares la base queda en el interior para poder dar un paso a cada lado
        bases[:, j] = rng.integers(n, size=M) if f in CIRCULARES or f == "shape" else rng.integers(1, n - 1, size=M)
    etiquetas = [bases]
    for f in CONTINUOS:
        j, n = FACTORES.index(f), NUM_VALORES[f]
        for paso in (-1, 1):
            vecino = bases.copy()
            vecino[:, j] = (vecino[:, j] + paso) % n
            etiquetas.append(vecino)
    etiquetas = np.stack(etiquetas, 1)                       # (M, 11, 6)
    indices = np.ravel_multi_index(etiquetas.reshape(-1, 6).T, FORMA_H5)

    # El h5 está en chunks de 15.000 con gzip: se lee por bloques, como en E6
    todos = np.unique(indices)
    leidas = {}
    with h5py.File(RAIZ / cfg["h5"], "r") as h5:
        for inicio in range(0, len(h5["images"]), 15000):
            dentro = todos[(todos >= inicio) & (todos < inicio + 15000)]
            if len(dentro):
                trozo = h5["images"][inicio:inicio + 15000]
                leidas.update(zip(dentro.tolist(), trozo[dentro - inicio]))
    imagenes = np.stack([leidas[i] for i in indices.tolist()]).reshape(M, 11, 64, 64, 3)
    np.savez(ruta, imagenes=imagenes, bases=bases)
    return imagenes, bases


def metricas(z):
    # z: (M, 11, d). Derivada central por factor -> J (M, d, 5) -> G (M, 5, 5)
    J = torch.stack([(z[:, 2 + 2 * i] - z[:, 1 + 2 * i]) / 2 for i in range(len(CONTINUOS))], dim=2)
    return J.transpose(1, 2) @ J


def normalizar(G):
    return G / G.diagonal(dim1=1, dim2=2).sum(1)[:, None, None].clamp(min=1e-12)


def similitud(Ga, Gb):
    # coseno entre las métricas normalizadas, punto a punto, y su media
    a, b = normalizar(Ga).flatten(1), normalizar(Gb).flatten(1)
    return ((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-12)).mean().item()


def describir(G):
    Gn = normalizar(G)
    diagonal = Gn.diagonal(dim1=1, dim2=2)
    raiz = diagonal.clamp(min=1e-12).sqrt()
    cosenos = (Gn / (raiz[:, :, None] * raiz[:, None, :])).abs()
    i, j = torch.triu_indices(5, 5, 1)
    traza = G.diagonal(dim1=1, dim2=2).sum(1)
    fila = {"parecido_al_mundo": similitud(G, torch.eye(5, device=G.device).expand_as(G)),
            "acoplamiento": cosenos[:, i, j].mean().item(),
            "variacion_local": traza.clamp(min=1e-12).log().std().item()}
    fila.update({f"reparto_{f}": v.item() for f, v in zip(CONTINUOS, diagonal.mean(0))})
    return fila


def acuerdo_local(Ga, Gb):
    # ¿Están de acuerdo dos redes en dónde se estira el mundo? Spearman entre puntos de cuánto mide cada factor,
    # promediado sobre los factores
    da, db = Ga.diagonal(dim1=1, dim2=2).cpu().numpy(), Gb.diagonal(dim1=1, dim2=2).cpu().numpy()
    return float(np.nanmean([spearmanr(da[:, k], db[:, k])[0] for k in range(da.shape[1])]))


def figura(cfg, por_modelo, prediccion):
    fig, ejes = plt.subplots(1, 3, figsize=(16, 4.5))
    for geometria, eje in zip(["cruda", "blanqueada"], ejes[:2]):
        sub = por_modelo[por_modelo.geometria == geometria]
        for modelo, grupo in sub.groupby("modelo", sort=False):
            if modelo == "pixeles":
                eje.axhline(grupo.parecido_al_mundo.iloc[0], color="k", ls=":", label="píxeles")
                continue
            estilo = "-" if tipo_de(cfg, modelo) == "especialista" else "--"
            eje.plot(grupo.capa, grupo.parecido_al_mundo, estilo, marker="o", ms=3, label=modelo)
        eje.set_title(f"Parecido de la métrica inducida a la del mundo ({geometria})", fontsize=9)
        eje.set_ylim(0, 1)
    ejes[0].legend(fontsize=6, ncol=2)
    sub = prediccion[prediccion.mapa == "blanqueada"]
    ejes[2].scatter(sub.similitud_metrica, sub.retencion, s=8, alpha=0.5)
    rho_m = spearmanr(sub.similitud_metrica, sub.retencion, nan_policy="omit")[0]
    rho_c = spearmanr(sub.cka, sub.retencion, nan_policy="omit")[0]
    ejes[2].set_title(f"Transferencia blanqueada frente a parecido de métricas\nSpearman {rho_m:.2f} (CKA: {rho_c:.2f})", fontsize=9)
    ejes[2].set_xlabel("parecido de las métricas inducidas (blanqueadas)", fontsize=8)
    ejes[2].set_ylabel("retención", fontsize=8)
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", "e9_metrica_inducida.png"), dpi=140)
    plt.close()


def tipo_de(cfg, modelo):
    return tipo(cfg["modelos"][modelo])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_ronda2.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    fijar_semilla(cfg["semilla"])
    t0 = time.time()

    imagenes, _ = crear_vecindarios(cfg)
    x = torch.from_numpy(imagenes.reshape(-1, 64, 64, 3)).permute(0, 3, 1, 2).float().div(255).to(DISPOSITIVO)
    print("vecindarios listos", f"{time.time() - t0:.0f}s", flush=True)

    G = {}
    pixeles = x.flatten(1).view(M, 11, -1)
    for capa in CAPAS:
        G["pixeles", capa, "cruda"] = metricas(pixeles)
    modelos = list(cfg["modelos"])
    for m in modelos:
        encoder = cargar_encoder(cfg, m, cfg["modelos"][m])
        with torch.no_grad():
            acts = [encoder.capas(x[i:i + 550]) for i in range(0, len(x), 550)]
        for capa in CAPAS:
            z = torch.cat([a[capa].float() for a in acts]).view(M, 11, -1)
            anclas = torch.from_numpy(cargar_embedding(cfg, m, capa, "anclas")).to(DISPOSITIVO)
            pca = Pca(anclas, rango(anclas))
            G[m, capa, "cruda"] = metricas(z)
            G[m, capa, "blanqueada"] = metricas((z @ pca.base) / pca.std)
        del encoder
    print("métricas listas", f"{time.time() - t0:.0f}s", flush=True)

    por_modelo = pd.DataFrame([{"modelo": m, "capa": c, "geometria": g, **describir(valor)} for (m, c, g), valor in G.items()])
    filas = []
    for capa in CAPAS:
        for geometria in ["cruda", "blanqueada"]:
            for i, a in enumerate(modelos):
                for b in modelos[i + 1:]:
                    filas.append({"A": a, "B": b, "capa": capa, "geometria": geometria,
                                  "tipos": " / ".join(sorted([tipo_de(cfg, a), tipo_de(cfg, b)])),
                                  "similitud_metrica": similitud(G[a, capa, geometria], G[b, capa, geometria]),
                                  "acuerdo_local": acuerdo_local(G[a, capa, geometria], G[b, capa, geometria])})
            for m in modelos:
                filas.append({"A": m, "B": "pixeles", "capa": capa, "geometria": geometria, "tipos": "con píxeles",
                              "similitud_metrica": similitud(G[m, capa, geometria], G["pixeles", capa, "cruda"]),
                              "acuerdo_local": acuerdo_local(G[m, capa, geometria], G["pixeles", capa, "cruda"])})
    pares = pd.DataFrame(filas)

    # ¿Predice el parecido de las métricas la transferencia de E3 (ronda 2, a la misma profundidad)?
    transferencia = cargar_transferencia(cfg, "transferencia_ronda2.csv")
    transferencia = transferencia[(transferencia.capa_A == transferencia.capa_B) & (transferencia.A != transferencia.B)
                                  & transferencia.mapa.isin(["procrustes", "whitened", "blanqueada"])]
    transferencia = transferencia.replace({"mapa": {"whitened": "blanqueada"}}).rename(columns={"capa_A": "capa"})
    simetricas = pd.concat([pares, pares.rename(columns={"A": "B", "B": "A"})])
    simetricas = simetricas[simetricas.geometria == "blanqueada"]
    prediccion = transferencia.merge(simetricas, on=["A", "B", "capa"])[
        ["A", "B", "capa", "mapa", "retencion", "cka", "retrieval_anclas", "similitud_metrica", "acuerdo_local"]]
    resumen_prediccion = []
    for (mapa, capa), sub in list(prediccion.groupby(["mapa", "capa"])) + [((m, "todas"), s) for m, s in prediccion.groupby("mapa")]:
        fila = {"mapa": mapa, "capa": capa, "n": len(sub)}
        for col in ["similitud_metrica", "acuerdo_local", "cka", "retrieval_anclas"]:
            fila[col] = spearmanr(sub[col], sub.retencion, nan_policy="omit")[0]
        resumen_prediccion.append(fila)
    resumen_prediccion = pd.DataFrame(resumen_prediccion).round(3)

    por_modelo.round(4).to_csv(ruta_salida(cfg, "resultados", "e9_por_modelo.csv"), index=False)
    pares.round(4).to_csv(ruta_salida(cfg, "resultados", "e9_pares.csv"), index=False)
    prediccion.round(4).to_csv(ruta_salida(cfg, "resultados", "e9_prediccion.csv"), index=False)
    resumen_prediccion.to_csv(ruta_salida(cfg, "resultados", "e9_prediccion_resumen.csv"), index=False)

    pd.set_option("display.width", 220)
    print(por_modelo.pivot_table(index=["geometria", "modelo"], columns="capa", values="parecido_al_mundo", sort=False).round(2).to_string())
    print(pares.groupby(["geometria", "capa", "tipos"])[["similitud_metrica", "acuerdo_local"]].mean().round(3).to_string())
    print(resumen_prediccion.to_string())
    figura(cfg, por_modelo, prediccion)
    apuntar_tiempo(cfg, "E9 métrica inducida", time.time() - t0)


if __name__ == "__main__":
    main()
