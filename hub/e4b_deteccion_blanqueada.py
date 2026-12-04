import argparse
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from comun import CAPAS, DISPOSITIVO, FACTORES, NUM_VALORES, apuntar_tiempo, cargar_config, cargar_embedding, ruta_salida
from e3_figuras import cargar_transferencia, factores_receptor
from mapas import Pca, procrustes

# Puntuaciones sin etiquetas calculadas tras blanquear, con las anclas partidas en dos mitades:
# se ajusta con la primera y se mide con la segunda.
N_GALERIA = 2000
TOP_CCA = 10


def puntuaciones(za, zb, k):
    mitad = len(za) // 2
    pa, pb = Pca(za[:mitad], k), Pca(zb[:mitad], k)
    a1, b1 = pa.a_k(za[:mitad]), pb.a_k(zb[:mitad])
    sa, sb = a1.std(0), b1.std(0)
    a1, b1 = a1 / sa, b1 / sb
    a2, b2 = pa.a_k(za[mitad:]) / sa, pb.a_k(zb[mitad:]) / sb

    r = procrustes(a1, b1)
    mapeado = a2 @ r
    g = min(N_GALERIA, len(a2))
    aciertos = torch.cdist(mapeado[:g], b2[:g]).argmin(1) == torch.arange(g, device=DISPOSITIVO)
    centrado_m, centrado_b = mapeado - mapeado.mean(0), b2 - b2.mean(0)
    corr = (centrado_m * centrado_b).sum(0) / (centrado_m.norm(dim=0) * centrado_b.norm(dim=0))

    # CCA: en el espacio PCA blanqueado, los vectores singulares de la covarianza cruzada son las direcciones canónicas
    u, _, vt = torch.linalg.svd(a1.T @ b1 / len(a1))
    ca, cb = a2 @ u[:, :TOP_CCA], b2 @ vt[:TOP_CCA].T
    ca, cb = ca - ca.mean(0), cb - cb.mean(0)
    cca = (ca * cb).sum(0) / (ca.norm(dim=0) * cb.norm(dim=0))
    return {"retrieval_blanqueado": aciertos.float().mean().item(), "correlacion_blanqueada": corr.mean().item(),
            f"cca_top{TOP_CCA}": cca.mean().item()}


def acierto_absoluto(cfg, fila):
    valores = [(fila[f"acc_{f}"] - 1 / NUM_VALORES[f]) / (1 - 1 / NUM_VALORES[f]) for f in factores_receptor(cfg, fila["B"])]
    return float(np.mean(valores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    t0 = time.time()

    df = cargar_transferencia(cfg)
    df = df[(df.A != df.B) & df.mapa.isin(["procrustes", "blanqueada"])].copy()
    df["absoluto"] = [acierto_absoluto(cfg, fila) for _, fila in df.iterrows()]
    modelos = sorted(set(df.A))

    emb = {(m, c): torch.from_numpy(cargar_embedding(cfg, m, c, "anclas")).to(DISPOSITIVO) for m in modelos for c in CAPAS}
    filas = []
    for (a, la, b, lb), _ in df.groupby(["A", "capa_A", "B", "capa_B"]):
        k = min(emb[a, la].shape[1], emb[b, lb].shape[1])
        filas.append({"A": a, "capa_A": la, "B": b, "capa_B": lb, **puntuaciones(emb[a, la], emb[b, lb], k)})
    nuevas = pd.DataFrame(filas)
    df = df.merge(nuevas, on=["A", "capa_A", "B", "capa_B"])
    df.round(4).to_csv(ruta_salida(cfg, "resultados", "e4b_puntuaciones_blanqueadas.csv"), index=False)

    nombres = ["cka", "similitud_procrustes", "retrieval_anclas", "retrieval_blanqueado", "correlacion_blanqueada", f"cca_top{TOP_CCA}"]
    correlaciones, eleccion = [], []
    for mapa, sub in df.groupby("mapa"):
        for nombre in nombres:
            rho, p = spearmanr(sub[nombre], sub.absoluto)
            correlaciones.append({"mapa": mapa, "puntuacion": nombre, "spearman": round(rho, 3), "p": p})
        for (a, b), par in sub.groupby(["A", "B"]):
            fila = {"mapa": mapa, "A": a, "B": b, "oraculo": par.absoluto.max(), "media_al_azar": par.absoluto.mean()}
            for nombre in nombres:
                mejor = par.loc[par[nombre].idxmax()]
                fila[nombre] = mejor.absoluto
                fila[f"{nombre}_capas"] = f"{mejor.capa_A}->{mejor.capa_B}"
            eleccion.append(fila)
    correlaciones, eleccion = pd.DataFrame(correlaciones), pd.DataFrame(eleccion)
    correlaciones.to_csv(ruta_salida(cfg, "resultados", "e4b_correlaciones.csv"), index=False)
    eleccion.round(3).to_csv(ruta_salida(cfg, "resultados", "e4b_eleccion_de_capas.csv"), index=False)

    print(correlaciones.pivot(index="puntuacion", columns="mapa", values="spearman"))
    print(eleccion.groupby("mapa")[["oraculo", "media_al_azar"] + nombres].mean().round(3).T)
    for nombre in nombres:
        print(nombre, eleccion[eleccion.mapa == "blanqueada"][f"{nombre}_capas"].value_counts().head(4).to_dict())
    apuntar_tiempo(cfg, "E4b deteccion blanqueada", time.time() - t0)


if __name__ == "__main__":
    main()
