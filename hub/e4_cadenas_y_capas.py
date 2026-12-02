import argparse
import itertools
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from comun import (CAPAS, DISPOSITIVO, FACTORES, NUM_VALORES, apuntar_tiempo, cargar_config, cargar_embedding,
                   ruta_salida)
from e3_alineacion import aplicar_sonda
from e3_figuras import cargar_transferencia, categoria, factores_receptor
from mapas import Pca, ajustar

PUNTUACIONES = {"retrieval_anclas": 1, "similitud_procrustes": 1, "estabilidad_grados": -1, "cka": 1}


def deteccion_de_capas(cfg, df):
    proc = df[(df.mapa == "procrustes") & (df.A != df.B)].dropna(subset=["retencion"])
    filas = []
    for nombre, signo in PUNTUACIONES.items():
        rho, p = spearmanr(signo * proc[nombre], proc.retencion)
        filas.append({"puntuacion": nombre, "grupo": "todos", "spearman": round(rho, 3), "p": p, "n": len(proc)})
        for cat, sub in proc.groupby([categoria(cfg, a, b) or "otros" for a, b in zip(proc.A, proc.B)]):
            rho, p = spearmanr(signo * sub[nombre], sub.retencion)
            filas.append({"puntuacion": nombre, "grupo": cat, "spearman": round(rho, 3), "p": p, "n": len(sub)})
    correlaciones = pd.DataFrame(filas)

    # Para cada par de modelos, elegir el par de capas con cada puntuación y ver qué retención se obtiene
    eleccion = []
    for (a, b), sub in proc.groupby(["A", "B"]):
        fila = {"A": a, "B": b, "oraculo": sub.retencion.max(), "media_al_azar": sub.retencion.mean()}
        for nombre, signo in PUNTUACIONES.items():
            mejor = sub.loc[(signo * sub[nombre]).idxmax()]
            fila[nombre] = mejor.retencion
            fila[f"{nombre}_capas"] = f"{mejor.capa_A}->{mejor.capa_B}"
        eleccion.append(fila)
    eleccion = pd.DataFrame(eleccion)

    fig, ejes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for eje, nombre in zip(ejes, PUNTUACIONES):
        eje.scatter(proc[nombre], proc.retencion, s=4, alpha=0.4)
        rho = correlaciones[(correlaciones.puntuacion == nombre) & (correlaciones.grupo == "todos")].spearman.iloc[0]
        eje.set_title(f"{nombre}\nSpearman {PUNTUACIONES[nombre] * rho:+.2f}", fontsize=8)
        eje.set_xlabel(nombre, fontsize=8)
    ejes[0].set_ylabel("retención real (Procrustes)")
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", "e4_puntuaciones_vs_transferencia.png"), dpi=140)
    return correlaciones, eleccion


def cadenas(cfg, df):
    modelos = list(cfg["modelos"])
    techos = df[df.mapa == "identidad"].set_index(["B", "capa_B"])
    y_eval = torch.from_numpy(np.load(ruta_salida(cfg, "embeddings", "etiquetas_eval.npy"))).to(DISPOSITIVO)
    filas = []
    for capa in CAPAS:
        z, pca, sondas = {}, {}, {}
        for m in modelos:
            z[m] = {s: torch.from_numpy(cargar_embedding(cfg, m, capa, s)).to(DISPOSITIVO) for s in ["anclas", "eval"]}
        k = min(z[m]["anclas"].shape[1] for m in modelos)
        for m in modelos:
            pca[m] = Pca(z[m]["anclas"], k)
            guardadas = torch.load(ruta_salida(cfg, "sondas", f"{m}.pt"))
            sondas[m] = {f: {clave: v.to(DISPOSITIVO) for clave, v in guardadas[(capa, f)].items()} for f in FACTORES}
        coords = {m: {s: pca[m].a_k(z[m][s]) for s in z[m]} for m in modelos}
        for tipo in ["procrustes", "blanqueada"]:
            mapas = {(a, b): ajustar(tipo, coords[a]["anclas"], coords[b]["anclas"])
                     for a, b in itertools.permutations(modelos, 2)}
            filas += cadenas_de_una_capa(cfg, capa, tipo, k, modelos, coords, pca, sondas, mapas, techos, y_eval)
        print("cadenas", capa, flush=True)
    return pd.DataFrame(filas)


def cadenas_de_una_capa(cfg, capa, tipo, k, modelos, coords, pca, sondas, mapas, techos, y_eval):
    filas = []
    for a, b, c in itertools.permutations(modelos, 3):
        directo = pca[c].desde_k(mapas[a, c](coords[a]["eval"]))
        cadena = pca[c].desde_k(mapas[b, c](mapas[a, b](coords[a]["eval"])))
        fila = {"capa": capa, "mapa": tipo, "k": k, "A": a, "B": b, "C": c,
                "distancia_relativa": ((cadena - directo).norm() / (directo - pca[c].media).norm()).item()}
        ret_d, ret_c = [], []
        for f in factores_receptor(cfg, c):
            j = FACTORES.index(f)
            azar, techo = 1 / NUM_VALORES[f], techos.loc[(c, capa), f"acc_{f}"]
            if techo - azar <= 0.2:
                continue
            acc_d = (aplicar_sonda(sondas[c][f], directo) == y_eval[:, j]).float().mean().item()
            acc_c = (aplicar_sonda(sondas[c][f], cadena) == y_eval[:, j]).float().mean().item()
            ret_d.append((acc_d - azar) / (techo - azar))
            ret_c.append((acc_c - azar) / (techo - azar))
        fila["ret_directa"] = np.mean(ret_d) if ret_d else np.nan
        fila["ret_cadena"] = np.mean(ret_c) if ret_c else np.nan
        filas.append(fila)
    return filas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    t0 = time.time()
    df = cargar_transferencia(cfg)

    correlaciones, eleccion = deteccion_de_capas(cfg, df)
    correlaciones.to_csv(ruta_salida(cfg, "resultados", "e4_correlaciones.csv"), index=False)
    eleccion.round(3).to_csv(ruta_salida(cfg, "resultados", "e4_eleccion_de_capas.csv"), index=False)
    print(correlaciones[correlaciones.grupo == "todos"])
    print(eleccion[["oraculo", "media_al_azar"] + list(PUNTUACIONES)].mean().round(3))

    tabla = cadenas(cfg, df)
    tabla["ratio"] = tabla.ret_cadena / tabla.ret_directa
    tabla.round(4).to_csv(ruta_salida(cfg, "resultados", "e4_cadenas.csv"), index=False)
    resumen = tabla.groupby(["mapa", "capa"])[["ret_directa", "ret_cadena", "distancia_relativa"]].mean().round(3)
    print(resumen)
    resumen.to_csv(ruta_salida(cfg, "resultados", "e4_cadenas_resumen.csv"))
    apuntar_tiempo(cfg, "E4", time.time() - t0)


if __name__ == "__main__":
    main()
