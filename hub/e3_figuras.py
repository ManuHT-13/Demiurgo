import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from comun import (CAPAS, DISPOSITIVO, FACTORES, NUM_VALORES, cargar_config, cargar_datos, cargar_decoder,
                   cargar_embedding, indices_split, ruta_salida)
from mapas import Pca, ajustar

MAPAS = ["procrustes", "blanqueada", "ridge", "mlp", "aleatoria", "barajada"]
COLORES = {"procrustes": "C0", "blanqueada": "C2", "ridge": "C1", "mlp": "C4", "aleatoria": "0.5", "barajada": "0.75"}


def tipo(cfg, m):
    spec = cfg["modelos"][m]
    if spec.get("barajar"):
        return "aleatorio"
    if spec.get("sin_entrenar"):
        return "sin_entrenar"
    if spec["objetivo"] in ("reconstruccion", "simclr"):
        return "no_supervisado"
    return "especialista"


def factores_receptor(cfg, modelo):
    if tipo(cfg, modelo) == "especialista":
        return cfg["modelos"][modelo]["objetivo"]
    return FACTORES


def cargar_transferencia(cfg, nombre="transferencia_por_capa_y_par.csv"):
    df = pd.read_csv(ruta_salida(cfg, "resultados", nombre))
    techos = df[df.mapa == "identidad"][["B", "capa_B"] + [f"acc_{f}" for f in FACTORES]]
    techos = techos.rename(columns={f"acc_{f}": f"techo_{f}" for f in FACTORES})
    df = df.merge(techos, on=["B", "capa_B"])
    for f in FACTORES:
        azar = 1 / NUM_VALORES[f]
        util = df[f"techo_{f}"] - azar > 0.2
        df[f"ret_{f}"] = np.where(util, (df[f"acc_{f}"] - azar) / (df[f"techo_{f}"] - azar), np.nan)
    df["retencion"] = [np.nanmean(fila) if not np.isnan(fila).all() else np.nan
                       for fila in (df.loc[i, [f"ret_{f}" for f in factores_receptor(cfg, b)]].to_numpy(float)
                                    for i, b in zip(df.index, df.B))]
    df["retencion_6"] = df[[f"ret_{f}" for f in FACTORES]].mean(axis=1)
    return df


def categoria(cfg, a, b):
    ta, tb = tipo(cfg, a), tipo(cfg, b)
    if ta == "especialista" and tb == "especialista":
        if cfg["modelos"][a]["objetivo"] != cfg["modelos"][b]["objetivo"]:
            return "tareas distintas"
        misma_arquitectura = ("resnet" in cfg["modelos"][a]) == ("resnet" in cfg["modelos"][b])
        return "misma tarea, otra semilla" if misma_arquitectura else "misma tarea, otra arquitectura"
    if ta == "no_supervisado" and tb == "especialista":
        return "no supervisado -> especialista"
    if ta == "especialista" and tb == "no_supervisado":
        return "especialista -> no supervisado"
    if ta in ("aleatorio", "sin_entrenar") and tb == "especialista":
        return f"{ta} -> especialista"
    return None


def figura_profundidad(cfg, df):
    misma = df[(df.capa_A == df.capa_B) & (df.A != df.B)].copy()
    misma["categoria"] = [categoria(cfg, a, b) for a, b in zip(misma.A, misma.B)]
    categorias = ["misma tarea, otra semilla", "misma tarea, otra arquitectura", "tareas distintas",
                  "no supervisado -> especialista", "especialista -> no supervisado", "aleatorio -> especialista",
                  "sin_entrenar -> especialista"]
    fig, ejes = plt.subplots(1, len(categorias), figsize=(3.2 * len(categorias), 3.2), sharey=True)
    for eje, cat in zip(ejes, categorias):
        sub = misma[misma.categoria == cat]
        for mapa in MAPAS:
            medias = sub[sub.mapa == mapa].groupby("capa_B").retencion.mean().reindex(CAPAS)
            estilo = "--" if mapa in ("aleatoria", "barajada") else "-"
            eje.plot(CAPAS, medias.values, estilo, marker="o", ms=3, color=COLORES[mapa], label=mapa)
        eje.set_title(f"{cat}\n({sub[['A', 'B']].drop_duplicates().shape[0]} pares)", fontsize=8)
        eje.axhline(0, color="k", lw=0.5)
        eje.set_ylim(-0.1, 1.05)
    ejes[0].set_ylabel("retención (0 = azar, 1 = techo del receptor)")
    ejes[-1].legend(fontsize=7)
    fig.suptitle("Transferencia a la misma profundidad: sonda del receptor sobre el embedding mapeado", fontsize=9)
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", "e3_transferencia_por_profundidad.png"), dpi=140)


def figura_mapas_de_calor(cfg, df, pares):
    fig, ejes = plt.subplots(2, len(pares), figsize=(2.6 * len(pares), 5.4))
    for i, (a, b) in enumerate(pares):
        for fila_eje, mapa in enumerate(["procrustes", "aleatoria"]):
            sub = df[(df.A == a) & (df.B == b) & (df.mapa == mapa)]
            if sub.empty:
                continue
            m = sub.pivot(index="capa_A", columns="capa_B", values="retencion").reindex(index=CAPAS, columns=CAPAS)
            eje = ejes[fila_eje, i]
            eje.imshow(m.values, vmin=0, vmax=1, cmap="viridis")
            for p in range(5):
                for q in range(5):
                    if not np.isnan(m.values[p, q]):
                        eje.text(q, p, f"{m.values[p, q]:.2f}", ha="center", va="center", fontsize=6, color="w")
            eje.set_xticks(range(5), CAPAS, fontsize=7)
            eje.set_yticks(range(5), CAPAS, fontsize=7)
            eje.set_xlabel(f"capa de {b}", fontsize=7)
            eje.set_ylabel(f"capa de {a}", fontsize=7)
            eje.set_title(f"{a} -> {b}\n{mapa}", fontsize=7)
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", "e3_mapas_de_calor.png"), dpi=140)


def figura_decoder(cfg, casos):
    imagenes, _, particion = cargar_datos(cfg)
    idx = indices_split(particion, "eval")[:6]
    reales = imagenes[idx]
    del imagenes
    filas = [("real", reales / 255.0)]
    for a, la, b, lb in casos:
        if not ruta_salida(cfg, "modelos", f"decoder_{b}_{lb}.pt").exists():
            continue
        za = {s: torch.from_numpy(cargar_embedding(cfg, a, la, s)).to(DISPOSITIVO) for s in ["anclas", "eval"]}
        zb = {s: torch.from_numpy(cargar_embedding(cfg, b, lb, s)).to(DISPOSITIVO) for s in ["anclas", "eval"]}
        k = min(za["anclas"].shape[1], zb["anclas"].shape[1])
        pa, pb = Pca(za["anclas"], k), Pca(zb["anclas"], k)
        decoder = cargar_decoder(cfg, b, lb, zb["eval"].shape[1])
        generador = torch.Generator(device=DISPOSITIVO).manual_seed(0)
        with torch.no_grad():
            filas.append((f"dec_{b}({b}.{lb})\ntecho", decoder(zb["eval"][:6]).permute(0, 2, 3, 1).cpu().numpy()))
            for mapa in ["procrustes", "blanqueada", "aleatoria"]:
                f = ajustar(mapa, pa.a_k(za["anclas"]), pb.a_k(zb["anclas"]), generador)
                rec = decoder(pb.desde_k(f(pa.a_k(za["eval"][:6]))))
                filas.append((f"{a}.{la} -> {b}.{lb}\n{mapa}", rec.permute(0, 2, 3, 1).cpu().numpy()))
    if len(filas) == 1:
        return
    fig, ejes = plt.subplots(len(filas), 6, figsize=(6, 1.05 * len(filas)))
    for i, (titulo, imgs) in enumerate(filas):
        for j in range(6):
            ejes[i, j].imshow(np.clip(imgs[j], 0, 1))
            ejes[i, j].set_xticks([])
            ejes[i, j].set_yticks([])
        ejes[i, 0].set_ylabel(titulo, rotation=0, ha="right", va="center", fontsize=6)
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", "e3_decoder_traducido.png"), dpi=140)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    df = cargar_transferencia(cfg)
    df = df[df.A.isin(df.B.unique())]
    figura_profundidad(cfg, df)
    figura_mapas_de_calor(cfg, df, [("forma_s0", "forma_s1"), ("r18_forma", "forma_s0"), ("forma_s0", "r18_forma"),
                                    ("r18_forma", "color_s0"), ("color_s0", "r18_forma"), ("r18_simclr", "r18_forma"),
                                    ("r18_forma", "r18_simclr"), ("r18_simclr", "color_s0"), ("r18_aleatorio", "r18_forma"),
                                    ("sin_entrenar", "color_s0")])
    figura_decoder(cfg, [("forma_s0", "emb", "forma_s1", "emb"), ("r18_forma", "emb", "forma_s0", "emb"),
                         ("r18_forma", "emb", "color_s0", "emb"), ("r18_forma", "c3", "r18_simclr", "c3"),
                         ("color_s0", "c3", "r18_simclr", "c3"), ("r18_simclr", "c3", "autoencoder", "c3")])

    distintos = df[df.A != df.B]
    resumen = distintos.groupby("mapa")[["retencion", "retencion_6", "retrieval"]].mean().round(3)
    print(resumen)
    resumen.to_csv(ruta_salida(cfg, "resultados", "e3_resumen_por_mapa.csv"))
    misma = distintos[(distintos.capa_A == distintos.capa_B)].copy()
    misma["categoria"] = [categoria(cfg, a, b) for a, b in zip(misma.A, misma.B)]
    tabla = misma.pivot_table(index=["categoria", "capa_B"], columns="mapa", values="retencion").round(3)
    print(tabla)
    tabla.to_csv(ruta_salida(cfg, "resultados", "e3_resumen_por_categoria_y_capa.csv"))


if __name__ == "__main__":
    main()
