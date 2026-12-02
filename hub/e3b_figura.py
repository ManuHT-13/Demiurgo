import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comun import NUM_VALORES, cargar_config, ruta_salida

MAPAS = {"procrustes": "C0", "whitened": "C2", "affine": "C1", "random": "0.5", "barajada": "0.75"}
CAPAS = ["c2", "c3", "c4"]


def categoria(cfg, donante, receptor):
    a, b = cfg["modelos"][donante], cfg["modelos"][receptor]
    if a.get("barajar"):
        return "aleatorio -> especialista"
    if a["objetivo"] == "simclr":
        return "simclr -> especialista"
    return "misma tarea" if a["objetivo"] == b["objetivo"] else "tareas distintas"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    d = pd.read_csv(ruta_salida(cfg, "resultados", "e3b_stitching.csv"))
    columnas = [c for c in d if c.startswith("acc_")]
    techos = d[d.mapa == "identidad"].set_index(["receptor", "capa"])[columnas]

    retencion = []
    for fila in d.itertuples(index=False):
        valores = []
        for c in columnas:
            acierto = getattr(fila, c)
            if np.isnan(acierto):
                continue
            azar = 1 / NUM_VALORES[c[4:]]
            valores.append((acierto - azar) / (techos.loc[(fila.receptor, fila.capa), c] - azar))
        retencion.append(np.mean(valores))
    d["retencion"] = retencion
    d = d[d.mapa != "identidad"].copy()
    d["categoria"] = [categoria(cfg, a, b) for a, b in zip(d.donante, d.receptor)]
    tabla = d.pivot_table(index=["categoria", "capa"], columns="mapa", values="retencion").round(3)
    tabla.to_csv(ruta_salida(cfg, "resultados", "e3b_stitching_resumen.csv"))
    print(tabla[list(MAPAS)].to_string())

    categorias = ["misma tarea", "tareas distintas", "simclr -> especialista", "aleatorio -> especialista"]
    fig, ejes = plt.subplots(1, len(categorias), figsize=(3.3 * len(categorias), 3.2), sharey=True)
    for eje, cat in zip(ejes, categorias):
        sub = d[d.categoria == cat]
        for mapa, color in MAPAS.items():
            medias = sub[sub.mapa == mapa].groupby("capa").retencion.mean().reindex(CAPAS)
            eje.plot(CAPAS, medias.values, "--" if mapa in ("random", "barajada") else "-", marker="o", ms=3,
                     color=color, label=mapa)
        eje.set_title(f"{cat}\n({sub[['donante', 'receptor']].drop_duplicates().shape[0]} pares)", fontsize=8)
        eje.axhline(0, color="k", lw=0.5)
        eje.set_ylim(-0.1, 1.05)
    ejes[0].set_ylabel("retención (0 = azar, 1 = receptor intacto)")
    ejes[-1].legend(fontsize=7)
    fig.suptitle("Stitching real: activaciones del donante mapeadas por posición, la receptora termina su pase", fontsize=9)
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", "e3b_stitching_por_profundidad.png"), dpi=140)


if __name__ == "__main__":
    main()
