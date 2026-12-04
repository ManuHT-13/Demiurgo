import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comun import CAPAS, FACTORES, NUM_VALORES, cargar_config, ruta_salida
from e3_figuras import cargar_transferencia, categoria, factores_receptor

# Intervalos de la ronda 2. Tres "zoos" independientes de especialistas CNN, uno por semilla:
ZOOS = {0: ["forma_s0", "color_s0", "escala_orient"],
        1: ["forma_s1", "color_s1", "escala_orient_s1"],
        2: ["forma_s2", "color_s2", "escala_orient_s2"]}
MAPAS = ["procrustes", "blanqueada", "ridge", "affine", "aleatoria", "barajada"]


def categoria_r2(cfg, a, b):
    if a in ("autoencoder", "sin_entrenar"):
        return f"{a} -> especialista" if categoria(cfg, "forma_s0", b) else None
    return categoria(cfg, a, b)


def zoo_del_par(a, b):
    # par de tareas distintas dentro de un mismo zoo (r18_forma cuenta en todos)
    for s, zoo in ZOOS.items():
        if {a, b} <= set(zoo + ["r18_forma"]) and (a in zoo or b in zoo):
            return s
    return None


def resumir(filas, valor):
    # media y desviación entre pares; para tareas distintas, también entre los tres zoos
    salida = []
    for (cat, capa, mapa), sub in filas.groupby(["categoria", "capa", "mapa"]):
        fila = {"categoria": cat, "capa": capa, "mapa": mapa, "media": sub[valor].mean(), "sd_pares": sub[valor].std(),
                "n_pares": len(sub)}
        if cat == "tareas distintas":
            por_zoo = sub.dropna(subset=["zoo"]).groupby("zoo")[valor].mean()
            fila.update({f"zoo_{int(s)}": v for s, v in por_zoo.items()})
            fila["sd_zoos"] = por_zoo.std()
        salida.append(fila)
    return pd.DataFrame(salida).round(3)


def stitching(cfg, nombre):
    df = pd.read_csv(ruta_salida(cfg, "resultados", nombre))
    techos = df[df.mapa == "identidad"].set_index(["receptor", "capa"])
    filas = []
    for _, fila in df[df.mapa != "identidad"].iterrows():
        rets = []
        for f in factores_receptor(cfg, fila.receptor):
            azar = 1 / NUM_VALORES[f]
            rets.append((fila[f"acc_{f}"] - azar) / (techos.loc[(fila.receptor, fila.capa), f"acc_{f}"] - azar))
        filas.append({"A": fila.donante, "B": fila.receptor, "capa": fila.capa, "mapa": fila.mapa, "retencion": np.mean(rets)})
    return pd.DataFrame(filas).replace({"mapa": {"whitened": "blanqueada", "random": "aleatoria"}})


def figura(cfg, tablas):
    categorias = ["misma tarea, otra semilla", "misma tarea, otra arquitectura", "tareas distintas",
                  "sin_entrenar -> especialista", "autoencoder -> especialista", "no supervisado -> especialista"]
    fig, ejes = plt.subplots(len(tablas), len(categorias), figsize=(3 * len(categorias), 3 * len(tablas)), sharey=True, squeeze=False)
    for fila_ejes, (titulo, tabla) in zip(ejes, tablas.items()):
        for eje, cat in zip(fila_ejes, categorias):
            sub = tabla[tabla.categoria == cat]
            for mapa, color in [("procrustes", "C0"), ("blanqueada", "C2"), ("ridge", "C1"), ("affine", "C1"), ("aleatoria", "0.5")]:
                m = sub[sub.mapa == mapa].set_index("capa").reindex([c for c in CAPAS if c in set(sub.capa)])
                if m.media.isna().all():
                    continue
                banda = m.sd_zoos if cat == "tareas distintas" else m.sd_pares
                eje.errorbar(m.index, m.media, yerr=banda, marker="o", ms=3, capsize=2, color=color, label=mapa)
            eje.set_title(f"{titulo}\n{cat}", fontsize=8)
            eje.axhline(0, color="k", lw=0.5)
            eje.set_ylim(-0.1, 1.05)
        fila_ejes[0].set_ylabel("retención (barras: sd entre zoos\nen tareas distintas, entre pares en el resto)", fontsize=7)
    ejes[0, -1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", "e3_semillas.png"), dpi=140)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_ronda2.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    pd.set_option("display.width", 200)

    sondas = cargar_transferencia(cfg, "transferencia_ronda2.csv")
    sondas = sondas[(sondas.A != sondas.B) & (sondas.capa_A == sondas.capa_B)].rename(columns={"capa_B": "capa"})
    reales = stitching(cfg, "e3b_stitching_ronda2.csv")
    reales = reales[reales.A != reales.B]

    tablas = {}
    for titulo, filas in [("sondas (E3)", sondas), ("stitching real (E3b)", reales)]:
        filas = filas[filas.mapa.isin(MAPAS)].copy()
        filas["categoria"] = [categoria_r2(cfg, a, b) for a, b in zip(filas.A, filas.B)]
        filas["zoo"] = [zoo_del_par(a, b) for a, b in zip(filas.A, filas.B)]
        filas = filas.dropna(subset=["categoria", "retencion"])
        tablas[titulo] = resumir(filas, "retencion")
    tablas["sondas (E3)"].to_csv(ruta_salida(cfg, "resultados", "e3_semillas_resumen.csv"), index=False)
    tablas["stitching real (E3b)"].to_csv(ruta_salida(cfg, "resultados", "e3b_semillas_resumen.csv"), index=False)
    for titulo, tabla in tablas.items():
        print(titulo)
        print(tabla[tabla.mapa.isin(["procrustes", "blanqueada", "affine", "ridge", "aleatoria"])].to_string(index=False))
    figura(cfg, tablas)


if __name__ == "__main__":
    main()
