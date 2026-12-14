from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Figuras del informe del 2026-12-04: maestro -> alumno (E10c) y poda (E11)

RAIZ = Path(__file__).resolve().parent
SALIDA = RAIZ / "salidas_geo_maestro" / "figuras"
SALIDA.mkdir(parents=True, exist_ok=True)
COLORES = {"scratch": "#257de0", "kd": "#f47230", "geo_maestro_emb": "#00b894", "geo_maestro_c3": "#f2a600",
           "control_emb": "#ee7fac", "geo_emb": "#008a17"}
NOMBRES = {"scratch": "scratch", "kd": "KD (logits del maestro)", "geo_maestro_emb": "geometría del maestro en emb",
           "geo_maestro_c3": "geometría del maestro en c3", "control_emb": "control: geometría de red aleatoria",
           "geo_emb": "geometría de un maestro de pelo"}
ESTILOS = {"scratch": "-", "kd": "--", "geo_maestro_emb": "-", "geo_maestro_c3": "-.", "control_emb": ":", "geo_emb": ":"}


def curva(condicion, n, semilla):
    sufijo = {"scratch": "scratch_ancho0.5", "kd": "kd_l1_ancho0.5"}.get(condicion)
    if sufijo:
        nombre = f"{sufijo}_n{n}_s{semilla}"
    else:
        base, capa = condicion.rsplit("_", 1)
        nombre = f"{base}_l1_ancho0.5_n{n}_{capa}_s{semilla}"
    return pd.read_csv(RAIZ / "salidas_geo_maestro" / "curvas" / f"{nombre}.csv")


def mejor(c):
    return c.test[c.val.idxmax()]


def limpiar(eje):
    eje.grid(alpha=0.3, lw=0.5)
    for lado in ["top", "right"]:
        eje.spines[lado].set_visible(False)


# 1. acierto frente a número de etiquetas
fig, eje = plt.subplots(figsize=(6.5, 4.2))
etiquetas = [300, 1000, 5000]
for condicion in ["scratch", "kd", "geo_maestro_emb"]:
    valores = np.array([[mejor(curva(condicion, n, s)) for s in range(3)] for n in etiquetas])
    eje.errorbar(etiquetas, valores.mean(1), yerr=valores.std(1, ddof=1), color=COLORES[condicion], ls=ESTILOS[condicion],
                 lw=2, marker="o", ms=8, capsize=3, label=NOMBRES[condicion])
eje.axhline(0.891, color="0.4", lw=1, ls="--")
eje.text(5000, 0.891, "red grande, 54.257 etiquetas ", ha="right", va="bottom", fontsize=8, color="0.3")
eje.set(xscale="log", xticks=etiquetas, xticklabels=[str(n) for n in etiquetas], xlabel="caras etiquetadas del alumno",
        ylabel="acierto balanceado en test (boca)", title="Alumno con la mitad de canales (3 semillas)")
eje.minorticks_off()
eje.legend(frameon=False, loc="center left")
limpiar(eje)
fig.tight_layout()
fig.savefig(SALIDA / "acierto_frente_a_etiquetas.png", dpi=130)
plt.close(fig)

# 2. curvas de entrenamiento con 1.000 etiquetas
fig, eje = plt.subplots(figsize=(7.5, 4.5))
rejilla = np.linspace(0, 1000, 300)
for condicion in COLORES:
    curvas = np.array([np.interp(rejilla, curva(condicion, 1000, s).paso, curva(condicion, 1000, s).test) for s in range(3)])
    eje.plot(rejilla, curvas.mean(0), color=COLORES[condicion], ls=ESTILOS[condicion], lw=2, label=NOMBRES[condicion])
    eje.fill_between(rejilla, curvas.mean(0) - curvas.std(0), curvas.mean(0) + curvas.std(0), color=COLORES[condicion],
                     alpha=0.15, lw=0)
eje.set(xlabel="pasos", ylabel="acierto balanceado en test (boca)", ylim=(0.5, 0.9), xlim=(0, 1000),
        title="1.000 etiquetas, alumno con la mitad de canales (media ± desviación, 3 semillas)")
eje.legend(frameon=False, loc="lower right", fontsize=8)
limpiar(eje)
fig.tight_layout()
fig.savefig(SALIDA / "curvas_n1000.png", dpi=130)
plt.close(fig)

# 3. poda: acierto frente a fracción de canales quitados, por tarea (modelos distintos: a y c)
poda = pd.read_csv(RAIZ / "salidas_poda" / "resultados" / "poda.csv")
poda = poda[poda.modelo.str.endswith(("_a", "_c"))]
criterios = {"azar": "#9c9c9c", "magnitud": "#257de0", "activacion": "#f2a600", "geometria_local": "#ee7fac",
             "geometria_emb": "#00b894"}
fig, ejes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for eje, grupo in zip(ejes, ["boca", "pelo"]):
    sub = poda[poda.grupo == grupo].groupby(["criterio", "fraccion"]).test.mean().unstack(0)
    for criterio, color in criterios.items():
        eje.plot(sub.index, sub[criterio], color=color, lw=2, marker="o", ms=6, label=criterio.replace("_", " "))
    eje.set(xlabel="fracción de canales quitados en c1-c4", title=f"especialistas en {grupo} (2 modelos, sin reentrenar)")
    limpiar(eje)
ejes[0].set_ylabel("acierto balanceado en test")
ejes[1].legend(frameon=False)
fig.tight_layout()
fig.savefig(SALIDA / "poda.png", dpi=130)
plt.close(fig)
print("figuras en", SALIDA)
