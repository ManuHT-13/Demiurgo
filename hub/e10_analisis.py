import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

from comun import cargar_config, ruta_salida

# Tablas, comparaciones pareadas por semilla y figuras de E10

COLORES = {"scratch": "#257de0", "backbone": "#f47230", "geo": "#00b894", "backbone_geo": "#f2a600", "control": "#ee7fac"}
ESTILOS = {"scratch": "-", "backbone": "--", "geo": "-", "backbone_geo": "--", "control": ":"}
COMPARACIONES = [("geo", "scratch"), ("geo", "backbone"), ("geo", "control"), ("backbone_geo", "backbone"), ("control", "scratch")]
MEDIDAS = ["final_test", "ultima_epoca_test", "pasos_umbral", "segundos_umbral", "pasos_umbral_estricto", "segundos_umbral_estricto", "auc_primera_epoca"]


def cargar_ejecuciones(cfg):
    ejecuciones = []
    for ruta in sorted(ruta_salida(cfg, "curvas", "x").parent.glob("*.json")):
        info = json.load(open(ruta))
        info["curva"] = pd.read_csv(ruta.with_suffix(".csv"))
        ejecuciones.append(info)
    return ejecuciones


def primer_cruce(curva, umbral, columna):
    encima = curva[curva.test >= umbral]
    return encima[columna].iloc[0] if len(encima) else np.nan


def medidas(ejecuciones, umbral, umbral_estricto, techo):
    filas = []
    for e in ejecuciones:
        c = e["curva"]
        primera = c[c.epoca <= 1]
        filas.append({
            "condicion": e["condicion"], "semilla": e["semilla"],
            "final_test": c.test.iloc[-1], "final_val": c.val.iloc[-1],
            # medida secundaria, añadida tras ver el ruido entre evaluaciones: media de las evaluaciones de la última época
            "ultima_epoca_test": c.test[c.epoca > c.epoca.iloc[-1] - 1].mean(), "retencion": (c.test.iloc[-1] - 0.5) / (techo - 0.5),
            "pasos_umbral": primer_cruce(c, umbral, "paso"), "segundos_umbral": primer_cruce(c, umbral, "segundos"),
            "gflops_umbral": primer_cruce(c, umbral, "gflops"),
            "pasos_umbral_estricto": primer_cruce(c, umbral_estricto, "paso"),
            "segundos_umbral_estricto": primer_cruce(c, umbral_estricto, "segundos"),
            # acierto medio en la primera época (área bajo la curva en pasos, dividida por la duración)
            "auc_primera_epoca": np.trapezoid(primera.test, primera.epoca) / primera.epoca.iloc[-1],
            "segundos_por_epoca": c.segundos.iloc[-1] / c.epoca.iloc[-1],
            "gflops_por_paso": e["gflops_paso_tarea"] + e["gflops_paso_geo"],
            "geo_a_A_final": c.get("geo_a_A", pd.Series([np.nan])).iloc[-1],
        })
    return pd.DataFrame(filas)


def bootstrap(diferencias, n=10000):
    rng = np.random.default_rng(0)
    medias = rng.choice(diferencias, (n, len(diferencias))).mean(1)
    return np.percentile(medias, [2.5, 97.5])


def comparar(tabla, comparaciones):
    filas = []
    for a, b in comparaciones:
        if a not in set(tabla.condicion) or b not in set(tabla.condicion):
            continue
        pa, pb = tabla[tabla.condicion == a].set_index("semilla"), tabla[tabla.condicion == b].set_index("semilla")
        semillas = pa.index.intersection(pb.index)
        for m in MEDIDAS:
            d = (pa.loc[semillas, m] - pb.loc[semillas, m]).dropna().values
            if len(d) < 2:
                continue
            bajo, alto = bootstrap(d)
            filas.append({"comparacion": f"{a} - {b}", "medida": m, "n": len(d), "media": d.mean(), "ic95_bajo": bajo,
                          "ic95_alto": alto, "p_t_pareada": ttest_rel(d, np.zeros_like(d)).pvalue if d.std() > 0 else np.nan,
                          "p_wilcoxon": wilcoxon(d).pvalue if np.any(d != 0) else np.nan,
                          "a_favor_de_a": int((d > 0).sum() if m in ("final_test", "ultima_epoca_test", "auc_primera_epoca") else (d < 0).sum())})
    return pd.DataFrame(filas)


def resumir(tabla):
    columnas = ["final_test", "ultima_epoca_test", "retencion", "pasos_umbral", "segundos_umbral", "gflops_umbral", "pasos_umbral_estricto",
                "segundos_umbral_estricto", "auc_primera_epoca", "segundos_por_epoca", "gflops_por_paso", "geo_a_A_final"]
    g = tabla.groupby("condicion", sort=False)[columnas]
    return g.mean().add_suffix("_media").join(g.std().add_suffix("_sd")).join(g.size().rename("semillas"))


def banda(eje, ejecuciones, condicion, x, rejilla, y="test"):
    curvas = [np.interp(rejilla, e["curva"][x], e["curva"][y]) for e in ejecuciones if e["condicion"] == condicion]
    if not curvas:
        return
    curvas = np.array(curvas)
    media, sd = curvas.mean(0), curvas.std(0)
    eje.plot(rejilla, media, color=COLORES[condicion], ls=ESTILOS[condicion], lw=2, label=f"{condicion} (n={len(curvas)})")
    eje.fill_between(rejilla, media - sd, media + sd, color=COLORES[condicion], alpha=0.15, lw=0)


def figura(ejecuciones, x, etiqueta, umbral, titulo, ruta):
    fig, ejes = plt.subplots(1, 2, figsize=(13, 4.5))
    final = max(e["curva"][x].iloc[-1] for e in ejecuciones)
    inicio = max(e["curva"][x][e["curva"].epoca <= 0.5].iloc[-1] for e in ejecuciones)
    for eje, limite, nombre in [(ejes[0], final, "entrenamiento completo"), (ejes[1], inicio, "zoom: primera media época")]:
        rejilla = np.linspace(0, limite, 400)
        for condicion in COLORES:
            banda(eje, ejecuciones, condicion, x, rejilla)
        eje.set(xlabel=etiqueta, title=nombre, xlim=(0, limite))
        eje.grid(alpha=0.3, lw=0.5)
        for lado in ["top", "right"]:
            eje.spines[lado].set_visible(False)
    ejes[0].set_ylim(0.85, None)
    ejes[0].set_ylabel("acierto balanceado en test (boca)")
    ejes[1].set_ylim(0.5, None)
    ejes[1].axhline(umbral, color="0.4", lw=1, ls="--")
    ejes[1].text(inicio, umbral, "90 % del final de scratch ", ha="right", va="bottom", fontsize=8, color="0.3")
    ejes[1].legend(loc="lower right", frameon=False)
    fig.suptitle(titulo + " (media ± desviación entre semillas)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def figura_geometria(ejecuciones, titulo, ruta):
    fig, eje = plt.subplots(figsize=(6.5, 4))
    rejilla = np.linspace(0, 5, 400)
    for condicion in COLORES:
        banda(eje, ejecuciones, condicion, "epoca", rejilla, "geo_a_A")
    eje.set(xlabel="épocas", ylabel="1 − cos(G_B, G_A) en las 256 anclas", title=titulo, xlim=(0, 5), ylim=(0, None))
    eje.grid(alpha=0.3, lw=0.5)
    for lado in ["top", "right"]:
        eje.spines[lado].set_visible(False)
    eje.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_geo.yaml")
    parser.add_argument("--lam", default="1")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    todas = cargar_ejecuciones(cfg)
    sufijo = lambda e: (f"_l{args.lam}" if e["condicion"] in ("geo", "backbone_geo", "control") else "")
    misma = [e for e in todas if e["ancho"] == 1 and e["nombre"] == f"{e['condicion']}{sufijo(e)}_s{e['semilla']}"]
    estrecha = [e for e in todas if e["ancho"] != 1 and e["nombre"] == f"{e['condicion']}{sufijo(e)}_ancho{e['ancho']:g}_s{e['semilla']}"]

    techo = np.mean([e["curva"].test.iloc[-1] for e in misma if e["condicion"] == "scratch"])
    salida = []
    for escenario, ejecuciones in [("misma_arquitectura", misma), ("ancho_0.5", estrecha)]:
        if not ejecuciones:
            continue
        final_scratch = np.mean([e["curva"].test.iloc[-1] for e in ejecuciones if e["condicion"] == "scratch"])
        umbral, estricto = 0.9 * final_scratch, 0.5 + 0.95 * (final_scratch - 0.5)
        tabla = medidas(ejecuciones, umbral, estricto, techo)
        tabla.round(4).to_csv(ruta_salida(cfg, "resultados", f"por_semilla_{escenario}.csv"), index=False)
        resumen = resumir(tabla)
        resumen.round(4).to_csv(ruta_salida(cfg, "resultados", f"resumen_{escenario}.csv"))
        pruebas = comparar(tabla, COMPARACIONES)
        pruebas.round(4).to_csv(ruta_salida(cfg, "resultados", f"comparaciones_{escenario}.csv"), index=False)
        print(f"\n=== {escenario}: umbral {umbral:.4f}, estricto {estricto:.4f}, techo de la retención {techo:.4f}")
        pd.set_option("display.width", 250)
        print(resumen.round(4).T.to_string())
        print(pruebas.round(4).to_string())
        nombre = "misma arquitectura" if escenario == "misma_arquitectura" else "B con la mitad de canales"
        figura(ejecuciones, "epoca", "épocas", umbral, f"Acierto frente a épocas, {nombre}",
               ruta_salida(cfg, "figuras", f"acierto_epocas_{escenario}.png"))
        figura(ejecuciones, "segundos", "segundos de entrenamiento (sin evaluación)", umbral,
               f"Acierto frente a tiempo de reloj, {nombre}", ruta_salida(cfg, "figuras", f"acierto_segundos_{escenario}.png"))
        figura(ejecuciones, "gflops", "GFLOPs acumulados", umbral, f"Acierto frente a cómputo, {nombre}",
               ruta_salida(cfg, "figuras", f"acierto_gflops_{escenario}.png"))
        figura_geometria(ejecuciones, f"Distancia geométrica a A en c3, {nombre}",
                         ruta_salida(cfg, "figuras", f"geometria_{escenario}.png"))
        salida.append(tabla.assign(escenario=escenario))

    # barrido de λ (geo, semilla 0): acierto final en validación, el criterio de elección
    barrido = pd.DataFrame([{"lam": e["lam"], "val": e["curva"].val.iloc[-1], "test": e["curva"].test.iloc[-1],
                             "geo_a_A": e["curva"].geo_a_A.iloc[-1]}
                            for e in todas if e["condicion"] == "geo" and e["ancho"] == 1 and e["semilla"] == 0]).sort_values("lam")
    barrido.round(4).to_csv(ruta_salida(cfg, "resultados", "barrido_lambda.csv"), index=False)
    print("\nbarrido de λ (geo, semilla 0):\n", barrido.round(4).to_string(index=False))
    fig, eje = plt.subplots(figsize=(5, 3.5))
    eje.plot(barrido.lam, barrido.val, "o-", color=COLORES["geo"], lw=2, ms=8, label="geo, validación")
    referencia = [e["curva"].val.iloc[-1] for e in misma if e["condicion"] == "scratch" and e["semilla"] == 0]
    if referencia:
        eje.axhline(referencia[0], color=COLORES["scratch"], lw=1.5, ls="--", label="scratch, validación")
    eje.set(xscale="log", xlabel="λ", ylabel="acierto balanceado final", title="Barrido de λ (semilla 0)")
    eje.legend(frameon=False)
    eje.grid(alpha=0.3, lw=0.5)
    fig.tight_layout()
    fig.savefig(ruta_salida(cfg, "figuras", "barrido_lambda.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
