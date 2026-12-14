import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from comun import cargar_config, ruta_salida

# Resumen de E10b (pocas etiquetas): acierto en test en el mejor punto de validación, acierto final y comparaciones
# pareadas por semilla frente a scratch y frente al control

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="config_geo_pocas.yaml")
args = parser.parse_args()
cfg = cargar_config(args.config)

filas = []
for ruta in sorted(ruta_salida(cfg, "curvas", "x").parent.glob("*.json")):
    info = json.load(open(ruta))
    c = pd.read_csv(ruta.with_suffix(".csv"))
    mejor = c.val.idxmax()
    filas.append({"condicion": info["condicion"], "lam": info["lam"], "n": info["n_etiquetas"], "semilla": info["semilla"],
                  "test_mejor_val": c.test[mejor], "paso_mejor_val": c.paso[mejor], "test_final": c.test.iloc[-1],
                  "test_max": c.test.max(), "geo_a_A": c.geo_a_A.iloc[-1], "segundos": c.segundos.iloc[-1]})
tabla = pd.DataFrame(filas)
tabla.round(4).to_csv(ruta_salida(cfg, "resultados", "por_semilla.csv"), index=False)
pd.set_option("display.width", 250)
print(tabla.groupby(["n", "condicion", "lam"])[["test_mejor_val", "test_final", "paso_mejor_val", "geo_a_A", "segundos"]]
      .agg(["mean", "std", "count"]).round(4).to_string())

comparaciones = []
for (n, lam), sub in tabla.groupby(["n", "lam"]):
    if lam == 0:
        continue
    base = tabla[(tabla.n == n) & (tabla.lam == 0)]
    for condicion in sub.condicion.unique():
        for referencia, ref in [("scratch", base[base.condicion == "scratch"]), ("control", sub[sub.condicion == "control"]),
                                ("backbone", base[base.condicion == "backbone"])]:
            if condicion == referencia or ref.empty:
                continue
            a = sub[sub.condicion == condicion].set_index("semilla").test_mejor_val
            b = ref.set_index("semilla").test_mejor_val
            comunes = a.index.intersection(b.index)
            d = (a[comunes] - b[comunes]).values
            if len(d) == 0:
                continue
            comparaciones.append({"n": n, "lam": lam, "comparacion": f"{condicion} - {referencia}", "semillas": len(d),
                                  "media": d.mean(), "min": d.min(), "max": d.max(),
                                  "p_t_pareada": ttest_rel(d, np.zeros_like(d)).pvalue if len(d) > 1 else np.nan})
comparaciones = pd.DataFrame(comparaciones)
comparaciones.round(4).to_csv(ruta_salida(cfg, "resultados", "comparaciones.csv"), index=False)
print(comparaciones.round(4).to_string())
