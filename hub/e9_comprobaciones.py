import argparse
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr

from comun import CAPAS, DISPOSITIVO, NUM_VALORES, apuntar_tiempo, cargar_config, cargar_encoder, fijar_semilla, ruta_salida
from e3_figuras import cargar_transferencia, factores_receptor
from e8_platon import tipo
from e9_metrica_inducida import CIRCULARES, CONTINUOS, M, crear_vecindarios, metricas, similitud

# Comprobaciones de E9 pedidas en la revisión:
#   1. Línea base del contenido del donante: si la sonda del donante para los factores del receptor predice la
#      retención igual que G, la métrica no aporta nada. Se da también la correlación parcial de G controlando el
#      contenido.
#   2. La transferencia con Procrustes se predice con la métrica cruda (y no solo con la blanqueada).
#   3. "Parecido a la métrica del mundo" depende de las unidades de cada factor. Se calcula con dos convenciones:
#      un paso de factor = 1 (la de E9) y todo el rango del factor = 1.

ARCHIVOS_CONTENIDO = ["contenido_por_capa.csv", "contenido_por_capa_semillas.csv", "contenido_por_capa_controles.csv"]


def parcial(x, y, control):
    # Spearman parcial: correlación de los residuos de los rangos tras quitar el control
    rx, ry, rc = (rankdata(v) for v in (x, y, control))
    residuo = lambda r: r - np.polyval(np.polyfit(rc, r, 1), rc)
    return np.corrcoef(residuo(rx), residuo(ry))[0, 1]


def contenido_donante(cfg, filas):
    contenido = pd.concat([pd.read_csv(ruta_salida(cfg, "resultados", a)) for a in ARCHIVOS_CONTENIDO])
    sonda = contenido.set_index(["modelo", "capa", "factor"]).sonda
    azar = contenido.groupby("factor").azar.first()
    valores = []
    for a, b, capa in zip(filas.A, filas.B, filas.capa):
        rets = [(sonda[a, capa, f] - azar[f]) / (sonda[b, capa, f] - azar[f]) for f in factores_receptor(cfg, b)
                if sonda[b, capa, f] - azar[f] > 0.2]
        valores.append(np.mean(rets) if rets else np.nan)
    return valores


def prediccion(cfg):
    pares = pd.read_csv(ruta_salida(cfg, "resultados", "e9_pares.csv"))
    pares = pares[pares.B != "pixeles"]
    anchas = pares.pivot_table(index=["A", "B", "capa"], columns="geometria", values="similitud_metrica").reset_index()
    anchas = pd.concat([anchas, anchas.rename(columns={"A": "B", "B": "A"})])
    t = cargar_transferencia(cfg, "transferencia_ronda2.csv")
    t = t[(t.capa_A == t.capa_B) & (t.A != t.B) & t.mapa.isin(["procrustes", "whitened", "blanqueada"])]
    t = t.replace({"mapa": {"whitened": "blanqueada"}}).rename(columns={"capa_A": "capa"})
    t = t.merge(anchas, on=["A", "B", "capa"])
    t["contenido_donante"] = contenido_donante(cfg, t)
    t["pares"] = ["tareas distintas" if tipo(cfg["modelos"][a]) == tipo(cfg["modelos"][b]) == "especialista"
                  and cfg["modelos"][a]["objetivo"] != cfg["modelos"][b]["objetivo"] else "resto"
                  for a, b in zip(t.A, t.B)]

    grupos = list(t.groupby(["mapa", "capa"])) + [((m, "todas"), s) for m, s in t.groupby("mapa")]
    grupos = [("todos", clave, s) for clave, s in grupos] + \
             [("tareas distintas", clave, s[s.pares == "tareas distintas"]) for clave, s in grupos]
    filas = []
    for conjunto, (mapa, capa), sub in grupos:
        sub = sub.dropna(subset=["retencion", "contenido_donante", "cruda", "blanqueada", "cka"])
        fila = {"pares": conjunto, "mapa": mapa, "capa": capa, "n": len(sub)}
        for col in ["blanqueada", "cruda", "cka", "contenido_donante"]:
            fila[f"rho_{col}"] = spearmanr(sub[col], sub.retencion)[0]
        for col in ["blanqueada", "cruda", "cka"]:
            fila[f"parcial_{col}_sin_contenido"] = parcial(sub[col], sub.retencion, sub.contenido_donante)
        filas.append(fila)
    return pd.DataFrame(filas).round(3)


def unidades(cfg):
    imagenes, _ = crear_vecindarios(cfg)
    x = torch.from_numpy(imagenes.reshape(-1, 64, 64, 3)).permute(0, 3, 1, 2).float().div(255).to(DISPOSITIVO)
    # pasar de "un paso = 1" a "todo el rango = 1": en los circulares el rango son n pasos (la vuelta entera),
    # en los lineales n - 1
    pasos_por_rango = torch.tensor([NUM_VALORES[f] if f in CIRCULARES else NUM_VALORES[f] - 1 for f in CONTINUOS],
                                   dtype=torch.float32, device=DISPOSITIVO)
    escala = torch.diag(pasos_por_rango)
    identidad = torch.eye(5, device=DISPOSITIVO).expand(M, 5, 5)

    def fila(modelo, capa, G):
        return {"modelo": modelo, "capa": capa, "un_paso": similitud(G, identidad),
                "todo_el_rango": similitud(escala @ G @ escala, identidad)}

    filas = [fila("pixeles", "-", metricas(x.flatten(1).view(M, 11, -1)))]
    for m in cfg["modelos"]:
        encoder = cargar_encoder(cfg, m, cfg["modelos"][m])
        with torch.no_grad():
            acts = [encoder.capas(x[i:i + 550]) for i in range(0, len(x), 550)]
        for capa in CAPAS:
            filas.append(fila(m, capa, metricas(torch.cat([a[capa].float() for a in acts]).view(M, 11, -1))))
    return pd.DataFrame(filas).round(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_ronda2.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    fijar_semilla(cfg["semilla"])
    t0 = time.time()
    pd.set_option("display.width", 220)

    pred = prediccion(cfg)
    pred.to_csv(ruta_salida(cfg, "resultados", "e9_comprobacion_contenido.csv"), index=False)
    print(pred.to_string())
    uni = unidades(cfg)
    uni.to_csv(ruta_salida(cfg, "resultados", "e9_comprobacion_unidades.csv"), index=False)
    print(uni.pivot_table(index="modelo", columns="capa", values=["un_paso", "todo_el_rango"], sort=False).to_string())
    apuntar_tiempo(cfg, "E9 comprobaciones", time.time() - t0)


if __name__ == "__main__":
    main()
