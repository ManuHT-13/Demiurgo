import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from celeba_contenido import acierto_balanceado, entrenar_sonda
from celeba_transferencia import aplicar, es_especialista, retencion
from comun import DISPOSITIVO, apuntar_tiempo, cargar_config, cargar_embedding, fijar_semilla, ruta_salida
from mapas import Pca, ajustar, rango

# ¿Añade el donante mapeado algo sobre los atributos del receptor que no esté ya en las etiquetas de la tarea del donante?
# Para cada receptor B y cada grupo de etiquetas g de otra tarea se ajusta una regresión logística con
#   solo las etiquetas de g                    -> "solo_etiquetas"
#   etiquetas de g + lo que la sonda de B lee  -> "con_mapeo"
#   en el donante mapeado a B
# en la primera mitad de la evaluación y se mide en la segunda. El donante puede ser un especialista de la tarea g,
# una red sin entrenar o el autoencoder: con las mismas etiquetas, la diferencia entre ellos es lo que aporta el donante.

CAPAS_EXCESO = ["c2", "c3", "c4"]
MAPAS = ["procrustes", "blanqueada"]


def tipo_donante(spec):
    if spec.get("sin_entrenar"):
        return "sin_entrenar"
    if spec.get("reconstruccion"):
        return "autoencoder"
    return "especialista"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_celeba_ae.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    fijar_semilla(cfg["semilla"])
    t0 = time.time()
    atributos = json.load(open(ruta_salida(cfg, "datos", "atributos.json")))
    y_eval = torch.from_numpy(np.load(ruta_salida(cfg, "embeddings", "etiquetas_eval.npy"))).float().to(DISPOSITIVO)
    mitad = len(y_eval) // 2
    ajuste, prueba = slice(0, mitad), slice(mitad, None)

    modelos = list(cfg["modelos"])
    sondas = {m: {c: {k: v.to(DISPOSITIVO) for k, v in s.items()} for c, s in torch.load(ruta_salida(cfg, "sondas", f"{m}.pt")).items()}
              for m in modelos}
    generador = torch.Generator(device=DISPOSITIVO).manual_seed(cfg["semilla"])
    filas = []
    for B in modelos:
        spec_b = cfg["modelos"][B]
        if not es_especialista(spec_b):
            continue
        cols = [atributos.index(a) for a in cfg["grupos"][spec_b["grupo"]]]
        for capa in CAPAS_EXCESO:
            zb = {s: torch.from_numpy(cargar_embedding(cfg, B, capa, s)).to(DISPOSITIVO) for s in ["anclas", "eval"]}
            techos = acierto_balanceado(aplicar(sondas[B][capa], zb["eval"][prueba], cols), y_eval[prueba][:, cols])
            for grupo in cfg["grupos"]:
                if grupo == spec_b["grupo"]:
                    continue
                etiquetas = y_eval[:, [atributos.index(a) for a in cfg["grupos"][grupo]]] * 2 - 1
                sonda = entrenar_sonda(etiquetas[ajuste], y_eval[ajuste][:, cols])
                with torch.no_grad():
                    solo = retencion(acierto_balanceado(sonda(etiquetas[prueba]), y_eval[prueba][:, cols]), techos)
                donantes = [A for A in modelos if A != B and (cfg["modelos"][A].get("grupo") == grupo and es_especialista(cfg["modelos"][A])
                                                              or not es_especialista(cfg["modelos"][A]))]
                for A in donantes:
                    za = {s: torch.from_numpy(cargar_embedding(cfg, A, capa, s)).to(DISPOSITIVO) for s in ["anclas", "eval"]}
                    k = min(rango(za["anclas"]), rango(zb["anclas"]))
                    pa, pb = Pca(za["anclas"], k), Pca(zb["anclas"], k)
                    for mapa in MAPAS:
                        f = ajustar(mapa, pa.a_k(za["anclas"]), pb.a_k(zb["anclas"]), generador)
                        leido = aplicar(sondas[B][capa], pb.desde_k(f(pa.a_k(za["eval"]))), cols)
                        leido = (leido - leido[ajuste].mean(0)) / (leido[ajuste].std(0) + 1e-4)
                        juntos = torch.cat([etiquetas, leido], dim=1)
                        sonda = entrenar_sonda(juntos[ajuste], y_eval[ajuste][:, cols])
                        with torch.no_grad():
                            con_mapeo = retencion(acierto_balanceado(sonda(juntos[prueba]), y_eval[prueba][:, cols]), techos)
                        filas.append({"B": B, "capa": capa, "grupo_etiquetas": grupo, "A": A,
                                      "donante": tipo_donante(cfg["modelos"][A]), "mapa": mapa,
                                      "solo_etiquetas": solo, "con_mapeo": con_mapeo, "ganancia": con_mapeo - solo})
        print("receptor", B, f"{time.time() - t0:.0f}s", flush=True)

    tabla = pd.DataFrame(filas)
    tabla.round(4).to_csv(ruta_salida(cfg, "resultados", "exceso_sobre_etiquetas.csv"), index=False)
    resumen = tabla.groupby(["mapa", "capa", "donante"])[["solo_etiquetas", "con_mapeo", "ganancia"]].mean().round(3)
    resumen.to_csv(ruta_salida(cfg, "resultados", "exceso_sobre_etiquetas_resumen.csv"))
    pd.set_option("display.width", 200)
    print(resumen.to_string())
    apuntar_tiempo(cfg, "CelebA exceso sobre etiquetas", time.time() - t0)


if __name__ == "__main__":
    main()
