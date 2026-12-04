import argparse
import time

import numpy as np
import pandas as pd
import torch

from comun import (CAPAS, DISPOSITIVO, FACTORES, NUM_VALORES, apuntar_tiempo, cargar_config, cargar_datos, cargar_embedding,
                   fijar_semilla, indices_split, ruta_salida)
from e8_platon import FACTORES_CIRCULARES, N, a_rangos, categoria, correlacion, distancias, distancias_mundo, regresion, tipo
from mapas import Pca, rango

# E8b: E8 con un modelo del mundo flexible.
#
# En E8 el "mundo" era una suma de distancias por factor, y todo lo que no encajaba quedaba en el residuo. Pero en
# 3D Shapes cada imagen es función de sus factores, así que ese residuo era mundo no aditivo, no algo ajeno al mundo.
# Aquí el modelo del mundo es cualquier función de las diferencias entre factores: la distancia esperada para cada
# combinación de diferencias (cuántos pasos de tono de suelo, de pared, de objeto, de escala, de forma y de
# orientación separan a las dos imágenes). Se estima con la media de los demás pares con la misma combinación
# (dejando fuera el propio par, para no sobreajustar).
#
# Lo que este modelo no explica depende de dónde están las dos imágenes en el mundo, no solo de cuánto difieren:
# son deformaciones locales del manifold. La pregunta: ¿comparten las redes esas deformaciones locales, o solo la
# geometría homogénea del mundo?


def diferencias_en_pasos(y, pares):
    columnas = []
    for j, f in enumerate(FACTORES):
        a, b = y[pares[0], j], y[pares[1], j]
        n = NUM_VALORES[f]
        d = (a - b).abs()
        if f in FACTORES_CIRCULARES:
            d = torch.minimum(d, n - d)
        if f == "shape":
            d = (d > 0).long()
        columnas.append(d)
    return torch.stack(columnas, 1)


def clave_combinacion(diferencias):
    # cada combinación de diferencias -> un entero
    clave = torch.zeros(len(diferencias), dtype=torch.long, device=diferencias.device)
    for j in range(diferencias.shape[1]):
        clave = clave * (int(diferencias[:, j].max()) + 1) + diferencias[:, j]
    return torch.unique(clave, return_inverse=True)[1]


def mundo_flexible(d, clave, validos):
    # media de los otros pares con la misma combinación de diferencias
    suma = torch.zeros(int(clave.max()) + 1, device=d.device).scatter_add_(0, clave, d)
    n = torch.bincount(clave).float()
    prediccion = (suma[clave] - d) / (n[clave] - 1)
    residuo = d[validos] - prediccion[validos]
    return 1 - residuo.var().item() / d[validos].var().item(), residuo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_ronda2.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    fijar_semilla(cfg["semilla"])
    t0 = time.time()

    imagenes, _, particion = cargar_datos(cfg)
    idx_eval = indices_split(particion, "eval")
    y_eval = np.load(ruta_salida(cfg, "embeddings", "etiquetas_eval.npy"))
    elegidas = np.random.default_rng(cfg["semilla"]).choice(len(idx_eval), N, replace=False)   # las mismas que E8
    y = torch.from_numpy(y_eval[elegidas]).to(DISPOSITIVO)
    pares = torch.triu_indices(N, N, 1, device=DISPOSITIVO)
    clave = clave_combinacion(diferencias_en_pasos(y, pares))
    validos = torch.bincount(clave)[clave] > 1
    print(f"{int(clave.max()) + 1} combinaciones de diferencias; {validos.float().mean():.1%} de los pares tienen otro par con la misma",
          flush=True)

    mundo_aditivo = [a_rangos(d) for d in distancias_mundo(y, pares).values()]
    pixeles = torch.from_numpy(imagenes[idx_eval[elegidas]]).float().div(255).flatten(1).to(DISPOSITIVO)
    pixeles = a_rangos(distancias(pixeles, pares))
    _, r2_pix_aditivo, _ = regresion(pixeles, mundo_aditivo)
    r2_pix_flexible, residuo_pixeles = mundo_flexible(pixeles, clave, validos)

    modelos = list(cfg["modelos"])
    filas = [{"modelo": "pixeles", "capa": "-", "geometria": "cruda", "r2_aditivo": r2_pix_aditivo, "r2_flexible": r2_pix_flexible}]
    filas_pares = []
    for capa in CAPAS:
        residuos, aditivos, totales = {}, {}, {}
        for m in modelos:
            anclas = torch.from_numpy(cargar_embedding(cfg, m, capa, "anclas")).to(DISPOSITIVO)
            z = torch.from_numpy(cargar_embedding(cfg, m, capa, "eval")[elegidas]).to(DISPOSITIVO)
            pca = Pca(anclas, rango(anclas))
            for geometria, x in [("cruda", z), ("blanqueada", pca.a_k(z) / pca.std)]:
                d = a_rangos(distancias(x, pares))
                _, r2_aditivo, residuo_aditivo = regresion(d, mundo_aditivo)
                r2_flexible, residuo = mundo_flexible(d, clave, validos)
                filas.append({"modelo": m, "tipo": tipo(cfg["modelos"][m]), "capa": capa, "geometria": geometria,
                              "r2_aditivo": r2_aditivo, "r2_flexible": r2_flexible,
                              "residuo_flexible_vs_pixeles": correlacion(residuo, residuo_pixeles)})
                residuos[m, geometria], aditivos[m, geometria], totales[m, geometria] = residuo, residuo_aditivo[validos], d[validos]
        for i, a in enumerate(modelos):
            for b in modelos[i + 1:]:
                for geometria in ["cruda", "blanqueada"]:
                    filas_pares.append({"A": a, "B": b, "capa": capa, "geometria": geometria, "categoria": categoria(cfg, a, b),
                                        "rsa_total": correlacion(totales[a, geometria], totales[b, geometria]),
                                        "rsa_residuo_aditivo": correlacion(aditivos[a, geometria], aditivos[b, geometria]),
                                        "rsa_residuo_flexible": correlacion(residuos[a, geometria], residuos[b, geometria])})
        print(capa, f"{time.time() - t0:.0f}s", flush=True)

    por_modelo = pd.DataFrame(filas)
    pares_df = pd.DataFrame(filas_pares)
    por_modelo.round(4).to_csv(ruta_salida(cfg, "resultados", "e8b_por_modelo.csv"), index=False)
    pares_df.round(4).to_csv(ruta_salida(cfg, "resultados", "e8b_pares.csv"), index=False)
    pd.set_option("display.width", 220)
    print(f"píxeles: R² aditivo {r2_pix_aditivo:.3f}, flexible {r2_pix_flexible:.3f}")
    print(por_modelo[por_modelo.geometria == "cruda"].pivot_table(index="modelo", columns="capa", values=["r2_aditivo", "r2_flexible"],
                                                                   sort=False).round(2).to_string())
    print(pares_df.groupby(["geometria", "capa", "categoria"])[["rsa_total", "rsa_residuo_aditivo", "rsa_residuo_flexible"]]
          .mean().round(3).to_string())
    apuntar_tiempo(cfg, "E8b mundo flexible", time.time() - t0)


if __name__ == "__main__":
    main()
