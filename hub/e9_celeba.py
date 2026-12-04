import argparse
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from celeba_transferencia import cargar_red, categoria, es_especialista
from comun import (CAPAS, DISPOSITIVO, apuntar_tiempo, cargar_config, cargar_datos, cargar_embedding, fijar_semilla,
                   indices_split, ruta_salida)
from e9_comprobaciones import parcial
from e9_metrica_inducida import acuerdo_local, metricas, similitud
from mapas import Pca, cka_lineal, rango

# E9 en CelebA: la métrica inducida sin conocer el mundo.
#
# En 3D Shapes los vecinos de cada punto eran pasos de un factor. Aquí no hay factores, así que se prueban dos
# vecindarios sin etiquetas alrededor de 400 caras de evaluación:
#   - transformaciones: un paso atrás y otro adelante en brillo, contraste, desplazamiento, rotación y zoom
#     (misma estructura que en 3D Shapes: G de 5 x 5);
#   - vecinos: las 8 caras reales más cercanas en píxeles. Sus diferencias con la base son direcciones tangentes al
#     manifold de los datos; G = J Jᵀ (8 x 8) compara cómo cada red estira esas direcciones.
# La pregunta es la misma: ¿predice el parecido de las métricas la transferencia mejor que CKA?

M = 400
TRANSFORMACIONES = ["brillo", "contraste", "desplazamiento", "rotacion", "zoom"]


def transformar(x, nombre, signo):
    if nombre == "brillo":
        return (x + signo * 0.04).clamp(0, 1)
    if nombre == "contraste":
        media = x.mean(dim=(1, 2, 3), keepdim=True)
        return ((x - media) * (1 + signo * 0.08) + media).clamp(0, 1)
    # transformaciones geométricas con una rejilla afín (2 píxeles, 5 grados, 5%)
    theta = torch.zeros(len(x), 2, 3, device=x.device)
    theta[:, 0, 0] = theta[:, 1, 1] = 1
    if nombre == "desplazamiento":
        theta[:, 0, 2] = signo * 2 / 32
    elif nombre == "rotacion":
        angulo = math.radians(5) * signo
        theta[:, 0, 0] = theta[:, 1, 1] = math.cos(angulo)
        theta[:, 0, 1], theta[:, 1, 0] = -math.sin(angulo), math.sin(angulo)
    elif nombre == "zoom":
        theta[:, 0, 0] = theta[:, 1, 1] = 1 + signo * 0.05
    rejilla = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, rejilla, padding_mode="border", align_corners=False)


def crear_vecindarios(cfg, k_vecinos, reduccion):
    imagenes, _, particion = cargar_datos(cfg)
    idx_eval = indices_split(particion, "eval")
    todas = torch.from_numpy(imagenes[idx_eval]).permute(0, 3, 1, 2).float().div(255).to(DISPOSITIVO)
    bases = np.random.default_rng(cfg["semilla"]).choice(len(idx_eval), M, replace=False)
    x = todas[bases]

    # transformaciones: base, y por cada una un paso atrás y otro adelante (11 imágenes por punto)
    grupo = [x]
    for nombre in TRANSFORMACIONES:
        grupo += [transformar(x, nombre, -1), transformar(x, nombre, 1)]

    # vecinos: las caras de evaluación más cercanas en píxeles, reducidas (a 16x16 por defecto, para que cuente la forma general)
    pequenas = F.avg_pool2d(todas, reduccion).flatten(1)
    distancias = torch.cdist(pequenas[bases], pequenas)
    distancias[torch.arange(M), torch.from_numpy(bases).to(DISPOSITIVO)] = float("inf")
    vecinos = distancias.topk(k_vecinos, largest=False).indices
    grupo += [todas[vecinos[:, i]] for i in range(k_vecinos)]
    return torch.stack(grupo, 1)                             # (M, 11 + K, 3, 64, 64)


def metricas_vecinos(z):
    J = z[:, 11:] - z[:, :1]                                 # (M, K, d)
    return J @ J.transpose(1, 2)


def spearman(a, b):
    return spearmanr(a, b, nan_policy="omit")[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_celeba_ae_semillas.yaml")
    parser.add_argument("--sufijo", default="", help="se añade a los nombres de los resultados (para pruebas)")
    parser.add_argument("--k_vecinos", type=int, default=8)
    parser.add_argument("--reduccion", type=int, default=4, help="los vecinos se buscan en píxeles reducidos por este factor")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    fijar_semilla(cfg["semilla"])
    t0 = time.time()

    x = crear_vecindarios(cfg, args.k_vecinos, args.reduccion)
    n_por_punto = x.shape[1]
    x = x.flatten(0, 1)
    modelos = list(cfg["modelos"])
    G, anclas = {}, {}
    for m in modelos:
        red = cargar_red(cfg, m)
        with torch.no_grad():
            acts = [red.capas(x[i:i + 1000]) for i in range(0, len(x), 1000)]
        for capa in CAPAS:
            z = torch.cat([a[capa].float() for a in acts]).view(M, n_por_punto, -1)
            anclas[m, capa] = torch.from_numpy(cargar_embedding(cfg, m, capa, "anclas")[:5000]).to(DISPOSITIVO)
            pca = Pca(anclas[m, capa], rango(anclas[m, capa]))
            for geometria, zg in [("cruda", z), ("blanqueada", (z @ pca.base) / pca.std)]:
                G[m, capa, geometria, "transformaciones"] = metricas(zg[:, :11])
                G[m, capa, geometria, "vecinos"] = metricas_vecinos(zg)
    print("métricas listas", f"{time.time() - t0:.0f}s", flush=True)

    filas = []
    for capa in CAPAS:
        for i, a in enumerate(modelos):
            for b in modelos[i + 1:]:
                fila = {"A": a, "B": b, "capa": capa, "cka": cka_lineal(anclas[a, capa], anclas[b, capa])}
                for geometria in ["cruda", "blanqueada"]:
                    for vecindario in ["transformaciones", "vecinos"]:
                        ga, gb = G[a, capa, geometria, vecindario], G[b, capa, geometria, vecindario]
                        fila[f"metrica_{vecindario}_{geometria}"] = similitud(ga, gb)
                        fila[f"acuerdo_{vecindario}_{geometria}"] = acuerdo_local(ga, gb)
                filas.append(fila)
    pares = pd.DataFrame(filas)
    pares.round(4).to_csv(ruta_salida(cfg, "resultados", f"e9_pares{args.sufijo}.csv"), index=False)

    # ¿Predicen la transferencia de CelebA? (receptor siempre especialista; la puntuación es simétrica)
    # Línea base: el contenido del donante (su sonda para los atributos del receptor), que en 3D Shapes predecía
    # mucho mejor que cualquier puntuación sin etiquetas. Se da también la correlación parcial de cada puntuación
    # descontando ese contenido.
    simetricas = pd.concat([pares, pares.rename(columns={"A": "B", "B": "A"})])
    # "vecinos_mas_cka": media de los rangos de la métrica con vecinos (cruda) y de CKA, sin ajustar nada
    puntuaciones = [c for c in pares.columns if c.startswith("metrica_") or c.startswith("acuerdo_")] + ["cka", "vecinos_mas_cka"]
    sondas = pd.read_csv(ruta_salida(cfg, "resultados", "transferencia_sondas.csv"))
    contenido = sondas[["A", "B", "capa", "contenido_donante"]]
    resumen = []
    for tabla in ["sondas", "stitching"]:
        t = pd.read_csv(ruta_salida(cfg, "resultados", f"transferencia_{tabla}.csv")).merge(simetricas, on=["A", "B", "capa"])
        if "contenido_donante" not in t:
            t = t.merge(contenido, on=["A", "B", "capa"])
        for mapa in ["procrustes", "blanqueada"]:
            for conjunto, sub in [("todos", t), ("sin misma tarea", t[t.categoria != "misma tarea, otra semilla"])]:
                for capa, s in list(sub.groupby("capa")) + [("todas", sub)]:
                    s = s.dropna(subset=[mapa, "contenido_donante"])
                    s = s.assign(vecinos_mas_cka=s.metrica_vecinos_cruda.rank() + s.cka.rank())
                    fila = {"tabla": tabla, "mapa": mapa, "pares": conjunto, "capa": capa, "n": len(s),
                            "contenido_donante": spearman(s.contenido_donante, s[mapa])}
                    fila.update({p: spearman(s[p], s[mapa]) for p in puntuaciones})
                    fila.update({f"parcial_{p}": parcial(s[p], s[mapa], s.contenido_donante) for p in puntuaciones})
                    resumen.append(fila)
    resumen = pd.DataFrame(resumen).round(3)
    resumen.to_csv(ruta_salida(cfg, "resultados", f"e9_prediccion_resumen{args.sufijo}.csv"), index=False)

    pares["categoria"] = [categoria(cfg, a, b) if es_especialista(cfg["modelos"][b]) else
                          " / ".join(sorted([("especialista" if es_especialista(cfg["modelos"][m]) else
                                              "sin_entrenar" if cfg["modelos"][m].get("sin_entrenar") else "autoencoder")
                                             for m in (a, b)]))
                          for a, b in zip(pares.A, pares.B)]
    pd.set_option("display.width", 250)
    columnas = ["metrica_transformaciones_blanqueada", "metrica_vecinos_blanqueada", "metrica_vecinos_cruda", "cka"]
    print(pares.groupby(["capa", "categoria"])[columnas].mean().round(3).to_string())
    cols = ["tabla", "mapa", "pares", "capa", "n", "contenido_donante", "metrica_transformaciones_blanqueada",
            "metrica_vecinos_blanqueada", "metrica_transformaciones_cruda", "metrica_vecinos_cruda", "cka", "vecinos_mas_cka",
            "parcial_metrica_vecinos_cruda", "parcial_metrica_transformaciones_blanqueada", "parcial_cka"]
    print(resumen[resumen.pares == "sin misma tarea"][cols].to_string())
    apuntar_tiempo(cfg, "E9 CelebA", time.time() - t0)


if __name__ == "__main__":
    main()
