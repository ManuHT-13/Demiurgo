import argparse
import time

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

from comun import (DISPOSITIVO, FACTORES, NUM_VALORES, apuntar_tiempo, cargar_config, cargar_embedding, fijar_semilla,
                   ruta_salida)
from e3_alineacion import aplicar_sonda
from e3_figuras import factores_receptor
from mapas import Pca, procrustes

# Variante no emparejada: A y B ven imágenes distintas (dos mitades disjuntas de las anclas) y no se sabe
# qué imagen corresponde a cuál. Se busca la rotación con Gromov-Wasserstein (solo distancias internas)
# y con Wasserstein-Procrustes, y se compara con la rotación emparejada.


def sinkhorn(coste, eps, iteraciones=100):
    n, m = coste.shape
    log_p, log_q = -np.log(n), -np.log(m)
    f = torch.zeros(n, device=coste.device)
    g = torch.zeros(m, device=coste.device)
    for _ in range(iteraciones):
        f = eps * (log_p - torch.logsumexp((g[None] - coste) / eps, dim=1))
        g = eps * (log_q - torch.logsumexp((f[:, None] - coste) / eps, dim=0))
    return torch.exp((f[:, None] + g[None] - coste) / eps)


def gromov_wasserstein(c1, c2, eps, iteraciones, generador):
    # GW entrópico con pérdida cuadrática (Peyré et al., 2016), con un plan inicial perturbado para romper simetrías
    n, m = len(c1), len(c2)
    t = torch.rand(n, m, generator=generador, device=c1.device) + 0.5
    t = t / t.sum()
    constante = (c1 ** 2).mean(1)[:, None] + (c2 ** 2).mean(1)[None]
    for _ in range(iteraciones):
        coste = constante - 2 * c1 @ t @ c2.T
        t = sinkhorn(coste / coste.abs().max(), eps)
    perdida = ((constante - 2 * c1 @ t @ c2.T) * t).sum().item()
    return t, perdida


def geodesicas(x, vecinos):
    # grafo kNN simétrico + Dijkstra; se suben los vecinos hasta que el grafo es conexo
    d = torch.cdist(x, x)
    while True:
        cerca = d.topk(vecinos + 1, largest=False)
        filas = np.repeat(np.arange(len(x)), vecinos)
        cols = cerca.indices[:, 1:].cpu().numpy().ravel()
        pesos = cerca.values[:, 1:].cpu().numpy().ravel()
        grafo = csr_matrix((pesos, (filas, cols)), shape=(len(x), len(x)))
        grafo = grafo.maximum(grafo.T)
        if connected_components(grafo, directed=False)[0] == 1:
            break
        vecinos *= 2
    return torch.from_numpy(shortest_path(grafo, method="D", directed=False)).float().to(DISPOSITIVO), vecinos


def wasserstein_procrustes(a, b, r, eps, iteraciones):
    for _ in range(iteraciones):
        coste = torch.cdist(a @ r, b) ** 2
        plan = sinkhorn(coste / coste.mean(), eps)
        r = procrustes(a, len(a) * plan @ b)
    coste = torch.cdist(a @ r, b) ** 2
    return r, (sinkhorn(coste / coste.mean(), eps) * coste).sum().item()


def transferencia(cfg, B, sondas_b, pb, escala_b, y_eval, mapeado, techo):
    z = pb.desde_k(mapeado * escala_b)
    rets = []
    for f in factores_receptor(cfg, B):
        j, azar = FACTORES.index(f), 1 / NUM_VALORES[f]
        acc = (aplicar_sonda(sondas_b[f], z) == y_eval[:, j]).float().mean().item()
        rets.append((acc - azar) / (techo[f] - azar))
    return float(np.mean(rets))


def coincidencias(a, b, r, y_a, y_b):
    # para cada imagen de A, su vecina en B tras rotar: ¿comparten el valor de cada factor?
    pareja = torch.cdist(a @ r, b).argmin(1).cpu().numpy()
    return {f"match_{f}": float((y_a[:, j] == y_b[pareja, j]).mean()) for j, f in enumerate(FACTORES)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_ronda2.yaml")
    parser.add_argument("--pares", nargs="*", default=["forma_s0:forma_s0", "forma_s0:forma_s1", "color_s0:color_s1",
                                                     "forma_s0:color_s0", "escala_orient:forma_s0", "r18_forma:forma_s0",
                                                     "r18_simclr:color_s0"])
    parser.add_argument("--capas", nargs="*", default=["c3", "c4"])
    parser.add_argument("--ks", nargs="*", type=int, default=[8, 32, 128])
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--vecinos", type=int, default=10)
    parser.add_argument("--eps", type=float, default=0.01)
    parser.add_argument("--reinicios", type=int, default=3)
    parser.add_argument("--iter_gw", type=int, default=30)
    parser.add_argument("--iter_wp", type=int, default=30)
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    fijar_semilla(cfg["semilla"])
    generador = torch.Generator(device=DISPOSITIVO).manual_seed(cfg["semilla"])
    t0 = time.time()

    y_anclas = np.load(ruta_salida(cfg, "embeddings", "etiquetas_anclas.npy"))
    y_eval = torch.from_numpy(np.load(ruta_salida(cfg, "embeddings", "etiquetas_eval.npy"))).to(DISPOSITIVO)
    n = args.n
    y_a, y_b = y_anclas[:n], y_anclas[n:2 * n]

    filas = []
    for par in args.pares:
        A, B = par.split(":")
        sondas_guardadas = torch.load(ruta_salida(cfg, "sondas", f"{B}.pt"))
        for capa in args.capas:
            za = torch.from_numpy(cargar_embedding(cfg, A, capa, "anclas")).to(DISPOSITIVO)
            zb = torch.from_numpy(cargar_embedding(cfg, B, capa, "anclas")).to(DISPOSITIVO)
            za_eval = torch.from_numpy(cargar_embedding(cfg, A, capa, "eval")).to(DISPOSITIVO)
            zb_eval = torch.from_numpy(cargar_embedding(cfg, B, capa, "eval")).to(DISPOSITIVO)
            sondas_b = {f: {k: v.to(DISPOSITIVO) for k, v in sondas_guardadas[(capa, f)].items()} for f in FACTORES}
            techo = {f: (aplicar_sonda(sondas_b[f], zb_eval) == y_eval[:, j]).float().mean().item() for j, f in enumerate(FACTORES)}
            for k in args.ks:
                # A solo usa sus n primeras anclas y B las n siguientes: imágenes distintas
                pa, pb = Pca(za[:n], k), Pca(zb[n:2 * n], k)
                for espacio in ["pca", "blanqueado"]:
                    if espacio == "blanqueado":
                        escala_a, escala_b = pa.std, pb.std
                    else:
                        escala_a = escala_b = torch.ones(k, device=DISPOSITIVO)
                    a, b = pa.a_k(za[:n]) / escala_a, pb.a_k(zb[n:2 * n]) / escala_b
                    norma_a, norma_b = a.norm() / n ** 0.5, b.norm() / n ** 0.5
                    a, b = a / norma_a, b / norma_b
                    escala_b = escala_b * norma_b
                    a_eval = pa.a_k(za_eval) / escala_a / norma_a

                    # referencia: la misma rotación ajustada con pares (las n primeras anclas en los dos modelos)
                    b_pareado = pb.a_k(zb[:n]) / escala_b
                    r_pareada = procrustes(a, b_pareado)
                    comun = {"A": A, "B": B, "capa": capa, "k": k, "espacio": espacio}

                    aleatoria = torch.linalg.qr(torch.randn(k, k, generator=generador, device=DISPOSITIVO))[0]
                    candidatos = {"emparejada": (r_pareada, {}), "aleatoria": (aleatoria, {})}
                    t_metodo = time.time()
                    for distancia in ["euclidea", "geodesica"]:
                        extra = {}
                        if distancia == "euclidea":
                            ca, cb = torch.cdist(a, a), torch.cdist(b, b)
                        else:
                            (ca, vec_a), (cb, vec_b) = geodesicas(a, args.vecinos), geodesicas(b, args.vecinos)
                            extra["vecinos_knn"] = max(vec_a, vec_b)
                        ca, cb = ca / ca.mean(), cb / cb.mean()
                        plan, perdida = min((gromov_wasserstein(ca, cb, args.eps, args.iter_gw, generador)
                                             for _ in range(args.reinicios)), key=lambda x: x[1])
                        extra["perdida_gw"] = perdida
                        r_gw = procrustes(a, n * plan @ b)
                        candidatos[f"gw_{distancia}"] = (r_gw, extra)
                        candidatos[f"gw_{distancia}+wp"] = (wasserstein_procrustes(a, b, r_gw, args.eps, args.iter_wp)[0], extra)
                    # Wasserstein-Procrustes sin GW: varios arranques aleatorios, se queda el de menor coste OT
                    arranques = [torch.linalg.qr(torch.randn(k, k, generator=generador, device=DISPOSITIVO))[0]
                                 for _ in range(args.reinicios)]
                    r_wp, _ = min((wasserstein_procrustes(a, b, r0, args.eps, args.iter_wp) for r0 in arranques), key=lambda x: x[1])
                    candidatos["wp_aleatorio"] = (r_wp, {})
                    segundos = time.time() - t_metodo

                    ret_pareada = transferencia(cfg, B, sondas_b, pb, escala_b, y_eval, a_eval @ r_pareada, techo)
                    for metodo, (r, extra) in candidatos.items():
                        fila = dict(comun, metodo=metodo, **extra)
                        fila["retencion"] = transferencia(cfg, B, sondas_b, pb, escala_b, y_eval, a_eval @ r, techo)
                        fila["frente_a_emparejada"] = fila["retencion"] / ret_pareada if ret_pareada > 0.05 else np.nan
                        fila["acuerdo_rotacion"] = (torch.trace(r.T @ r_pareada) / k).item()
                        fila.update(coincidencias(a, b, r, y_a, y_b))
                        fila["segundos_metodos"] = round(segundos, 1)
                        filas.append(fila)
                    resumen = {m: round(f["retencion"], 2) for m, f in zip(candidatos, filas[-len(candidatos):])}
                    print(A, "->", B, capa, k, espacio, resumen, f"{segundos:.0f}s", flush=True)

    tabla = pd.DataFrame(filas)
    tabla.round(4).to_csv(ruta_salida(cfg, "resultados", "e7_no_emparejada.csv"), index=False)
    print(tabla.pivot_table(index=["capa", "k", "espacio"], columns="metodo", values="retencion").round(2).to_string())
    apuntar_tiempo(cfg, "E7 no emparejada", time.time() - t0)


if __name__ == "__main__":
    main()
