import argparse
import csv
import time

import numpy as np
import torch
import torch.nn.functional as F

from comun import (JuezCompuesto, CAPAS, DISPOSITIVO, FACTORES, apuntar_tiempo, cargar_config, cargar_datos, cargar_decoder,
                   cargar_embedding, cargar_encoder, fijar_semilla, indices_split, ruta_salida, ssim)
from mapas import Pca, ajustar, angulo_medio, cka_lineal, procrustes, rango

N_GALERIA = 2000
N_DECODER = 1000


def aplicar_sonda(sonda, z):
    return (((z - sonda["media"]) / sonda["escala"]) @ sonda["peso"].T + sonda["sesgo"]).argmax(1)


def retrieval(consultas, galeria):
    return (torch.cdist(consultas, galeria).argmin(1) == torch.arange(len(consultas), device=DISPOSITIVO)).float().mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mapas", nargs="*", default=["procrustes", "blanqueada", "ridge", "mlp", "aleatoria", "barajada"])
    parser.add_argument("--salida", default="transferencia_por_capa_y_par.csv")
    parser.add_argument("--modelos", nargs="*")
    parser.add_argument("--misma_capa", action="store_true", help="solo pares de capas a la misma profundidad")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    fijar_semilla(cfg["semilla"])
    generador = torch.Generator(device=DISPOSITIVO).manual_seed(cfg["semilla"])
    t0 = time.time()
    modelos = args.modelos or list(cfg["modelos"])

    y_eval = torch.from_numpy(np.load(ruta_salida(cfg, "embeddings", "etiquetas_eval.npy"))).to(DISPOSITIVO)
    imagenes, _, particion = cargar_datos(cfg)
    x_dec = torch.from_numpy(imagenes[indices_split(particion, "eval")[:N_DECODER]]).permute(0, 3, 1, 2).float().div(255).to(DISPOSITIVO)
    del imagenes
    juez = JuezCompuesto(cfg)

    emb, sondas, decoders = {}, {}, {}
    for m in modelos:
        guardadas = torch.load(ruta_salida(cfg, "sondas", f"{m}.pt"))
        for c in CAPAS:
            emb[m, c] = {s: torch.from_numpy(cargar_embedding(cfg, m, c, s)).to(DISPOSITIVO) for s in ["anclas", "eval"]}
            for f in FACTORES:
                sondas[m, c, f] = {k: v.to(DISPOSITIVO) for k, v in guardadas[(c, f)].items()}
        for c in cfg["decoder"]["capas"]:
            if ruta_salida(cfg, "modelos", f"decoder_{m}_{c}.pt").exists():
                decoders[m, c] = cargar_decoder(cfg, m, c, emb[m, c]["eval"].shape[1])

    pcas = {}
    rangos = {clave: rango(z["anclas"]) for clave, z in emb.items()}

    def pca(m, c, k):
        if (m, c, k) not in pcas:
            pcas[m, c, k] = Pca(emb[m, c]["anclas"], k)
        return pcas[m, c, k]

    filas = []
    for A in modelos:
        for B in modelos:
            t_par = time.time()
            for la in CAPAS:
                for lb in CAPAS:
                    if (A == B or args.misma_capa) and la != lb:
                        continue
                    za, zb = emb[A, la], emb[B, lb]
                    k = min(rangos[A, la], rangos[B, lb])
                    pa, pb = pca(A, la, k), pca(B, lb, k)
                    a, b = pa.a_k(za["anclas"]), pb.a_k(zb["anclas"])
                    a_eval, b_eval = pa.a_k(za["eval"]), pb.a_k(zb["eval"])

                    comun = {"A": A, "capa_A": la, "B": B, "capa_B": lb, "k": k}
                    if A == B:
                        tipos = ["identidad"]
                    else:
                        tipos = [t for t in args.mapas if t != "mlp" or la == lb]
                        mitad = len(a) // 2
                        r1, r2 = procrustes(a[:mitad], b[:mitad]), procrustes(a[mitad:], b[mitad:])
                        s = torch.linalg.svdvals(a.T @ b).sum() / (torch.linalg.norm(a) * torch.linalg.norm(b))
                        comun["estabilidad_grados"] = round(angulo_medio(r1, r2), 2)
                        comun["retrieval_anclas"] = round(retrieval(a[mitad:mitad + N_GALERIA] @ r1 * (b.norm() / a.norm()),
                                                                    b[mitad:mitad + N_GALERIA]), 4)
                        comun["similitud_procrustes"] = round(s.item(), 4)
                        comun["cka"] = round(cka_lineal(za["anclas"], zb["anclas"]), 4)

                    for tipo in tipos:
                        if tipo == "identidad":
                            mapeado_k, zb_hat = b_eval, zb["eval"]
                        else:
                            mapa = ajustar(tipo, a, b, generador)
                            mapeado_k = mapa(a_eval)
                            zb_hat = pb.desde_k(mapeado_k)
                        fila = dict(comun, mapa=tipo)
                        fila["retrieval"] = round(retrieval(mapeado_k[:N_GALERIA], b_eval[:N_GALERIA]), 4)
                        for j, f in enumerate(FACTORES):
                            acierto = (aplicar_sonda(sondas[B, lb, f], zb_hat) == y_eval[:, j]).float().mean()
                            fila[f"acc_{f}"] = round(acierto.item(), 4)
                        if (B, lb) in decoders:
                            with torch.no_grad():
                                dec = decoders[B, lb]
                                rec = dec(zb_hat[:N_DECODER])
                                techo = dec(zb["eval"][:N_DECODER])
                                fila["dec_mse_techo"] = round(F.mse_loss(rec, techo).item(), 5)
                                fila["dec_mse_x"] = round(F.mse_loss(rec, x_dec).item(), 5)
                                fila["dec_ssim_x"] = round(ssim(rec, x_dec).mean().item(), 4)
                                salida = juez(rec)
                                for j, f in enumerate(FACTORES):
                                    fila[f"dec_juez_{f}"] = round((salida[f].argmax(1) == y_eval[:N_DECODER, j]).float().mean().item(), 4)
                        filas.append(fila)
            print(A, "->", B, f"{time.time() - t_par:.0f}s", flush=True)

    columnas = []
    for fila in filas:
        columnas += [c for c in fila if c not in columnas]
    with open(ruta_salida(cfg, "resultados", args.salida), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columnas)
        w.writeheader()
        w.writerows(filas)
    apuntar_tiempo(cfg, "E3 alineacion", time.time() - t0)


if __name__ == "__main__":
    main()
