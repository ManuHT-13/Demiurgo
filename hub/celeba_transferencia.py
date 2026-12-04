import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from celeba_contenido import acierto_balanceado
from comun import (CAPAS, DISPOSITIVO, Encoder, apuntar_tiempo, cargar_config, cargar_datos, cargar_embedding,
                   fijar_semilla, indices_split, ruta_salida)
from demiurgo.analysis.stitching import apply_map, fit_map, to_rows
from mapas import Pca, ajustar, rango

MAPAS = ["procrustes", "blanqueada", "ridge", "aleatoria"]
MAPAS_STITCHING = {"procrustes": "procrustes", "whitened": "blanqueada", "affine": "ridge", "random": "aleatoria"}
BLOQUES = ["c1", "c2", "c3", "c4"]


def es_especialista(spec):
    return not spec.get("sin_entrenar") and not spec.get("reconstruccion")


def categoria(cfg, a, b):
    spec_a, spec_b = cfg["modelos"][a], cfg["modelos"][b]
    if spec_a.get("sin_entrenar"):
        return "sin_entrenar -> especialista"
    if spec_a.get("reconstruccion"):
        return "autoencoder -> especialista"
    return "misma tarea, otra semilla" if spec_a["grupo"] == spec_b["grupo"] else "tareas distintas"


def retencion(aciertos, techos):
    utiles = [(a - 0.5) / (t - 0.5) for a, t in zip(aciertos, techos) if t - 0.5 > 0.1]
    return float(np.mean(utiles)) if utiles else np.nan


def aplicar(sonda, z, cols):
    return (((z - sonda["media"]) / sonda["escala"]) @ sonda["peso"].T + sonda["sesgo"])[:, cols]


def cargar_red(cfg, nombre):
    grupo = cfg["modelos"][nombre]["grupo"]
    red = Encoder({grupo: len(cfg["grupos"][grupo])}).to(DISPOSITIVO)
    red.load_state_dict(torch.load(ruta_salida(cfg, "modelos", f"{nombre}.pt"), map_location=DISPOSITIVO))
    return red.eval()


@torch.no_grad()
def hasta(red, x, capa):
    h = x
    for c in BLOQUES[:BLOQUES.index(capa) + 1]:
        h = getattr(red, c)(h)
    return h


@torch.no_grad()
def desde(red, h, capa):
    for c in BLOQUES[BLOQUES.index(capa) + 1:]:
        h = getattr(red, c)(h)
    z = red.emb(h.mean(dim=(2, 3)))
    return next(iter(red.cabezas.values()))(z)


def en_lotes(funcion, x, lote=500):
    return torch.cat([funcion(x[i:i + lote]) for i in range(0, len(x), lote)])


def por_sondas(cfg, atributos, control):
    y_eval = torch.from_numpy(np.load(ruta_salida(cfg, "embeddings", "etiquetas_eval.npy"))).float().to(DISPOSITIVO)
    modelos = list(cfg["modelos"])
    sondas = {m: {c: {k: v.to(DISPOSITIVO) for k, v in s.items()} for c, s in torch.load(ruta_salida(cfg, "sondas", f"{m}.pt")).items()}
              for m in modelos}
    emb = {(m, c): {s: torch.from_numpy(cargar_embedding(cfg, m, c, s)).to(DISPOSITIVO) for s in ["anclas", "eval"]}
           for m in modelos for c in CAPAS}
    generador = torch.Generator(device=DISPOSITIVO).manual_seed(cfg["semilla"])
    filas = []
    for B in modelos:
        if not es_especialista(cfg["modelos"][B]):
            continue
        cols = [atributos.index(a) for a in cfg["grupos"][cfg["modelos"][B]["grupo"]]]
        for capa in CAPAS:
            techos = acierto_balanceado(aplicar(sondas[B][capa], emb[B, capa]["eval"], cols), y_eval[:, cols])
            for A in modelos:
                if A == B:
                    continue
                za, zb = emb[A, capa], emb[B, capa]
                k = min(rango(za["anclas"]), rango(zb["anclas"]))
                pa, pb = Pca(za["anclas"], k), Pca(zb["anclas"], k)
                fila = {"A": A, "B": B, "capa": capa, "categoria": categoria(cfg, A, B)}
                # cuánto del atributo del receptor ya lee una sonda en el donante, y cuánto dan solo las etiquetas de su tarea
                donante = acierto_balanceado(aplicar(sondas[A][capa], za["eval"], cols), y_eval[:, cols])
                fila["contenido_donante"] = retencion(donante, techos)
                if es_especialista(cfg["modelos"][A]):
                    grupo_a = cfg["modelos"][A]["grupo"]
                    solo_etiquetas = [control[grupo_a, atributos[j]] for j in cols]
                    fila["solo_etiquetas"] = retencion(solo_etiquetas, techos)
                for mapa in MAPAS:
                    f = ajustar(mapa, pa.a_k(za["anclas"]), pb.a_k(zb["anclas"]), generador)
                    mapeado = pb.desde_k(f(pa.a_k(za["eval"])))
                    fila[mapa] = retencion(acierto_balanceado(aplicar(sondas[B][capa], mapeado, cols), y_eval[:, cols]), techos)
                filas.append(fila)
        print("sondas, receptor", B, flush=True)
    return pd.DataFrame(filas)


def stitching(cfg, atributos, n=2000):
    imagenes, etiquetas, particion = cargar_datos(cfg)
    a_gpu = lambda idx: torch.from_numpy(imagenes[idx]).permute(0, 3, 1, 2).float().div(255).to(DISPOSITIVO)
    idx_a, idx_e = indices_split(particion, "anclas")[:n], indices_split(particion, "eval")[:n]
    x_ajuste, x_eval = a_gpu(idx_a), a_gpu(idx_e)
    y_eval = torch.from_numpy(etiquetas[idx_e]).float().to(DISPOSITIVO)
    redes = {m: cargar_red(cfg, m) for m in cfg["modelos"]}
    filas = []
    for B, rec in redes.items():
        if not es_especialista(cfg["modelos"][B]):
            continue
        cols = [atributos.index(a) for a in cfg["grupos"][cfg["modelos"][B]["grupo"]]]
        for capa in ["c2", "c3", "c4"]:
            h_rec = en_lotes(lambda x: hasta(rec, x, capa), x_ajuste)
            techos = acierto_balanceado(en_lotes(lambda h: desde(rec, h, capa), en_lotes(lambda x: hasta(rec, x, capa), x_eval)),
                                        y_eval[:, cols])
            for A, don in redes.items():
                if A == B:
                    continue
                h_don = en_lotes(lambda x: hasta(don, x, capa), x_ajuste)
                h_don_eval = en_lotes(lambda x: hasta(don, x, capa), x_eval)
                fila = {"A": A, "B": B, "capa": capa, "categoria": categoria(cfg, A, B)}
                for tipo, nombre in MAPAS_STITCHING.items():
                    mapa = fit_map(to_rows(h_don).cpu(), to_rows(h_rec).cpu(), tipo)
                    cosido = en_lotes(lambda h: apply_map(mapa, h, tuple(h_rec.shape)), h_don_eval)
                    fila[nombre] = retencion(acierto_balanceado(en_lotes(lambda h: desde(rec, h, capa), cosido), y_eval[:, cols]), techos)
                filas.append(fila)
        print("stitching, receptor", B, flush=True)
    return pd.DataFrame(filas)


def figura(cfg, tablas):
    categorias = ["misma tarea, otra semilla", "tareas distintas", "sin_entrenar -> especialista", "autoencoder -> especialista"]
    estilos = {"procrustes": ("C0", "-"), "blanqueada": ("C2", "-"), "ridge": ("C1", "-"), "aleatoria": ("0.6", "--"),
               "contenido_donante": ("k", ":"), "solo_etiquetas": ("C3", ":")}
    fig, ejes = plt.subplots(len(tablas), len(categorias), figsize=(4 * len(categorias), 3.3 * len(tablas)), sharey=True, squeeze=False)
    for fila_ejes, (titulo, tabla) in zip(ejes, tablas.items()):
        for eje, cat in zip(fila_ejes, categorias):
            sub = tabla[tabla.categoria == cat]
            capas = [c for c in CAPAS if c in set(sub.capa)]
            for col, (color, estilo) in estilos.items():
                if col in sub and sub[col].notna().any():
                    eje.plot(capas, sub.groupby("capa")[col].mean().reindex(capas), estilo, marker="o", ms=3, color=color, label=col)
            eje.set_title(f"{titulo}\n{cat} ({sub[['A', 'B']].drop_duplicates().shape[0]} pares)", fontsize=8)
            eje.axhline(0, color="k", lw=0.5)
            eje.set_ylim(-0.1, 1.1)
        fila_ejes[0].set_ylabel("retención (0 = azar, 1 = techo del receptor)", fontsize=8)
    ejes[0, 1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", "celeba_transferencia.png"), dpi=140)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_celeba.yaml")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    fijar_semilla(cfg["semilla"])
    t0 = time.time()
    atributos = json.load(open(ruta_salida(cfg, "datos", "atributos.json")))
    control = pd.read_csv(ruta_salida(cfg, "resultados", "control_etiquetas.csv")).set_index(["grupo_donante", "atributo"]).acierto_balanceado

    sondas = por_sondas(cfg, atributos, control)
    sondas.round(4).to_csv(ruta_salida(cfg, "resultados", "transferencia_sondas.csv"), index=False)
    reales = stitching(cfg, atributos)
    reales.round(4).to_csv(ruta_salida(cfg, "resultados", "transferencia_stitching.csv"), index=False)

    pd.set_option("display.width", 200)
    for titulo, tabla in [("sondas", sondas), ("stitching real", reales)]:
        resumen = tabla.drop(columns=["A", "B"]).groupby(["categoria", "capa"]).mean().round(3)
        resumen.to_csv(ruta_salida(cfg, "resultados", f"resumen_{titulo.replace(' ', '_')}.csv"))
        print(titulo)
        print(resumen.to_string())
    figura(cfg, {"Sondas": sondas, "Stitching real": reales})
    apuntar_tiempo(cfg, "CelebA transferencia", time.time() - t0)


if __name__ == "__main__":
    main()
