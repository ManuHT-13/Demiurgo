import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from comun import (DISPOSITIVO, RAIZ, Encoder, bloque_bajada, cargar_config, fijar_semilla, imagenes_a_gpu, indices_split,
                   lote_float, ruta_salida)

# E10: ¿puede la métrica inducida de E9 guiar el entrenamiento?
#
# B (especialista en boca) se entrena con un término extra que acerca su métrica inducida en c3 a la de otra red:
#   L_geo = 1 - cos(G_B, G_obj),  G = J Jᵀ / traza  (8 x 8 por cara)
# donde J son las diferencias de c3 entre las 8 caras vecinas y la cara base, igual que E9 en CelebA (vecinos, cruda).
# G es JᵀJ (en píxeles) restringida a las direcciones del manifold que marcan las vecinas.
#
# Condiciones: scratch, backbone (B empieza con los pesos de A), geo (G_obj de A), backbone_geo y control
# (G_obj de una red sin entrenar). A es un especialista en pelo con la misma semilla que B.

CONDICIONES = ["scratch", "backbone", "geo", "backbone_geo", "control", "geo_ae", "backbone_ae", "geo_maestro", "kd"]
# qué red da los pesos iniciales y cuál la métrica objetivo en cada condición (A: especialista en pelo, ae: autoencoder,
# maestro: especialista en boca con todas las etiquetas)
INICIO = {"backbone": "A", "backbone_geo": "A", "backbone_ae": "ae"}
OBJETIVO = {"geo": "A", "backbone_geo": "A", "control": "sin_entrenar", "geo_ae": "ae", "geo_maestro": "maestro", "kd": "maestro"}
CAPAS_CONV = ["c1", "c2", "c3", "c4"]
# float16 en el entrenamiento; la config puede apagarlo (en la GTX 1660, c3 de la red estrecha da NaN en float16)
FLOAT16 = True


def crear_red(cfg, grupo, ancho=1.0):
    red = Encoder({grupo: len(cfg["grupos"][grupo])})
    if ancho != 1:
        c = [3] + [int(n * ancho) for n in (32, 64, 128, 256)]
        for i, nombre in enumerate(CAPAS_CONV):
            setattr(red, nombre, bloque_bajada(c[i], c[i + 1]))
        red.emb = nn.Sequential(nn.Linear(c[4], 256), nn.ReLU(inplace=True), nn.Linear(256, 128))
    return red.to(DISPOSITIVO)


def rasgos(red, x, capa):
    h = x
    for nombre in CAPAS_CONV[:CAPAS_CONV.index(capa if capa != "emb" else "c4") + 1]:
        h = getattr(red, nombre)(h)
    h = h.mean(dim=(2, 3))
    return red.emb(h) if capa == "emb" else h


def metrica_desde_rasgos(z):
    # z: (n, 1 + K, d) -> G normalizada por la traza y aplanada (n, K * K)
    J = z[:, 1:].float() - z[:, :1].float()
    G = J @ J.transpose(1, 2)
    return (G / G.diagonal(dim1=1, dim2=2).sum(1)[:, None, None].clamp(min=1e-12)).flatten(1)


def metrica(red, x, vecindarios, capa):
    n, m = vecindarios.shape
    imgs = lote_float(x, vecindarios.flatten())
    if capa == "kd":
        # destilación clásica, para comparar: los logits de la cabeza en las mismas caras sin etiquetar (objetivo: sigmoide del maestro)
        return next(iter(red(imgs).values())).float().view(n, -1)
    z = rasgos(red, imgs, capa).view(n, m, -1)
    with torch.autocast(DISPOSITIVO, enabled=False):
        return metrica_desde_rasgos(z)


def perdida_geo(G, G_obj, capa=None):
    if capa == "kd":
        return F.binary_cross_entropy_with_logits(G, torch.sigmoid(G_obj))
    return 1 - F.cosine_similarity(G, G_obj, dim=1).mean()


@torch.no_grad()
def metrica_fija(red, x, vecindarios, capa):
    red.eval()
    return torch.cat([metrica(red, x, vecindarios[i:i + 32], capa) for i in range(0, len(vecindarios), 32)])


def crear_vecindarios(cfg, x, train):
    # 256 caras de entrenamiento fijas y sus K vecinas más cercanas en píxeles reducidos (sin contar la propia cara)
    reg = cfg["regularizador"]
    train = torch.from_numpy(train).to(DISPOSITIVO)
    pequenas = torch.cat([F.avg_pool2d(lote_float(x, train[i:i + 2000]), reg["reduccion"]).flatten(1)
                          for i in range(0, len(train), 2000)])
    posiciones = torch.from_numpy(np.random.default_rng(0).choice(len(train), reg["n_anclas"], replace=False)).to(DISPOSITIVO)
    distancias = torch.cdist(pequenas[posiciones], pequenas)
    distancias[torch.arange(len(posiciones)), posiciones] = float("inf")
    vecinas = distancias.topk(reg["k_vecinos"], largest=False).indices
    if reg.get("vecinas_al_azar"):
        # ablación: caras cualesquiera en lugar de vecinas, para separar la estructura local del manifold de la relacional
        vecinas = torch.from_numpy(np.random.default_rng(1).choice(len(train), vecinas.shape)).to(DISPOSITIVO)
    return torch.cat([train[posiciones, None], train[vecinas]], dim=1)      # índices en x, (n_anclas, 1 + K)


def fijar_momento_bn(red, momento):
    # con momento 0 la pasada del regularizador no toca las medias de BatchNorm que usa la evaluación
    for m in red.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = momento


def perdidas(red, grupo, imgs, y, peso_positivo, geo=None):
    with torch.autocast(DISPOSITIVO, dtype=torch.float16, enabled=FLOAT16):
        logits = red(imgs)[grupo]
    tarea = F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=peso_positivo)
    if geo is None:
        return tarea, torch.zeros((), device=DISPOSITIVO)
    x, vecindarios, G_obj, capa = geo
    fijar_momento_bn(red, 0.0)
    with torch.autocast(DISPOSITIVO, dtype=torch.float16, enabled=FLOAT16):
        G = metrica(red, x, vecindarios, capa)
    fijar_momento_bn(red, 0.1)
    return tarea, perdida_geo(G, G_obj, capa)


def contar_flops(red, *args):
    copia = copy.deepcopy(red)
    with FlopCounterMode(display=False) as contador:
        sum(perdidas(copia, *args)).backward()
    return contador.get_total_flops()


def acierto_balanceado(logits, y):
    pred = logits > 0
    sensibilidad = (pred & (y == 1)).sum(0) / (y == 1).sum(0)
    especificidad = (~pred & (y == 0)).sum(0) / (y == 0).sum(0)
    return (0.5 * (sensibilidad + especificidad)).mean().item()


@torch.no_grad()
def evaluar(red, grupo, x, y, idx):
    red.eval()
    logits = torch.cat([red(lote_float(x, idx[i:i + 1000]))[grupo].float() for i in range(0, len(idx), 1000)])
    red.train()
    return acierto_balanceado(logits, y[idx])


def toca_evaluar(paso):
    # muy a menudo al principio, porque boca casi satura en la primera época
    return (paso <= 40 and paso % 2 == 0) or (paso <= 200 and paso % 10 == 0) or paso % 25 == 0


def entrenar(cfg, nombre, grupo, semilla, datos, init=None, objetivo=None, lam=0.0, ancho=1.0, referencia=None, n_etiquetas=None,
             capa=None):
    x, etiquetas, train, val, test, vecindarios = datos
    train = train[:n_etiquetas]          # sin n_etiquetas, todas; el regularizador usa siempre caras de todo train
    fijar_semilla(semilla)
    y = etiquetas[grupo]
    red = crear_red(cfg, grupo, ancho)
    if init is not None:
        red.load_state_dict({k: v for k, v in init.state_dict().items() if not k.startswith("cabezas")}, strict=False)
    red.train()
    capa = capa or cfg["regularizador"]["capa"]
    t0 = time.time()
    G_obj = metrica_fija(objetivo, x, vecindarios, capa) if objetivo is not None else None
    torch.cuda.synchronize()
    segundos_objetivo = time.time() - t0
    # diagnóstico en todas las condiciones: distancia geométrica a A en las 256 anclas (no entra en el tiempo)
    G_A = metrica_fija(referencia, x, vecindarios[:256], "c3") if referencia is not None else None
    red.train()

    peso_positivo = ((1 - y[train].mean(0)) / y[train].mean(0)).clamp(max=10)
    opt = torch.optim.Adam(red.parameters(), lr=cfg["entrenamiento"]["lr"])
    escalador = torch.amp.GradScaler()
    lote = cfg["entrenamiento"]["lote"]
    por_paso = cfg["regularizador"]["anclas_por_paso"]
    rng = np.random.default_rng(semilla)

    def geo_del_paso():
        if G_obj is None:
            return None
        elegidas = torch.from_numpy(rng.choice(len(vecindarios), por_paso, replace=False)).to(DISPOSITIVO)
        return x, vecindarios[elegidas], G_obj[elegidas], capa

    muestra = torch.from_numpy(train[:lote]).to(DISPOSITIVO)
    flops_tarea = contar_flops(red, grupo, lote_float(x, muestra), y[muestra], peso_positivo)
    flops_geo = 0
    if G_obj is not None:
        geo = x, vecindarios[:por_paso], G_obj[:por_paso], capa
        flops_geo = contar_flops(red, grupo, lote_float(x, muestra), y[muestra], peso_positivo, geo) - flops_tarea

    filas, paso, segundos, flops, imagenes = [], 0, 0.0, 0.0, 0
    perdida_tarea = perdida_regularizador = float("nan")

    def apuntar(epoca):
        distancias = {}
        if G_A is not None:
            distancias["geo_a_A"] = perdida_geo(metrica_fija(red, x, vecindarios[:256], "c3"), G_A).item()
        if G_obj is not None:
            distancias["geo_a_objetivo"] = perdida_geo(metrica_fija(red, x, vecindarios[:256], capa), G_obj[:256], capa).item()
        filas.append({"paso": paso, "epoca": epoca, "segundos": round(segundos, 3), "gflops": round(flops / 1e9, 1),
                      "imagenes": imagenes, "val": evaluar(red, grupo, x, y, val), "test": evaluar(red, grupo, x, y, test),
                      "perdida_tarea": perdida_tarea, "perdida_geo": perdida_regularizador, **distancias})
        red.train()

    apuntar(0.0)
    pasos_por_epoca = int(np.ceil(len(train) / lote))
    total = cfg["entrenamiento"].get("pasos") or cfg["entrenamiento"]["epocas"] * pasos_por_epoca
    # con pocas etiquetas una época son pocos pasos: entonces se evalúa y se informa según los pasos, no por época
    fin_de_epoca_cuenta = pasos_por_epoca >= 50
    aviso = pasos_por_epoca if fin_de_epoca_cuenta else 100
    torch.cuda.synchronize()
    t = time.time()
    while paso < total:
        orden = torch.from_numpy(np.random.permutation(train)).to(DISPOSITIVO)
        for i in range(0, len(orden), lote):
            idx = orden[i:i + lote]
            geo = geo_del_paso()
            tarea, regularizador = perdidas(red, grupo, lote_float(x, idx), y[idx], peso_positivo, geo)
            opt.zero_grad(set_to_none=True)
            escalador.scale(tarea + lam * regularizador).backward()
            escalador.step(opt)
            escalador.update()
            paso += 1
            flops += flops_tarea * len(idx) / lote + flops_geo
            imagenes += len(idx) + (geo[1].numel() if geo else 0)
            if toca_evaluar(paso) or (fin_de_epoca_cuenta and i + lote >= len(orden)) or paso == total:
                torch.cuda.synchronize()
                segundos += time.time() - t
                perdida_tarea, perdida_regularizador = tarea.item(), regularizador.item()
                apuntar(paso / pasos_por_epoca)
                torch.cuda.synchronize()
                t = time.time()
            if paso % aviso == 0 or paso == total:
                print(nombre, "época" if fin_de_epoca_cuenta else "paso", paso // pasos_por_epoca if fin_de_epoca_cuenta else paso,
                      f"{segundos:.0f}s de entrenamiento", f"val {filas[-1]['val']:.4f}", f"test {filas[-1]['test']:.4f}",
                      f"L_geo {perdida_regularizador:.3f}", flush=True)
            if paso == total:
                break

    resumen = {"nombre": nombre, "semilla": semilla, "lam": lam, "ancho": ancho, "n_etiquetas": len(train), "segundos_objetivo": round(segundos_objetivo, 2),
               "gflops_paso_tarea": round(flops_tarea / 1e9, 2), "gflops_paso_geo": round(flops_geo / 1e9, 2),
               "parametros": sum(p.numel() for p in red.parameters())}
    return red, pd.DataFrame(filas), resumen


def cargar_todo(cfg):
    carpeta = RAIZ / cfg["datos"]
    imagenes = np.load(carpeta / "imagenes.npy")
    atributos = json.load(open(carpeta / "atributos.json"))
    columnas = np.load(carpeta / "etiquetas.npy")
    particion = np.load(carpeta / "particion.npy")
    x = imagenes_a_gpu(imagenes)
    etiquetas = {g: torch.from_numpy(columnas[:, [atributos.index(a) for a in nombres]]).float().to(DISPOSITIVO)
                 for g, nombres in cfg["grupos"].items()}
    train = indices_split(particion, "train")
    val = torch.from_numpy(indices_split(particion, "anclas")[:cfg["n_validacion"]]).to(DISPOSITIVO)
    test = torch.from_numpy(indices_split(particion, "eval")).to(DISPOSITIVO)
    return x, etiquetas, train, val, test, crear_vecindarios(cfg, x, train)


def donante(cfg, semilla, datos):
    ruta = RAIZ / cfg.get("carpeta_donantes", cfg["salidas"] + "/modelos") / f"donante_{cfg['donante']}_s{semilla}.pt"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    red = crear_red(cfg, cfg["donante"])
    if ruta.exists():
        red.load_state_dict(torch.load(ruta, map_location=DISPOSITIVO))
        return red.eval()
    red, curva, resumen = entrenar(cfg, ruta.stem, cfg["donante"], semilla, datos)
    torch.save(red.state_dict(), ruta)
    curva.to_csv(ruta_salida(cfg, "curvas", f"{ruta.stem}.csv"), index=False)
    return red.eval()


def autoencoder(cfg, semilla):
    # el encoder de un autoencoder de CelebA del TFG (la misma CNN, sin etiquetas); semillas 0-2
    red = crear_red(cfg, cfg["donante"])
    sufijo = f"_s{semilla}" if semilla else ""
    red.load_state_dict(torch.load(RAIZ / cfg["autoencoders"] / f"autoencoder{sufijo}.pt", map_location=DISPOSITIVO))
    return red.eval()


def maestro(cfg, semilla):
    red = crear_red(cfg, cfg["receptor"])
    red.load_state_dict(torch.load(RAIZ / f"{cfg['maestros']}_s{semilla}.pt", map_location=DISPOSITIVO))
    return red.eval()


def sin_entrenar(cfg, semilla):
    fijar_semilla(cfg["semilla_control"] + semilla)
    return crear_red(cfg, cfg["donante"]).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_geo.yaml")
    parser.add_argument("--condiciones", nargs="+", default=CONDICIONES, choices=CONDICIONES)
    parser.add_argument("--semillas", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--lam", type=float, help="por defecto, el de la config")
    parser.add_argument("--ancho", type=float, default=1.0, help="escala los canales de B (A no cambia)")
    parser.add_argument("--n_etiquetas", type=int, help="caras etiquetadas de B (por defecto, todas)")
    parser.add_argument("--capa", help="capa del regularizador (c1-c4, emb); por defecto, la de la config")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    global FLOAT16
    FLOAT16 = cfg["entrenamiento"].get("float16", True)
    lam = cfg["regularizador"]["lam"] if args.lam is None else args.lam
    datos = cargar_todo(cfg)

    for semilla in args.semillas:
        for condicion in args.condiciones:
            usa_geo = condicion in OBJETIVO
            nombre = (condicion + (f"_l{lam:g}" if usa_geo else "") + (f"_ancho{args.ancho:g}" if args.ancho != 1 else "")
                      + (f"_n{args.n_etiquetas}" if args.n_etiquetas else "")
                      + (f"_{args.capa}" if args.capa and usa_geo and condicion != "kd" else "") + f"_s{semilla}")
            if ruta_salida(cfg, "curvas", f"{nombre}.csv").exists():
                print(nombre, "ya existe", flush=True)
                continue
            if "backbone" in condicion and args.ancho != 1:
                print(nombre, "no es posible: los pesos de A no encajan en otra arquitectura", flush=True)
                continue
            A = donante(cfg, semilla, datos)
            redes = {"A": A, "sin_entrenar": sin_entrenar(cfg, semilla) if condicion == "control" else None,
                     "ae": autoencoder(cfg, semilla) if condicion.endswith("_ae") else None,
                     "maestro": maestro(cfg, semilla) if condicion in ("geo_maestro", "kd") else None}
            red, curva, resumen = entrenar(cfg, nombre, cfg["receptor"], semilla, datos,
                                           init=redes.get(INICIO.get(condicion)), objetivo=redes.get(OBJETIVO.get(condicion)),
                                           lam=lam if usa_geo else 0.0, ancho=args.ancho, referencia=A, n_etiquetas=args.n_etiquetas,
                                           capa="kd" if condicion == "kd" else args.capa)
            torch.save(red.state_dict(), ruta_salida(cfg, "modelos", f"{nombre}.pt"))
            curva.to_csv(ruta_salida(cfg, "curvas", f"{nombre}.csv"), index=False)
            resumen["condicion"] = condicion
            json.dump(resumen, open(ruta_salida(cfg, "curvas", f"{nombre}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
