import argparse
import itertools
import time

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from comun import (DISPOSITIVO, FACTORES, NUM_VALORES, RAIZ, AutoencoderCapas, apuntar_tiempo, cargar_config,
                   cargar_decoder, cargar_embedding, cargar_encoder, fijar_semilla, ruta_salida, ssim)
from e3_alineacion import aplicar_sonda
from e3_figuras import categoria
from mapas import Pca, ajustar, rango

# Recorridos: imágenes reales que solo cambian un factor, paso a paso, con el resto fijo.
RECORRIDOS = ["floor_hue", "wall_hue", "object_hue", "scale", "orientation"]
CICLICOS = ["floor_hue", "wall_hue", "object_hue"]
FORMA_H5 = tuple(NUM_VALORES[f] for f in FACTORES)


def crear_recorridos(cfg, n):
    ruta = ruta_salida(cfg, "datos", f"recorridos_n{n}.npz")
    if ruta.exists():
        guardado = np.load(ruta)
        return {f: (guardado[f"img_{f}"], guardado[f"etq_{f}"]) for f in RECORRIDOS}

    rng = np.random.default_rng(cfg["semilla"])
    etiquetas = {}
    for f in RECORRIDOS:
        bases = np.stack([rng.integers(NUM_VALORES[g], size=n) for g in FACTORES], 1)
        etq = np.repeat(bases[:, None], NUM_VALORES[f], axis=1)
        etq[:, :, FACTORES.index(f)] = np.arange(NUM_VALORES[f])
        etiquetas[f] = etq
    indices = {f: np.ravel_multi_index(etq.reshape(-1, 6).T, FORMA_H5) for f, etq in etiquetas.items()}

    # El h5 está en chunks de 15.000 con gzip: leer por bloques es mucho más rápido que índices sueltos
    todos = np.unique(np.concatenate(list(indices.values())))
    imagenes = {}
    with h5py.File(RAIZ / cfg["h5"], "r") as h5:
        bloque = 15000
        for inicio in range(0, len(h5["images"]), bloque):
            dentro = todos[(todos >= inicio) & (todos < inicio + bloque)]
            if len(dentro):
                trozo = h5["images"][inicio:inicio + bloque]
                imagenes.update(zip(dentro.tolist(), trozo[dentro - inicio]))
    salida = {}
    for f in RECORRIDOS:
        img = np.stack([imagenes[i] for i in indices[f].tolist()]).reshape(n, NUM_VALORES[f], 64, 64, 3)
        salida[f] = (img, etiquetas[f])
    np.savez(ruta, **{f"img_{f}": v[0] for f, v in salida.items()}, **{f"etq_{f}": v[1] for f, v in salida.items()})
    return salida


def distancia_factor(f, n):
    pasos = np.arange(n)
    d = np.abs(pasos[:, None] - pasos[None, :])
    return np.minimum(d, n - d) if f in CICLICOS else d


def metricas_geometricas(f, tray, real):
    # tray, real: (recorridos, pasos, k) en coordenadas PCA de B
    n = tray.shape[1]
    sup = np.triu_indices(n, 1)
    d_factor = distancia_factor(f, n)[sup]
    filas = []
    for t, r in zip(tray, real):
        d_t, d_r = torch.cdist(t, t).cpu().numpy()[sup], torch.cdist(r, r).cpu().numpy()[sup]
        pasos_t = (t.roll(-1, 0) - t) if f in CICLICOS else (t[1:] - t[:-1])
        pasos_r = (r.roll(-1, 0) - r) if f in CICLICOS else (r[1:] - r[:-1])
        filas.append({"monotonia": spearmanr(d_factor, d_t)[0], "monotonia_real": spearmanr(d_factor, d_r)[0],
                      "fidelidad": spearmanr(d_t, d_r)[0],
                      "longitud_relativa": (pasos_t.norm(dim=1).sum() / pasos_r.norm(dim=1).sum()).item(),
                      "curvatura": angulo_medio_giro(pasos_t), "curvatura_real": angulo_medio_giro(pasos_r)})
    return pd.DataFrame(filas).mean().to_dict()


def angulo_medio_giro(pasos):
    a, b = pasos[:-1], pasos[1:]
    coseno = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-8)
    return torch.rad2deg(torch.arccos(coseno.clamp(-1, 1))).mean().item()


def metricas_sondas(f, sondas, z, etq):
    # z: (recorridos * pasos, d) en el espacio original de B
    j = FACTORES.index(f)
    pred = {g: aplicar_sonda(sondas[g], z).view(etq.shape[:2]) for g in FACTORES}
    salida = {"acc_recorrido": (pred[f] == etq[:, :, j]).float().mean().item()}
    resto = [g for g in FACTORES if g != f]
    salida["acc_resto"] = np.mean([(pred[g] == etq[:, :, FACTORES.index(g)]).float().mean().item() for g in resto])
    # ¿se queda quieto el resto? fracción de pasos que coinciden con la predicción más frecuente del recorrido
    quietos = [(pred[g] == pred[g].mode(dim=1).values[:, None]).float().mean().item() for g in resto]
    salida["resto_constante"] = float(np.mean(quietos))
    return salida


def cargar_decoders(cfg, modelos, encoders, capas, dims):
    decoders = {}
    for m in modelos:
        if isinstance(encoders[m], AutoencoderCapas) and "emb" in capas:
            decoders[m, "emb"] = encoders[m].decodificar
        for c in capas:
            if ruta_salida(cfg, "modelos", f"decoder_{m}_{c}.pt").exists():
                decoders[m, c] = cargar_decoder(cfg, m, c, dims[m, c])
    return decoders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_ronda2.yaml")
    parser.add_argument("--modelos", nargs="*", default=["forma_s0", "forma_s1", "color_s0", "escala_orient", "r18_forma",
                                                       "r18_simclr", "r18_aleatorio", "autoencoder", "sin_entrenar"])
    parser.add_argument("--capas", nargs="*", default=["c3", "c4", "emb"])
    parser.add_argument("--mapas", nargs="*", default=["procrustes", "blanqueada", "ridge", "aleatoria"])
    parser.add_argument("--n_recorridos", type=int, default=40)
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    fijar_semilla(cfg["semilla"])
    generador = torch.Generator(device=DISPOSITIVO).manual_seed(cfg["semilla"])
    t0 = time.time()

    recorridos = crear_recorridos(cfg, args.n_recorridos)
    print("recorridos listos", f"{time.time() - t0:.0f}s", flush=True)

    encoders = {m: cargar_encoder(cfg, m, cfg["modelos"][m]) for m in args.modelos}
    z_rec = {}
    with torch.no_grad():
        for f, (img, _) in recorridos.items():
            x = torch.from_numpy(img.reshape(-1, 64, 64, 3)).permute(0, 3, 1, 2).float().div(255).to(DISPOSITIVO)
            for m, enc in encoders.items():
                acts = enc.capas(x)
                for c in args.capas:
                    z_rec[m, c, f] = acts[c].float()

    anclas = {(m, c): torch.from_numpy(cargar_embedding(cfg, m, c, "anclas")).to(DISPOSITIVO) for m in args.modelos for c in args.capas}
    evaluacion = {(m, c): torch.from_numpy(cargar_embedding(cfg, m, c, "eval")).to(DISPOSITIVO) for m in args.modelos for c in args.capas}
    sondas = {}
    for m in args.modelos:
        guardadas = torch.load(ruta_salida(cfg, "sondas", f"{m}.pt"))
        for c in args.capas:
            sondas[m, c] = {f: {k: v.to(DISPOSITIVO) for k, v in guardadas[(c, f)].items()} for f in FACTORES}
    rangos = {clave: rango(z) for clave, z in anclas.items()}
    decoders = cargar_decoders(cfg, args.modelos, encoders, args.capas, {k: v.shape[1] for k, v in anclas.items()})
    print("decoders:", sorted(decoders), flush=True)

    filas, puntos, ejemplos = [], [], {}
    for A, B in itertools.permutations(args.modelos, 2):
        for c in args.capas:
            k = min(rangos[A, c], rangos[B, c])
            pa, pb = Pca(anclas[A, c], k), Pca(anclas[B, c], k)
            # distancia típica al vecino más cercano entre puntos reales de B, para normalizar
            b_eval = pb.a_k(evaluacion[B, c][:5000])
            d_nn = torch.cdist(b_eval[:1000], b_eval).topk(2, largest=False).values[:, 1].median()
            for mapa in args.mapas:
                f_mapa = ajustar(mapa, pa.a_k(anclas[A, c]), pb.a_k(anclas[B, c]), generador)
                for f, (img, etq) in recorridos.items():
                    n, pasos = etq.shape[:2]
                    real = pb.a_k(z_rec[B, c, f])
                    tray = f_mapa(pa.a_k(z_rec[A, c, f]))
                    etq_t = torch.from_numpy(etq).to(DISPOSITIVO)
                    fila = {"A": A, "B": B, "capa": c, "mapa": mapa, "factor": f, "categoria": categoria(cfg, A, B)}
                    fila.update(metricas_geometricas(f, tray.view(n, pasos, k), real.view(n, pasos, k)))
                    fila.update(metricas_sondas(f, sondas[B, c], pb.desde_k(tray), etq_t))
                    dist = (torch.cdist(tray, b_eval).min(1).values / d_nn).cpu().numpy()
                    fila["distancia_manifold"] = float(np.median(dist))
                    if (B, c) in decoders:
                        with torch.no_grad():
                            x = torch.from_numpy(img.reshape(-1, 64, 64, 3)).permute(0, 3, 1, 2).float().div(255).to(DISPOSITIVO)
                            rec = decoders[B, c](pb.desde_k(tray)).clamp(0, 1)
                            s = ssim(rec, x).cpu().numpy()
                        fila["ssim"] = float(s.mean())
                        puntos.append(pd.DataFrame({"A": A, "B": B, "capa": c, "mapa": mapa, "factor": f,
                                                    "distancia_manifold": dist, "ssim": s}))
                        if f == "object_hue":
                            ejemplos[A, B, c, mapa] = rec.view(n, pasos, 3, 64, 64)[0].cpu()
                    filas.append(fila)
            print(A, "->", B, c, f"{time.time() - t0:.0f}s", flush=True)

    tabla = pd.DataFrame(filas)
    tabla.round(4).to_csv(ruta_salida(cfg, "resultados", "e6_recorridos.csv"), index=False)
    puntos = pd.concat(puntos)
    puntos.round(4).to_csv(ruta_salida(cfg, "resultados", "e6_puntos_decoder.csv"), index=False)

    columnas = ["monotonia", "monotonia_real", "fidelidad", "longitud_relativa", "curvatura", "curvatura_real",
                "acc_recorrido", "acc_resto", "resto_constante", "distancia_manifold", "ssim"]
    resumen = tabla.groupby(["categoria", "capa", "mapa"])[columnas].mean().round(3)
    resumen.to_csv(ruta_salida(cfg, "resultados", "e6_resumen.csv"))
    print(resumen.to_string())

    fiabilidad = []
    for (c, mapa), sub in puntos.groupby(["capa", "mapa"]):
        rho = spearmanr(sub.distancia_manifold, sub.ssim)[0]
        fiabilidad.append({"capa": c, "mapa": mapa, "spearman_distancia_ssim": round(rho, 3), "n": len(sub)})
    fiabilidad = pd.DataFrame(fiabilidad)
    fiabilidad.to_csv(ruta_salida(cfg, "resultados", "e6_fiabilidad_decoder.csv"), index=False)
    print(fiabilidad)

    figura_trayectorias(cfg, recorridos, z_rec, anclas, generador)
    figura_decodificados(cfg, recorridos, ejemplos)
    figura_fiabilidad(cfg, puntos)
    apuntar_tiempo(cfg, "E6 recorridos", time.time() - t0)


def figura_trayectorias(cfg, recorridos, z_rec, anclas, generador):
    casos = [("forma_s0", "color_s0", "c3", "object_hue"), ("r18_forma", "r18_simclr", "c3", "object_hue"),
             ("color_s0", "escala_orient", "c3", "scale"), ("escala_orient", "forma_s0", "c4", "orientation")]
    casos = [caso for caso in casos if (caso[0], caso[2], caso[3]) in z_rec and (caso[1], caso[2], caso[3]) in z_rec]
    if not casos:
        return
    fig, ejes = plt.subplots(len(casos), 3, figsize=(9, 3 * len(casos)), squeeze=False)
    for i, (A, B, c, f) in enumerate(casos):
        k = min(rango(anclas[A, c]), rango(anclas[B, c]))
        pa, pb = Pca(anclas[A, c], k), Pca(anclas[B, c], k)
        pasos = NUM_VALORES[f]
        real = pb.a_k(z_rec[B, c, f]).view(-1, pasos, k)[:3]
        # plano de dibujo: las dos direcciones principales de los recorridos reales de B
        plano = Pca(real.reshape(-1, k), 2)
        for eje, mapa in zip(ejes[i], ["real", "procrustes", "blanqueada"]):
            if mapa == "real":
                tray = real
            else:
                f_mapa = ajustar(mapa, pa.a_k(anclas[A, c]), pb.a_k(anclas[B, c]), generador)
                tray = f_mapa(pa.a_k(z_rec[A, c, f])).view(-1, pasos, k)[:3]
            for r, color in zip(range(3), ["C0", "C1", "C2"]):
                p = plano.a_k(tray[r]).cpu().numpy()
                q = plano.a_k(real[r]).cpu().numpy()
                if mapa != "real":
                    eje.plot(q[:, 0], q[:, 1], color=color, alpha=0.25, lw=1)
                eje.plot(p[:, 0], p[:, 1], "-o", color=color, ms=3)
                eje.text(p[0, 0], p[0, 1], "0", fontsize=7)
            eje.set_title(f"{A} -> {B} ({c}), {f}\n{mapa}" if mapa != "real" else f"{B} ({c}) real, {f}", fontsize=8)
            eje.set_xticks([])
            eje.set_yticks([])
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", "e6_trayectorias.png"), dpi=140)
    plt.close()


def figura_decodificados(cfg, recorridos, ejemplos):
    casos = [("forma_s0", "r18_simclr", "c3"), ("color_s0", "r18_simclr", "c3"), ("r18_forma", "autoencoder", "emb"),
             ("forma_s0", "autoencoder", "emb")]
    casos = [caso for caso in casos if (*caso, "blanqueada") in ejemplos]
    if not casos:
        return
    reales = recorridos["object_hue"][0][0] / 255.0
    filas = [("real", reales)]
    for A, B, c in casos:
        for mapa in ["blanqueada", "procrustes"]:
            filas.append((f"{A} -> {B} ({c})\n{mapa}", ejemplos[A, B, c, mapa].permute(0, 2, 3, 1).numpy()))
    fig, ejes = plt.subplots(len(filas), 10, figsize=(10, 1.1 * len(filas)))
    for i, (titulo, imgs) in enumerate(filas):
        for j in range(10):
            ejes[i, j].imshow(np.clip(imgs[j], 0, 1))
            ejes[i, j].set_xticks([])
            ejes[i, j].set_yticks([])
        ejes[i, 0].set_ylabel(titulo, rotation=0, ha="right", va="center", fontsize=6)
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", "e6_recorrido_decodificado.png"), dpi=140)
    plt.close()


def figura_fiabilidad(cfg, puntos):
    capas = sorted(puntos.capa.unique())
    fig, ejes = plt.subplots(1, len(capas), figsize=(4 * len(capas), 3.2), squeeze=False)
    for eje, c in zip(ejes[0], capas):
        for mapa, color in [("procrustes", "C0"), ("blanqueada", "C2"), ("ridge", "C1"), ("aleatoria", "0.6")]:
            sub = puntos[(puntos.capa == c) & (puntos.mapa == mapa)]
            if len(sub):
                sub = sub.sample(min(len(sub), 3000), random_state=0)
                eje.scatter(sub.distancia_manifold, sub.ssim, s=2, alpha=0.3, color=color, label=mapa)
        eje.set_xscale("log")
        eje.set_xlabel("distancia al manifold de B (en vecinos típicos)", fontsize=8)
        eje.set_ylabel("SSIM de la imagen decodificada", fontsize=8)
        eje.set_title(c, fontsize=9)
        eje.legend(fontsize=7, markerscale=4)
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", "e6_fiabilidad_decoder.png"), dpi=140)
    plt.close()


if __name__ == "__main__":
    main()
