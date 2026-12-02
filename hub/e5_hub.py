import argparse
import time

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.linalg
import torch

from comun import (JuezCompuesto, Decoder, DISPOSITIVO, FACTORES, NUM_VALORES, RAIZ, apuntar_tiempo, cargar_config, cargar_datos,
                   cargar_embedding, cargar_encoder, fijar_semilla, imagenes_a_gpu, indices_split, ruta_salida)
from e1_decoders import entrenar_decoder
from e2_contenido import entrenar_sonda
from mapas import Pca, procrustes

SPLITS = ["anclas", "train", "eval"]


# ---------- construcción del hub ----------

class Hub:
    def __init__(self, z_anclas, k, iteraciones, umbral, varianza_privada, blanquear=False):
        # z_anclas: {modelo: (n, d)} con las mismas imágenes en todos
        self.modelos = list(z_anclas)
        self.blanquear = blanquear
        self.k = k
        self.pca, self.norma = {}, {}
        coords = {m: self.preparar(m, z) for m, z in z_anclas.items()}

        # Procrustes generalizado
        self.g = coords[self.modelos[0]]
        self.cambios = []
        for _ in range(iteraciones):
            self.r = {m: procrustes(c, self.g) for m, c in coords.items()}
            nuevo = torch.stack([coords[m] @ self.r[m] for m in self.modelos]).mean(0)
            self.cambios.append(((nuevo - self.g).norm() / self.g.norm()).item())
            self.g = nuevo

        # Matriz de acuerdo: rho = var(media) / media(var) en cada dirección
        y = {m: coords[m] @ self.r[m] for m in self.modelos}
        c_media = np.cov(self.g.cpu().numpy().T)
        c_indiv = np.mean([np.cov(v.cpu().numpy().T) for v in y.values()], axis=0)
        rho, vec = scipy.linalg.eigh(c_media, c_indiv + 1e-6 * np.eye(k))
        orden = np.argsort(rho)[::-1]
        self.rho = rho[orden]
        self.umbral = 1 / len(self.modelos) + umbral * (1 - 1 / len(self.modelos))
        compartidas = vec[:, orden[self.rho > self.umbral]]
        self.q = torch.from_numpy(np.linalg.qr(compartidas)[0]).float().to(DISPOSITIVO) if compartidas.shape[1] else \
            torch.zeros(k, 0, device=DISPOSITIVO)

        # Privado de cada modelo: lo que queda fuera del compartido, comprimido con PCA
        self.privado = {}
        self.fraccion_compartida = {}
        for m in self.modelos:
            resto = y[m] - y[m] @ self.q @ self.q.T
            self.fraccion_compartida[m] = 1 - (resto.norm() ** 2 / y[m].norm() ** 2).item()
            _, s, vt = torch.linalg.svd(resto, full_matrices=False)
            acumulada = torch.cumsum(s**2, 0) / (s**2).sum()
            n = int((acumulada < varianza_privada).sum().item()) + 1
            self.privado[m] = vt[:n].T

    def preparar(self, m, z_anclas):
        # Coordenadas PCA con la misma escala total para todos; blanqueadas si se pide
        self.pca[m] = Pca(z_anclas, self.k)
        if self.blanquear:
            self.norma[m] = self.pca[m].std * len(self.pca[m].std) ** 0.5
        else:
            c = self.pca[m].a_k(z_anclas)
            self.norma[m] = (c.norm() / len(c) ** 0.5).item()
        return self.coordenadas(m, z_anclas)

    def coordenadas(self, m, z):
        return self.pca[m].a_k(z) / self.norma[m]

    def en_hub(self, m, z):
        return self.coordenadas(m, z) @ self.r[m]

    def fusionar(self, z):
        y = {m: self.en_hub(m, z[m]) for m in self.modelos}
        media = torch.stack(list(y.values())).mean(0)
        bloques = [media @ self.q]
        for m in self.modelos:
            bloques.append((y[m] - y[m] @ self.q @ self.q.T) @ self.privado[m])
        return torch.cat(bloques, 1)

    def anclar_nuevo(self, m, z_anclas, k):
        # Un modelo nuevo entra con una sola SVD contra el consenso
        self.r[m] = procrustes(self.preparar(m, z_anclas), self.g)


def concatenar(z, hub):
    return torch.cat([hub.coordenadas(m, z[m]) for m in z], 1)


# ---------- sondas ----------

def acierto_sondas(x_train, y_train, x_eval, y_eval):
    media, escala = x_train.mean(0), x_train.std(0) + 1e-4
    xt, xe = (x_train - media) / escala, (x_eval - media) / escala
    aciertos = {}
    for j, f in enumerate(FACTORES):
        sonda = entrenar_sonda(xt, y_train[:, j], NUM_VALORES[f])
        aciertos[f] = (sonda(xe).argmax(1) == y_eval[:, j]).float().mean().item()
    return aciertos


def sondas_entrenadas(x_train, y_train):
    media, escala = x_train.mean(0), x_train.std(0) + 1e-4
    sondas = {f: entrenar_sonda((x_train - media) / escala, y_train[:, j], NUM_VALORES[f]) for j, f in enumerate(FACTORES)}
    return lambda x: {f: s((x - media) / escala).argmax(1) for f, s in sondas.items()}


def media_aciertos(predictor, x, y):
    pred = predictor(x)
    return {f: (pred[f] == y[:, j]).float().mean().item() for j, f in enumerate(FACTORES)}


def subespacio_nombrado(x, etiquetas):
    # Span de las medias por clase (centradas): dirección "nombrada" de un factor, en forma cerrada
    medias = torch.stack([x[etiquetas == v].mean(0) for v in torch.unique(etiquetas)])
    medias = medias - medias.mean(0)
    _, s, vt = torch.linalg.svd(medias, full_matrices=False)
    rango = int((s > 1e-6 * s[0]).sum())
    return vt[:rango].T


def pureza(x, etiquetas, base):
    # Fracción de la varianza dentro del subespacio que explica el factor (eta^2)
    p = (x - x.mean(0)) @ base
    total = p.pow(2).sum()
    entre = sum((etiquetas == v).sum() * p[etiquetas == v].mean(0).pow(2).sum() for v in torch.unique(etiquetas))
    return (entre / total).item()


# ---------- forja ----------

def indice_h5(etiquetas):
    idx = np.zeros(len(etiquetas), dtype=np.int64)
    for j, f in enumerate(FACTORES):
        idx = idx * NUM_VALORES[f] + etiquetas[:, j]
    return idx


def leer_h5(cfg, indices):
    # Lectura por bloques contiguos: leer imágenes sueltas de este h5 es lentísimo por cómo está troceado
    salida = np.empty((len(indices), 64, 64, 3), dtype=np.uint8)
    bloque = 15000
    with h5py.File(RAIZ / cfg["h5"], "r") as f:
        for inicio in np.unique(indices // bloque) * bloque:
            dentro = np.flatnonzero((indices >= inicio) & (indices < inicio + bloque))
            trozo = f["images"][inicio:inicio + bloque]
            salida[dentro] = trozo[indices[dentro] - inicio]
    return torch.from_numpy(salida).permute(0, 3, 1, 2).float().div(255).to(DISPOSITIVO)


@torch.no_grad()
def forja(nombre, x_eval, y_eval, x_anclas, y_anclas, decoder, juez, pares, verdad, generador, muestra):
    # muestra: pares fijos para la figura (todos los factores usan los mismos)
    i1, i2 = pares
    filas, ejemplos = [], {}
    for j, f in enumerate(FACTORES):
        base = subespacio_nombrado(x_anclas, y_anclas[:, j])
        aleatoria = torch.linalg.qr(torch.randn(x_eval.shape[1], base.shape[1], generator=generador, device=DISPOSITIVO))[0]
        distinto = y_eval[i1, j] != y_eval[i2, j]
        a, b = i1[distinto], i2[distinto]
        objetivo = y_eval[a].clone()
        objetivo[:, j] = y_eval[b, j]
        for sub, p in [("nombrado", base), ("aleatorio", aleatoria), ("sin_cambio", None)]:
            if p is None:
                z = x_eval[a]
            else:
                z = x_eval[a] - (x_eval[a] @ p) @ p.T + (x_eval[b] @ p) @ p.T
            rec = decoder(z)
            juicio = juez(rec)
            otros = [g for g in FACTORES if g != f]
            fila = {"representacion": nombre, "factor": f, "subespacio": sub, "dims": base.shape[1], "n": len(a),
                    "cambio_correcto": (juicio[f].argmax(1) == y_eval[b, j]).float().mean().item(),
                    "resto_conservado": np.mean([(juicio[g].argmax(1) == y_eval[a, FACTORES.index(g)]).float().mean().item()
                                                 for g in otros]),
                    "todos_correctos": torch.stack([juicio[g].argmax(1) == objetivo[:, FACTORES.index(g)]
                                                    for g in FACTORES]).all(0).float().mean().item(),
                    "mse_verdad": (rec - verdad[f][distinto]).pow(2).mean().item()}
            filas.append(fila)
            a, b = i1[muestra], i2[muestra]
            z = x_eval[a] if p is None else x_eval[a] - (x_eval[a] @ p) @ p.T + (x_eval[b] @ p) @ p.T
            ejemplos[(f, sub)] = decoder(z).cpu()
            a, b = i1[distinto], i2[distinto]
    return filas, ejemplos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--capa", default=None)
    parser.add_argument("--blanquear", action="store_true", help="blanquear cada modelo antes del Procrustes generalizado")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    capa = args.capa or cfg["hub"]["capa"]
    fijar_semilla(cfg["semilla"])
    generador = torch.Generator(device=DISPOSITIVO).manual_seed(cfg["semilla"])
    t0 = time.time()
    h = cfg["hub"]
    modelos, candidatos = h["modelos"], h["candidatos"]
    pref = f"e5_{capa}" + ("_blanqueado" if args.blanquear else "")

    z = {m: {s: torch.from_numpy(cargar_embedding(cfg, m, capa, s)).to(DISPOSITIVO) for s in SPLITS}
         for m in modelos + candidatos}
    y = {s: torch.from_numpy(np.load(ruta_salida(cfg, "embeddings", f"etiquetas_{s}.npy"))).to(DISPOSITIVO) for s in SPLITS}
    n_sonda = 20000
    k = min(z[m]["anclas"].shape[1] for m in modelos)

    hub = Hub({m: z[m]["anclas"] for m in modelos}, k, h["iteraciones_gpa"], h["umbral_compartido"], h["varianza_privada"], args.blanquear)
    fusion = {s: hub.fusionar({m: z[m][s] for m in modelos}) for s in SPLITS}
    concat = {s: concatenar({m: z[m][s] for m in modelos}, hub) for s in SPLITS}
    dims_compartidas = hub.q.shape[1]
    print("GPA cambios:", [round(c, 4) for c in hub.cambios[:5]], "...", round(hub.cambios[-1], 6))
    print("rho:", np.round(hub.rho[:20], 3), "compartidas:", dims_compartidas)
    print("privadas:", {m: hub.privado[m].shape[1] for m in modelos}, "fusion:", fusion["eval"].shape[1])

    estructura = pd.DataFrame([{"modelo": m, "fraccion_varianza_compartida": round(hub.fraccion_compartida[m], 3),
                                "dims_privadas": hub.privado[m].shape[1]} for m in modelos])
    estructura.to_csv(ruta_salida(cfg, "resultados", f"{pref}_estructura.csv"), index=False)

    # Control del acuerdo: el mismo cálculo con anclas desemparejadas entre modelos
    rng = torch.Generator(device=DISPOSITIVO).manual_seed(1)
    barajadas = {m: z[m]["anclas"][torch.randperm(len(z[m]["anclas"]), generator=rng, device=DISPOSITIVO)] if i else z[m]["anclas"]
                 for i, m in enumerate(modelos)}
    hub_barajado = Hub(barajadas, k, h["iteraciones_gpa"], h["umbral_compartido"], h["varianza_privada"], args.blanquear)
    plt.figure(figsize=(5, 3.2))
    plt.plot(hub.rho, label="anclas emparejadas")
    plt.plot(hub_barajado.rho, "--", color="0.5", label="control: anclas desemparejadas")
    plt.axhline(1 / len(modelos), color="k", lw=0.5, ls=":")
    plt.axhline(hub.umbral, color="r", lw=0.5)
    plt.xlabel("dirección del hub")
    plt.ylabel("rho (acuerdo entre modelos)")
    plt.legend(fontsize=7)
    plt.title(f"Espectro de acuerdo ({capa}); compartidas = {dims_compartidas}", fontsize=8)
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", f"{pref}_espectro_acuerdo.png"), dpi=140)

    # 1. Sondas y compacidad
    filas = []
    representaciones = {"fusion": fusion, "concatenacion": concat}
    for m in modelos:
        representaciones[m] = {s: hub.en_hub(m, z[m][s]) for s in SPLITS}
    for nombre, rep in representaciones.items():
        acc = acierto_sondas(rep["train"][:n_sonda], y["train"][:n_sonda], rep["eval"], y["eval"])
        filas.append({"representacion": nombre, "dims": rep["eval"].shape[1], **{f: round(v, 4) for f, v in acc.items()},
                      "media": round(np.mean(list(acc.values())), 4)})
        print(filas[-1], flush=True)
    pd.DataFrame(filas).to_csv(ruta_salida(cfg, "resultados", f"{pref}_sondas.csv"), index=False)

    curva = []
    for nombre in ["fusion", "concatenacion"]:
        rep = representaciones[nombre]
        pca = Pca(rep["train"][:n_sonda], rep["train"].shape[1])
        for d in [4, 8, 16, 32, 64, 128, 256, 512]:
            if d > rep["train"].shape[1]:
                continue
            acc = acierto_sondas(pca.a_k(rep["train"][:n_sonda])[:, :d], y["train"][:n_sonda],
                                 pca.a_k(rep["eval"])[:, :d], y["eval"])
            curva.append({"representacion": nombre, "dims": d, "media": np.mean(list(acc.values()))})
    curva = pd.DataFrame(curva)
    curva.to_csv(ruta_salida(cfg, "resultados", f"{pref}_compacidad.csv"), index=False)

    # 2. Plug-in: cabeza entrenada en coordenadas del hub con los modelos originales, aplicada a uno nuevo
    entreno = torch.cat([hub.en_hub(m, z[m]["train"][:n_sonda // len(modelos)]) for m in modelos])
    etiquetas_entreno = torch.cat([y["train"][:n_sonda // len(modelos)]] * len(modelos))
    cabeza_hub = sondas_entrenadas(entreno, etiquetas_entreno)
    plug = []
    for nuevo in candidatos + modelos:
        if nuevo in modelos:
            # deja-uno-fuera: hub sin ese modelo
            resto = [m for m in modelos if m != nuevo]
            hub_sin = Hub({m: z[m]["anclas"] for m in resto}, k, h["iteraciones_gpa"], h["umbral_compartido"], h["varianza_privada"], args.blanquear)
            entreno_sin = torch.cat([hub_sin.en_hub(m, z[m]["train"][:n_sonda // len(resto)]) for m in resto])
            cabeza = sondas_entrenadas(entreno_sin, torch.cat([y["train"][:n_sonda // len(resto)]] * len(resto)))
            hub_uso = hub_sin
        else:
            cabeza, hub_uso = cabeza_hub, hub
        hub_uso.anclar_nuevo(f"{nuevo}*", z[nuevo]["anclas"], k)
        enchufado = media_aciertos(cabeza, hub_uso.en_hub(f"{nuevo}*", z[nuevo]["eval"]), y["eval"])
        sin_alinear = media_aciertos(cabeza, hub_uso.coordenadas(f"{nuevo}*", z[nuevo]["eval"]), y["eval"])
        techo = acierto_sondas(z[nuevo]["train"][:n_sonda], y["train"][:n_sonda], z[nuevo]["eval"], y["eval"])
        # Baseline por pares: mapa directo del nuevo a cada modelo del hub y cabeza propia de ese modelo
        por_pares = []
        for m in (resto if nuevo in modelos else modelos):
            pm = hub.pca[m]
            pn = Pca(z[nuevo]["anclas"], k)
            r = procrustes(pn.a_k(z[nuevo]["anclas"]), pm.a_k(z[m]["anclas"]))
            s = (pm.a_k(z[m]["anclas"]).norm() / pn.a_k(z[nuevo]["anclas"]).norm()).item()
            cabeza_m = sondas_entrenadas(z[m]["train"][:n_sonda], y["train"][:n_sonda])
            por_pares.append(media_aciertos(cabeza_m, pm.desde_k(s * pn.a_k(z[nuevo]["eval"]) @ r), y["eval"]))
        for nombre, acc in [("hub_una_svd", enchufado), ("sin_alinear", sin_alinear), ("techo_reentrenar", techo),
                            ("pares_media", {f: np.mean([p[f] for p in por_pares]) for f in FACTORES}),
                            ("pares_mejor", {f: max(p[f] for p in por_pares) for f in FACTORES})]:
            plug.append({"nuevo": nuevo, "metodo": nombre, **{f: round(v, 4) for f, v in acc.items()},
                         "media": round(np.mean(list(acc.values())), 4)})
        print(plug[-5:-3], flush=True)
    pd.DataFrame(plug).to_csv(ruta_salida(cfg, "resultados", f"{pref}_plugin.csv"), index=False)

    # 3. Redundancia: cuánto de un modelo nuevo ya explica el hub (R^2 lineal, ajustado en anclas, medido en eval)
    redundancia = []
    for nuevo in candidatos:
        objetivo_a = Pca(z[nuevo]["anclas"], k)
        ya, ye = objetivo_a.a_k(z[nuevo]["anclas"]), objetivo_a.a_k(z[nuevo]["eval"])
        for nombre, rep in [("fusion", fusion), ("concatenacion", concat)]:
            xa = torch.cat([rep["anclas"], torch.ones(len(rep["anclas"]), 1, device=DISPOSITIVO)], 1)
            xe = torch.cat([rep["eval"], torch.ones(len(rep["eval"]), 1, device=DISPOSITIVO)], 1)
            w = torch.linalg.lstsq(xa, ya).solution
            r2 = 1 - (ye - xe @ w).pow(2).sum() / (ye - ye.mean(0)).pow(2).sum()
            redundancia.append({"nuevo": nuevo, "representacion": nombre, "r2_explicado": round(r2.item(), 4)})
    pd.DataFrame(redundancia).to_csv(ruta_salida(cfg, "resultados", f"{pref}_redundancia.csv"), index=False)
    print(pd.DataFrame(redundancia))

    # 4. Nombrado de subespacios y forja
    nombres = []
    for j, f in enumerate(FACTORES):
        base = subespacio_nombrado(fusion["anclas"], y["anclas"][:, j])
        nombres.append({"factor": f, "dims": base.shape[1], "pureza_eval": round(pureza(fusion["eval"], y["eval"][:, j], base), 4)})
    pd.DataFrame(nombres).to_csv(ruta_salida(cfg, "resultados", f"{pref}_subespacios_nombrados.csv"), index=False)

    imagenes, _, particion = cargar_datos(cfg)
    x_img = imagenes_a_gpu(imagenes)
    del imagenes
    idx_train = torch.from_numpy(indices_split(particion, "train")).to(DISPOSITIVO)
    juez = JuezCompuesto(cfg)
    decoders = {}
    for nombre, rep in [("fusion", fusion), ("concatenacion", concat)]:
        ruta = ruta_salida(cfg, "modelos", f"decoder_{pref}_{nombre}.pt")
        fijar_semilla(cfg["semilla"])
        if ruta.exists():
            decoders[nombre] = Decoder(rep["train"].shape[1]).to(DISPOSITIVO)
            decoders[nombre].load_state_dict(torch.load(ruta, map_location=DISPOSITIVO))
            decoders[nombre].eval()
            continue
        cfg_decoder = dict(cfg, decoder=dict(cfg["decoder"], epocas=h["epocas_decoder"]))
        n = cfg["decoder"]["n_train"]
        decoders[nombre] = entrenar_decoder(cfg_decoder, rep["train"][:n], x_img, idx_train[:n])
        torch.save(decoders[nombre].state_dict(), ruta)
    del x_img

    n = h["n_forja"]
    i1 = torch.arange(n, device=DISPOSITIVO)
    i2 = torch.randperm(len(y["eval"]), generator=generador, device=DISPOSITIVO)[:n]
    y1, y2 = y["eval"][i1].cpu().numpy(), y["eval"][i2].cpu().numpy()
    pedidas = []
    for j, f in enumerate(FACTORES):
        etiquetas = y1.copy()
        etiquetas[:, j] = y2[:, j]
        pedidas.append(indice_h5(etiquetas))
    muestra = np.flatnonzero((y1[:, FACTORES.index("object_hue")] != y2[:, FACTORES.index("object_hue")])
                             & (y1[:, FACTORES.index("shape")] != y2[:, FACTORES.index("shape")]))[:6]
    pedidas += [indice_h5(y1[muestra]), indice_h5(y2[muestra])]
    leidas = leer_h5(cfg, np.concatenate(pedidas))
    verdad = {f: leidas[j * n:(j + 1) * n] for j, f in enumerate(FACTORES)}
    reales, donantes = leidas[6 * n:6 * n + 6], leidas[6 * n + 6:]
    comprobacion = np.load(ruta_salida(cfg, "datos", "etiquetas_h5.npy"))[indice_h5(y1)]
    assert (comprobacion == y1).all(), "el índice de la rejilla de 3D Shapes no cuadra"

    resultados, ejemplos = [], {}
    for nombre, rep in [("fusion", fusion), ("concatenacion", concat)]:
        filas_forja, ej = forja(nombre, rep["eval"], y["eval"], rep["anclas"], y["anclas"], decoders[nombre], juez,
                                (i1, i2), verdad, generador, torch.from_numpy(muestra).to(DISPOSITIVO))
        resultados += filas_forja
        ejemplos[nombre] = ej
    forja_df = pd.DataFrame(resultados).round(4)
    forja_df.to_csv(ruta_salida(cfg, "resultados", f"{pref}_forja.csv"), index=False)
    print(forja_df.pivot_table(index=["factor", "subespacio"], columns="representacion",
                               values=["cambio_correcto", "resto_conservado", "mse_verdad"]).round(3))

    # Figura de la forja para el tono del objeto y la forma
    filas_fig = [("x1 (base)", reales), ("x2 (donante)", donantes)]
    for f in ["object_hue", "shape"]:
        filas_fig.append((f"verdad: x1 con\n{f} de x2", verdad[f][muestra]))
        for nombre in ["fusion", "concatenacion"]:
            filas_fig.append((f"{nombre}\n{f} nombrado", ejemplos[nombre][(f, "nombrado")]))
        filas_fig.append((f"fusion\n{f} aleatorio", ejemplos["fusion"][(f, "aleatorio")]))
    fig, ejes = plt.subplots(len(filas_fig), 6, figsize=(6, 1.05 * len(filas_fig)))
    for i, (titulo, imgs) in enumerate(filas_fig):
        for c in range(6):
            ejes[i, c].imshow(imgs[c].permute(1, 2, 0).cpu().clamp(0, 1).numpy())
            ejes[i, c].set_xticks([])
            ejes[i, c].set_yticks([])
        ejes[i, 0].set_ylabel(titulo, rotation=0, ha="right", va="center", fontsize=6)
    plt.tight_layout()
    plt.savefig(ruta_salida(cfg, "figuras", f"{pref}_forja.png"), dpi=140)
    apuntar_tiempo(cfg, f"E5 hub {capa}", time.time() - t0)


if __name__ == "__main__":
    main()
