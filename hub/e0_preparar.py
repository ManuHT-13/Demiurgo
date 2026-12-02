import argparse
import json
import os
import platform
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from comun import (DISPOSITIVO, FACTORES, NUM_VALORES, RAIZ, Encoder, apuntar_tiempo, cargar_config,
                   fijar_semilla, imagenes_a_gpu, indices_split, lote_float, ruta_salida)


def medir_hardware():
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "nucleos_cpu": os.cpu_count(),
        "cpu": platform.processor(),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = p.name
        info["memoria_gpu_gb"] = round(p.total_memory / 1e9, 2)
    try:
        import ctypes

        class Memoria(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

        m = Memoria()
        m.dwLength = ctypes.sizeof(Memoria)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        info["ram_gb"] = round(m.ullTotalPhys / 1e9, 2)
        info["ram_libre_gb"] = round(m.ullAvailPhys / 1e9, 2)
    except Exception:
        pass
    return info


def crear_subconjunto(cfg):
    rng = np.random.default_rng(cfg["semilla"])
    with h5py.File(RAIZ / cfg["h5"], "r") as f:
        etiquetas_brutas = f["labels"][:]
        n = len(etiquetas_brutas)
        elegidos = np.sort(rng.choice(n, cfg["datos"]["n_total"], replace=False))
        imagenes = np.empty((len(elegidos), 64, 64, 3), dtype=np.uint8)
        bloque = 15000
        hechos = 0
        for inicio in range(0, n, bloque):
            dentro = elegidos[(elegidos >= inicio) & (elegidos < inicio + bloque)]
            if len(dentro) == 0:
                continue
            trozo = f["images"][inicio:inicio + bloque]
            imagenes[hechos:hechos + len(dentro)] = trozo[dentro - inicio]
            hechos += len(dentro)

    etiquetas = np.zeros((n, 6), dtype=np.int64)
    for j, factor in enumerate(FACTORES):
        valores, inversa = np.unique(np.round(etiquetas_brutas[:, j], 4), return_inverse=True)
        assert len(valores) == NUM_VALORES[factor], (factor, valores)
        etiquetas[:, j] = inversa

    orden = rng.permutation(len(elegidos))
    particion = np.zeros(len(elegidos), dtype=np.int8)
    n_anclas, n_eval = cfg["datos"]["n_anclas"], cfg["datos"]["n_eval"]
    particion[orden[:n_anclas]] = 1
    particion[orden[n_anclas:n_anclas + n_eval]] = 2

    carpeta = ruta_salida(cfg, "datos", "x").parent
    np.save(carpeta / "imagenes.npy", imagenes)
    np.save(carpeta / "etiquetas.npy", etiquetas[elegidos])
    np.save(carpeta / "particion.npy", particion)
    np.save(carpeta / "indices_h5.npy", elegidos)
    # Etiquetas de toda la rejilla, para los recorridos reales de E6
    np.save(carpeta / "etiquetas_h5.npy", etiquetas)
    return imagenes, etiquetas[elegidos], particion


def balance(etiquetas, particion):
    filas = {}
    for split_id, split in enumerate(["train", "anclas", "eval"]):
        sub = etiquetas[particion == split_id]
        for j, factor in enumerate(FACTORES):
            cuentas = np.bincount(sub[:, j], minlength=NUM_VALORES[factor])
            filas[f"{split}/{factor}"] = round(float(cuentas.min() / cuentas.max()), 3)
    return filas


def epoch_de_prueba(cfg, imagenes, etiquetas, particion):
    fijar_semilla(0)
    x = imagenes_a_gpu(imagenes)
    y = torch.from_numpy(etiquetas[:, FACTORES.index("shape")]).to(DISPOSITIVO)
    train = indices_split(particion, "train")
    modelo = Encoder({"shape": 4}).to(DISPOSITIVO)
    opt = torch.optim.Adam(modelo.parameters(), lr=cfg["entrenamiento"]["lr"])
    escalador = torch.amp.GradScaler()
    lote = cfg["entrenamiento"]["lote"]
    orden = torch.from_numpy(np.random.permutation(train)).to(DISPOSITIVO)
    torch.cuda.synchronize()
    t0 = time.time()
    for i in range(0, len(orden), lote):
        idx = orden[i:i + lote]
        with torch.autocast(DISPOSITIVO, dtype=torch.float16):
            perdida = F.cross_entropy(modelo(lote_float(x, idx))["shape"], y[idx])
        opt.zero_grad(set_to_none=True)
        escalador.scale(perdida).backward()
        escalador.step(opt)
        escalador.update()
    torch.cuda.synchronize()
    segundos = time.time() - t0
    return segundos, perdida.item(),torch.cuda.max_memory_allocated() / 1e9


def excluir_vistos(cfg):
    # Las imágenes con las que se entrenó algún modelo externo no pueden ser anclas ni evaluación
    carpeta = ruta_salida(cfg, "datos", "x").parent
    indices = np.load(carpeta / "indices_h5.npy")
    particion = np.load(carpeta / "particion.npy")
    vistos = np.concatenate([np.load(RAIZ / ruta)["indices"] for ruta in cfg["datos"]["excluir_vistos"]])
    fuera = np.isin(indices, vistos) & (particion > 0)
    particion[fuera] = 3
    np.save(carpeta / "particion.npy", particion)
    print("excluidas:", int(fuera.sum()), {s: int((particion == i).sum()) for i, s in enumerate(["train", "anclas", "eval", "excluida"])})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--excluir", action="store_true", help="solo quita de anclas y eval las imágenes vistas por modelos externos")
    args = parser.parse_args()
    cfg = cargar_config(args.config)
    t0 = time.time()
    if args.excluir:
        excluir_vistos(cfg)
        return

    info = medir_hardware()
    print(json.dumps(info, indent=2))

    t = time.time()
    imagenes, etiquetas, particion = crear_subconjunto(cfg)
    info["segundos_lectura_h5"] = round(time.time() - t, 1)
    info["n_por_split"] = {s: int((particion == i).sum()) for i, s in enumerate(["train", "anclas", "eval"])}
    info["balance_min_max"] = balance(etiquetas, particion)
    print("lectura:", info["segundos_lectura_h5"], "s", info["n_por_split"])
    print("peor balance (min/max por factor):", min(info["balance_min_max"].values()))

    segundos, perdida, memoria = epoch_de_prueba(cfg, imagenes, etiquetas, particion)
    info["epoch_prueba"] = {"segundos": round(segundos, 1), "perdida_final": round(perdida, 4),
                            "memoria_gpu_max_gb": round(memoria, 2), "n_train": info["n_por_split"]["train"]}
    print("epoch de prueba:", info["epoch_prueba"])

    with open(ruta_salida(cfg, "resultados", "hardware.json"), "w") as f:
        json.dump(info, f, indent=2)
    apuntar_tiempo(cfg, "E0", time.time() - t0)


if __name__ == "__main__":
    main()
