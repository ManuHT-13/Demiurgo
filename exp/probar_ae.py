
import argparse
import json
import os

import numpy as np
import torch
from torch import nn

from comun import N_VALORES, Autoencoder, a_tensor, cargar_indices, guardar_rejilla


def parsear():
    p = argparse.ArgumentParser(
        description="Prueba un autoencoder entrenado sobre 3D Shapes."
    )

    p.add_argument("--ruta", required=True,
                   help="Ruta al archivo 3dshapes.h5")

    p.add_argument("--checkpoint", default="exp/ae.pt",
                   help="Ruta al checkpoint del autoencoder")

    p.add_argument("--salida", default="exp/prueba_ae",
                   help="Prefijo de los archivos de salida")

    p.add_argument("--n-imagenes", type=int, default=32,
                   help="Número de imágenes que reconstruir")

    p.add_argument("--batch", type=int, default=256)

    p.add_argument("--semilla", type=int, default=42)

    p.add_argument(
        "--dispositivo",
        default="cuda" if torch.cuda.is_available() else "cpu"
    )

    p.add_argument(
    "--probar-latentes",
    action="store_true",
    help="Genera y decodifica puntos artificiales del espacio latente."
    )

    p.add_argument("--n-aleatorios", type=int, default=5)
    p.add_argument("--n-intermedios", type=int, default=5)

    return p.parse_args()

from PIL import Image
import math


def guardar_imagenes(imagenes, ruta):
    """
    Guarda un conjunto de imágenes en una rejilla.
    imagenes: tensor [N, C, H, W] con valores entre 0 y 1.
    """

    imagenes = imagenes.detach().cpu().clamp(0, 1)

    n = len(imagenes)
    columnas = min(5, n)
    filas = math.ceil(n / columnas)

    c, h, w = imagenes.shape[1:]

    rejilla = torch.zeros(
        c,
        filas * h,
        columnas * w
    )

    for i, img in enumerate(imagenes):
        fila = i // columnas
        columna = i % columnas

        rejilla[
            :,
            fila * h:(fila + 1) * h,
            columna * w:(columna + 1) * w
        ] = img

    array = (rejilla.numpy() * 255).astype(np.uint8)

    if c == 1:
        imagen = Image.fromarray(array[0], mode="L")
    else:
        imagen = Image.fromarray(array.transpose(1, 2, 0))

    imagen.save(ruta)


def probar_puntos_latentes(modelo, datos, dispositivo, args, rng):
    """
    Genera puntos artificiales en el espacio latente
    y los decodifica para visualizar sus resultados.
    """

    modelo.eval()

    # 1. Codificar imágenes reales
    codigos = []

    with torch.no_grad():
        for i in range(0, len(datos), args.batch):
            x = a_tensor(datos[i:i + args.batch], dispositivo)
            z = modelo.encoder(x)
            codigos.append(z.cpu())

    Z = torch.cat(codigos, dim=0)

    print("\nEspacio latente:")
    print(f"Representaciones obtenidas: {len(Z)}")
    print(f"Dimensión latente: {Z.shape[1]}")

    # 2. Generar puntos aleatorios dentro del bounding box
    z_min = Z.min(dim=0).values
    z_max = Z.max(dim=0).values

    aleatorios = (
        z_min + torch.rand(args.n_aleatorios, Z.shape[1]) * (z_max - z_min)
    )

    # 3. Generar puntos intermedios entre representaciones reales
    indices_a = rng.integers(0, len(Z), size=args.n_intermedios)
    indices_b = rng.integers(0, len(Z), size=args.n_intermedios)

    # Evitar seleccionar el mismo punto dos veces
    for i in range(args.n_intermedios):
        while indices_a[i] == indices_b[i]:
            indices_b[i] = rng.integers(0, len(Z))

    z_a = Z[indices_a]
    z_b = Z[indices_b]

    # t entre 0 y 1, evitando los extremos
    t = torch.tensor(
        rng.uniform(0.1, 0.9, size=(args.n_intermedios, 1)),
        dtype=Z.dtype
    )

    intermedios = (1 - t) * z_a + t * z_b

    # 4. Decodificar puntos artificiales
    puntos = torch.cat([aleatorios, intermedios], dim=0)
    puntos = puntos.to(dispositivo)

    with torch.no_grad():
        imagenes = modelo.decoder(puntos)

    # 5. Guardar resultados
    os.makedirs(args.salida, exist_ok=True)

    ruta_aleatorios = os.path.join(
        args.salida, "puntos_aleatorios.png"
    )

    ruta_intermedios = os.path.join(
        args.salida, "puntos_intermedios.png"
    )

    guardar_imagenes(
        imagenes[:args.n_aleatorios],
        ruta_aleatorios
    )

    guardar_imagenes(
        imagenes[args.n_aleatorios:],
        ruta_intermedios
    )

    print("\nPuntos latentes generados:")
    print(f"Aleatorios: {ruta_aleatorios}")
    print(f"Intermedios: {ruta_intermedios}")

def main():
    args = parsear()

    torch.manual_seed(args.semilla)
    rng = np.random.default_rng(args.semilla)

    dispositivo = args.dispositivo

    # 1. Cargar checkpoint
    print(f"Cargando checkpoint: {args.checkpoint}")

    checkpoint = torch.load(
        args.checkpoint,
        map_location=dispositivo
    )

    dim_latente = checkpoint["dim_latente"]

    modelo = Autoencoder(dim_latente).to(dispositivo)
    modelo.load_state_dict(checkpoint["estado"])
    modelo.eval()

    print(f"Autoencoder cargado correctamente.")
    print(f"Dimensión latente: {dim_latente}")
    print(f"Dispositivo: {dispositivo}")

    # 2. Seleccionar imágenes aleatorias
    total = int(np.prod(N_VALORES))

    indices = rng.choice(
        total,
        size=args.n_imagenes,
        replace=False
    )

    print(f"\nCargando {args.n_imagenes} imágenes...")
    datos = cargar_indices(args.ruta, indices)

    # 3. Reconstruir imágenes por lotes
    originales = []
    reconstrucciones = []

    errores = []

    with torch.no_grad():
        for i in range(0, len(datos), args.batch):

            batch_np = datos[i:i + args.batch]
            x = a_tensor(batch_np, dispositivo)

            rec = modelo(x)

            # Guardamos las imágenes
            originales.append(x.cpu())
            reconstrucciones.append(rec.cpu())

            # Error MSE individual por imagen
            mse = (rec - x).pow(2).flatten(1).mean(dim=1)
            errores.extend(mse.cpu().tolist())

    originales = torch.cat(originales, dim=0)
    reconstrucciones = torch.cat(reconstrucciones, dim=0)

    # 4. Calcular métricas
    mse_global = np.mean(errores)

    print("\n========== RESULTADOS ==========")
    print(f"Imágenes evaluadas: {len(datos)}")
    print(f"MSE medio: {mse_global:.6f}")
    print(f"MSE mínimo: {np.min(errores):.6f}")
    print(f"MSE máximo: {np.max(errores):.6f}")
    print("================================")

    # 5. Guardar comparativa visual
    comparativa = torch.stack(
        [originales, reconstrucciones],
        dim=1
    )

    ruta_imagen = args.salida + "_reconstrucciones.png"

    os.makedirs(
        os.path.dirname(ruta_imagen) or ".",
        exist_ok=True
    )

    guardar_rejilla(comparativa, ruta_imagen)

    print(f"\nReconstrucciones guardadas en: {ruta_imagen}")

    # 6. Guardar métricas
    ruta_json = args.salida + "_metricas.json"

    resultados = {
        "checkpoint": args.checkpoint,
        "dim_latente": dim_latente,
        "n_imagenes": len(datos),
        "mse_medio": float(mse_global),
        "mse_minimo": float(np.min(errores)),
        "mse_maximo": float(np.max(errores)),
        "errores_individuales": errores
    }

    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2)

    print(f"Métricas guardadas en: {ruta_json}")

    if args.probar_latentes:
        probar_puntos_latentes(
            modelo,
            datos,
            dispositivo,
            args,
            rng
        )


if __name__ == "__main__":
    main()
