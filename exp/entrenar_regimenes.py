"""
entrenar_regimenes.py — Entrena encoders bajo distintos regímenes sobre 3D Shapes.

Regímenes:
  supervisado            → CE multi-tarea (una cabeza por factor)
  etiquetas_aleatorias   → idem pero con etiquetas permutadas (memorización)
  no_supervisado         → autoencoder estándar (MSE de reconstrucción)

Tras entrenar el encoder supervisado/etiquetas_aleatorias, con --entrenar-decoder
se congela el encoder y se entrena un decoder para poder hacer manifold walks
(compatible con correr_manifold.py).

Salida: <salida>/<regimen>.pt con claves:
  dim_latente, estado (Autoencoder completo), encoder, heads, historial, args

Uso:
  python entrenar_regimenes.py --ruta 3dshapes.h5 --regimen supervisado \
         --entrenar-decoder --salida checkpoints

Cambios de rendimiento respecto a la versión anterior:
  - Las imágenes se cargan UNA vez en RAM (uint8) en vez de leer de h5py cada batch.
  - Shuffle real de índices en cada epoch (antes solo se barajaba el orden de
    batches contiguos, y 3D Shapes está ordenado por factores).
  - Métricas acumuladas en GPU; un único .item() por epoch en vez de varios por step.
"""

import argparse
import json
import os

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from comun import FACTORES, N_VALORES, Autoencoder, a_tensor


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parsear():
    p = argparse.ArgumentParser(
        description='Entrena encoders supervisados / aleatorios / no supervisados')
    p.add_argument('--ruta', required=True, help='ruta a 3dshapes.h5')
    p.add_argument('--regimen',
                   choices=['supervisado', 'etiquetas_aleatorias', 'no_supervisado'],
                   default='supervisado')
    p.add_argument('--dim-latente', type=int, default=32)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--frac-val', type=float, default=0.1)
    p.add_argument('--entrenar-decoder', action='store_true',
                   help='tras el encoder, entrenar decoder con encoder congelado')
    p.add_argument('--epochs-decoder', type=int, default=10)
    p.add_argument('--salida', default='exp/checkpoints')
    p.add_argument('--semilla', type=int, default=0)
    p.add_argument('--dispositivo',
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Modelo
# ─────────────────────────────────────────────────────────────────────────────
class Modelo(nn.Module):
    """Autoencoder de comun.py + una cabeza lineal por factor."""

    def __init__(self, dim_latente):
        super().__init__()
        # Reutilizamos la arquitectura del Autoencoder para garantizar que el
        # encoder y el decoder son bit-compatibles con correr_manifold.py.
        self.ae = Autoencoder(dim_latente)
        self.heads = nn.ModuleList([nn.Linear(dim_latente, n) for n in N_VALORES])

    @property
    def encoder(self):
        return self.ae.encoder

    @property
    def decoder(self):
        return self.ae.decoder

    def forward(self, x):
        z = self.encoder(x)
        logits = [h(z) for h in self.heads]
        return z, logits


# ─────────────────────────────────────────────────────────────────────────────
# Datos
# ─────────────────────────────────────────────────────────────────────────────
def cargar_datos(ruta):
    """Lee imágenes y etiquetas de 3dshapes.h5 una sola vez (todo en RAM)."""
    with h5py.File(ruta, 'r') as f:
        imgs = f['images'][:]      # uint8 (N, 64, 64, 3), ~5.9 GB
        labels = f['labels'][:]
    return imgs, labels


def normalizar_etiquetas(labels):
    """Convierte valores de factor a índices de clase contiguos."""
    esperadas = np.asarray(N_VALORES, dtype=np.int64)
    if labels.ndim != 2 or labels.shape[1] != len(esperadas):
        raise ValueError(
            f'Las etiquetas deben tener forma (N, {len(esperadas)}), '
            f'pero tienen {labels.shape}.')

    if not np.isfinite(labels).all():
        raise ValueError('Las etiquetas contienen valores no finitos.')

    normalizadas = np.empty(labels.shape, dtype=np.int64)
    for j, n_clases in enumerate(esperadas):
        valores = np.unique(labels[:, j])
        if len(valores) > n_clases:
            raise ValueError(
                f'Etiquetas inválidas para {FACTORES[j]}: rango '
                f'[{valores.min()}, {valores.max()}] contiene '
                f'{len(valores)} valores; se esperaban como máximo '
                f'{n_clases} clases.')
        normalizadas[:, j] = np.searchsorted(valores, labels[:, j])
        if not np.array_equal(valores, np.arange(len(valores))):
            print(f'  Codificando {FACTORES[j]}: {len(valores)} valores '
                  'observados a índices 0-based')
    return normalizadas


def iter_batches(indices, batch_size, shuffle=False, rng=None):
    """Shuffle real de los índices (no solo del orden de batches contiguos)."""
    if shuffle and rng is not None:
        indices = rng.permutation(indices)
    for i in range(0, len(indices), batch_size):
        yield indices[i:i + batch_size]


def get_x(imgs, batch_idx, dispositivo):
    """Batch de imágenes desde RAM -> tensor en dispositivo (vía a_tensor)."""
    return a_tensor(imgs[batch_idx], dispositivo)


# ─────────────────────────────────────────────────────────────────────────────
# Entrenamiento supervisado / etiquetas aleatorias
# ─────────────────────────────────────────────────────────────────────────────
def entrenar_supervisado(modelo, imgs, labels, idx_train, idx_val, args, rng):
    opt = torch.optim.AdamW(modelo.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    hist = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    n_fact = len(FACTORES)
    dev = args.dispositivo

    for epoch in range(args.epochs):
        modelo.train()
        perdidas = torch.zeros((), device=dev)
        aciertos = torch.zeros((), device=dev)
        total = 0
        for batch_idx in iter_batches(idx_train, args.batch, shuffle=True, rng=rng):
            x = get_x(imgs, batch_idx, dev)
            y = torch.from_numpy(labels[batch_idx]).to(dev)

            _, logits = modelo(x)
            loss = sum(F.cross_entropy(logits[j], y[:, j]) for j in range(n_fact))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            with torch.no_grad():
                perdidas += loss.detach() * len(batch_idx)
                aciertos += sum((logits[j].argmax(1) == y[:, j]).sum()
                                for j in range(n_fact))
            total += len(batch_idx) * n_fact

        sched.step()
        val_loss, val_acc = evaluar_supervisado(modelo, imgs, labels, idx_val, args)
        hist['train_loss'].append(perdidas.item() / len(idx_train))
        hist['train_acc'].append(aciertos.item() / total)
        hist['val_loss'].append(val_loss)
        hist['val_acc'].append(val_acc)
        print(f'  ep {epoch + 1:02d} | train loss {hist["train_loss"][-1]:.4f} '
              f'acc {hist["train_acc"][-1]:.3f} | '
              f'val loss {val_loss:.4f} acc {val_acc:.3f}')
    return hist


@torch.no_grad()
def evaluar_supervisado(modelo, imgs, labels, indices, args):
    modelo.eval()
    dev = args.dispositivo
    perdidas = torch.zeros((), device=dev)
    aciertos = torch.zeros((), device=dev)
    total = 0
    n_fact = len(FACTORES)
    for batch_idx in iter_batches(indices, args.batch):
        x = get_x(imgs, batch_idx, dev)
        y = torch.from_numpy(labels[batch_idx]).to(dev)
        z = modelo.encoder(x)
        logits = [h(z) for h in modelo.heads]
        loss = sum(F.cross_entropy(logits[j], y[:, j]) for j in range(n_fact))
        perdidas += loss * len(batch_idx)
        aciertos += sum((logits[j].argmax(1) == y[:, j]).sum()
                        for j in range(n_fact))
        total += len(batch_idx) * n_fact
    return perdidas.item() / len(indices), aciertos.item() / total


# ─────────────────────────────────────────────────────────────────────────────
# Entrenamiento no supervisado (autoencoder)
# ─────────────────────────────────────────────────────────────────────────────
def entrenar_no_supervisado(modelo, imgs, idx_train, idx_val, args, rng):
    opt = torch.optim.AdamW(modelo.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    hist = {'train_loss': [], 'val_loss': []}
    dev = args.dispositivo
    for epoch in range(args.epochs):
        modelo.train()
        perdidas = torch.zeros((), device=dev)
        total = 0
        for batch_idx in iter_batches(idx_train, args.batch, shuffle=True, rng=rng):
            x = get_x(imgs, batch_idx, dev)
            z = modelo.encoder(x)
            recon = modelo.decoder(z)
            loss = F.mse_loss(recon, x)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            perdidas += loss.detach() * len(batch_idx)
            total += len(batch_idx)
        val_loss = evaluar_reconstruccion(modelo, imgs, idx_val, args)
        hist['train_loss'].append(perdidas.item() / total)
        hist['val_loss'].append(val_loss)
        print(f'  ep {epoch + 1:02d} | train MSE {hist["train_loss"][-1]:.5f} '
              f'| val MSE {val_loss:.5f}')
    return hist


@torch.no_grad()
def evaluar_reconstruccion(modelo, imgs, indices, args):
    modelo.eval()
    dev = args.dispositivo
    perdidas = torch.zeros((), device=dev)
    total = 0
    for batch_idx in iter_batches(indices, args.batch):
        x = get_x(imgs, batch_idx, dev)
        z = modelo.encoder(x)
        recon = modelo.decoder(z)
        perdidas += F.mse_loss(recon, x) * len(batch_idx)
        total += len(batch_idx)
    return perdidas.item() / total


# ─────────────────────────────────────────────────────────────────────────────
# Entrenar decoder con encoder congelado
# ─────────────────────────────────────────────────────────────────────────────
def entrenar_decoder(modelo, imgs, idx_train, idx_val, args, rng):
    for p in modelo.encoder.parameters():
        p.requires_grad = False
    for p in modelo.heads.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW(modelo.decoder.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    hist = {'train_loss': [], 'val_loss': []}
    dev = args.dispositivo
    for epoch in range(args.epochs_decoder):
        modelo.train()
        perdidas = torch.zeros((), device=dev)
        total = 0
        for batch_idx in iter_batches(idx_train, args.batch, shuffle=True, rng=rng):
            x = get_x(imgs, batch_idx, dev)
            with torch.no_grad():
                z = modelo.encoder(x)
            recon = modelo.decoder(z)
            loss = F.mse_loss(recon, x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            perdidas += loss.detach() * len(batch_idx)
            total += len(batch_idx)
        val_loss = evaluar_reconstruccion(modelo, imgs, idx_val, args)
        hist['train_loss'].append(perdidas.item() / total)
        hist['val_loss'].append(val_loss)
        print(f'  dec ep {epoch + 1:02d} | train MSE {hist["train_loss"][-1]:.5f} '
              f'| val MSE {val_loss:.5f}')
    return hist


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parsear()
    os.makedirs(args.salida, exist_ok=True)
    torch.manual_seed(args.semilla)
    np.random.seed(args.semilla)
    rng = np.random.default_rng(args.semilla)

    print(f'Régimen: {args.regimen} | dim latente: {args.dim_latente} | '
          f'dispositivo: {args.dispositivo}')

    print('Cargando dataset en RAM...')
    imgs, labels_raw = cargar_datos(args.ruta)
    labels = normalizar_etiquetas(labels_raw)
    N = len(labels)
    print(f'Dataset: {N} muestras | imágenes: {imgs.shape} {imgs.dtype} | '
          f'etiquetas: {labels.shape}')

    if args.regimen == 'etiquetas_aleatorias':
        print('  → Permutando etiquetas por factor (memorización)')
        for j in range(labels.shape[1]):
            labels[:, j] = rng.permutation(labels[:, j])

    # Split reproducible
    perm = rng.permutation(N)
    n_val = int(args.frac_val * N)
    idx_val = np.sort(perm[:n_val])
    idx_train = np.sort(perm[n_val:])
    print(f'Train: {len(idx_train)} | Val: {len(idx_val)}')

    modelo = Modelo(args.dim_latente).to(args.dispositivo)
    n_enc = sum(p.numel() for p in modelo.encoder.parameters())
    n_dec = sum(p.numel() for p in modelo.decoder.parameters())
    print(f'Parámetros encoder: {n_enc:,} | decoder: {n_dec:,}')

    # ── Entrenamiento principal ──────────────────────────────────────────
    if args.regimen == 'no_supervisado':
        historial = entrenar_no_supervisado(modelo, imgs, idx_train, idx_val, args, rng)
    else:
        historial = entrenar_supervisado(modelo, imgs, labels,
                                         idx_train, idx_val, args, rng)
        if args.entrenar_decoder:
            print('\nEntrenando decoder (encoder congelado)...')
            historial['decoder'] = entrenar_decoder(modelo, imgs,
                                                    idx_train, idx_val, args, rng)

    # ── Guardar checkpoint compatible con correr_manifold.py ────────────
    ruta_ckpt = os.path.join(args.salida, f'{args.regimen}.pt')
    torch.save({
        'dim_latente': args.dim_latente,
        'regimen': args.regimen,
        'estado': modelo.ae.state_dict(),        # ← usado por correr_manifold
        'encoder': modelo.encoder.state_dict(),  # ← útil para transferencia
        'heads': modelo.heads.state_dict(),
        'historial': historial,
        'args': vars(args),
    }, ruta_ckpt)
    print(f'\nCheckpoint: {ruta_ckpt}')

    with open(os.path.join(args.salida, f'{args.regimen}_historial.json'), 'w') as f:
        json.dump(historial, f, indent=2)


if __name__ == '__main__':
    main()