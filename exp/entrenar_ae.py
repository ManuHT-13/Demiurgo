import argparse
import json
import os

import numpy as np
import torch
from torch import nn

from comun import (N_VALORES, Autoencoder, a_tensor, cargar_indices,
                   guardar_rejilla)


def parsear():
    p = argparse.ArgumentParser()
    p.add_argument('--ruta', required=True)
    p.add_argument('--salida', default='ae.pt')
    p.add_argument('--dim-latente', type=int, default=32)
    p.add_argument('--n-entrenamiento', type=int, default=120000)
    p.add_argument('--fraccion-val', type=float, default=0.05)
    p.add_argument('--epocas', type=int, default=30)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--semilla', type=int, default=0)
    p.add_argument('--dispositivo',
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def evaluar(modelo, datos, batch, dev):
    modelo.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(datos), batch):
            x = a_tensor(datos[i:i + batch], dev)
            total += nn.functional.mse_loss(modelo(x), x, reduction='sum').item()
    return total / datos.size


def main():
    a = parsear()
    torch.manual_seed(a.semilla)
    rng = np.random.default_rng(a.semilla)
    dev = a.dispositivo

    total = int(np.prod(N_VALORES))
    idx = rng.choice(total, size=a.n_entrenamiento, replace=False)
    print(f'Cargando {a.n_entrenamiento} imagenes...')
    datos = cargar_indices(a.ruta, idx)

    n_val = int(len(datos) * a.fraccion_val)
    val, tr = datos[:n_val], datos[n_val:]

    modelo = Autoencoder(a.dim_latente).to(dev)
    opt = torch.optim.Adam(modelo.parameters(), lr=a.lr)
    pasos_epoca = int(np.ceil(len(tr) / a.batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epocas * pasos_epoca)

    mejor = float('inf')
    historial = []
    for ep in range(a.epocas):
        modelo.train()
        orden = rng.permutation(len(tr))
        acum = 0.0
        for i in range(0, len(tr), a.batch):
            x = a_tensor(tr[orden[i:i + a.batch]], dev)
            perdida = nn.functional.mse_loss(modelo(x), x)
            opt.zero_grad()
            perdida.backward()
            opt.step()
            sched.step()
            acum += perdida.item() * len(x)
        l_tr = acum / len(tr)
        l_val = evaluar(modelo, val, a.batch, dev)
        historial.append({'epoca': ep + 1, 'mse_entrenamiento': l_tr, 'mse_validacion': l_val})
        print(f'epoca {ep + 1:3d} | train {l_tr:.5f} | val {l_val:.5f}')
        if l_val < mejor:
            mejor = l_val
            torch.save({'dim_latente': a.dim_latente, 'estado': modelo.state_dict()},
                       a.salida)

    ckpt = torch.load(a.salida, map_location=dev)
    modelo.load_state_dict(ckpt['estado'])
    modelo.eval()
    with torch.no_grad():
        x = a_tensor(val[:8], dev)
        rec = modelo(x)
    guardar_rejilla(torch.stack([x, rec], dim=1),
                    os.path.splitext(a.salida)[0] + '_reconstrucciones.png')
    with open(os.path.splitext(a.salida)[0] + '_historial.json', 'w') as f:
        json.dump({'mejor_mse_validacion': mejor, 'historial': historial,
                   'args': vars(a)}, f, indent=2)
    print(f'Mejor MSE de validacion {mejor:.5f} | checkpoint en {a.salida}')


if __name__ == '__main__':
    main()
