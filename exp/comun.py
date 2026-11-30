import h5py
import numpy as np
import torch
from PIL import Image
from torch import nn

FACTORES = ['floor_hue', 'wall_hue', 'object_hue', 'scale', 'shape', 'orientation']
N_VALORES = np.array([10, 10, 10, 8, 4, 15])


def indice_de_factores(valores):
    return np.ravel_multi_index(tuple(np.asarray(valores).T), tuple(N_VALORES))


def cargar_indices(ruta, indices, trozo=1024):
    indices = np.asarray(indices).reshape(-1)
    unicos, inverso = np.unique(indices, return_inverse=True)
    with h5py.File(ruta, 'r') as f:
        ds = f['images']
        inicio, final = int(unicos[0]), int(unicos[-1]) + 1
        if final - inicio <= trozo * 2:
            bloque = ds[inicio:final]
            out = bloque[unicos - inicio]
        else:
            out = np.empty((len(unicos),) + ds.shape[1:], dtype=np.uint8)
            for ini in range(0, ds.shape[0], trozo):
                a = np.searchsorted(unicos, ini)
                b = np.searchsorted(unicos, ini + trozo)
                if b > a:
                    bloque = ds[ini:ini + trozo]
                    out[a:b] = bloque[unicos[a:b] - ini]
    return out[inverso]


def a_tensor(imagenes_uint8, dispositivo):
    x = torch.from_numpy(np.ascontiguousarray(imagenes_uint8)).to(dispositivo)
    return x.permute(0, 3, 1, 2).float() / 255.0


def guardar_rejilla(tensor, ruta):
    t = tensor.detach().cpu().clamp(0, 1)
    k, p, c, h, w = t.shape
    arr = (t * 255).byte().permute(0, 3, 1, 4, 2).reshape(k * h, p * w, c).numpy()
    Image.fromarray(arr).save(ruta)


def bloque_conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(True))


def bloque_deconv(i, o):
    return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(True))


class Codificador(nn.Module):
    def __init__(self, dim_latente):
        super().__init__()
        self.conv = nn.Sequential(bloque_conv(3, 32), bloque_conv(32, 64),
                                  bloque_conv(64, 128), bloque_conv(128, 256))
        self.lineal = nn.Linear(256 * 4 * 4, dim_latente)

    def forward(self, x):
        return self.lineal(self.conv(x).flatten(1))


class Decodificador(nn.Module):
    def __init__(self, dim_latente):
        super().__init__()
        self.lineal = nn.Linear(dim_latente, 256 * 4 * 4)
        self.deconv = nn.Sequential(bloque_deconv(256, 128), bloque_deconv(128, 64),
                                    bloque_deconv(64, 32),
                                    nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def forward(self, z):
        return self.deconv(self.lineal(z).view(-1, 256, 4, 4))


class Autoencoder(nn.Module):
    def __init__(self, dim_latente):
        super().__init__()
        self.encoder = Codificador(dim_latente)
        self.decoder = Decodificador(dim_latente)

    def forward(self, x):
        return self.decoder(self.encoder(x))
