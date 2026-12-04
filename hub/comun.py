import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

RAIZ = Path(__file__).resolve().parent
FACTORES = ["floor_hue", "wall_hue", "object_hue", "scale", "shape", "orientation"]
NUM_VALORES = {"floor_hue": 10, "wall_hue": 10, "object_hue": 10, "scale": 8, "shape": 4, "orientation": 15}
CAPAS = ["c1", "c2", "c3", "c4", "emb"]
SPLITS = ["train", "anclas", "eval"]
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"


def cargar_config(ruta="config.yaml"):
    with open(RAIZ / ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def ruta_salida(cfg, *partes):
    ruta = RAIZ / cfg["salidas"] / Path(*partes)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    return ruta


def fijar_semilla(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)


def apuntar_tiempo(cfg, fase, segundos):
    ruta = ruta_salida(cfg, "resultados", "tiempos.csv")
    nuevo = not ruta.exists()
    with open(ruta, "a", newline="") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["fase", "segundos", "fecha"])
        w.writerow([fase, round(segundos, 1), time.strftime("%Y-%m-%d %H:%M")])


# ---------- datos ----------

def cargar_datos(cfg):
    carpeta = RAIZ / cfg["salidas"] / "datos"
    imagenes = np.load(carpeta / "imagenes.npy")
    etiquetas = np.load(carpeta / "etiquetas.npy")
    particion = np.load(carpeta / "particion.npy")
    return imagenes, etiquetas, particion


def indices_split(particion, split):
    # Orden aleatorio fijo: el subconjunto está ordenado por factores como el h5,
    # así que cualquier "primeros n" sin barajar estaría sesgado
    idx = np.flatnonzero(particion == SPLITS.index(split))
    return np.random.default_rng(0).permutation(idx)


def imagenes_a_gpu(imagenes):
    return torch.from_numpy(imagenes).permute(0, 3, 1, 2).contiguous().to(DISPOSITIVO)


def lote_float(imagenes_gpu, idx):
    return imagenes_gpu[idx].float() / 255.0


# ---------- modelos ----------

def bloque_bajada(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


def bloque_subida(c_in, c_out):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class Encoder(nn.Module):
    # 64x64 -> c1 32x32x32 -> c2 16x16x64 -> c3 8x8x128 -> c4 4x4x256 -> emb 128
    def __init__(self, cabezas=None):
        super().__init__()
        self.c1 = bloque_bajada(3, 32)
        self.c2 = bloque_bajada(32, 64)
        self.c3 = bloque_bajada(64, 128)
        self.c4 = bloque_bajada(128, 256)
        self.emb = nn.Sequential(nn.Linear(256, 256), nn.ReLU(inplace=True), nn.Linear(256, 128))
        cabezas = cabezas or {}
        self.cabezas = nn.ModuleDict({f: nn.Linear(128, n) for f, n in cabezas.items()})

    def capas(self, x):
        acts = {}
        h = x
        for nombre in ["c1", "c2", "c3", "c4"]:
            h = getattr(self, nombre)(h)
            acts[nombre] = h.mean(dim=(2, 3))
        acts["emb"] = self.emb(acts["c4"])
        return acts

    def forward(self, x):
        z = self.capas(x)["emb"]
        return {f: cabeza(z) for f, cabeza in self.cabezas.items()}


class Decoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # Se fijan al entrenar con la media y desviación del embedding de entrada
        self.register_buffer("media", torch.zeros(dim))
        self.register_buffer("escala", torch.ones(dim))
        self.entrada = nn.Linear(dim, 256 * 4 * 4)
        self.red = nn.Sequential(
            bloque_subida(256, 128),
            bloque_subida(128, 64),
            bloque_subida(64, 32),
            bloque_subida(32, 32),
            nn.Conv2d(32, 3, 3, padding=1),
        )

    def forward(self, z):
        z = (z - self.media) / self.escala
        h = F.relu(self.entrada(z)).view(-1, 256, 4, 4)
        return torch.sigmoid(self.red(h))


class ResNetCapas(nn.Module):
    # ResNet18 de main con las mismas cinco capas que Encoder, promediadas en el espacio
    def __init__(self, ruta_checkpoint):
        super().__init__()
        from demiurgo.models.resnet_encoder import load_backbone
        checkpoint = torch.load(RAIZ / ruta_checkpoint, map_location="cpu", weights_only=False)
        self.red, _ = load_backbone(checkpoint)

    def capas(self, x):
        r = self.red
        h = r.maxpool(r.relu(r.bn1(r.conv1((x - 0.5) / 0.5))))
        acts = {"c1": h.mean(dim=(2, 3))}
        for nombre, capa in [("c2", r.layer1), ("c3", r.layer2), ("c4", r.layer3), ("emb", r.layer4)]:
            h = capa(h)
            acts[nombre] = h.mean(dim=(2, 3))
        return acts


class AutoencoderCapas(nn.Module):
    # ConvAutoencoder64 de main (checkpoint externo). c1-c4 son las cuatro convoluciones del encoder
    # promediadas en el espacio y emb es el latente de 64.
    def __init__(self, ruta_checkpoint):
        super().__init__()
        from demiurgo.models.conv_autoencoder import ConvAutoencoder64
        checkpoint = torch.load(RAIZ / ruta_checkpoint, map_location="cpu", weights_only=False)
        self.red = ConvAutoencoder64(checkpoint["config"]["model"]["latent_dim"])
        self.red.load_state_dict(checkpoint["model_state_dict"])

    def capas(self, x):
        acts = {}
        h = x
        for i, nombre in enumerate(["c1", "c2", "c3", "c4"]):
            h = self.red.encoder_convs[2 * i](h)
            if i < 3:
                h = self.red.encoder_convs[2 * i + 1](h)
            acts[nombre] = h.mean(dim=(2, 3))
        acts["emb"] = self.red.to_latent(h.flatten(start_dim=1))
        return acts

    def decodificar(self, z):
        return self.red.decode(z)


def crear_encoder(spec):
    if "resnet" in spec:
        return ResNetCapas(spec["resnet"])
    if "autoencoder" in spec:
        return AutoencoderCapas(spec["autoencoder"])
    if spec["objetivo"] == "reconstruccion":
        return Encoder()
    return Encoder({f: NUM_VALORES[f] for f in spec["objetivo"]})


def cargar_encoder(cfg, nombre, spec):
    modelo = crear_encoder(spec)
    if "resnet" in spec or "autoencoder" in spec:
        return modelo.to(DISPOSITIVO).eval()
    modelo.load_state_dict(torch.load(ruta_salida(cfg, "modelos", f"{nombre}.pt"), map_location=DISPOSITIVO))
    return modelo.to(DISPOSITIVO).eval()


def cargar_decoder(cfg, nombre, capa, dim):
    decoder = Decoder(dim)
    decoder.load_state_dict(torch.load(ruta_salida(cfg, "modelos", f"decoder_{nombre}_{capa}.pt"), map_location=DISPOSITIVO))
    return decoder.to(DISPOSITIVO).eval()


class JuezCompuesto:
    # Juzga los 6 factores de una imagen sin entrenar nada nuevo: forma, tono del objeto,
    # escala y orientación con las cabezas de los especialistas; suelo y pared con el
    # prototipo de color más cercano en una zona fija de la imagen.
    ZONAS = {"floor_hue": (slice(56, 63), slice(2, 10)), "wall_hue": (slice(18, 30), slice(1, 8))}
    CABEZAS = {"shape": "forma_s0", "object_hue": "color_s0", "scale": "escala_orient", "orientation": "escala_orient"}

    def __init__(self, cfg, n=20000):
        imagenes, etiquetas, particion = cargar_datos(cfg)
        idx = indices_split(particion, "train")[:n]
        self.prototipos = {}
        for f, (filas, cols) in self.ZONAS.items():
            color = imagenes[idx][:, filas, cols].reshape(len(idx), -1, 3).mean(1) / 255.0
            j = FACTORES.index(f)
            self.prototipos[f] = torch.tensor(np.stack([color[etiquetas[idx, j] == v].mean(0) for v in range(10)]),
                                              dtype=torch.float32, device=DISPOSITIVO)
        self.modelos = {m: cargar_encoder(cfg, m, cfg["modelos"][m]) for m in set(self.CABEZAS.values())}

    @torch.no_grad()
    def __call__(self, imgs):
        salida = {}
        for f, (filas, cols) in self.ZONAS.items():
            color = imgs[:, :, filas, cols].mean(dim=(2, 3))
            salida[f] = -torch.cdist(color, self.prototipos[f])
        logits = {m: modelo(imgs) for m, modelo in self.modelos.items()}
        for f, m in self.CABEZAS.items():
            salida[f] = logits[m][f]
        return salida


# ---------- embeddings guardados ----------

def cargar_embedding(cfg, modelo, capa, split):
    return np.load(ruta_salida(cfg, "embeddings", modelo, f"{capa}_{split}.npy")).astype(np.float32)


# ---------- métricas ----------

def ssim(a, b):
    # a, b: (n, 3, h, w) en [0, 1]; ventana gaussiana 11x11, sigma 1.5
    x = torch.arange(11, dtype=a.dtype, device=a.device) - 5
    g = torch.exp(-x**2 / (2 * 1.5**2))
    g = g / g.sum()
    ventana = (g[:, None] * g[None, :]).expand(3, 1, 11, 11)
    media = lambda t: F.conv2d(t, ventana, groups=3)
    mu_a, mu_b = media(a), media(b)
    var_a = media(a * a) - mu_a**2
    var_b = media(b * b) - mu_b**2
    cov = media(a * b) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    mapa = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return mapa.mean(dim=(1, 2, 3))
