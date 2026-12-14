import torch

from comun import DISPOSITIVO, RAIZ, Encoder, cargar_config
from e9_celeba import metricas_vecinos
from e9_metrica_inducida import similitud
from e10_geo import cargar_todo, crear_red, metrica, metrica_desde_rasgos, metrica_fija, perdida_geo, rasgos

# Comprobaciones de E10 antes de entrenar, con modelos del piloto de CelebA


def cargar(nombre, grupo, cfg):
    red = Encoder({grupo: len(cfg["grupos"][grupo])}).to(DISPOSITIVO)
    red.load_state_dict(torch.load(RAIZ / "salidas_celeba_semillas" / "modelos" / f"{nombre}.pt", map_location=DISPOSITIVO))
    return red.eval()


cfg = cargar_config("config_geo.yaml")
x, _, _, _, _, vecindarios = cargar_todo(cfg)
pelo, boca, aleatoria = cargar("pelo_s0", "pelo", cfg), cargar("boca", "boca", cfg), cargar("sin_entrenar", "pelo", cfg)
print("vecindarios", tuple(vecindarios.shape))

# 1. Invariancia a rotar c3 con una matriz ortogonal, y no invariancia a una matriz cualquiera
with torch.no_grad():
    z = rasgos(pelo, x[vecindarios.flatten()].float() / 255, "c3").view(*vecindarios.shape, -1)
Q = torch.linalg.qr(torch.randn(z.shape[-1], z.shape[-1], device=DISPOSITIVO))[0]
M = torch.randn(z.shape[-1], z.shape[-1], device=DISPOSITIVO)
G = metrica_desde_rasgos(z)
print("1 - cos tras rotar:", perdida_geo(metrica_desde_rasgos(z @ Q), G).item())
print("1 - cos tras una lineal cualquiera:", perdida_geo(metrica_desde_rasgos(z @ M), G).item())

# 2. Es la métrica de E9 (vecinos, cruda): 1 - L_geo = similitud de e9
G_pelo, G_boca, G_aleatoria = (metrica_fija(r, x, vecindarios, "c3") for r in (pelo, boca, aleatoria))
with torch.no_grad():
    zs = {n: rasgos(r, x[vecindarios.flatten()].float() / 255, "c3").view(*vecindarios.shape, -1)
          for n, r in [("pelo", pelo), ("boca", boca), ("aleatoria", aleatoria)]}
for a, b, Ga, Gb in [("pelo", "boca", G_pelo, G_boca), ("pelo", "aleatoria", G_pelo, G_aleatoria)]:
    e9 = similitud(metricas_vecinos(torch.cat([zs[a][:, :1].expand(-1, 11, -1), zs[a][:, 1:]], 1)),
                   metricas_vecinos(torch.cat([zs[b][:, :1].expand(-1, 11, -1), zs[b][:, 1:]], 1)))
    print(f"{a} vs {b}: 1 - L_geo = {1 - perdida_geo(Ga, Gb).item():.4f}, similitud de E9 = {e9:.4f}")
print("L_geo de una red consigo misma:", perdida_geo(G_pelo, G_pelo).item())

# 3. El gradiente llega a c1-c3 y no a c4 ni a la cabeza
red = crear_red(cfg, "boca").train()
perdida_geo(metrica(red, x, vecindarios[:32], "c3"), G_pelo[:32]).backward()
for nombre in ["c1", "c2", "c3", "c4", "emb", "cabezas"]:
    normas = [p.grad.norm().item() for p in getattr(red, nombre).parameters() if p.grad is not None]
    print(f"gradiente en {nombre}: {sum(normas):.2e}" if normas else f"gradiente en {nombre}: ninguno")

# 4. Arquitectura distinta: c3 de 64 dimensiones, G sigue siendo 8 x 8
estrecha = crear_red(cfg, "boca", 0.5).eval()
G_estrecha = metrica_fija(estrecha, x, vecindarios, "c3")
print("ancho 0.5: G", tuple(G_estrecha.shape), "L_geo hacia pelo sin entrenar:", round(perdida_geo(G_estrecha, G_pelo).item(), 4),
      "| parámetros", sum(p.numel() for p in estrecha.parameters()), "frente a", sum(p.numel() for p in red.parameters()))
