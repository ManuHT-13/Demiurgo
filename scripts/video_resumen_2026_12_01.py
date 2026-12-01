"""Summary video of the work of 2026-12-01, for a non-specialist audience.

    python scripts/video_resumen_2026_12_01.py
"""

import textwrap
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt

from demiurgo.analysis.loading import embed, load_pair
from demiurgo.data.shapes3d import factor_codes, load_images_uint8

OUTPUT = Path("docs/2026-12-01-resumen-del-dia.mp4")
FPS = 10
SIZE = (12.8, 7.2)
H5 = "data/raw/3dshapes.h5"
RESULTS = Path("results/manifold_walk")
SUPERVISED = "experiments/3dshapes_decoder_from_supervised_shape_n50000/checkpoints/avgpool/best_model.pt"
SIMCLR = "experiments/3dshapes_decoder_from_simclr_n50000/checkpoints/avgpool/best_model.pt"
BLUE, GREEN, GRAY = "#1f77b4", "#2ca02c", "#7f7f7f"
NAME_A = "Red A (aprende la forma)"
NAME_B = "Red B (SimCLR)"
FACTORS = {
    "floor_hue": "color del suelo",
    "wall_hue": "color de la pared",
    "object_hue": "color del objeto",
    "scale": "tamaño",
    "shape": "forma",
    "orientation": "orientación",
}

plt.rcParams.update({"font.size": 15, "font.family": "DejaVu Sans"})


def figure():
    fig = plt.figure(figsize=SIZE, dpi=100)
    fig.patch.set_facecolor("white")
    return fig


def title(fig, text, subtitle=None):
    fig.text(0.04, 0.93, text, fontsize=30, weight="bold", va="top")
    if subtitle:
        fig.text(0.04, 0.85, subtitle, fontsize=16, color="#444444", va="top")


def paragraph(fig, x, y, text, width=48, size=17, **kwargs):
    lines = "\n".join(textwrap.fill(part, width) for part in text.split("\n"))
    fig.text(x, y, lines, fontsize=size, va="top", linespacing=1.45, **kwargs)


def render(fig):
    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    plt.close(fig)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


class Video:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        for codec in ("avc1", "mp4v"):
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), FPS, (1280, 720))
            if self.writer.isOpened():
                print("codec", codec)
                break
        self.seconds = 0.0

    def hold(self, frame, seconds):
        for _ in range(int(seconds * FPS)):
            self.writer.write(frame)
        self.seconds += seconds

    def close(self):
        self.writer.release()


def show_image(ax, image, label=None, size=11):
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if label:
        ax.set_title(label, fontsize=size)


# ---------------------------------------------------------------- data

codes, sizes = factor_codes(H5)
base = np.array([2, 5, 7, 3, 1, 7])
rows = []
for column, factor in enumerate(FACTORS):
    count = min(6, sizes[column])
    row = []
    for value in np.linspace(0, sizes[column] - 1, count).round().astype(int):
        code = base.copy()
        code[column] = value
        row.append(int(np.ravel_multi_index(code, sizes)))
    rows.append(row)
grid_images = load_images_uint8(H5, indices=np.unique(np.concatenate(rows))).numpy()
grid_index = {index: i for i, index in enumerate(np.unique(np.concatenate(rows)))}

device = "cuda" if torch.cuda.is_available() else "cpu"
model_a, model_b = load_pair(SUPERVISED, device), load_pair(SIMCLR, device)
with np.load(model_a.split_path) as split:
    val = np.sort(np.random.default_rng(7).choice(split["val"], 1500, replace=False))
val_images = load_images_uint8(H5, indices=val)
z_a, z_b = embed(model_a, val_images), embed(model_b, val_images)
shapes = codes[val, 4]

examples = [int(np.flatnonzero(shapes == s)[i]) for s, i in ((0, 0), (1, 1), (2, 2), (3, 3), (1, 5), (3, 6))]
with torch.no_grad():
    redraw_a = model_a.decode(z_a[examples].to(device)).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
    redraw_b = model_b.decode(z_b[examples].to(device)).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()


def pca_2d(z):
    centered = (z - z.mean(0)).double()
    return (centered @ torch.linalg.svd(centered, full_matrices=False)[2][:2].T).numpy()


probes = pd.read_csv(RESULTS / "comparisons/v1_blend05/probes.csv")
curves = {
    name: pd.read_csv(RESULTS / f"{name}/v1_blend05/prune/curves.csv")
    for name in ("supervised_shape_n50000", "simclr_n50000")
}


def walk_frames(variant, point=1):
    with np.load(RESULTS / f"supervised_shape_n50000/{variant}/walks.npz") as saved:
        return saved["images"][:, point].transpose(0, 2, 3, 1)


walks = {
    "Paseo original\n(se atasca enseguida)": walk_frames("v1_blend05"),
    "Paseo corregido\n(recorre escenas)": walk_frames("data_tangent6_normal"),
    "Sin corrección\n(se sale del mundo)": walk_frames("data_tangent_free"),
}

# ---------------------------------------------------------------- slides

video = Video(OUTPUT)

fig = figure()
fig.text(0.5, 0.62, "¿Qué aprende una red neuronal\nsobre un mundo de juguete?", fontsize=40,
         weight="bold", ha="center", va="center", linespacing=1.3)
fig.text(0.5, 0.36, "Resumen del trabajo del 1 de diciembre de 2026", fontsize=20, ha="center", color="#444444")
fig.text(0.5, 0.28, "TFG · representaciones en 3D Shapes", fontsize=17, ha="center", color=GRAY)
video.hold(render(fig), 5)

fig = figure()
title(fig, "El mundo de juguete: 3D Shapes",
      "Cada imagen la deciden solo 6 cosas, y sabemos cuáles: así podemos comprobar qué aprende la red.")
for r, (row, label) in enumerate(zip(rows, FACTORS.values())):
    fig.text(0.04, 0.74 - r * 0.122, label, fontsize=16, va="center")
    for c, index in enumerate(row):
        ax = fig.add_axes([0.25 + c * 0.075, 0.69 - r * 0.122, 0.07, 0.11])
        show_image(ax, grid_images[grid_index[index]])
paragraph(fig, 0.74, 0.7, "En cada fila cambia una sola cosa y todo lo demás se queda igual.\n\n"
          "En total hay 480.000 imágenes: todas las combinaciones posibles.", width=26, size=16)
video.hold(render(fig), 11)

fig = figure()
title(fig, "Dos redes, dos formas de aprender",
      "Misma arquitectura y mismas 50.000 fotos. Solo cambia lo que se les pide.")
for y, color, name, task in (
    (0.62, BLUE, NAME_A, "Se le enseña a decir qué forma tiene el objeto: cubo, cilindro, esfera o cápsula."),
    (0.36, GREEN, NAME_B, "Se le enseña a reconocer la misma foto aunque la recortemos, la volteemos o le cambiemos el color."),
):
    fig.patches.append(plt.Rectangle((0.04, y - 0.06), 0.4, 0.2, transform=fig.transFigure,
                                     facecolor=color, alpha=0.12, edgecolor=color))
    fig.text(0.06, y + 0.1, name, fontsize=19, weight="bold", color=color, va="top")
    paragraph(fig, 0.06, y + 0.04, task, width=40, size=15)
paragraph(fig, 0.52, 0.66, "Las dos convierten cada foto en una lista de 512 números: su forma de \"ver\" la foto.\n\n"
          "Nuestra pregunta es qué guarda esa lista y cómo la ordena cada red.", width=40, size=17)
fig.text(0.52, 0.2, "foto  →  red  →  512 números", fontsize=22, weight="bold", color="#333333")
video.hold(render(fig), 11)

fig = figure()
title(fig, "El \"dibujante\"",
      "Otra red intenta volver a dibujar la foto a partir de los 512 números.")
for c in range(len(examples)):
    for r, (images, label) in enumerate((
        (val_images.numpy()[examples], "foto real"),
        (redraw_a, "dibujo desde la red A"),
        (redraw_b, "dibujo desde la red B"),
    )):
        ax = fig.add_axes([0.27 + c * 0.1, 0.6 - r * 0.17, 0.09, 0.15])
        show_image(ax, images[c])
        if c == 0:
            fig.text(0.04, 0.675 - r * 0.17, label, fontsize=16, va="center")
paragraph(fig, 0.04, 0.22, "Los dibujos salen borrosos: los números no guardan todos los detalles. La red A acierta el color de la pared; "
          "la red B lo cambia (rojo → morado), porque al entrenarla le cambiábamos el color a las fotos. A cambio, dibuja mejor la forma.", width=95, size=16)
video.hold(render(fig), 11)

fig = figure()
title(fig, "La gran pregunta: la hipótesis platónica")
paragraph(fig, 0.06, 0.74, "Platón decía que lo que vemos son sombras de una realidad común.\n\n"
          "Unos investigadores del MIT propusieron en 2024 algo parecido para la inteligencia artificial: "
          "redes entrenadas de formas muy distintas acabarían viendo el mundo de la misma manera.\n\n"
          "En nuestro mundo de juguete podemos ponerlo a prueba, porque conocemos la realidad exacta: las 6 cosas que "
          "deciden cada imagen.", width=70, size=19)
video.hold(render(fig), 12)

fig = figure()
title(fig, "Cómo ordena cada red las fotos",
      "Cada punto es una foto, situada según sus números (simplificado a 2 dimensiones). Color = forma.")
names = ["cubo", "cilindro", "esfera", "cápsula"]
for i, (z, name) in enumerate(((z_a, NAME_A), (z_b, NAME_B))):
    ax = fig.add_axes([0.06 + i * 0.47, 0.22, 0.4, 0.55])
    points = pca_2d(z)
    for s in range(4):
        mask = shapes == s
        ax.scatter(points[mask, 0], points[mask, 1], s=6, alpha=0.6, label=names[s])
    ax.set_title(name, fontsize=17)
    ax.set_xticks([])
    ax.set_yticks([])
    if i == 1:
        ax.legend(markerscale=3, fontsize=12, loc="upper right")
fig.text(0.06, 0.12, "La red A junta las fotos en 4 montones, uno por forma: solo le importa la forma.", fontsize=16, color=BLUE)
fig.text(0.06, 0.06, "La red B las reparte por todas partes: intenta distinguir cada foto de las demás.", fontsize=16, color=GREEN)
video.hold(render(fig), 12)

fig = figure()
title(fig, "La red A sabe más de lo que parece",
      "¿Se puede adivinar cada una de las 6 cosas a partir de los 512 números?")
ax = fig.add_axes([0.07, 0.2, 0.6, 0.5])
order = list(FACTORS)
for i, (model, color, name) in enumerate((("supervised_shape_n50000", BLUE, "Red A"), ("simclr_n50000", GREEN, "Red B"))):
    rows_model = probes[probes["model"] == model].set_index("factor").loc[order]
    ax.bar(np.arange(6) + (i - 0.5) * 0.38, rows_model["accuracy"] * 100, 0.38, color=color, label=name)
chance = probes.drop_duplicates("factor").set_index("factor").loc[order, "chance"] * 100
ax.scatter(range(6), chance, marker="_", s=500, color="black", label="adivinando al azar")
ax.set_xticks(range(6), [FACTORS[f] for f in order], rotation=25, ha="right", fontsize=13)
ax.set_ylabel("acierto (%)")
ax.set_ylim(0, 105)
ax.legend(fontsize=12, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
paragraph(fig, 0.71, 0.74, "A la red A solo le pedimos la forma.\n\nAun así, el color de la pared se adivina al 95 % "
          "y la orientación al 79 %.\n\nEsa información está \"escondida\": en direcciones donde los números casi no varían.\n\n"
          "La red B olvida la orientación, porque al entrenarla volteábamos las fotos.", width=27, size=15)
video.hold(render(fig), 15)

fig = figure()
title(fig, "Lo escondido sí lo usa el dibujante",
      "Quitamos números y vemos cuánto empeora el dibujo. ¿Cuáles conviene conservar?")
for i, (model, name, color) in enumerate((("supervised_shape_n50000", NAME_A, BLUE), ("simclr_n50000", NAME_B, GREEN))):
    ax = fig.add_axes([0.07 + i * 0.47, 0.25, 0.4, 0.5])
    table = curves[model]
    for method, label, style in (("walk", "las que usa el dibujante", "-"), ("pca", "las que más varían", "--")):
        rows_m = table[table["method"] == method]
        ax.plot(rows_m["dim"], rows_m["mse"], style, marker="o", color=color, label=label)
    ax.axhline(table["mse"].min(), color=GRAY, linewidth=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 8, 32, 128, 512], ["2", "8", "32", "128", "512"])
    ax.set_xlabel("números que se conservan (de 512)")
    ax.set_ylabel("error del dibujo")
    ax.set_title(name, fontsize=16)
    ax.legend(fontsize=11)
paragraph(fig, 0.07, 0.13, "Red A: conservando los 16 números que usa el dibujante, el dibujo apenas empeora; "
          "conservando los 16 que más varían, sí. Red B: da casi igual, su información está a la vista.", width=100, size=15)
video.hold(render(fig), 14)

fig = figure()
title(fig, "El paseo por el mundo de la red",
      "Movemos los 512 números poco a poco y miramos cómo cambia el dibujo (red A).")
paragraph(fig, 0.06, 0.74, "El paseo original se quedaba atascado: la corrección que lo mantenía cerca de las fotos reales "
          "deshacía cada paso. Lo arreglamos para que solo corrija lo que se sale del \"suelo\" de las fotos reales.\n\n"
          "A continuación, los tres paseos a la vez, paso a paso.", width=80, size=18)
video.hold(render(fig), 9)

steps = len(next(iter(walks.values())))
for step in list(range(steps)) + [steps - 1] * 15:
    fig = figure()
    title(fig, f"El paseo, paso {step} de {steps - 1}")
    for i, (label, frames) in enumerate(walks.items()):
        ax = fig.add_axes([0.05 + i * 0.32, 0.18, 0.27, 0.48])
        show_image(ax, frames[step])
        fig.text(0.185 + i * 0.32, 0.78, label, fontsize=16, ha="center", va="top",
                 color=["#555555", BLUE, "#c0392b"][i])
    video.hold(render(fig), 0.3)

fig = figure()
title(fig, "Lo que nos dice el paseo")
paragraph(fig, 0.06, 0.8, "El paseo corregido recorre escenas que parecen reales: cambia sobre todo el color de la pared y el objeto.\n\n"
          "Sin corrección, el dibujo se rompe: hemos salido de la zona donde hay fotos reales.\n\n"
          "Descubrimiento importante: la parte buena del resultado principal no necesita pasear. "
          "Basta con mirar qué cambia el dibujante en las fotos reales. El paseo sirve para explorar y para medir cuánto se "
          "curva el mundo de la red.", width=80, size=18)
video.hold(render(fig), 14)

fig = figure()
title(fig, "¿Ven el mundo igual las dos redes?",
      "Para cada foto buscamos sus 10 fotos más parecidas según cada red y contamos cuántas coinciden.")
ax = fig.add_axes([0.08, 0.2, 0.5, 0.55])
labels = ["Red A\nvs mundo real", "Red B\nvs mundo real", "Red A\nvs red B", "al azar"]
values = [13.2, 13.3, 4.7, 0.5]
ax.bar(labels, values, color=[BLUE, GREEN, "#9467bd", GRAY])
for i, v in enumerate(values):
    ax.text(i, v + 0.3, f"{v:.1f} %".replace(".", ","), ha="center", fontsize=15)
ax.set_ylabel("vecinos en común (%)")
ax.set_ylim(0, 16)
paragraph(fig, 0.63, 0.74, "Las dos redes se parecen al mundo real exactamente igual.\n\n"
          "Pero entre ellas se parecen bastante menos.\n\n"
          "No son la misma visión del mundo: son dos sombras distintas de la misma realidad.", width=30, size=17)
video.hold(render(fig), 13)

fig = figure()
title(fig, "Conclusiones del día")
paragraph(fig, 0.06, 0.82,
          "1. Las dos redes aprenden casi lo mismo del mundo (qué hay en la foto), también cosas que no se les pidieron.\n\n"
          "2. Pero lo ordenan de forma muy distinta: la red A en 4 montones, con lo demás escondido; la red B, todo repartido.\n\n"
          "3. Cada forma de entrenar deja huella: la red B olvida la orientación porque volteábamos las fotos.\n\n"
          "4. Las medidas habituales para comparar redes no ven la información escondida. Nuestras herramientas sí.",
          width=85, size=18)
video.hold(render(fig), 16)

fig = figure()
title(fig, "Lo siguiente")
paragraph(fig, 0.06, 0.8,
          "· Entrenar redes que aprendan otras cosas (el color de la pared, la orientación...) para ver si siempre esconden lo que no se les pide.\n\n"
          "· Una forma de comparar redes que tenga en cuenta lo escondido.\n\n"
          "· Una tercera red que memoriza etiquetas al azar.\n\n"
          "· Repetir todo con otras semillas para asegurarnos de que no es casualidad.",
          width=85, size=18)
video.hold(render(fig), 11)

video.close()
print(f"{OUTPUT}: {video.seconds:.0f} s")
