"""Figures saved by the manifold-walk and pruning scripts."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


def _save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _shown_steps(n_steps: int, frames: int) -> np.ndarray:
    return np.unique(np.linspace(0, n_steps - 1, frames).round().astype(int))


def save_strips(rows: dict, output_dir: Path, count: int, frames: int) -> None:
    """One figure per starting point, with one row of images per walk.

    ``rows`` maps a label to uint8 images (step, point, channel, height, width).
    """
    first = next(iter(rows.values()))
    steps = _shown_steps(len(first), frames)
    for point in range(min(count, first.shape[1])):
        figure, axes = plt.subplots(
            len(rows),
            len(steps),
            figsize=(1.5 * len(steps), 1.7 * len(rows)),
            squeeze=False,
        )
        for axis_row, (label, images) in zip(axes, rows.items()):
            for axis, step in zip(axis_row, steps):
                axis.imshow(images[step, point].transpose(1, 2, 0))
                axis.set_xticks([])
                axis.set_yticks([])
            if len(rows) > 1:
                axis_row[0].set_ylabel(label)
        for axis, step in zip(axes[0], steps):
            axis.set_title(f"paso {step}", fontsize=8)
        _save(figure, output_dir / f"point_{point:04d}.png")


def plot_step_metrics(tables: dict, names: list, path: Path) -> None:
    """Median and quartiles of each metric along the walk.

    ``tables`` maps a label to a steps table; several labels share each panel.
    """
    columns = (len(names) + 1) // 2
    figure, axes = plt.subplots(2, columns, figsize=(4 * columns, 6.5), squeeze=False)
    for axis, name in zip(axes.flat, names):
        for label, table in tables.items():
            quartiles = table.groupby("step")[name].quantile([0.25, 0.5, 0.75]).unstack()
            axis.plot(quartiles.index, quartiles[0.5], label=label)
            axis.fill_between(quartiles.index, quartiles[0.25], quartiles[0.75], alpha=0.25)
        axis.set(title=name, xlabel="paso")
    for axis in axes.flat[len(names) :]:
        axis.axis("off")
    if len(tables) > 1:
        axes.flat[0].legend()
    _save(figure, path)


def plot_local_spectrum(
    singular_values: np.ndarray, dimensions: pd.DataFrame, twonn: float, path: Path
) -> None:
    """Local spectrum at the starting points and the local dimensions."""
    relative = singular_values / singular_values[:, :1]
    index = np.arange(1, relative.shape[1] + 1)
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    left.plot(index, np.median(relative, axis=0), marker="o")
    left.fill_between(index, *np.quantile(relative, [0.1, 0.9], axis=0), alpha=0.3)
    left.set(
        xlabel="i", ylabel="σi / σ1", yscale="log",
        title="Espectro local (mediana, percentiles 10-90)",
    )
    columns = [name for name in dimensions if name.startswith("dim_")]
    right.boxplot(dimensions[columns], tick_labels=columns)
    right.axhline(twonn, color="C3", linestyle="--", label=f"TwoNN ({twonn:.1f})")
    right.set(ylabel="dimensión", title="Dimensión local en el punto de partida")
    right.tick_params(axis="x", labelrotation=30)
    right.legend()
    _save(figure, path)


def plot_energy(spectra: dict, path: Path, twonn: float | None = None, marks=None) -> None:
    """Cumulative share of each spectrum against the number of directions kept.

    ``marks`` maps a label to a number of directions drawn as a vertical line.
    """
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    for label, values in spectra.items():
        values = np.asarray(values, dtype=float)
        cumulative = np.cumsum(values) / values.sum()
        axis.plot(np.arange(1, len(values) + 1), cumulative, label=label)
    for level in (0.9, 0.95, 0.99):
        axis.axhline(level, color="gray", linewidth=0.5, linestyle=":")
    if twonn is not None:
        axis.axvline(twonn, color="C3", linestyle="--", label=f"TwoNN ({twonn:.1f})")
    for number, (label, dims) in enumerate((marks or {}).items()):
        axis.axvline(dims, color=f"C{number + 4}", linestyle="-.", label=f"{label} ({dims})")
    axis.set(
        xscale="log", ylim=(0, 1.01),
        xlabel="número de direcciones", ylabel="fracción acumulada",
        title="Cuántas direcciones del espacio latente se usan",
    )
    axis.legend()
    _save(figure, path)


def plot_prune_curves(curves: pd.DataFrame, threshold: float, path: Path) -> None:
    """Reconstruction, agreement and TwoNN against the pruned size."""
    panels = [
        ("mse", "Error de reconstrucción (MSE)"),
        ("agreement", "Acuerdo con el clasificador sin podar"),
        ("twonn", "TwoNN del embedding podado"),
    ]
    panels = [(c, t) for c, t in panels if c in curves and curves[c].notna().any()]
    figure, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.2), squeeze=False)
    for axis, (column, title) in zip(axes[0], panels):
        for method, rows in curves.groupby("method", sort=False):
            axis.plot(rows["dim"], rows[column], marker="o", label=method)
        axis.set_xscale("log", base=2)
        axis.set(title=title, xlabel="dimensiones que se conservan")
    axes[0, 0].axhline(threshold, color="gray", linestyle="--", label="umbral")
    axes[0, 0].set_yscale("log")
    axes[0, 0].legend()
    _save(figure, path)


def plot_channel_scores(scores: dict, path: Path) -> None:
    """Channel scores sorted from most to least important."""
    figure, axis = plt.subplots(figsize=(7, 4))
    for label, values in scores.items():
        values = np.sort(np.asarray(values, dtype=float))[::-1]
        axis.plot(np.arange(1, len(values) + 1), np.maximum(values / values.max(), 1e-12), label=label)
    axis.set(
        yscale="log", xlabel="canal (ordenado)", ylabel="puntuación / máxima",
        title="Importancia de los canales de avgpool",
    )
    axis.legend()
    _save(figure, path)


def plot_factor_subspaces(table: pd.DataFrame, sizes: list, path: Path) -> None:
    """Share of each factor's change that falls inside the first m directions.

    Top row: change of the embedding. Bottom row: change of the image.
    """
    methods = [("walk", "direcciones del paseo"), ("pca", "direcciones de PCA")]
    kinds = [("embedding", "el embedding"), ("image", "la imagen")]
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for axis_row, (kind, kind_name) in zip(axes, kinds):
        for axis, (method, method_name) in zip(axis_row, methods):
            for _, row in table.iterrows():
                values = [row[f"{kind}_{method}_{size}"] for size in sizes]
                axis.plot(sizes, values, marker="o", label=row["factor"])
            axis.set_xscale("log", base=2)
            axis.set(
                title=f"Cambio en {kind_name}, {method_name}",
                xlabel="direcciones que se conservan",
                ylim=(0, 1.02),
            )
        axis_row[0].set_ylabel("fracción del cambio del factor")
    axes[0, 1].legend()
    _save(figure, path)


def plot_factor_directions(shares: pd.DataFrame, path: Path) -> None:
    """Heat map: share of each factor's image change made by each direction."""
    methods = [("walk", "Direcciones del paseo"), ("pca", "Direcciones de PCA")]
    columns = [name for name in shares if name.startswith("dir_")]
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for axis, (method, title) in zip(axes, methods):
        rows = shares[shares["method"] == method]
        image = axis.imshow(rows[columns].to_numpy(), vmin=0, vmax=1, cmap="viridis")
        axis.set_xticks(range(len(columns)), range(1, len(columns) + 1))
        axis.set_yticks(range(len(rows)), rows["factor"])
        axis.set(title=title, xlabel="dirección")
    figure.colorbar(image, ax=axes, label="fracción del cambio del factor")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_similarity_matrices(representation: pd.DataFrame, models: list, path: Path) -> None:
    """Model-by-model matrices of CKA, mutual neighbours and affine R^2."""
    panels = [
        ("cka", "CKA lineal"),
        ("mutual_neighbors", "Vecinos mutuos (k=10)"),
        ("r2_affine", "R² del mapa afín"),
    ]
    index = {name: i for i, name in enumerate(models)}
    figure, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6))
    for axis, (column, title) in zip(axes, panels):
        matrix = np.eye(len(models))
        for _, row in representation.iterrows():
            i, j = index[row["model_a"]], index[row["model_b"]]
            matrix[i, j] = matrix[j, i] = row[column]
        axis.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
        for i in range(len(models)):
            for j in range(len(models)):
                color = "black" if matrix[i, j] > 0.6 else "white"
                axis.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color=color)
        axis.set_xticks(range(len(models)), models, rotation=35, ha="right")
        axis.set_yticks(range(len(models)), models)
        axis.set_title(title)
    _save(figure, path)


def plot_model_dimensions(spectra: dict, path: Path) -> None:
    """Cumulative share of the walk (solid) and PCA (dashed) spectra per model."""
    figure, axis = plt.subplots(figsize=(8, 4.8))
    for number, (name, (walk_values, pca_values)) in enumerate(spectra.items()):
        color = f"C{number}"
        for values, style in ((walk_values, "-"), (pca_values, "--")):
            values = np.asarray(values, dtype=float)
            cumulative = np.cumsum(values) / values.sum()
            label = name if style == "-" else None
            axis.plot(np.arange(1, len(values) + 1), cumulative, style, color=color, label=label)
    axis.axhline(0.95, color="gray", linewidth=0.5, linestyle=":")
    axis.set(
        xscale="log", ylim=(0, 1.01), xlabel="número de direcciones",
        ylabel="fracción acumulada",
        title="Direcciones del paseo (continua) y de PCA (discontinua)",
    )
    axis.legend(fontsize=8)
    _save(figure, path)


def plot_model_factors(factors: dict, path: Path) -> None:
    """For each factor and model: how visible and how used each factor is.

    Left: share of the factor's embedding change in the 3 main PCA directions
    (how visible it is in the variance). Right: share of its image change made
    by the 8 main walk directions (how much the decoder relies on them).
    """
    panels = [
        ("embedding_pca_3", "Cambio del embedding en 3 direcciones de PCA"),
        ("image_walk_8", "Cambio de la imagen por 8 direcciones del paseo"),
    ]
    names = list(factors)
    factor_names = next(iter(factors.values()))["factor"].tolist()
    width = 0.8 / len(names)
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for axis, (column, title) in zip(axes, panels):
        for number, name in enumerate(names):
            values = factors[name].set_index("factor").loc[factor_names, column]
            positions = np.arange(len(factor_names)) + (number - (len(names) - 1) / 2) * width
            axis.bar(positions, values, width, label=name)
        axis.set_xticks(range(len(factor_names)), factor_names, rotation=30, ha="right")
        axis.set(title=title, ylim=(0, 1.1))
    axes[0].set_ylabel("fracción")
    axes[1].legend(fontsize=8)
    _save(figure, path)


def plot_path_strips(rows: dict, path: Path, frames: int) -> None:
    """One row per path: uint8 images (n, H, W, 3), shown at evenly spaced frames."""
    figure, axes = plt.subplots(
        len(rows), frames, figsize=(1.4 * frames, 1.5 * len(rows)), squeeze=False
    )
    for axis_row, (label, images) in zip(axes, rows.items()):
        shown = np.unique(np.linspace(0, len(images) - 1, frames).round().astype(int))
        for axis in axis_row:
            axis.axis("off")
        for axis, index in zip(axis_row, shown):
            axis.imshow(images[index])
        axis_row[0].axis("on")
        axis_row[0].set_xticks([])
        axis_row[0].set_yticks([])
        axis_row[0].set_ylabel(label, fontsize=8)
    _save(figure, path)


def plot_geodesic_summary(table: pd.DataFrame, path: Path) -> None:
    """Median of each measure per kind of path, for pairs of one factor and random pairs."""
    panels = [
        ("real_path_distance", "Distancia al camino real"),
        ("data_distance_mean", "Distancia media a los datos"),
        ("jump_ratio", "Salto máximo / medio de la imagen"),
        ("image_length", "Longitud en la imagen"),
        ("cycle_error_mean", "Error de ciclo medio"),
    ]
    kinds = list(dict.fromkeys(table["path"]))
    groups = [("factores", table[table["group"] != "random"]), ("al azar", table[table["group"] == "random"])]
    width = 0.8 / len(groups)
    figure, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.8))
    for axis, (column, title) in zip(axes, panels):
        for number, (label, rows) in enumerate(groups):
            medians = rows.groupby("path")[column].median().reindex(kinds)
            positions = np.arange(len(kinds)) + (number - (len(groups) - 1) / 2) * width
            axis.bar(positions, medians, width, label=label)
        axis.set_xticks(range(len(kinds)), kinds, rotation=35, ha="right")
        axis.set_title(title, fontsize=10)
    axes[0].legend()
    _save(figure, path)



def plot_probes(probes: pd.DataFrame, path: Path) -> None:
    """Accuracy of a linear classifier for each factor and model, with chance."""
    models = list(dict.fromkeys(probes["model"]))
    factors = list(dict.fromkeys(probes["factor"]))
    width = 0.8 / len(models)
    figure, axis = plt.subplots(figsize=(10, 4.2))
    for number, name in enumerate(models):
        rows = probes[probes["model"] == name].set_index("factor").loc[factors]
        positions = np.arange(len(factors)) + (number - (len(models) - 1) / 2) * width
        axis.bar(positions, rows["accuracy"], width, label=name)
    chance = probes.drop_duplicates("factor").set_index("factor").loc[factors, "chance"]
    axis.scatter(range(len(factors)), chance, color="black", marker="_", s=400, label="azar")
    axis.set_xticks(range(len(factors)), factors)
    axis.set(
        ylim=(0, 1.05), ylabel="acierto",
        title="¿Qué factores se pueden leer linealmente de cada embedding?",
    )
    axis.legend(fontsize=8)
    _save(figure, path)
