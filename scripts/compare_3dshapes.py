"""Compare the models of a walk configuration with each other.

- Representation, no decoder involved: linear CKA, mutual nearest neighbours
  (the alignment measure of the Platonic representation hypothesis) and how
  much of one embedding a rotation or an affine map of the other explains.
- Geometry, through the decoders: Jacobians and tangent directions at the same
  images, and the main directions found by each model's walk.
- Factors: where each model keeps each factor of 3D Shapes, and which factors
  a linear classifier can read from each embedding.
- The world: the same similarity measures between each model and the true
  factors of the images, which in 3D Shapes are known exactly.

Needs the results of walk_3dshapes.py, prune_3dshapes.py and factors_3dshapes.py
for every model. Results go to <output_root>/comparisons/<walk_name>/.

    python scripts/compare_3dshapes.py --config configs/config_3dshapes_prune.yaml
"""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from demiurgo.analysis.compare import (
    compare_jacobians,
    fit_alignment,
    principal_angles,
    random_rotation,
)
from demiurgo.analysis.experiment import (
    load_config,
    parse_args,
    pick_device,
    selected_models,
    walk_dir,
)
from demiurgo.analysis.loading import embed, load_pair
from demiurgo.analysis.plots import (
    plot_model_dimensions,
    plot_model_factors,
    plot_probes,
    plot_similarity_matrices,
)
from demiurgo.data.shapes3d import FACTOR_COLUMNS, factor_codes, load_images_uint8


N_FIT = 5000  # train images used to fit the alignments
N_TEST = 2000  # validation images where everything is measured
N_JACOBIAN = 100  # validation images where the Jacobians are compared
NEIGHBORS = 10
K = 10
WALK_DIRECTIONS = 8
PCA_DIRECTIONS = 3
# Name of the true factors of each image, compared like one more model.
WORLD = "mundo"


def linear_cka(a: torch.Tensor, b: torch.Tensor) -> float:
    """Linear centered kernel alignment between two sets of embeddings."""
    a = a.double() - a.double().mean(dim=0)
    b = b.double() - b.double().mean(dim=0)
    cross = (b.T @ a).square().sum()
    return float(cross / ((a.T @ a).norm() * (b.T @ b).norm()))


def mutual_neighbors(a: torch.Tensor, b: torch.Tensor, k: int) -> float:
    """Average share of the k nearest neighbours that both embeddings agree on."""

    def neighbors(points):
        distances = torch.cdist(points, points)
        distances.fill_diagonal_(float("inf"))
        return distances.topk(k, largest=False).indices

    first, second = neighbors(a), neighbors(b)
    shared = (first[:, :, None] == second[:, None, :]).any(dim=2).float().sum(dim=1)
    return float(shared.mean() / k)


def explained(alignment, z_a: torch.Tensor, z_b: torch.Tensor) -> float:
    """R^2 of predicting z_b from z_a with the alignment."""
    residual = (alignment(z_a) - z_b).square().sum()
    return float(1 - residual / (z_b - z_b.mean(dim=0)).square().sum())


def subspace_angle(first, second, alignment) -> float:
    """Mean principal angle between span(R first) and span(second)."""
    mapped = alignment.R.to(first) @ first
    return float(principal_angles(mapped[None], second[None]).mean())


def load_images(split_path, h5_path, seed):
    with np.load(split_path) as split:
        rng = np.random.default_rng(seed)
        fit = np.sort(rng.choice(split["train"], N_FIT, replace=False))
        test = np.sort(rng.choice(split["val"], N_TEST, replace=False))
    return fit, test


def world_features(codes: np.ndarray, sizes: np.ndarray) -> torch.Tensor:
    """The true state of each image as a vector, the "reality" of 3D Shapes.

    Hues go on a circle, scale and orientation on [0, 1], shape one-hot. Every
    factor is scaled to the same spread, so none dominates the distances.
    """
    parts = []
    for column, factor in enumerate(FACTOR_COLUMNS):
        value = codes[:, column]
        if factor.endswith("hue"):
            angle = 2 * np.pi * value / sizes[column]
            part = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        elif factor == "shape":
            part = np.eye(sizes[column])[value]
        else:
            part = (value / (sizes[column] - 1))[:, None]
        spread = np.sqrt(np.square(part - part.mean(axis=0)).sum(axis=1).mean())
        parts.append(part / spread)
    return torch.from_numpy(np.concatenate(parts, axis=1)).float()


def probe_accuracy(fit_z, fit_labels, test_z, test_labels) -> float:
    """Accuracy of a linear classifier that reads one factor from the embedding."""
    scaler = StandardScaler().fit(fit_z)
    model = LogisticRegression(max_iter=2000).fit(scaler.transform(fit_z), fit_labels)
    return float(model.score(scaler.transform(test_z), test_labels))


def model_summary(name, folder, prune_name):
    walk = json.loads((folder / "summary.json").read_text())
    prune = json.loads((folder / prune_name / "summary.json").read_text())
    return {
        "model": name,
        "regime": walk["regime"],
        "twonn": walk["twonn"],
        "walk_dims_95": walk["walk_dimension"]["0.95"],
        "pca_dims_95": walk["pca_dimension"]["0.95"],
        "reconstruction_mse": prune["full_reconstruction_mse"],
        **{f"prune_{method}": dims for method, dims in
           prune["smallest_dimension_within_tolerance"].items()},
    }


def representation_row(a, b, test, alignments=None):
    shuffled = test[b][torch.randperm(len(test[b]), generator=torch.Generator().manual_seed(0))]
    row = {
        "model_a": a,
        "model_b": b,
        "cka": linear_cka(test[a], test[b]),
        "mutual_neighbors": mutual_neighbors(test[a], test[b], NEIGHBORS),
        # The same with the images of B shuffled: what chance gives.
        "mutual_neighbors_shuffled": mutual_neighbors(test[a], shuffled, NEIGHBORS),
    }
    for kind, alignment in (alignments or {}).items():
        row[f"r2_{kind}"] = explained(alignment, test[a], test[b])
    return row


def main() -> None:
    args = parse_args("configs/config_3dshapes_prune.yaml")
    config = load_config(args.config)
    walk_setup = load_config(config["walk_config"])
    models = selected_models(walk_setup, args.model)
    if len(models) < 2:
        raise ValueError("Comparing needs at least two models")
    device = pick_device(walk_setup["device"])
    output_dir = Path(walk_setup["output_root"]) / "comparisons" / walk_setup["walk_name"]
    output_dir.mkdir(parents=True, exist_ok=True)
    h5_path = walk_setup["data"]["h5_path"]

    pairs = {name: load_pair(checkpoint, device) for name, checkpoint in models.items()}
    split_paths = {pair.split_path for pair in pairs.values()}
    if len(split_paths) > 1:
        raise ValueError(f"The models use different splits: {split_paths}")
    fit_indices, test_indices = load_images(split_paths.pop(), h5_path, walk_setup["seed"] + 2)
    fit_images = load_images_uint8(h5_path, indices=fit_indices)
    test_images = load_images_uint8(h5_path, indices=test_indices)
    fit = {name: embed(pair, fit_images) for name, pair in pairs.items()}
    test = {name: embed(pair, test_images) for name, pair in pairs.items()}
    codes, sizes = factor_codes(h5_path)
    test[WORLD] = world_features(codes[test_indices], sizes)

    # What each model represents of each factor.
    probes = []
    for name in models:
        for column, factor in enumerate(FACTOR_COLUMNS):
            probes.append({
                "model": name,
                "factor": factor,
                "accuracy": probe_accuracy(
                    fit[name].numpy(), codes[fit_indices, column],
                    test[name].numpy(), codes[test_indices, column],
                ),
                "chance": 1 / sizes[column],
            })
            print(f"probe {name} {factor}: {probes[-1]['accuracy']:.3f}", flush=True)

    folders = {name: walk_dir(walk_setup, name) for name in models}
    saved = {
        name: np.load(folder / config["name"] / "bases.npz")
        for name, folder in folders.items()
        if (folder / config["name"] / "bases.npz").is_file()
    }

    representation = [representation_row(name, WORLD, test) for name in models]
    jacobians, subspaces = [], []
    for a, b in itertools.combinations(models, 2):
        print(f"== {a} vs {b}", flush=True)
        alignments = {
            "rotation": fit_alignment(fit[a], fit[b], kind="rotation"),
            "affine": fit_alignment(fit[a], fit[b], kind="affine", ridge=1e-2),
            "random_rotation": random_rotation(fit[a], fit[b], seed=walk_setup["seed"]),
        }
        representation.append(representation_row(a, b, test, alignments))

        for kind, alignment in alignments.items():
            result = compare_jacobians(
                pairs[a], pairs[b], alignment,
                test[a][:N_JACOBIAN], test[b][:N_JACOBIAN], k=K,
            )
            jacobians.append({
                "model_a": a,
                "model_b": b,
                "alignment": kind,
                "relative_error": float(result["relative_error"].median()),
                "tangent_error": float(result["tangent_error"].median()),
                "image_angle": float(result["image_angles"].mean()),
                "latent_angle": float(result["latent_angles"].mean()),
                "max_svd_residual": float(max(result["residual_a"].max(), result["residual_b"].max())),
            })
            if a in saved and b in saved:
                subspaces.append({
                    "model_a": a,
                    "model_b": b,
                    "alignment": kind,
                    "walk_angle": subspace_angle(
                        torch.from_numpy(saved[a]["walk"][:, :WALK_DIRECTIONS]),
                        torch.from_numpy(saved[b]["walk"][:, :WALK_DIRECTIONS]),
                        alignment,
                    ),
                    "pca_angle": subspace_angle(
                        torch.from_numpy(saved[a]["pca"][:, :PCA_DIRECTIONS]),
                        torch.from_numpy(saved[b]["pca"][:, :PCA_DIRECTIONS]),
                        alignment,
                    ),
                })

    tables = {
        "probes": pd.DataFrame(probes),
        "representation": pd.DataFrame(representation),
        "jacobians": pd.DataFrame(jacobians),
        "subspaces": pd.DataFrame(subspaces),
        "models": pd.DataFrame([
            model_summary(name, folder, config["name"])
            for name, folder in folders.items() if name in saved
        ]),
    }
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)

    figures = output_dir / "figures"
    plot_similarity_matrices(tables["representation"], [*models, WORLD], figures / "representation.png")
    plot_probes(tables["probes"], figures / "probes.png")
    if saved:
        plot_model_dimensions(
            {name: (saved[name]["tangent_values"], saved[name]["pca_values"]) for name in saved},
            figures / "dimensions.png",
        )
    factors = {
        name: pd.read_csv(folder / config["name"] / "factors" / "factor_subspaces.csv")
        for name, folder in folders.items()
        if (folder / config["name"] / "factors" / "factor_subspaces.csv").is_file()
    }
    if factors:
        plot_model_factors(factors, figures / "factors.png")

    for name, table in tables.items():
        print(f"== {name}\n{table.round(3).to_string(index=False)}", flush=True)


if __name__ == "__main__":
    main()
