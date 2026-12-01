"""Which latent directions encode each factor of 3D Shapes.

Takes real images, changes a single factor by one step (for example the wall
colour) and looks at the change dz of the embedding. Two shares are measured
for the first m directions of the walk and of PCA:

- embedding: the share of ||dz||^2 that lies along them.
- image: the share of ||J dz||^2, the change the decoder makes in the image,
  that comes from them. J is the decoder Jacobian at the first image.

Run scripts/prune_3dshapes.py first with the same configuration: this script
reads the directions it saved.

    python scripts/factors_3dshapes.py --config configs/config_3dshapes_prune.yaml
"""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from demiurgo.analysis.experiment import (
    load_config,
    parse_args,
    pick_device,
    selected_models,
    walk_dir,
)
from demiurgo.analysis.jacobian import jacobian_product
from demiurgo.analysis.loading import embed, load_pair
from demiurgo.analysis.plots import plot_factor_directions, plot_factor_subspaces
from demiurgo.data.shapes3d import FACTOR_COLUMNS, load_images_uint8


SUBSPACE_SIZES = [1, 2, 3, 4, 6, 8, 16, 32, 64]
SHOWN_DIRECTIONS = 12
N_PAIRS = 1000


def factor_pairs(h5_path, n_pairs, seed):
    """For each factor, image pairs that differ only in one step of it.

    The images are stored in grid order, so the index of an image is its factor
    values in mixed radix and the next value of a factor is a fixed jump away.
    """
    with h5py.File(h5_path, "r") as file:
        labels = file["labels"][:]
    codes = np.stack(
        [np.unique(labels[:, i], return_inverse=True)[1] for i in range(len(FACTOR_COLUMNS))],
        axis=1,
    )
    sizes = codes.max(axis=0) + 1
    if not np.array_equal(np.ravel_multi_index(codes.T, sizes), np.arange(len(codes))):
        raise ValueError("The HDF5 images are not stored in factor grid order")

    rng = np.random.default_rng(seed)
    pairs = {}
    for column, factor in enumerate(FACTOR_COLUMNS):
        jump = int(np.prod(sizes[column + 1 :]))
        candidates = np.flatnonzero(codes[:, column] < sizes[column] - 1)
        first = rng.choice(candidates, n_pairs, replace=False)
        pairs[factor] = (first, first + jump)
    return pairs


@torch.no_grad()
def image_changes(pair, z, directions, batch_size=128):
    """||J(z) d||^2 for each row of z and of directions."""
    changes = []
    for z_batch, d_batch in zip(z.split(batch_size), directions.split(batch_size)):
        z_batch, d_batch = z_batch.to(pair.device), d_batch.to(pair.device)
        product = jacobian_product(pair.decode, z_batch, d_batch[..., None])
        changes.append(product.square().sum(dim=(1, 2)).cpu())
    return torch.cat(changes)


def measure_factor(pair, before, after, bases):
    """Embedding and image shares of one factor's change, for every basis."""
    change = after - before
    embedding_total = change.square().sum(dim=1).mean()
    image_total = image_changes(pair, before, change).mean()
    row = {
        "embedding_change": float(embedding_total.sqrt()),
        "image_change": float(image_total.sqrt()),
    }
    shares = []
    for method, basis in bases.items():
        coordinates = change @ basis
        for size in SUBSPACE_SIZES:
            kept = basis[:, :size]
            row[f"embedding_{method}_{size}"] = float(
                coordinates[:, :size].square().sum(dim=1).mean() / embedding_total
            )
            row[f"image_{method}_{size}"] = float(
                image_changes(pair, before, coordinates[:, :size] @ kept.T).mean() / image_total
            )
        # One direction at a time. Cross terms are left out, so the shares of
        # several directions only add up approximately.
        directions = [
            image_changes(pair, before, coordinates[:, i : i + 1] * basis[:, i]).mean() / image_total
            for i in range(SHOWN_DIRECTIONS)
        ]
        shares.append({"method": method, **{f"dir_{i + 1}": float(v) for i, v in enumerate(directions)}})
    return row, shares


def factors_model(config: dict, walk_setup: dict, name: str, checkpoint: str) -> None:
    """Factor analysis of one model of the walk configuration."""
    data = walk_setup["data"]
    prune_dir = walk_dir(walk_setup, name) / config["name"]
    pair = load_pair(checkpoint, pick_device(walk_setup["device"]))
    print(f"== {name}: {pair.regime} encoder", flush=True)
    bases_path = prune_dir / "bases.npz"
    if not bases_path.is_file():
        raise FileNotFoundError(f"Run scripts/prune_3dshapes.py first: {bases_path} is missing")
    saved = np.load(bases_path)
    bases = {name: torch.from_numpy(saved[name]) for name in ("walk", "pca")}
    reference_variance = saved["pca_values"].sum()

    pairs = factor_pairs(data["h5_path"], N_PAIRS, walk_setup["seed"])
    wanted = np.concatenate([index for both in pairs.values() for index in both])
    ordered, positions = np.unique(wanted, return_inverse=True)
    images = load_images_uint8(data["h5_path"], data["max_available_ram_fraction"], indices=ordered)
    embeddings = embed(pair, images)[positions]

    rows, shares = [], []
    for number, factor in enumerate(FACTOR_COLUMNS):
        start = 2 * number * N_PAIRS
        before = embeddings[start : start + N_PAIRS]
        after = embeddings[start + N_PAIRS : start + 2 * N_PAIRS]
        row, factor_shares = measure_factor(pair, before, after, bases)
        rows.append({"factor": factor, **row})
        shares += [{"factor": factor, **share} for share in factor_shares]
        print(f"{factor}: done", flush=True)

    output_dir = prune_dir / "factors"
    output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    shares = pd.DataFrame(shares)
    table.to_csv(output_dir / "factor_subspaces.csv", index=False)
    shares.to_csv(output_dir / "factor_directions.csv", index=False)
    plot_factor_subspaces(table, SUBSPACE_SIZES, output_dir / "factor_subspaces.png")
    plot_factor_directions(shares, output_dir / "factor_directions.png")

    # Share of the variance of real embeddings along the first directions. The
    # covariance is rebuilt from the saved PCA: C = P diag(values) P^T.
    covariance = (saved["pca"] * saved["pca_values"]) @ saved["pca"].T
    data_variance = {}
    for method in ("walk", "pca"):
        along = np.einsum("ij,ik,kj->j", saved[method], covariance, saved[method])
        data_variance[method] = {
            str(size): round(float(along[:size].sum() / reference_variance), 4)
            for size in (3, 8)
        }

    summary = {
        "pairs_per_factor": N_PAIRS,
        "image_share_walk_8": dict(zip(table["factor"], table["image_walk_8"].round(3))),
        "image_share_pca_3": dict(zip(table["factor"], table["image_pca_3"].round(3))),
        "embedding_share_walk_8": dict(zip(table["factor"], table["embedding_walk_8"].round(3))),
        "embedding_share_pca_3": dict(zip(table["factor"], table["embedding_pca_3"].round(3))),
        "data_variance": data_variance,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    args = parse_args("configs/config_3dshapes_prune.yaml")
    config = load_config(args.config)
    walk_setup = load_config(config["walk_config"])
    for name, checkpoint in selected_models(walk_setup, args.model).items():
        factors_model(config, walk_setup, name, checkpoint)


if __name__ == "__main__":
    main()
