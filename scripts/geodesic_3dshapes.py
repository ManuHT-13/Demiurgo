"""Geodesics between real embeddings under the metric of the decoder.

For each model of the walk configuration, joins pairs of real images with
several kinds of path and compares them:

- "recta": the straight line between the two embeddings.
- "geodesica_<w>": paths that minimize the change of the decoded image, with
  density weight w. Weight 0 uses the decoder metric alone; larger weights
  also avoid regions without real embeddings (see demiurgo/analysis/geodesic.py).

Most pairs differ in a single factor of 3D Shapes by several steps, so the real
images in between are known. Their embeddings form the "real path", and every
path is measured by how close it stays to it.

Results go to <output_root>/<model>/geodesics/<name>/.

    python scripts/geodesic_3dshapes.py --config configs/config_3dshapes_geodesic.yaml
"""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from demiurgo.analysis.experiment import (
    claim_output_dir,
    load_config,
    load_embeddings,
    parse_args,
    pick_device,
    selected_models,
)
from demiurgo.analysis.geodesic import (
    GeodesicConfig,
    optimize_geodesic,
    path_metrics,
    straight_path,
)
from demiurgo.analysis.loading import embed, load_pair
from demiurgo.analysis.plots import plot_geodesic_summary, plot_path_strips
from demiurgo.analysis.walk import typical_neighbor_distance
from demiurgo.data.shapes3d import FACTOR_COLUMNS, load_images_uint8
from demiurgo.utils.seed import set_seed


def factor_lines(h5_path, steps_by_factor, count, seed):
    """For each factor, rows of image indices that change only that factor,
    one step at a time: (count, steps + 1).

    The images are stored in grid order, so the next value of a factor is a
    fixed jump away in the index.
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
    lines = {}
    for column, factor in enumerate(FACTOR_COLUMNS):
        steps = steps_by_factor.get(factor, 0)
        if steps < 1:
            continue
        jump = int(np.prod(sizes[column + 1 :]))
        candidates = np.flatnonzero(codes[:, column] + steps < sizes[column])
        first = rng.choice(candidates, count, replace=False)
        lines[factor] = first[:, None] + jump * np.arange(steps + 1)
    return lines


def to_frames(images: torch.Tensor) -> np.ndarray:
    """Decoded images (..., 3, H, W) in [0, 1] to uint8 (..., H, W, 3)."""
    return (images.clamp(0, 1) * 255).round().byte().movedim(-3, -1).cpu().numpy()


def geodesics_for_model(config, walk_setup, name, checkpoint):
    output_dir = Path(walk_setup["output_root"]) / name / "geodesics" / config["name"]
    settings = {key: value for key, value in config.items() if key != "walk_config"}
    claim_output_dir(output_dir, {"model": name, "decoder_checkpoint": checkpoint, **settings})

    set_seed(walk_setup["seed"])
    pair = load_pair(checkpoint, pick_device(walk_setup["device"]))
    print(f"== {name}: {pair.regime} encoder on {pair.device}", flush=True)
    data = walk_setup["data"]
    start_points, reference, _ = load_embeddings(
        pair, data, walk_setup["seed"], walk_setup["cache_dir"]
    )
    reference = reference.to(pair.device)
    scale = typical_neighbor_distance(reference)

    lines = factor_lines(
        data["h5_path"], config["factor_steps"], config["pairs_per_factor"], walk_setup["seed"]
    )
    wanted = np.concatenate([line.reshape(-1) for line in lines.values()])
    ordered, positions = np.unique(wanted, return_inverse=True)
    real_images = load_images_uint8(data["h5_path"], indices=ordered)
    real_embeddings = embed(pair, real_images)[positions]
    real_images = real_images.numpy()[positions]

    # Groups of pairs: one per factor, plus random pairs of validation images.
    groups = {}
    offset = 0
    for factor, line in lines.items():
        size = line.size
        groups[factor] = {
            "real": real_embeddings[offset : offset + size].reshape(*line.shape, -1),
            "real_images": real_images[offset : offset + size].reshape(*line.shape, 64, 64, 3),
        }
        offset += size
    random = start_points[: 2 * config["random_pairs"]].reshape(config["random_pairs"], 2, -1)
    groups["random"] = {"real": None, "ends": random}

    rows, histories = [], []
    for group, content in groups.items():
        real = content["real"]
        if real is not None:
            real = real.to(pair.device)
            start, end = real[:, 0], real[:, -1]
        else:
            start, end = (content["ends"][:, i].to(pair.device) for i in (0, 1))
        paths = {"recta": straight_path(start, end, config["path_points"])}
        for weight in config["density_weights"]:
            settings = GeodesicConfig(
                path_points=config["path_points"], density_weight=weight,
                **config["optimization"],
            )
            path, history = optimize_geodesic(pair.decode, start, end, reference, scale, settings)
            paths[f"geodesica_{weight:g}"] = path
            histories.append({"group": group, "weight": weight,
                              "relative_energy": history[:, -1].median().item()})
        print(f"{group}: done", flush=True)

        frames = {}
        if real is not None:
            frames["reales"] = content["real_images"][0]
        for kind, path in paths.items():
            metrics = path_metrics(pair, path, reference, scale, real)
            for number in range(len(path)):
                rows.append({"group": group, "pair": number, "path": kind,
                             **{key: float(value[number]) for key, value in metrics.items()}})
            with torch.no_grad():
                frames[kind] = to_frames(pair.decode(path[0]))
        plot_path_strips(frames, output_dir / "strips" / f"{group}.png", config["frames"])

    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "paths.csv", index=False)
    pd.DataFrame(histories).to_csv(output_dir / "energies.csv", index=False)
    factors = table[table["group"] != "random"]
    summary = {
        "model": name,
        "scale": scale,
        "median_by_path": table.groupby("path").median(numeric_only=True).drop(columns="pair").to_dict(),
        "median_by_path_factor_pairs": factors.groupby("path").median(numeric_only=True)
        .drop(columns="pair").to_dict(),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    plot_geodesic_summary(table, output_dir / "figures" / "summary.png")
    print(factors.groupby("path").median(numeric_only=True).drop(columns="pair").round(3).to_string(), flush=True)


def main() -> None:
    args = parse_args("configs/config_3dshapes_geodesic.yaml")
    config = load_config(args.config)
    walk_setup = load_config(config["walk_config"])
    for name, checkpoint in selected_models(walk_setup, args.model).items():
        geodesics_for_model(config, walk_setup, name, checkpoint)


if __name__ == "__main__":
    main()
