"""Steps shared by the manifold-walk scripts.

A walk configuration lists several models (name: decoder checkpoint). The
results of each model and walk variant go to their own folder:

    <output_root>/<model>/<walk_name>/
"""

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import lpips
import numpy as np
import pandas as pd
import torch
import yaml

from demiurgo.analysis.cache import cached
from demiurgo.analysis.loading import ModelPair, embed
from demiurgo.analysis.walk import WalkConfig, walk
from demiurgo.data.shapes3d import load_images_uint8


STEP_METRICS = (
    "step_norm",
    "mse",
    "lpips",
    "ppl_mse",
    "ppl_lpips",
    "jacobian_norm",
    "captured_energy",
    "sigma_change",
    "direction_cosine",
    "projection_shift",
    "step_ratio",
    "progress_ratio",
    "distance_from_start",
    "nearest_real_distance",
    "cycle_error",
    "negative_fraction",
    "residual",
)
# Results of a walk that add up all points and steps instead of keeping them.
SUMMED = ("tangent_gram", "tangent_count")


def load_config(path) -> dict:
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def pick_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def parse_args(default_config: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=default_config)
    parser.add_argument(
        "--model", action="append",
        help="only this model of the walk configuration (can be repeated)",
    )
    return parser.parse_args()


def selected_models(walk_setup: dict, names: list | None) -> dict:
    """The models to process: all those in the configuration, or ``names``."""
    models = walk_setup["models"]
    unknown = set(names or []) - set(models)
    if unknown:
        raise ValueError(f"Unknown models {sorted(unknown)}; choose from {sorted(models)}")
    return {name: models[name] for name in names or models}


def walk_dir(walk_setup: dict, model: str) -> Path:
    return Path(walk_setup["output_root"]) / model / walk_setup["walk_name"]


def claim_output_dir(output_dir: Path, settings: dict) -> None:
    """Save the settings of a run, refusing to mix them with another run's.

    If the folder already holds results made with other settings, the run
    stops: change the walk or prune name to keep both.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "settings.yaml"
    if path.is_file() and load_config(path) != settings:
        raise ValueError(
            f"{output_dir} holds results made with other settings. "
            "Use another walk_name (or prune name) to keep both."
        )
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(settings, file, sort_keys=False, allow_unicode=True)


def load_embeddings(pair: ModelPair, data: dict, seed: int, cache_dir):
    """Embed the starting points (validation) and the reference set (train)."""
    with np.load(pair.split_path) as split:
        train, val = split["train"], split["val"]
    rng = np.random.default_rng(seed)
    start_indices = rng.choice(val, size=data["n_points"], replace=False)
    reference_indices = rng.choice(train, size=data["reference_size"], replace=False)

    def compute():
        wanted = np.concatenate([start_indices, reference_indices])
        # The loader needs sorted indices; positions restores the wanted order.
        ordered, positions = np.unique(wanted, return_inverse=True)
        images = load_images_uint8(
            data["h5_path"], data["max_available_ram_fraction"], indices=ordered
        )
        embeddings = embed(pair, images)[positions]
        return {
            "start": embeddings[: len(start_indices)],
            "reference": embeddings[len(start_indices) :],
        }

    key = {
        "task": "embeddings",
        "checkpoints": list(pair.checkpoints),
        "start": start_indices,
        "reference": reference_indices,
    }
    result = cached(cache_dir, key, compute)
    return (
        torch.from_numpy(result["start"]),
        torch.from_numpy(result["reference"]),
        start_indices,
    )


def perceptual_distance(device):
    """LPIPS with AlexNet, for images in [0, 1]."""
    model = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    return lambda first, second: model(first, second, normalize=True)


def run_walks(
    pair: ModelPair,
    start: torch.Tensor,
    reference: torch.Tensor,
    config: WalkConfig,
    perceptual,
    batch_size: int,
    cache_dir,
    extra_key: dict | None = None,
) -> dict[str, np.ndarray]:
    """Walk from every starting point in batches, caching each batch.

    ``extra_key`` must describe anything else that changes the result, such
    as the directions kept by a pruned pair.
    """
    batches = start.split(batch_size)
    results = []
    for number, z0 in enumerate(batches, start=1):
        started_at = time.perf_counter()

        def compute():
            result = walk(pair, z0, config, reference, perceptual)
            # uint8 is enough for the saved images and takes four times less space.
            result["images"] = (result["images"] * 255).round().byte()
            return result

        key = {
            "task": "walk",
            "checkpoints": list(pair.checkpoints),
            "z0": z0,
            "reference": reference,
            "walk": asdict(config),
            "perceptual": perceptual is not None,
            "extra": extra_key or {},
        }
        results.append(cached(cache_dir, key, compute))
        print(
            f"Batch {number}/{len(batches)}: {time.perf_counter() - started_at:.1f}s",
            flush=True,
        )

    combined = {}
    for name in results[0]:
        parts = [result[name] for result in results]
        # Axis 0 is the step and axis 1 the starting point.
        combined[name] = sum(parts) if name in SUMMED else np.concatenate(parts, axis=1)
    return combined


def steps_table(walks: dict, start_indices: np.ndarray) -> pd.DataFrame:
    """One row per starting point and step."""
    n_steps, n_points = walks["mse"].shape
    table = {
        "point": np.tile(np.arange(n_points), n_steps),
        "image_index": np.tile(start_indices, n_steps),
        "step": np.repeat(np.arange(n_steps), n_points),
    }
    # Walks saved before a metric existed simply lack its column.
    for name in STEP_METRICS:
        if name in walks:
            table[name] = walks[name].reshape(-1)
    for i in range(walks["singular_values"].shape[2]):
        table[f"sigma_{i + 1}"] = walks["singular_values"][..., i].reshape(-1)
    return pd.DataFrame(table)
