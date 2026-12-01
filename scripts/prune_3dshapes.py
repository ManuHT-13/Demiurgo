"""Measure how many latent directions the manifold uses, prune the rest and
check the result with a new manifold walk.

Run scripts/walk_3dshapes.py first, with the configuration that ``walk_config``
points to. Results go to <walk folder of each model>/<name>.

    python scripts/prune_3dshapes.py --config configs/config_3dshapes_prune.yaml
"""

import json

import numpy as np
import pandas as pd
import torch

from demiurgo.analysis.dimension import twonn
from demiurgo.analysis.experiment import (
    claim_output_dir,
    load_config,
    load_embeddings,
    parse_args,
    perceptual_distance,
    pick_device,
    run_walks,
    selected_models,
    steps_table,
    walk_dir,
)
from demiurgo.analysis.loading import embed, load_classifier, load_pair
from demiurgo.analysis.plots import (
    plot_channel_scores,
    plot_energy,
    plot_prune_curves,
    plot_step_metrics,
    save_strips,
)
from demiurgo.analysis.prune import (
    energy_count,
    ordered_bases,
    pca_directions,
    project,
    pruned_pair,
    tangent_directions,
)
from demiurgo.analysis.walk import WalkConfig
from demiurgo.data.shapes3d import encode_factor_values, load_images_uint8, read_factor_values
from demiurgo.utils.seed import set_seed


COMPARED_METRICS = [
    "lpips",
    "ppl_lpips",
    "jacobian_norm",
    "captured_energy",
    "direction_cosine",
    "cycle_error",
]


def load_eval_set(pair, data, size, seed):
    """Validation images in [0, 1] and their correct shape labels."""
    with np.load(pair.split_path) as split:
        indices = np.random.default_rng(seed).choice(split["val"], size, replace=False)
    indices = np.sort(indices)
    images = load_images_uint8(
        data["h5_path"], data["max_available_ram_fraction"], indices=indices
    )
    labels = encode_factor_values(read_factor_values(data["h5_path"], "shape"))[1]
    return images, torch.from_numpy(labels[indices])


@torch.no_grad()
def decode_all(pair, z, batch_size=256):
    return torch.cat([pair.decode(batch.to(pair.device)).cpu() for batch in z.split(batch_size)])


@torch.no_grad()
def predict(classifier, z):
    device = classifier.weight.device
    return torch.cat([classifier(batch.to(device)).argmax(dim=1).cpu() for batch in z.split(1024)])


def prune_curves(pair, classifier, bases, mean, images, labels, reference, config):
    """Prune every basis to every size and measure what is lost."""
    targets = images.permute(0, 3, 1, 2).float() / 255
    z = embed(pair, images)
    full_mse = float((decode_all(pair, z) - targets).square().mean())
    full_predictions = predict(classifier, z) if classifier is not None else None
    reference_sample = reference[: config["twonn_points"]]

    rows = []
    for method in config["methods"]:
        for dims in config["dims"]:
            basis = bases[method][:, :dims]
            reduced = project(z, mean, basis)
            row = {
                "method": method,
                "dim": dims,
                "mse": float((decode_all(pair, reduced) - targets).square().mean()),
                "twonn": twonn(((reference_sample - mean) @ basis).numpy()),
                "agreement": np.nan,
                "accuracy": np.nan,
            }
            if classifier is not None:
                predictions = predict(classifier, reduced)
                row["agreement"] = float((predictions == full_predictions).float().mean())
                row["accuracy"] = float((predictions == labels).float().mean())
            rows.append(row)
            print(f"{method:>17} dim={dims:>3}: mse={row['mse']:.5f}", flush=True)
    return pd.DataFrame(rows), full_mse


def smallest_good_dims(curves, threshold):
    """For each method, the smallest size whose reconstruction stays under threshold."""
    chosen = {}
    for method, rows in curves.groupby("method", sort=False):
        good = rows[rows["mse"] <= threshold]
        chosen[method] = int(good["dim"].min()) if len(good) else None
    return chosen


def validation_walk(pair, start, reference, mean, basis, walk_settings, seed,
                    perceptual, batch_size, cache_dir):
    """Walk again from the same points, inside the pruned latent space."""
    reduced_pair = pruned_pair(pair, mean, basis)
    settings = {**walk_settings, "k": min(walk_settings["k"], basis.shape[1])}
    return run_walks(
        reduced_pair,
        (start - mean) @ basis,
        (reference - mean) @ basis,
        WalkConfig(**settings, seed=seed),
        perceptual,
        batch_size,
        cache_dir,
        extra_key={"mean": mean, "basis": basis},
    )


def prune_model(config: dict, walk_setup: dict, name: str, checkpoint: str) -> None:
    """Prune one model of the walk configuration and walk again."""
    source_dir = walk_dir(walk_setup, name)
    output_dir = source_dir / config["name"]
    settings = {key: value for key, value in config.items() if key != "walk_config"}
    claim_output_dir(output_dir, settings)

    set_seed(walk_setup["seed"])
    pair = load_pair(checkpoint, pick_device(walk_setup["device"]))
    print(f"== {name}: {pair.regime} encoder on {pair.device}", flush=True)

    start, reference, start_indices = load_embeddings(
        pair, walk_setup["data"], walk_setup["seed"], walk_setup["cache_dir"]
    )
    walks_path = source_dir / "walks.npz"
    if not walks_path.is_file():
        raise FileNotFoundError(f"Run scripts/walk_3dshapes.py first: {walks_path} is missing")
    walks = dict(np.load(walks_path))
    if not np.array_equal(walks["image_indices"], start_indices):
        raise ValueError("The saved walks come from other starting points; run the walk again")

    gram, count = walks["tangent_gram"], walks["tangent_count"]
    mean = reference.mean(dim=0)
    bases = ordered_bases(gram, count, reference, seed=walk_setup["seed"])
    tangent_values = tangent_directions(gram, count)[0]
    pca_values = pca_directions(reference)[0]

    images, labels = load_eval_set(
        pair, walk_setup["data"], config["n_eval"], walk_setup["seed"] + 1
    )
    classifier = load_classifier(pair)
    curves, full_mse = prune_curves(
        pair, classifier, bases, mean, images, labels, reference, config
    )
    threshold = (1 + config["tolerance"]) * full_mse
    chosen = smallest_good_dims(curves, threshold)

    validation = config["validation"]
    dims = validation["dim"]
    if dims == "auto":
        dims = chosen["walk"] or reference.shape[1]
    basis = bases["walk"][:, :dims]
    n_points = validation["n_points"]
    perceptual = perceptual_distance(pair.device) if walk_setup["perceptual"] else None
    print(f"Validation walk in {dims} dimensions", flush=True)
    pruned_walks = validation_walk(
        pair, start[:n_points], reference, mean, basis, walk_setup["walk"],
        walk_setup["seed"], perceptual, walk_setup["batch_size"], walk_setup["cache_dir"],
    )
    # The original walks of the same points. Their arrays have the step first.
    original = {
        name: walks[name][:, :n_points]
        for name in pruned_walks
        if name not in ("tangent_gram", "tangent_count")
    }
    original_steps = steps_table(original, start_indices[:n_points])
    pruned_steps = steps_table(pruned_walks, start_indices[:n_points])

    curves.to_csv(output_dir / "curves.csv", index=False)
    pd.concat(
        [original_steps.assign(walk="original"), pruned_steps.assign(walk="pruned")]
    ).to_csv(output_dir / "validation_steps.csv", index=False)
    np.savez_compressed(
        output_dir / "bases.npz",
        mean=mean.numpy(),
        tangent_values=tangent_values.numpy(),
        pca_values=pca_values.numpy(),
        **{name: basis.numpy() for name, basis in bases.items()},
    )

    figures = output_dir / "figures"
    marks = {"poda elegida (paseo)": chosen["walk"]} if chosen["walk"] else {}
    plot_energy(
        {
            "direcciones del paseo (jacobiano)": tangent_values,
            "varianza de embeddings reales (PCA)": pca_values,
        },
        figures / "latent_dimensions.png",
        twonn=twonn(reference[: config["twonn_points"]].numpy()),
        marks=marks,
    )
    plot_prune_curves(curves, threshold, figures / "prune_curves.png")
    plot_channel_scores(
        {
            "uso en las direcciones del paseo": np.diagonal(gram),
            "varianza en imágenes reales": reference.var(dim=0).numpy(),
        },
        figures / "channel_scores.png",
    )
    label = f"podado a {dims}"
    plot_step_metrics(
        {"original (512)": original_steps, label: pruned_steps},
        COMPARED_METRICS,
        figures / "validation_metrics.png",
    )
    save_strips(
        {"original": original["images"], label: pruned_walks["images"]},
        output_dir / "validation_strips",
        validation["strips"],
        validation["frames"],
    )

    start_change = (
        (original["images"][0].astype(float) - pruned_walks["images"][0]) / 255
    ) ** 2
    summary = {
        "regime": pair.regime,
        "latent_dim": reference.shape[1],
        "full_reconstruction_mse": full_mse,
        "mse_threshold": threshold,
        "walk_dimension": {str(l): energy_count(tangent_values, l) for l in config["energy_levels"]},
        "pca_dimension": {str(l): energy_count(pca_values, l) for l in config["energy_levels"]},
        "smallest_dimension_within_tolerance": chosen,
        "validation": {
            "dim": int(dims),
            # How much pruning changes the starting image, before walking.
            "start_image_mse_change": float(start_change.mean()),
            "median_original": original_steps[COMPARED_METRICS].median().to_dict(),
            "median_pruned": pruned_steps[COMPARED_METRICS].median().to_dict(),
        },
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    args = parse_args("configs/config_3dshapes_prune.yaml")
    config = load_config(args.config)
    walk_setup = load_config(config["walk_config"])
    for name, checkpoint in selected_models(walk_setup, args.model).items():
        prune_model(config, walk_setup, name, checkpoint)


if __name__ == "__main__":
    main()
