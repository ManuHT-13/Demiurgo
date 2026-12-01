"""Run manifold walks on 3D Shapes and save image strips, metrics and figures.

Walks every model listed in the configuration, or only those given with --model.

    python scripts/walk_3dshapes.py --config configs/config_3dshapes_manifold_walk.yaml
    python scripts/walk_3dshapes.py --config ... --model simclr_n50000
"""

import json

import numpy as np
import pandas as pd
import torch

from demiurgo.analysis.dimension import energy_dimension, local_dimension, twonn
from demiurgo.analysis.experiment import (
    STEP_METRICS,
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
from demiurgo.analysis.loading import load_pair
from demiurgo.analysis.plots import (
    plot_energy,
    plot_local_spectrum,
    plot_step_metrics,
    save_strips,
)
from demiurgo.analysis.prune import energy_count, pca_directions, tangent_directions
from demiurgo.analysis.walk import WalkConfig
from demiurgo.utils.seed import set_seed


PLOTTED_METRICS = [
    "lpips",
    "ppl_lpips",
    "jacobian_norm",
    "captured_energy",
    "sigma_change",
    "direction_cosine",
    "cycle_error",
    "projection_shift",
    "step_ratio",
    "progress_ratio",
    "distance_from_start",
    "nearest_real_distance",
    "negative_fraction",
    "residual",
]
ENERGY_LEVELS = (0.9, 0.95, 0.99)


def dimension_table(walks, config):
    """Local dimension at the starting points."""
    S = torch.from_numpy(walks["singular_values"][0])
    norm = torch.from_numpy(walks["jacobian_norm"][0])
    table = {"point": np.arange(len(S))}
    for threshold in config["rel_thresholds"]:
        count, saturated = local_dimension(S, threshold)
        table[f"dim_rel_{threshold}"] = count.numpy()
        table[f"saturated_rel_{threshold}"] = saturated.numpy()
    count, saturated = energy_dimension(S, norm, config["energy"])
    table["dim_energy"] = count.numpy()
    table["saturated_energy"] = saturated.numpy()
    return pd.DataFrame(table)


def walk_model(config: dict, name: str, checkpoint: str) -> None:
    """Walk, measure and plot one model of the configuration."""
    output_dir = walk_dir(config, name)
    settings = {key: value for key, value in config.items() if key != "models"}
    claim_output_dir(output_dir, {"model": name, "decoder_checkpoint": checkpoint, **settings})

    set_seed(config["seed"])
    pair = load_pair(checkpoint, pick_device(config["device"]))
    print(f"== {name}: {pair.regime} encoder on {pair.device}", flush=True)

    start, reference, start_indices = load_embeddings(
        pair, config["data"], config["seed"], config["cache_dir"]
    )
    walk_config = WalkConfig(**config["walk"], seed=config["seed"])
    perceptual = perceptual_distance(pair.device) if config["perceptual"] else None
    walks = run_walks(
        pair, start, reference, walk_config, perceptual,
        config["batch_size"], config["cache_dir"],
    )

    np.savez_compressed(output_dir / "walks.npz", image_indices=start_indices, **walks)
    steps = steps_table(walks, start_indices)
    steps.to_csv(output_dir / "steps.csv", index=False)
    dimensions = dimension_table(walks, config["dimension"])
    dimensions.to_csv(output_dir / "dimension.csv", index=False)

    twonn_value = twonn(reference.numpy())
    tangent_values = tangent_directions(walks["tangent_gram"], walks["tangent_count"])[0]
    pca_values = pca_directions(reference)[0]

    save_strips({"paseo": walks["images"]}, output_dir / "strips", **config["strips"])
    figures = output_dir / "figures"
    plot_step_metrics({"paseo": steps}, PLOTTED_METRICS, figures / "metrics_per_step.png")
    plot_local_spectrum(
        walks["singular_values"][0], dimensions, twonn_value, figures / "local_spectrum.png"
    )
    plot_energy(
        {
            "direcciones del paseo (jacobiano)": tangent_values,
            "varianza de embeddings reales (PCA)": pca_values,
        },
        figures / "latent_dimensions.png",
        twonn=twonn_value,
    )

    summary = {
        "regime": pair.regime,
        "latent_dim": start.shape[1],
        "twonn": twonn_value,
        # Directions needed to hold each share of the total.
        "walk_dimension": {str(level): energy_count(tangent_values, level) for level in ENERGY_LEVELS},
        "pca_dimension": {str(level): energy_count(pca_values, level) for level in ENERGY_LEVELS},
        "mean_local_dimension": dimensions.drop(columns="point").mean().to_dict(),
        # Step 0 is empty for the metrics that compare with the previous step.
        "median_per_step": steps[[m for m in STEP_METRICS if m in steps]].median().to_dict(),
        "max_svd_residual": float(steps["residual"].max()),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    args = parse_args("configs/config_3dshapes_manifold_walk.yaml")
    config = load_config(args.config)
    for name, checkpoint in selected_models(config, args.model).items():
        walk_model(config, name, checkpoint)


if __name__ == "__main__":
    main()
