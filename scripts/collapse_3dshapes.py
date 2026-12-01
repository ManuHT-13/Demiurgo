"""Neural collapse of the embeddings around the four shapes.

For every model of the walk configuration, on validation images:

- Variance within each shape against variance between the shape means.
  NC1 = trace(S_within S_between^+) / classes; near 0 means collapse.
- Geometry of the four centred class means: their norms and the cosines
  between them. A regular simplex has equal norms and cosines of -1/3.
- For supervised encoders, the cosine between each classifier weight and its
  centred class mean (near 1 when they align).

Results go to <output_root>/<model>/collapse/.

    python scripts/collapse_3dshapes.py --config configs/config_3dshapes_manifold_walk.yaml
"""

import json
from pathlib import Path

import numpy as np
import torch

from demiurgo.analysis.experiment import load_config, parse_args, pick_device, selected_models
from demiurgo.analysis.loading import embed, load_classifier, load_pair
from demiurgo.data.shapes3d import encode_factor_values, load_images_uint8, read_factor_values


N_IMAGES = 5000


def collapse_measures(z: torch.Tensor, labels: torch.Tensor, classifier=None) -> dict:
    z = z.double()
    classes = labels.unique()
    global_mean = z.mean(dim=0)
    means = torch.stack([z[labels == c].mean(dim=0) for c in classes])
    centered_means = means - global_mean

    within = sum(
        (z[labels == c] - means[i]).T @ (z[labels == c] - means[i]) for i, c in enumerate(classes)
    ) / len(z)
    between = centered_means.T @ centered_means / len(classes)
    nc1 = float(torch.trace(within @ torch.linalg.pinv(between)) / len(classes))

    norms = centered_means.norm(dim=1)
    unit = centered_means / norms[:, None]
    cosines = unit @ unit.T
    off_diagonal = cosines[~torch.eye(len(classes), dtype=bool)]
    result = {
        "nc1": nc1,
        "within_variance": float(torch.trace(within)),
        "between_variance": float(torch.trace(between)),
        "between_share": float(torch.trace(between) / (torch.trace(between) + torch.trace(within))),
        "mean_norms": norms.tolist(),
        "mean_norm_spread": float(norms.std() / norms.mean()),
        "mean_cosines": cosines.tolist(),
        "mean_cosine_average": float(off_diagonal.mean()),
        "mean_cosine_spread": float(off_diagonal.std()),
        "simplex_cosine": -1 / (len(classes) - 1),
    }
    if classifier is not None:
        weights = classifier.weight.detach().cpu().double()
        weights = weights - weights.mean(dim=0)
        result["classifier_alignment"] = torch.nn.functional.cosine_similarity(
            weights, centered_means, dim=1
        ).tolist()
    return result


def main() -> None:
    args = parse_args("configs/config_3dshapes_manifold_walk.yaml")
    walk_setup = load_config(args.config)
    h5_path = walk_setup["data"]["h5_path"]
    shapes = encode_factor_values(read_factor_values(h5_path, "shape"))[1]

    for name, checkpoint in selected_models(walk_setup, args.model).items():
        pair = load_pair(checkpoint, pick_device(walk_setup["device"]))
        with np.load(pair.split_path) as split:
            rng = np.random.default_rng(walk_setup["seed"] + 3)
            indices = np.sort(rng.choice(split["val"], N_IMAGES, replace=False))
        z = embed(pair, load_images_uint8(h5_path, indices=indices))
        result = {"model": name, "regime": pair.regime, "images": N_IMAGES}
        result.update(collapse_measures(z, torch.from_numpy(shapes[indices]), load_classifier(pair)))

        output_dir = Path(walk_setup["output_root"]) / name / "collapse"
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
