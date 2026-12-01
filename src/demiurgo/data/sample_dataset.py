"""Create a fixed sample of train images, shared by all models.

    python src/demiurgo/data/sample_dataset.py 50000
"""

import argparse

import numpy as np

from demiurgo.data.shapes3d import load_or_create_train_subset


SPLIT_PATH = "data/processed/3dshapes_shape_split_seed42.npz"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sample_count", type=int)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()

    with np.load(SPLIT_PATH) as split:
        train_indices = split["train"]
    output = (
        "data/processed/3dshapes_shape_train_subset_"
        f"seed{args.seed}_n{args.sample_count}.npz"
    )
    load_or_create_train_subset(output, train_indices, args.sample_count, args.seed)
    print(output)


if __name__ == "__main__":
    main()
