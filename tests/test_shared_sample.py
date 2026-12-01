import numpy as np
import pytest

from demiurgo.data.shapes3d import load_or_create_split, load_or_create_train_subset
from demiurgo.training.train_3dshapes_autoencoder import (
    load_or_create_unsupervised_split,
    select_train_indices,
)


def make_supervised_split(path, seed=42):
    class_indices = np.arange(40) % 4
    return load_or_create_split(
        path, class_indices, np.arange(4), "shape", seed, 0.6, 0.2, 0.2
    )


def test_unsupervised_trainers_reuse_supervised_split_and_sample(tmp_path):
    split_path = tmp_path / "split.npz"
    sample_path = tmp_path / "sample.npz"
    supervised = make_supervised_split(split_path)
    sample = load_or_create_train_subset(sample_path, supervised["train"], 8, 43)

    shared = load_or_create_unsupervised_split(split_path, 40, 42, 0.6, 0.2, 0.2)
    config = {
        "train_sample_size": 8,
        "train_subset_path": str(sample_path),
        "subset_seed": 43,
    }
    selected = select_train_indices(shared["train"], config, seed=42)

    for name in ("train", "val", "test"):
        np.testing.assert_array_equal(shared[name], supervised[name])
    np.testing.assert_array_equal(selected, sample)


def test_incompatible_split_or_sample_is_rejected(tmp_path):
    split_path = tmp_path / "split.npz"
    sample_path = tmp_path / "sample.npz"
    supervised = make_supervised_split(split_path)
    load_or_create_train_subset(sample_path, supervised["train"], 8, 43)

    with pytest.raises(ValueError, match="split metadata"):
        load_or_create_unsupervised_split(split_path, 40, 7, 0.6, 0.2, 0.2)

    other = load_or_create_unsupervised_split(
        tmp_path / "other.npz", 40, 42, 0.6, 0.2, 0.2
    )
    config = {
        "train_sample_size": 8,
        "train_subset_path": str(sample_path),
        "subset_seed": 43,
    }
    with pytest.raises(ValueError, match="train-subset metadata"):
        select_train_indices(other["train"], config, seed=42)
