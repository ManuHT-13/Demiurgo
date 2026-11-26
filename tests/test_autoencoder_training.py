import h5py
import numpy as np
import torch

from demiurgo.data.shapes3d import Shapes3DDataset
from demiurgo.training.train_3dshapes_autoencoder import (
    inspect_image_dataset,
    load_or_create_unsupervised_split,
)


def test_unlabeled_shapes_dataset_and_reproducible_split(tmp_path):
    h5_path = tmp_path / "tiny_shapes.h5"
    images = np.zeros((12, 64, 64, 3), dtype=np.uint8)
    images[0, :, :, 0] = 255
    with h5py.File(h5_path, "w") as h5_file:
        h5_file.create_dataset("images", data=images)
        h5_file.create_dataset("labels", data=np.full((12, 6), np.nan))

    assert inspect_image_dataset(h5_path) == 12
    split_path = tmp_path / "split.npz"
    splits = load_or_create_unsupervised_split(
        split_path,
        sample_count=12,
        seed=42,
        train_fraction=0.5,
        val_fraction=0.25,
        test_fraction=0.25,
    )
    loaded_splits = load_or_create_unsupervised_split(
        split_path,
        sample_count=12,
        seed=42,
        train_fraction=0.5,
        val_fraction=0.25,
        test_fraction=0.25,
    )
    assert all(np.array_equal(splits[key], loaded_splits[key]) for key in splits)

    dataset = Shapes3DDataset(
        h5_path, np.array([0]), return_labels=False
    )
    image = dataset[0]
    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 64, 64)
    assert image.max() == 1
