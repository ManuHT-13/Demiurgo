import numpy as np
import torch

from demiurgo.training.train_3dshapes_autoencoder import (
    InMemoryImagesOnlyDataset,
)


def test_in_memory_dataset_returns_normalized_images_without_labels():
    images = torch.zeros((2, 64, 64, 3), dtype=torch.uint8)
    images[1].fill_(255)
    dataset = InMemoryImagesOnlyDataset(images, np.array([1, 0]))

    image = dataset[0]

    assert image.shape == (3, 64, 64)
    assert image.dtype == torch.float32
    assert image.min() == 1
    assert image.max() == 1
    assert dataset[1].max() == 0
