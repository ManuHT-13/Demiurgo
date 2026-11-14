import numpy as np
import torch
import torch.nn as nn
from h5py import File
from torch.utils.data import DataLoader

from demiurgo.data.shapes3d import (
    FACTOR_COLUMNS,
    Shapes3DDataset,
    encode_factor_values,
    inspect_hdf5,
    load_or_create_split,
)
from demiurgo.models.resnet import get_resnet18
from demiurgo.training.train_3dshapes import evaluate_model


def test_synthetic_3dshapes_pipeline_smoke(tmp_path):
    h5_path = tmp_path / "tiny_3dshapes.h5"
    sample_count = 40
    images = np.zeros((sample_count, 64, 64, 3), dtype=np.uint8)
    labels = np.zeros((sample_count, len(FACTOR_COLUMNS)), dtype=np.float64)
    shape_values = np.repeat(np.arange(4), sample_count // 4)
    labels[:, FACTOR_COLUMNS.index("shape")] = shape_values
    for row, shape_value in enumerate(shape_values):
        images[row, :, :, shape_value % 3] = 40 + shape_value * 40

    with File(h5_path, "w") as h5_file:
        h5_file.create_dataset("images", data=images)
        h5_file.create_dataset("labels", data=labels)

    report = inspect_hdf5(h5_path)
    assert report["images_shape"] == [sample_count, 64, 64, 3]
    assert report["images_dtype"] == "uint8"
    assert report["factors"]["shape"]["values"] == [0.0, 1.0, 2.0, 3.0]

    class_values, class_indices = encode_factor_values(
        labels[:, FACTOR_COLUMNS.index("shape")]
    )
    split_path = tmp_path / "shared_split.npz"
    split = load_or_create_split(
        split_path,
        class_indices,
        class_values,
        "shape",
        seed=42,
        train_fraction=0.70,
        val_fraction=0.15,
        test_fraction=0.15,
    )
    loaded_split = load_or_create_split(
        split_path,
        class_indices,
        class_values,
        "shape",
        seed=42,
        train_fraction=0.70,
        val_fraction=0.15,
        test_fraction=0.15,
    )
    assert all(np.array_equal(split[key], loaded_split[key]) for key in split)

    dataset = Shapes3DDataset(h5_path, split["val"], class_indices)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    images_batch, labels_batch = next(iter(loader))
    assert images_batch.shape == (4, 3, 64, 64)

    model = get_resnet18(num_classes=len(class_values), pretrained=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(images_batch)
    loss = nn.CrossEntropyLoss()(logits, labels_batch)
    loss.backward()
    optimizer.step()

    metrics = evaluate_model(
        model,
        loader,
        nn.CrossEntropyLoss(),
        torch.device("cpu"),
        [f"shape={value:g}" for value in class_values],
    )
    assert logits.shape == (4, 4)
    assert 0.0 <= metrics["accuracy"] <= 100.0
    assert len(metrics["per_class_accuracy"]) == 4