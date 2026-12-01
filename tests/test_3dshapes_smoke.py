import numpy as np
import torch
import torch.nn as nn
from h5py import File
from torch.utils.data import DataLoader

from demiurgo.data.shapes3d import (
    FACTOR_COLUMNS,
    InMemoryShapes3DDataset,
    encode_factor_values,
    inspect_hdf5,
    load_or_create_split,
    load_or_create_train_subset,
    load_images_uint8,
)
from demiurgo.data.shapes3d import load_or_create_random_train_labels
from demiurgo.models.resnet import get_resnet18
from demiurgo.training.train_3dshapes import classify, evaluate_model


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
    subset_path = tmp_path / "train_subset.npz"
    train_subset = load_or_create_train_subset(
        subset_path, split["train"], sample_count=8, seed=43
    )
    reloaded_subset = load_or_create_train_subset(
        subset_path, split["train"], sample_count=8, seed=43
    )
    assert train_subset.size == 8
    assert np.unique(train_subset).size == 8
    assert np.isin(train_subset, split["train"]).all()
    assert np.array_equal(train_subset, reloaded_subset)

    random_labels_path = tmp_path / "random_train_labels.npz"
    random_labels = load_or_create_random_train_labels(
        random_labels_path, class_indices, split["train"], seed=420
    )
    assert np.array_equal(random_labels[split["val"]], class_indices[split["val"]])
    assert np.array_equal(random_labels[split["test"]], class_indices[split["test"]])
    assert np.array_equal(
        np.bincount(random_labels[split["train"]], minlength=len(class_values)),
        np.full(len(class_values), len(split["train"]) // len(class_values)),
    )
    reloaded_random_labels = load_or_create_random_train_labels(
        random_labels_path, class_indices, split["train"], seed=420
    )
    assert np.array_equal(random_labels, reloaded_random_labels)

    images_tensor = load_images_uint8(h5_path)
    assert images_tensor.dtype == torch.uint8
    dataset = InMemoryShapes3DDataset(images_tensor, split["val"], class_indices)
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    images_batch, labels_batch = next(iter(loader))
    assert images_batch.shape == (4, 3, 64, 64)

    model = get_resnet18(
        num_classes=len(class_values), pretrained=False, small_input=False
    )
    assert model.conv1.kernel_size == (7, 7)
    mean = torch.full((1, 3, 1, 1), 0.5)
    std = torch.full((1, 3, 1, 1), 0.5)
    model_images = images_batch.float().div(255.0).sub(mean).div(std)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(model_images)
    loss = nn.CrossEntropyLoss()(logits, labels_batch)
    loss.backward()
    optimizer.step()

    metrics = evaluate_model(
        model,
        loader,
        nn.CrossEntropyLoss(),
        torch.device("cpu"),
        mean,
        std,
        [f"shape={value:g}" for value in class_values],
    )
    assert logits.shape == (4, 4)
    assert 0.0 <= metrics["accuracy"] <= 100.0
    assert len(metrics["per_class_accuracy"]) == 4


def test_classify_scores_each_head_separately():
    # Two heads of 2 and 3 classes. The second sample misses the second head.
    logits = torch.tensor([[5.0, 0, 0, 5, 0], [0, 5.0, 5, 0, 0]])
    labels = torch.tensor([[0, 1], [1, 2]])
    loss, predictions, targets = classify(logits, labels, nn.CrossEntropyLoss(), [2, 3])
    assert (predictions == targets).tolist() == [[True, True], [True, False]]
    expected = (
        nn.functional.cross_entropy(logits[:, :2], labels[:, 0])
        + nn.functional.cross_entropy(logits[:, 2:], labels[:, 1])
    ) / 2
    assert torch.isclose(loss, expected)
