"""Train a supervised ResNet-18 on one 3D Shapes latent factor, or on all of them.

With ``factor: "all"`` the classifier has one head per factor, laid side by side
in the output layer, and the loss is the mean cross-entropy of the heads.
"""

import argparse
import csv
import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from demiurgo.data.shapes3d import (
    FACTOR_COLUMNS,
    InMemoryShapes3DDataset,
    encode_factor_values,
    inspect_hdf5,
    load_or_create_split,
    load_or_create_random_train_labels,
    load_or_create_train_subset,
    load_images_uint8,
    read_factor_values,
)
from demiurgo.models.resnet import get_resnet18
from demiurgo.utils.seed import set_seed


def load_config(config_path: str | Path) -> dict:
    with Path(config_path).open("r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def build_loader(
    images: torch.Tensor,
    indices: np.ndarray,
    class_indices: np.ndarray,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    if num_workers != 0:
        raise ValueError(
            "The in-memory Windows loader requires num_workers=0 to avoid copying "
            "the full image tensor into worker processes"
        )
    dataset = InMemoryShapes3DDataset(images, indices, class_indices)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=pin_memory,
        generator=generator,
    )


def should_validate(epoch: int, epochs: int, interval: int) -> bool:
    """Validate on the first epoch, every ``interval`` epochs and the last one."""
    return epoch == 1 or epoch == epochs or epoch % interval == 0


def learning_rate_factor(
    completed_epochs: int, epochs: int, warmup_epochs: int, schedule: str
) -> float:
    """Multiplier of the base learning rate: linear warmup, then the schedule."""
    if completed_epochs < warmup_epochs:
        return (completed_epochs + 1) / (warmup_epochs + 1)
    if schedule == "constant":
        return 1.0
    progress = (completed_epochs - warmup_epochs) / (epochs - warmup_epochs)
    return 0.5 * (1 + math.cos(math.pi * progress))


def prepare_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    images = images.to(device, non_blocking=True).to(torch.float32).div_(255.0)
    images.sub_(mean).div_(std)
    return images, labels.to(device, non_blocking=True)


def classify(
    logits: torch.Tensor,
    labels: torch.Tensor,
    criterion: nn.Module,
    head_sizes: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mean loss of the heads, plus predictions and targets as (B, heads)."""
    heads = logits.split(head_sizes, dim=1)
    targets = labels.reshape(len(logits), len(head_sizes))
    losses = [criterion(head, targets[:, i]) for i, head in enumerate(heads)]
    predictions = torch.stack([head.argmax(dim=1) for head in heads], dim=1)
    return torch.stack(losses).mean(), predictions, targets


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
    label: str,
    progress_interval: int,
    max_batches: int | None = None,
    head_sizes: list[int] | None = None,
) -> tuple[float, float, int]:
    model.train()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.int64, device=device)
    sample_count = 0
    started_at = time.perf_counter()
    batches = loader if max_batches is None else itertools.islice(loader, max_batches)

    for batch_number, (images, labels) in enumerate(batches, start=1):
        images, labels = prepare_batch(images, labels, device, mean, std)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss, predictions, targets = classify(
                logits, labels, criterion, head_sizes or [logits.size(1)]
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        sample_count += labels.size(0)
        loss_sum.add_(loss.detach() * labels.size(0))
        correct.add_((predictions == targets).sum())

        if batch_number % progress_interval == 0:
            synchronize_device(device)
            elapsed = time.perf_counter() - started_at
            print(
                f"{label}: batch {batch_number}/{max_batches or len(loader)}, "
                f"elapsed={elapsed:.1f}s, "
                f"throughput={sample_count / elapsed:.1f} images/s"
            )

    if sample_count == 0:
        raise ValueError("Training loader yielded no batches")
    if not math.isfinite(float(loss_sum.item())):
        raise FloatingPointError(
            "Training loss is not finite. If mixed_precision is enabled, set it "
            "to false (GTX 16xx GPUs can produce NaN with float16)."
        )
    return (
        float(loss_sum.item()) / sample_count,
        100.0 * int(correct.item()) / (sample_count * targets.size(1)),
        batch_number,
    )


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
    class_names: list[str],
    label: str = "Validation",
    progress_interval: int = 20,
    max_batches: int | None = None,
    head_sizes: list[int] | None = None,
) -> dict:
    """With one head, ``class_names`` are its classes; with several, the heads."""
    head_sizes = head_sizes or [len(class_names)]
    model.eval()
    loss_sum = torch.zeros((), device=device)
    correct_counts = torch.zeros(len(class_names), dtype=torch.int64, device=device)
    support_counts = torch.zeros_like(correct_counts)
    sample_count = 0
    started_at = time.perf_counter()
    batches = loader if max_batches is None else itertools.islice(loader, max_batches)

    for batch_number, (images, labels) in enumerate(batches, start=1):
        images, labels = prepare_batch(images, labels, device, mean, std)
        logits = model(images)
        loss, predictions, targets = classify(logits, labels, criterion, head_sizes)
        sample_count += labels.size(0)
        loss_sum.add_(loss.detach() * labels.size(0))
        hits = predictions == targets
        if len(head_sizes) == 1:
            correct_counts += torch.bincount(targets[hits], minlength=len(class_names))
            support_counts += torch.bincount(
                targets.flatten(), minlength=len(class_names)
            )
        else:
            correct_counts += hits.sum(dim=0)
            support_counts += labels.size(0)

        if batch_number % progress_interval == 0:
            synchronize_device(device)
            elapsed = time.perf_counter() - started_at
            print(
                f"{label}: batch {batch_number}/{max_batches or len(loader)}, "
                f"elapsed={elapsed:.1f}s"
            )

    if sample_count == 0:
        raise ValueError(f"{label} loader yielded no batches")
    correct_by_class = correct_counts.cpu().numpy()
    support_by_class = support_counts.cpu().numpy()

    per_class = {}
    for class_index, class_name in enumerate(class_names):
        support = int(support_by_class[class_index])
        per_class[class_name] = {
            "accuracy": (
                100.0 * int(correct_by_class[class_index]) / support if support else None
            ),
            "correct": int(correct_by_class[class_index]),
            "support": support,
        }

    total_correct = int(correct_by_class.sum())
    total_support = int(support_by_class.sum())
    return {
        "loss": float(loss_sum.item()) / sample_count,
        "accuracy": 100.0 * total_correct / total_support,
        "correct": total_correct,
        "support": total_support,
        "per_class_accuracy": per_class,
    }


def synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config_3dshapes_supervised.yaml")
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Inspect HDF5 structure and all factor ranges without training",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Measure configured train and validation batches without running full epochs",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    h5_path = Path(config["data"]["h5_path"])
    if not h5_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {h5_path}. Download it with: "
            "python scripts/download_3dshapes.py"
        )

    if args.inspect_only:
        print(json.dumps(inspect_hdf5(h5_path), indent=2))
        return

    data_config = config["data"]
    training_config = config["training"]
    factor = data_config["factor"]
    if factor != "all" and factor not in FACTOR_COLUMNS:
        raise ValueError(f"factor must be 'all' or one of {FACTOR_COLUMNS}")
    factors = FACTOR_COLUMNS if factor == "all" else (factor,)
    if config["model"].get("pretrained", False):
        raise ValueError("3D Shapes experiments require ResNet-18 initialized from scratch")

    encoded = [
        encode_factor_values(read_factor_values(h5_path, name)) for name in factors
    ]
    head_sizes = [len(values) for values, _ in encoded]
    if factor == "all":
        class_indices = np.stack([indices for _, indices in encoded], axis=1)
        class_names = list(factors)
        saved_class_values = {
            name: values.tolist() for name, (values, _) in zip(factors, encoded)
        }
        class_accuracy_columns = [f"val_accuracy_{name}" for name in factors]
    else:
        class_values, class_indices = encoded[0]
        class_names = [f"{factor}={value:g}" for value in class_values]
        saved_class_values = class_values.tolist()
        class_accuracy_columns = [
            f"val_accuracy_{factor}_{value:g}" for value in class_values
        ]

    split_config = data_config["split"]
    # The split has its own factor so that runs on different targets can share it.
    split_factor = split_config.get("factor", factor)
    split_values, split_classes = encode_factor_values(
        read_factor_values(h5_path, split_factor)
    )
    splits = load_or_create_split(
        split_path=split_config["path"],
        class_indices=split_classes,
        class_values=split_values,
        factor=split_factor,
        seed=split_config.get("seed", training_config["seed"]),
        train_fraction=split_config["train"],
        val_fraction=split_config["val"],
        test_fraction=split_config["test"],
    )

    full_train_indices = splits["train"]
    train_indices = full_train_indices
    val_indices = splits["val"]
    if not train_indices.size or not val_indices.size:
        raise ValueError("Training and validation splits must not be empty")

    label_mode = data_config.get("training_label_mode", "correct")
    train_target_indices = class_indices
    random_label_seed = None
    random_labels_path = None
    if label_mode == "random_train":
        if factor == "all":
            raise ValueError("random_train only supports a single factor")
        random_label_seed = int(data_config["random_label_seed"])
        random_labels_path = Path(data_config["random_train_labels_path"])
        train_target_indices = load_or_create_random_train_labels(
            random_labels_path,
            class_indices,
            full_train_indices,
            random_label_seed,
        )
    elif label_mode != "correct":
        raise ValueError("training_label_mode must be 'correct' or 'random_train'")

    train_subset_size = training_config.get("train_sample_size")
    train_subset_path = None
    train_subset_seed = None
    if train_subset_size is not None:
        train_subset_size = int(train_subset_size)
        train_subset_seed = int(
            training_config.get("subset_seed", training_config["seed"])
        )
        train_subset_path = Path(training_config["train_subset_path"])
        train_indices = load_or_create_train_subset(
            train_subset_path,
            full_train_indices,
            sample_count=train_subset_size,
            seed=train_subset_seed,
        )

    image_load_started = time.perf_counter()
    with h5py.File(h5_path, "r") as h5_file:
        image_count = h5_file["images"].shape[0]
    if image_count != len(class_indices):
        raise ValueError(
            f"Image count {image_count} does not match labels {len(class_indices)}"
        )
    # Load only the images this run uses. From here on, indices and label
    # arrays refer to positions in the loaded tensor, not in the HDF5 file.
    # The saved split, subset and random-label files keep the HDF5 indices.
    loaded_indices = np.unique(
        np.concatenate([train_indices, val_indices, splits["test"]])
    )
    train_indices = np.searchsorted(loaded_indices, train_indices)
    val_indices = np.searchsorted(loaded_indices, val_indices)
    test_indices = np.searchsorted(loaded_indices, splits["test"])
    class_indices = class_indices[loaded_indices]
    train_target_indices = train_target_indices[loaded_indices]
    images = load_images_uint8(
        h5_path,
        max_available_fraction=data_config["max_available_ram_fraction"],
        indices=loaded_indices,
    )
    image_load_seconds = time.perf_counter() - image_load_started

    seed = int(training_config["seed"])
    set_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(
        f"Input images: {images.shape[0]} uint8 in RAM "
        f"({images.numel() / 1024**3:.2f} GiB), loaded in {image_load_seconds:.1f}s"
    )
    print(
        f"Loader: batch_size={data_config['loader']['batch_size']}, "
        "num_workers=0, source=RAM"
    )
    print(
        f"Samples: train={len(train_indices)}, val={len(val_indices)}, "
        f"test={len(splits['test'])} (test is held out until final evaluation)"
    )
    if train_subset_size is not None:
        print(
            f"Train subset: {len(train_indices)}/{len(full_train_indices)} samples; "
            f"indices saved to {train_subset_path}"
        )
    print(f"Training labels: {label_mode}")

    loader_config = data_config["loader"]
    # Evaluation has no gradients, so it can usually use much larger batches.
    eval_batch_size = int(
        loader_config.get("eval_batch_size", loader_config["batch_size"])
    )
    normalization = data_config["normalization"]
    train_loader = build_loader(
        images,
        train_indices,
        train_target_indices,
        loader_config["batch_size"],
        loader_config["num_workers"],
        loader_config["pin_memory"] and device.type == "cuda",
        True,
        seed,
    )
    val_loader = build_loader(
        images,
        val_indices,
        class_indices,
        eval_batch_size,
        loader_config["num_workers"],
        loader_config["pin_memory"] and device.type == "cuda",
        False,
        seed,
    )
    measure_train_accuracy_after_epoch = bool(
        training_config.get("measure_train_accuracy_after_epoch", False)
    )
    train_eval_loader = None
    if measure_train_accuracy_after_epoch:
        train_eval_loader = build_loader(
            images,
            train_indices,
            train_target_indices,
            eval_batch_size,
            loader_config["num_workers"],
            loader_config["pin_memory"] and device.type == "cuda",
            False,
            seed + 1,
        )
    train_target_class_names = (
        [f"random_target={class_index}" for class_index in range(head_sizes[0])]
        if label_mode == "random_train"
        else class_names
    )

    model = get_resnet18(
        num_classes=sum(head_sizes), pretrained=False, small_input=False
    ).to(device)
    mean = torch.tensor(normalization["mean"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(normalization["std"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=training_config["learning_rate"],
        momentum=training_config["momentum"],
        weight_decay=training_config["weight_decay"],
    )
    epochs = int(training_config["epochs"])
    lr_schedule = training_config.get("lr_schedule", "cosine")
    if lr_schedule not in ("cosine", "constant"):
        raise ValueError("lr_schedule must be 'cosine' or 'constant'")
    warmup_epochs = int(training_config.get("warmup_epochs", 0))
    if not 0 <= warmup_epochs < epochs:
        raise ValueError("warmup_epochs must be in [0, epochs)")
    validation_interval = int(training_config.get("validation_interval_epochs", 1))
    if validation_interval < 1:
        raise ValueError("validation_interval_epochs must be at least one")
    target_train_accuracy = training_config.get("target_train_accuracy")
    if target_train_accuracy is not None:
        target_train_accuracy = float(target_train_accuracy)
        if not measure_train_accuracy_after_epoch:
            raise ValueError(
                "target_train_accuracy requires measure_train_accuracy_after_epoch"
            )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda completed: learning_rate_factor(
            completed, epochs, warmup_epochs, lr_schedule
        ),
    )
    use_amp = bool(training_config["mixed_precision"] and device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    output_config = config["output"]
    checkpoint_dir = Path(output_config["checkpoints_dir"])
    log_dir = Path(output_config["logs_dir"])
    if args.benchmark:
        checkpoint_dir = checkpoint_dir / "benchmark"
        log_dir = log_dir / "benchmark"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "training_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "val_loss",
                "val_accuracy",
                "train_accuracy",
                "train_step_accuracy",
                "train_eval_loss",
                "train_time_s",
                "train_eval_time_s",
                "val_time_s",
                "epoch_time_s",
                "lr",
            ]
            + class_accuracy_columns
        )

    progress_interval = int(training_config["progress_interval_batches"])
    training_started = time.perf_counter()
    max_runtime_seconds = float(training_config["max_runtime_minutes"]) * 60

    if args.benchmark:
        benchmark_train_limit = int(training_config["benchmark_train_batches"])
        benchmark_val_limit = int(training_config["benchmark_val_batches"])

        synchronize_device(device)
        train_started = time.perf_counter()
        train_loss, train_accuracy, measured_train_batches = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            mean,
            std,
            scaler,
            use_amp,
            label="Benchmark train",
            progress_interval=progress_interval,
            max_batches=benchmark_train_limit,
            head_sizes=head_sizes,
        )
        synchronize_device(device)
        measured_train_seconds = time.perf_counter() - train_started

        benchmark_train_evaluation = None
        measured_train_eval_seconds = 0.0
        measured_train_eval_batches = 0
        if train_eval_loader is not None:
            train_eval_started = time.perf_counter()
            benchmark_train_evaluation = evaluate_model(
                model,
                train_eval_loader,
                criterion,
                device,
                mean,
                std,
                train_target_class_names,
                label="Benchmark train evaluation",
                progress_interval=progress_interval,
                max_batches=benchmark_train_limit,
                head_sizes=head_sizes,
            )
            synchronize_device(device)
            measured_train_eval_seconds = time.perf_counter() - train_eval_started
            measured_train_eval_batches = min(
                benchmark_train_limit, len(train_eval_loader)
            )

        synchronize_device(device)
        val_started = time.perf_counter()
        validation = evaluate_model(
            model,
            val_loader,
            criterion,
            device,
            mean,
            std,
            class_names,
            label="Benchmark validation",
            progress_interval=progress_interval,
            max_batches=benchmark_val_limit,
            head_sizes=head_sizes,
        )
        synchronize_device(device)
        measured_val_seconds = time.perf_counter() - val_started
        measured_val_batches = min(benchmark_val_limit, len(val_loader))

        estimated_train_step_seconds = (
            measured_train_seconds * len(train_loader) / measured_train_batches
        )
        estimated_train_eval_seconds = (
            measured_train_eval_seconds * len(train_eval_loader) / measured_train_eval_batches
            if train_eval_loader is not None
            else 0.0
        )
        estimated_train_seconds = (
            estimated_train_step_seconds + estimated_train_eval_seconds
        )
        estimated_val_seconds = (
            measured_val_seconds * len(val_loader) / measured_val_batches
        )
        estimated_test_seconds = (
            measured_val_seconds
            * int(np.ceil(len(splits["test"]) / eval_batch_size))
            / measured_val_batches
        )
        validation_count = sum(
            should_validate(epoch, epochs, validation_interval)
            for epoch in range(1, epochs + 1)
        )
        estimated_total_seconds = (
            image_load_seconds
            + epochs * estimated_train_seconds
            + validation_count * estimated_val_seconds
            + estimated_test_seconds
        )
        # Average per epoch, spreading the validations over all of them.
        estimated_epoch_seconds = (
            estimated_train_seconds + validation_count * estimated_val_seconds / epochs
        )
        benchmark_summary = {
            "training_label_mode": label_mode,
            "random_label_seed": random_label_seed,
            "random_train_labels_path": (
                str(random_labels_path) if random_labels_path is not None else None
            ),
            "device": str(device),
            "batch_size": int(loader_config["batch_size"]),
            "num_workers": 0,
            "train_samples": int(len(train_indices)),
            "full_train_samples": int(len(full_train_indices)),
            "train_subset_path": (
                str(train_subset_path) if train_subset_path is not None else None
            ),
            "train_subset_seed": train_subset_seed,
            "validation_samples": int(len(val_indices)),
            "test_samples": int(len(splits["test"])),
            "benchmark_train_batches": measured_train_batches,
            "benchmark_validation_batches": measured_val_batches,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "benchmark_validation": validation,
            "image_load_seconds": image_load_seconds,
            "measured_train_seconds": measured_train_seconds,
            "measured_train_eval_seconds": measured_train_eval_seconds,
            "measured_validation_seconds": measured_val_seconds,
            "estimated_train_step_seconds_per_epoch": estimated_train_step_seconds,
            "estimated_train_eval_seconds_per_epoch": estimated_train_eval_seconds,
            "estimated_train_seconds_per_epoch": estimated_train_seconds,
            "estimated_validation_seconds_per_epoch": estimated_val_seconds,
            "estimated_epoch_seconds": estimated_epoch_seconds,
            "estimated_test_seconds": estimated_test_seconds,
            "estimated_total_seconds_including_load_and_test": estimated_total_seconds,
            "configured_epochs": int(training_config["epochs"]),
            "max_runtime_seconds": max_runtime_seconds,
            "fits_runtime_budget": estimated_total_seconds <= max_runtime_seconds,
        }
        with (log_dir / "runtime_estimate.json").open("w", encoding="utf-8") as summary_file:
            json.dump(benchmark_summary, summary_file, indent=2)
        with log_path.open("a", newline="", encoding="utf-8") as log_file:
            csv.writer(log_file).writerow(
                [
                    "benchmark",
                    train_loss,
                    validation["loss"],
                    validation["accuracy"],
                    (
                        benchmark_train_evaluation["accuracy"]
                        if benchmark_train_evaluation is not None
                        else train_accuracy
                    ),
                    train_accuracy,
                    (
                        benchmark_train_evaluation["loss"]
                        if benchmark_train_evaluation is not None
                        else ""
                    ),
                    measured_train_seconds,
                    measured_train_eval_seconds,
                    measured_val_seconds,
                    measured_train_seconds
                    + measured_train_eval_seconds
                    + measured_val_seconds,
                    optimizer.param_groups[0]["lr"],
                ]
                + [
                    validation["per_class_accuracy"][name]["accuracy"]
                    for name in class_names
                ]
            )
        print(
            f"Measured 50-batch estimate: train={estimated_train_seconds / 60:.2f} "
            f"min/epoch, validation={estimated_val_seconds / 60:.2f} min/epoch."
        )
        print(
            f"Estimated {training_config['epochs']} epochs + one test evaluation: "
            f"{estimated_total_seconds / 60:.1f} min including {image_load_seconds:.1f}s image loading."
        )
        print(
            "Fits 60-minute budget: "
            f"{benchmark_summary['fits_runtime_budget']}"
        )
        return

    best_val_accuracy = -1.0
    best_epoch = 0
    last_epoch = 0
    last_training_metrics = None
    benchmark_path = Path(output_config["logs_dir"]) / "benchmark" / "runtime_estimate.json"
    # The benchmark is optional; without it there is no runtime budget check.
    runtime_estimate = None
    if benchmark_path.is_file():
        with benchmark_path.open("r", encoding="utf-8") as benchmark_file:
            runtime_estimate = json.load(benchmark_file)
        if not runtime_estimate["fits_runtime_budget"]:
            raise RuntimeError(
                "The benchmark estimates the requested run will exceed the configured "
                "runtime budget; full training was not started."
            )
    reached_target_epoch = None
    for epoch in range(1, epochs + 1):
        if runtime_estimate is not None:
            elapsed_before_epoch = time.perf_counter() - training_started
            remaining_epochs = epochs - epoch + 1
            remaining_validations = sum(
                should_validate(number, epochs, validation_interval)
                for number in range(epoch, epochs + 1)
            )
            estimated_remaining_seconds = (
                remaining_epochs
                * runtime_estimate["estimated_train_seconds_per_epoch"]
                + remaining_validations
                * runtime_estimate["estimated_validation_seconds_per_epoch"]
                + runtime_estimate["estimated_test_seconds"]
            )
            if elapsed_before_epoch + estimated_remaining_seconds > max_runtime_seconds:
                print(
                    f"Stopping before epoch {epoch}: estimated remaining time would "
                    "exceed the runtime budget."
                )
                break

        synchronize_device(device)
        train_started = time.perf_counter()
        train_loss, train_accuracy, _ = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            mean,
            std,
            scaler,
            use_amp,
            label=f"Epoch {epoch}/{epochs}",
            progress_interval=progress_interval,
            head_sizes=head_sizes,
        )
        synchronize_device(device)
        train_elapsed = time.perf_counter() - train_started

        train_evaluation = None
        train_eval_elapsed = 0.0
        reported_train_accuracy = train_accuracy
        if train_eval_loader is not None:
            train_eval_started = time.perf_counter()
            train_evaluation = evaluate_model(
                model,
                train_eval_loader,
                criterion,
                device,
                mean,
                std,
                train_target_class_names,
                label=f"Epoch {epoch}/{epochs} train evaluation",
                progress_interval=progress_interval,
                head_sizes=head_sizes,
            )
            synchronize_device(device)
            train_eval_elapsed = time.perf_counter() - train_eval_started
            reported_train_accuracy = train_evaluation["accuracy"]
        epoch_training_metrics = {
            "loss": train_loss,
            "step_accuracy": train_accuracy,
            "post_epoch_evaluation": (
                {
                    "loss": train_evaluation["loss"],
                    "accuracy": train_evaluation["accuracy"],
                    "correct": train_evaluation["correct"],
                    "support": train_evaluation["support"],
                }
                if train_evaluation is not None
                else None
            ),
        }
        last_training_metrics = epoch_training_metrics

        target_reached = (
            target_train_accuracy is not None
            and reported_train_accuracy >= target_train_accuracy
        )
        validation = None
        val_elapsed = 0.0
        # The stopping epoch is always validated.
        if target_reached or should_validate(epoch, epochs, validation_interval):
            val_started = time.perf_counter()
            validation = evaluate_model(
                model,
                val_loader,
                criterion,
                device,
                mean,
                std,
                class_names,
                label=f"Epoch {epoch}/{epochs} validation",
                progress_interval=progress_interval,
                head_sizes=head_sizes,
            )
            synchronize_device(device)
            val_elapsed = time.perf_counter() - val_started
        epoch_elapsed = train_elapsed + train_eval_elapsed + val_elapsed
        last_epoch = epoch
        scheduler.step()
        learning_rate = optimizer.param_groups[0]["lr"]
        val_summary = (
            f"val_accuracy={validation['accuracy']:.2f}%, "
            if validation is not None
            else ""
        )
        print(
            f"Epoch {epoch}/{epochs}: train_loss={train_loss:.4f}, "
            f"train_accuracy={reported_train_accuracy:.2f}%, "
            f"train_step_accuracy={train_accuracy:.2f}%, "
            f"{val_summary}"
            f"train_time={train_elapsed:.1f}s, "
            f"train_eval_time={train_eval_elapsed:.1f}s, "
            f"val_time={val_elapsed:.1f}s"
        )
        with log_path.open("a", newline="", encoding="utf-8") as log_file:
            csv.writer(log_file).writerow(
                [
                    epoch,
                    train_loss,
                    validation["loss"] if validation is not None else "",
                    validation["accuracy"] if validation is not None else "",
                    reported_train_accuracy,
                    train_accuracy,
                    train_evaluation["loss"] if train_evaluation is not None else "",
                    train_elapsed,
                    train_eval_elapsed,
                    val_elapsed,
                    epoch_elapsed,
                    learning_rate,
                ]
                + [
                    validation["per_class_accuracy"][name]["accuracy"]
                    if validation is not None
                    else ""
                    for name in class_names
                ]
            )

        if validation is not None and validation["accuracy"] > best_val_accuracy:
            best_val_accuracy = validation["accuracy"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "seed": seed,
                    "factor": factor,
                    "training_label_mode": label_mode,
                    "random_label_seed": random_label_seed,
                    "random_train_labels_path": (
                        str(random_labels_path)
                        if random_labels_path is not None
                        else None
                    ),
                    "train_sample_count": int(len(train_indices)),
                    "full_train_sample_count": int(len(full_train_indices)),
                    "train_subset_path": (
                        str(train_subset_path)
                        if train_subset_path is not None
                        else None
                    ),
                    "train_subset_seed": train_subset_seed,
                    "training_metrics": epoch_training_metrics,
                    "class_values": saved_class_values,
                    "class_names": class_names,
                    "split_path": str(split_config["path"]),
                    "validation_metrics": validation,
                    "runtime_estimate": runtime_estimate,
                },
                checkpoint_dir / "best_model.pt",
            )

        if target_reached:
            reached_target_epoch = epoch
            print(
                f"Reached train_accuracy={reported_train_accuracy:.4f}% "
                f"at epoch {epoch}; stopping."
            )
            break

    torch.save(
        {
            "epoch": last_epoch,
            "model_state_dict": model.state_dict(),
            "config": config,
            "seed": seed,
            "factor": factor,
            "training_label_mode": label_mode,
            "random_label_seed": random_label_seed,
            "random_train_labels_path": (
                str(random_labels_path) if random_labels_path is not None else None
            ),
            "train_sample_count": int(len(train_indices)),
            "full_train_sample_count": int(len(full_train_indices)),
            "train_subset_path": (
                str(train_subset_path) if train_subset_path is not None else None
            ),
            "train_subset_seed": train_subset_seed,
            "training_metrics": last_training_metrics,
            "class_values": saved_class_values,
            "class_names": class_names,
            "split_path": str(split_config["path"]),
            "runtime_estimate": runtime_estimate,
        },
        checkpoint_dir / "last_model.pt",
    )

    best_checkpoint = torch.load(
        checkpoint_dir / "best_model.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(best_checkpoint["model_state_dict"])
    final_validation = best_checkpoint["validation_metrics"]
    metrics = {
        "factor": factor,
        "training_label_mode": label_mode,
        "random_label_seed": random_label_seed,
        "random_train_labels_path": (
            str(random_labels_path) if random_labels_path is not None else None
        ),
        "train_sample_count": int(len(train_indices)),
        "full_train_sample_count": int(len(full_train_indices)),
        "train_subset_path": (
            str(train_subset_path) if train_subset_path is not None else None
        ),
        "train_subset_seed": train_subset_seed,
        "class_values": saved_class_values,
        "class_names": class_names,
        "seed": seed,
        "split_path": str(split_config["path"]),
        "best_epoch": best_epoch,
        "last_epoch": last_epoch,
        "target_train_accuracy": target_train_accuracy,
        "reached_target_epoch": reached_target_epoch,
        "best_training_metrics": best_checkpoint.get("training_metrics"),
        "last_training_metrics": last_training_metrics,
        "validation": final_validation,
        "test": None,
        "runtime_estimate": runtime_estimate,
    }

    test_loader = build_loader(
        images,
        test_indices,
        class_indices,
        eval_batch_size,
        loader_config["num_workers"],
        loader_config["pin_memory"] and device.type == "cuda",
        False,
        seed,
    )
    metrics["test"] = evaluate_model(
        model,
        test_loader,
        criterion,
        device,
        mean,
        std,
        class_names,
        label="Final test",
        progress_interval=progress_interval,
        head_sizes=head_sizes,
    )
    print(f"Final test accuracy: {metrics['test']['accuracy']:.2f}%")

    metrics_path = log_dir / "final_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
    project_root = Path(__file__).resolve().parents[3]
    exporter_path = project_root / "scripts" / "export_3dshapes_results.py"
    results_dir = Path(
        output_config.get(
            "results_dir", Path("results") / config["experiment_name"]
        )
    )
    subprocess.run(
        [
            sys.executable,
            str(exporter_path),
            "--metrics",
            str(metrics_path),
            "--training-log",
            str(log_path),
            "--output-dir",
            str(results_dir),
        ],
        cwd=project_root,
        check=True,
    )
    print(f"Best validation accuracy: {final_validation['accuracy']:.2f}%")
    print(f"Metrics saved to {metrics_path}")
    print(f"Results exported to {results_dir}")


if __name__ == "__main__":
    main()