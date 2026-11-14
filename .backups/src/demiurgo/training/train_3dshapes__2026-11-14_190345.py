"""Train a supervised ResNet-18 on one 3D Shapes latent factor."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from torchvision import transforms

from demiurgo.data.shapes3d import (
    FACTOR_COLUMNS,
    Shapes3DDataset,
    encode_factor_values,
    inspect_hdf5,
    load_or_create_split,
    read_factor_values,
)
from demiurgo.models.resnet import get_resnet18
from demiurgo.utils.seed import set_seed


def load_config(config_path: str | Path) -> dict:
    with Path(config_path).open("r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def seed_worker(_: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_loader(
    h5_path: str,
    indices: np.ndarray,
    class_indices: np.ndarray,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    mean: list[float],
    std: list[float],
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = Shapes3DDataset(
        h5_path,
        indices,
        class_indices,
        transform=transforms.Normalize(mean=mean, std=std),
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    use_amp: bool,
) -> tuple[float, float]:
    model.train()
    loss_sum = 0.0
    correct = 0
    sample_count = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        sample_count += labels.size(0)
        loss_sum += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()

    return loss_sum / sample_count, 100.0 * correct / sample_count


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
) -> dict:
    model.eval()
    correct_by_class = np.zeros(len(class_names), dtype=np.int64)
    support_by_class = np.zeros(len(class_names), dtype=np.int64)
    loss_sum = 0.0
    sample_count = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        predictions = logits.argmax(dim=1)
        sample_count += labels.size(0)
        loss_sum += loss.item() * labels.size(0)
        for class_index in range(len(class_names)):
            class_mask = labels == class_index
            support_by_class[class_index] += class_mask.sum().item()
            correct_by_class[class_index] += (
                (predictions == labels) & class_mask
            ).sum().item()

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
    return {
        "loss": loss_sum / sample_count,
        "accuracy": 100.0 * total_correct / sample_count,
        "correct": total_correct,
        "support": sample_count,
        "per_class_accuracy": per_class,
    }


def _limit_indices(indices: np.ndarray, maximum: int | None) -> np.ndarray:
    return indices if maximum is None else indices[:maximum]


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
        "--smoke",
        action="store_true",
        help="Train one epoch on a small train/validation subset; do not evaluate test",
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
    if factor not in FACTOR_COLUMNS:
        raise ValueError(f"factor must be one of {FACTOR_COLUMNS}")
    if config["model"].get("pretrained", False):
        raise ValueError("3D Shapes experiments require ResNet-18 initialized from scratch")

    factor_values = read_factor_values(h5_path, factor)
    class_values, class_indices = encode_factor_values(factor_values)
    class_names = [f"{factor}={value:g}" for value in class_values]
    split_config = data_config["split"]
    splits = load_or_create_split(
        split_path=split_config["path"],
        class_indices=class_indices,
        class_values=class_values,
        factor=factor,
        seed=training_config["seed"],
        train_fraction=split_config["train"],
        val_fraction=split_config["val"],
        test_fraction=split_config["test"],
    )

    train_smoke_count = data_config["smoke_train_samples"] if args.smoke else None
    val_smoke_count = data_config["smoke_val_samples"] if args.smoke else None
    train_indices = _limit_indices(splits["train"], train_smoke_count)
    val_indices = _limit_indices(splits["val"], val_smoke_count)
    if not train_indices.size or not val_indices.size:
        raise ValueError("Training and validation splits must not be empty")

    seed = int(training_config["seed"])
    set_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(
        f"Samples: train={len(train_indices)}, val={len(val_indices)}, "
        f"test={len(splits['test'])} (test is held out until final evaluation)"
    )

    loader_config = data_config["loader"]
    normalization = data_config["normalization"]
    train_loader = build_loader(
        str(h5_path),
        train_indices,
        class_indices,
        loader_config["batch_size"],
        loader_config["num_workers"],
        loader_config["pin_memory"] and device.type == "cuda",
        normalization["mean"],
        normalization["std"],
        True,
        seed,
    )
    val_loader = build_loader(
        str(h5_path),
        val_indices,
        class_indices,
        loader_config["batch_size"],
        loader_config["num_workers"],
        loader_config["pin_memory"] and device.type == "cuda",
        normalization["mean"],
        normalization["std"],
        False,
        seed,
    )

    model = get_resnet18(num_classes=len(class_values), pretrained=False).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=training_config["learning_rate"],
        momentum=training_config["momentum"],
        weight_decay=training_config["weight_decay"],
    )
    epochs = 1 if args.smoke else int(training_config["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = bool(training_config["mixed_precision"] and device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    output_config = config["output"]
    checkpoint_dir = Path(output_config["checkpoints_dir"])
    log_dir = Path(output_config["logs_dir"])
    if args.smoke:
        checkpoint_dir = checkpoint_dir / "smoke"
        log_dir = log_dir / "smoke"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "training_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "train_accuracy",
                "val_loss",
                "val_accuracy",
                "train_time_s",
                "val_time_s",
                "epoch_time_s",
                "lr",
            ]
        )

    best_val_accuracy = -1.0
    best_epoch = 0
    last_epoch = 0
    training_started = time.perf_counter()
    max_runtime_seconds = training_config.get("max_runtime_minutes", 60) * 60
    last_train_time = 0.0
    last_val_time = 0.0
    for epoch in range(1, epochs + 1):
        elapsed_before_epoch = time.perf_counter() - training_started
        if not args.smoke and epoch > 1 and elapsed_before_epoch >= max_runtime_seconds:
            print(
                f"Runtime budget reached ({max_runtime_seconds / 60:.0f} minutes); "
                "stopping before the next epoch."
            )
            break

        synchronize_device(device)
        train_started = time.perf_counter()
        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler, use_amp
        )
        synchronize_device(device)
        train_elapsed = time.perf_counter() - train_started

        val_started = time.perf_counter()
        validation = evaluate_model(model, val_loader, criterion, device, class_names)
        synchronize_device(device)
        val_elapsed = time.perf_counter() - val_started
        epoch_elapsed = train_elapsed + val_elapsed
        last_train_time = train_elapsed
        last_val_time = val_elapsed
        last_epoch = epoch
        scheduler.step()
        learning_rate = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch}/{epochs}: train_loss={train_loss:.4f}, "
            f"train_accuracy={train_accuracy:.2f}%, "
            f"val_accuracy={validation['accuracy']:.2f}%, "
            f"train_time={train_elapsed:.1f}s, val_time={val_elapsed:.1f}s"
        )
        with log_path.open("a", newline="", encoding="utf-8") as log_file:
            csv.writer(log_file).writerow(
                [
                    epoch,
                    train_loss,
                    train_accuracy,
                    validation["loss"],
                    validation["accuracy"],
                    train_elapsed,
                    val_elapsed,
                    epoch_elapsed,
                    learning_rate,
                ]
            )

        if validation["accuracy"] > best_val_accuracy:
            best_val_accuracy = validation["accuracy"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "seed": seed,
                    "factor": factor,
                    "class_values": class_values.tolist(),
                    "class_names": class_names,
                    "split_path": str(split_config["path"]),
                    "validation_metrics": validation,
                },
                checkpoint_dir / "best_model.pt",
            )

    torch.save(
        {
            "epoch": last_epoch,
            "model_state_dict": model.state_dict(),
            "config": config,
            "seed": seed,
            "factor": factor,
            "class_values": class_values.tolist(),
            "class_names": class_names,
            "split_path": str(split_config["path"]),
        },
        checkpoint_dir / "last_model.pt",
    )

    best_checkpoint = torch.load(
        checkpoint_dir / "best_model.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(best_checkpoint["model_state_dict"])
    final_validation = evaluate_model(model, val_loader, criterion, device, class_names)
    metrics = {
        "factor": factor,
        "class_values": class_values.tolist(),
        "class_names": class_names,
        "seed": seed,
        "split_path": str(split_config["path"]),
        "best_epoch": best_epoch,
        "validation": final_validation,
        "test": None,
        "smoke_test": bool(args.smoke),
    }

    if args.smoke:
        estimated_train_time = last_train_time * (
            len(splits["train"]) / len(train_indices)
        )
        estimated_val_time = last_val_time * (len(splits["val"]) / len(val_indices))
        estimated_epoch_time = estimated_train_time + estimated_val_time
        estimated_total_time = estimated_epoch_time * int(training_config["epochs"])
        metrics["runtime_estimate"] = {
            "measured_smoke_train_seconds": last_train_time,
            "measured_smoke_validation_seconds": last_val_time,
            "estimated_full_train_seconds_per_epoch": estimated_train_time,
            "estimated_full_validation_seconds_per_epoch": estimated_val_time,
            "estimated_full_epoch_seconds": estimated_epoch_time,
            "estimated_configured_training_seconds": estimated_total_time,
            "configured_epochs": int(training_config["epochs"]),
            "max_runtime_minutes": max_runtime_seconds / 60,
        }
        print(
            f"Estimated full train+validation epoch: {estimated_epoch_time / 60:.2f} min; "
            f"{training_config['epochs']} epochs: {estimated_total_time / 60:.1f} min."
        )

    if not args.smoke:
        test_loader = build_loader(
            str(h5_path),
            splits["test"],
            class_indices,
            loader_config["batch_size"],
            loader_config["num_workers"],
            loader_config["pin_memory"] and device.type == "cuda",
            normalization["mean"],
            normalization["std"],
            False,
            seed,
        )
        metrics["test"] = evaluate_model(
            model, test_loader, criterion, device, class_names
        )
        print(f"Final test accuracy: {metrics['test']['accuracy']:.2f}%")

    metrics_path = log_dir / "final_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
    print(f"Best validation accuracy: {final_validation['accuracy']:.2f}%")
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()