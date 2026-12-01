"""Train SimCLR with a ResNet-18 on unlabeled 3D Shapes images.

Example:
    python src/demiurgo/training/train_simclr.py --config configs/config_3dshapes_simclr.yaml
"""

import argparse
import csv
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from demiurgo.data.augmentations import SimCLRAugmentation
from demiurgo.data.shapes3d import load_images_uint8
from demiurgo.models.simclr import SimCLR, nt_xent_loss
from demiurgo.training.train_3dshapes_autoencoder import (
    InMemoryImagesOnlyDataset,
    inspect_image_dataset,
    load_config,
    load_or_create_unsupervised_split,
    select_split_indices,
    select_train_indices,
)
from demiurgo.utils.seed import set_seed


def build_scheduler(
    optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay, stepped once per batch."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def run_epoch(
    model: SimCLR,
    loader: DataLoader,
    augmentation: SimCLRAugmentation,
    generator: torch.Generator,
    mean: torch.Tensor,
    std: torch.Tensor,
    temperature: float,
    device: torch.device,
    use_amp: bool,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LambdaLR | None = None,
    scaler: torch.amp.GradScaler | None = None,
    max_batches: int | None = None,
    progress_interval_batches: int = 100,
) -> tuple[float, float]:
    """Run one training epoch, or a validation pass when optimizer is None."""
    training = optimizer is not None
    model.train(training)
    label = "Train" if training else "Validation"
    loss_sum = torch.zeros((), device=device)
    accuracy_sum = torch.zeros((), device=device)
    batch_count = 0
    total_batches = len(loader) if max_batches is None else min(max_batches, len(loader))
    started_at = time.perf_counter()

    for images in itertools.islice(loader, max_batches):
        images = images.to(device, non_blocking=True)
        views = [augmentation(images, generator) for _ in range(2)]
        # Both views share one forward pass, so BatchNorm sees them together.
        inputs = (torch.cat(views) - mean) / std
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                _, projections = model(inputs)
            first, second = projections.chunk(2)
            loss, accuracy = nt_xent_loss(first, second, temperature)

        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        # Every batch has the same size because the loaders drop the last one.
        loss_sum += loss.detach()
        accuracy_sum += accuracy
        batch_count += 1
        if batch_count % progress_interval_batches == 0 or batch_count == total_batches:
            print(
                f"{label} batch {batch_count}/{total_batches}: "
                f"nt_xent={loss.item():.4f}, "
                f"elapsed={time.perf_counter() - started_at:.1f}s",
                flush=True,
            )

    mean_loss = loss_sum.item() / batch_count
    if not math.isfinite(mean_loss):
        raise FloatingPointError(f"{label} contrastive loss is not finite")
    return mean_loss, 100.0 * accuracy_sum.item() / batch_count


def run_training(config: dict, smoke: bool = False) -> dict:
    data_config = config["data"]
    loader_config = data_config["loader"]
    model_config = config["model"]
    training_config = config["training"]
    output_config = config["output"]
    h5_path = Path(data_config["h5_path"])
    if not h5_path.is_file():
        raise FileNotFoundError(f"3D Shapes HDF5 file not found: {h5_path}")

    seed = int(training_config["seed"])
    set_seed(seed)
    device_name = training_config.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    augmentation = SimCLRAugmentation(**config["augmentation"])
    temperature = float(training_config["temperature"])

    sample_count = inspect_image_dataset(h5_path)
    split_config = data_config["split"]
    splits = load_or_create_unsupervised_split(
        split_config["path"],
        sample_count,
        int(split_config.get("seed", seed)),
        float(split_config["train"]),
        float(split_config["val"]),
        float(split_config["test"]),
    )
    train_indices = select_train_indices(splits["train"], training_config, seed)
    val_indices = select_split_indices(
        splits["val"],
        training_config.get("validation_sample_size"),
        int(training_config.get("validation_subset_seed", seed + 1)),
        "validation",
    )
    batch_size = int(loader_config["batch_size"])
    if batch_size < 2 or min(train_indices.size, val_indices.size) < batch_size:
        raise ValueError(
            "batch_size must be at least 2 and no larger than either split"
        )

    # Only the images used here are loaded, so from this point the indices are
    # positions in the loaded tensor, not in the HDF5 file.
    loaded_indices = np.union1d(train_indices, val_indices)
    train_indices = np.searchsorted(loaded_indices, train_indices)
    val_indices = np.searchsorted(loaded_indices, val_indices)

    print(f"Loading unlabeled images from {h5_path}", flush=True)
    images = load_images_uint8(
        h5_path,
        max_available_fraction=float(
            data_config.get("max_available_ram_fraction", 0.6)
        ),
        indices=loaded_indices,
    )
    loader_options = {
        "batch_size": batch_size,
        "num_workers": int(loader_config.get("num_workers", 0)),
        "pin_memory": bool(
            loader_config.get("pin_memory", True) and device.type == "cuda"
        ),
        # A constant batch size keeps the number of negatives constant.
        "drop_last": True,
    }
    train_loader = DataLoader(
        InMemoryImagesOnlyDataset(images, train_indices),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        **loader_options,
    )
    val_loader = DataLoader(
        InMemoryImagesOnlyDataset(images, val_indices),
        shuffle=False,
        **loader_options,
    )

    model = SimCLR(
        projection_hidden_dim=int(model_config["projection_hidden_dim"]),
        projection_dim=int(model_config["projection_dim"]),
        small_input=bool(model_config.get("small_input", False)),
    ).to(device)
    normalization = data_config["normalization"]
    mean = torch.tensor(normalization["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(normalization["std"], device=device).view(1, 3, 1, 1)

    epochs = 1 if smoke else int(training_config["epochs"])
    max_batches = (
        int(training_config.get("smoke_max_batches", 2)) if smoke else None
    )
    steps_per_epoch = (
        len(train_loader) if max_batches is None else min(max_batches, len(train_loader))
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    scheduler = build_scheduler(
        optimizer,
        int(training_config.get("warmup_epochs", 0)) * steps_per_epoch,
        epochs * steps_per_epoch,
    )
    use_amp = bool(
        training_config.get("mixed_precision", True) and device.type == "cuda"
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    train_generator = torch.Generator(device=device).manual_seed(seed)
    val_generator = torch.Generator(device=device)
    shared = {
        "model": model,
        "augmentation": augmentation,
        "mean": mean,
        "std": std,
        "temperature": temperature,
        "device": device,
        "use_amp": use_amp,
        "max_batches": max_batches,
        "progress_interval_batches": int(
            training_config.get("progress_interval_batches", 100)
        ),
    }

    output_suffix = Path("smoke") if smoke else Path()
    checkpoint_dir = Path(output_config["checkpoints_dir"]) / output_suffix
    logs_dir = Path(output_config["logs_dir"]) / output_suffix
    results_dir = Path(output_config["results_dir"]) / output_suffix
    for directory in (checkpoint_dir, logs_dir, results_dir):
        directory.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "training_log.csv"
    best_checkpoint_path = checkpoint_dir / "best_model.pt"
    patience = training_config.get("early_stopping_patience")
    print(
        f"Training SimCLR on {device}: train={train_indices.size:,}, "
        f"validation={val_indices.size:,}, batch_size={batch_size} "
        f"({2 * batch_size - 2} negatives per view), epochs={epochs}",
        flush=True,
    )

    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    best_epoch = 0
    epochs_completed = 0
    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "train_contrastive_accuracy",
                "val_loss",
                "val_contrastive_accuracy",
                "lr",
                "epoch_time_s",
            ]
        )
        for epoch in range(1, epochs + 1):
            print(f"Starting epoch {epoch}/{epochs}", flush=True)
            started_at = time.perf_counter()
            learning_rate = optimizer.param_groups[0]["lr"]
            train_loss, train_accuracy = run_epoch(
                loader=train_loader,
                generator=train_generator,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                **shared,
            )
            # Reseeding gives the same validation views in every epoch.
            val_generator.manual_seed(seed + 1)
            val_loss, val_accuracy = run_epoch(
                loader=val_loader, generator=val_generator, **shared
            )
            elapsed = time.perf_counter() - started_at
            epochs_completed = epoch
            writer.writerow(
                [
                    epoch,
                    train_loss,
                    train_accuracy,
                    val_loss,
                    val_accuracy,
                    learning_rate,
                    elapsed,
                ]
            )
            log_file.flush()
            print(
                f"Epoch {epoch}/{epochs}: train_loss={train_loss:.4f}, "
                f"val_loss={val_loss:.4f}, "
                f"val_contrastive_accuracy={val_accuracy:.2f}%, "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_accuracy = val_accuracy
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        # Backbone alone, without the projection head.
                        "encoder_state_dict": model.encoder.state_dict(),
                        "feature_dim": model.feature_dim,
                        "best_val_loss": best_val_loss,
                        "config": config,
                        "seed": seed,
                        "split_path": str(split_config["path"]),
                    },
                    best_checkpoint_path,
                )
            elif patience is not None and epoch - best_epoch >= int(patience):
                print(f"Early stopping after {epoch} epochs.", flush=True)
                break

    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_contrastive_accuracy": best_val_accuracy,
        "epochs_completed": epochs_completed,
        "batch_size": batch_size,
        "temperature": temperature,
        "train_samples": int(train_indices.size),
        "validation_samples": len(val_loader) * batch_size,
        "seed": seed,
        "device": str(device),
        "checkpoint": str(best_checkpoint_path),
        "training_log": str(log_path),
        "smoke": smoke,
    }
    with (results_dir / "final_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/config_3dshapes_simclr.yaml")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one epoch on a few batches and save outputs separately",
    )
    args = parser.parse_args()
    summary = run_training(load_config(args.config), smoke=args.smoke)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
