"""Train a convolutional autoencoder on unlabeled 3D Shapes images."""

import argparse
import csv
import itertools
import json
import os
import tempfile
import time
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")

import numpy as np
import torch
import yaml
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader, Dataset

from demiurgo.data.shapes3d import load_images_uint8, load_or_create_train_subset
from demiurgo.models.conv_autoencoder import ConvAutoencoder64
from demiurgo.utils.seed import set_seed


def load_config(config_path: str | Path) -> dict:
    with Path(config_path).open("r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def inspect_image_dataset(h5_path: str | Path) -> int:
    """Validate the image array without reading or inspecting factor labels."""
    with h5py.File(h5_path, "r") as h5_file:
        if "images" not in h5_file:
            raise ValueError("Expected an HDF5 dataset named 'images'")
        images = h5_file["images"]
        if len(images.shape) != 4 or images.shape[1:] != (64, 64, 3):
            raise ValueError(
                f"Expected images with shape (N, 64, 64, 3), got {images.shape}"
            )
        if images.dtype != np.dtype("uint8"):
            raise ValueError(f"Expected uint8 images, got {images.dtype}")
        return int(images.shape[0])


class InMemoryImagesOnlyDataset(Dataset):
    """Return normalized images from a shared CPU uint8 tensor without labels."""

    def __init__(self, images: torch.Tensor, indices: np.ndarray) -> None:
        if images.dtype != torch.uint8 or images.ndim != 4 or images.shape[-1] != 3:
            raise ValueError("images must be a uint8 tensor with shape (N, H, W, 3)")
        self.images = images
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int) -> torch.Tensor:
        sample_index = int(self.indices[item])
        image = self.images[sample_index].permute(2, 0, 1)
        return image.to(torch.float32).div_(255.0)


def load_or_create_unsupervised_split(
    split_path: str | Path,
    sample_count: int,
    seed: int,
    train_fraction: float,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, np.ndarray]:
    """Create or load an unstratified split based only on sample indices."""
    fractions = (train_fraction, val_fraction, test_fraction)
    if any(fraction <= 0 or fraction >= 1 for fraction in fractions):
        raise ValueError("Each split fraction must be strictly between zero and one")
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("Train, validation, and test fractions must sum to one")
    if sample_count < 3:
        raise ValueError("At least three images are required for the data split")

    split_path = Path(split_path)
    metadata = {
        "mode": "unstratified_image_only",
        "seed": int(seed),
        "fractions": list(fractions),
        "sample_count": int(sample_count),
    }

    if split_path.exists():
        with np.load(split_path, allow_pickle=False) as archive:
            saved_metadata = json.loads(str(archive["metadata"].item()))
            keys = set(metadata)
            if "factor" in saved_metadata:  # supervised split, only indices are used
                keys.remove("mode")
            if any(saved_metadata.get(key) != metadata[key] for key in keys):
                raise ValueError(
                    f"Existing split metadata does not match this run: {split_path}"
                )
            splits = {
                name: archive[name].astype(np.int64, copy=True)
                for name in ("train", "val", "test")
            }
    else:
        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(sample_count)
        train_end = int(round(sample_count * train_fraction))
        val_end = train_end + int(round(sample_count * val_fraction))
        if min(train_end, val_end - train_end, sample_count - val_end) < 1:
            raise ValueError("Every split must contain at least one image")
        splits = {
            "train": shuffled[:train_end],
            "val": shuffled[train_end:val_end],
            "test": shuffled[val_end:],
        }

        split_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=split_path.parent,
                prefix=f"{split_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                np.savez(
                    temporary_file,
                    **splits,
                    metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                )
            os.replace(temporary_path, split_path)
            temporary_path = None
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    combined = np.concatenate([splits[name] for name in ("train", "val", "test")])
    if (
        combined.size != sample_count
        or np.unique(combined).size != sample_count
        or combined.min() < 0
        or combined.max() >= sample_count
        or any(splits[name].size == 0 for name in ("train", "val", "test"))
    ):
        raise ValueError("Saved split is incomplete or contains invalid image indices")
    return splits


def select_split_indices(
    indices: np.ndarray,
    sample_count: int | None,
    seed: int,
    split_name: str,
) -> np.ndarray:
    """Select a reproducible subset from one split without using factor labels."""
    indices = np.asarray(indices, dtype=np.int64)
    if sample_count is None:
        return indices.copy()
    sample_count = int(sample_count)
    if sample_count < 1 or sample_count > indices.size:
        raise ValueError(
            f"{split_name}_sample_size must be in [1, {indices.size}]"
        )
    if sample_count == indices.size:
        return indices.copy()
    rng = np.random.default_rng(seed)
    return rng.choice(indices, size=sample_count, replace=False).astype(
        np.int64, copy=False
    )


def select_train_indices(
    split_train_indices: np.ndarray, training_config: dict, seed: int
) -> np.ndarray:
    """Use the shared sample file if configured, otherwise sample in memory."""
    subset_path = training_config.get("train_subset_path")
    if subset_path is None:
        return select_split_indices(
            split_train_indices,
            training_config.get("train_sample_size"),
            int(training_config.get("train_subset_seed", seed)),
            "train",
        )
    return load_or_create_train_subset(
        subset_path,
        split_train_indices,
        sample_count=int(training_config["train_sample_size"]),
        seed=int(training_config.get("subset_seed", seed)),
    )


def build_loaders(
    images: torch.Tensor,
    splits: dict[str, np.ndarray],
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    """Build image-only loaders; factor labels are not returned by the Dataset."""
    train_dataset = InMemoryImagesOnlyDataset(images, splits["train"])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
    val_loader = build_validation_loader(
        images, splits["val"], batch_size, num_workers, pin_memory
    )
    return train_loader, val_loader


def build_validation_loader(
    images: torch.Tensor,
    indices: np.ndarray,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    dataset = InMemoryImagesOnlyDataset(images, indices)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def train_one_epoch(
    model: ConvAutoencoder64,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int | None = None,
    progress_interval_batches: int = 100,
) -> float:
    if progress_interval_batches < 1:
        raise ValueError("progress_interval_batches must be at least one")
    model.train()
    loss_sum = 0.0
    sample_count = 0
    batches = loader if max_batches is None else itertools.islice(loader, max_batches)
    total_batches = len(loader) if max_batches is None else min(max_batches, len(loader))
    started_at = time.perf_counter()
    for batch_number, images in enumerate(batches, start=1):
        images = images.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(images), images)
        if not torch.isfinite(loss):
            raise FloatingPointError("Training reconstruction loss is not finite")
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.detach()) * images.size(0)
        sample_count += images.size(0)
        if (
            batch_number == 1
            or batch_number % progress_interval_batches == 0
            or batch_number == total_batches
        ):
            elapsed = time.perf_counter() - started_at
            print(
                f"Train batch {batch_number}/{total_batches}: "
                f"mse={float(loss.detach()):.6f}, elapsed={elapsed:.1f}s",
                flush=True,
            )
    if sample_count == 0:
        raise ValueError("Training loader yielded no images")
    return loss_sum / sample_count


@torch.no_grad()
def evaluate(
    model: ConvAutoencoder64,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
    progress_interval_batches: int = 100,
) -> float:
    if progress_interval_batches < 1:
        raise ValueError("progress_interval_batches must be at least one")
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    batches = loader if max_batches is None else itertools.islice(loader, max_batches)
    total_batches = len(loader) if max_batches is None else min(max_batches, len(loader))
    started_at = time.perf_counter()
    for batch_number, images in enumerate(batches, start=1):
        images = images.to(device, non_blocking=True)
        loss = torch.nn.functional.mse_loss(model(images), images)
        if not torch.isfinite(loss):
            raise FloatingPointError("Validation reconstruction loss is not finite")
        loss_sum += float(loss) * images.size(0)
        sample_count += images.size(0)
        if (
            batch_number == 1
            or batch_number % progress_interval_batches == 0
            or batch_number == total_batches
        ):
            elapsed = time.perf_counter() - started_at
            print(
                f"Validation batch {batch_number}/{total_batches}: "
                f"mse={float(loss):.6f}, elapsed={elapsed:.1f}s",
                flush=True,
            )
    if sample_count == 0:
        raise ValueError("Validation loader yielded no images")
    return loss_sum / sample_count


@torch.no_grad()
def save_reconstructions(
    model: ConvAutoencoder64,
    loader: DataLoader,
    device: torch.device,
    image_count: int,
    output_path: str | Path,
) -> None:
    if image_count < 1:
        raise ValueError("image_count must be at least one")
    model.eval()
    try:
        images = next(iter(loader)).to(device, non_blocking=True)
    except StopIteration as error:
        raise ValueError("Validation loader yielded no images for visualization") from error
    images = images[:image_count]
    reconstructions = model(images)
    count = images.size(0)
    figure, axes = plt.subplots(2, count, figsize=(2 * count, 4), squeeze=False)
    for index in range(count):
        axes[0, index].imshow(images[index].cpu().permute(1, 2, 0).clamp(0, 1))
        axes[0, index].axis("off")
        axes[1, index].imshow(
            reconstructions[index].cpu().permute(1, 2, 0).clamp(0, 1)
        )
        axes[1, index].axis("off")
    axes[0, 0].set_ylabel("Original")
    axes[1, 0].set_ylabel("Reconstruction")
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def run_training(config: dict, smoke: bool = False) -> dict:
    data_config = config["data"]
    training_config = config["training"]
    output_config = config["output"]
    h5_path = Path(data_config["h5_path"])
    if not h5_path.is_file():
        raise FileNotFoundError(f"3D Shapes HDF5 file not found: {h5_path}")

    print(f"Preparing unlabeled 3D Shapes images from {h5_path}", flush=True)
    seed = int(training_config["seed"])
    set_seed(seed)
    sample_count = inspect_image_dataset(h5_path)
    image_load_started = time.perf_counter()
    images = load_images_uint8(
        h5_path,
        max_available_fraction=float(
            data_config.get("max_available_ram_fraction", 0.6)
        ),
    )
    if images.shape[0] != sample_count:
        raise ValueError(
            f"Loaded {images.shape[0]} images, expected {sample_count}"
        )
    image_load_seconds = time.perf_counter() - image_load_started
    image_memory_gib = images.numel() * images.element_size() / 1024**3
    print(
        f"Loaded {sample_count:,} uint8 images in {image_load_seconds:.1f}s "
        f"({image_memory_gib:.2f} GiB in RAM).",
        flush=True,
    )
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
    loader_splits = {**splits, "train": train_indices, "val": val_indices}

    device_name = training_config.get("device", "auto")
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    loader_config = data_config["loader"]
    train_loader, val_loader = build_loaders(
        images,
        loader_splits,
        int(loader_config["batch_size"]),
        int(loader_config.get("num_workers", 0)),
        bool(loader_config.get("pin_memory", True) and device.type == "cuda"),
        seed,
    )
    evaluate_full_validation = bool(
        training_config.get("evaluate_full_validation_at_end", True)
    )
    full_val_loader = None
    if (
        not smoke
        and evaluate_full_validation
        and val_indices.size < splits["val"].size
    ):
        full_val_loader = build_validation_loader(
            images,
            splits["val"],
            int(loader_config["batch_size"]),
            int(loader_config.get("num_workers", 0)),
            bool(loader_config.get("pin_memory", True) and device.type == "cuda"),
        )
    model_config = config.get("model", {})
    model = ConvAutoencoder64(latent_dim=int(model_config.get("latent_dim", 64)))
    model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(training_config.get("learning_rate", 1e-3))
    )
    progress_interval = int(training_config.get("progress_interval_batches", 100))
    if progress_interval < 1:
        raise ValueError("progress_interval_batches must be at least one")

    output_suffix = Path("smoke") if smoke else Path()
    checkpoint_dir = Path(output_config["checkpoints_dir"]) / output_suffix
    logs_dir = Path(output_config["logs_dir"]) / output_suffix
    results_dir = Path(output_config["results_dir"]) / output_suffix
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "training_log.csv"
    best_checkpoint_path = checkpoint_dir / "best_model.pt"
    epochs = 1 if smoke else int(training_config["epochs"])
    max_batches = (
        int(training_config.get("smoke_max_batches", 2)) if smoke else None
    )
    early_stopping_patience = training_config.get("early_stopping_patience")
    if early_stopping_patience is not None:
        early_stopping_patience = int(early_stopping_patience)
        if early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be at least one")
    print(
        f"Training on {device}: train={len(train_loader.dataset):,}/"
        f"{len(splits['train']):,} images ({len(train_loader):,} batches), "
        f"validation={len(val_loader.dataset):,}/{len(splits['val']):,} images "
        f"({len(val_loader):,} batches), batch_size={int(loader_config['batch_size'])}, "
        f"epochs={epochs}; progress every {progress_interval} batches.",
        flush=True,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_completed = 0
    epochs_without_improvement = 0
    stopped_early = False
    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_loss", "val_loss", "epoch_time_s"])
        log_file.flush()
        for epoch in range(1, epochs + 1):
            epochs_completed = epoch
            print(f"Starting epoch {epoch}/{epochs}", flush=True)
            started_at = time.perf_counter()
            train_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                max_batches=max_batches,
                progress_interval_batches=progress_interval,
            )
            val_loss = evaluate(
                model,
                val_loader,
                device,
                max_batches=max_batches,
                progress_interval_batches=progress_interval,
            )
            elapsed = time.perf_counter() - started_at
            writer.writerow([epoch, train_loss, val_loss, elapsed])
            log_file.flush()
            print(
                f"Epoch {epoch}/{epochs}: train_loss={train_loss:.6f}, "
                f"val_loss={val_loss:.6f}, elapsed={elapsed:.1f}s",
                flush=True,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_loss": best_val_loss,
                        "config": config,
                        "seed": seed,
                    },
                    best_checkpoint_path,
                )
            else:
                epochs_without_improvement += 1
                if (
                    early_stopping_patience is not None
                    and epochs_without_improvement >= early_stopping_patience
                ):
                    stopped_early = True
                    print(
                        f"Early stopping after {epoch} epochs: validation loss did "
                        f"not improve for {early_stopping_patience} consecutive epochs.",
                        flush=True,
                    )
                    break

    checkpoint = torch.load(
        best_checkpoint_path, map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    full_validation_loss = None
    full_validation_samples = 0
    if full_val_loader is not None:
        full_validation_loss = evaluate(
            model,
            full_val_loader,
            device,
            progress_interval_batches=progress_interval,
        )
        print(
            f"Full validation MSE: {full_validation_loss:.6f}",
            flush=True,
        )
        full_validation_samples = len(splits["val"])
    elif not smoke and val_indices.size == splits["val"].size:
        full_validation_loss = best_val_loss
        full_validation_samples = len(splits["val"])
    reconstruction_path = results_dir / "reconstructions.png"
    save_reconstructions(
        model,
        val_loader,
        device,
        int(training_config.get("reconstruction_count", 8)),
        reconstruction_path,
    )
    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "full_validation_loss": full_validation_loss,
        "validation_samples_per_epoch": len(val_loader.dataset),
        "full_validation_samples": full_validation_samples,
        "epochs_completed": epochs_completed,
        "stopped_early": stopped_early,
        "seed": seed,
        "device": str(device),
        "checkpoint": str(best_checkpoint_path),
        "training_log": str(log_path),
        "reconstructions": str(reconstruction_path),
        "smoke": smoke,
    }
    with (results_dir / "final_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/config_3dshapes_autoencoder.yaml"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run one epoch on a small number of batches and save outputs separately",
    )
    args = parser.parse_args()
    summary = run_training(load_config(args.config), smoke=args.smoke)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
