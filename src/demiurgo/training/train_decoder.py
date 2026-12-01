"""Train a ConvDecoder64 on top of a frozen, truncated ResNet-18 encoder.

The encoder weights come from ``train_3dshapes.py`` (correct or random labels)
or from ``train_simclr.py``. The config selects where the backbone is cut.

Example:
    python src/demiurgo/training/train_decoder.py --config configs/config_3dshapes_decoder.yaml
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from demiurgo.data.shapes3d import load_images_uint8, load_or_create_train_subset
from demiurgo.models.conv_decoder import ConvDecoder64
from demiurgo.models.resnet_encoder import (
    TruncatedResNetEncoder,
    encoder_output_dim,
    load_backbone,
)
from demiurgo.training.train_3dshapes_autoencoder import (
    InMemoryImagesOnlyDataset,
    build_validation_loader,
    evaluate,
    load_config,
    save_reconstructions,
    select_split_indices,
    train_one_epoch,
)
from demiurgo.utils.seed import set_seed


class FrozenEncoderReconstructor(nn.Module):
    """Images in [0, 1] -> frozen encoder -> trainable decoder."""

    def __init__(
        self,
        encoder: nn.Module,
        decoder: ConvDecoder64,
        mean: list[float],
        std: list[float],
    ) -> None:
        super().__init__()
        self.encoder = encoder.requires_grad_(False)
        self.decoder = decoder
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.encoder.eval()

    def train(self, mode: bool = True) -> "FrozenEncoderReconstructor":
        super().train(mode)
        # requires_grad=False alone would not stop BatchNorm from updating.
        self.encoder.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            latents = self.encoder((images - self.mean) / self.std)
        return self.decoder(latents)


def run_training(config: dict, smoke: bool = False) -> dict:
    data_config = config["data"]
    loader_config = data_config["loader"]
    training_config = config["training"]
    output_config = config["output"]

    encoder_path = Path(config["encoder"]["checkpoint"])
    encoder_layer = config["encoder"]["layer"]
    h5_path = Path(data_config["h5_path"])
    if not encoder_path.is_file():
        raise FileNotFoundError(
            f"Encoder checkpoint not found: {encoder_path}. Train it first "
            "with train_3dshapes.py or train_simclr.py."
        )
    if not h5_path.is_file():
        raise FileNotFoundError(f"3D Shapes HDF5 file not found: {h5_path}")

    # One subfolder per cut point, so runs do not overwrite each other.
    output_suffix = Path(encoder_layer) / ("smoke" if smoke else "")
    checkpoint_dir = Path(output_config["checkpoints_dir"]) / output_suffix
    logs_dir = Path(output_config["logs_dir"]) / output_suffix
    results_dir = Path(output_config["results_dir"]) / output_suffix
    best_checkpoint_path = checkpoint_dir / "best_model.pt"
    if best_checkpoint_path.resolve() == encoder_path.resolve():
        raise ValueError("The decoder output would overwrite the encoder checkpoint")

    seed = int(training_config["seed"])
    set_seed(seed)
    device_name = training_config.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    checkpoint = torch.load(encoder_path, map_location="cpu", weights_only=True)
    normalization = checkpoint["config"]["data"]["normalization"]
    backbone, regime = load_backbone(checkpoint)
    encoder = TruncatedResNetEncoder(backbone, encoder_layer)
    latent_dim = encoder_output_dim(encoder)
    model = FrozenEncoderReconstructor(
        encoder,
        ConvDecoder64(latent_dim),
        normalization["mean"],
        normalization["std"],
    ).to(device)

    # Same split as the encoder, so validation images were never trained on.
    with np.load(checkpoint["split_path"], allow_pickle=False) as split:
        train_indices = split["train"]
        full_val_indices = split["val"]
    if training_config.get("train_sample_size") is not None:
        train_indices = load_or_create_train_subset(
            training_config["train_subset_path"],
            train_indices,
            sample_count=int(training_config["train_sample_size"]),
            seed=int(training_config["subset_seed"]),
        )
    val_indices = select_split_indices(
        full_val_indices,
        training_config.get("validation_sample_size"),
        int(training_config.get("validation_subset_seed", seed + 1)),
        "validation",
    )

    # Only the images used here are loaded, so from this point the indices are
    # positions in the loaded tensor, not in the HDF5 file.
    loaded_indices = np.union1d(train_indices, full_val_indices)
    train_indices = np.searchsorted(loaded_indices, train_indices)
    val_indices = np.searchsorted(loaded_indices, val_indices)
    full_val_indices = np.searchsorted(loaded_indices, full_val_indices)

    print(f"Loading images from {h5_path}", flush=True)
    images = load_images_uint8(
        h5_path,
        max_available_fraction=float(
            data_config.get("max_available_ram_fraction", 0.6)
        ),
        indices=loaded_indices,
    )
    batch_size = int(loader_config["batch_size"])
    num_workers = int(loader_config.get("num_workers", 0))
    pin_memory = bool(loader_config.get("pin_memory", True) and device.type == "cuda")
    train_loader = DataLoader(
        InMemoryImagesOnlyDataset(images, train_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = build_validation_loader(
        images, val_indices, batch_size, num_workers, pin_memory
    )

    epochs = 1 if smoke else int(training_config["epochs"])
    max_batches = (
        int(training_config.get("smoke_max_batches", 2)) if smoke else None
    )
    patience = training_config.get("early_stopping_patience")
    progress_interval = int(training_config.get("progress_interval_batches", 100))
    print(
        f"Training on {device}: regime={regime}, layer={encoder_layer}, "
        f"latent_dim={latent_dim:,}, decoder_parameters="
        f"{sum(p.numel() for p in model.decoder.parameters()):,}, "
        f"train={len(train_indices):,}, validation={len(val_indices):,}, "
        f"batch_size={batch_size}, epochs={epochs}",
        flush=True,
    )

    for directory in (checkpoint_dir, logs_dir, results_dir):
        directory.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "training_log.csv"
    optimizer = torch.optim.Adam(
        model.decoder.parameters(),
        lr=float(training_config.get("learning_rate", 1e-3)),
    )
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_completed = 0
    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_loss", "val_loss", "epoch_time_s"])
        for epoch in range(1, epochs + 1):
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
            epochs_completed = epoch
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
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.decoder.state_dict(),
                        "latent_dim": latent_dim,
                        "best_val_loss": best_val_loss,
                        "encoder_checkpoint": str(encoder_path),
                        "encoder_layer": encoder_layer,
                        "encoder_regime": regime,
                        "normalization": normalization,
                        "config": config,
                        "seed": seed,
                    },
                    best_checkpoint_path,
                )
            elif patience is not None and epoch - best_epoch >= int(patience):
                print(f"Early stopping after {epoch} epochs.", flush=True)
                break

    best = torch.load(best_checkpoint_path, map_location=device, weights_only=True)
    model.decoder.load_state_dict(best["model_state_dict"])
    full_validation_loss = None
    if not smoke and len(val_indices) == len(full_val_indices):
        full_validation_loss = best_val_loss
    elif not smoke and training_config.get("evaluate_full_validation_at_end", True):
        full_val_loader = build_validation_loader(
            images, full_val_indices, batch_size, num_workers, pin_memory
        )
        full_validation_loss = evaluate(
            model,
            full_val_loader,
            device,
            progress_interval_batches=progress_interval,
        )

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
        "epochs_completed": epochs_completed,
        "encoder_checkpoint": str(encoder_path),
        "encoder_layer": encoder_layer,
        "encoder_regime": regime,
        "latent_dim": latent_dim,
        "checkpoint": str(best_checkpoint_path),
        "training_log": str(log_path),
        "reconstructions": str(reconstruction_path),
        "smoke": smoke,
    }
    with (results_dir / "final_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/config_3dshapes_decoder.yaml")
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
