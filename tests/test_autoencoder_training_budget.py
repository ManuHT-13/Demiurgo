import csv

import h5py
import numpy as np

from demiurgo.training import train_3dshapes_autoencoder as trainer


def test_training_uses_validation_subset_stops_early_and_scores_full_validation(
    tmp_path, monkeypatch
):
    h5_path = tmp_path / "tiny_shapes.h5"
    with h5py.File(h5_path, "w") as h5_file:
        h5_file.create_dataset(
            "images",
            data=np.zeros((20, 64, 64, 3), dtype=np.uint8),
        )

    validation_losses = iter((1.0, 1.1, 1.2, 0.9))
    monkeypatch.setattr(trainer, "train_one_epoch", lambda *args, **kwargs: 0.5)
    monkeypatch.setattr(
        trainer,
        "evaluate",
        lambda *args, **kwargs: next(validation_losses),
    )
    config = {
        "data": {
            "h5_path": str(h5_path),
            "split": {
                "path": str(tmp_path / "split.npz"),
                "train": 0.6,
                "val": 0.2,
                "test": 0.2,
            },
            "loader": {"batch_size": 2, "num_workers": 0, "pin_memory": False},
        },
        "model": {"latent_dim": 64},
        "training": {
            "epochs": 10,
            "learning_rate": 0.001,
            "seed": 42,
            "device": "cpu",
            "validation_sample_size": 2,
            "validation_subset_seed": 43,
            "evaluate_full_validation_at_end": True,
            "early_stopping_patience": 2,
            "progress_interval_batches": 1,
            "reconstruction_count": 1,
        },
        "output": {
            "checkpoints_dir": str(tmp_path / "checkpoints"),
            "logs_dir": str(tmp_path / "logs"),
            "results_dir": str(tmp_path / "results"),
        },
    }

    summary = trainer.run_training(config)

    assert summary["epochs_completed"] == 3
    assert summary["stopped_early"] is True
    assert summary["best_epoch"] == 1
    assert summary["validation_samples_per_epoch"] == 2
    assert summary["full_validation_samples"] == 4
    assert summary["full_validation_loss"] == 0.9
    with open(summary["training_log"], newline="", encoding="utf-8") as log_file:
        assert len(list(csv.reader(log_file))) == 4
