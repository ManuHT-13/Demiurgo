"""Export saved 3D Shapes metrics and plots to the results directory."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from demiurgo.utils.visualization import plot_confusion_matrix


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as source:
        return json.load(source)


def plot_training_curves(
    log_path: Path, output_path: Path, training_label_mode: str
) -> None:
    with log_path.open("r", newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))

    epochs = [int(row["epoch"]) for row in rows]
    train_loss = [float(row["train_loss"]) for row in rows]
    train_accuracy = [float(row["train_accuracy"]) for row in rows]
    # Epochs without validation leave these columns empty.
    val_rows = [row for row in rows if row["val_loss"]]
    val_epochs = [int(row["epoch"]) for row in val_rows]
    val_loss = [float(row["val_loss"]) for row in val_rows]
    val_accuracy = [float(row["val_accuracy"]) for row in val_rows]

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    train_label = "Train (random labels)" if training_label_mode == "random_train" else "Train"
    validation_label = "Validation (correct labels)"
    axes[0].plot(epochs, train_loss, marker="o", label=train_label)
    axes[0].plot(val_epochs, val_loss, marker="o", label=validation_label)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_title("Training and validation loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_accuracy, marker="o", label=train_label)
    axes[1].plot(val_epochs, val_accuracy, marker="o", label=validation_label)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_title("Training and validation accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_class_accuracy(metrics: dict, output_path: Path) -> None:
    class_names = metrics["class_names"]
    validation = metrics["validation"]["per_class_accuracy"]
    test = metrics["test"]["per_class_accuracy"]
    positions = np.arange(len(class_names))
    width = 0.36

    figure, axis = plt.subplots(figsize=(8, 5))
    validation_values = [validation[name]["accuracy"] for name in class_names]
    test_values = [test[name]["accuracy"] for name in class_names]
    axis.bar(positions - width / 2, validation_values, width, label="Validation")
    axis.bar(positions + width / 2, test_values, width, label="Test")
    axis.set_xticks(positions, class_names)
    axis.set_ylim(0, 105)
    axis.set_ylabel("Accuracy (%)")
    axis.set_title("Per-class accuracy")
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def confusion_from_perfect_class_counts(metrics: dict) -> np.ndarray | None:
    if metrics["factor"] == "all":
        return None
    class_names = metrics["class_names"]
    per_class = metrics["test"]["per_class_accuracy"]
    confusion = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    for class_index, class_name in enumerate(class_names):
        class_metrics = per_class[class_name]
        if class_metrics["correct"] != class_metrics["support"]:
            return None
        confusion[class_index, class_index] = class_metrics["support"]
    return confusion


def write_classification_report(metrics: dict, output_path: Path) -> None:
    label_mode = metrics.get("training_label_mode", "correct")
    regime_name = (
        "supervised with random training labels"
        if label_mode == "random_train"
        else "supervised with correct labels"
    )
    lines = [
        f"3D Shapes {regime_name} ResNet-18 classification report",
        f"Factor: {metrics['factor']}",
        f"Training label mode: {label_mode}",
        f"Seed: {metrics['seed']}",
        f"Best epoch: {metrics['best_epoch']}",
        "",
        f"Validation accuracy: {metrics['validation']['accuracy']:.2f}% "
        f"({metrics['validation']['correct']}/{metrics['validation']['support']})",
        f"Validation loss: {metrics['validation']['loss']:.8f}",
        "",
        f"Test accuracy: {metrics['test']['accuracy']:.2f}% "
        f"({metrics['test']['correct']}/{metrics['test']['support']})",
        f"Test loss: {metrics['test']['loss']:.8f}",
        "",
        "Per-class metrics",
        "class,validation_accuracy,validation_correct,validation_support,"
        "test_accuracy,test_correct,test_support",
    ]
    for class_name in metrics["class_names"]:
        validation = metrics["validation"]["per_class_accuracy"][class_name]
        test = metrics["test"]["per_class_accuracy"][class_name]
        lines.append(
            f"{class_name},{validation['accuracy']:.2f}%,"
            f"{validation['correct']},{validation['support']},"
            f"{test['accuracy']:.2f}%,{test['correct']},{test['support']}"
        )

    if confusion_from_perfect_class_counts(metrics) is not None:
        lines.extend(
            [
                "",
                "The test confusion matrix is diagonal because every saved "
                "per-class correct count equals its support. It was reconstructed "
                "from saved aggregate metrics; test inference was not rerun.",
            ]
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_results(metrics_path: Path, log_path: Path, output_dir: Path) -> None:
    metrics = load_json(metrics_path)
    if metrics.get("test") is None:
        raise ValueError("Final test metrics are missing; refusing to publish results")
    if not log_path.is_file():
        raise FileNotFoundError(f"Training log not found: {log_path}")

    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "final_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(log_path, output_dir / "training_log.csv")
    plot_training_curves(
        log_path,
        figures_dir / "training_curves.png",
        metrics.get("training_label_mode", "correct"),
    )
    plot_class_accuracy(metrics, figures_dir / "class_accuracy.png")
    write_classification_report(metrics, figures_dir / "classification_report.txt")

    confusion = confusion_from_perfect_class_counts(metrics)
    if confusion is not None:
        plot_confusion_matrix(
            confusion,
            metrics["class_names"],
            figures_dir / "confusion_matrix.png",
            normalize=True,
        )
    elif metrics["factor"] != "all":
        print(
            "Skipped confusion matrix: saved per-class aggregates do not reveal "
            "off-diagonal counts."
        )

    print(f"Results exported to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("runs/3dshapes_resnet18_supervised_shape/logs/final_metrics.json"),
    )
    parser.add_argument(
        "--training-log",
        type=Path,
        default=Path("runs/3dshapes_resnet18_supervised_shape/logs/training_log.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/3dshapes_resnet18_supervised_shape"),
    )
    args = parser.parse_args()
    export_results(args.metrics, args.training_log, args.output_dir)


if __name__ == "__main__":
    main()