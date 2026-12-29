from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def plot_sample_images(images, labels, class_names, output_path, count=12):
    count = min(count, len(images))
    columns = 4
    rows = (count + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(10, 2.5 * rows))
    axes = np.asarray(axes).reshape(-1)
    for index, ax in enumerate(axes):
        ax.axis("off")
        if index >= count:
            continue
        image = images[index].squeeze().cpu().numpy()
        ax.imshow(image, cmap="gray")
        ax.set_title(class_names[int(labels[index])])
    fig.tight_layout()
    _save_and_show(fig, output_path)


def plot_validation_comparison(results, baseline_val_acc, output_path):
    labels = [
        f"s{row['Stride']} {row['Pooling']}\n"
        f"{row['Optimizer']} lr={row['Learning rate']} bs={row['Batch size']}"
        for row in results
    ]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(range(len(results)), [row["Validation accuracy"] for row in results])
    ax.axhline(
        baseline_val_acc,
        color="black",
        linestyle="--",
        label=f"Baseline {baseline_val_acc:.2%}",
    )
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Validation comparison: pooling, stride, and training settings")
    ax.legend()
    fig.tight_layout()
    _save_and_show(fig, output_path)


def plot_loss_curves(baseline_history, best_history, output_path):
    epochs = range(1, len(baseline_history["train_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, baseline_history["train_loss"], "--", label="Baseline train")
    ax.plot(epochs, baseline_history["val_loss"], label="Baseline validation")
    ax.plot(epochs, best_history["train_loss"], "--", label="Best run train")
    ax.plot(epochs, best_history["val_loss"], label="Best run validation")
    ax.set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Baseline and best-run loss")
    ax.legend()
    fig.tight_layout()
    _save_and_show(fig, output_path)


def plot_confusion_matrix(matrix, class_names, output_path):
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay(matrix, display_labels=class_names).plot(
        ax=ax,
        xticks_rotation=45,
        cmap="Blues",
        colorbar=False,
    )
    ax.set_title("Best CNN: validation confusion matrix")
    fig.tight_layout()
    _save_and_show(fig, output_path)


def _save_and_show(fig, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
