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
        f"{row.get('Experiment', 'Run')}\n"
        f"s{row['Stride']} {row['Pooling']}\n"
        f"{row['Optimizer']} lr={row['Learning rate']}"
        for row in results
    ]
    optimizer_colors = {"Adam": "#2878B5", "SGD": "#E07A2D"}
    colors = [
        "#4B5563" if row["Run"] == "Baseline"
        else optimizer_colors[row["Optimizer"]]
        for row in results
    ]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(
        range(len(results)),
        [row["Validation accuracy"] for row in results],
        color=colors,
        edgecolor="white",
        linewidth=0.8,
    )
    ax.axhline(
        baseline_val_acc,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"Baseline validation: {baseline_val_acc:.2%}",
    )
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_ylabel("Validation accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Validation accuracy by architecture and optimizer learning rate")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(handles=[
        plt.Line2D([0], [0], color=optimizer_colors["Adam"], lw=8, label="Adam"),
        plt.Line2D([0], [0], color=optimizer_colors["SGD"], lw=8, label="SGD"),
        plt.Line2D([0], [0], color="#4B5563", lw=8, label="Baseline"),
    ], loc="lower right")
    fig.tight_layout()
    _save_and_show(fig, output_path)


def plot_loss_curves(baseline_history, best_history, output_path):
    epochs = range(1, len(baseline_history["train_loss"]) + 1)
    fig, (loss_ax, gap_ax) = plt.subplots(
        2,
        1,
        figsize=(10, 7),
        sharex=True,
        gridspec_kw={"height_ratios": (3, 1)},
    )
    series = [(baseline_history, "Baseline", "#2878B5")]
    if best_history is not baseline_history:
        series.append((best_history, "Best validation model", "#D1495B"))
    for history, name, color in series:
        loss_ax.plot(
            epochs,
            history["train_loss"],
            color=color,
            linestyle="--",
            marker="o",
            markersize=3,
            label=f"{name} · train",
        )
        loss_ax.plot(
            epochs,
            history["val_loss"],
            color=color,
            marker="o",
            markersize=3,
            label=f"{name} · validation",
        )
        gap = np.asarray(history["val_loss"]) - np.asarray(history["train_loss"])
        gap_ax.plot(epochs, gap, color=color, marker="o", markersize=3, label=name)
        gap_ax.fill_between(epochs, 0, gap, color=color, alpha=0.12)

    best_epoch = int(best_history.get("best_epoch", 0)) + 1
    best_val_loss = best_history["val_loss"][best_epoch - 1]
    loss_ax.axvline(best_epoch, color="#555555", linestyle=":", linewidth=1)
    loss_ax.scatter(
        [best_epoch], [best_val_loss], color="#D1495B", edgecolor="white", zorder=5
    )
    loss_ax.annotate(
        f"best validation accuracy: epoch {best_epoch}",
        xy=(best_epoch, best_val_loss),
        xytext=(8, 12),
        textcoords="offset points",
        fontsize=8,
    )
    loss_ax.set_ylabel("Label-smoothed cross-entropy")
    loss_ax.set_title("Training dynamics · cross-entropy (label smoothing = 0.05)")
    loss_ax.legend(ncol=2, frameon=False)
    loss_ax.grid(alpha=0.25)
    gap_ax.axhline(0, color="#555555", linewidth=1)
    gap_ax.set(
        xlabel="Epoch",
        ylabel="Val − train",
        xlim=(0.5, len(baseline_history["train_loss"]) + 0.5),
    )
    gap_ax.grid(alpha=0.25)
    fig.tight_layout()
    _save_and_show(fig, output_path)


def plot_learning_rate_sweep(results, output_path):
    sweep = [row for row in results if row.get("Experiment") == "Learning rate"]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"Adam": "#2878B5", "SGD": "#E07A2D"}
    for optimizer in ("Adam", "SGD"):
        rows = sorted(
            (row for row in sweep if row["Optimizer"] == optimizer),
            key=lambda row: row["Learning rate"],
        )
        if not rows:
            continue
        rates = [row["Learning rate"] for row in rows]
        accuracies = [row["Validation accuracy"] for row in rows]
        ax.plot(
            rates,
            accuracies,
            color=colors[optimizer],
            marker="o",
            linewidth=2,
            markersize=7,
            label=optimizer,
        )
        for rate, accuracy in zip(rates, accuracies):
            ax.annotate(
                f"{accuracy:.1%}",
                (rate, accuracy),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set(
        xlabel="Learning rate (log scale)",
        ylabel="Validation accuracy",
        title="Learning-rate sensitivity by optimizer",
    )
    ax.grid(which="both", alpha=0.25)
    ax.legend(title="Optimizer", frameon=False)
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
