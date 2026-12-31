from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.decomposition import PCA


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


def plot_quantum_comparison(results, output_path):
    if not results:
        raise ValueError("At least one quantum comparison result is required")
    labels = [row["Variant"] for row in results]
    colors = ["#4B5563" if label == "Classical CNN" else "#2878B5" for label in labels]
    positions = np.arange(len(results))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    panels = (
        ("Validation accuracy", "Accuracy", "Validation accuracy"),
        ("Training time (seconds)", "Training time (seconds)", "Training time"),
        ("Validation inference (seconds)", "Inference time (seconds)", "Inference time"),
    )
    for ax, (key, ylabel, title) in zip(axes, panels):
        values = [row[key] for row in results]
        ax.bar(positions, values, color=colors, edgecolor="white")
        ax.set_xticks(positions, labels, rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        for index, value in enumerate(values):
            label = f"{value:.2%}" if key == "Validation accuracy" else f"{value:.1f}s"
            ax.annotate(
                label,
                (index, value),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    fig.suptitle("Classical CNN vs. hybrid quantum simulations")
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


def plot_confident_errors(
    images, targets, predictions, confidences, class_names, mean, std, output_path
):
    count = len(images)
    if count == 0:
        raise ValueError("At least one misclassified image is required")
    columns = min(4, count)
    rows = (count + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.2 * rows))
    axes = np.asarray(axes).reshape(-1)
    for index, ax in enumerate(axes):
        ax.axis("off")
        if index >= count:
            continue
        image = _to_grayscale(images[index]) * std + mean
        ax.imshow(np.clip(image, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(
            f"True: {class_names[int(targets[index])]}\n"
            f"Pred: {class_names[int(predictions[index])]} "
            f"({confidences[index]:.1%})"
        )
    fig.suptitle("Most confident validation mistakes")
    fig.tight_layout()
    _save_and_show(fig, output_path)


def plot_calibration(bins, expected_calibration_error, output_path):
    populated = [item for item in bins if item["count"]]
    fig, (reliability_ax, count_ax) = plt.subplots(
        2, 1, figsize=(7, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    reliability_ax.plot([0, 1], [0, 1], "--", color="#6B7280", label="Perfect calibration")
    if populated:
        reliability_ax.plot(
            [item["confidence"] for item in populated],
            [item["accuracy"] for item in populated],
            "o-",
            color="#2878B5",
            label="CNN",
        )
    reliability_ax.set(
        ylabel="Fraction correct",
        title=f"Validation confidence calibration · ECE={expected_calibration_error:.4f}",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    reliability_ax.grid(alpha=0.25)
    reliability_ax.legend(frameon=False)
    count_ax.bar(
        [item["lower"] for item in bins],
        [item["count"] for item in bins],
        width=1 / len(bins),
        align="edge",
        color="#8BB9D8",
        edgecolor="white",
    )
    count_ax.set(xlabel="Mean predicted confidence", ylabel="Examples")
    count_ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save_and_show(fig, output_path)


def plot_robustness(results, output_path):
    groups = {}
    for row in results:
        if row["corruption"] == "clean":
            continue
        groups.setdefault(row["corruption"], []).append(row)
    units = {
        "gaussian_noise": "Noise standard deviation (pixel range)",
        "rotation_degrees": "Rotation (degrees)",
        "horizontal_translation": "Horizontal shift (image-width fraction)",
    }
    clean_accuracy = next(row["accuracy"] for row in results if row["corruption"] == "clean")
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4), squeeze=False)
    for ax, (corruption, rows) in zip(axes[0], groups.items()):
        severities = [row["severity"] for row in rows]
        accuracies = [row["accuracy"] for row in rows]
        ax.plot(severities, accuracies, marker="o", linewidth=2, color="#2878B5")
        ax.axhline(clean_accuracy, color="#4B5563", linestyle="--", label="Clean")
        ax.set(
            xlabel=units[corruption],
            ylabel="Test accuracy",
            title=corruption.replace("_", " ").title(),
            ylim=(0, 1),
        )
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("CNN robustness to common image corruptions")
    fig.tight_layout()
    _save_and_show(fig, output_path)


def plot_convolution_filters(model, output_path, count=16):
    weights = model.features[0].weight.detach().cpu().numpy()
    count = min(count, weights.shape[0])
    columns = 4
    rows = (count + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(8, 2 * rows))
    axes = np.asarray(axes).reshape(-1)
    for channel, ax in enumerate(axes):
        ax.axis("off")
        if channel >= count:
            continue
        kernel = weights[channel, 0]
        scale = np.abs(kernel).max()
        ax.imshow(kernel / max(scale, 1e-8), cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_title(f"Filter {channel}")
    fig.suptitle("Learned first-layer convolution filters")
    fig.tight_layout()
    _save_and_show(fig, output_path)


def plot_activation_maps(image, activations, label, class_names, stage, output_path, count=15):
    maps = np.asarray(activations)
    if maps.ndim == 4:
        maps = maps[0]
    if maps.ndim != 3 or maps.shape[0] == 0:
        raise ValueError("activations must have shape (channels, height, width)")
    count = min(count, maps.shape[0])
    columns = 4
    rows = (count + 1 + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(10, 2.4 * rows))
    axes = np.asarray(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    axes[0].imshow(_to_grayscale(image), cmap="gray")
    axes[0].set_title(f"Input: {class_names[int(label)]}")
    for index in range(count):
        activation = maps[index]
        vmax = np.percentile(activation, 99)
        axes[index + 1].imshow(activation, cmap="magma", vmin=0, vmax=max(vmax, 1e-8))
        axes[index + 1].set_title(f"Channel {index}")
    fig.suptitle(f"{stage}: learned feature activations")
    fig.tight_layout()
    _save_and_show(fig, output_path)


def plot_embedding_projection(embeddings, labels, predictions, class_names, output_path):
    if len(embeddings) < 2:
        raise ValueError("At least two embeddings are needed for PCA")
    projection = PCA(n_components=2, random_state=42).fit_transform(embeddings)
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    correct = labels == predictions
    colors = plt.get_cmap("tab10").colors
    fig, ax = plt.subplots(figsize=(10, 8))
    for class_index, class_name in enumerate(class_names):
        selected = labels == class_index
        if not np.any(selected):
            continue
        ax.scatter(
            projection[selected & correct, 0],
            projection[selected & correct, 1],
            color=colors[class_index % len(colors)],
            marker=".",
            s=10,
            alpha=0.45,
            label=class_name,
            rasterized=True,
        )
        ax.scatter(
            projection[selected & ~correct, 0],
            projection[selected & ~correct, 1],
            color=colors[class_index % len(colors)],
            marker="x",
            s=22,
            linewidths=0.8,
            rasterized=True,
        )
    ax.set(
        xlabel="Principal component 1",
        ylabel="Principal component 2",
        title="CNN embedding space by true class",
    )
    ax.text(
        0.99,
        0.02,
        "× = misclassified",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
    )
    ax.legend(title="True class", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(alpha=0.15)
    fig.tight_layout()
    _save_and_show(fig, output_path)


def plot_grad_cam(images, heatmaps, targets, predictions, class_names, mean, std, output_path):
    count = len(images)
    if count == 0 or len(heatmaps) != count:
        raise ValueError("Grad-CAM images and heatmaps must have matching nonzero lengths")
    fig, axes = plt.subplots(count, 2, figsize=(7, 3 * count), squeeze=False)
    for index, (image, heatmap, target, prediction) in enumerate(
        zip(images, heatmaps, targets, predictions)
    ):
        grayscale = _to_grayscale(image) * std + mean
        grayscale = np.clip(grayscale, 0, 1)
        axes[index, 0].imshow(grayscale, cmap="gray", vmin=0, vmax=1)
        axes[index, 0].set_title(f"Input · true: {class_names[int(target)]}")
        axes[index, 1].imshow(grayscale, cmap="gray", vmin=0, vmax=1)
        axes[index, 1].imshow(heatmap, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[index, 1].set_title(f"Grad-CAM · predicted: {class_names[int(prediction)]}")
        for ax in axes[index]:
            ax.axis("off")
    fig.suptitle("Regions influencing the CNN prediction")
    fig.tight_layout()
    _save_and_show(fig, output_path)


def _to_grayscale(image):
    if hasattr(image, "detach"):
        image = image.detach().cpu().numpy()
    return np.asarray(image).squeeze()


def _save_and_show(fig, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
