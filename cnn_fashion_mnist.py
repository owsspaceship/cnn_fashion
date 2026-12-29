from pathlib import Path
import gzip
import random
import shutil
import struct
import time
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset


DATA_DIR = Path("data")
DATASET_URL = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/"
    "master/data/fashion"
)
DATA_FILES = (
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte",
)
SEED = 42
EPOCHS = 10
CLASS_NAMES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)


def read_idx_images(path):
    with path.open("rb") as file:
        magic, count, rows, cols = struct.unpack(">IIII", file.read(16))
        if magic != 2051:
            raise ValueError(f"{path} is not a valid IDX image file (magic={magic})")
        images = np.frombuffer(file.read(), dtype=np.uint8)
    if images.size != count * rows * cols:
        raise ValueError(f"{path} has an unexpected image count or truncated data")
    return images.reshape(count, rows, cols).copy()


def read_idx_labels(path):
    with path.open("rb") as file:
        magic, count = struct.unpack(">II", file.read(8))
        if magic != 2049:
            raise ValueError(f"{path} is not a valid IDX label file (magic={magic})")
        labels = np.frombuffer(file.read(), dtype=np.uint8)
    if labels.size != count:
        raise ValueError(f"{path} has an unexpected label count or truncated data")
    return labels.copy()


def ensure_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename in DATA_FILES:
        destination = DATA_DIR / filename
        if destination.exists():
            continue

        temporary = destination.with_name(destination.name + ".tmp")
        url = f"{DATASET_URL}/{filename}.gz"
        print(f"Downloading {filename} from the Fashion-MNIST GitHub repository")
        try:
            with urlopen(url, timeout=60) as response:
                with gzip.GzipFile(fileobj=response) as archive:
                    with temporary.open("wb") as output:
                        shutil.copyfileobj(archive, output)
            if temporary.stat().st_size == 0:
                raise ValueError(f"Downloaded an empty dataset file from {url}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def load_datasets(device):
    ensure_dataset()
    train_images = torch.from_numpy(
        read_idx_images(DATA_DIR / "train-images-idx3-ubyte")
    ).float().unsqueeze(1).div_(255)
    train_labels = torch.from_numpy(
        read_idx_labels(DATA_DIR / "train-labels-idx1-ubyte")
    ).long()
    test_images = torch.from_numpy(
        read_idx_images(DATA_DIR / "t10k-images-idx3-ubyte")
    ).float().unsqueeze(1).div_(255)
    test_labels = torch.from_numpy(
        read_idx_labels(DATA_DIR / "t10k-labels-idx1-ubyte")
    ).long()

    if train_images.size(0) != train_labels.size(0):
        raise ValueError("Training image and label counts do not match")
    if test_images.size(0) != test_labels.size(0):
        raise ValueError("Test image and label counts do not match")

    generator = torch.Generator().manual_seed(SEED)
    permutation = torch.randperm(train_images.size(0), generator=generator)
    train_indices, val_indices = permutation[:50_000], permutation[50_000:60_000]

    mean = train_images[train_indices].mean()
    std = train_images[train_indices].std(unbiased=False)
    if std == 0:
        raise ValueError("Training image standard deviation is zero")
    train_images = (train_images - mean) / std
    test_images = (test_images - mean) / std
    print(f"Training-set normalization: mean={mean.item():.4f}, std={std.item():.4f}")

    train_dataset = TensorDataset(train_images[train_indices], train_labels[train_indices])
    val_dataset = TensorDataset(train_images[val_indices], train_labels[val_indices])
    test_dataset = TensorDataset(test_images, test_labels)
    return train_dataset, val_dataset, test_dataset, device.type == "cuda"


class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)
    return total_loss / count, correct / count


def train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs):
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    for epoch in range(epochs):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        print(
            f"Epoch {epoch + 1:02d}/{epochs}: "
            f"train loss={train_loss:.4f}, train acc={train_acc:.2%}, "
            f"val loss={val_loss:.4f}, val acc={val_acc:.2%}"
        )
    return history


def evaluate_accuracy(model, loader, device):
    model.eval()
    correct = 0
    count = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(dim=1) == labels).sum().item()
            count += labels.size(0)
    return correct / count


def make_loaders(train_dataset, val_dataset, batch_size, pin_memory):
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, pin_memory=pin_memory
    )
    return train_loader, val_loader


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_dataset, val_dataset, test_dataset, pin_memory = load_datasets(device)
    criterion = nn.CrossEntropyLoss()

    print("\nTraining the CNN baseline")
    torch.manual_seed(SEED)
    baseline_model = FashionCNN().to(device)
    baseline_train_loader, baseline_val_loader = make_loaders(
        train_dataset, val_dataset, batch_size=64, pin_memory=pin_memory
    )
    baseline_optimizer = optim.Adam(baseline_model.parameters(), lr=0.001)
    baseline_history = train_model(
        baseline_model,
        baseline_train_loader,
        baseline_val_loader,
        criterion,
        baseline_optimizer,
        device,
        EPOCHS,
    )
    baseline_train_acc = evaluate_accuracy(
        baseline_model, baseline_train_loader, device
    )
    print(f"Baseline training accuracy: {baseline_train_acc:.2%}")
    print(f"Baseline validation accuracy: {baseline_history['val_acc'][-1]:.2%}")

    experiments = [
        {"optimizer": "SGD", "lr": 0.01, "batch_size": 64},
        {"optimizer": "SGD", "lr": 0.01, "batch_size": 128},
        {"optimizer": "SGD", "lr": 0.10, "batch_size": 64},
        {"optimizer": "SGD", "lr": 0.10, "batch_size": 128},
        {"optimizer": "Adam", "lr": 0.001, "batch_size": 64},
        {"optimizer": "Adam", "lr": 0.001, "batch_size": 128},
        {"optimizer": "Adam", "lr": 0.003, "batch_size": 64},
        {"optimizer": "Adam", "lr": 0.003, "batch_size": 128},
    ]
    results = []
    best_model = None
    best_history = None
    best_config = None
    best_val_acc = -1.0

    print(f"\nRunning {len(experiments)} hyperparameter configurations")
    start_time = time.time()
    for run, config in enumerate(experiments, start=1):
        print(f"\nRun {run}/{len(experiments)}: {config}")
        torch.manual_seed(SEED)
        model = FashionCNN().to(device)
        train_loader, val_loader = make_loaders(
            train_dataset,
            val_dataset,
            batch_size=config["batch_size"],
            pin_memory=pin_memory,
        )
        if config["optimizer"] == "SGD":
            optimizer = optim.SGD(model.parameters(), lr=config["lr"])
        else:
            optimizer = optim.Adam(model.parameters(), lr=config["lr"])
        history = train_model(
            model, train_loader, val_loader, criterion, optimizer, device, EPOCHS
        )
        train_acc = evaluate_accuracy(model, train_loader, device)
        val_acc = history["val_acc"][-1]
        results.append(
            {
                "Run": run,
                "Optimizer": config["optimizer"],
                "Learning Rate": config["lr"],
                "Batch Size": config["batch_size"],
                "Final Train Loss": history["train_loss"][-1],
                "Final Train Accuracy": train_acc,
                "Final Val Loss": history["val_loss"][-1],
                "Final Val Accuracy": val_acc,
            }
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model = model
            best_history = history
            best_config = config

    print(f"\nHyperparameter search finished in {(time.time() - start_time) / 60:.1f} min")
    results_df = pd.DataFrame(results).sort_values(
        "Final Val Accuracy", ascending=False
    )
    print("\nHyperparameter results:")
    print(results_df.to_string(index=False, formatters={
        "Final Train Accuracy": "{:.2%}".format,
        "Final Val Accuracy": "{:.2%}".format,
    }))
    print(f"\nBest configuration: {best_config} ({best_val_acc:.2%} validation accuracy)")
    print(
        f"Baseline validation accuracy: {baseline_history['val_acc'][-1]:.2%}; "
        f"best improvement: "
        f"{(best_val_acc - baseline_history['val_acc'][-1]) * 100:+.2f} percentage points"
    )

    plt.figure(figsize=(10, 5))
    plt.bar(
        [f"{r['Optimizer']}\nlr={r['Learning Rate']}\nbs={r['Batch Size']}" for r in results],
        [r["Final Val Accuracy"] for r in results],
    )
    plt.ylabel("Validation accuracy")
    plt.title("CNN hyperparameter comparison")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.show()

    epochs = range(1, EPOCHS + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, baseline_history["train_loss"], label="Baseline train")
    plt.plot(epochs, baseline_history["val_loss"], label="Baseline validation")
    plt.plot(epochs, best_history["train_loss"], "--", label="Best run train")
    plt.plot(epochs, best_history["val_loss"], "--", label="Best run validation")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("Baseline and best-run loss curves")
    plt.legend()
    plt.tight_layout()
    plt.show()

    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
    best_model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for images, labels in val_loader:
            predictions.extend(best_model(images.to(device)).argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())
    matrix = confusion_matrix(targets, predictions, labels=range(len(CLASS_NAMES)))
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
        xticks_rotation=45, cmap="Blues", colorbar=False
    )
    plt.title("Best CNN validation confusion matrix")
    plt.tight_layout()
    plt.show()

    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    test_loss, test_acc = run_epoch(best_model, test_loader, criterion, device)
    print(f"Held-out test loss: {test_loss:.4f}; accuracy: {test_acc:.2%}")


if __name__ == "__main__":
    main()
