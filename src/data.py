import gzip
import shutil
import struct
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import DATA_DIR, DATA_FILES, DATASET_URL, SEED
from .preprocessing import normalize_images


def _read_idx_images(path):
    with path.open("rb") as file:
        magic, count, rows, cols = struct.unpack(">IIII", file.read(16))
        if magic != 2051:
            raise ValueError(f"{path} is not a valid IDX image file (magic={magic})")
        images = np.frombuffer(file.read(), dtype=np.uint8)
    if images.size != count * rows * cols:
        raise ValueError(f"{path} has an unexpected image count or truncated data")
    return images.reshape(count, rows, cols).copy()


def _read_idx_labels(path):
    with path.open("rb") as file:
        magic, count = struct.unpack(">II", file.read(8))
        if magic != 2049:
            raise ValueError(f"{path} is not a valid IDX label file (magic={magic})")
        labels = np.frombuffer(file.read(), dtype=np.uint8)
    if labels.size != count:
        raise ValueError(f"{path} has an unexpected label count or truncated data")
    return labels.copy()


def download_dataset(data_dir=DATA_DIR):
    data_dir.mkdir(parents=True, exist_ok=True)
    for filename in DATA_FILES:
        destination = data_dir / filename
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


def load_datasets(data_dir=DATA_DIR, train_size=50_000, seed=SEED):
    """Load Fashion-MNIST, split training data, and apply train-only normalization."""
    download_dataset(data_dir)
    train_images = torch.from_numpy(
        _read_idx_images(data_dir / "train-images-idx3-ubyte")
    ).float().unsqueeze(1).div_(255)
    train_labels = torch.from_numpy(
        _read_idx_labels(data_dir / "train-labels-idx1-ubyte")
    ).long()
    test_images = torch.from_numpy(
        _read_idx_images(data_dir / "t10k-images-idx3-ubyte")
    ).float().unsqueeze(1).div_(255)
    test_labels = torch.from_numpy(
        _read_idx_labels(data_dir / "t10k-labels-idx1-ubyte")
    ).long()

    if train_images.size(0) != train_labels.size(0):
        raise ValueError("Training image and label counts do not match")
    if test_images.size(0) != test_labels.size(0):
        raise ValueError("Test image and label counts do not match")
    if not 0 < train_size < train_images.size(0):
        raise ValueError("train_size must leave at least one validation example")

    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(train_images.size(0), generator=generator)
    train_indices = permutation[:train_size]
    val_indices = permutation[train_size:]

    train_images, test_images, mean, std = normalize_images(
        train_images, test_images, train_indices
    )

    train_dataset = TensorDataset(train_images[train_indices], train_labels[train_indices])
    val_dataset = TensorDataset(train_images[val_indices], train_labels[val_indices])
    test_dataset = TensorDataset(test_images, test_labels)
    return train_dataset, val_dataset, test_dataset, mean, std


def make_loaders(train_dataset, val_dataset, batch_size, seed=SEED, pin_memory=False):
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader
