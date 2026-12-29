import numpy as np
import torch


def collect_predictions(model, loader, device):
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(labels.numpy())
    if not targets:
        raise ValueError("Cannot evaluate an empty data loader")
    return np.concatenate(targets), np.concatenate(predictions)


def extract_features(model, loader, device):
    """Collect CNN feature maps, learned embeddings, and labels for a data split."""
    model.eval()
    feature_maps = []
    embeddings = []
    targets = []
    with torch.no_grad():
        for images, labels in loader:
            maps, vectors = model.extract_features(images.to(device))
            feature_maps.append(maps.cpu().numpy())
            embeddings.append(vectors.cpu().numpy())
            targets.append(labels.numpy())
    if not targets:
        raise ValueError("Cannot extract features from an empty data loader")
    return (
        np.concatenate(feature_maps),
        np.concatenate(embeddings),
        np.concatenate(targets),
    )
