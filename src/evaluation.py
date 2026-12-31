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


def extract_feature_stages(model, images, device):
    """Extract convolution-block activations for a small image batch."""
    if images.size(0) == 0:
        raise ValueError("Cannot extract features from an empty image batch")
    model.eval()
    with torch.no_grad():
        stages = model.extract_feature_stages(images.to(device))
    return {name: values.cpu().numpy() for name, values in stages.items()}


def generate_grad_cam(model, images, device, target_classes=None):
    """Generate Grad-CAM heatmaps for target classes or each image's prediction."""
    if images.size(0) == 0:
        raise ValueError("Cannot generate Grad-CAM for an empty image batch")
    model.eval()
    device_images = images.to(device)
    with torch.enable_grad():
        feature_maps = model.forward_features(device_images)
        embedding = model.embedding(torch.flatten(feature_maps, start_dim=1))
        logits = model.output(model.dropout(embedding))
        predictions = logits.argmax(dim=1)
        if target_classes is None:
            target_classes = predictions
        else:
            target_classes = torch.as_tensor(
                target_classes, dtype=torch.long, device=device
            )
            if target_classes.shape != predictions.shape:
                raise ValueError("target_classes must contain one class per image")
        scores = logits.gather(1, target_classes[:, None]).sum()
        gradients = torch.autograd.grad(scores, feature_maps)[0]

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    heatmaps = torch.relu((weights * feature_maps).sum(dim=1, keepdim=True))
    heatmaps = torch.nn.functional.interpolate(
        heatmaps,
        size=images.shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)
    maxima = heatmaps.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    heatmaps = (heatmaps / maxima).detach().cpu().numpy()
    return heatmaps, predictions.detach().cpu().numpy()
