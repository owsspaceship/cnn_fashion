import numpy as np
import torch
import torch.nn.functional as functional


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


def collect_prediction_details(model, loader, device):
    """Collect labels, predictions, probabilities, and confidence for a split."""
    model.eval()
    targets = []
    probabilities = []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            targets.append(labels.numpy())
    if not targets:
        raise ValueError("Cannot evaluate an empty data loader")
    probabilities = np.concatenate(probabilities)
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    return np.concatenate(targets), predictions, confidences, probabilities


def calibration_bins(probabilities, targets, n_bins=15):
    """Return top-label reliability bins and expected calibration error."""
    probabilities = np.asarray(probabilities)
    targets = np.asarray(targets)
    if probabilities.ndim != 2 or len(probabilities) != len(targets):
        raise ValueError("probabilities must be (examples, classes) and match targets")
    if len(targets) == 0 or n_bins < 1:
        raise ValueError("targets must be nonempty and n_bins must be positive")

    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    correct = predictions == targets
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        selected = (confidences >= lower) & (
            (confidences <= upper) if index == n_bins - 1 else (confidences < upper)
        )
        count = int(selected.sum())
        accuracy = float(correct[selected].mean()) if count else np.nan
        mean_confidence = float(confidences[selected].mean()) if count else np.nan
        if count:
            ece += count / len(targets) * abs(accuracy - mean_confidence)
        bins.append({
            "bin": index,
            "lower": lower,
            "upper": upper,
            "count": count,
            "accuracy": accuracy,
            "confidence": mean_confidence,
        })
    return bins, float(ece)


def evaluate_robustness(
    model,
    loader,
    device,
    data_mean,
    data_std,
    noise_levels=(0.05, 0.10, 0.20),
    rotation_degrees=(10, 20, 30),
    translation_fractions=(0.10, 0.20),
    seed=42,
):
    """Evaluate clean and deterministically corrupted normalized images."""
    if data_std <= 0:
        raise ValueError("data_std must be positive")
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    settings = [("clean", 0)]
    settings += [("gaussian_noise", level) for level in noise_levels]
    settings += [("rotation_degrees", level) for level in rotation_degrees]
    settings += [("horizontal_translation", level) for level in translation_fractions]
    correct_counts = {setting: 0 for setting in settings}
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            raw_images = (images * data_std + data_mean).clamp(0, 1)
            batch_size = labels.size(0)
            total += batch_size
            for corruption, severity in settings:
                if corruption == "clean":
                    transformed = raw_images
                elif corruption == "gaussian_noise":
                    noise = torch.randn(
                        raw_images.shape,
                        generator=generator,
                        device=raw_images.device,
                        dtype=raw_images.dtype,
                    )
                    transformed = (raw_images + severity * noise).clamp(0, 1)
                else:
                    angle = np.deg2rad(severity) if corruption == "rotation_degrees" else 0
                    radians = torch.full(
                        (batch_size,), angle, device=device, dtype=raw_images.dtype
                    )
                    theta = torch.zeros(
                        batch_size, 2, 3, device=device, dtype=raw_images.dtype
                    )
                    theta[:, 0, 0] = torch.cos(radians)
                    theta[:, 0, 1] = -torch.sin(radians)
                    theta[:, 1, 0] = torch.sin(radians)
                    theta[:, 1, 1] = torch.cos(radians)
                    if corruption == "horizontal_translation":
                        theta[:, 0, 2] = 2 * severity
                    grid = functional.affine_grid(
                        theta, raw_images.size(), align_corners=False
                    )
                    transformed = functional.grid_sample(
                        raw_images,
                        grid,
                        mode="bilinear",
                        padding_mode="zeros",
                        align_corners=False,
                    )
                normalized = (transformed - data_mean) / data_std
                predictions = model(normalized).argmax(dim=1)
                correct_counts[(corruption, severity)] += int(
                    (predictions == labels).sum()
                )

    if total == 0:
        raise ValueError("Cannot evaluate an empty data loader")
    clean_accuracy = correct_counts[("clean", 0)] / total
    return [
        {
            "corruption": corruption,
            "severity": severity,
            "examples": total,
            "accuracy": correct_counts[(corruption, severity)] / total,
            "accuracy_drop": clean_accuracy
            - correct_counts[(corruption, severity)] / total,
        }
        for corruption, severity in settings
    ]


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
