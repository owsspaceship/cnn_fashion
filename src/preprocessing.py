import torch


def normalize_images(train_images, test_images, train_indices):
    """Apply training-split z-score normalization to train and test image tensors."""
    mean = train_images[train_indices].mean()
    std = train_images[train_indices].std(unbiased=False)
    if std == 0:
        raise ValueError("Training image standard deviation is zero")
    return (train_images - mean) / std, (test_images - mean) / std, mean.item(), std.item()
