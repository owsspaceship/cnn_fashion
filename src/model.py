import torch
from torch import nn


class FashionCNN(nn.Module):
    """CNN with selectable convolution stride and pooling operation."""

    def __init__(self, conv_stride=1, pooling="max", num_classes=10):
        super().__init__()
        if conv_stride not in (1, 2):
            raise ValueError("conv_stride must be 1 or 2")
        pool_types = {"max": nn.MaxPool2d, "avg": nn.AvgPool2d}
        if pooling not in pool_types:
            raise ValueError("pooling must be 'max' or 'avg'")
        pool = pool_types[pooling]
        self.conv_stride = conv_stride
        self.pooling = pooling
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=conv_stride, padding=1),
            nn.ReLU(),
            pool(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=conv_stride, padding=1),
            nn.ReLU(),
            pool(kernel_size=2),
        )
        with torch.no_grad():
            feature_size = self.features(torch.zeros(1, 1, 28, 28)).numel()
        self.embedding = nn.Sequential(nn.Linear(feature_size, 128), nn.ReLU())
        self.dropout = nn.Dropout(0.25)
        self.output = nn.Linear(128, num_classes)

    def forward_features(self, images):
        """Return the final convolutional feature maps."""
        return self.features(images)

    def extract_feature_stages(self, images):
        """Return activations after each convolution block and final pooling."""
        block1 = self.features[1](self.features[0](images))
        block2 = self.features[4](self.features[3](self.features[2](block1)))
        final_maps = self.features[5](block2)
        embedding = self.embedding(torch.flatten(final_maps, start_dim=1))
        return {
            "block1": block1,
            "block2": block2,
            "final_maps": final_maps,
            "embedding": embedding,
        }

    def extract_features(self, images):
        """Return convolutional maps and the 128-dimensional learned embedding."""
        stages = self.extract_feature_stages(images)
        return stages["final_maps"], stages["embedding"]

    def forward(self, images):
        stages = self.extract_feature_stages(images)
        return self.output(self.dropout(stages["embedding"]))
