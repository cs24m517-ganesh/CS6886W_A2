"""Model definition for the CIFAR-10 MobileNetV2 experiments."""

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2

def build_model(num_classes=10, width_mult=1.0, dropout=0.2):
    """Create MobileNetV2 for CIFAR-10-sized images.

    Args:
        num_classes: Number of output classes.
        width_mult: MobileNetV2 channel-width multiplier.
        dropout: Dropout probability before the classifier.
    Returns:
        A torchvision MobileNetV2 model with a CIFAR-10 classifier.
    """
    """MobileNetV2 adapted for 32x32 CIFAR-10 images."""
    model = mobilenet_v2(weights=None, width_mult=width_mult)
    # CIFAR-10 images are 32x32, so preserve more spatial detail by using stride 1.
    model.features[0][0].stride = (1, 1)
    model.classifier[0] = nn.Dropout(p=dropout)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model
