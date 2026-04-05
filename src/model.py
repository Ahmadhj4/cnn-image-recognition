import torch.nn as nn
from torchvision import models


def build_model(num_classes):
    """
    We use transfer learning with ResNet18.

    What is transfer learning?
    - Instead of training a model from zero,
      we start with a model that already learned useful image features.
    - This usually gives better results faster.
    """

    # Load a pretrained ResNet18 model
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # Freeze all layers so their weights do not change during training
    # This means we only train the final classification layer
    for param in model.parameters():
        param.requires_grad = False

    # Replace the last fully connected layer
    # so it outputs the number of classes we need
    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Linear(in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, num_classes)
    )

    return model