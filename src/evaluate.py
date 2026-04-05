import torch
from sklearn.metrics import classification_report, confusion_matrix

from data_loader import get_dataloaders
from model import build_model
from utils import get_device


def evaluate():
    """
    This file evaluates the model on the test set.

    Why do we need test evaluation?
    - Training accuracy shows how the model performs on seen data
    - Validation helps us tune during training
    - Test accuracy tells us how well the model generalizes to unseen data
    """

    # Load test data
    _, _, test_loader, class_names = get_dataloaders("dataset")

    # Get device
    device = get_device()

    # Load the saved best model
    checkpoint = torch.load("models/best_model.pth", map_location=device)

    model = build_model(len(checkpoint["class_names"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            # Save real labels and predicted labels
            y_true.extend(labels.numpy())
            y_pred.extend(preds.cpu().numpy())

    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=class_names))

    print("\nConfusion Matrix:\n")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    evaluate()