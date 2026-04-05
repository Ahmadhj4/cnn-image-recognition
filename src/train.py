import os
import torch
import torch.nn as nn
import torch.optim as optim

from data_loader import get_dataloaders
from model import build_model
from utils import get_device


def train():
    """
    This is the main training function.

    What happens here?
    1. Load dataset
    2. Build model
    3. Define loss function and optimizer
    4. Train over several epochs
    5. Check validation accuracy
    6. Save the best model
    """

    # Basic settings
    data_dir = "data/split"
    batch_size = 32
    img_size = 224
    epochs = 10
    learning_rate = 0.001
    save_path = "models/best_model.pth"

    # Make sure the models folder exists
    os.makedirs("models", exist_ok=True)

    # Load the data
    train_loader, val_loader, _, class_names = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        img_size=img_size
    )

    # Choose GPU if available, otherwise CPU
    device = get_device()
    print(f"Using device: {device}")
    print(f"Classes found: {class_names}")

    # Build model and move it to the device
    model = build_model(num_classes=len(class_names)).to(device)

    # CrossEntropyLoss is the standard loss for multi-class classification
    criterion = nn.CrossEntropyLoss()

    # Since we froze most layers, we only train the final classifier layer
    optimizer = optim.Adam(model.fc.parameters(), lr=learning_rate)

    best_val_acc = 0.0

    # Loop through epochs
    for epoch in range(epochs):
        model.train()  # Put model in training mode

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        # Loop through all training batches
        for images, labels in train_loader:
            # Move images and labels to CPU/GPU
            images, labels = images.to(device), labels.to(device)

            # Clear old gradients from the previous step
            optimizer.zero_grad()

            # Forward pass: get model predictions
            outputs = model(images)

            # Calculate the error
            loss = criterion(outputs, labels)

            # Backward pass: compute gradients
            loss.backward()

            # Update model weights
            optimizer.step()

            # Keep track of loss
            train_loss += loss.item()

            # Find the predicted class with the highest score
            _, preds = torch.max(outputs, 1)

            # Count correct predictions
            train_total += labels.size(0)
            train_correct += (preds == labels).sum().item()

        train_acc = 100 * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)

        # Validation step
        model.eval()  # Put model in evaluation mode
        val_correct = 0
        val_total = 0

        with torch.no_grad():  # No gradient calculation needed
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                _, preds = torch.max(outputs, 1)

                val_total += labels.size(0)
                val_correct += (preds == labels).sum().item()

        val_acc = 100 * val_correct / val_total

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_acc:.2f}%"
        )

        # Save the best model based on validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names
            }, save_path)
            print("Best model saved.")

    print("Training finished.")


if __name__ == "__main__":
    train()