from PIL import Image
from torchvision import transforms
import torch 

from model import build_model
from utils import get_device


def predict_image(image_path):
    """
    This function predicts one single image.

    Example use:
    python src/predict.py

    But make sure the image path inside the file is real.
    """

    device = get_device()

    # Load saved model
    checkpoint = torch.load("models/best_model.pth", map_location=device)
    class_names = checkpoint["class_names"]

    model = build_model(len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Same preprocessing used for test images
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # Load the image
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)

        # Convert raw scores into probabilities
        probs = torch.softmax(outputs, dim=1)

        # Get the class with the highest probability
        confidence, pred = torch.max(probs, 1)

    predicted_class = class_names[pred.item()]
    confidence_percentage = confidence.item() * 100

    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence_percentage:.2f}%")
if __name__ == "__main__":
    # Change this path to a real image file on your laptop
      predict_image("test_cat.jpg")
