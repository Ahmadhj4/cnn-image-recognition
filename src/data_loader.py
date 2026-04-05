from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_transforms(img_size=224):
    """
    This function creates the image transformations.

    Why do we need transforms?
    - Deep learning models need all images to have the same size
    - Images must be converted into tensors (PyTorch format)
    - Normalization helps the model train more smoothly
    - Data augmentation helps reduce overfitting
    """
    
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),          # Make every image 224x224
        transforms.RandomHorizontalFlip(),                # Randomly flip images left/right
        transforms.RandomRotation(10),                    # Slight rotation to make training stronger
        transforms.ToTensor(),                            # Convert image to tensor
        transforms.Normalize(                             # Normalize pixel values
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # These transforms are for validation and test only
    # No randomness here, because we want stable evaluation
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return train_transform, test_transform

from torchvision.datasets import ImageFolder
from PIL import Image, UnidentifiedImageError

class SafeImageFolder(ImageFolder):
    def __getitem__(self, index):
        path, label = self.samples[index]
        try:
            return super().__getitem__(index)
        except (UnidentifiedImageError, OSError):
            # Skip corrupt image and return next valid one
            return self.__getitem__((index + 1) % len(self.samples))


def get_dataloaders(data_dir="dataset", batch_size=32, img_size=224):

    train_transform, test_transform = get_transforms(img_size)

    # ImageFolder automatically labels folders by their names
    # Example: cats = class 0 and dogs = class 1
    train_dataset = SafeImageFolder(f"{data_dir}/train", transform=train_transform)
    val_dataset = SafeImageFolder(f"{data_dir}/val", transform=test_transform)
    test_dataset = SafeImageFolder(f"{data_dir}/test", transform=test_transform)

    # DataLoader loads images in batches instead of sequentially, which is much faster for training
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    class_names = train_dataset.classes

    return train_loader, val_loader, test_loader, class_names