from typing import Tuple

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_default_transforms() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])


def mnist_dataloaders(data_dir: str = "./data", batch_size: int = 64,
                       test_batch_size: int = 1000, shuffle: bool = True,
                       download: bool = True) -> Tuple[DataLoader, DataLoader]:
    transform = get_default_transforms()
    train_dataset = datasets.MNIST(root=data_dir, train=True, transform=transform, download=download)
    test_dataset = datasets.MNIST(root=data_dir, train=False, transform=transform, download=download)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
    test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False)
    return train_loader, test_loader


__all__ = ["get_default_transforms", "mnist_dataloaders"]


