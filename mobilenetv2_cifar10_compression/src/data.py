"""CIFAR-10 dataset transforms and DataLoader construction."""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

def make_loaders(data_dir="./data", batch_size=128, num_workers=2):
    """Build augmented training and deterministic test data loaders.

    Training augmentation uses random crop and horizontal flip. Both splits
    are converted to tensors and normalized with CIFAR-10 channel statistics.
    """
    # Apply random augmentation only to the training split.
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    # Keep evaluation deterministic: no random crop or flip on test images.
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    train_ds = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    test_ds = datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)
    # Shuffle training examples; keep test order stable for evaluation.
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return train_loader, test_loader
