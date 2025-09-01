import torch
from torchvision import datasets, transforms
from torch.utils.data import Dataset


class CIFAR10WithRGB(Dataset):
    def __init__(self, train=True, transform=None, scale_factor=0.5, device="cpu"):
        self.cifar10 = datasets.CIFAR10(root='/data/',train=train, download=True)
        self.transform = transform
        self.scale_factor = scale_factor
        self.device = device

    def __len__(self):
        return len(self.cifar10)

    def __getitem__(self, idx):
        img, label = self.cifar10[idx]

        if self.transform:
            img = self.transform(img)  # Convert to tensor, normalize, etc.

        # Example: generate random RGB signal (0 or 1 for each channel)
        rgb_signal = torch.rand(3, dtype=torch.float32).to(self.device)
        img = img.to(self.device)
        # Optional: you could apply it to the image directly here
        target = img * (1 + rgb_signal.view(3, 1, 1) * self.scale_factor)
        target = target.clamp(0, 1)

        return img, target, rgb_signal
