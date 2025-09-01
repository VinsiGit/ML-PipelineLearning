import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

from my_models import ColorAdjustNet
from my_dataset import CIFAR10WithRGB

model_dir = "/models"
os.makedirs(model_dir, exist_ok=True)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)
# desired size of the output image
lr = 1e-3
epochs = 5
save_interval = 2
batch_size = 64
latent_dim = 128
img_size = 28
channels = 3


transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
)

dataset = CIFAR10WithRGB(transform=transform, device=device)
loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True,
    generator=torch.Generator(device=device),
)

model = ColorAdjustNet().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0

    for imgs, target, rgb_signals in loader:
        imgs = imgs.to(device)
        rgb_signals = rgb_signals.to(device)
        target = target.to(device)

        # Forward pass
        output = model(imgs, rgb_signals)

        # Compute loss
        loss = criterion(output, target)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)

    epoch_loss = running_loss / len(loader.dataset)
    print(f"Epoch [{epoch}/{epochs}], Loss: {epoch_loss:.4f}")
    # if epoch % save_interval == 0 or epoch == epochs:
    #     save_model(model, epoch)
torch.save(model.state_dict(), f"{model_dir}/color_adjust_net.pth")
