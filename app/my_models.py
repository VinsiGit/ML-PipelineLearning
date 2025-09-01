import torch
import torch.nn as nn
import torch.nn.functional as F


class ColorAdjustNet(nn.Module):
    """
    A simple convolutional network to adjust colors of an image
    based on a 3-channel RGB signal.
    """

    def __init__(self, channels=3):
        super(ColorAdjustNet, self).__init__()
        self.channels = channels
        self.conv1 = nn.Conv2d(
            3 + self.channels, 64, kernel_size=3, stride=1, padding="same"
        )
        self.conv2 = nn.Conv2d(64, 3, kernel_size=3, stride=1, padding="same")

    def forward(self, image, rgb_signal):
        """
        Args:
            image: [B, 3, H, W] input image tensor
            rgb_signal: [B, 3] tensor with values 0 or 1
        Returns:
            output image with adjusted colors
        """
        B, C, H, W = image.shape
        rgb_map = rgb_signal.view(B, self.channels, 1, 1).expand(-1, -1, H, W)
        x = torch.cat([image, rgb_map], dim=1)
        x = F.relu(self.conv1(x))
        x = torch.tanh(self.conv2(x))
        return x
