"""Scratch Discriminator for VAE-GAN (Larsen et al., 2016) adapted to 64x64 RGB images.

Key compliance rules:
  - Trained 100% from scratch (no pretrained VGG/LPIPS/Inception in any loss!).
  - Uses Spectral Normalisation (Miyato et al., 2018) on conv layers to stabilise adversarial training.
  - Exposes intermediate layer features `forward_with_features()` for scratch discriminator feature-matching loss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class ScratchDiscriminator(nn.Module):
    """64x64 RGB convolutional discriminator with spectral norm and feature-matching tap."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        c = base_channels
        self.block1 = nn.Sequential(
            spectral_norm(nn.Conv2d(3, c, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )  # 32x32
        self.block2 = nn.Sequential(
            spectral_norm(nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )  # 16x16
        self.block3 = nn.Sequential(
            spectral_norm(nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )  # 8x8
        self.block4 = nn.Sequential(
            spectral_norm(nn.Conv2d(c * 4, c * 8, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )  # 4x4
        self.head = nn.Linear(c * 8 * 4 * 4, 1)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h1 = self.block1(x)
        h2 = self.block2(h1)
        h3 = self.block3(h2)
        h4 = self.block4(h3)
        logit = self.head(h4.flatten(1)).squeeze(1)
        return logit, [h2, h3, h4]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logit, _ = self.forward_with_features(x)
        return logit
