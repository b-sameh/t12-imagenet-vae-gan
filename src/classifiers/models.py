"""Milestone 1.3 Classifier Architectures.

1. LinearProbe: single linear layer on frozen VAE posterior mean mu(x).
2. MLPProbe: one hidden layer MLP on frozen VAE posterior mean mu(x).
3. EncoderClassifier: VAE Encoder trunk + classification head; used both as:
     - `finetuned_encoder` (initialised from trained VAE encoder weights)
     - `supervised_baseline` (exact same architecture trained from random initialisation)
4. PretrainedResNet18Reference: ImageNet-1k pretrained ResNet-18 (224x224) as an upper reference
   (optimistic on VAL; compared with other models on TEST only).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from common.constants import NUM_CLASSES
from vae.model import Encoder


class LinearProbe(nn.Module):
    """Linear classifier on cached frozen VAE posterior means mu(x)."""

    def __init__(self, latent_dim: int, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.fc = nn.Linear(latent_dim, num_classes)

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        return self.fc(mu)


class MLPProbe(nn.Module):
    """One-hidden-layer MLP classifier on cached frozen VAE posterior means mu(x)."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        return self.net(mu)


class EncoderClassifier(nn.Module):
    """Convolutional Encoder + classification head (used for fine-tuned VAE encoder & supervised baseline)."""

    def __init__(
        self,
        latent_dim: int = 128,
        dropout: float = 0.2,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim=latent_dim)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(latent_dim, num_classes),
        )

    def load_vae_encoder_weights(self, vae_checkpoint: Path, device: torch.device | str = "cpu") -> None:
        raw = torch.load(vae_checkpoint, map_location=device, weights_only=False)
        state_dict = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        enc_state = {
            k.removeprefix("encoder."): v
            for k, v in state_dict.items()
            if k.startswith("encoder.")
        }
        self.encoder.load_state_dict(enc_state, strict=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encoder(x)
        return self.head(mu)


def build_pretrained_resnet18(num_classes: int = NUM_CLASSES) -> nn.Module:
    """ImageNet-1k pretrained ResNet-18 reference model with 10-way linear head."""
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
