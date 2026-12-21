"""Milestone 2.1 — Three Advanced Image Classifiers (all trained 100% from scratch).

Architecture families for 64x64 RGB images:
  1. ResidualCNN (`resnet_small`): ResNet variant with 3x3 stem (no aggressive 7x7/stride-2 drop)
     and 4 stages of BasicBlocks with residual skip connections.
  2. EfficientCNN (`efficient_cnn`): MobileNetV2/EfficientNet-inspired inverted residual blocks
     (MBConv) with depthwise separable convolutions and Squeeze-and-Excitation (SE) channel attention.
  3. SmallViT (`vit_small`): Vision Transformer adapted to 64x64 (patch_size=8 -> 8x8=64 patches,
     CLS token, learnable positional embeddings, pre-norm Transformer encoder blocks).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from common.constants import NUM_CLASSES


# ---------------------------------------------------------------------------
# 1. Residual CNN (ResNet adapted for 64x64)
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    """Standard 3x3 BasicBlock with optional projection shortcut."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class ResidualCNN(nn.Module):
    """4-stage ResNet for 64x64 RGB images: 64 -> 64 -> 32 -> 16 -> 8 -> GAP -> Linear(10)."""

    def __init__(self, base_channels: int = 32, dropout: float = 0.1, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        c = base_channels
        self.stem = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResidualBlock(c, c, stride=1, dropout=dropout), ResidualBlock(c, c, stride=1))
        self.stage2 = nn.Sequential(ResidualBlock(c, c * 2, stride=2, dropout=dropout), ResidualBlock(c * 2, c * 2, stride=1))
        self.stage3 = nn.Sequential(ResidualBlock(c * 2, c * 4, stride=2, dropout=dropout), ResidualBlock(c * 4, c * 4, stride=1))
        self.stage4 = nn.Sequential(ResidualBlock(c * 4, c * 8, stride=2, dropout=dropout), ResidualBlock(c * 8, c * 8, stride=1))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c * 8, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        h = self.pool(h).flatten(1)
        return self.head(h)


# ---------------------------------------------------------------------------
# 2. Efficient CNN (MBConv + Depthwise Separable + Squeeze-and-Excitation)
# ---------------------------------------------------------------------------

class SqueezeExcite(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class MBConvBlock(nn.Module):
    """Inverted residual block with depthwise separable conv and SE attention."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, expand_ratio: int = 4) -> None:
        super().__init__()
        hidden = in_ch * expand_ratio
        self.use_residual = (stride == 1 and in_ch == out_ch)

        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_ch, hidden, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.SiLU(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(hidden, hidden, kernel_size=3, stride=stride, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            SqueezeExcite(hidden),
            nn.Conv2d(hidden, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_residual else out


class EfficientCNN(nn.Module):
    """EfficientNet/MobileNetV2-inspired CNN adapted to 64x64 RGB images."""

    def __init__(self, width_mult: float = 1.0, dropout: float = 0.2, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()

        def ch(c: int) -> int:
            return max(8, int(round(c * width_mult / 8)) * 8)

        c0, c1, c2, c3, c4 = ch(24), ch(32), ch(64), ch(112), ch(192)
        self.stem = nn.Sequential(
            nn.Conv2d(3, c0, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            MBConvBlock(c0, c1, stride=1, expand_ratio=2),
            MBConvBlock(c1, c2, stride=2, expand_ratio=4),  # 32x32
            MBConvBlock(c2, c2, stride=1, expand_ratio=4),
            MBConvBlock(c2, c3, stride=2, expand_ratio=4),  # 16x16
            MBConvBlock(c3, c3, stride=1, expand_ratio=4),
            MBConvBlock(c3, c4, stride=2, expand_ratio=4),  # 8x8
            MBConvBlock(c4, c4, stride=1, expand_ratio=4),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c4, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        h = self.pool(h).flatten(1)
        return self.head(h)


# ---------------------------------------------------------------------------
# 3. Small Vision Transformer (ViT adapted for 64x64)
# ---------------------------------------------------------------------------

class TransformerEncoderBlock(nn.Module):
    """Pre-Norm Transformer encoder block with MHSA + GELU MLP."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class SmallViT(nn.Module):
    """Vision Transformer adapted for 64x64 RGB images (default patch_size=8 -> 64 tokens)."""

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        dropout: float = 0.1,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})")
        num_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(
            *[TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio=2.0, dropout=dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.size(0)
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, N_patches, D)
        cls = self.cls_token.expand(bsz, -1, -1)
        x_seq = self.pos_drop(torch.cat([cls, tokens], dim=1) + self.pos_embed)
        x_seq = self.blocks(x_seq)
        cls_out = self.norm(x_seq[:, 0])
        return self.head(cls_out)


def build_m2_classifier(model_name: str, cfg: dict | None = None, num_classes: int = NUM_CLASSES) -> nn.Module:
    """Factory builder for M2.1 advanced classifiers."""
    c = cfg or {}
    if model_name == "resnet_small":
        return ResidualCNN(
            base_channels=int(c.get("base_channels", 32)),
            dropout=float(c.get("dropout", 0.1)),
            num_classes=num_classes,
        )
    if model_name == "efficient_cnn":
        return EfficientCNN(
            width_mult=float(c.get("width_mult", 1.0)),
            dropout=float(c.get("dropout", 0.2)),
            num_classes=num_classes,
        )
    if model_name == "vit_small":
        return SmallViT(
            img_size=int(c.get("img_size", 64)),
            patch_size=int(c.get("patch_size", 8)),
            embed_dim=int(c.get("embed_dim", 192)),
            depth=int(c.get("depth", 6)),
            num_heads=int(c.get("num_heads", 6)),
            dropout=float(c.get("dropout", 0.1)),
            num_classes=num_classes,
        )
    raise ValueError(f"Unknown M2 classifier: {model_name!r}")
