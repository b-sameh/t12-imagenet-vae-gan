"""Unit tests for Milestone 2.1 Advanced Classifiers (ResidualCNN, EfficientCNN, SmallViT)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    import torch
    from classifiers.m2_models import build_m2_classifier
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch is required to run M2 classifier unit tests")
class TestM2AdvancedClassifiers(unittest.TestCase):
    def test_output_shapes_and_gradients(self) -> None:
        x = torch.rand(2, 3, 64, 64)
        for name in ("resnet_small", "efficient_cnn", "vit_small"):
            model = build_m2_classifier(name)
            out = model(x)
            self.assertEqual(tuple(out.shape), (2, 10), f"Wrong output shape for {name}")
            loss = out.sum()
            loss.backward()


if __name__ == "__main__":
    unittest.main()
