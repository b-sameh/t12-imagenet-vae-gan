"""Unit tests for Milestone 1.3 classifier architectures."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    import torch
    from classifiers.models import EncoderClassifier, LinearProbe, MLPProbe
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch is required to run classifier model unit tests")
class TestM1Classifiers(unittest.TestCase):
    def test_linear_and_mlp_probes(self) -> None:
        mu = torch.randn(8, 128)
        lin = LinearProbe(latent_dim=128, num_classes=10)
        mlp = MLPProbe(latent_dim=128, hidden_dim=256, num_classes=10)
        self.assertEqual(tuple(lin(mu).shape), (8, 10))
        self.assertEqual(tuple(mlp(mu).shape), (8, 10))

    def test_encoder_classifier_matches_vae_encoder_shape(self) -> None:
        x = torch.rand(4, 3, 64, 64)
        clf = EncoderClassifier(latent_dim=128, num_classes=10)
        logits = clf(x)
        self.assertEqual(tuple(logits.shape), (4, 10))


if __name__ == "__main__":
    unittest.main()
