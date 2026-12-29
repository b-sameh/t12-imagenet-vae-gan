"""Unit tests for Milestone 2.3 (Generation/FID/KID), 2.4 (VAE-GAN), 2.5 (Synthetic Aug), and 2.6 (Cost Table)."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from augmentation.run_synthetic_aug import make_augmented_train_arrays  # noqa: E402
from eval.build_cost_table import main as build_cost_table_main  # noqa: E402
from generation.generate import (  # noqa: E402
    fit_class_latent_gaussians,
    sample_class_conditional_images,
    sample_prior_images,
)
from generation.metrics import compute_fid_from_features, compute_kid_from_features  # noqa: E402
from vae.model import VAE  # noqa: E402
from vaegan.model import ScratchDiscriminator  # noqa: E402


class TestM2GenerationVaeganAug(unittest.TestCase):
    def test_scratch_discriminator_shapes_and_feature_taps(self) -> None:
        disc = ScratchDiscriminator(base_channels=16)
        x = torch.rand(4, 3, 64, 64, requires_grad=True)
        logit, feats = disc.forward_with_features(x)
        self.assertEqual(logit.shape, (4,))
        self.assertEqual(len(feats), 3)
        self.assertEqual(feats[0].shape, (4, 32, 16, 16))
        self.assertEqual(feats[1].shape, (4, 64, 8, 8))
        self.assertEqual(feats[2].shape, (4, 128, 4, 4))
        (logit.sum() + sum(f.mean() for f in feats)).backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(float(x.grad.abs().sum().item()), 0.0)

    def test_prior_and_class_conditional_generation(self) -> None:
        vae = VAE(latent_dim=16).eval()
        prior = sample_prior_images(vae.decoder, latent_dim=16, n_samples=12, device=torch.device("cpu"), batch_size=8)
        self.assertEqual(prior.shape, (12, 3, 64, 64))
        self.assertGreaterEqual(float(prior.min().item()), 0.0)
        self.assertLessEqual(float(prior.max().item()), 1.0)

        rng = np.random.default_rng(473)
        mu = rng.standard_normal((100, 16)).astype(np.float32)
        y = np.repeat(np.arange(10), 10)
        stats = fit_class_latent_gaussians(mu, y)
        self.assertEqual(len(stats), 10)
        imgs, labels = sample_class_conditional_images(
            vae.decoder, stats, samples_per_class=3, device=torch.device("cpu"), batch_size=16
        )
        self.assertEqual(imgs.shape, (30, 3, 64, 64))
        self.assertEqual(labels.shape, (30,))
        for c in range(10):
            self.assertEqual(int((labels == c).sum().item()), 3)

    def test_fid_and_kid_on_identical_vs_shifted_features(self) -> None:
        rng = np.random.default_rng(473)
        real = rng.standard_normal((120, 32))
        same = real.copy()
        shifted = real + 2.5

        fid_same = compute_fid_from_features(real, same)
        fid_shift = compute_fid_from_features(real, shifted)
        self.assertLess(fid_same, 1e-4)
        self.assertGreater(fid_shift, 10.0)

        kid_same_m, _ = compute_kid_from_features(real, same, n_subsets=5, subset_size=40)
        kid_shift_m, _ = compute_kid_from_features(real, shifted, n_subsets=5, subset_size=40)
        self.assertGreater(kid_shift_m, kid_same_m + 1.0)

    def test_make_augmented_train_arrays_ratios(self) -> None:
        vae = VAE(latent_dim=16).eval()
        rng = np.random.default_rng(473)
        x_real = rng.integers(0, 256, size=(40, 64, 64, 3), dtype=np.uint8)
        y_real = np.repeat(np.arange(10), 4).astype(np.int64)

        x0, y0 = make_augmented_train_arrays(x_real, y_real, 0.0, vae, torch.device("cpu"), seed=473)
        self.assertEqual(x0.shape, (40, 64, 64, 3))
        self.assertEqual(y0.shape, (40,))

        x50, y50 = make_augmented_train_arrays(x_real, y_real, 0.5, vae, torch.device("cpu"), seed=473)
        self.assertEqual(x50.shape, (60, 64, 64, 3))
        self.assertEqual(x50.dtype, np.uint8)
        for c in range(10):
            self.assertEqual(int((y50 == c).sum()), 6)

    def test_build_cost_table_aggregates_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            runs = tmp_p / "runs"
            runs.mkdir()
            (runs / "vae_z128.json").write_text(
                json.dumps({"run_id": "vae_z128", "status": "completed", "n_params": 2957955, "time_s": 130.0, "peak_gpu_mb": 212.6, "gpu": "T4"}),
                encoding="utf-8",
            )
            (runs / "m2_vaegan_default.json").write_text(
                json.dumps({"run_id": "m2_vaegan_default", "status": "completed", "n_params": 3650000, "time_s": 210.5, "peak_gpu_mb": 420.0, "gpu": "RTX"}),
                encoding="utf-8",
            )
            out_csv = tmp_p / "table_2_6.csv"
            rc = build_cost_table_main(["--runs-dir", str(runs), "--output", str(out_csv)])
            self.assertEqual(rc, 0)
            with out_csv.open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 2)
            milestones = {r["run_id"]: r["milestone"] for r in rows}
            self.assertEqual(milestones["vae_z128"], "M1")
            self.assertEqual(milestones["m2_vaegan_default"], "M2")


if __name__ == "__main__":
    unittest.main()
