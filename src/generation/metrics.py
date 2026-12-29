"""FID and KID computation using pretrained InceptionV3 (allowed by brief strictly for FID & KID).

Why FID is biased when N is small (and why VAL must not be used):
  - InceptionV3 features are 2,048-dimensional. With fewer than 2,048 samples (like VAL = 1,265),
    the empirical covariance matrix Sigma_hat is rank-deficient, making the sample-covariance estimate
    systematically noisy and positively biased toward higher FID (finite-sample bias ~ O(d/N)).
  - Therefore, every FID/KID comparison in M2 uses TRAIN images as the real reference and 10,000
    generated images (or >=2,048 during VAE-GAN training monitoring).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class InceptionFeatureExtractor(nn.Module):
    """InceptionV3 pool3 (2048-d) feature extractor for FID and KID."""

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import Inception_V3_Weights, inception_v3

        net = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
        net.fc = nn.Identity()
        net.eval()
        self.net = net

    @torch.no_grad()
    def forward(self, x_01: torch.Tensor) -> torch.Tensor:
        """Expects float32 NCHW in [0, 1]; resizes to 299x299 and normalises for InceptionV3."""
        x = F.interpolate(x_01, size=(299, 299), mode="bilinear", align_corners=False)
        x = x * 2.0 - 1.0  # [-1, 1]
        return self.net(x)


@torch.no_grad()
def extract_inception_features(
    extractor: InceptionFeatureExtractor,
    images_nchw_01: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    feats: list[np.ndarray] = []
    loader = DataLoader(TensorDataset(images_nchw_01), batch_size=batch_size, shuffle=False)
    for (xb,) in loader:
        f = extractor(xb.to(device)).cpu().numpy().astype(np.float64)
        feats.append(f)
    return np.concatenate(feats, axis=0)


def compute_fid_from_features(real_feats: np.ndarray, fake_feats: np.ndarray) -> float:
    """Fréchet Inception Distance between two sets of 2048-d feature vectors."""
    from scipy import linalg

    mu_r = real_feats.mean(axis=0)
    mu_f = fake_feats.mean(axis=0)
    sigma_r = np.cov(real_feats, rowvar=False)
    sigma_f = np.cov(fake_feats, rowvar=False)

    diff = mu_r - mu_f
    prod = sigma_r @ sigma_f
    covmean = linalg.sqrtm(prod)
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma_r.shape[0]) * 1e-6
        covmean = linalg.sqrtm((sigma_r + offset) @ (sigma_f + offset))
        if isinstance(covmean, tuple):
            covmean = covmean[0]
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(sigma_r + sigma_f - 2.0 * covmean))
    return max(0.0, fid)


def compute_kid_from_features(
    real_feats: np.ndarray,
    fake_feats: np.ndarray,
    n_subsets: int = 50,
    subset_size: int = 1000,
    seed: int = 473,
) -> tuple[float, float]:
    """Unbiased Kernel Inception Distance (cubic polynomial MMD^2) -> (mean, std)."""
    rng = np.random.default_rng(seed)
    d = real_feats.shape[1]
    n_r = len(real_feats)
    n_f = len(fake_feats)
    m = min(subset_size, n_r, n_f)

    scores: list[float] = []
    for _ in range(n_subsets):
        xr = real_feats[rng.choice(n_r, size=m, replace=False)]
        xf = fake_feats[rng.choice(n_f, size=m, replace=False)]
        k_rr = ((xr @ xr.T) / d + 1.0) ** 3
        k_ff = ((xf @ xf.T) / d + 1.0) ** 3
        k_rf = ((xr @ xf.T) / d + 1.0) ** 3

        np.fill_diagonal(k_rr, 0.0)
        np.fill_diagonal(k_ff, 0.0)
        mmd2 = (k_rr.sum() + k_ff.sum()) / (m * (m - 1)) - 2.0 * k_rf.mean()
        scores.append(float(mmd2))
    return float(np.mean(scores)), float(np.std(scores))
