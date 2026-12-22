"""Milestone 2.3 — Prior & Class-Conditional Generation, 10k-sample FID/KID, and Classifier Agreement.

Class-conditional method chosen & justified:
  We fit a per-class diagonal Gaussian N(mu_c, diag(var_c)) strictly to the latent posterior means
  mu(x) of each class in the labelled TRAIN set (all TRAIN for M2.3/M2.4; ONLY the 10% labelled
  subset when invoked for M2.5 at 10% labels). This works cleanly with the frozen Milestone 1
  selected VAE (`vae_z128`) without needing to retrain a separate conditional VAE, guarantees strict
  reproducibility, and prevents label leakage at 10% labels.

Outputs:
  - Prior sample grid (>=64 samples, 8x8)
  - Per-class sample grid (every Team T12 class)
  - FID, KID (mean & std), classifier agreement, reconstruction MSE on VAL, generation time per image
  - Updates `results/table_2_3.csv`
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from classifiers.m2_models import build_m2_classifier
from common.constants import CLASS_NAMES, DEFAULT_SEED, NUM_CLASSES
from common.data import (
    compute_train_channel_stats,
    load_dataset_arrays,
)
from generation.metrics import (
    InceptionFeatureExtractor,
    compute_fid_from_features,
    compute_kid_from_features,
    extract_inception_features,
)
from latent.analyze import encode_latent_means, load_selected_vae


def fit_class_latent_gaussians(mu_train: np.ndarray, y_train: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Fit per-class diagonal Gaussian (mean, std) to latent posterior means."""
    stats: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for c in range(NUM_CLASSES):
        mc = mu_train[y_train == c]
        if len(mc) == 0:
            raise ValueError(f"Class {c} has 0 labelled samples for fitting latent Gaussian.")
        mean_c = mc.mean(axis=0)
        std_c = np.sqrt(np.maximum(mc.var(axis=0), 1e-4))
        stats[c] = (mean_c, std_c)
    return stats


@torch.no_grad()
def sample_prior_images(decoder, latent_dim: int, n_samples: int, device: torch.device, batch_size: int = 256, seed: int = DEFAULT_SEED) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    chunks: list[torch.Tensor] = []
    remaining = n_samples
    while remaining > 0:
        bsz = min(batch_size, remaining)
        z = torch.randn(bsz, latent_dim, device=device, generator=gen)
        chunks.append(decoder(z).cpu().clamp(0.0, 1.0))
        remaining -= bsz
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def sample_class_conditional_images(
    decoder,
    class_stats: dict[int, tuple[np.ndarray, np.ndarray]],
    samples_per_class: int,
    device: torch.device,
    batch_size: int = 256,
    seed: int = DEFAULT_SEED,
    temp: float = 0.85,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate equal numbers of samples per class by sampling N(mean_c, (temp*std_c)^2)."""
    rng = np.random.default_rng(seed)
    zs = []
    ys = []
    for c in range(NUM_CLASSES):
        mean_c, std_c = class_stats[c]
        eps = rng.standard_normal((samples_per_class, mean_c.shape[0]))
        zc = mean_c[None, :] + (temp * std_c[None, :]) * eps
        zs.append(zc.astype(np.float32))
        ys.append(np.full((samples_per_class,), c, dtype=np.int64))
    z_all = torch.from_numpy(np.concatenate(zs, axis=0))
    y_all = torch.from_numpy(np.concatenate(ys, axis=0))

    imgs: list[torch.Tensor] = []
    for start in range(0, len(z_all), batch_size):
        zb = z_all[start : start + batch_size].to(device)
        imgs.append(decoder(zb).cpu().clamp(0.0, 1.0))
    return torch.cat(imgs, dim=0), y_all


def save_image_grid(imgs_nchw: torch.Tensor, title: str, out_png: Path, nrow: int = 8) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(len(imgs_nchw), nrow * nrow)
    ncols = nrow
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.15, nrows * 1.15))
    axes = np.atleast_2d(axes)
    for i in range(nrows * ncols):
        r, c = divmod(i, ncols)
        ax = axes[r, c]
        if i < n:
            ax.imshow(imgs_nchw[i].permute(1, 2, 0).numpy())
        ax.axis("off")
    fig.suptitle(title, fontsize=11, y=0.995)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_per_class_grid(imgs_nchw: torch.Tensor, labels: torch.Tensor, title: str, out_png: Path, per_class: int = 8) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(NUM_CLASSES, per_class, figsize=(per_class * 1.2, NUM_CLASSES * 1.15))
    for c in range(NUM_CLASSES):
        idxs = (labels == c).nonzero(as_tuple=False).flatten()[:per_class]
        for j in range(per_class):
            ax = axes[c, j]
            if j < len(idxs):
                ax.imshow(imgs_nchw[int(idxs[j])].permute(1, 2, 0).numpy())
            ax.axis("off")
            if j == 0:
                ax.text(-0.12, 0.5, f"{c}: {CLASS_NAMES[c]}", transform=ax.transAxes, va="center", ha="right", fontsize=8, fontweight="bold")
    fig.suptitle(title, fontsize=11, y=0.995)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def compute_classifier_agreement(
    imgs_nchw_01: torch.Tensor,
    intended_labels: torch.Tensor,
    clf_meta_json: Path,
    train_mean: list[float],
    train_std: list[float],
    device: torch.device,
) -> float:
    """Measure % of class-conditional generated samples predicted as their intended class."""
    meta = json.loads(clf_meta_json.read_text(encoding="utf-8"))
    clf = build_m2_classifier(meta["model_name"], meta["model_config"]).to(device)
    clf.load_state_dict(torch.load(meta["checkpoint_path"], map_location=device, weights_only=False))
    clf.eval()

    mean_t = torch.tensor(train_mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(train_std, device=device).view(1, 3, 1, 1)
    correct = 0
    total = 0
    loader = DataLoader(TensorDataset(imgs_nchw_01, intended_labels), batch_size=256, shuffle=False)
    for xb, yb in loader:
        xb = (xb.to(device) - mean_t) / std_t
        preds = clf(xb).argmax(dim=1).cpu()
        correct += int((preds == yb).sum().item())
        total += len(yb)
    return float(100.0 * correct / max(1, total))


def upsert_table_2_3_row(csv_path: Path, row: dict[str, object]) -> None:
    fields = [
        "model", "sampling_mode", "fid_vs_train_10k", "kid_mean", "kid_std",
        "classifier_agreement_pct", "val_mse_per_pixel", "gen_ms_per_image", "n_generated",
    ]
    rows: list[dict[str, str]] = []
    key = (str(row["model"]), str(row["sampling_mode"]))
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if (r.get("model"), r.get("sampling_mode")) != key:
                    rows.append(r)
    rows.append({k: str(row.get(k, "")) for k in fields})
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Run Milestone 2.3 — Decoder Generation & FID/KID Evaluation.")
    p.add_argument("--model-tag", default="vae", help="Row label in Table 2.3 (e.g. vae or vae_gan)")
    p.add_argument("--checkpoint", type=Path, required=True, help="VAE (or VAE-GAN) checkpoint (.pt)")
    p.add_argument("--data", type=Path, default=repo_root / "results" / "data" / "dataset.npz")
    p.add_argument("--best-classifier-json", type=Path, default=None, help="selected_m2_optimiser.json for agreement")
    p.add_argument("--n-samples", type=int, default=10000, help="Number of generated images for FID/KID (brief: 10,000)")
    p.add_argument("--results-dir", type=Path, default=repo_root / "results")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--temp", type=float, default=0.85, help="Sampling temperature for class-conditional Gaussian")
    args = p.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_selected_vae(args.checkpoint, device=dev)
    arrays = load_dataset_arrays(args.data, include_test=False)
    tr_mean, tr_std = compute_train_channel_stats(arrays["x_train"])

    x_tr_t = torch.from_numpy(arrays["x_train"]).permute(0, 3, 1, 2).float().div_(255.0)
    y_tr_np = arrays["y_train"]
    x_va_t = torch.from_numpy(arrays["x_val"]).permute(0, 3, 1, 2).float().div_(255.0)

    # Compute VAL reconstruction MSE per pixel ([0, 1])
    with torch.no_grad():
        mu_va = torch.from_numpy(encode_latent_means(model, x_va_t, device=dev)).float()
        rec_va = []
        for s in range(0, len(mu_va), 256):
            rec_va.append(model.decoder(mu_va[s : s + 256].to(dev)).cpu())
        x_va_hat = torch.cat(rec_va, dim=0)
        val_mse = float(((x_va_t - x_va_hat) ** 2).mean().item())

    # 1. Prior sampling (10,000 samples)
    t0 = time.perf_counter()
    prior_imgs = sample_prior_images(model.decoder, model.latent_dim, args.n_samples, device=dev, seed=args.seed)
    gen_ms_prior = (time.perf_counter() - t0) * 1000.0 / args.n_samples

    # 2. Class-conditional sampling (equal per class)
    mu_tr = encode_latent_means(model, x_tr_t, device=dev)
    class_stats = fit_class_latent_gaussians(mu_tr, y_tr_np)
    per_cls = max(1, args.n_samples // NUM_CLASSES)
    t1 = time.perf_counter()
    cond_imgs, cond_y = sample_class_conditional_images(
        model.decoder, class_stats, samples_per_class=per_cls, device=dev, seed=args.seed, temp=args.temp
    )
    gen_ms_cond = (time.perf_counter() - t1) * 1000.0 / len(cond_imgs)

    # Save required visual grids
    figs_dir = args.results_dir / "figures"
    save_image_grid(prior_imgs[:64], f"{args.model_tag.upper()} — 64 Unconditional Prior Samples", figs_dir / f"{args.model_tag}_prior_samples_64.png", nrow=8)
    save_per_class_grid(cond_imgs, cond_y, f"{args.model_tag.upper()} — Class-Conditional Samples (All 10 Classes)", figs_dir / f"{args.model_tag}_class_conditional_samples.png", per_class=8)

    # Extract InceptionV3 features (TRAIN reference vs generated)
    extractor = InceptionFeatureExtractor().to(dev)
    real_feats = extract_inception_features(extractor, x_tr_t, device=dev)
    prior_feats = extract_inception_features(extractor, prior_imgs, device=dev)
    cond_feats = extract_inception_features(extractor, cond_imgs, device=dev)

    fid_prior = compute_fid_from_features(real_feats, prior_feats)
    kid_prior_m, kid_prior_s = compute_kid_from_features(real_feats, prior_feats, seed=args.seed)
    fid_cond = compute_fid_from_features(real_feats, cond_feats)
    kid_cond_m, kid_cond_s = compute_kid_from_features(real_feats, cond_feats, seed=args.seed)

    agreement = ""
    if args.best_classifier_json is not None and args.best_classifier_json.is_file():
        ag = compute_classifier_agreement(cond_imgs, cond_y, args.best_classifier_json, tr_mean, tr_std, dev)
        agreement = f"{ag:.2f}"

    t23 = args.results_dir / "table_2_3.csv"
    upsert_table_2_3_row(t23, {
        "model": args.model_tag,
        "sampling_mode": "prior",
        "fid_vs_train_10k": f"{fid_prior:.2f}",
        "kid_mean": f"{kid_prior_m:.5f}",
        "kid_std": f"{kid_prior_s:.5f}",
        "classifier_agreement_pct": "",
        "val_mse_per_pixel": f"{val_mse:.6f}",
        "gen_ms_per_image": f"{gen_ms_prior:.4f}",
        "n_generated": args.n_samples,
    })
    upsert_table_2_3_row(t23, {
        "model": args.model_tag,
        "sampling_mode": "class_conditional",
        "fid_vs_train_10k": f"{fid_cond:.2f}",
        "kid_mean": f"{kid_cond_m:.5f}",
        "kid_std": f"{kid_cond_s:.5f}",
        "classifier_agreement_pct": agreement,
        "val_mse_per_pixel": f"{val_mse:.6f}",
        "gen_ms_per_image": f"{gen_ms_cond:.4f}",
        "n_generated": len(cond_imgs),
    })
    print(f"[{args.model_tag}] Prior FID={fid_prior:.2f} KID={kid_prior_m:.5f} | Cond FID={fid_cond:.2f} KID={kid_cond_m:.5f} Agreement={agreement}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
