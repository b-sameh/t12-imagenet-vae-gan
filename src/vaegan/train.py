"""Milestone 2.4 — Train VAE-GAN (warm-started from selected VAE + scratch Discriminator).

Loss terms and explicit weights (zero pretrained networks used in ANY loss):
  - KL divergence:                 lambda_kl   = 1.0  (summed over latent dims, averaged over batch)
  - Pixel L1 reconstruction loss:  lambda_pix  = 25.0 (keeps global structure aligned to x)
  - Discriminator feature matching:lambda_feat = 10.0 (MSE between scratch D features of x and x_hat)
  - Adversarial BCE loss:          lambda_adv  = 1.0  (real label smoothing 0.9; fake label 0.0)

Stability techniques:
  - Spectral normalisation on all Discriminator conv layers.
  - One-sided label smoothing (real_target = 0.9).
  - Separate Adam optimisers with betas=(0.5, 0.999) for G/E and D.
  - Gradient clipping (max_norm=5.0) on D and G/E.
  - Periodic FID monitoring during training using >= 2,048 generated images per point.
  - Resumable per-epoch checkpointing to Drive + compliant JSON run record.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from common.constants import DEFAULT_SEED
from common.data import load_dataset_arrays
from common.tracking import get_git_commit, get_gpu_name, set_seed, sha256_file, upsert_checkpoint_row, write_run_record
from generation.generate import sample_prior_images
from generation.metrics import InceptionFeatureExtractor, compute_fid_from_features, extract_inception_features
from vae.model import VAE
from vaegan.model import ScratchDiscriminator


def plot_vaegan_curves(history: list[dict], fid_points: list[dict], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].plot(epochs, [h["loss_d"] for h in history], label="Discriminator", linewidth=1.8)
    axes[0].plot(epochs, [h["loss_adv"] for h in history], label="Generator Adv", linewidth=1.8)
    axes[0].set_title("Adversarial Losses (D vs G)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, [h["loss_pix"] for h in history], label="Pixel L1", linewidth=1.8)
    axes[1].plot(epochs, [h["loss_feat"] for h in history], label="D Feature Match", linewidth=1.8)
    axes[1].plot(epochs, [h["loss_kl"] for h in history], label="KL (nats)", linewidth=1.8)
    axes[1].set_title("Reconstruction & KL Terms")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    if fid_points:
        axes[2].plot([p["epoch"] for p in fid_points], [p["fid"] for p in fid_points], marker="o", linewidth=2.0, color="tab:red")
        axes[2].set_title("FID During Training (>=2,048 imgs)")
    else:
        axes[2].text(0.5, 0.5, "No FID checkpoints logged", ha="center", va="center")
        axes[2].set_title("FID During Training")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("FID vs TRAIN")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Milestone 2.4 — VAE-GAN Training Curves & FID Progression", fontsize=12)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def save_failure_cases_grid(
    vae: VAE,
    disc: ScratchDiscriminator,
    x_val: torch.Tensor,
    device: torch.device,
    out_png: Path,
    seed: int = DEFAULT_SEED,
    k: int = 8,
) -> None:
    """Export visual failure-case grid: worst-L1 VAL reconstructions + lowest-D-confidence prior samples."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vae.eval()
    disc.eval()
    # Worst-L1 VAL reconstructions
    recs, errs = [], []
    for s in range(0, len(x_val), 256):
        xb = x_val[s : s + 256].to(device)
        mu, _ = vae.encoder(xb)
        xh = vae.decoder(mu).clamp(0.0, 1.0)
        recs.append(xh.cpu())
        errs.append((xh - xb).abs().mean(dim=(1, 2, 3)).cpu())
    rec_all = torch.cat(recs, dim=0)
    err_all = torch.cat(errs, dim=0)
    worst_val_idx = torch.topk(err_all, k=min(k, len(err_all))).indices

    # Lowest-D-score prior samples (hardest / most artifacted prior samples)
    prior_imgs = sample_prior_images(vae.decoder, vae.latent_dim, 512, device=device, seed=seed + 99)
    d_scores = []
    for s in range(0, len(prior_imgs), 256):
        d_scores.append(torch.sigmoid(disc(prior_imgs[s : s + 256].to(device))).cpu())
    d_all = torch.cat(d_scores, dim=0)
    worst_prior_idx = torch.topk(d_all, k=min(k, len(d_all)), largest=False).indices

    fig, axes = plt.subplots(3, k, figsize=(k * 1.45, 4.7))
    for i in range(k):
        iv = int(worst_val_idx[i])
        ip = int(worst_prior_idx[i])
        axes[0, i].imshow(x_val[iv].permute(1, 2, 0).numpy())
        axes[0, i].set_title(f"L1={err_all[iv]:.3f}", fontsize=7.5)
        axes[1, i].imshow(rec_all[iv].permute(1, 2, 0).numpy())
        axes[2, i].imshow(prior_imgs[ip].permute(1, 2, 0).numpy())
        axes[2, i].set_title(f"D={d_all[ip]:.2f}", fontsize=7.5)
        for r in range(3):
            axes[r, i].axis("off")
    for r, lbl in enumerate(["Original\n(Worst VAL)", "VAE-GAN\nRecon", "Lowest-D\nPrior Sample"]):
        axes[r, 0].text(-0.12, 0.5, lbl, transform=axes[r, 0].transAxes, va="center", ha="right", fontsize=8, fontweight="bold")
    fig.suptitle("Milestone 2.4 — VAE-GAN Failure Cases (High-Error Recons & Artifacted Prior Samples)", fontsize=11, y=1.01)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Train Milestone 2.4 VAE-GAN (scratch discriminator).")
    p.add_argument("--vae-checkpoint", type=Path, required=True, help="Init E & D from selected M1 VAE checkpoint")
    p.add_argument("--data", type=Path, default=repo_root / "results" / "data" / "dataset.npz")
    p.add_argument("--member", default="TeamT12")
    p.add_argument("--run-id", default="m2_vaegan_default")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr-g", type=float, default=2e-4)
    p.add_argument("--lr-d", type=float, default=1e-4)
    p.add_argument("--lambda-kl", type=float, default=1.0)
    p.add_argument("--lambda-pix", type=float, default=25.0)
    p.add_argument("--lambda-feat", type=float, default=10.0)
    p.add_argument("--lambda-adv", type=float, default=1.0)
    p.add_argument("--real-label-smooth", type=float, default=0.9)
    p.add_argument("--fid-every", type=int, default=10, help="Evaluate FID every N epochs (0 disables)")
    p.add_argument("--fid-samples", type=int, default=2048, help="Brief requires >=2,048 images per FID point")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--results-dir", type=Path, default=repo_root / "results")
    p.add_argument("--ckpt-dir", type=Path, default=None)
    args = p.parse_args(argv)

    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else (args.results_dir / "checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_ckpt = ckpt_dir / f"{args.run_id}_last.pt"
    final_vae_ckpt = ckpt_dir / f"{args.run_id}_final.pt"
    final_disc_ckpt = ckpt_dir / f"{args.run_id}_disc_final.pt"

    arrays = load_dataset_arrays(args.data, include_test=False)
    x_tr = torch.from_numpy(arrays["x_train"]).permute(0, 3, 1, 2).float().div_(255.0)
    loader = DataLoader(TensorDataset(x_tr), batch_size=args.batch_size, shuffle=True, drop_last=True)

    raw_vae = torch.load(args.vae_checkpoint, map_location=dev, weights_only=False)
    vae_sd = raw_vae["model"] if isinstance(raw_vae, dict) and "model" in raw_vae else raw_vae
    latent_dim = int(vae_sd["encoder.fc_mu.weight"].shape[0])

    vae = VAE(latent_dim=latent_dim).to(dev)
    vae.load_state_dict(vae_sd)
    disc = ScratchDiscriminator(base_channels=32).to(dev)

    opt_e = torch.optim.Adam(vae.encoder.parameters(), lr=args.lr_g, betas=(0.5, 0.999))
    opt_g = torch.optim.Adam(vae.decoder.parameters(), lr=args.lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.999))

    history: list[dict] = []
    fid_points: list[dict] = []
    start_epoch = 0
    prior_elapsed = 0.0

    if resume_ckpt.is_file():
        ck = torch.load(resume_ckpt, map_location=dev, weights_only=False)
        vae.load_state_dict(ck["vae"])
        disc.load_state_dict(ck["disc"])
        opt_e.load_state_dict(ck["opt_e"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        start_epoch = int(ck["epoch"])
        prior_elapsed = float(ck.get("elapsed_s", 0.0))
        history = ck.get("history", [])
        fid_points = ck.get("fid_points", [])
        print(f"[{args.run_id}] Resumed from epoch {start_epoch}/{args.epochs}")

    real_feats_cache = None
    extractor = None
    if args.fid_every > 0:
        extractor = InceptionFeatureExtractor().to(dev)
        real_feats_cache = extract_inception_features(extractor, x_tr[: min(len(x_tr), 4096)], device=dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()

    for ep in range(start_epoch, args.epochs):
        vae.train()
        disc.train()
        sums = {"loss_d": 0.0, "loss_adv": 0.0, "loss_pix": 0.0, "loss_feat": 0.0, "loss_kl": 0.0}
        n_b = 0

        for (xb,) in loader:
            xb = xb.to(dev)
            bsz = xb.size(0)
            z_prior = torch.randn(bsz, latent_dim, device=dev)

            # 1. Update Discriminator (real vs recon vs prior-fake)
            with torch.no_grad():
                x_hat_d, _, _ = vae(xb)
                x_fake_d = vae.decoder(z_prior)
            logit_real = disc(xb)
            logit_rec = disc(x_hat_d)
            logit_fake = disc(x_fake_d)

            tgt_real = torch.full_like(logit_real, args.real_label_smooth)
            tgt_zero = torch.zeros_like(logit_rec)
            loss_d = (
                F.binary_cross_entropy_with_logits(logit_real, tgt_real)
                + 0.5 * F.binary_cross_entropy_with_logits(logit_rec, tgt_zero)
                + 0.5 * F.binary_cross_entropy_with_logits(logit_fake, tgt_zero)
            )
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
            opt_d.step()

            # 2. Update Encoder & Decoder
            x_hat, mu, logvar = vae(xb)
            x_fake = vae.decoder(z_prior)
            logvar_c = torch.clamp(logvar, -20.0, 10.0)
            loss_kl = (-0.5 * (1.0 + logvar_c - mu.pow(2) - logvar_c.exp()).sum(dim=1)).mean()
            loss_pix = F.l1_loss(x_hat, xb)

            with torch.no_grad():
                _, feats_real = disc.forward_with_features(xb)
            logit_rec_g, feats_rec = disc.forward_with_features(x_hat)
            logit_fake_g = disc(x_fake)

            loss_feat = sum(F.mse_loss(fr, ft) for fr, ft in zip(feats_rec, feats_real)) / len(feats_real)
            loss_adv = 0.5 * (
                F.binary_cross_entropy_with_logits(logit_rec_g, torch.ones_like(logit_rec_g))
                + F.binary_cross_entropy_with_logits(logit_fake_g, torch.ones_like(logit_fake_g))
            )

            loss_e = args.lambda_kl * loss_kl + args.lambda_feat * loss_feat
            loss_g = args.lambda_pix * loss_pix + args.lambda_feat * loss_feat + args.lambda_adv * loss_adv

            opt_e.zero_grad(set_to_none=True)
            opt_g.zero_grad(set_to_none=True)
            (loss_e + loss_g).backward()
            nn.utils.clip_grad_norm_(vae.parameters(), 5.0)
            opt_e.step()
            opt_g.step()

            sums["loss_d"] += float(loss_d.item())
            sums["loss_adv"] += float(loss_adv.item())
            sums["loss_pix"] += float(loss_pix.item())
            sums["loss_feat"] += float(loss_feat.item())
            sums["loss_kl"] += float(loss_kl.item())
            n_b += 1

        row = {"epoch": ep + 1, **{k: v / max(1, n_b) for k, v in sums.items()}}
        history.append(row)

        if args.fid_every > 0 and ((ep + 1) % args.fid_every == 0 or ep + 1 == args.epochs):
            gen_imgs = sample_prior_images(vae.decoder, latent_dim, max(2048, args.fid_samples), device=dev, seed=args.seed)
            fake_feats = extract_inception_features(extractor, gen_imgs, device=dev)
            fid_val = compute_fid_from_features(real_feats_cache, fake_feats)
            fid_points.append({"epoch": ep + 1, "fid": float(fid_val), "n_generated": len(gen_imgs)})
            print(f"[{args.run_id}] ep {ep+1:3d}/{args.epochs} | D={row['loss_d']:.3f} G_adv={row['loss_adv']:.3f} pix={row['loss_pix']:.4f} | FID={fid_val:.2f}")
        else:
            print(f"[{args.run_id}] ep {ep+1:3d}/{args.epochs} | D={row['loss_d']:.3f} G_adv={row['loss_adv']:.3f} pix={row['loss_pix']:.4f}")

        elapsed = prior_elapsed + (time.perf_counter() - t0)
        torch.save(
            {
                "vae": vae.state_dict(),
                "disc": disc.state_dict(),
                "opt_e": opt_e.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "epoch": ep + 1,
                "elapsed_s": elapsed,
                "history": history,
                "fid_points": fid_points,
            },
            resume_ckpt,
        )

    torch.save(vae.state_dict(), final_vae_ckpt)
    torch.save(disc.state_dict(), final_disc_ckpt)
    elapsed = prior_elapsed + (time.perf_counter() - t0)
    peak_mb = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 2) if dev.type == "cuda" else 0.0
    n_params = sum(p.numel() for p in vae.parameters()) + sum(p.numel() for p in disc.parameters())
    sha = sha256_file(final_vae_ckpt)

    record = {
        "run_id": args.run_id,
        "status": "completed",
        "member": args.member,
        "commit_hash": get_git_commit(),
        "seed": args.seed,
        "gpu": get_gpu_name(dev),
        "n_params": n_params,
        "config": {
            "latent_dim": latent_dim,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr_g": args.lr_g,
            "lr_d": args.lr_d,
            "lambda_kl": args.lambda_kl,
            "lambda_pix": args.lambda_pix,
            "lambda_feat": args.lambda_feat,
            "lambda_adv": args.lambda_adv,
            "real_label_smooth": args.real_label_smooth,
            "pretrained_loss_used": False,
        },
        "time_s": elapsed,
        "peak_gpu_mb": peak_mb,
        "checkpoint_path": str(final_vae_ckpt),
        "checkpoint_sha256": sha,
        "fid_points": fid_points,
        "history": history,
    }
    write_run_record(args.results_dir / "runs" / f"{args.run_id}.json", record)
    upsert_checkpoint_row(
        args.results_dir / "checkpoints.csv",
        {
            "model_id": args.run_id,
            "milestone": "M2.4",
            "member": args.member,
            "model_type": "vae_gan",
            "latent_dim": latent_dim,
            "checkpoint_file": final_vae_ckpt.name,
            "sha256": sha,
            "cloud_url": "<upload-to-drive>",
            "chosen": "YES",
        },
    )
    plot_vaegan_curves(history, fid_points, args.results_dir / "figures" / "vaegan_training_curves_and_fid.png")
    x_va = torch.from_numpy(arrays["x_val"]).permute(0, 3, 1, 2).float().div_(255.0)
    save_failure_cases_grid(
        vae, disc, x_va, dev, args.results_dir / "figures" / "vaegan_failure_cases.png", seed=args.seed
    )
    print(f"[{args.run_id}] Completed! Final checkpoint -> {final_vae_ckpt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
