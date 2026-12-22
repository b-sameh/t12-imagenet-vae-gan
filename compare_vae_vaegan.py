"""Milestone 2.4 — Side-by-side comparison of VAE vs. VAE-GAN (Table 2.4 + Recons + Interpolations)."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from classifiers.models import LinearProbe
from classifiers.train import train_classifier_step_budget
from common.constants import CLASS_NAMES, DEFAULT_SEED, NUM_CLASSES
from common.data import load_dataset_arrays
from latent.analyze import encode_latent_means, load_selected_vae, slerp


@torch.no_grad()
def plot_side_by_side_recons(vae, vaegan, x_val: torch.Tensor, y_val: np.ndarray, dev: torch.device, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = [int(np.where(y_val == c)[0][0]) for c in range(NUM_CLASSES)]
    xs = x_val[picks].to(dev)
    mu_v, _ = vae.encoder(xs)
    rec_v = vae.decoder(mu_v).cpu().clamp(0, 1)
    mu_g, _ = vaegan.encoder(xs)
    rec_g = vaegan.decoder(mu_g).cpu().clamp(0, 1)

    fig, axes = plt.subplots(3, NUM_CLASSES, figsize=(NUM_CLASSES * 1.45, 4.7))
    for i in range(NUM_CLASSES):
        axes[0, i].imshow(xs[i].cpu().permute(1, 2, 0).numpy())
        axes[1, i].imshow(rec_v[i].permute(1, 2, 0).numpy())
        axes[2, i].imshow(rec_g[i].permute(1, 2, 0).numpy())
        axes[0, i].set_title(f"{i}: {CLASS_NAMES[i][:12]}", fontsize=7.5)
        for r in range(3):
            axes[r, i].axis("off")
    for r, lbl in enumerate(["Original\n(VAL)", "VAE\nRecon", "VAE-GAN\nRecon"]):
        axes[r, 0].text(-0.12, 0.5, lbl, transform=axes[r, 0].transAxes, va="center", ha="right", fontsize=8.5, fontweight="bold")
    fig.suptitle("Same VAL Images: Original vs. VAE vs. VAE-GAN Reconstructions", fontsize=11, y=1.01)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_side_by_side_interpolations(vae, vaegan, x_val: torch.Tensor, y_val: np.ndarray, dev: torch.device, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = [(2, 3), (5, 9)]
    n_steps = 9
    alphas = np.linspace(0.0, 1.0, n_steps)
    fig, axes = plt.subplots(len(pairs) * 2, n_steps, figsize=(n_steps * 1.2, len(pairs) * 2.55))

    for pi, (ca, cb) in enumerate(pairs):
        ia = int(np.where(y_val == ca)[0][0])
        ib = int(np.where(y_val == cb)[0][0])
        pair_x = x_val[[ia, ib]].to(dev)
        for offset, (model, tag) in enumerate([(vae, "VAE"), (vaegan, "VAE-GAN")]):
            r = pi * 2 + offset
            mu, _ = model.encoder(pair_x)
            za, zb = mu[0].cpu().numpy(), mu[1].cpu().numpy()
            zs = torch.from_numpy(np.stack([slerp(za, zb, float(a)) for a in alphas])).float().to(dev)
            imgs = model.decoder(zs).cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy()
            for k in range(n_steps):
                axes[r, k].imshow(imgs[k])
                axes[r, k].axis("off")
                if r == 0:
                    axes[r, k].set_title(f"α={alphas[k]:.2f}", fontsize=7.5)
            axes[r, 0].text(-0.12, 0.5, f"{tag}\n{ca}→{cb}", transform=axes[r, 0].transAxes, va="center", ha="right", fontsize=8, fontweight="bold")
    fig.suptitle("Latent Interpolations (SLERP) — Same Pairs: VAE vs. VAE-GAN", fontsize=11, y=0.995)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Compare VAE vs. VAE-GAN (Table 2.4 + side-by-side figures).")
    p.add_argument("--vae-checkpoint", type=Path, required=True)
    p.add_argument("--vaegan-checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, default=repo_root / "results" / "data" / "dataset.npz")
    p.add_argument("--member", default="TeamT12")
    p.add_argument("--results-dir", type=Path, default=repo_root / "results")
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--eval-test", action="store_true")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = p.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else (args.results_dir / "checkpoints")
    vae = load_selected_vae(args.vae_checkpoint, device=dev)
    vaegan = load_selected_vae(args.vaegan_checkpoint, device=dev)

    arrays = load_dataset_arrays(args.data, include_test=args.eval_test)
    x_tr_t = torch.from_numpy(arrays["x_train"]).permute(0, 3, 1, 2).float().div_(255.0)
    x_va_t = torch.from_numpy(arrays["x_val"]).permute(0, 3, 1, 2).float().div_(255.0)
    y_tr_t = torch.from_numpy(arrays["y_train"]).long()
    y_va_t = torch.from_numpy(arrays["y_val"]).long()
    x_te_t = torch.from_numpy(arrays["x_test"]).permute(0, 3, 1, 2).float().div_(255.0) if args.eval_test else None
    y_te_t = torch.from_numpy(arrays["y_test"]).long() if args.eval_test else None

    figs_dir = args.results_dir / "figures"
    plot_side_by_side_recons(vae, vaegan, x_va_t, arrays["y_val"], dev, figs_dir / "vaegan_vs_vae_recons.png")
    plot_side_by_side_interpolations(vae, vaegan, x_va_t, arrays["y_val"], dev, figs_dir / "vaegan_vs_vae_interpolations.png")

    # Table 2.4 — Linear probe on VAE encoder vs. VAE-GAN encoder
    rows = []
    for tag, model in [("vae", vae), ("vae_gan", vaegan)]:
        mu_tr = torch.from_numpy(encode_latent_means(model, x_tr_t, device=dev)).float()
        mu_va = torch.from_numpy(encode_latent_means(model, x_va_t, device=dev)).float()
        dl_tr = DataLoader(TensorDataset(mu_tr, y_tr_t), batch_size=128, shuffle=True)
        dl_va = DataLoader(TensorDataset(mu_va, y_va_t), batch_size=128, shuffle=False)
        dl_te = None
        if args.eval_test and x_te_t is not None and y_te_t is not None:
            mu_te = torch.from_numpy(encode_latent_means(model, x_te_t, device=dev)).float()
            dl_te = DataLoader(TensorDataset(mu_te, y_te_t), batch_size=128, shuffle=False)

        probe = LinearProbe(latent_dim=model.latent_dim, num_classes=NUM_CLASSES)
        rec = train_classifier_step_budget(
            run_id=f"m2_repr_linear_{tag}",
            model=probe,
            train_loader=dl_tr,
            val_loader=dl_va,
            device=dev,
            lr=0.005,
            weight_decay=1e-4,
            max_steps=1500,
            eval_every_steps=100,
            patience=6,
            seed=args.seed,
            member=args.member,
            config={"encoder": tag, "probe": "linear"},
            results_dir=args.results_dir,
            ckpt_dir=ckpt_dir,
            test_loader=dl_te,
        )
        vm = rec["val_metrics"]
        tm = rec.get("test_metrics") or {}
        rows.append(
            {
                "encoder": tag,
                "val_top1_acc": f"{vm['top1_acc']:.4f}",
                "val_macro_f1": f"{vm['macro_f1']:.4f}",
                "test_top1_acc": f"{tm['top1_acc']:.4f}" if "top1_acc" in tm else "",
                "test_macro_f1": f"{tm['macro_f1']:.4f}" if "macro_f1" in tm else "",
            }
        )

    fields = ["encoder", "val_top1_acc", "val_macro_f1", "test_top1_acc", "test_macro_f1"]
    with (args.results_dir / "table_2_4.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("M2.4 comparison complete! Wrote table_2_4.csv and side-by-side figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
