"""Milestone 1.2 — Latent Space Analysis on VAL split using the selected VAE.

Produces all required Milestone 1.2 figures and diagnostics:
  1. 2D projections of VAL posterior means mu(x): t-SNE (`latent_tsne.png`) and UMAP (`latent_umap.png`).
  2. Single-axis latent traversals across the top-K most active dimensions (`latent_traversals.png`).
  3. Pairwise latent interpolations (linear & spherical) between different classes (`latent_interpolations.png`).
  4. Quantitative class-overlap analysis (1-NN confusion in latent space + centroid distances)
     and visual examples of the most overlapping class pair (`latent_overlap_summary.json`,
     `latent_class_overlap_matrix.png`, `latent_overlap_examples.png`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from common.constants import CLASS_NAMES, DEFAULT_SEED, NUM_CLASSES
from vae.evaluate import load_splits
from vae.model import VAE


def load_selected_vae(checkpoint_path: Path, device: torch.device, latent_dim: int | None = None) -> VAE:
    raw = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    if latent_dim is None:
        latent_dim = int(state_dict["encoder.fc_mu.weight"].shape[0])
    model = VAE(latent_dim=latent_dim).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def encode_latent_means(model: VAE, x: torch.Tensor, device: torch.device, batch_size: int = 256) -> np.ndarray:
    """Encode images deterministically to posterior means mu(x)."""
    model.eval()
    loader = DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=False)
    mus: list[np.ndarray] = []
    for (xb,) in loader:
        mu, _ = model.encoder(xb.to(device))
        mus.append(mu.cpu().numpy())
    return np.concatenate(mus, axis=0)


def slerp(z0: np.ndarray, z1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two latent vectors."""
    n0 = np.linalg.norm(z0)
    n1 = np.linalg.norm(z1)
    if n0 < 1e-8 or n1 < 1e-8:
        return (1.0 - alpha) * z0 + alpha * z1
    dot = float(np.clip(np.dot(z0 / n0, z1 / n1), -1.0, 1.0))
    omega = np.arccos(dot)
    if abs(omega) < 1e-5:
        return (1.0 - alpha) * z0 + alpha * z1
    so = np.sin(omega)
    return (np.sin((1.0 - alpha) * omega) / so) * z0 + (np.sin(alpha * omega) / so) * z1


def plot_2d_projection(coords: np.ndarray, y: np.ndarray, title: str, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(9, 7))
    for c in range(NUM_CLASSES):
        mask = y == c
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=16,
            alpha=0.75,
            color=cmap(c),
            label=f"{c}: {CLASS_NAMES[c]}",
        )
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5, frameon=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_latent_traversals(
    model: VAE,
    x_val: torch.Tensor,
    mu_val: np.ndarray,
    device: torch.device,
    out_png: Path,
    base_idx: int = 0,
    top_k: int = 6,
    n_steps: int = 9,
    span_std: float = 3.0,
) -> list[int]:
    """Traverse the top-K most active latent dimensions (highest Var(mu_k) on VAL) one at a time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    variances = mu_val.var(axis=0)
    top_dims = np.argsort(variances)[::-1][:top_k].tolist()
    stds = np.sqrt(np.maximum(variances, 1e-8))
    base_z = mu_val[base_idx].copy()
    alphas = np.linspace(-span_std, span_std, n_steps)

    fig, axes = plt.subplots(top_k, n_steps, figsize=(n_steps * 1.25, top_k * 1.35))
    if top_k == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, dim in enumerate(top_dims):
        zs = []
        for a in alphas:
            z_mod = base_z.copy()
            z_mod[dim] = base_z[dim] + a * stds[dim]
            zs.append(z_mod)
        z_tensor = torch.from_numpy(np.stack(zs)).float().to(device)
        imgs = model.decoder(z_tensor).cpu().permute(0, 2, 3, 1).clamp(0, 1).numpy()
        for c_idx in range(n_steps):
            axes[r, c_idx].imshow(imgs[c_idx])
            axes[r, c_idx].axis("off")
            if r == 0:
                axes[r, c_idx].set_title(f"{alphas[c_idx]:+.1f}σ", fontsize=8)
        axes[r, 0].text(
            -0.12,
            0.5,
            f"z[{dim}]\nVar={variances[dim]:.2f}",
            transform=axes[r, 0].transAxes,
            va="center",
            ha="right",
            fontsize=8,
            fontweight="bold",
        )

    fig.suptitle(f"Single-Axis Latent Traversals (Top-{top_k} Active Dimensions, VAL idx={base_idx})", fontsize=11, y=0.995)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return top_dims


@torch.no_grad()
def plot_latent_interpolations(
    model: VAE,
    x_val: torch.Tensor,
    y_val: np.ndarray,
    mu_val: np.ndarray,
    device: torch.device,
    out_png: Path,
    pairs: list[tuple[int, int]] | None = None,
    n_steps: int = 9,
    use_slerp: bool = True,
) -> None:
    """Interpolate in latent space between VAL images of two different Team T12 classes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if pairs is None:
        # Close (retriever vs retriever), medium (dhole vs retriever), far (chain saw vs squash)
        pairs = [(2, 3), (4, 2), (5, 9), (0, 6)]

    alphas = np.linspace(0.0, 1.0, n_steps)
    fig, axes = plt.subplots(len(pairs), n_steps + 2, figsize=((n_steps + 2) * 1.15, len(pairs) * 1.45))
    if len(pairs) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (c_a, c_b) in enumerate(pairs):
        idx_a = int(np.where(y_val == c_a)[0][0])
        idx_b = int(np.where(y_val == c_b)[0][0])
        z_a, z_b = mu_val[idx_a], mu_val[idx_b]

        zs = [slerp(z_a, z_b, float(a)) if use_slerp else ((1.0 - a) * z_a + a * z_b) for a in alphas]
        imgs = model.decoder(torch.from_numpy(np.stack(zs)).float().to(device)).cpu().permute(0, 2, 3, 1).clamp(0, 1).numpy()

        orig_a = x_val[idx_a].permute(1, 2, 0).clamp(0, 1).numpy()
        orig_b = x_val[idx_b].permute(1, 2, 0).clamp(0, 1).numpy()

        axes[r, 0].imshow(orig_a)
        axes[r, 0].axis("off")
        axes[r, 0].set_title(f"Orig {c_a}", fontsize=7.5)
        for k in range(n_steps):
            axes[r, k + 1].imshow(imgs[k])
            axes[r, k + 1].axis("off")
            if r == 0:
                axes[r, k + 1].set_title(f"α={alphas[k]:.2f}", fontsize=7.5)
        axes[r, n_steps + 1].imshow(orig_b)
        axes[r, n_steps + 1].axis("off")
        axes[r, n_steps + 1].set_title(f"Orig {c_b}", fontsize=7.5)
        axes[r, 0].text(
            -0.12,
            0.5,
            f"{CLASS_NAMES[c_a]}\n→ {CLASS_NAMES[c_b]}",
            transform=axes[r, 0].transAxes,
            va="center",
            ha="right",
            fontsize=7.5,
            fontweight="bold",
        )

    mode_str = "SLERP" if use_slerp else "Linear"
    fig.suptitle(f"Latent Space Interpolations ({mode_str}) Between Team T12 Classes (VAL)", fontsize=11, y=0.995)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def analyze_class_overlap(
    x_val: torch.Tensor,
    y_val: np.ndarray,
    mu_val: np.ndarray,
    results_dir: Path,
) -> dict:
    """Compute 1-NN cross-class confusion in latent space + centroid distances and plot examples."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Pairwise Euclidean distances on VAL latent means
    sq_norms = np.sum(mu_val ** 2, axis=1, keepdims=True)
    dists = np.maximum(sq_norms + sq_norms.T - 2.0 * (mu_val @ mu_val.T), 0.0)
    np.fill_diagonal(dists, np.inf)
    nn_idx = np.argmin(dists, axis=1)
    nn_labels = y_val[nn_idx]

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for yt, yp in zip(y_val, nn_labels):
        cm[int(yt), int(yp)] += 1

    # Symmetric cross-class overlap count (i != j)
    pair_scores: list[dict[str, object]] = []
    for i in range(NUM_CLASSES):
        for j in range(i + 1, NUM_CLASSES):
            cross = int(cm[i, j] + cm[j, i])
            c_i = mu_val[y_val == i].mean(axis=0)
            c_j = mu_val[y_val == j].mean(axis=0)
            centroid_dist = float(np.linalg.norm(c_i - c_j))
            pair_scores.append(
                {
                    "class_a": i,
                    "name_a": CLASS_NAMES[i],
                    "class_b": j,
                    "name_b": CLASS_NAMES[j],
                    "one_nn_cross_confusions": cross,
                    "centroid_l2_distance": round(centroid_dist, 4),
                }
            )
    pair_scores.sort(key=lambda d: (-int(d["one_nn_cross_confusions"]), float(d["centroid_l2_distance"])))
    top_pair = pair_scores[0]

    # Plot 1-NN confusion heatmap
    figs_dir = results_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels([f"{c}: {CLASS_NAMES[c][:10]}" for c in range(NUM_CLASSES)], rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels([f"{c}: {CLASS_NAMES[c][:14]}" for c in range(NUM_CLASSES)], fontsize=8)
    for r in range(NUM_CLASSES):
        for c in range(NUM_CLASSES):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=7.5)
    ax.set_title("VAL Latent Space 1-NN Class Overlap Matrix (Posterior Means μ)", fontsize=11)
    ax.set_xlabel("Nearest-Neighbour Class")
    ax.set_ylabel("True Class")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(figs_dir / "latent_class_overlap_matrix.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # Plot concrete nearest-neighbour overlapping examples from the top overlapping pair
    ca, cb = int(top_pair["class_a"]), int(top_pair["class_b"])
    cross_indices = [
        (i, int(nn_idx[i]))
        for i in range(len(y_val))
        if (y_val[i] == ca and nn_labels[i] == cb) or (y_val[i] == cb and nn_labels[i] == ca)
    ][:6]

    if cross_indices:
        fig, axes = plt.subplots(2, len(cross_indices), figsize=(len(cross_indices) * 1.8, 3.8))
        if len(cross_indices) == 1:
            axes = np.array([[axes[0]], [axes[1]]])
        for col, (i_src, i_nn) in enumerate(cross_indices):
            axes[0, col].imshow(x_val[i_src].permute(1, 2, 0).clamp(0, 1).numpy())
            axes[0, col].set_title(f"True: {CLASS_NAMES[int(y_val[i_src])][:14]}", fontsize=7.5)
            axes[0, col].axis("off")
            axes[1, col].imshow(x_val[i_nn].permute(1, 2, 0).clamp(0, 1).numpy())
            axes[1, col].set_title(f"1-NN: {CLASS_NAMES[int(y_val[i_nn])][:14]}", fontsize=7.5)
            axes[1, col].axis("off")
        fig.suptitle(
            f"Most Overlapping Classes in Latent Space: {CLASS_NAMES[ca]} vs {CLASS_NAMES[cb]}",
            fontsize=10.5,
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(figs_dir / "latent_overlap_examples.png", dpi=170, bbox_inches="tight")
        plt.close(fig)

    summary = {
        "one_nn_val_accuracy": float(np.mean(nn_labels == y_val)),
        "most_overlapping_pair": top_pair,
        "top_5_overlapping_pairs": pair_scores[:5],
        "one_nn_confusion_matrix": cm.tolist(),
    }
    (results_dir / "latent_overlap_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Run Milestone 1.2 Latent Space Analysis on VAL.")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to selected VAE .pt checkpoint")
    p.add_argument("--data", type=Path, default=repo_root / "results" / "data" / "dataset.npz")
    p.add_argument("--results-dir", type=Path, default=repo_root / "results")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--top-k", type=int, default=6, help="Number of most active dimensions to traverse")
    args = p.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_selected_vae(args.checkpoint, device=dev)
    _, _, x_val, y_val_t = load_splits(args.data)
    y_val = y_val_t.numpy()
    mu_val = encode_latent_means(model, x_val, device=dev)

    figs_dir = args.results_dir / "figures"

    # 1. t-SNE projection
    from sklearn.manifold import TSNE

    tsne = TSNE(n_components=2, perplexity=30, random_state=args.seed, init="pca", learning_rate="auto")
    tsne_coords = tsne.fit_transform(mu_val)
    plot_2d_projection(tsne_coords, y_val, "t-SNE of VAL Latent Means μ(x) — Selected VAE", figs_dir / "latent_tsne.png")

    # 2. UMAP projection (optional if umap-learn is installed)
    try:
        import umap

        reducer = umap.UMAP(n_components=2, random_state=args.seed)
        umap_coords = reducer.fit_transform(mu_val)
        plot_2d_projection(umap_coords, y_val, "UMAP of VAL Latent Means μ(x) — Selected VAE", figs_dir / "latent_umap.png")
    except ImportError:
        print("[info] umap-learn not installed; generated t-SNE projection only.")

    # 3. Single-axis traversals of top-K active dimensions
    top_dims = plot_latent_traversals(
        model, x_val, mu_val, device=dev, out_png=figs_dir / "latent_traversals.png", base_idx=0, top_k=args.top_k
    )

    # 4. Pairwise class interpolations
    plot_latent_interpolations(model, x_val, y_val, mu_val, device=dev, out_png=figs_dir / "latent_interpolations.png")

    # 5. Quantitative & visual class-overlap analysis
    overlap = analyze_class_overlap(x_val, y_val, mu_val, results_dir=args.results_dir)
    print(f"Latent analysis complete! Top active dims={top_dims}")
    print(f"Most overlapping pair: {overlap['most_overlapping_pair']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
