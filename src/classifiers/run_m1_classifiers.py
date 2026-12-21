"""Orchestrate all Milestone 1.3 classifiers, 10% label efficiency (3 seeds), Tables 1.3 & 1.4, and TEST confusion matrix."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from classifiers.models import (
    EncoderClassifier,
    LinearProbe,
    MLPProbe,
    build_pretrained_resnet18,
)
from classifiers.train import evaluate_classifier, train_classifier_step_budget
from common.constants import CLASS_NAMES, DEFAULT_SEED, NUM_CLASSES
from common.data import (
    T12ImageDataset,
    build_or_load_10pct_subset,
    compute_train_channel_stats,
    get_shared_image_transforms,
    load_dataset_arrays,
)
from common.tracking import upsert_checkpoint_row
from latent.analyze import encode_latent_means, load_selected_vae

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def plot_confusion_matrix(cm: list[list[int]], title: str, out_png: Path) -> tuple[int, int, int]:
    """Plot 10x10 TEST confusion matrix and return (true_cls, pred_cls, count) of most confused pair."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = np.asarray(cm, dtype=int)
    off = arr.copy()
    np.fill_diagonal(off, -1)
    r_max, c_max = np.unravel_index(np.argmax(off), off.shape)
    max_count = int(off[r_max, c_max])

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels([f"{c}: {CLASS_NAMES[c][:11]}" for c in range(NUM_CLASSES)], rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels([f"{c}: {CLASS_NAMES[c][:14]}" for c in range(NUM_CLASSES)], fontsize=8)
    for r in range(NUM_CLASSES):
        for c in range(NUM_CLASSES):
            color = "white" if arr[r, c] > arr.max() * 0.55 else "black"
            ax.text(c, r, str(arr[r, c]), ha="center", va="center", color=color, fontsize=8)
    ax.set_title(
        f"{title}\nMost confused: {CLASS_NAMES[int(r_max)]} → {CLASS_NAMES[int(c_max)]} ({max_count})",
        fontsize=10.5,
    )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return int(r_max), int(c_max), max_count


def _build_model(model_type: str, trial: dict, latent_dim: int, vae_ckpt: Path, device: torch.device) -> torch.nn.Module:
    if model_type == "linear_probe":
        return LinearProbe(latent_dim=latent_dim)
    if model_type == "mlp_probe":
        return MLPProbe(
            latent_dim=latent_dim,
            hidden_dim=int(trial.get("hidden_dim", 256)),
            dropout=float(trial.get("dropout", 0.2)),
        )
    if model_type == "finetuned_encoder":
        m = EncoderClassifier(latent_dim=latent_dim, dropout=float(trial.get("dropout", 0.2)))
        m.load_vae_encoder_weights(vae_ckpt, device=device)
        return m
    if model_type == "supervised_baseline":
        return EncoderClassifier(latent_dim=latent_dim, dropout=float(trial.get("dropout", 0.2)))
    if model_type == "pretrained_resnet18":
        return build_pretrained_resnet18()
    raise ValueError(f"Unknown model_type: {model_type}")


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Run Milestone 1.3 Classifiers & Label Efficiency study.")
    p.add_argument("--config", type=Path, default=repo_root / "configs" / "m1_classifiers.json")
    p.add_argument("--data", type=Path, default=repo_root / "results" / "data" / "dataset.npz")
    p.add_argument("--vae-checkpoint", type=Path, required=True, help="Selected VAE checkpoint (.pt)")
    p.add_argument("--member", default="TeamT12")
    p.add_argument("--results-dir", type=Path, default=repo_root / "results")
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--eval-test", action="store_true", help="Evaluate final chosen models once on official TEST split")
    p.add_argument("--max-steps", type=int, default=None, help="Override max_steps (e.g. for smoke tests)")
    args = p.parse_args(argv)

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    proto = cfg["protocol"]
    max_trials = int(proto["max_trials_per_model"])
    max_steps = args.max_steps if args.max_steps is not None else int(proto["max_steps"])
    eval_every = min(int(proto["eval_every_steps"]), max_steps)
    patience = int(proto["early_stopping_patience"])
    batch_size = int(proto["batch_size"])
    default_seed = int(proto.get("default_seed", DEFAULT_SEED))
    eff_seeds = [int(s) for s in proto["label_efficiency_seeds"]]
    aug_cfg = proto["augmentation"]

    ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else (args.results_dir / "checkpoints")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Enforce <= 8 hyperparameter trials per model
    for m_name, m_spec in cfg["models"].items():
        if len(m_spec["trials"]) > max_trials:
            raise ValueError(f"Model {m_name} has {len(m_spec['trials'])} trials, exceeding limit {max_trials}.")

    arrays = load_dataset_arrays(args.data, include_test=args.eval_test)
    x_tr_u8, y_tr_np = arrays["x_train"], arrays["y_train"]
    x_va_u8, y_va_np = arrays["x_val"], arrays["y_val"]
    x_te_u8 = arrays.get("x_test")
    y_te_np = arrays.get("y_test")

    # Fit channel normalisation strictly on TRAIN
    tr_mean, tr_std = compute_train_channel_stats(x_tr_u8)

    # Fixed-seed 10% stratified TRAIN subset (saved once, reused in M1 & M2)
    idx_10pct = build_or_load_10pct_subset(y_tr_np.tolist(), out_dir=args.data.parent, fraction=0.10, seed=default_seed)

    # Encode un-augmented images ONCE with frozen VAE encoder for linear & MLP probes
    vae = load_selected_vae(args.vae_checkpoint, device=dev)
    latent_dim = vae.latent_dim
    x_tr_t = torch.from_numpy(x_tr_u8).permute(0, 3, 1, 2).float().div_(255.0)
    x_va_t = torch.from_numpy(x_va_u8).permute(0, 3, 1, 2).float().div_(255.0)
    mu_tr = torch.from_numpy(encode_latent_means(vae, x_tr_t, device=dev)).float()
    mu_va = torch.from_numpy(encode_latent_means(vae, x_va_t, device=dev)).float()
    y_tr_t = torch.from_numpy(y_tr_np).long()
    y_va_t = torch.from_numpy(y_va_np).long()

    mu_te = y_te_t = None
    if args.eval_test and x_te_u8 is not None and y_te_np is not None:
        x_te_t = torch.from_numpy(x_te_u8).permute(0, 3, 1, 2).float().div_(255.0)
        mu_te = torch.from_numpy(encode_latent_means(vae, x_te_t, device=dev)).float()
        y_te_t = torch.from_numpy(y_te_np).long()

    def make_loaders(model_type: str, subset_indices: list[int] | None = None):
        if model_type in ("linear_probe", "mlp_probe"):
            if subset_indices is not None:
                ds_tr = TensorDataset(mu_tr[subset_indices], y_tr_t[subset_indices])
            else:
                ds_tr = TensorDataset(mu_tr, y_tr_t)
            ds_va = TensorDataset(mu_va, y_va_t)
            ds_te = TensorDataset(mu_te, y_te_t) if (mu_te is not None and y_te_t is not None) else None
        else:
            is_resnet = model_type == "pretrained_resnet18"
            img_sz = 224 if is_resnet else 64
            mean_use = IMAGENET_MEAN if is_resnet else tr_mean
            std_use = IMAGENET_STD if is_resnet else tr_std
            tf_tr = get_shared_image_transforms(True, mean_use, std_use, image_size=img_sz, aug_cfg=aug_cfg)
            tf_va = get_shared_image_transforms(False, mean_use, std_use, image_size=img_sz)
            if subset_indices is not None:
                ds_tr = T12ImageDataset(x_tr_u8[subset_indices], y_tr_np[subset_indices], transform=tf_tr)
            else:
                ds_tr = T12ImageDataset(x_tr_u8, y_tr_np, transform=tf_tr)
            ds_va = T12ImageDataset(x_va_u8, y_va_np, transform=tf_va)
            ds_te = T12ImageDataset(x_te_u8, y_te_np, transform=tf_va) if (x_te_u8 is not None and y_te_np is not None) else None

        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)
        dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False)
        dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False) if ds_te is not None else None
        return dl_tr, dl_va, dl_te

    # 1. Run all 100%-label trials and select best per model on VAL macro-F1
    best_100: dict[str, dict] = {}
    best_trial_cfg: dict[str, dict] = {}

    for m_name, m_spec in cfg["models"].items():
        m_type = m_spec["type"]
        dl_tr, dl_va, dl_te = make_loaders(m_type, subset_indices=None)
        trial_records: list[tuple[dict, dict]] = []

        for trial in m_spec["trials"]:
            run_id = f"m1_{m_name}_{trial['trial_id']}"
            model = _build_model(m_type, trial, latent_dim, args.vae_checkpoint, dev)
            rec = train_classifier_step_budget(
                run_id=run_id,
                model=model,
                train_loader=dl_tr,
                val_loader=dl_va,
                device=dev,
                lr=float(trial["lr"]),
                weight_decay=float(trial.get("weight_decay", 1e-4)),
                max_steps=max_steps,
                eval_every_steps=eval_every,
                patience=patience,
                seed=default_seed,
                member=args.member,
                config={"model_type": m_type, "label_fraction": 1.0, **trial},
                results_dir=args.results_dir,
                ckpt_dir=ckpt_dir,
                test_loader=None,  # Never touch TEST during model selection!
            )
            trial_records.append((trial, rec))

        best_t, best_r = max(trial_records, key=lambda pair: float(pair[1]["val_metrics"]["macro_f1"]))

        # Evaluate ONLY the chosen best trial once on TEST (if --eval-test)
        if args.eval_test and dl_te is not None:
            model = _build_model(m_type, best_t, latent_dim, args.vae_checkpoint, dev).to(dev)
            model.load_state_dict(torch.load(best_r["checkpoint_path"], map_location=dev, weights_only=False))
            tm = evaluate_classifier(model, dl_te, dev)
            best_r["test_metrics"] = {
                "top1_acc": tm["top1_acc"],
                "macro_f1": tm["macro_f1"],
                "loss": tm["loss"],
                "confusion_matrix": tm["confusion_matrix"],
            }
            (args.results_dir / "runs" / f"{best_r['run_id']}.json").write_text(
                json.dumps(best_r, indent=2) + "\n", encoding="utf-8"
            )

        best_100[m_name] = best_r
        best_trial_cfg[m_name] = best_t

        upsert_checkpoint_row(
            args.results_dir / "checkpoints.csv",
            {
                "model_id": best_r["run_id"],
                "milestone": "M1",
                "member": args.member,
                "model_type": m_type,
                "latent_dim": latent_dim if m_type != "pretrained_resnet18" else "",
                "checkpoint_file": Path(best_r["checkpoint_path"]).name,
                "sha256": best_r["checkpoint_sha256"],
                "cloud_url": "<upload-to-drive>",
                "chosen": "YES",
            },
        )

    # Write Table 1.3 (Classifiers at 100% labels)
    t13_fields = [
        "model", "best_run_id", "val_top1_acc", "val_macro_f1",
        "test_top1_acc", "test_macro_f1", "n_params", "time_s",
        "inference_ms_per_image", "peak_gpu_mb",
    ]
    with (args.results_dir / "table_1_3.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=t13_fields)
        w.writeheader()
        for m_name, r in best_100.items():
            vm = r["val_metrics"]
            tm = r.get("test_metrics") or {}
            w.writerow(
                {
                    "model": m_name,
                    "best_run_id": r["run_id"],
                    "val_top1_acc": f"{vm['top1_acc']:.4f}",
                    "val_macro_f1": f"{vm['macro_f1']:.4f}",
                    "test_top1_acc": f"{tm['top1_acc']:.4f}" if "top1_acc" in tm else "",
                    "test_macro_f1": f"{tm['macro_f1']:.4f}" if "macro_f1" in tm else "",
                    "n_params": r["n_params"],
                    "time_s": f"{r['time_s']:.1f}",
                    "inference_ms_per_image": f"{r['inference_ms_per_image']:.4f}",
                    "peak_gpu_mb": f"{r['peak_gpu_mb']:.1f}",
                }
            )

    # Plot TEST confusion matrix of best non-pretrained classifier (by VAL macro-F1)
    non_pretrained = {k: v for k, v in best_100.items() if k != "pretrained_resnet18"}
    best_cls_name = max(non_pretrained, key=lambda k: float(non_pretrained[k]["val_metrics"]["macro_f1"]))
    best_cls_rec = non_pretrained[best_cls_name]
    if best_cls_rec.get("test_metrics") and "confusion_matrix" in best_cls_rec["test_metrics"]:
        plot_confusion_matrix(
            best_cls_rec["test_metrics"]["confusion_matrix"],
            title=f"TEST Confusion Matrix — Best M1 Classifier ({best_cls_name})",
            out_png=args.results_dir / "figures" / "m1_best_classifier_confusion_matrix.png",
        )

    # 2. Label efficiency at 10% of TRAIN labels with 3 seeds (reusing chosen settings unchanged!)
    eff_models = ["linear_probe", "finetuned_encoder", "supervised_baseline"]
    t14_fields = [
        "model",
        "val_acc_100", "val_f1_100", "test_acc_100", "test_f1_100",
        "val_acc_10_mean", "val_acc_10_std", "val_f1_10_mean", "val_f1_10_std",
        "test_acc_10_mean", "test_acc_10_std", "test_f1_10_mean", "test_f1_10_std",
    ]
    t14_rows = []
    for m_name in eff_models:
        m_type = cfg["models"][m_name]["type"]
        chosen_t = best_trial_cfg[m_name]
        dl_tr_10, dl_va, dl_te = make_loaders(m_type, subset_indices=idx_10pct)

        val_accs, val_f1s, test_accs, test_f1s = [], [], [], []
        for s in eff_seeds:
            run_id = f"m1_{m_name}_10pct_s{s}"
            model = _build_model(m_type, chosen_t, latent_dim, args.vae_checkpoint, dev)
            rec = train_classifier_step_budget(
                run_id=run_id,
                model=model,
                train_loader=dl_tr_10,
                val_loader=dl_va,
                device=dev,
                lr=float(chosen_t["lr"]),
                weight_decay=float(chosen_t.get("weight_decay", 1e-4)),
                max_steps=max_steps,
                eval_every_steps=eval_every,
                patience=patience,
                seed=s,
                member=args.member,
                config={"model_type": m_type, "label_fraction": 0.10, **chosen_t},
                results_dir=args.results_dir,
                ckpt_dir=ckpt_dir,
                test_loader=dl_te if args.eval_test else None,
            )
            val_accs.append(float(rec["val_metrics"]["top1_acc"]))
            val_f1s.append(float(rec["val_metrics"]["macro_f1"]))
            if rec.get("test_metrics"):
                test_accs.append(float(rec["test_metrics"]["top1_acc"]))
                test_f1s.append(float(rec["test_metrics"]["macro_f1"]))

        r100 = best_100[m_name]
        tm100 = r100.get("test_metrics") or {}
        t14_rows.append(
            {
                "model": m_name,
                "val_acc_100": f"{r100['val_metrics']['top1_acc']:.4f}",
                "val_f1_100": f"{r100['val_metrics']['macro_f1']:.4f}",
                "test_acc_100": f"{tm100['top1_acc']:.4f}" if "top1_acc" in tm100 else "",
                "test_f1_100": f"{tm100['macro_f1']:.4f}" if "macro_f1" in tm100 else "",
                "val_acc_10_mean": f"{statistics.mean(val_accs):.4f}",
                "val_acc_10_std": f"{statistics.stdev(val_accs):.4f}" if len(val_accs) > 1 else "0.0000",
                "val_f1_10_mean": f"{statistics.mean(val_f1s):.4f}",
                "val_f1_10_std": f"{statistics.stdev(val_f1s):.4f}" if len(val_f1s) > 1 else "0.0000",
                "test_acc_10_mean": f"{statistics.mean(test_accs):.4f}" if test_accs else "",
                "test_acc_10_std": f"{statistics.stdev(test_accs):.4f}" if len(test_accs) > 1 else "",
                "test_f1_10_mean": f"{statistics.mean(test_f1s):.4f}" if test_f1s else "",
                "test_f1_10_std": f"{statistics.stdev(test_f1s):.4f}" if len(test_f1s) > 1 else "",
            }
        )

    with (args.results_dir / "table_1_4.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=t14_fields)
        w.writeheader()
        w.writerows(t14_rows)

    print("Milestone 1.3 classifiers & label efficiency study complete! Wrote table_1_3.csv and table_1_4.csv.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
