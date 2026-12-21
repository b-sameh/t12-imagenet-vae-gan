"""Milestone 2.1 — Train & compare the three advanced classifiers (Table 2.1 + curves + best selection).

Writes:
  - `results/runs/m2_<model>_<trial>.json` (every trial, including failed ones)
  - `results/table_2_1.csv` (3 advanced classifiers + M1 classifiers from table_1_3.csv if present)
  - `results/selected_m2_classifier.json` (best of the 3 by VAL macro-F1 -> advances to M2.2 & M2.5)
  - `results/figures/m2_advanced_classifiers_curves.png`
  - Updates `results/checkpoints.csv`
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from classifiers.m2_models import build_m2_classifier
from classifiers.train import evaluate_classifier, train_classifier_step_budget
from common.constants import DEFAULT_SEED
from common.data import (
    T12ImageDataset,
    compute_train_channel_stats,
    get_shared_image_transforms,
    load_dataset_arrays,
)
from common.tracking import upsert_checkpoint_row


def plot_classifier_curves(best_records: dict[str, dict], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for name, rec in best_records.items():
        hist = rec.get("history", [])
        if not hist:
            continue
        steps = [h["step"] for h in hist]
        axes[0].plot(steps, [h["train_loss"] for h in hist], label=name, linewidth=1.8)
        axes[1].plot(steps, [h["val_top1_acc"] for h in hist], label=name, linewidth=1.8)
        axes[2].plot(steps, [h["val_macro_f1"] for h in hist], label=name, linewidth=1.8)

    axes[0].set_title("Training Loss")
    axes[0].set_ylabel("Cross-Entropy")
    axes[1].set_title("VAL Top-1 Accuracy")
    axes[1].set_ylabel("Accuracy")
    axes[2].set_title("VAL Macro-F1")
    axes[2].set_ylabel("Macro-F1")
    for ax in axes:
        ax.set_xlabel("Training Step")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.suptitle("Milestone 2.1 — Advanced Classifiers Training & Validation Curves", fontsize=12)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Run Milestone 2.1 — Three Advanced Classifiers.")
    p.add_argument("--config", type=Path, default=repo_root / "configs" / "m2_classifiers.json")
    p.add_argument("--data", type=Path, default=repo_root / "results" / "data" / "dataset.npz")
    p.add_argument("--member", default="TeamT12")
    p.add_argument("--results-dir", type=Path, default=repo_root / "results")
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--eval-test", action="store_true", help="Evaluate best chosen trials once on official TEST split")
    p.add_argument("--max-steps", type=int, default=None)
    args = p.parse_args(argv)

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    proto = cfg["protocol"]
    max_trials = int(proto["max_trials_per_model"])
    max_steps = args.max_steps if args.max_steps is not None else int(proto["max_steps"])
    eval_every = min(int(proto["eval_every_steps"]), max_steps)
    patience = int(proto["early_stopping_patience"])
    batch_size = int(proto["batch_size"])
    seed = int(proto.get("default_seed", DEFAULT_SEED))
    aug_cfg = proto["augmentation"]

    ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else (args.results_dir / "checkpoints")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for m_name, m_spec in cfg["models"].items():
        if len(m_spec["trials"]) > max_trials:
            raise ValueError(f"{m_name} exceeds {max_trials}-trial limit")

    arrays = load_dataset_arrays(args.data, include_test=args.eval_test)
    tr_mean, tr_std = compute_train_channel_stats(arrays["x_train"])
    tf_tr = get_shared_image_transforms(True, tr_mean, tr_std, image_size=64, aug_cfg=aug_cfg)
    tf_va = get_shared_image_transforms(False, tr_mean, tr_std, image_size=64)

    dl_tr = DataLoader(T12ImageDataset(arrays["x_train"], arrays["y_train"], transform=tf_tr), batch_size=batch_size, shuffle=True)
    dl_va = DataLoader(T12ImageDataset(arrays["x_val"], arrays["y_val"], transform=tf_va), batch_size=batch_size, shuffle=False)
    dl_te = (
        DataLoader(T12ImageDataset(arrays["x_test"], arrays["y_test"], transform=tf_va), batch_size=batch_size, shuffle=False)
        if args.eval_test
        else None
    )

    best_per_model: dict[str, dict] = {}
    best_trial_per_model: dict[str, dict] = {}

    for m_name, m_spec in cfg["models"].items():
        trial_pairs: list[tuple[dict, dict]] = []
        for trial in m_spec["trials"]:
            run_id = f"m2_{m_name}_{trial['trial_id']}"
            model = build_m2_classifier(m_name, trial)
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
                seed=seed,
                member=args.member,
                config={"model_type": m_name, "family": m_spec["family"], **trial},
                results_dir=args.results_dir,
                ckpt_dir=ckpt_dir,
                test_loader=None,  # Never use TEST for model selection
            )
            trial_pairs.append((trial, rec))

        best_t, best_r = max(trial_pairs, key=lambda pair: float(pair[1]["val_metrics"]["macro_f1"]))
        if args.eval_test and dl_te is not None:
            model = build_m2_classifier(m_name, best_t).to(dev)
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

        best_per_model[m_name] = best_r
        best_trial_per_model[m_name] = best_t

        upsert_checkpoint_row(
            args.results_dir / "checkpoints.csv",
            {
                "model_id": best_r["run_id"],
                "milestone": "M2.1",
                "member": args.member,
                "model_type": m_name,
                "latent_dim": "",
                "checkpoint_file": Path(best_r["checkpoint_path"]).name,
                "sha256": best_r["checkpoint_sha256"],
                "cloud_url": "<upload-to-drive>",
                "chosen": "YES",
            },
        )

    # Pick winner among the 3 advanced classifiers by VAL macro-F1
    winner_name = max(best_per_model, key=lambda k: float(best_per_model[k]["val_metrics"]["macro_f1"]))
    winner_rec = best_per_model[winner_name]
    winner_cfg = best_trial_per_model[winner_name]

    (args.results_dir / "selected_m2_classifier.json").write_text(
        json.dumps(
            {
                "model_name": winner_name,
                "family": cfg["models"][winner_name]["family"],
                "best_run_id": winner_rec["run_id"],
                "model_config": winner_cfg,
                "val_metrics": winner_rec["val_metrics"],
                "test_metrics": winner_rec.get("test_metrics"),
                "checkpoint_path": winner_rec["checkpoint_path"],
                "checkpoint_sha256": winner_rec["checkpoint_sha256"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Write Table 2.1 (combining M2.1 winners + M1 rows from table_1_3.csv if available)
    fields = [
        "milestone", "model", "best_run_id", "val_top1_acc", "val_macro_f1",
        "test_top1_acc", "test_macro_f1", "n_params", "time_s",
        "inference_ms_per_image", "peak_gpu_mb", "selected_for_m2",
    ]
    rows: list[dict[str, object]] = []
    for m_name, r in best_per_model.items():
        vm = r["val_metrics"]
        tm = r.get("test_metrics") or {}
        rows.append(
            {
                "milestone": "M2.1",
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
                "selected_for_m2": "YES" if m_name == winner_name else "",
            }
        )

    t13_path = args.results_dir / "table_1_3.csv"
    if t13_path.is_file():
        with t13_path.open(encoding="utf-8") as fh:
            for m1_row in csv.DictReader(fh):
                rows.append({"milestone": "M1", **m1_row, "selected_for_m2": ""})

    with (args.results_dir / "table_2_1.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})

    plot_classifier_curves(best_per_model, args.results_dir / "figures" / "m2_advanced_classifiers_curves.png")
    print(f"M2.1 complete! Winner: {winner_name} (VAL F1={winner_rec['val_metrics']['macro_f1']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
