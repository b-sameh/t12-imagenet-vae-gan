"""Milestone 2.2 — Five-Optimiser Controlled Study on the Best M2.1 Classifier.

Protocol (Project Brief p. 5):
  - Optimisers: SGD with Nesterov momentum, RMSprop, Adam, AdamW, NAdam.
  - Per optimiser: 5 LRs on a log scale with stated default params, then at best LR try 2 other
    values of the key setting (momentum / beta2 / weight_decay). Total = 7 runs per optimiser.
  - Pick best setting of each optimiser by VAL macro-F1; run 2 more seeds (3 total).
  - Overall best setting = highest mean VAL macro-F1 over 3 seeds; its highest-VAL seed run
    is the best classifier from the optimiser study (evaluated once on TEST).
  - Writes: `results/table_2_2.csv`, `results/selected_m2_optimiser.json`,
    `results/figures/m2_optimiser_lr_sensitivity.png`, `results/figures/m2_optimiser_best_curves.png`.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from classifiers.m2_models import build_m2_classifier
from common.data import compute_train_channel_stats, load_dataset_arrays
from common.metrics import compute_classification_metrics, count_parameters, measure_inference_time_ms
from common.tracking import get_git_commit, get_gpu_name, set_seed, sha256_file, upsert_checkpoint_row, write_run_record


def build_optimiser(opt_name: str, params, lr: float, hp: dict) -> torch.optim.Optimizer:
    if opt_name == "sgd_nesterov":
        return torch.optim.SGD(
            params,
            lr=lr,
            momentum=float(hp.get("momentum", 0.9)),
            nesterov=True,
            weight_decay=float(hp.get("weight_decay", 0.0)),
        )
    if opt_name == "rmsprop":
        return torch.optim.RMSprop(
            params,
            lr=lr,
            alpha=float(hp.get("alpha", 0.99)),
            eps=float(hp.get("eps", 1e-8)),
            momentum=float(hp.get("momentum", 0.0)),
            weight_decay=float(hp.get("weight_decay", 0.0)),
        )
    if opt_name == "adam":
        return torch.optim.Adam(
            params,
            lr=lr,
            betas=(float(hp.get("beta1", 0.9)), float(hp.get("beta2", 0.999))),
            eps=float(hp.get("eps", 1e-8)),
            weight_decay=float(hp.get("weight_decay", 0.0)),
        )
    if opt_name == "adamw":
        return torch.optim.AdamW(
            params,
            lr=lr,
            betas=(float(hp.get("beta1", 0.9)), float(hp.get("beta2", 0.999))),
            eps=float(hp.get("eps", 1e-8)),
            weight_decay=float(hp.get("weight_decay", 0.01)),
        )
    if opt_name == "nadam":
        return torch.optim.NAdam(
            params,
            lr=lr,
            betas=(float(hp.get("beta1", 0.9)), float(hp.get("beta2", 0.999))),
            eps=float(hp.get("eps", 1e-8)),
            weight_decay=float(hp.get("weight_decay", 0.0)),
        )
    raise ValueError(f"Unknown optimiser: {opt_name!r}")


def steps_to_90pct_best_acc(history: list[dict]) -> int:
    if not history:
        return -1
    best_acc = max(float(h["val_top1_acc"]) for h in history)
    target = 0.90 * best_acc
    for h in history:
        if float(h["val_top1_acc"]) >= target:
            return int(h["step"])
    return int(history[-1]["step"])


def _rgb_to_hsv(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    maxc, max_idx = x.max(dim=1)
    minc = x.min(dim=1).values
    delta = maxc - minc
    eps = 1e-7
    h = torch.zeros_like(maxc)
    mask = delta > eps
    rm = mask & (max_idx == 0)
    gm = mask & (max_idx == 1)
    bm = mask & (max_idx == 2)
    h[rm] = (((g[rm] - b[rm]) / (delta[rm] + eps)) % 6.0) / 6.0
    h[gm] = (((b[gm] - r[gm]) / (delta[gm] + eps)) + 2.0) / 6.0
    h[bm] = (((r[bm] - g[bm]) / (delta[bm] + eps)) + 4.0) / 6.0
    s = torch.where(maxc > eps, delta / (maxc + eps), torch.zeros_like(maxc))
    return h, s, maxc


def _hsv_to_rgb(h: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    h6 = (h % 1.0) * 6.0
    i = torch.floor(h6).long() % 6
    f = h6 - torch.floor(h6)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    r = torch.where(i == 0, v, torch.where(i == 1, q, torch.where(i == 2, p, torch.where(i == 3, p, torch.where(i == 4, t, v)))))
    g = torch.where(i == 0, t, torch.where(i == 1, v, torch.where(i == 2, v, torch.where(i == 3, q, torch.where(i == 4, p, p)))))
    b = torch.where(i == 0, p, torch.where(i == 1, p, torch.where(i == 2, t, torch.where(i == 3, v, torch.where(i == 4, v, q)))))
    return torch.stack([r, g, b], dim=1)


def apply_shared_batch_augment(
    x_u8_nchw: torch.Tensor,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    aug_cfg: dict,
) -> torch.Tensor:
    """Vectorized per-image equivalent of get_shared_image_transforms on GPU/CPU tensors.

    Applies independently per image in the batch:
      1. RandomCrop(64, padding=4, padding_mode='reflect')
      2. RandomHorizontalFlip(p=0.5)
      3. ColorJitter(brightness, contrast, saturation, hue)
      4. Normalize(train_mean, train_std)
    """
    x = x_u8_nchw.float().div_(255.0)
    bsz, _, h, w = x.shape
    dev = x.device

    pad = int(aug_cfg.get("random_crop_padding", 4))
    if pad > 0:
        x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        max_off = 2 * pad + 1
        tops = torch.randint(0, max_off, (bsz,), device=dev)
        lefts = torch.randint(0, max_off, (bsz,), device=dev)
        row_idx = tops[:, None, None] + torch.arange(h, device=dev)[None, :, None]
        col_idx = lefts[:, None, None] + torch.arange(w, device=dev)[None, None, :]
        batch_idx = torch.arange(bsz, device=dev)[:, None, None]
        x = x_pad.permute(0, 2, 3, 1)[batch_idx, row_idx, col_idx].permute(0, 3, 1, 2).contiguous()

    flip_p = float(aug_cfg.get("random_horizontal_flip_p", 0.5))
    if flip_p > 0:
        flip_mask = torch.rand(bsz, device=dev) < flip_p
        x = torch.where(flip_mask[:, None, None, None], x.flip(-1), x)

    cj = aug_cfg.get("color_jitter")
    if cj and len(cj) == 4:
        br, ct, sat, hu = float(cj[0]), float(cj[1]), float(cj[2]), float(cj[3])
        if br > 0:
            bf = (1.0 - br) + (2.0 * br) * torch.rand(bsz, 1, 1, 1, device=dev)
            x = (x * bf).clamp_(0.0, 1.0)
        if ct > 0:
            cf = (1.0 - ct) + (2.0 * ct) * torch.rand(bsz, 1, 1, 1, device=dev)
            gray_mean = (0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]).mean(dim=(2, 3), keepdim=True)
            x = (x * cf + gray_mean * (1.0 - cf)).clamp_(0.0, 1.0)
        if sat > 0:
            sf = (1.0 - sat) + (2.0 * sat) * torch.rand(bsz, 1, 1, 1, device=dev)
            gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
            x = (x * sf + gray * (1.0 - sf)).clamp_(0.0, 1.0)
        if hu > 0:
            hf = (-hu) + (2.0 * hu) * torch.rand(bsz, 1, 1, device=dev)
            hh, ss, vv = _rgb_to_hsv(x)
            x = _hsv_to_rgb((hh + hf) % 1.0, ss, vv).clamp_(0.0, 1.0)

    return (x - mean_t) / std_t


@torch.no_grad()
def evaluate_tensor_split(
    model: nn.Module,
    x_norm: torch.Tensor,
    y_t: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> dict[str, object]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    y_true: list[int] = []
    y_pred: list[int] = []
    loss_sum = 0.0
    n_total = len(y_t)
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    for start in range(0, n_total, batch_size):
        xb = x_norm[start : start + batch_size].to(device, non_blocking=True)
        yb = y_t[start : start + batch_size].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            logits = model(xb)
            loss = criterion(logits, yb)
        preds = logits.argmax(dim=1)
        bsz = yb.size(0)
        loss_sum += float(loss.item()) * bsz
        y_true.extend(yb.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
    metrics = compute_classification_metrics(y_true, y_pred)
    metrics["loss"] = float(loss_sum / max(1, n_total))
    return metrics


def train_one_opt_run(
    *,
    run_id: str,
    model_name: str,
    model_cfg: dict,
    opt_name: str,
    lr: float,
    hp: dict,
    x_train_u8: torch.Tensor,
    y_train_t: torch.Tensor,
    x_val_norm: torch.Tensor,
    y_val_t: torch.Tensor,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    aug_cfg: dict,
    batch_size: int,
    device: torch.device,
    max_steps: int,
    eval_every: int,
    patience: int,
    seed: int,
    member: str,
    results_dir: Path,
    ckpt_dir: Path,
) -> dict:
    run_json = results_dir / "runs" / f"{run_id}.json"
    best_ckpt = ckpt_dir / f"{run_id}_best.pt"
    if run_json.is_file() and best_ckpt.is_file():
        existing = json.loads(run_json.read_text(encoding="utf-8"))
        if existing.get("status") in ("completed", "failed"):
            vm = existing.get("val_metrics") or {}
            print(f"[{run_id}] Skipping (already {existing['status']}): VAL acc={vm.get('top1_acc', 0):.4f} F1={vm.get('macro_f1', 0):.4f}", flush=True)
            return existing

    set_seed(seed)
    use_cuda = device.type == "cuda"
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and not use_bf16))
    if use_cuda:
        torch.backends.cudnn.benchmark = True
    model = build_m2_classifier(model_name, model_cfg).to(device)
    if use_cuda:
        model = model.to(memory_format=torch.channels_last)
    param_counts = count_parameters(model)
    optimizer = build_optimiser(opt_name, model.parameters(), lr=lr, hp=hp)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_steps))
    criterion = nn.CrossEntropyLoss()

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    step = 0
    best_f1 = -1.0
    best_metrics: dict = {}
    no_improve = 0
    history: list[dict] = []

    n_train = len(y_train_t)
    perm = torch.randperm(n_train, device=x_train_u8.device)
    cursor = 0
    loss_sum = 0.0
    n_acc = 0

    while step < max_steps and no_improve < patience:
        model.train()
        if cursor + batch_size > n_train:
            perm = torch.randperm(n_train, device=x_train_u8.device)
            cursor = 0
        idx = perm[cursor : cursor + batch_size]
        cursor += batch_size

        xb_u8 = x_train_u8[idx].to(device, non_blocking=True)
        yb = y_train_t[idx].to(device, non_blocking=True)
        xb = apply_shared_batch_augment(xb_u8, mean_t, std_t, aug_cfg)
        if use_cuda:
            xb = xb.to(memory_format=torch.channels_last)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            loss = criterion(model(xb), yb)
        if not torch.isfinite(loss):
            break
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        scheduler.step()
        step += 1
        loss_sum += float(loss.item())
        n_acc += 1

        if step % eval_every == 0 or step == max_steps:
            vm = evaluate_tensor_split(model, x_val_norm, y_val_t, batch_size, device)
            vf1 = float(vm["macro_f1"])
            history.append(
                {
                    "step": step,
                    "train_loss": loss_sum / max(1, n_acc),
                    "val_loss": vm["loss"],
                    "val_top1_acc": vm["top1_acc"],
                    "val_macro_f1": vf1,
                }
            )
            loss_sum = 0.0
            n_acc = 0
            if vf1 > best_f1 + 1e-6:
                best_f1 = vf1
                best_metrics = {
                    "top1_acc": vm["top1_acc"],
                    "macro_f1": vm["macro_f1"],
                    "best_step": step,
                }
                no_improve = 0
                torch.save(model.state_dict(), best_ckpt)
            else:
                no_improve += 1

    if not best_ckpt.is_file():
        torch.save(model.state_dict(), best_ckpt)
    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2) if device.type == "cuda" else 0.0
    s90 = steps_to_90pct_best_acc(history)

    sample_x = x_val_norm[: min(64, len(x_val_norm))]
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=False))
    inf_ms = measure_inference_time_ms(model, sample_x, device=device)

    rec = {
        "run_id": run_id,
        "status": "completed" if best_metrics else "failed",
        "member": member,
        "commit_hash": get_git_commit(),
        "seed": seed,
        "gpu": get_gpu_name(device),
        "n_params": param_counts["total"],
        "config": {"model_name": model_name, "optimiser": opt_name, "lr": lr, **hp},
        "steps_completed": step,
        "steps_to_90pct_best_acc": s90,
        "time_s": elapsed,
        "peak_gpu_mb": peak_mb,
        "inference_ms_per_image": inf_ms,
        "checkpoint_path": str(best_ckpt),
        "checkpoint_sha256": sha256_file(best_ckpt),
        "val_metrics": best_metrics,
        "test_metrics": None,
        "history": history,
    }
    write_run_record(run_json, rec)
    print(f"[{run_id}] VAL acc={best_metrics.get('top1_acc', 0):.4f} F1={best_metrics.get('macro_f1', 0):.4f} s90={s90} ({elapsed:.1f}s)", flush=True)
    del model, optimizer, scheduler
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
    return rec


def plot_lr_sensitivity(lr_sweep: dict[str, list[tuple[float, float]]], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for opt_name, pts in lr_sweep.items():
        pts_s = sorted(pts, key=lambda x: x[0])
        ax.plot([p[0] for p in pts_s], [p[1] for p in pts_s], marker="o", linewidth=1.8, label=opt_name)
    ax.set_xscale("log")
    ax.set_xlabel("Learning Rate (log scale)")
    ax.set_ylabel("Best VAL Top-1 Accuracy")
    ax.set_title("Milestone 2.2 — Learning Rate Sensitivity Across Five Optimisers")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_best_curves(best_runs: dict[str, dict], out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for opt_name, rec in best_runs.items():
        hist = rec.get("history", [])
        steps = [h["step"] for h in hist]
        axes[0].plot(steps, [h["train_loss"] for h in hist], label=opt_name, linewidth=1.7)
        axes[1].plot(steps, [h["val_top1_acc"] for h in hist], label=opt_name, linewidth=1.7)
    axes[0].set_title("Training Loss (Best Setting)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-Entropy")
    axes[1].set_title("VAL Top-1 Accuracy (Best Setting)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Accuracy")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.suptitle("Milestone 2.2 — Best-Setting Training Curves per Optimiser", fontsize=12)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Run Milestone 2.2 — Five-Optimiser Study.")
    p.add_argument("--config", type=Path, default=repo_root / "configs" / "m2_optimisers.json")
    p.add_argument("--selected-classifier", type=Path, default=repo_root / "results" / "selected_m2_classifier.json")
    p.add_argument("--data", type=Path, default=repo_root / "results" / "data" / "dataset.npz")
    p.add_argument("--member", default="TeamT12")
    p.add_argument("--results-dir", type=Path, default=repo_root / "results")
    p.add_argument("--ckpt-dir", type=Path, default=None)
    p.add_argument("--eval-test", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    args = p.parse_args(argv)

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    proto = cfg["protocol"]
    sel_cls = json.loads(args.selected_classifier.read_text(encoding="utf-8"))
    model_name = sel_cls["model_name"]
    model_cfg = sel_cls["model_config"]

    max_steps = args.max_steps if args.max_steps is not None else int(proto["max_steps"])
    eval_every = min(int(proto["eval_every_steps"]), max_steps)
    patience = int(proto["early_stopping_patience"])
    batch_size = int(proto["batch_size"])
    sweep_seed = int(proto["sweep_seed"])
    confirm_seeds = [int(s) for s in proto["confirm_seeds"]]
    aug_cfg = proto["augmentation"]

    ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else (args.results_dir / "checkpoints")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    arrays = load_dataset_arrays(args.data, include_test=args.eval_test)
    tr_mean, tr_std = compute_train_channel_stats(arrays["x_train"])
    mean_t = torch.tensor(tr_mean, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    std_t = torch.tensor(tr_std, dtype=torch.float32, device=dev).view(1, 3, 1, 1)

    # Keep uint8 TRAIN tensors (~140 MB) on device for fast batched GPU augmentation
    x_train_u8 = torch.from_numpy(arrays["x_train"]).permute(0, 3, 1, 2).contiguous().to(dev)
    y_train_t = torch.from_numpy(arrays["y_train"]).long().to(dev)

    x_val_norm = (
        torch.from_numpy(arrays["x_val"]).permute(0, 3, 1, 2).contiguous().to(dev).float().div_(255.0) - mean_t
    ) / std_t
    y_val_t = torch.from_numpy(arrays["y_val"]).long().to(dev)

    x_test_norm = None
    y_test_t = None
    if args.eval_test:
        x_test_norm = (
            torch.from_numpy(arrays["x_test"]).permute(0, 3, 1, 2).contiguous().to(dev).float().div_(255.0) - mean_t
        ) / std_t
        y_test_t = torch.from_numpy(arrays["y_test"]).long().to(dev)

    lr_sweep_plot: dict[str, list[tuple[float, float]]] = {}
    best_curve_plot: dict[str, dict] = {}
    summary_rows: list[dict] = []
    best_overall: dict | None = None

    for opt_name, spec in cfg["optimisers"].items():
        defaults = dict(spec["default_params"])
        key_param = spec["key_param"]

        # 1. Sweep 5 LRs on log scale
        lr_runs = []
        lr_pts = []
        for lr in spec["lrs"]:
            run_id = f"m2_opt_{opt_name}_lr{lr:g}"
            rec = train_one_opt_run(
                run_id=run_id, model_name=model_name, model_cfg=model_cfg,
                opt_name=opt_name, lr=float(lr), hp=defaults,
                x_train_u8=x_train_u8, y_train_t=y_train_t,
                x_val_norm=x_val_norm, y_val_t=y_val_t,
                mean_t=mean_t, std_t=std_t, aug_cfg=aug_cfg, batch_size=batch_size, device=dev,
                max_steps=max_steps, eval_every=eval_every, patience=patience,
                seed=sweep_seed, member=args.member, results_dir=args.results_dir, ckpt_dir=ckpt_dir,
            )
            lr_runs.append((float(lr), dict(defaults), rec))
            lr_pts.append((float(lr), float((rec.get("val_metrics") or {}).get("top1_acc", 0.0))))
        lr_sweep_plot[opt_name] = lr_pts
        best_lr, _, best_lr_rec = max(lr_runs, key=lambda x: float((x[2].get("val_metrics") or {}).get("macro_f1", -1.0)))

        # Sensitivity to LR = max(acc) - min(acc) across the 5 LRs
        accs_lr = [p[1] for p in lr_pts]
        lr_sensitivity = max(accs_lr) - min(accs_lr)

        # 2. At best LR, try 2 other values of key_param (7 runs total per optimiser)
        key_runs = [(best_lr, dict(defaults), best_lr_rec)]
        for alt_v in spec["alt_values"]:
            hp_alt = {**defaults, key_param: alt_v}
            run_id = f"m2_opt_{opt_name}_lr{best_lr:g}_{key_param}{alt_v:g}"
            rec = train_one_opt_run(
                run_id=run_id, model_name=model_name, model_cfg=model_cfg,
                opt_name=opt_name, lr=best_lr, hp=hp_alt,
                x_train_u8=x_train_u8, y_train_t=y_train_t,
                x_val_norm=x_val_norm, y_val_t=y_val_t,
                mean_t=mean_t, std_t=std_t, aug_cfg=aug_cfg, batch_size=batch_size, device=dev,
                max_steps=max_steps, eval_every=eval_every, patience=patience,
                seed=sweep_seed, member=args.member, results_dir=args.results_dir, ckpt_dir=ckpt_dir,
            )
            key_runs.append((best_lr, hp_alt, rec))

        chosen_lr, chosen_hp, chosen_rec0 = max(key_runs, key=lambda x: float((x[2].get("val_metrics") or {}).get("macro_f1", -1.0)))

        # 3. Repeat best setting with 2 more seeds (3 total)
        seed_recs = [chosen_rec0]
        for s in confirm_seeds:
            if s == sweep_seed:
                continue
            run_id = f"m2_opt_{opt_name}_best_s{s}"
            rec = train_one_opt_run(
                run_id=run_id, model_name=model_name, model_cfg=model_cfg,
                opt_name=opt_name, lr=chosen_lr, hp=chosen_hp,
                x_train_u8=x_train_u8, y_train_t=y_train_t,
                x_val_norm=x_val_norm, y_val_t=y_val_t,
                mean_t=mean_t, std_t=std_t, aug_cfg=aug_cfg, batch_size=batch_size, device=dev,
                max_steps=max_steps, eval_every=eval_every, patience=patience,
                seed=s, member=args.member, results_dir=args.results_dir, ckpt_dir=ckpt_dir,
            )
            seed_recs.append(rec)

        best_seed_rec = max(seed_recs, key=lambda r: float((r.get("val_metrics") or {}).get("macro_f1", -1.0)))
        best_curve_plot[opt_name] = best_seed_rec

        val_accs = [float((r.get("val_metrics") or {}).get("top1_acc", 0.0)) for r in seed_recs]
        val_f1s = [float((r.get("val_metrics") or {}).get("macro_f1", 0.0)) for r in seed_recs]
        s90s = [float(r.get("steps_to_90pct_best_acc", -1)) for r in seed_recs if float(r.get("steps_to_90pct_best_acc", -1)) > 0]
        times = [float(r.get("time_s", 0.0)) for r in seed_recs]

        row = {
            "optimiser": opt_name,
            "best_lr": f"{chosen_lr:g}",
            "key_param": f"{key_param}={chosen_hp[key_param]}",
            "val_acc_mean": f"{statistics.mean(val_accs):.4f}",
            "val_acc_std": f"{statistics.stdev(val_accs):.4f}" if len(val_accs) > 1 else "0.0000",
            "val_f1_mean": f"{statistics.mean(val_f1s):.4f}",
            "val_f1_std": f"{statistics.stdev(val_f1s):.4f}" if len(val_f1s) > 1 else "0.0000",
            "steps_to_90pct_acc": f"{statistics.mean(s90s):.0f}" if s90s else "-1",
            "lr_sensitivity_acc_range": f"{lr_sensitivity:.4f}",
            "time_s_mean": f"{statistics.mean(times):.1f}",
            "test_top1_acc": "",
            "test_macro_f1": "",
            "overall_best": "",
            "_mean_f1": statistics.mean(val_f1s),
            "_best_seed_rec": best_seed_rec,
            "_chosen_hp": chosen_hp,
            "_chosen_lr": chosen_lr,
        }
        summary_rows.append(row)
        if best_overall is None or row["_mean_f1"] > best_overall["_mean_f1"]:
            best_overall = row

    assert best_overall is not None
    best_overall["overall_best"] = "YES"
    win_rec = best_overall["_best_seed_rec"]

    if args.eval_test and x_test_norm is not None and y_test_t is not None:
        model = build_m2_classifier(model_name, model_cfg).to(dev)
        model.load_state_dict(torch.load(win_rec["checkpoint_path"], map_location=dev, weights_only=False))
        tm = evaluate_tensor_split(model, x_test_norm, y_test_t, batch_size, dev)
        win_rec["test_metrics"] = {"top1_acc": tm["top1_acc"], "macro_f1": tm["macro_f1"], "loss": tm["loss"]}
        best_overall["test_top1_acc"] = f"{tm['top1_acc']:.4f}"
        best_overall["test_macro_f1"] = f"{tm['macro_f1']:.4f}"
        write_run_record(args.results_dir / "runs" / f"{win_rec['run_id']}.json", win_rec)

    upsert_checkpoint_row(
        args.results_dir / "checkpoints.csv",
        {
            "model_id": win_rec["run_id"],
            "milestone": "M2.2",
            "member": args.member,
            "model_type": model_name,
            "latent_dim": "",
            "checkpoint_file": Path(win_rec["checkpoint_path"]).name,
            "sha256": win_rec["checkpoint_sha256"],
            "cloud_url": "<upload-to-drive>",
            "chosen": "YES",
        },
    )

    fields = [
        "optimiser", "best_lr", "key_param", "val_acc_mean", "val_acc_std",
        "val_f1_mean", "val_f1_std", "steps_to_90pct_acc", "lr_sensitivity_acc_range",
        "time_s_mean", "test_top1_acc", "test_macro_f1", "overall_best",
    ]
    with (args.results_dir / "table_2_2.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in summary_rows:
            w.writerow({k: r[k] for k in fields})

    (args.results_dir / "selected_m2_optimiser.json").write_text(
        json.dumps(
            {
                "model_name": model_name,
                "model_config": model_cfg,
                "optimiser": best_overall["optimiser"],
                "lr": best_overall["_chosen_lr"],
                "hp": best_overall["_chosen_hp"],
                "val_f1_mean_3seeds": float(best_overall["val_f1_mean"]),
                "val_acc_mean_3seeds": float(best_overall["val_acc_mean"]),
                "best_seed_run_id": win_rec["run_id"],
                "checkpoint_path": win_rec["checkpoint_path"],
                "checkpoint_sha256": win_rec["checkpoint_sha256"],
                "test_metrics": win_rec.get("test_metrics"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    plot_lr_sensitivity(lr_sweep_plot, args.results_dir / "figures" / "m2_optimiser_lr_sensitivity.png")
    plot_best_curves(best_curve_plot, args.results_dir / "figures" / "m2_optimiser_best_curves.png")
    print(f"M2.2 complete! Best optimiser: {best_overall['optimiser']} (mean VAL F1={best_overall['val_f1_mean']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
