"""Unified step-budget classifier trainer enforcing Milestone 1 & Milestone 2 rules.

Key protocol guarantees:
  - Fixed maximum number of training STEPS (not epochs), regardless of dataset size (100% vs 10%).
  - Identical data augmentation across all image classifiers (`get_shared_image_transforms`).
  - Identical early-stopping rule on VAL (`val_macro_f1`, configurable patience).
  - Resumable checkpointing (model, optimiser, scheduler, step count, elapsed time, peak GPU MB).
  - Writes a compliant JSON run record to `results/runs/<run_id>.json`.
  - Records top-1 accuracy, macro-F1, parameter count, training time, peak GPU memory, and inference time.
"""
from __future__ import annotations

import gc
import itertools
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common.metrics import compute_classification_metrics, count_parameters, measure_inference_time_ms
from common.tracking import get_git_commit, get_gpu_name, set_seed, sha256_file, write_run_record


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, object]:
    """Evaluate a classifier on a DataLoader and return top-1 acc, macro-F1, loss, and confusion matrix."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    y_true: list[int] = []
    y_pred: list[int] = []
    loss_sum = 0.0
    n_total = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        preds = logits.argmax(dim=1)
        bsz = yb.size(0)
        loss_sum += float(loss.item()) * bsz
        n_total += bsz
        y_true.extend(yb.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    metrics = compute_classification_metrics(y_true, y_pred)
    metrics["loss"] = float(loss_sum / max(1, n_total))
    return metrics


def train_classifier_step_budget(
    *,
    run_id: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float,
    weight_decay: float,
    max_steps: int,
    eval_every_steps: int,
    patience: int,
    seed: int,
    member: str,
    config: dict,
    results_dir: Path,
    ckpt_dir: Path,
    test_loader: DataLoader | None = None,
) -> dict:
    """Train a classifier for at most `max_steps` optimizer steps with VAL early stopping & resume."""
    set_seed(seed)
    model = model.to(device)
    param_counts = count_parameters(model)

    runs_dir = results_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    run_json = runs_dir / f"{run_id}.json"
    resume_ckpt = ckpt_dir / f"{run_id}_last.pt"
    best_ckpt = ckpt_dir / f"{run_id}_best.pt"

    if run_json.is_file() and best_ckpt.is_file():
        existing = json.loads(run_json.read_text(encoding="utf-8"))
        if existing.get("status") == "completed":
            vm = existing.get("val_metrics") or {}
            print(f"[{run_id}] Skipping (already completed) | VAL acc={vm.get('top1_acc', 0):.4f} F1={vm.get('macro_f1', 0):.4f}", flush=True)
            return existing

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_steps))
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step = 0
    best_val_f1 = -1.0
    best_val_metrics: dict[str, object] = {}
    no_improve = 0
    prior_elapsed = 0.0
    peak_gpu_prev = 0.0
    history: list[dict[str, object]] = []

    if resume_ckpt.is_file():
        ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["opt"])
        scheduler.load_state_dict(ckpt["sched"])
        step = int(ckpt.get("step", 0))
        best_val_f1 = float(ckpt.get("best_val_f1", -1.0))
        best_val_metrics = ckpt.get("best_val_metrics", {})
        no_improve = int(ckpt.get("no_improve", 0))
        prior_elapsed = float(ckpt.get("elapsed_s", 0.0))
        peak_gpu_prev = float(ckpt.get("peak_gpu_mb", 0.0))
        history = ckpt.get("history", [])
        print(f"[{run_id}] Resumed from step {step}/{max_steps} (best VAL F1={best_val_f1:.4f})")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    gpu_name = get_gpu_name(device)
    commit_hash = get_git_commit()

    def peak_mb() -> float:
        if device.type == "cuda":
            return max(peak_gpu_prev, torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        return peak_gpu_prev

    try:
        train_iter = itertools.cycle(train_loader)
        tr_loss_accum = 0.0
        tr_steps_since_eval = 0

        while step < max_steps and no_improve < patience:
            model.train()
            xb, yb = next(train_iter)
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step + 1}: {loss.item()}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            step += 1
            tr_loss_accum += float(loss.item())
            tr_steps_since_eval += 1

            if step % eval_every_steps == 0 or step == max_steps:
                val_m = evaluate_classifier(model, val_loader, device)
                val_f1 = float(val_m["macro_f1"])
                elapsed_total = prior_elapsed + (time.perf_counter() - t0)
                pm = peak_mb()

                row = {
                    "step": step,
                    "train_loss": tr_loss_accum / max(1, tr_steps_since_eval),
                    "val_loss": val_m["loss"],
                    "val_top1_acc": val_m["top1_acc"],
                    "val_macro_f1": val_f1,
                    "lr": float(scheduler.get_last_lr()[0]),
                }
                history.append(row)
                tr_loss_accum = 0.0
                tr_steps_since_eval = 0

                if val_f1 > best_val_f1 + 1e-6:
                    best_val_f1 = val_f1
                    best_val_metrics = {
                        "top1_acc": val_m["top1_acc"],
                        "macro_f1": val_m["macro_f1"],
                        "loss": val_m["loss"],
                        "best_step": step,
                    }
                    no_improve = 0
                    torch.save(model.state_dict(), best_ckpt)
                else:
                    no_improve += 1

                torch.save(
                    {
                        "model": model.state_dict(),
                        "opt": optimizer.state_dict(),
                        "sched": scheduler.state_dict(),
                        "step": step,
                        "best_val_f1": best_val_f1,
                        "best_val_metrics": best_val_metrics,
                        "no_improve": no_improve,
                        "elapsed_s": elapsed_total,
                        "peak_gpu_mb": pm,
                        "history": history,
                    },
                    resume_ckpt,
                )

        # Load best VAL weights for final metrics & inference timing
        if best_ckpt.is_file():
            model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=False))
        else:
            torch.save(model.state_dict(), best_ckpt)

        sample_x, _ = next(iter(val_loader))
        inf_ms = measure_inference_time_ms(model, sample_x[: min(64, len(sample_x))], device=device)

        test_metrics = None
        if test_loader is not None:
            tm = evaluate_classifier(model, test_loader, device)
            test_metrics = {
                "top1_acc": tm["top1_acc"],
                "macro_f1": tm["macro_f1"],
                "loss": tm["loss"],
                "confusion_matrix": tm["confusion_matrix"],
            }

        elapsed_total = prior_elapsed + (time.perf_counter() - t0)
        record = {
            "run_id": run_id,
            "status": "completed",
            "member": member,
            "commit_hash": commit_hash,
            "seed": seed,
            "gpu": gpu_name,
            "n_params": param_counts["total"],
            "n_trainable_params": param_counts["trainable"],
            "config": config,
            "steps_completed": step,
            "early_stopped": no_improve >= patience,
            "time_s": elapsed_total,
            "peak_gpu_mb": peak_mb(),
            "inference_ms_per_image": inf_ms,
            "checkpoint_path": str(best_ckpt),
            "checkpoint_sha256": sha256_file(best_ckpt),
            "val_metrics": best_val_metrics,
            "test_metrics": test_metrics,
            "history": history,
        }
        write_run_record(run_json, record)
        print(
            f"[{run_id}] Done (step={step}) | VAL acc={best_val_metrics.get('top1_acc', 0):.4f} "
            f"F1={best_val_metrics.get('macro_f1', 0):.4f} | inf={inf_ms:.3f} ms/img",
            flush=True,
        )
        del optimizer, scheduler, scaler
        model.to("cpu")
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
        return record

    except Exception as exc:
        elapsed_total = prior_elapsed + (time.perf_counter() - t0)
        write_run_record(
            run_json,
            {
                "run_id": run_id,
                "status": "failed",
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "member": member,
                "commit_hash": commit_hash,
                "seed": seed,
                "gpu": gpu_name,
                "n_params": param_counts["total"],
                "config": config,
                "steps_completed": step,
                "time_s": elapsed_total,
                "peak_gpu_mb": peak_mb(),
                "history": history,
            },
        )
        raise
