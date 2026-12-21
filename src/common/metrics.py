"""Classification metrics, parameter counting, and inference timing utilities."""
from __future__ import annotations

import time
from typing import Sequence

from .constants import NUM_CLASSES


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int = NUM_CLASSES,
) -> dict[str, object]:
    """Compute top-1 accuracy, unweighted macro-F1, per-class F1, and confusion matrix.

    Pure-Python implementation so unit tests work even without scikit-learn or numpy.
    """
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError(f"Mismatched or empty label sequences: len(y_true)={len(y_true)}, len(y_pred)={len(y_pred)}")

    cm = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    correct = 0
    for yt, yp in zip(y_true, y_pred):
        ti, pi = int(yt), int(yp)
        if 0 <= ti < num_classes and 0 <= pi < num_classes:
            cm[ti][pi] += 1
        if ti == pi:
            correct += 1

    per_class_f1: list[float] = []
    for c in range(num_classes):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(num_classes) if r != c)
        fn = sum(cm[c][k] for k in range(num_classes) if k != c)
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        per_class_f1.append(f1)

    top1_acc = correct / float(n)
    macro_f1 = sum(per_class_f1) / float(num_classes)
    return {
        "top1_acc": float(top1_acc),
        "macro_f1": float(macro_f1),
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm,
        "num_samples": n,
    }


def count_parameters(model) -> dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch nn.Module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def measure_inference_time_ms(model, sample_batch, device, n_warmup: int = 5, n_runs: int = 20) -> float:
    """Measure average inference time in milliseconds per image on `device`."""
    import torch

    model.eval()
    xb = sample_batch.to(device)
    bsz = xb.shape[0]
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(xb)
        if getattr(device, "type", str(device)) == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = model(xb)
        if getattr(device, "type", str(device)) == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return float(elapsed_ms / (n_runs * bsz))
