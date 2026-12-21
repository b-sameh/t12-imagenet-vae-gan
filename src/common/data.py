"""Shared dataset loading, 10% stratified label-efficiency subset, and common augmentations.

Protocol rules enforced here:
  - Normalisation statistics are ALWAYS fitted strictly on TRAIN.
  - TEST is only loaded when explicitly requested for final one-shot evaluation.
  - The 10% class-stratified TRAIN subset is drawn once with a fixed seed and saved as an index file
    (`results/data/train_10pct_idx.json` and `.npy`) so Milestone 1 and Milestone 2 reuse the exact same subset.
  - Every image classifier uses the exact same augmentation pipeline.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from .constants import DEFAULT_SEED, NUM_CLASSES


def stratified_subset_indices(
    labels: Sequence[int],
    fraction: float = 0.10,
    seed: int = DEFAULT_SEED,
) -> list[int]:
    """Return sorted 0-based positions into `labels` forming a class-stratified subset."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels):
        by_class[int(lbl)].append(idx)

    rng = random.Random(seed)
    selected: list[int] = []
    for c in sorted(by_class.keys()):
        pool = list(by_class[c])
        rng.shuffle(pool)
        k = max(1, int(round(len(pool) * fraction)))
        selected.extend(pool[:k])
    selected.sort()
    return selected


def build_or_load_10pct_subset(
    y_train: Sequence[int],
    out_dir: Path,
    fraction: float = 0.10,
    seed: int = DEFAULT_SEED,
) -> list[int]:
    """Load `train_10pct_idx.json` if it exists; otherwise draw once, save JSON + NPY, and return it."""
    json_path = out_dir / "train_10pct_idx.json"
    if json_path.is_file():
        return [int(i) for i in json.loads(json_path.read_text(encoding="utf-8"))]

    indices = stratified_subset_indices(y_train, fraction=fraction, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(indices) + "\n", encoding="utf-8")
    try:
        import numpy as np

        np.save(out_dir / "train_10pct_idx.npy", np.asarray(indices, dtype=np.int64))
    except ImportError:
        pass
    return indices


def load_dataset_arrays(npz_path: Path, include_test: bool = False) -> dict[str, object]:
    """Load `dataset.npz` into NumPy uint8 NHWC arrays for TRAIN, VAL, and optionally TEST."""
    import numpy as np

    data = np.load(npz_path)
    x = data["x"]  # uint8 (N, 64, 64, 3)
    y = data["y"]  # int64 (N,)
    train_idx = data["train_idx"]
    val_idx = data["val_idx"]

    out: dict[str, object] = {
        "x_train": x[train_idx],
        "y_train": y[train_idx],
        "x_val": x[val_idx],
        "y_val": y[val_idx],
        "train_idx": train_idx,
        "val_idx": val_idx,
    }
    if include_test:
        if "test_idx" not in data:
            raise KeyError(
                f"{npz_path} does not contain 'test_idx'. Rebuild dataset.npz with official ILSVRC-2012 TEST images."
            )
        test_idx = data["test_idx"]
        out["x_test"] = x[test_idx]
        out["y_test"] = y[test_idx]
        out["test_idx"] = test_idx
    return out


def compute_train_channel_stats(x_train_uint8) -> tuple[list[float], list[float]]:
    """Compute per-channel RGB mean and std in [0, 1] strictly on TRAIN images."""
    import numpy as np

    xf = x_train_uint8.astype(np.float64) / 255.0
    mean = xf.mean(axis=(0, 1, 2)).tolist()
    std = xf.std(axis=(0, 1, 2)).tolist()
    return [float(m) for m in mean], [float(max(s, 1e-6)) for s in std]


def get_shared_image_transforms(
    train: bool,
    mean: Sequence[float],
    std: Sequence[float],
    image_size: int = 64,
    aug_cfg: dict | None = None,
):
    """Build the single shared augmentation/preprocessing transform for all image classifiers."""
    from torchvision import transforms

    aug_cfg = aug_cfg or {}
    ops = []
    if image_size != 64:
        ops.append(transforms.Resize((image_size, image_size)))

    if train:
        pad = int(aug_cfg.get("random_crop_padding", 4))
        if pad > 0:
            ops.append(transforms.RandomCrop(image_size, padding=pad, padding_mode="reflect"))
        flip_p = float(aug_cfg.get("random_horizontal_flip_p", 0.5))
        if flip_p > 0:
            ops.append(transforms.RandomHorizontalFlip(p=flip_p))
        cj = aug_cfg.get("color_jitter")
        if cj and len(cj) == 4:
            ops.append(transforms.ColorJitter(brightness=cj[0], contrast=cj[1], saturation=cj[2], hue=cj[3]))

    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=list(mean), std=list(std))])
    return transforms.Compose(ops)


class T12ImageDataset:
    """PyTorch Dataset wrapping in-memory uint8 NHWC arrays with PIL transforms."""

    def __init__(self, x_uint8, y_int64, transform=None) -> None:
        self.x = x_uint8
        self.y = y_int64
        self.transform = transform

    def __len__(self) -> int:
        return int(len(self.y))

    def __getitem__(self, idx: int):
        from PIL import Image
        import torch

        img = Image.fromarray(self.x[idx])
        if self.transform is not None:
            img_t = self.transform(img)
        else:
            img_t = torch.from_numpy(self.x[idx]).permute(2, 0, 1).float().div_(255.0)
        return img_t, int(self.y[idx])
