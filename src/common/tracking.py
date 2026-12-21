"""Experiment tracking: run JSON records, SHA-256 hashing, checkpoints.csv, and seeding."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import subprocess
from pathlib import Path

CHECKPOINT_FIELDS = [
    "model_id",
    "milestone",
    "member",
    "model_type",
    "latent_dim",
    "checkpoint_file",
    "sha256",
    "cloud_url",
    "chosen",
]


def set_seed(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy (if available), and PyTorch (if available)."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def get_gpu_name(device=None) -> str:
    try:
        import torch

        if device is not None and getattr(device, "type", str(device)) == "cuda":
            return torch.cuda.get_device_name(device)
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "CPU"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_run_record(path: Path, record: dict) -> None:
    """Write a compliant run record JSON file to `results/runs/<run_id>.json`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def upsert_checkpoint_row(csv_path: Path, row: dict[str, object]) -> None:
    """Insert or update a row in `results/checkpoints.csv` keyed by `model_id`."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8") as fh:
            for existing in csv.DictReader(fh):
                if existing.get("model_id") != str(row.get("model_id", "")):
                    rows.append(existing)
    rows.append({k: str(row.get(k, "")) for k in CHECKPOINT_FIELDS})
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CHECKPOINT_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in CHECKPOINT_FIELDS})
