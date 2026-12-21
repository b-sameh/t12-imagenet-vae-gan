"""Reproducible Team T12 64x64 RGB ImageNet-1k subset builder.

Supports two modes:
  1. `--mode raw`: Extracts Team T12's 10 classes directly from raw ILSVRC-2012 train folders
     (one folder per WordNet ID) and official ILSVRC-2012 validation images + ground-truth CSV/TXT,
     converts grayscale/CMYK to RGB, center-crops to square + bicubic resizes to 64x64,
     holds out a stratified 10% VAL split (fixed seed 473), keeps official 500 TEST images,
     and saves:
       - `results/data/dataset.npz` (keys: x, y, train_idx, val_idx, [test_idx])
       - `results/data/train_idx.{json,npy}`, `val_idx.{json,npy}`, `test_idx.{json,npy}`
       - `results/data/train_10pct_idx.{json,npy}` (class-stratified 10% TRAIN subset for M1 & M2)
       - `results/data/array_index.csv`, `conversion_log.csv`, `dataset_format.json`
       - `results/table_1_1.csv` (Table 1.1: images per class and split, files converted/rejected)
       - `results/figures/dataset_class_examples.png` (required M1 figure)
  2. `--mode splits`: Builds the same artifacts from a pre-extracted `T12_Splits/` directory
     (compatible with Member A's Milestone 1 archive).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import struct
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

from common.constants import (
    CLASS_NAMES,
    DEFAULT_SEED,
    IMAGE_SIZE,
    LABEL_TO_WNID,
    NUM_CHANNELS,
    NUM_CLASSES,
    T12_CLASSES,
    WNID_TO_LABEL,
)
from common.data import build_or_load_10pct_subset

NPY_MAGIC = b"\x93NUMPY"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def encode_npy_header(descr: str, shape: tuple[int, ...]) -> bytes:
    dict_str = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {repr(shape)}, }}"
    base = dict_str.encode("ascii")
    total_unpadded = 10 + len(base) + 1
    pad_len = (64 - (total_unpadded % 64)) % 64
    header = base + (b" " * pad_len) + b"\n"
    return NPY_MAGIC + b"\x01\x00" + struct.pack("<H", len(header)) + header


def make_npy_bytes(descr: str, shape: tuple[int, ...], payload: bytes) -> bytes:
    return encode_npy_header(descr, shape) + payload


def pack_int64_npy(values: Sequence[int]) -> bytes:
    payload = struct.pack(f"<{len(values)}q", *values)
    return make_npy_bytes("<i8", (len(values),), payload)


def center_crop_and_resize_rgb(img, size: tuple[int, int] = IMAGE_SIZE):
    """Convert any PIL image (RGB/L/LA/CMYK/P/RGBA) to 64x64 RGB via square center-crop + bicubic resize."""
    from PIL import Image

    orig_mode = img.mode
    converted = orig_mode != "RGB"
    rgb = img.convert("RGB") if converted else img
    w, h = rgb.size
    if (w, h) != size:
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        rgb = rgb.crop((left, top, left + side, top + side))
        resample = getattr(Image, "Resampling", Image).BICUBIC
        rgb = rgb.resize(size, resample=resample)
    return rgb, orig_mode, converted


def save_class_example_grid(
    x_bytes: bytearray,
    labels: Sequence[int],
    train_idx: Sequence[int],
    out_png: Path,
    samples_per_class: int = 5,
) -> None:
    """Save the required Milestone 1 figure: example images of every class after preprocessing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[warn] matplotlib/numpy not installed; skipping dataset_class_examples.png")
        return

    img_bytes = IMAGE_SIZE[0] * IMAGE_SIZE[1] * NUM_CHANNELS
    by_class: dict[int, list[int]] = defaultdict(list)
    for i in train_idx:
        lbl = int(labels[i])
        if len(by_class[lbl]) < samples_per_class:
            by_class[lbl].append(i)

    fig, axes = plt.subplots(NUM_CLASSES, samples_per_class, figsize=(samples_per_class * 1.4, NUM_CLASSES * 1.25))
    for c in range(NUM_CLASSES):
        idxs = by_class.get(c, [])
        for j in range(samples_per_class):
            ax = axes[c, j]
            if j < len(idxs):
                pos = idxs[j] * img_bytes
                arr = np.frombuffer(x_bytes[pos : pos + img_bytes], dtype=np.uint8).reshape(64, 64, 3)
                ax.imshow(arr)
            ax.axis("off")
            if j == 0:
                ax.text(
                    -0.12,
                    0.5,
                    f"{c}: {CLASS_NAMES[c]}\n({LABEL_TO_WNID[c]})",
                    transform=ax.transAxes,
                    va="center",
                    ha="right",
                    fontsize=8,
                    fontweight="bold",
                )
    fig.suptitle("Team T12 — Preprocessed 64x64 RGB Example Images (TRAIN Split)", fontsize=11, y=0.995)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_table_1_1(
    results_dir: Path,
    train_counts: dict[int, int],
    val_counts: dict[int, int],
    test_counts: dict[int, int],
    converted_counts: dict[int, int],
    rejected_counts: dict[int, int],
) -> None:
    """Write Milestone 1 Table 1.1 (Dataset summary per class and split) as CSV and Markdown."""
    csv_path = results_dir / "table_1_1.csv"
    fields = ["label", "wnid", "class_name", "train", "val", "test", "total", "converted_to_rgb", "rejected"]
    rows = []
    for c in T12_CLASSES:
        lbl = int(c["label"])
        tr = train_counts.get(lbl, 0)
        va = val_counts.get(lbl, 0)
        te = test_counts.get(lbl, 0)
        rows.append(
            {
                "label": lbl,
                "wnid": c["wnid"],
                "class_name": c["name"],
                "train": tr,
                "val": va,
                "test": te,
                "total": tr + va + te,
                "converted_to_rgb": converted_counts.get(lbl, 0),
                "rejected": rejected_counts.get(lbl, 0),
            }
        )
    rows.append(
        {
            "label": "TOTAL",
            "wnid": "10 classes",
            "class_name": "All Team T12 classes",
            "train": sum(r["train"] for r in rows),
            "val": sum(r["val"] for r in rows),
            "test": sum(r["test"] for r in rows),
            "total": sum(r["total"] for r in rows),
            "converted_to_rgb": sum(r["converted_to_rgb"] for r in rows),
            "rejected": sum(r["rejected"] for r in rows),
        }
    )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _load_excluded_files(config_path: Path | None) -> set[str]:
    if config_path is None or not config_path.is_file():
        return set()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    return {str(f) for f in cfg.get("excluded_files", [])}


def _load_val_ground_truth_csv(gt_path: Path) -> list[tuple[str, str]]:
    """Load official ILSVRC-2012 validation mapping from a CSV with columns `filename,wnid`."""
    entries: list[tuple[str, str]] = []
    with gt_path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            fn = row.get("filename") or row.get("image") or row.get("file")
            wnid = row.get("wnid") or row.get("synset")
            if fn and wnid and wnid in WNID_TO_LABEL:
                entries.append((fn.strip(), wnid.strip()))
    return entries


def build_from_raw(
    raw_train_dir: Path,
    raw_val_dir: Path | None,
    val_gt_csv: Path | None,
    output_dir: Path,
    results_dir: Path,
    seed: int = DEFAULT_SEED,
    val_fraction: float = 0.10,
    excluded_files: set[str] | None = None,
    compress: bool = True,
) -> dict:
    """Build dataset.npz + all index files + Table 1.1 from raw ImageNet-1k directories."""
    from PIL import Image

    excluded = excluded_files or set()
    conversion_log: list[dict[str, object]] = []
    converted_counts: Counter[int] = Counter()
    rejected_counts: Counter[int] = Counter()

    train_records: list[tuple[int, str, Path]] = []
    val_records: list[tuple[int, str, Path]] = []
    test_records: list[tuple[int, str, Path]] = []

    rng = random.Random(seed)
    for c in T12_CLASSES:
        lbl = int(c["label"])
        wnid = str(c["wnid"])
        cls_dir = raw_train_dir / wnid
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing raw ImageNet train class folder: {cls_dir}")
        files = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        valid_files: list[Path] = []
        for p in files:
            if p.name in excluded:
                rejected_counts[lbl] += 1
                conversion_log.append({"file": p.name, "wnid": wnid, "label": lbl, "action": "rejected", "reason": "excluded_by_policy"})
                continue
            valid_files.append(p)
        rng.shuffle(valid_files)
        n_val = max(1, int(round(len(valid_files) * val_fraction)))
        for p in valid_files[:n_val]:
            val_records.append((lbl, wnid, p))
        for p in valid_files[n_val:]:
            train_records.append((lbl, wnid, p))

    if raw_val_dir is not None and val_gt_csv is not None:
        for fn, wnid in _load_val_ground_truth_csv(val_gt_csv):
            lbl = WNID_TO_LABEL[wnid]
            p = raw_val_dir / fn
            if not p.is_file():
                p_alt = raw_val_dir / wnid / fn
                p = p_alt if p_alt.is_file() else p
            if not p.is_file() or p.name in excluded:
                rejected_counts[lbl] += 1
                conversion_log.append({"file": fn, "wnid": wnid, "label": lbl, "action": "rejected", "reason": "missing_or_excluded_test"})
                continue
            test_records.append((lbl, wnid, p))

    return _pack_and_write(
        split_items=[("train", train_records), ("val", val_records), ("test", test_records)],
        output_dir=output_dir,
        results_dir=results_dir,
        conversion_log=conversion_log,
        converted_counts=converted_counts,
        rejected_counts=rejected_counts,
        seed=seed,
        compress=compress,
    )


def build_from_splits(
    splits_dir: Path,
    output_dir: Path,
    results_dir: Path,
    seed: int = DEFAULT_SEED,
    compress: bool = True,
) -> dict:
    """Build dataset.npz + index files + Table 1.1 from an existing `T12_Splits/` folder."""
    conversion_log: list[dict[str, object]] = []
    converted_counts: Counter[int] = Counter()
    rejected_counts: Counter[int] = Counter()

    def _read_split(name: str, required: bool) -> list[tuple[int, str, Path]]:
        idx_file = splits_dir / f"{name}_index.json"
        if not idx_file.is_file():
            if required:
                raise FileNotFoundError(f"Missing {idx_file}")
            return []
        rows = json.loads(idx_file.read_text(encoding="utf-8"))
        out = []
        for r in rows:
            p = splits_dir / r["path"]
            if p.is_file():
                out.append((int(r["train_label"]), str(r["wnid"]), p))
        return out

    train_records = _read_split("train", required=True)
    val_records = _read_split("val", required=True)
    test_records = _read_split("test", required=False)

    return _pack_and_write(
        split_items=[("train", train_records), ("val", val_records), ("test", test_records)],
        output_dir=output_dir,
        results_dir=results_dir,
        conversion_log=conversion_log,
        converted_counts=converted_counts,
        rejected_counts=rejected_counts,
        seed=seed,
        compress=compress,
    )


def _pack_and_write(
    split_items: list[tuple[str, list[tuple[int, str, Path]]]],
    output_dir: Path,
    results_dir: Path,
    conversion_log: list[dict[str, object]],
    converted_counts: Counter[int],
    rejected_counts: Counter[int],
    seed: int,
    compress: bool,
) -> dict:
    from PIL import Image

    img_bytes = IMAGE_SIZE[0] * IMAGE_SIZE[1] * NUM_CHANNELS
    x_buf = bytearray()
    labels: list[int] = []
    index_rows: list[list[object]] = []
    split_indices: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    split_class_counts: dict[str, Counter[int]] = {"train": Counter(), "val": Counter(), "test": Counter()}

    for split_name, records in split_items:
        for lbl, wnid, img_path in records:
            try:
                with Image.open(img_path) as im:
                    rgb, orig_mode, converted = center_crop_and_resize_rgb(im, IMAGE_SIZE)
                    raw = rgb.tobytes()
            except Exception as exc:
                rejected_counts[lbl] += 1
                conversion_log.append(
                    {"file": img_path.name, "wnid": wnid, "label": lbl, "action": "rejected", "reason": f"corrupt: {exc}"}
                )
                continue

            if converted:
                converted_counts[lbl] += 1
                conversion_log.append(
                    {"file": img_path.name, "wnid": wnid, "label": lbl, "action": "converted_to_rgb", "reason": f"mode={orig_mode}"}
                )

            arr_idx = len(labels)
            x_buf.extend(raw)
            labels.append(lbl)
            split_indices[split_name].append(arr_idx)
            split_class_counts[split_name][lbl] += 1
            sha = hashlib.sha256(raw).hexdigest()[:16]
            index_rows.append([arr_idx, split_name, lbl, wnid, str(img_path.name), sha])

    total = len(labels)
    output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = output_dir / "dataset.npz"

    x_npy = make_npy_bytes("|u1", (total, IMAGE_SIZE[1], IMAGE_SIZE[0], NUM_CHANNELS), bytes(x_buf))
    y_npy = pack_int64_npy(labels)
    train_npy = pack_int64_npy(split_indices["train"])
    val_npy = pack_int64_npy(split_indices["val"])

    compression = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    with zipfile.ZipFile(npz_path, "w", compression=compression) as zf:
        zf.writestr("x.npy", x_npy)
        zf.writestr("y.npy", y_npy)
        zf.writestr("train_idx.npy", train_npy)
        zf.writestr("val_idx.npy", val_npy)
        if split_indices["test"]:
            test_npy = pack_int64_npy(split_indices["test"])
            zf.writestr("test_idx.npy", test_npy)
            (output_dir / "test_idx.npy").write_bytes(test_npy)
            (output_dir / "test_idx.json").write_text(json.dumps(split_indices["test"]) + "\n", encoding="utf-8")

    (output_dir / "train_idx.npy").write_bytes(train_npy)
    (output_dir / "val_idx.npy").write_bytes(val_npy)
    (output_dir / "train_idx.json").write_text(json.dumps(split_indices["train"]) + "\n", encoding="utf-8")
    (output_dir / "val_idx.json").write_text(json.dumps(split_indices["val"]) + "\n", encoding="utf-8")

    # Build/save the fixed-seed 10% class-stratified TRAIN subset (reused in M1 & M2)
    y_train = [labels[i] for i in split_indices["train"]]
    train_10pct = build_or_load_10pct_subset(y_train, out_dir=output_dir, fraction=0.10, seed=seed)

    with (output_dir / "array_index.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["array_idx", "split", "train_label", "wnid", "filename", "sha256_prefix"])
        w.writerows(index_rows)

    with (output_dir / "conversion_log.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "wnid", "label", "action", "reason"])
        w.writeheader()
        w.writerows(conversion_log)

    write_table_1_1(
        results_dir=results_dir,
        train_counts=dict(split_class_counts["train"]),
        val_counts=dict(split_class_counts["val"]),
        test_counts=dict(split_class_counts["test"]),
        converted_counts=dict(converted_counts),
        rejected_counts=dict(rejected_counts),
    )

    save_class_example_grid(
        x_bytes=x_buf,
        labels=labels,
        train_idx=split_indices["train"],
        out_png=results_dir / "figures" / "dataset_class_examples.png",
    )

    spec = {
        "dataset_file": npz_path.name,
        "total_images": total,
        "train_count": len(split_indices["train"]),
        "val_count": len(split_indices["val"]),
        "test_count": len(split_indices["test"]),
        "train_10pct_count": len(train_10pct),
        "test_included": bool(split_indices["test"]),
        "seed": seed,
    }
    (output_dir / "dataset_format.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return spec


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description="Build Team T12 64x64 RGB dataset.npz and split index files.")
    p.add_argument("--mode", choices=["splits", "raw"], default="splits")
    p.add_argument("--splits-dir", type=Path, default=repo_root / "T12_Splits")
    p.add_argument("--raw-train-dir", type=Path, default=None, help="Raw ILSVRC-2012 train/ directory (folders by WNID)")
    p.add_argument("--raw-val-dir", type=Path, default=None, help="Raw ILSVRC-2012 val/ directory (official TEST)")
    p.add_argument("--val-gt-csv", type=Path, default=None, help="CSV with columns filename,wnid for official TEST")
    p.add_argument("--config", type=Path, default=repo_root / "configs" / "team_t12.json")
    p.add_argument("--output-dir", type=Path, default=repo_root / "results" / "data")
    p.add_argument("--results-dir", type=Path, default=repo_root / "results")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--no-compress", action="store_true")
    args = p.parse_args(argv)

    if args.mode == "raw":
        if args.raw_train_dir is None:
            raise ValueError("--raw-train-dir is required when --mode raw")
        spec = build_from_raw(
            raw_train_dir=args.raw_train_dir,
            raw_val_dir=args.raw_val_dir,
            val_gt_csv=args.val_gt_csv,
            output_dir=args.output_dir,
            results_dir=args.results_dir,
            seed=args.seed,
            excluded_files=_load_excluded_files(args.config),
            compress=not args.no_compress,
        )
    else:
        spec = build_from_splits(
            splits_dir=args.splits_dir,
            output_dir=args.output_dir,
            results_dir=args.results_dir,
            seed=args.seed,
            compress=not args.no_compress,
        )

    print(json.dumps(spec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
