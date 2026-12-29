"""Build Team T12 64x64 RGB dataset.npz from Hugging Face `benjamin-paine/imagenet-1k-64x64`.

Uses official ILSVRC-2012 64x64 downsampled images for Team T12's exact 10 classes:
  0: n01667778 (terrapin)
  1: n01855032 (red-breasted merganser)
  2: n02099267 (flat-coated retriever)
  3: n02099429 (curly-coated retriever)
  4: n02115913 (dhole)
  5: n03000684 (chain saw)
  6: n03127747 (crash helmet)
  7: n03496892 (harvester)
  8: n04557648 (water bottle)
  9: n07717556 (butternut squash)

Uses HTTP range requests via HfFileSystem + Parquet row-group statistics / column pruning
so only matching row groups are fetched (minimizing bandwidth).

Outputs:
  - results/data/dataset.npz  (keys: x, y, train_idx, val_idx, test_idx)
  - results/data/train_idx.{json,npy}, val_idx.{json,npy}, test_idx.{json,npy}
  - results/data/train_10pct_idx.{json,npy}
  - results/table_1_1.csv
  - results/figures/dataset_class_examples.png
"""
from __future__ import annotations

import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from common.constants import DEFAULT_SEED, IMAGE_SIZE, LABEL_TO_WNID, NUM_CLASSES
from common.data import build_or_load_10pct_subset
from data.build_subset import save_class_example_grid, write_table_1_1

EXPECTED_NAME_SUBSTRINGS = {
    0: "terrapin",
    1: "red-breasted merganser",
    2: "flat-coated retriever",
    3: "curly-coated retriever",
    4: "dhole",
    5: "chain saw",
    6: "crash helmet",
    7: "harvester",
    8: "water bottle",
    9: "butternut squash",
}


def resolve_imagenet_indices(label_names: list[str]) -> dict[int, int]:
    """Map HuggingFace ImageNet-1k label index (0..999) -> Team T12 label (0..9)."""
    imnet_to_t12: dict[int, int] = {}
    for t12_lbl, expected in EXPECTED_NAME_SUBSTRINGS.items():
        matches = [
            i for i, name in enumerate(label_names)
            if expected.lower() in name.lower()
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected unique match for T12 class {t12_lbl} ({expected!r}), got {[(m, label_names[m]) for m in matches]}"
            )
        imnet_idx = matches[0]
        imnet_to_t12[imnet_idx] = t12_lbl
        print(f"  T12 {t12_lbl} ({LABEL_TO_WNID[t12_lbl]}): ImageNet idx {imnet_idx} -> {label_names[imnet_idx]!r}", flush=True)
    return imnet_to_t12


def _rg_might_contain_targets(pf, rg_idx: int, lbl_col_idx: int, target_set: set[int]) -> bool:
    """Check Parquet row-group min/max statistics to skip row groups without downloading data."""
    col_meta = pf.metadata.row_group(rg_idx).column(lbl_col_idx)
    stats = col_meta.statistics
    if stats is None or not stats.has_min_max:
        return True
    lo, hi = int(stats.min), int(stats.max)
    return any(lo <= t <= hi for t in target_set)


def extract_split_from_hf(
    repo_id: str,
    split_prefix: str,
    imnet_to_t12: dict[int, int],
    target_set: set[int],
) -> tuple[list[np.ndarray], list[int], Counter[int]]:
    """Scan remote Parquet shards via HfFileSystem HTTP range requests + row-group pruning."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    api = HfApi()
    files = sorted(
        f for f in api.list_repo_files(repo_id, repo_type="dataset")
        if f.startswith(f"data/{split_prefix}-") and f.endswith(".parquet")
    )
    print(f"[{split_prefix}] Found {len(files)} parquet shards in {repo_id}", flush=True)

    hffs = HfFileSystem()
    imgs: list[np.ndarray] = []
    labels: list[int] = []
    converted: Counter[int] = Counter()
    target_arr = np.array(sorted(target_set), dtype=np.int64)

    for idx_f, rel_path in enumerate(files, 1):
        hf_path = f"datasets/{repo_id}/{rel_path}"
        matched_in_shard = 0
        with hffs.open(hf_path, "rb") as fh:
            pf = pq.ParquetFile(fh)
            lbl_col_idx = pf.schema.names.index("label")

            for rg in range(pf.num_row_groups):
                if not _rg_might_contain_targets(pf, rg, lbl_col_idx, target_set):
                    continue
                tbl_lbl = pf.read_row_group(rg, columns=["label"])
                lbl_vals = tbl_lbl.column("label").to_numpy(zero_copy_only=False)
                mask = np.isin(lbl_vals, target_arr)
                if not mask.any():
                    continue
                row_indices = np.nonzero(mask)[0]
                tbl_img = pf.read_row_group(rg, columns=["image"])
                img_col = tbl_img.column("image")
                for r_i in row_indices:
                    t12_lbl = imnet_to_t12[int(lbl_vals[r_i])]
                    cell = img_col[int(r_i)].as_py()
                    raw_bytes = cell["bytes"] if isinstance(cell, dict) else cell
                    with Image.open(io.BytesIO(raw_bytes)) as im:
                        if im.mode != "RGB":
                            converted[t12_lbl] += 1
                            im = im.convert("RGB")
                        if im.size != IMAGE_SIZE:
                            im = im.resize(IMAGE_SIZE, Image.Resampling.BICUBIC)
                        arr = np.asarray(im, dtype=np.uint8)
                    imgs.append(arr)
                    labels.append(t12_lbl)
                    matched_in_shard += 1
        print(
            f"  [{split_prefix}] shard {idx_f}/{len(files)} ({Path(rel_path).name}): +{matched_in_shard} (total={len(labels)})",
            flush=True,
        )
    return imgs, labels, converted


def main() -> int:
    from datasets import load_dataset_builder

    repo_id = "benjamin-paine/imagenet-1k-64x64"
    print(f"Inspecting dataset metadata for {repo_id} ...", flush=True)
    builder = load_dataset_builder(repo_id)
    label_names = list(builder.info.features["label"].names)
    print(f"Total ImageNet classes: {len(label_names)}", flush=True)
    imnet_to_t12 = resolve_imagenet_indices(label_names)
    target_set = set(imnet_to_t12.keys())

    # 1. Extract official train split -> stratified 90% TRAIN / 10% VAL (seed=473)
    tr_imgs, tr_labels, conv_tr = extract_split_from_hf(repo_id, "train", imnet_to_t12, target_set)

    # 2. Extract official validation split -> 500 TEST images (50 per class)
    te_imgs, te_labels, conv_te = extract_split_from_hf(repo_id, "validation", imnet_to_t12, target_set)

    converted_counts = conv_tr + conv_te
    rejected_counts: Counter[int] = Counter()

    # Stratified 10% VAL split with fixed seed 473
    by_class: dict[int, list[int]] = defaultdict(list)
    for i, lbl in enumerate(tr_labels):
        by_class[lbl].append(i)

    rng = random.Random(DEFAULT_SEED)
    train_sel: list[int] = []
    val_sel: list[int] = []
    train_counts: dict[int, int] = {}
    val_counts: dict[int, int] = {}
    test_counts: dict[int, int] = Counter(te_labels)

    for c in range(NUM_CLASSES):
        pool = list(by_class[c])
        rng.shuffle(pool)
        n_val = max(1, int(round(len(pool) * 0.10)))
        val_sel.extend(pool[:n_val])
        train_sel.extend(pool[n_val:])
        val_counts[c] = n_val
        train_counts[c] = len(pool) - n_val

    x_list = [tr_imgs[i] for i in train_sel] + [tr_imgs[i] for i in val_sel] + te_imgs
    y_list = [tr_labels[i] for i in train_sel] + [tr_labels[i] for i in val_sel] + te_labels

    n_train = len(train_sel)
    n_val = len(val_sel)
    n_test = len(te_imgs)

    x_arr = np.stack(x_list, axis=0).astype(np.uint8)
    y_arr = np.asarray(y_list, dtype=np.int64)
    train_idx = np.arange(0, n_train, dtype=np.int64)
    val_idx = np.arange(n_train, n_train + n_val, dtype=np.int64)
    test_idx = np.arange(n_train + n_val, n_train + n_val + n_test, dtype=np.int64)

    out_dir = REPO_ROOT / "results" / "data"
    results_dir = REPO_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_path = out_dir / "dataset.npz"
    np.savez_compressed(
        npz_path,
        x=x_arr,
        y=y_arr,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )

    np.save(out_dir / "train_idx.npy", train_idx)
    np.save(out_dir / "val_idx.npy", val_idx)
    np.save(out_dir / "test_idx.npy", test_idx)
    (out_dir / "train_idx.json").write_text(json.dumps(train_idx.tolist()) + "\n", encoding="utf-8")
    (out_dir / "val_idx.json").write_text(json.dumps(val_idx.tolist()) + "\n", encoding="utf-8")
    (out_dir / "test_idx.json").write_text(json.dumps(test_idx.tolist()) + "\n", encoding="utf-8")

    train_10pct = build_or_load_10pct_subset(y_arr[train_idx].tolist(), out_dir=out_dir, fraction=0.10, seed=DEFAULT_SEED)

    write_table_1_1(
        results_dir=results_dir,
        train_counts=train_counts,
        val_counts=val_counts,
        test_counts=dict(test_counts),
        converted_counts=dict(converted_counts),
        rejected_counts=dict(rejected_counts),
    )

    save_class_example_grid(
        x_bytes=bytearray(x_arr.tobytes()),
        labels=y_arr.tolist(),
        train_idx=train_idx.tolist(),
        out_png=results_dir / "figures" / "dataset_class_examples.png",
    )

    spec = {
        "dataset_file": npz_path.name,
        "source": repo_id,
        "total_images": int(len(y_arr)),
        "train_count": int(n_train),
        "val_count": int(n_val),
        "test_count": int(n_test),
        "train_10pct_count": int(len(train_10pct)),
        "test_included": True,
        "seed": DEFAULT_SEED,
        "per_class_train": train_counts,
        "per_class_val": val_counts,
        "per_class_test": {int(k): int(v) for k, v in sorted(test_counts.items())},
    }
    (out_dir / "dataset_format.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print("Dataset built successfully:", flush=True)
    print(json.dumps(spec, indent=2), flush=True)
    print(f"Saved to {npz_path} ({npz_path.stat().st_size / (1024**2):.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
