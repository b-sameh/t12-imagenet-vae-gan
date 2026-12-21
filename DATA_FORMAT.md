# Team T12 Dataset Format (`results/data/dataset.npz`)

## 1. Team T12 Ten ImageNet-1k (ILSVRC-2012) Classes

| Label | WordNet ID | Class Name | TRAIN | VAL | TEST (Official Val) |
| :---: | :--- | :--- | :---: | :---: | :---: |
| `0` | `n01667778` | terrapin | 1,170 | 130 | 50 |
| `1` | `n01855032` | red-breasted merganser | 1,027 | 114 | 50 |
| `2` | `n02099267` | flat-coated retriever | 1,170 | 130 | 50 |
| `3` | `n02099429` | curly-coated retriever | 1,096 | 122 | 50 |
| `4` | `n02115913` | dhole | 1,170 | 130 | 50 |
| `5` | `n03000684` | chain saw | 1,075 | 119 | 50 |
| `6` | `n03127747` | crash helmet | 1,170 | 130 | 50 |
| `7` | `n03496892` | harvester | 1,170 | 130 | 50 |
| `8` | `n04557648` | water bottle | 1,170 | 130 | 50 |
| `9` | `n07717556` | butternut squash | 1,170 | 130 | 50 |
| **Total** | **10 classes** | — | **11,388** | **1,265** | **500** |

## 2. Single Array Archive (`results/data/dataset.npz`)

| Key | Dtype | Shape | Layout / Semantics |
| :--- | :--- | :--- | :--- |
| `x` | `uint8` | `(N, 64, 64, 3)` | NHWC, RGB in `[0, 255]` |
| `y` | `int64` | `(N,)` | Class label in `0..9` |
| `train_idx` | `int64` | `(11388,)` | 0-based indices into `x` and `y` for TRAIN |
| `val_idx` | `int64` | `(1265,)` | 0-based indices into `x` and `y` for VAL |
| `test_idx` | `int64` | `(500,)` | *(Present when built with official ILSVRC-2012 val)* 0-based indices for TEST |

## 3. Standalone Split Index Files (Tracked in Git)

- `results/data/train_idx.json`, `results/data/train_idx.npy`
- `results/data/val_idx.json`, `results/data/val_idx.npy`
- `results/data/train_10pct_idx.json`, `results/data/train_10pct_idx.npy` (class-stratified 10% TRAIN subset, fixed seed `473`, reused in Milestone 1 & Milestone 2)
- `results/data/array_index.csv` and `results/data/dataset_format.json`
