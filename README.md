# CSE473 Team T12 — Learning ImageNet Representations with VAEs and GANs

**Ain Shams University — Faculty of Engineering — Mechatronics Engineering Department (Fall 2026)**

**Private GitHub Repository:** `https://github.com/b-sameh/t12-imagenet-vae-gan`

This repository contains the complete, reproducible end-to-end PyTorch codebase for **Milestone 1 (Dataset, Scratch Conv-VAE, Latent Space Diagnostics, Downstream Classifiers & 10% Label Efficiency)** and **Milestone 2 (Advanced Classifiers, Five-Optimiser Study + From-Scratch AdamW, VAE Decoder Generation & 10k FID/KID, Scratch VAE-GAN, Synthetic Data Augmentation, and Consolidated Compute Cost Registry)**.

---

## Team T12 Assigned Classes (ILSVRC-2012)

| Label | WordNet ID | Class | TRAIN | VAL | TEST |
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

---

## Repository Layout

```text
t12-imagenet-vae-gan/
├── configs/                 # Team T12 card, 6-run VAE study, M1/M2 classifier & optimiser protocols
├── notebooks/               # Colab/local notebooks for every M1 (01–04) and M2 (01–05) stage
├── report/                  # Report templates and final consolidated PDF report
├── results/
│   ├── data/                # Tracked split index files (train/val/test/10% indices, metadata)
│   ├── runs/                # Deterministic JSON run records for every M1 & M2 run
│   ├── figures/             # Generated plots, reconstructions, latent diagnostics, and grids
│   ├── checkpoints.csv      # SHA-256 hashes & cloud URLs for all listed checkpoints
│   ├── predictions.md       # Pre-registered hypotheses committed before each main study
│   ├── selected_vae.json    # Chosen canonical VAE (`vae_z128`)
│   ├── selected_m2_classifier.json
│   ├── selected_m2_optimiser.json
│   └── table_*.csv          # Verified Tables 1.1–1.4 and 2.1–2.6
├── scripts/                 # Dataset builder CLI (`build_dataset.py`, `build_dataset_hf64.py`)
├── src/
│   ├── common/              # Constants, data loading, 10% subset, shared augmentations, metrics, tracking
│   ├── data/                # Reproducible subset builder (raw ImageNet or T12_Splits) + Table 1.1
│   ├── vae/                 # Scratch Conv-VAE, resumable trainer, evaluator, 6-run study
│   ├── latent/              # t-SNE/UMAP projections, active-unit traversals, SLERP interpolations, overlap
│   ├── classifiers/         # M1 probes/baselines/ResNet-18 + M2.1 ResNet-Small, EfficientCNN, Small ViT
│   ├── optimisers/          # M2.2 5-optimiser controlled study + from-scratch CustomAdamW
│   ├── generation/          # M2.3 prior & class-conditional sampling, 10k-sample FID/KID, agreement
│   ├── vaegan/              # M2.4 scratch spectral-norm discriminator, VAE-GAN trainer, comparison
│   ├── augmentation/        # M2.5 synthetic data augmentation study (ratios 0, 0.25, 0.5, 1.0)
│   └── eval/                # Unified checkpoint evaluator (`eval_checkpoint`), cost table (`build_cost_table`), git contribution
└── tests/                   # Unit tests covering M1 & M2 modules, CustomAdamW, FID/KID, VAE-GAN, augmentation
```

---

## 1. Rebuilding the Subset (`results/data/dataset.npz`)

Raw ImageNet images, `dataset.npz`, and `*.pt` checkpoints are excluded via `.gitignore`. To rebuild `results/data/dataset.npz`, all split index files, `results/table_1_1.csv`, and `results/figures/dataset_class_examples.png`:

```bash
PYTHONPATH=src python scripts/build_dataset.py \
  --mode raw \
  --raw-train-dir /path/to/imagenet/train \
  --raw-val-dir /path/to/imagenet/val \
  --val-gt-csv /path/to/imagenet/val_ground_truth.csv \
  --output-dir results/data \
  --results-dir results
```

---

## 2. Running & Reproducing Milestone 1 & Milestone 2

### M1.1 — Controlled 6-Run VAE Study (`table_1_2.csv`)
```bash
PYTHONPATH=src python -m vae.run_study \
  --config configs/vae_study.json \
  --member Bola \
  --data results/data/dataset.npz \
  --ckpt-dir results/checkpoints/vae
```

### M1.2 — Latent Space Diagnostics
```bash
PYTHONPATH=src python -m latent.analyze \
  --checkpoint results/checkpoints/vae_z128_final.pt \
  --data results/data/dataset.npz \
  --results-dir results
```

### M1.3 — Downstream Classifiers & 10% Label Efficiency (`table_1_3.csv`, `table_1_4.csv`)
```bash
PYTHONPATH=src python -m classifiers.run_m1_classifiers \
  --config configs/m1_classifiers.json \
  --data results/data/dataset.npz \
  --vae-checkpoint results/checkpoints/vae_z128_final.pt \
  --ckpt-dir results/checkpoints/m1_classifiers \
  --eval-test
```

### M2.1 — Three Advanced Scratch Classifiers (`table_2_1.csv`)
```bash
PYTHONPATH=src python -m classifiers.run_m2_classifiers \
  --config configs/m2_classifiers.json \
  --data results/data/dataset.npz \
  --results-dir results \
  --ckpt-dir results/checkpoints/m2_classifiers \
  --eval-test
```

### M2.2 — Five-Optimiser Controlled Study (`table_2_2.csv`)
```bash
PYTHONPATH=src python -m optimisers.run_optimiser_study \
  --config configs/m2_optimisers.json \
  --selected-classifier results/selected_m2_classifier.json \
  --data results/data/dataset.npz \
  --results-dir results \
  --ckpt-dir results/checkpoints/m2_optimisers \
  --eval-test
```

### M2.3 — VAE Decoder Generation & 10k-Sample FID/KID (`table_2_3.csv`)
```bash
PYTHONPATH=src python -m generation.generate \
  --model-tag vae \
  --checkpoint results/checkpoints/vae_z128_final.pt \
  --data results/data/dataset.npz \
  --best-classifier-json results/selected_m2_optimiser.json \
  --n-samples 10000 \
  --results-dir results
```

### M2.4 — Scratch VAE-GAN Training, Generation & Side-by-Side Comparison (`table_2_3.csv`, `table_2_4.csv`)
```bash
PYTHONPATH=src python -m vaegan.train \
  --vae-checkpoint results/checkpoints/vae_z128_final.pt \
  --data results/data/dataset.npz \
  --epochs 30 --fid-every 10 --fid-samples 2048 \
  --results-dir results --ckpt-dir results/checkpoints/vaegan

PYTHONPATH=src python -m generation.generate \
  --model-tag vae_gan \
  --checkpoint results/checkpoints/vaegan/m2_vaegan_default_final.pt \
  --data results/data/dataset.npz \
  --best-classifier-json results/selected_m2_optimiser.json \
  --n-samples 10000 --results-dir results

PYTHONPATH=src python -m vaegan.compare_vae_vaegan \
  --vae-checkpoint results/checkpoints/vae_z128_final.pt \
  --vaegan-checkpoint results/checkpoints/vaegan/m2_vaegan_default_final.pt \
  --data results/data/dataset.npz \
  --results-dir results --ckpt-dir results/checkpoints/vaegan --eval-test
```

### M2.5 & M2.6 — Synthetic Augmentation & Consolidated Cost Table (`table_2_5.csv`, `table_2_6.csv`)
```bash
PYTHONPATH=src python -m augmentation.run_synthetic_aug \
  --data results/data/dataset.npz \
  --vae-checkpoint results/checkpoints/vae_z128_final.pt \
  --vaegan-checkpoint results/checkpoints/vaegan/m2_vaegan_default_final.pt \
  --selected-optimiser results/selected_m2_optimiser.json \
  --results-dir results --eval-test

PYTHONPATH=src python -m eval.build_cost_table \
  --runs-dir results/runs --output results/table_2_6.csv
```

---

## 3. Oral Assessment Verification, Contribution Report & Unit Tests

```bash
# Reproduce any listed checkpoint on VAL or TEST (with SHA-256 verification):
PYTHONPATH=src python -m eval.eval_checkpoint \
  --model-id vae_z128 \
  --checkpoint results/checkpoints/vae_z128_final.pt \
  --split val --data results/data/dataset.npz

# Generate Git Contribution Table & Weekly Commit Chart:
PYTHONPATH=src python -m eval.git_contribution --repo . --output-dir results

# Run all unit tests:
PYTHONPATH=src python -m unittest discover -s tests -v
```
