# CSE473 Team T12 — Learning ImageNet Representations with VAEs and GANs

**Ain Shams University — Faculty of Engineering — Mechatronics Engineering Department (Fall 2026)**

This repository contains the complete, reproducible codebase for **Milestone 1 (Encoder & Classification)** and is structured to extend cleanly step-by-step into **Milestone 2 (Advanced Classifiers, Optimiser Study, Generation, VAE-GAN, and Synthetic Augmentation)**.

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
├── configs/                 # Team T12 card, 6-run VAE study, M1 classifier protocol
├── notebooks/               # Colab-ready notebooks for every Milestone 1 stage
├── report/                  # Milestone 1 report template (all required sections)
├── results/
│   ├── data/                # Tracked split index files (train/val/10% indices, metadata)
│   ├── runs/                # One JSON record per training run (includes verified M1 VAE runs)
│   ├── figures/             # Generated figures (includes verified M1 VAE figures)
│   ├── checkpoints.csv      # SHA-256 hashes & Google Drive links for all model checkpoints
│   ├── predictions.md       # Pre-registered hypotheses committed before each main study
│   ├── selected_vae.json    # Chosen canonical VAE (`vae_z128`)
│   └── table_1_2.{csv,md}   # Verified Milestone 1 Table 1.2
├── scripts/                 # CLI entry points (`build_dataset.py`)
├── src/
│   ├── common/              # Constants, data loading, 10% subset, shared augmentations, metrics, tracking
│   ├── data/                # Reproducible subset builder (raw ImageNet or T12_Splits) + Table 1.1
│   ├── vae/                 # Scratch Conv-VAE, resumable trainer, evaluator, 6-run study
│   ├── latent/              # t-SNE/UMAP projections, active-unit traversals, interpolations, overlap analysis
│   ├── classifiers/         # Linear/MLP probes, fine-tuned encoder, supervised baseline, pretrained ResNet-18
│   └── eval/                # Single unified checkpoint evaluator + git contribution report generator
└── tests/                   # Unit tests for dataset, VAE, classifiers, and protocol compliance
```

---

## 1. Rebuilding the Subset from Raw ImageNet-1k Files

Images and `dataset.npz` are kept out of git (`.gitignore`). To rebuild `results/data/dataset.npz`, all split index files (including the fixed-seed 10% TRAIN subset `train_10pct_idx.json`), `results/table_1_1.csv`, and `results/figures/dataset_class_examples.png`:

```bash
# From raw ILSVRC-2012 folders (e.g. in a Kaggle notebook with ImageNet attached):
PYTHONPATH=src python scripts/build_dataset.py \
  --mode raw \
  --raw-train-dir /path/to/imagenet/train \
  --raw-val-dir /path/to/imagenet/val \
  --val-gt-csv /path/to/imagenet/val_ground_truth.csv \
  --output-dir results/data \
  --results-dir results

# Or from pre-extracted T12_Splits/:
PYTHONPATH=src python scripts/build_dataset.py --mode splits --splits-dir T12_Splits
```

---

## 2. Running & Reproducing Milestone 1

### A. Reproduce Table 1.2 (Controlled 6-Run VAE Study)
All 6 runs (`default`, `z32`, `z128`, `beta0.25`, `beta4`, `warmup_off`) are already completed and recorded in `results/runs/vae_*.json` with `vae_z128` selected (`VAL Neg-ELBO = 262.58`, `128/128` active units). To re-run or resume on Colab T4:

```bash
PYTHONPATH=src python -m vae.run_study \
  --config configs/vae_study.json \
  --member Bola \
  --data results/data/dataset.npz \
  --ckpt-dir /content/drive/MyDrive/CSE473_T12/checkpoints/vae
```

### B. Latent Space Analysis (Milestone 1.2)
```bash
PYTHONPATH=src python -m latent.analyze \
  --checkpoint /path/to/vae_z128_final.pt \
  --data results/data/dataset.npz \
  --results-dir results
```

### C. Classifiers & 10% Label Efficiency (Milestone 1.3 — Tables 1.3 & 1.4)
```bash
# Model selection on VAL (TEST untouched):
PYTHONPATH=src python -m classifiers.run_m1_classifiers \
  --config configs/m1_classifiers.json \
  --data results/data/dataset.npz \
  --vae-checkpoint /path/to/vae_z128_final.pt \
  --ckpt-dir /content/drive/MyDrive/CSE473_T12/checkpoints/m1_classifiers

# Add --eval-test ONLY once all VAL decisions are finalised!
```

### D. Reproduce Any Listed Checkpoint on VAL or TEST (Oral Assessment)
```bash
PYTHONPATH=src python -m eval.eval_checkpoint \
  --model-id vae_z128 \
  --checkpoint /path/to/vae_z128_final.pt \
  --split val \
  --data results/data/dataset.npz
```

### E. Generate Git Contribution Report & Weekly Commit Chart
```bash
PYTHONPATH=src python -m eval.git_contribution --repo . --output-dir results
```

---

## 3. Running Unit Tests

```bash
python -m unittest discover -s tests -v
```

---

## 4. Next: Milestone 2 Step-by-Step Roadmap

1. **M2.1 — Three Advanced Classifiers** (Residual CNN, Efficient CNN, Small ViT for 64×64) — `src/classifiers/m2_models.py`
2. **M2.2 — Five Optimisers Study** (SGD+Nesterov, RMSprop, Adam, AdamW, NAdam + from-scratch optimiser verification)
3. **M2.3 — Generation with the VAE Decoder** (prior + class-conditional sampling, 10k-sample FID/KID vs TRAIN, classifier agreement)
4. **M2.4 — VAE-GAN** (scratch discriminator, adversarial + reconstruction training, stability log, VAE vs VAE-GAN comparison)
5. **M2.5 — Generated Images as Training Data** (synthetic ratios `0, 0.25, 0.5, 1.0` at 10% and 100% labels)
