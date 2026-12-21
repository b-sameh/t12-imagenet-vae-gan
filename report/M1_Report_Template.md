# CSE473 Milestone 1 Report — Team T12

> Complete every section below and export to PDF in `report/Team_T12_M1_Report.pdf` before tagging `m1-final`.

## 1. Summary (1 Page)
- Main numbers from Tables 1.1–1.4 and main finding (selected VAE `vae_z128`, latent overlap between retrievers, downstream classifier & 10% label-efficiency takeaways).

## 2. Data and Splits
- Team T12 ten ILSVRC-2012 classes (`0..9`), source used, preprocessing policy (RGB conversion of grayscale/CMYK, center-crop + bicubic resize to 64×64), split sizes (`11,388` TRAIN / `1,265` VAL / `500` official TEST), and index files (`train_idx`, `val_idx`, `test_idx`, `train_10pct_idx`).
- Include **Table 1.1** (`results/table_1_1.csv`) and **Figure: Example images of every class** (`results/figures/dataset_class_examples.png`).

## 3. Methods
- Convolutional VAE formulation: Gaussian likelihood ($\sigma^2 = 0.5$), summed pixel-channel reconstruction + summed latent KL scaling, reparameterisation trick, $\beta$-weighting, linear KL warm-up, active-unit definition ($\mathrm{Var}_{\mathrm{VAL}}(\mu_k) > 0.01$), VAL selection criterion.
- Latent space analysis (t-SNE/UMAP, single-axis active traversals, SLERP interpolations, 1-NN overlap).
- Classifiers: why posterior mean $\mu(x)$ is used instead of sampled $z$; linear probe, 1-hidden-layer MLP probe, fine-tuned VAE encoder, supervised baseline, pretrained ResNet-18 reference (224×224, compared on TEST only).

## 4. Network Architectures
- Block diagrams, input/output tensor shapes, parameter counts, and weight status (from scratch / frozen / fine-tuned / pretrained) for every network.

## 5. Protocol
- What was fitted on which split (normalisation, VAE, probes, classifiers strictly on TRAIN; every decision on VAL; one-shot final evaluation on TEST), seeds (`473`, and `473/474/475` for 10% label efficiency), hardware (Google Colab NVIDIA Tesla T4), and total training time per run.

## 6. Results
- **Table 1.2** (`results/table_1_2.csv`), **Training Curves** (`results/figures/vae_training_curves.png`), **VAL Reconstructions** (`results/figures/vae_recon_z128.png`) — starting from `results/predictions.md`.
- **Latent Projections, Traversals, Interpolations, and Overlap Examples** (`results/figures/latent_*.png`).
- **Table 1.3** (`results/table_1_3.csv`) and **TEST Confusion Matrix** (`results/figures/m1_best_classifier_confusion_matrix.png`) with most confused pair discussed.
- **Table 1.4** (`results/table_1_4.csv`) — starting from `results/predictions.md`.

## 7. Discussion
- What worked, what did not, and why; quality vs. compute cost; limitations (e.g., L2 blurriness motivating Milestone 2 VAE-GAN).

## 8. Contribution Report
- Table (`results/contribution_report.md`) and chart (`results/figures/weekly_commits_per_member.png`) generated via `PYTHONPATH=src python -m eval.git_contribution --repo . --output-dir results`, plus a short statement of each member's work.

## 9. AI-Tool Disclosure
- List every AI tool used and what it was used for.
