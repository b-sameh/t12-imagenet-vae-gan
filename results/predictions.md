# Pre-Study Predictions — Team T12

> **Protocol rule (Project Brief, p. 7):** Before running each main study (VAE settings, label efficiency, three advanced classifiers, optimiser study, VAE vs. VAE-GAN, and generated images as training data), commit what you expect and why, with the name of the member who wrote it. A wrong prediction is completely fine and is discussed in the report.

---

## Study 1 (Milestone 1): VAE Controlled Settings Study (6 Runs)

- **Author:** Bola (Member B — VAE Lead)
- **Date written (before running the 6-run study):** 2026-11-26

### Predictions and Reasoning
1. **Latent size (`z32` vs `default` `z64` vs `z128`):**
   - `z32` will have higher VAL reconstruction error than `default` (`z64`) because 32 numbers are a tight bottleneck for 64×64 colour ImageNet scenes with diverse backgrounds (animals, chain saws, harvesters), though almost all 32 units should stay active.
   - `z128` will achieve slightly lower reconstruction error than `z64`, but many of the extra 64 dimensions will collapse to the prior ($\mathrm{Var}_{\text{VAL}}(\mu_k) \le 0.01$), so its active-unit fraction will drop and its total VAL negative ELBO ($\beta = 1$) will likely be similar to or slightly worse than `z64`.
2. **KL weight (`beta0.25` vs `default` `beta=1.0` vs `beta4`):**
   - `beta0.25` relaxes the prior penalty, so the encoder will pack more image detail into $\mu(x)$ with tiny posterior variance: it should give the **lowest VAL reconstruction error** and high active units, at the cost of a much larger KL divergence (making its true $\beta=1$ negative ELBO worse than `default` and making prior samples less smooth).
   - `beta4` ($\beta$-VAE with strong regularisation) will aggressively push $q(z|x)$ toward $\mathcal{N}(0, I)$, causing **partial posterior collapse** (significantly fewer active units), tiny VAL KL, and noticeably blurrier reconstructions that lose fine texture (e.g., curly vs flat retriever fur).
3. **KL warm-up (`warmup_off` vs `default` 10-epoch linear warm-up):**
   - Without KL warm-up (`warmup_off`), applying the full $\beta = 1$ penalty from step 1 lets the optimiser cheaply reduce the loss early on by driving $\mu_k(x) \to 0$ and $\log\sigma_k^2(x) \to 0$ before the decoder learns useful filters. Therefore `warmup_off` should end up with **fewer active units** and slightly worse VAL negative ELBO than `default`.
4. **Expected winner under our VAL selection criterion:**
   - Because our criterion selects the lowest VAL negative ELBO evaluated at $\beta = 1$ among non-collapsed models ($\ge 16$ active units), I expect **`default` (`z=64, β=1.0, warm-up on`)** (or closely **`z128`**) to win, because $\beta = 1$ directly optimises the exact evaluation objective while KL warm-up protects active units from early collapse.

---

## Study 2 (Milestone 1): Label Efficiency (10% vs 100% of TRAIN Labels)

- **Author:** *(Fill in member name before running)*
- **Date written:** *(YYYY-MM-DD)*

### Predictions and Reasoning
- At **100% of TRAIN labels (~11,388 images)**, the end-to-end **fine-tuned VAE encoder** and the **supervised baseline** (same encoder architecture trained from scratch) should both substantially outperform the frozen **linear probe**, because pixel-reconstruction features prioritise background colour/brightness rather than fine-grained discriminative cues (e.g., flat-coated vs. curly-coated retriever).
- At **10% of TRAIN labels (~1,139 images)**, the **fine-tuned VAE encoder** should beat the **from-scratch supervised baseline** (larger margin than at 100%), because unsupervised pretraining on all 11,388 TRAIN images provides useful edge/colour/shape filters that reduce overfitting when labels are scarce. The **linear probe** should suffer the smallest relative drop from 100% to 10% due to its tiny parameter count (`128 × 10 + 10 = 1,290`), though its absolute ceiling remains lower.

---

## Milestone 2 Pre-Study Predictions *(To Be Committed Before Each M2 Study)*

### Study 3 (Milestone 2): Three Advanced Classifiers (Residual CNN vs Efficient CNN vs ViT)
- **Author:** *(TBD before running M2.1)*
- **Prediction:** *(Commit before running M2.1)*

### Study 4 (Milestone 2): Five Optimisers Study (SGD+Nesterov, RMSprop, Adam, AdamW, NAdam)
- **Author:** *(TBD before running M2.2)*
- **Prediction:** *(Commit before running M2.2)*

### Study 5 (Milestone 2): VAE vs. VAE-GAN Generation & Representation
- **Author:** *(TBD before running M2.4)*
- **Prediction:** *(Commit before running M2.4)*

### Study 6 (Milestone 2): Generated Images as Training Data (Ratios 0, 0.25, 0.5, 1.0)
- **Author:** *(TBD before running M2.5)*
- **Prediction:** *(Commit before running M2.5)*
