"""Unit tests for Milestone 1 protocol rules, metrics, configs, and verified run records."""
from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from common.metrics import compute_classification_metrics  # noqa: E402


class TestProtocolAndMetrics(unittest.TestCase):
    def test_classification_metrics_perfect_and_imperfect(self) -> None:
        y_true = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        m = compute_classification_metrics(y_true, y_true, num_classes=10)
        self.assertAlmostEqual(float(m["top1_acc"]), 1.0, places=6)
        self.assertAlmostEqual(float(m["macro_f1"]), 1.0, places=6)

        y_pred = [0, 1, 3, 2, 4, 5, 6, 7, 8, 9]  # swap classes 2 and 3
        m2 = compute_classification_metrics(y_true, y_pred, num_classes=10)
        self.assertAlmostEqual(float(m2["top1_acc"]), 0.8, places=6)
        self.assertAlmostEqual(float(m2["macro_f1"]), 0.8, places=6)

    def test_vae_study_config_has_exactly_six_controlled_runs(self) -> None:
        cfg = json.loads((REPO_ROOT / "configs" / "vae_study.json").read_text(encoding="utf-8"))
        self.assertEqual(len(cfg["runs"]), 6)
        betas = {r.get("beta", cfg["defaults"]["beta"]) for r in cfg["runs"]}
        self.assertIn(1.0, betas)
        self.assertEqual(len(betas), 3)
        latents = {r.get("latent_dim", cfg["defaults"]["latent_dim"]) for r in cfg["runs"]}
        self.assertEqual(len(latents), 3)

    def test_m1_classifiers_config_obeys_8_trial_limit(self) -> None:
        cfg = json.loads((REPO_ROOT / "configs" / "m1_classifiers.json").read_text(encoding="utf-8"))
        max_trials = int(cfg["protocol"]["max_trials_per_model"])
        self.assertLessEqual(max_trials, 8)
        for name, spec in cfg["models"].items():
            self.assertLessEqual(len(spec["trials"]), max_trials, f"{name} exceeds 8 trials")
        self.assertEqual(len(cfg["protocol"]["label_efficiency_seeds"]), 3)

    def test_verified_m1_vae_run_records_and_checkpoints_exist(self) -> None:
        runs_dir = REPO_ROOT / "results" / "runs"
        expected_runs = ["vae_default", "vae_z32", "vae_z128", "vae_beta0.25", "vae_beta4", "vae_warmup_off"]
        for rid in expected_runs:
            p = runs_dir / f"{rid}.json"
            self.assertTrue(p.is_file(), f"Missing run record: {p}")
            rec = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(rec["status"], "completed")
            for k in ("val_recon", "val_kl", "val_neg_elbo", "active_units"):
                self.assertIn(k, rec["final_metrics"])

        with (REPO_ROOT / "results" / "checkpoints.csv").open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertGreaterEqual(len(rows), 6)
        chosen = [r for r in rows if r.get("chosen") == "YES"]
        self.assertTrue(any(r["model_id"] == "vae_z128" for r in chosen))


if __name__ == "__main__":
    unittest.main()
