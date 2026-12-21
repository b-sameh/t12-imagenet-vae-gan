"""Unit tests for Team T12 dataset constants, stratified 10% subset determinism, and split index integrity."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from common.constants import CLASS_NAMES, LABEL_TO_WNID, NUM_CLASSES, T12_CLASSES, WNID_TO_LABEL  # noqa: E402
from common.data import build_or_load_10pct_subset, stratified_subset_indices  # noqa: E402


class TestTeamT12Dataset(unittest.TestCase):
    def test_ten_classes_match_assignment_card(self) -> None:
        self.assertEqual(len(T12_CLASSES), 10)
        self.assertEqual(len(CLASS_NAMES), NUM_CLASSES)
        self.assertEqual(WNID_TO_LABEL["n01667778"], 0)
        self.assertEqual(WNID_TO_LABEL["n07717556"], 9)
        self.assertEqual(LABEL_TO_WNID[2], "n02099267")
        self.assertEqual(LABEL_TO_WNID[3], "n02099429")

    def test_stratified_10pct_subset_is_deterministic_and_balanced(self) -> None:
        y = [c for c in range(10) for _ in range(100)]
        idx_a = stratified_subset_indices(y, fraction=0.10, seed=473)
        idx_b = stratified_subset_indices(y, fraction=0.10, seed=473)
        self.assertEqual(idx_a, idx_b)
        self.assertEqual(len(idx_a), 100)
        counts = Counter(y[i] for i in idx_a)
        for c in range(10):
            self.assertEqual(counts[c], 10)

    def test_build_or_load_10pct_persists_index_file(self) -> None:
        y = [c for c in range(10) for _ in range(50)]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            first = build_or_load_10pct_subset(y, out_dir=out_dir, fraction=0.10, seed=473)
            self.assertTrue((out_dir / "train_10pct_idx.json").is_file())
            # Calling again with a different seed must still load the saved index file!
            second = build_or_load_10pct_subset(y, out_dir=out_dir, fraction=0.10, seed=999)
            self.assertEqual(first, second)

    def test_existing_split_indices_are_disjoint(self) -> None:
        data_dir = REPO_ROOT / "results" / "data"
        train_json = data_dir / "train_idx.json"
        val_json = data_dir / "val_idx.json"
        if train_json.is_file() and val_json.is_file():
            tr = set(json.loads(train_json.read_text(encoding="utf-8")))
            va = set(json.loads(val_json.read_text(encoding="utf-8")))
            self.assertEqual(len(tr & va), 0)
            self.assertGreater(len(tr), len(va))


if __name__ == "__main__":
    unittest.main()
