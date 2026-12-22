"""Verify that our from-scratch CustomAdamW matches torch.optim.AdamW on a small problem."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    import torch
    import torch.nn as nn
    from optimisers.custom_adamw import CustomAdamW
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch is required to test CustomAdamW")
class TestCustomAdamW(unittest.TestCase):
    def test_matches_torch_adamw_exact(self) -> None:
        torch.manual_seed(473)
        x = torch.randn(32, 16)
        y = torch.randn(32, 4)

        m_ref = nn.Sequential(nn.Linear(16, 12), nn.ReLU(), nn.Linear(12, 4))
        m_custom = nn.Sequential(nn.Linear(16, 12), nn.ReLU(), nn.Linear(12, 4))
        m_custom.load_state_dict(m_ref.state_dict())

        opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
        opt_custom = CustomAdamW(m_custom.parameters(), lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)

        for _ in range(25):
            opt_ref.zero_grad()
            loss_ref = ((m_ref(x) - y) ** 2).mean()
            loss_ref.backward()
            opt_ref.step()

            opt_custom.zero_grad()
            loss_custom = ((m_custom(x) - y) ** 2).mean()
            loss_custom.backward()
            opt_custom.step()

        for p_ref, p_cus in zip(m_ref.parameters(), m_custom.parameters()):
            max_diff = float((p_ref - p_cus).abs().max().item())
            self.assertLess(max_diff, 1e-6, f"CustomAdamW diverged from torch.optim.AdamW by {max_diff}")


if __name__ == "__main__":
    unittest.main()
