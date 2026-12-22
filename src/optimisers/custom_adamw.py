"""From-scratch AdamW optimiser (Loshchilov & Hutter, 2019) matching torch.optim.AdamW.

Update equations at step t (1-indexed) for parameter theta with gradient g:
  1. Decoupled weight decay:  theta <- theta * (1 - lr * weight_decay)
  2. First moment update:     m_t   <- beta1 * m_{t-1} + (1 - beta1) * g
  3. Second moment update:    v_t   <- beta2 * v_{t-1} + (1 - beta2) * g^2
  4. Bias corrections:        m_hat = m_t / (1 - beta1^t),   v_hat = v_t / (1 - beta2^t)
  5. Parameter update:        theta <- theta - lr * m_hat / (sqrt(v_hat) + eps)
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer


class CustomAdamW(Optimizer):
    """Pure-PyTorch from-scratch implementation of decoupled-weight-decay AdamW."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        if eps < 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("CustomAdamW does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                t = state["step"]

                # 1. Decoupled weight decay
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                # 2-3. Exponential moving averages of gradient & squared gradient
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                # 4-5. Bias correction and update
                bias_correction1 = 1.0 - beta1 ** t
                bias_correction2 = 1.0 - beta2 ** t
                step_size = lr / bias_correction1
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss
