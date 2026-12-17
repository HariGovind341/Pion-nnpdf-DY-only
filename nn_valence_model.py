#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nn_valence_model.py  --  NNPDF-style Pion Valence Neural Network.

Parameterisation at Q0:
    x * v(x, Q0) = A_v * x^(1 - alpha_v) * (1 - x)^(beta_v) * NN(x)

1. Frozen Preprocessing Exponents (alpha_v, beta_v):
   - Non-trainable (requires_grad=False).
   - Anchored to the true Drell-Yan-only best-fit baseline:
       av = 0.85 -> alpha_v = 1 - av = 0.15,  beta_v = bv = 0.92
     which gives <x>_v(Q0) = 2*av/(av+bv+1) = 0.592 and an evolved peak at
     mu^2 = 10 GeV^2 of ~0.38 (matching JAM/MAP23 DY benchmarks).
2. Analytical Sum-Rule Normalisation (A_v = 1 / I_v):
   - Computed dynamically at every forward pass via Gauss-Legendre quadrature:
         I_v = integral_0^1 x^(-alpha_v) (1 - x)^(beta_v) NN(x) dx
         A_v = 1.0 / I_v
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

# True Drell-Yan-only best-fit baseline exponents (av = 0.85 -> alpha_v = 0.15, bv = 0.92)
ALPHA_V_DEFAULT = 0.15
BETA_V_DEFAULT = 0.92

# NNPDF-style uniform sampling ranges centered on the DY-only best fit
ALPHA_V_RANGE = (0.12, 0.18)
BETA_V_RANGE = (0.50, 1.50)


class PionValenceNN(nn.Module):
    """NNPDF-style neural parametrisation of the pion valence PDF at Q0."""

    def __init__(
        self,
        hidden: tuple = (16, 16),
        alpha_v: float = ALPHA_V_DEFAULT,
        beta_v: float = BETA_V_DEFAULT,
        activation: str = "tanh",
        n_quad: int = 128,
        dtype: torch.dtype = torch.float64,
        seed: int | None = None,
    ):
        super().__init__()
        self.dtype = dtype

        # 1. Freeze preprocessing exponents (requires_grad=False)
        self.register_buffer(
            "_alpha_v", torch.tensor(float(alpha_v), dtype=dtype)
        )
        self.register_buffer(
            "_beta_v", torch.tensor(float(beta_v), dtype=dtype)
        )

        if seed is not None:
            torch.manual_seed(int(seed))

        # 2. Smooth feed-forward neural network NN(x) > 0
        act = {"tanh": nn.Tanh, "sigmoid": nn.Sigmoid}[activation]
        layers, n_in = [], 2  # smooth symmetric inputs: [x, 1 - x]
        for h in hidden:
            layers += [nn.Linear(n_in, h), act()]
            n_in = h
        layers += [nn.Linear(n_in, 1)]
        self.net = nn.Sequential(*layers).to(dtype)

        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=0.2)
                nn.init.zeros_(m.bias)
        self.net[-1].bias.data.fill_(1.0)

        # 3. Fixed Gauss-Legendre quadrature grid for analytical A_v = 1 / I_v
        u, w = np.polynomial.legendre.leggauss(n_quad)
        u = 0.5 * (u + 1.0)
        w = 0.5 * w
        p = 1.0 / (1.0 - float(alpha_v))
        x_q = np.clip(u ** p, 1e-30, 1.0 - 1e-12)
        quad_prefactor = p * w * ((1.0 - x_q) ** float(beta_v))

        self.register_buffer("x_quad", torch.as_tensor(x_q, dtype=dtype))
        self.register_buffer("quad_prefactor", torch.as_tensor(quad_prefactor, dtype=dtype))

        # Independent 256-node verification grid for quark_number() diagnostic
        u_c, w_c = np.polynomial.legendre.leggauss(256)
        u_c = 0.5 * (u_c + 1.0)
        w_c = 0.5 * w_c
        x_c = np.clip(u_c ** p, 1e-30, 1.0 - 1e-12)
        self.register_buffer("u_check", torch.as_tensor(u_c, dtype=dtype))
        self.register_buffer("x_check", torch.as_tensor(x_c, dtype=dtype))
        self.register_buffer("w_check", torch.as_tensor(p * w_c, dtype=dtype))

    @property
    def alpha_v(self) -> float:
        return float(self._alpha_v.item())

    @property
    def beta_v(self) -> float:
        return float(self._beta_v.item())

    def preproc_values(self) -> tuple[float, float]:
        return self.alpha_v, self.beta_v

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        """Smooth, kink-free input features on [0, 1] (no log divergence, no clamp kink)."""
        return torch.stack([x, 1.0 - x], dim=-1)

    def _nn_positive(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.softplus(
            self.net(self._features(x)).squeeze(-1)
        )

    def _integrals(self) -> tuple[torch.Tensor, torch.Tensor]:
        nn_q = self._nn_positive(self.x_quad)
        I_v = torch.sum(self.quad_prefactor * nn_q)
        I_1 = torch.sum(self.quad_prefactor * self.x_quad * nn_q)
        return I_v, I_1

    def normalisation(self) -> torch.Tensor:
        """Analytical sum-rule normalisation A_v = 1 / I_v."""
        I_v, _ = self._integrals()
        return 1.0 / torch.clamp(I_v, min=1e-12)

    def raw_shape(self, x: torch.Tensor) -> torch.Tensor:
        x_safe = torch.clamp(x, 1e-30, 1.0 - 1e-12)
        return (
            x_safe ** (1.0 - self._alpha_v)
            * (1.0 - x_safe) ** self._beta_v
            * self._nn_positive(x_safe)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x * v(x) = A_v * x^(1 - alpha_v) * (1 - x)^(beta_v) * NN(x)."""
        A_v = self.normalisation()
        return A_v * self.raw_shape(x)

    def quark_number(self) -> torch.Tensor:
        xv_chk = self.forward(self.x_check)
        return torch.sum(self.w_check * (xv_chk / self.u_check))

    def momentum(self) -> torch.Tensor:
        I_v, I_1 = self._integrals()
        A_v = 1.0 / torch.clamp(I_v, min=1e-12)
        return 2.0 * A_v * I_1

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


ValenceNN = PionValenceNN


def sample_preprocessing(rng, alpha_range=ALPHA_V_RANGE, beta_range=BETA_V_RANGE):
    return (
        float(rng.uniform(alpha_range[0], alpha_range[1])),
        float(rng.uniform(beta_range[0], beta_range[1])),
    )


def positivity_grid(n_low=40, n_mid=40, n_high=40, dtype=torch.float64):
    lo = np.logspace(-4, np.log10(0.03), n_low)
    mid = np.linspace(0.03, 0.75, n_mid)
    hi = np.linspace(0.75, 0.999, n_high)
    x = np.unique(np.concatenate([lo, mid, hi]))
    return torch.as_tensor(x, dtype=dtype)


def _self_test():
    for alpha in (0.12, ALPHA_V_DEFAULT, 0.18):
        m = PionValenceNN(alpha_v=alpha, beta_v=BETA_V_DEFAULT, seed=0)
        assert not m._alpha_v.requires_grad and not m._beta_v.requires_grad
        A_v = m.normalisation().item()
        qn = m.quark_number().item()
        print(f"  alpha_v={alpha:.4f}, beta_v={m.beta_v:.4f} (FROZEN) | "
              f"A_v={A_v:.4f} | quark_number={qn:.10f} | "
              f"mom_v={m.momentum().item():.4f}")
        assert abs(qn - 1.0) < 1e-6
    print("[self-test] OK")


if __name__ == "__main__":
    _self_test()
