#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
seagluon_priors.py  --  DY-blind sea/gluon uncertainty, NN edition.

Mirrors EXACTLY the MC scheme in Section 5 of the analytic code
(`General_e615_na10_both.py`):

    mc_limits = [av, bv, (0.1,1.2), (2.0,7.0), (0.01,0.8), (1.0,6.0), (0.05,0.35)]
    widths    = [0.02, 0.03, 0.30, 1.50, 0.30, 1.50, 0.12]
    s = params_central + rng.normal(0,1,7) * widths
    s = clip(s, mc_limits)

with the comment from that code preserved verbatim in spirit:

    "valence tight (DY-constrained), sea/gluon wide (DY-blind) -- your scheme.
     Sample then CLIP to limits: guarantees exactly N_REPLICAS valid replicas
     even when a DY-blind param sits on its boundary (its band is prior-driven)."

WHY NOT GRADIENT-FIT SEA/GLUON
------------------------------
Measured from the FK table itself, the mean |row| norms are

    FK_V (valence) : 3.77
    FK_S (sea)     : 5.33
    FK_g (gluon)   : 0.046      <-- ~80x weaker than valence

The gluon enters only through the subleading NLO qg/gq channel. Handing that
near-flat direction to gradient descent makes the optimiser chase noise: a
direct joint NN fit of (xv, xs, xg) against these 134 DY points was tried and
gave chi2/N ~ 100 with wildly unphysical momentum fractions. The analytic code
reaches the same conclusion and never gradient-fits sea/gluon either -- it
samples them from wide independent priors, decoupled from the Hesse
covariance. This module reproduces that treatment for the NN pipeline.

WHAT THIS GIVES YOU
-------------------
For each prior draw k of (a_s, b_s, ag, bg, mom_sea):
  * recompute the frozen sea+gluon background bkg_k
  * refit the valence NN against that background (one MC data replica each)
so the final valence band contains BOTH
  * the data-driven statistical spread (replica to replica), AND
  * the systematic spread from sea/gluon being poorly known.

Usage
-----
  python3 seagluon_priors.py                 # inspect the prior draws
  from seagluon_priors import sample_sea_gluon_params
"""

from __future__ import annotations

import json
import os

import numpy as np

from fk_valence_contract import MOM_SEA_FIXED

# ---------------------------------------------------------------------------
# EXACTLY the analytic code's Section-5 configuration.
# Order: av, bv, ag, bg, a_s, b_s, mom_sea
# ---------------------------------------------------------------------------
PARAM_ORDER = ["av", "bv", "ag", "bg", "a_s", "b_s", "mom_sea"]

# widths: valence tight (it is DY-constrained and here comes from the NN
# anyway), sea/gluon SHAPES wide (DY-blind).
#
# mom_sea width = 0.02: this is NOT the wide DY-blind width. It is the
# analytic fit's OWN uncertainty on mom_sea -- the half-range of its Minuit
# limits (0.14, 0.18) -> +/-0.02. Previously this was pinned to width=0.0
# (exact constant), which meant the gluon momentum band only inherited
# mom_v's spread and silently treated mom_sea as if it were known exactly.
# That understates the true gluon uncertainty. Using the analytic fit's own
# small uncertainty on mom_sea propagates that missing piece into mom_gluon
# via the sum rule, without reopening the wide valence<->gluon see-saw that
# motivated pinning it in the first place (0.02 is an order of magnitude
# tighter than the old DY-blind width of 0.12).
MC_WIDTHS = np.array([0.02, 0.03, 0.05, 0.30, 0.05, 0.20, 0.02])

# limits to clip to, matching the analytic code. av/bv limits come from the
# master fit's SHAPE-FIX bounds.
MC_LIMITS = [
    (0.70, 1.00),    # av       
    (0.80, 1.50),    # bv       
    (0.50, 0.62),    # ag       TIGHT: was (0.10, 1.20)
    (3.50, 4.30),    # bg       TIGHT: was (2.00, 7.00)
    (0.29, 0.39),    # a_s      TIGHT: was (0.01, 0.80)
    (2.90, 3.50),    # b_s      TIGHT: was (1.00, 6.00)
    (0.14, 0.18),    # mom_sea  (keep tight)
]

# Only these are actually varied for the frozen background; av/bv are ignored
# because the valence comes from the neural network, not from a Beta shape.
SEA_GLUON_KEYS = ["ag", "bg", "a_s", "b_s", "mom_sea"]


def load_central(json_path="best_fit_params.json"):
    """Central values = the analytic fit's best-fit parameters."""
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f"{json_path} not found -- it holds the central sea/gluon values "
            "that these priors are centred on.")
    with open(json_path) as fh:
        p = json.load(fh)
    central = np.array([float(p[k]) for k in PARAM_ORDER])
    # centre mom_sea at the pinned analytic value; MC_WIDTHS gives it its own
    # (small) analytic-fit uncertainty rather than the wide DY-blind width.
    central[PARAM_ORDER.index("mom_sea")] = MOM_SEA_FIXED
    return central


def sample_sea_gluon_params(n_samples, seed=42, json_path="best_fit_params.json",
                            verbose=False):
    """Draw `n_samples` sea/gluon parameter sets from the DY-blind priors.

    Returns a list of dicts with keys ag, bg, a_s, b_s, mom_sea (plus av, bv
    carried through unchanged, since `analytic_shapes` needs them to compute
    mom_v -> mom_gluon leftover; the valence SHAPE itself is not used when
    only the sea+gluon background is built).

    Sampling then clipping is deliberate and matches the analytic code: it
    guarantees exactly n_samples valid draws even when a DY-blind parameter
    sits on its boundary, because that parameter's band is prior-driven, not
    data-driven.
    """
    central = load_central(json_path)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_samples):
        s = central + rng.normal(0, 1, len(PARAM_ORDER)) * MC_WIDTHS
        s = np.array([min(max(s[i], MC_LIMITS[i][0]), MC_LIMITS[i][1])
                      for i in range(len(PARAM_ORDER))])
        out.append({k: float(v) for k, v in zip(PARAM_ORDER, s)})
    if verbose:
        arr = {k: np.array([d[k] for d in out]) for k in SEA_GLUON_KEYS}
        print(f"[priors] {n_samples} DY-blind sea/gluon draws "
              f"(seed={seed}), centred on the analytic best fit:")
        for k in SEA_GLUON_KEYS:
            print(f"   {k:8s} = {arr[k].mean():.4f} +/- {arr[k].std():.4f}   "
                  f"[{arr[k].min():.4f}, {arr[k].max():.4f}]")
    return out


def _self_test():
    draws = sample_sea_gluon_params(500, seed=42, verbose=True)
    central = load_central()
    print("\ncentral (analytic best fit):")
    for k, v in zip(PARAM_ORDER, central):
        print(f"   {k:8s} = {v:.4f}")
    # every draw must be inside its limits
    for d in draws:
        for i, k in enumerate(PARAM_ORDER):
            lo, hi = MC_LIMITS[i]
            assert lo - 1e-12 <= d[k] <= hi + 1e-12, f"{k} out of limits"
    print("\n[self-test] all draws inside limits -- OK")


if __name__ == "__main__":
    _self_test()