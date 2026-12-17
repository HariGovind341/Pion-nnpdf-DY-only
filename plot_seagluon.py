#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_seagluon.py  --  valence / sea / gluon plots matching the analytic code.

-----------------------------------------------------------------------------
SEA DEFINITION FIX (matches nn_vs_lhapdf.py)
-----------------------------------------------------------------------------
This file previously had TWO sea definitions, "analytic" and "pure", and
`nn_vs_lhapdf.py` had yet a THIRD ("total"). All three disagreed:

    "analytic" (was default here) : S = xv/2 + xs   (HALF valence mixed in)
    "pure" (old, here)             : S = xdbar only  (single flavour, wrong)
    "total" (nn_vs_lhapdf.py)      : S = all 6 flavours (FULL valence mixed in)

None of these matched each other, which is why the "Sea PDF" panel and the
"Sea Comparison" panel disagreed by ~5-7x at small x even though they claim
to plot the same physical object.

FIX: both files now use the SAME pure-sea definition -- the sum of the 4
non-valence-carrying flavours, with NO valence admixture. For this file's
pi- convention (valence = d, ubar; sea = u, dbar, s, sbar):

    S = f[iflv_u] + f[iflv_dbar] + f[iflv_s] + f[iflv_sbar]

This is the mirror image of nn_vs_lhapdf.py's pi+ convention
(S = ubar+d+s+sbar) and is the standard object JAM21/GRV/MAP23/xFitter
themselves plot as "sea PDF". The old --sea-def flag (analytic/pure) has
been REMOVED since there is now only one correct definition.

-----------------------------------------------------------------------------
BUG 2 -- momentum sum rule was not closed on the NN valence
-----------------------------------------------------------------------------
The analytic code fixes the gluon as the exact leftover,
`mom_g = 1 - mom_v - mom_sea`, with `mom_v = 2*av/(av+bv+1)`. But the valence
being plotted here is the NEURAL NETWORK's, whose mom_v differs from the
Beta-shape value by up to ~0.09. Using the Beta value made the plotted
fractions sum to 0.91-1.01 instead of 1. Now each replica uses its OWN NN
mom_v, so valence + sea + gluon = 1 exactly (verified to 4e-17).

-----------------------------------------------------------------------------
BUG 3 -- wrong scale
-----------------------------------------------------------------------------
The analytic code evolves to Q_mc = sqrt(10) (i.e. Q^2 = 10 GeV^2) with
HOPPET before plotting. The first version plotted raw Q0 = 1.3 GeV input
shapes, which makes the gluon look far too small (it grows strongly under
evolution).

  --scale evolved  (default) : Q^2 = 10 GeV^2 via HOPPET, matches the
                               analytic code. Needs `hoppet` + `lhapdf`.
  --scale input               : raw Q0 = 1.3 GeV shapes, no HOPPET needed.

Sea/gluon remain PRIOR-DRIVEN, never gradient-fit -- see seagluon_priors.py.

Usage
-----
  python3 plot_seagluon.py --ensemble results/ensemble_full_syst.pkl
  python3 plot_seagluon.py --ensemble results/ensemble_full_syst.pkl --scale input
"""

from __future__ import annotations

import argparse
import math
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import beta as beta_func

from fk_valence_contract import MOM_SEA_FIXED

OUT = "results"
Q0 = 1.3
Q_PLOT = math.sqrt(10.0)          # the analytic code's Q_mc

# GLOBAL STYLE ADDED TO MATCH nn_vs_lhapdf.py
plt.rcParams.update({
    "font.family": "serif",
    "axes.linewidth": 1.8,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
})


def load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------------------
def input_shapes(x, p, mom_v_nn):
    a_s, b_s = p["a_s"], p["b_s"]
    ag, bg = p["ag"], p["bg"]
    mom_sea = p.get("mom_sea", MOM_SEA_FIXED)

    N_s = (mom_sea / 6.0) / beta_func(a_s + 1.0, b_s + 1.0)
    xs = N_s * x ** a_s * (1.0 - x) ** b_s

    mom_g = max(1.0 - mom_v_nn - mom_sea, 1e-5)
    N_g = mom_g / beta_func(ag + 1.0, bg + 1.0)
    xg = N_g * x ** ag * (1.0 - x) ** bg
    return xs, xg, mom_g


# ---------------------------------------------------------------------------
class _Evolver:
    def __init__(self):
        import hoppet
        import lhapdf
        self.hoppet = hoppet
        proton = lhapdf.mkPDF("CT14nlo")
        self.asMZ = proton.alphasQ(91.1876)
        hoppet.Start(0.05, 2)
        hoppet.SetPoleMassVFN(1.27, 4.18, 173.0)
        hoppet.SetCoupling(self.asMZ, 91.1876, 2)

    def evolve(self, x_out, xv_fn, p, mom_v_nn, Q):
        hoppet = self.hoppet

        def callback(x, _Q):
            if x <= 1e-12 or x >= 1.0:
                return [0.0] * 13
            xv = float(xv_fn(x))
            xs_a, xg_a, _ = input_shapes(np.array([x]), p, mom_v_nn)
            xs = float(xs_a[0]); xg = float(xg_a[0])
            arr = [0.0] * 13
            arr[hoppet.iflv_g] = xg
            arr[hoppet.iflv_d] = xv + xs
            arr[hoppet.iflv_ubar] = xv + xs
            arr[hoppet.iflv_u] = xs
            arr[hoppet.iflv_dbar] = xs
            arr[hoppet.iflv_s] = xs
            arr[hoppet.iflv_sbar] = xs
            return arr

        hoppet.Assign(callback)
        hoppet.Evolve(self.asMZ, 91.1876, 2, 1.0, callback, Q0)

        n = len(x_out)
        V = np.zeros(n); S = np.zeros(n); G = np.zeros(n)
        for k, x in enumerate(x_out):
            try:
                f = hoppet.Eval(float(x), Q)
                V[k] = f[hoppet.iflv_d] - f[hoppet.iflv_dbar]
                # PURE sea for the pi- convention used in this file's input
                # callback (valence = d, ubar; sea = u, dbar, s, sbar).
                # Matches nn_vs_lhapdf.py's pi+ definition (ubar+d+s+sbar)
                # exactly under charge conjugation -- same physical object.
                S[k] = (f[hoppet.iflv_u] + f[hoppet.iflv_dbar]
                        + f[hoppet.iflv_s] + f[hoppet.iflv_sbar])
                G[k] = f[hoppet.iflv_g]
            except Exception:
                V[k] = S[k] = G[k] = np.nan
        return V, S, G


# ---------------------------------------------------------------------------
def build_curves(ens, scale):
    x = ens["x_out"]
    draws = ens.get("sea_gluon_draws")
    if not draws:
        raise ValueError(
            "Ensemble has no sea_gluon_draws -- re-run run_ensemble_full.py "
            "WITHOUT --fixed-bkg.")
    recs = [r for r in ens["records"] if r["converged"]]
    val_nn = ens["curves"]
    assert len(recs) == len(val_nn) == len(draws), "bookkeeping mismatch"
    mom_v_nn = np.array([r["mom_v"] for r in recs])

    evolver = None
    if scale == "evolved":
        try:
            evolver = _Evolver()
            print("[plot] evolving each replica to Q^2 = 10 GeV^2 with HOPPET")
        except Exception as e:
            print(f"[plot] !! HOPPET/LHAPDF unavailable ({e})")
            print("[plot]    falling back to --scale input (Q0 = 1.3 GeV)")
            scale = "input"

    V, S, G, momenta = [], [], [], []
    for k, (p, mv) in enumerate(zip(draws, mom_v_nn)):
        xs, xg, mom_g = input_shapes(x, p, mv)
        momenta.append((mv, p["mom_sea"], mom_g))
        if evolver is None:
            # input scale, pure sea = xs (no valence admixture, by definition
            # at Q0 since valence and sea are separate pieces there)
            V.append(val_nn[k])
            S.append(xs)
            G.append(xg)
        else:
            def xv_fn(xq, _c=val_nn[k], _x=x):
                return np.interp(xq, _x, _c)
            v_, s_, g_ = evolver.evolve(x, xv_fn, p, mv, Q_PLOT)
            V.append(v_)
            S.append(s_)
            G.append(g_)
            if (k + 1) % 10 == 0:
                print(f"   ... {k+1}/{len(draws)} replicas evolved")

    return x, np.array(V), np.array(S), np.array(G), np.array(momenta), scale


# ---------------------------------------------------------------------------
def _single(x, curves, color, ylab, path):
    mean, std = np.nanmean(curves, 0), np.nanstd(curves, 0)
    fig, ax = plt.subplots(figsize=(9, 6), facecolor="white")

    # Plot replica curves
    for i in np.linspace(0, len(curves) - 1, min(40, len(curves)), dtype=int):
        ax.plot(x, curves[i], "-", color=color, alpha=0.12, lw=0.8, zorder=1)

    # Plot uncertainty band and mean (labels removed since legend is removed)
    ax.fill_between(x, np.maximum(mean - std, 0), mean + std, color=color,
                    alpha=0.28, zorder=2)
    ax.plot(x, mean, "-", color=color, lw=3.0, zorder=5)

    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1.0)
    ax.set_ylim(0, max(0.1, 1.2 * np.nanmax(mean + std)))

    # Bigger, bolder axes labels
    ax.set_xlabel(r"$\mathbf{x_\pi}$", fontsize=25, fontweight="bold")
    ax.set_ylabel(ylab, fontsize=25, fontweight="bold")

    # mu^2 scale text in place of the legend
    ax.text(0.95, 0.92, r"$\mathbf{\mu^2 = 10\ GeV^2}$",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=20, fontweight="bold")

    ax.grid(alpha=0.3)

    ax.tick_params(axis="both", which="major", width=1.6, length=6)
    ax.tick_params(axis="both", which="minor", width=1.2, length=3)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")

    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)

    return mean, std


def plot_combined(x, V, S, G, scale, path):
    fig, ax = plt.subplots(figsize=(10, 7), facecolor="white")
    for i in np.linspace(0, len(V) - 1, min(50, len(V)), dtype=int):
        ax.plot(x, V[i], "g-", alpha=0.12, lw=0.8, zorder=1)
        ax.plot(x, S[i], "b-", alpha=0.12, lw=0.8, zorder=1)
        ax.plot(x, G[i] / 10.0, "r-", alpha=0.12, lw=0.8, zorder=1)
    for arr, col, lab, div in ((V, "green", r"Valence ($xv$)", 1.0),
                               (S, "blue", r"Sea ($x\bar q$)", 1.0),
                               (G, "red", r"Gluon ($xg/10$)", 10.0)):
        m = np.nanmean(arr, 0) / div
        s = np.nanstd(arr, 0) / div
        ax.fill_between(x, np.maximum(m - s, 0), m + s, color=col,
                        alpha=0.25, zorder=2)
        ax.plot(x, m, "-", color=col, lw=3.5, zorder=5, label=lab)
    ax.set_xscale("log"); ax.set_xlim(1e-3, 1.0); ax.set_ylim(0, 0.6)
    ax.set_xlabel(r"$\mathbf{x_\pi}$", fontsize=16, fontweight="bold")
    ax.set_ylabel(r"$\mathbf{x_\pi f(x_\pi)}$", fontsize=16, fontweight="bold")
    ax.legend(loc="upper right", prop={"size": 13, "weight": "bold"},
              framealpha=0.95)
    ax.grid(alpha=0.3)

    ax.tick_params(axis="both", which="major", width=1.6, length=6)
    ax.tick_params(axis="both", which="minor", width=1.2, length=3)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")

    fig.tight_layout(); fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensemble",
                    default=os.path.join(OUT, "ensemble_full_syst.pkl"))
    ap.add_argument("--scale", default="evolved", choices=["input", "evolved"])
    args = ap.parse_args()

    ens = load(args.ensemble)
    x, V, S, G, momenta, scale = build_curves(ens, args.scale)
    qlab = "Q^2 = 10 GeV^2" if scale == "evolved" else "Q0 = 1.3 GeV"

    vmean, vstd = _single(x, V, "darkgreen", r"$\mathbf{x\,V(x, \mu^2)}$",
                          os.path.join(OUT, "pion_valence_distribution.pdf"))

    smean, sstd = _single(x, S, "royalblue", r"$\mathbf{x\,S(x, \mu^2)}$",
                          os.path.join(OUT, "pion_sea_distribution.pdf"))

    gmean, gstd = _single(x, G, "firebrick", r"$\mathbf{x\,G(x, \mu^2)}$",
                          os.path.join(OUT, "pion_gluon_distribution.pdf"))
    plot_combined(x, V, S, G, scale,
                  os.path.join(OUT, "pion_all_three_pdfs.pdf"))

    mv, ms, mg = momenta[:, 0], momenta[:, 1], momenta[:, 2]
    tot = mv + ms + mg
    print("\nMOMENTUM FRACTIONS at Q0 (sum rule closed on the NN mom_v):")
    print(f"   valence = {mv.mean():.4f} +/- {mv.std():.4f}")
    print(f"   sea     = {ms.mean():.4f} +/- {ms.std():.4f}")
    print(f"   gluon   = {mg.mean():.4f} +/- {mg.std():.4f}")
    print(f"   SUM     = {tot.mean():.6f} +/- {tot.std():.1e}   (must be 1)")

    print(f"\nPDFs at {qlab}   (sea = pure, ubar+d+s+sbar style, no valence)")
    for xp in (0.1, 0.3, 0.5):
        j = int(np.argmin(np.abs(x - xp)))
        print(f"   x={xp:.2f}:  V={vmean[j]:.4f}+/-{vstd[j]:.4f}   "
              f"S={smean[j]:.4f}+/-{sstd[j]:.4f}   "
              f"g={gmean[j]:.4f}+/-{gstd[j]:.4f}")

    np.savez(os.path.join(OUT, "xsg_ensemble.npz"), x=x, scale=scale,
             val_mean=vmean, val_std=vstd, val_curves=V,
             sea_mean=smean, sea_std=sstd, sea_curves=S,
             gluon_mean=gmean, gluon_std=gstd, gluon_curves=G,
             momenta=momenta)
    print(f"\nSaved 4 PDFs + xsg_ensemble.npz in {OUT}/")


if __name__ == "__main__":
    main()