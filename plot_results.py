#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_results.py  --  Section 7 diagnostics.

Produces:
  pion_valence_nn.pdf        central xv +/- 1sigma band, log-x, with a
                             spaghetti overlay of individual replicas and the
                             analytic reference for comparison
  chi2_distribution.pdf      per-replica chi2/N_dat histogram + mom_v spread
  closure_levels.pdf         Level 0/1 fitted vs known truth, Level 2 band and
                             pointwise coverage vs the nominal 68%
  summary_table.txt          trained / discarded counts and headline numbers

Usage:  python3 plot_results.py [--ensemble results/ensemble_real.pkl]
                               [--closure results/closure.pkl]
                               [--compare results/ensemble_floor05.pkl]
"""

from __future__ import annotations

import argparse
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fk_valence_contract import analytic_shapes

OUT = "results"


def load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ----------------------------------------------------------------------------
def plot_valence(ens, path):
    x = ens["x_out"]
    curves = ens["curves"]
    mean, std = curves.mean(0), curves.std(0)

    xa, _, _ = analytic_shapes(x, ens["frozen_params"])

    fig, ax = plt.subplots(figsize=(9, 6.5), facecolor="white")
    n_thr = min(40, len(curves))
    for i in np.linspace(0, len(curves) - 1, n_thr, dtype=int):
        ax.plot(x, curves[i], "-", color="green", alpha=0.13, lw=0.8, zorder=1)
    ax.fill_between(x, np.maximum(mean - std, 0), mean + std,
                    color="green", alpha=0.28, zorder=2,
                    label=r"NN ensemble $\pm 1\sigma$")
    ax.plot(x, mean, "-", color="darkgreen", lw=3.2, zorder=5,
            label=f"NN mean ({len(curves)} replicas)")
    ax.plot(x, xa, "--", color="black", lw=2.0, zorder=4,
            label=r"analytic fit $x^{a_v}(1-x)^{b_v}$")

    # shade the region the FK kernel cannot see
    ax.axvspan(1e-3, 0.2, color="grey", alpha=0.13, zorder=0)
    ax.text(0.0035, 0.03, "no FK support\n(extrapolation)", fontsize=9,
            color="0.35")

    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1.0)
    ax.set_ylim(0, max(0.6, 1.15 * (mean + std).max()))
    ax.set_xlabel(r"$x_\pi$", fontsize=15, fontweight="bold")
    ax.set_ylabel(r"$x\,v_\pi(x, Q_0)$", fontsize=15, fontweight="bold")
    ax.set_title(rf"Pion valence PDF at $Q_0 = 1.3$ GeV -- NN fit, "
                 rf"option ({ens['norm_option']}) $\chi^2$", fontsize=13,
                 fontweight="bold")
    ax.legend(loc="upper left", fontsize=11, framealpha=0.95)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return mean, std


def plot_chi2(ens, path, compare=None):
    ok = [r for r in ens["records"] if r["converged"]]
    c2 = np.array([r["chi2_per_point"] for r in ok])
    mv = np.array([r["mom_v"] for r in ok])
    nn = np.array([r["norm_nuis"] for r in ok])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), facecolor="white")
    ax = axes[0]
    ax.hist(c2, bins=25, color="steelblue", alpha=0.8, edgecolor="k", lw=0.4,
            label=f"floor 0: {c2.mean():.2f}±{c2.std():.2f}")
    if compare is not None:
        okc = [r for r in compare["records"] if r["converged"]]
        cc = np.array([r["chi2_per_point"] for r in okc])
        ax.hist(cc, bins=25, color="orange", alpha=0.55, edgecolor="k", lw=0.4,
                label=f"5% floor: {cc.mean():.2f}±{cc.std():.2f}")
    ax.axvline(1.0, color="k", ls="--", lw=1.5)
    ax.set_xlabel(r"$\chi^2 / N_{\rm dat}$", fontsize=12)
    ax.set_ylabel("replicas", fontsize=12)
    ax.set_title("per-replica fit quality", fontsize=12)
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.hist(mv, bins=25, color="seagreen", alpha=0.85, edgecolor="k", lw=0.4)
    p = ens["frozen_params"]
    ax.axvline(2 * p["av"] / (p["av"] + p["bv"] + 1.0), color="k", ls="--",
               lw=1.8, label="analytic fit")
    ax.set_xlabel(r"$\langle x\rangle_v = 2\int x v\,dx$", fontsize=12)
    ax.set_title(rf"$mom_v$ = {mv.mean():.3f} $\pm$ {mv.std():.3f}", fontsize=12)
    ax.legend(fontsize=9)

    ax = axes[2]
    labels = ["E615", "NA10_194", "NA10_286"]
    ax.boxplot([nn[:, i] for i in range(3)], showfliers=False)
    ax.set_xticklabels(labels)
    ax.axhline(1.0, color="k", ls="--", lw=1.2)
    ax.set_ylabel("fitted normalisation nuisance", fontsize=11)
    ax.set_title("dataset normalisations", fontsize=12)
    for a in axes:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    return c2, mv, nn


def plot_closure(clo, path):
    have = [lv for lv in ("level0", "level1", "level2") if lv in clo]
    fig, axes = plt.subplots(1, len(have) + 1, figsize=(5 * (len(have) + 1), 4.4),
                             facecolor="white")
    axes = np.atleast_1d(axes)

    for ax, lv in zip(axes, have):
        r = clo[lv]
        if lv in ("level0", "level1"):
            ax.plot(r["x"], r["xv_truth"], "k-", lw=2.5, label="known truth")
            ax.plot(r["x"], r["xv_fit"], "r--", lw=2.0, label="NN fit")
            title = ("Level 0: noiseless" if lv == "level0"
                     else f"Level 1: one noise draw")
        else:
            ax.plot(r["x"], r["truth"], "k-", lw=2.5, label="known truth")
            ax.plot(r["x"], r["mean"], "r--", lw=2.0,
                    label=f"ensemble mean ({r['n_used']})")
            ax.fill_between(r["x"], r["mean"] - r["std"], r["mean"] + r["std"],
                            color="red", alpha=0.22, label=r"$\pm 1\sigma$")
            title = (f"Level 2: coverage "
                     f"{100*r['coverage_data_region']:.0f}% (x>0.2)")
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 1.0)
        ax.set_ylim(0, 0.55)
        ax.axvspan(1e-3, 0.2, color="grey", alpha=0.13)
        ax.set_xlabel(r"$x_\pi$", fontsize=12)
        ax.set_ylabel(r"$x\,v_\pi(x,Q_0)$", fontsize=12)
        ax.set_title(title, fontsize=12)
        ax.legend(fontsize=9, loc="upper left")
        ax.grid(alpha=0.25)

    # coverage-vs-x panel
    ax = axes[-1]
    if "level2" in clo:
        r = clo["level2"]
        x = r["x"]
        inside = r["inside"].astype(float)
        # running coverage in log-x bins
        bins = np.logspace(-3, 0, 21)
        cov, ctr = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (x >= lo) & (x < hi)
            if m.sum():
                cov.append(inside[m].mean())
                ctr.append(np.sqrt(lo * hi))
        ax.plot(ctr, cov, "o-", color="purple", lw=2)
        ax.axhline(0.68, color="k", ls="--", lw=1.8, label="nominal 68%")
        ax.axvspan(1e-3, 0.2, color="grey", alpha=0.13)
        ax.set_xscale("log")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel(r"$x_\pi$", fontsize=12)
        ax.set_ylabel("fraction of x-points with truth inside band", fontsize=10)
        ax.set_title("Level 2: pointwise band coverage", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def write_table(ens, clo, c2, mv, path, compare=None):
    recs = ens["records"]
    ok = [r for r in recs if r["converged"]]
    bad = [r for r in recs if not r["converged"]]
    L = []
    A = L.append
    A("=" * 68)
    A("PION VALENCE NN FIT -- SUMMARY")
    A("=" * 68)
    A(f"data points after cuts : {ens['n_points']}  "
      f"(E615 {ens['n_by_dataset'][0]}, NA10_194 {ens['n_by_dataset'][1]}, "
      f"NA10_286 {ens['n_by_dataset'][2]})")
    A(f"chi2 option            : ({ens['norm_option']})  "
      + ("fitted per-dataset normalisation nuisances, Gaussian-penalised"
         if ens["norm_option"] == "b"
         else "diagonal stat-only chi2, normalisations fixed"))
    A(f"sigma_i                : statistical_errors"
      + (f" with a {100*ens['error_floor']:.0f}% floor"
         if ens["error_floor"] else " (no floor)"))
    A(f"normalisation priors   : {np.round(ens['sigma_norm'], 4).tolist()}")
    A(f"architecture           : {ens['config']['hidden']} "
      f"{ens['config']['activation']}, inputs (x, log x), "
      f"alpha_v={ens['config']['alpha_v']}, beta_v={ens['config']['beta_v']}")
    A("")
    A("REPLICA BOOKKEEPING")
    A(f"  attempted            : {len(recs)}")
    A(f"  trained successfully : {len(ok)}")
    A(f"  discarded            : {len(bad)}")
    for r in bad:
        A(f"      replica {r['replica']}: {r['failure']}")
    A("")
    A("FIT QUALITY")
    A(f"  chi2/N_dat = {c2.mean():.3f} +/- {c2.std():.3f}  "
      f"[min {c2.min():.3f}, median {np.median(c2):.3f}, max {c2.max():.3f}]")
    if compare is not None:
        okc = [r for r in compare["records"] if r["converged"]]
        cc = np.array([r["chi2_per_point"] for r in okc])
        A(f"  with a 5% error floor (master-code convention, {len(okc)} "
          f"replicas): chi2/N_dat = {cc.mean():.3f} +/- {cc.std():.3f}")
    A("")
    A("MOMENTUM DIAGNOSTIC (not imposed -- sea/gluon are frozen)")
    p = ens["frozen_params"]
    A(f"  mom_v (NN ensemble)  = {mv.mean():.4f} +/- {mv.std():.4f}")
    A(f"  2*av/(av+bv+1)       = {2*p['av']/(p['av']+p['bv']+1.0):.4f}  "
      "(analytic fit, momentum-sum-rule closed)")
    A("")
    if clo is not None:
        A("CLOSURE TESTS")
        if "level0" in clo:
            r = clo["level0"]
            A(f"  Level 0: chi2/N = {r['chi2_per_point']:.3e}, "
              f"max|dev|/peak = {100*r.get('max_dev_over_peak_data_region', np.nan):.2f}% "
              f"(x>0.2), {100*r.get('max_dev_over_peak_all_x', np.nan):.2f}% (all x) "
              f"-> {'PASS' if r.get('pass') else 'CHECK'}")
        if "level1" in clo:
            r = clo["level1"]
            A(f"  Level 1: chi2/ndof vs truth (shape) = "
              f"{r['chi2_vs_truth_per_ndof']:.3f}, vs noisy data = "
              f"{r['chi2_vs_data_per_ndof']:.3f} "
              f"-> {'PASS' if r.get('pass') else 'CHECK'}")
        if "level2" in clo:
            r = clo["level2"]
            A(f"  Level 2: 68% band coverage = "
              f"{100*r['coverage_data_region']:.1f}% for x>0.2 "
              f"({r['n_used']} replicas) "
              f"-> {'PASS' if r.get('pass') else 'CHECK'}")
    A("=" * 68)
    txt = "\n".join(L)
    with open(path, "w") as fh:
        fh.write(txt + "\n")
    print(txt)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensemble", default=os.path.join(OUT, "ensemble_real.pkl"))
    ap.add_argument("--closure", default=os.path.join(OUT, "closure.pkl"))
    ap.add_argument("--compare", default=os.path.join(OUT,
                                                      "ensemble_floor05.pkl"))
    args = ap.parse_args()

    ens = load(args.ensemble)
    clo = load(args.closure) if os.path.exists(args.closure) else None
    cmp_ = load(args.compare) if os.path.exists(args.compare) else None

    mean, std = plot_valence(ens, os.path.join(OUT, "pion_valence_nn.pdf"))
    c2, mv, nn = plot_chi2(ens, os.path.join(OUT, "chi2_distribution.pdf"),
                           compare=cmp_)
    if clo is not None:
        plot_closure(clo, os.path.join(OUT, "closure_levels.pdf"))
    write_table(ens, clo, c2, mv, os.path.join(OUT, "summary_table.txt"),
                compare=cmp_)

    x = ens["x_out"]
    print("\nxv(x, Q0) at selected x:")
    for xp in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        j = int(np.argmin(np.abs(x - xp)))
        print(f"   x={xp:.2f}:  {mean[j]:.4f} +/- {std[j]:.4f}")
    np.savez(os.path.join(OUT, "xv_ensemble.npz"), x=x, mean=mean, std=std,
             curves=ens["curves"])
    print(f"\nSaved plots + summary_table.txt + xv_ensemble.npz in {OUT}/")


if __name__ == "__main__":
    main()
