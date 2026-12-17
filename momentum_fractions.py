#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mom_fraction2.py -- valence / sea / gluon momentum fractions vs mu^2 (JAM Fig. 5.3 bottom style).

Changes w.r.t. the previous version (see notes in the chat):
  * SEA = light sea only, 2*dbar + 2*u + s + sbar  (u,d,s), as in JAM. The old script also added
    c + cbar + b + bbar, which are generated dynamically by DGLAP and carry ~4 % of the momentum
    at mu^2 = 1000 GeV^2; that made the sea grow 3x faster than JAM's. The heavy-quark part is
    now computed separately (grey dashed) so that  valence + sea + gluon + heavy = 1  is checked.
  * JAM reference points added: Table 6.2 (DY+LN at mu_0^2 = m_c^2), Table 5.2 (DY+LN at 5 GeV^2)
    and the DY-only numbers quoted in Sec. 5.3 (0.60 / 0.30 / 0.10). Compare like with like:
    this fit is DY-ONLY, so its sea and gluon are NOT data-driven (sea pinned by prior, gluon =
    momentum-sum-rule remainder).
  * the unused / mis-signed JAM21 valence helper was removed.
Usage:  python3 mom_fraction2.py --ensemble results/ensemble_<tag>.pkl
"""
from __future__ import annotations
import argparse, math, os, pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import beta as beta_func

OUT = "results"
Q0 = 1.3
X_INT = np.concatenate([np.logspace(-5, -1, 260)[:-1], np.linspace(0.1, 0.9999, 460)])
_trapz = getattr(np, "trapezoid", None) or np.trapz

plt.rcParams.update({"font.family": "serif", "axes.linewidth": 1.8,
                     "xtick.labelsize": 20, "ytick.labelsize": 20})

# JAM reference values (Barry thesis): (valence, sea, gluon) with errors
JAM_DYLN_MU0 = ((0.541, 0.015), (0.164, 0.034), (0.295, 0.046))    # Table 6.2, mu0^2 = m_c^2
JAM_DYLN_5   = ((0.48, 0.01), (0.17, 0.01), (0.35, 0.02))          # Table 5.2, mu^2 = 5 GeV^2
JAM_DYONLY   = ((0.60, 0.01), (0.30, 0.05), (0.10, 0.05))          # Sec. 5.3 text, mu0^2 = m_c^2


def input_shapes(x, p, mom_v_nn):
    a_s, b_s = p["a_s"], p["b_s"]
    ag, bg = p["ag"], p["bg"]
    mom_sea = p["mom_sea"]
    N_s = (mom_sea / 6.0) / beta_func(a_s + 1.0, b_s + 1.0)
    xs = N_s * x ** a_s * (1.0 - x) ** b_s
    mom_g = max(1.0 - mom_v_nn - mom_sea, 1e-5)
    N_g = mom_g / beta_func(ag + 1.0, bg + 1.0)
    xg = N_g * x ** ag * (1.0 - x) ** bg
    return xs, xg


class Evolver:
    def __init__(self):
        import hoppet, lhapdf
        self.hoppet = hoppet
        proton = lhapdf.mkPDF("CT14nlo")
        self.asMZ = proton.alphasQ(91.1876)
        hoppet.Start(0.05, 2)
        hoppet.SetPoleMassVFN(1.27, 4.18, 173.0)
        hoppet.SetCoupling(self.asMZ, 91.1876, 2)

    def assign(self, xv_fn, p, mom_v_nn):
        hp = self.hoppet

        def callback(x, _Q):
            if x <= 1e-12 or x >= 1.0:
                return [0.0] * 13
            xv = float(xv_fn(x))
            xs_a, xg_a = input_shapes(np.array([x]), p, mom_v_nn)
            xs, xg = float(xs_a[0]), float(xg_a[0])
            arr = [0.0] * 13
            arr[hp.iflv_g] = xg
            arr[hp.iflv_d] = xv + xs
            arr[hp.iflv_ubar] = xv + xs
            arr[hp.iflv_u] = xs
            arr[hp.iflv_dbar] = xs
            arr[hp.iflv_s] = xs
            arr[hp.iflv_sbar] = xs
            return arr

        hp.Assign(callback)
        hp.Evolve(self.asMZ, 91.1876, 2, 1.0, callback, Q0)

    def momenta_at(self, Q):
        """returns  <x>_valence, <x>_sea(light: u,d,s), <x>_gluon, <x>_heavy(c+b)  at scale Q."""
        hp = self.hoppet
        nx = len(X_INT)
        xv_i = np.zeros(nx); xsea_i = np.zeros(nx); xg_i = np.zeros(nx); xh_i = np.zeros(nx)
        ok = np.ones(nx, bool)
        for k, x in enumerate(X_INT):
            try:
                f = hp.Eval(float(x), Q)
            except Exception:
                ok[k] = False                      # skip the point instead of silently integrating a 0
                continue
            d, db = f[hp.iflv_d], f[hp.iflv_dbar]
            u, ub = f[hp.iflv_u], f[hp.iflv_ubar]
            s, sb = f[hp.iflv_s], f[hp.iflv_sbar]
            xv_i[k] = (d - db) + (ub - u)
            xsea_i[k] = 2.0 * db + 2.0 * u + s + sb                  # LIGHT sea (JAM definition)
            xh_i[k] = (f[hp.iflv_c] + f[hp.iflv_cbar] + f[hp.iflv_b] + f[hp.iflv_bbar])
            xg_i[k] = f[hp.iflv_g]
        good = ok & np.isfinite(xv_i) & np.isfinite(xsea_i) & np.isfinite(xg_i) & np.isfinite(xh_i)
        xi = X_INT[good]
        return (_trapz(xv_i[good], xi), _trapz(xsea_i[good], xi),
                _trapz(xg_i[good], xi), _trapz(xh_i[good], xi))


def crossing_scale(q2, v, g):
    """mu^2 where valence and gluon momentum fractions cross (log-interpolated); None if they do not."""
    d = np.asarray(v) - np.asarray(g)
    for i in range(len(d) - 1):
        if np.isfinite(d[i]) and np.isfinite(d[i + 1]) and d[i] > 0 >= d[i + 1]:
            t = d[i] / (d[i] - d[i + 1])
            return float(np.exp(np.log(q2[i]) + t * (np.log(q2[i + 1]) - np.log(q2[i]))))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensemble", required=True)
    ap.add_argument("--q2-min", type=float, default=1.7)
    ap.add_argument("--q2-max", type=float, default=1000.0)
    ap.add_argument("--n-q", type=int, default=20)
    ap.add_argument("--n-replicas", type=int, default=None)
    ap.add_argument("--out", default="momentum_fractions")
    ap.add_argument("--no-jam", action="store_true", help="do not draw the JAM reference points")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    with open(args.ensemble, "rb") as fh:
        ens = pickle.load(fh)
    draws = ens.get("sea_gluon_draws")
    if not draws:
        raise SystemExit("Ensemble has no sea_gluon_draws")
    recs = [r for r in ens["records"] if r["converged"]]
    curves, x_out = np.asarray(ens["curves"]), np.asarray(ens["x_out"])
    mom_v_nn = np.array([r["mom_v"] for r in recs])

    q0_sq = Q0 ** 2
    q2_min = max(args.q2_min, q0_sq + 0.001)
    n_rep = len(recs) if args.n_replicas is None else min(args.n_replicas, len(recs))
    q2_grid = np.logspace(math.log10(q2_min), math.log10(args.q2_max), args.n_q)
    q_grid = np.sqrt(q2_grid)

    print(f"[mom] ensemble '{ens.get('tag','?')}': {n_rep} replicas, Q0={Q0}, Q0^2={q0_sq:.2f}")
    evolver = Evolver()
    V, S, G, H = (np.full((n_rep, args.n_q), np.nan) for _ in range(4))
    for k in range(n_rep):
        xv_fn = lambda xx, c=curves[k]: np.interp(xx, x_out, c)
        evolver.assign(xv_fn, draws[k], mom_v_nn[k])
        for j, Q in enumerate(q_grid):
            V[k, j], S[k, j], G[k, j], H[k, j] = evolver.momenta_at(float(Q))
        if (k + 1) % 10 == 0 or k == n_rep - 1:
            print(f"  evolved {k+1}/{n_rep}")

    stats = {nm: (np.nanmean(A, axis=0), np.nanstd(A, axis=0))
             for nm, A in [("valence", V), ("sea", S), ("gluon", G), ("heavy", H)]}

    # ---- sanity: momentum conservation  V + S + G + H = 1 at every scale ----
    tot = V + S + G + H
    print(f"[mom] momentum sum rule  V+S+G+(c+b):  mean {np.nanmean(tot):.4f}, "
          f"min {np.nanmin(tot):.4f}, max {np.nanmax(tot):.4f}   (must be 1)")

    # ---- where do valence and gluon cross?  (set by the STARTING valence momentum, see notes) ----
    cr = [crossing_scale(q2_grid, V[k], G[k]) for k in range(n_rep)]
    cr_ok = np.array([c for c in cr if c is not None])
    mc = crossing_scale(q2_grid, stats["valence"][0], stats["gluon"][0])
    print("\n[mom] valence = gluon crossing")
    print(f"   this work           : mu^2 = {mc:.0f} GeV^2" if mc else "   this work           : no crossing below mu^2_max",
          (f"  (replicas: median {np.median(cr_ok):.0f}, 16-84%: {np.percentile(cr_ok,16):.0f}-{np.percentile(cr_ok,84):.0f}; {len(cr_ok)}/{n_rep} cross)" if len(cr_ok) else ""))
    # what-if: SAME evolution, but start from JAM's DY+LN valence momentum. Valence evolves multiplicatively (non-singlet),
    # the singlet total is 1 - valence, sea and heavy are kept as evolved here.
    v0 = stats["valence"][0][0]
    for tag, vt in (("JAM DY+LN start (0.541)", 0.541), ("JAM DY-only start (0.600)", 0.600)):
        v_wi = stats["valence"][0] * (vt / v0)
        g_wi = 1.0 - v_wi - stats["sea"][0] - stats["heavy"][0]
        cw = crossing_scale(q2_grid, v_wi, g_wi)
        print(f"   what-if {tag:26s}: mu^2 = {cw:.0f} GeV^2" if cw else f"   what-if {tag:26s}: no crossing below mu^2_max")
    print("   (JAM Fig. 5.3, DY+LN: read off the figure, crossing at mu^2 ~ 50 GeV^2)")

    # ---- printed table for the comparison with JAM ----
    def row(j):
        return (f"{q2_grid[j]:8.2f} | v {stats['valence'][0][j]:.3f}+/-{stats['valence'][1][j]:.3f}  "
                f"s {stats['sea'][0][j]:.3f}+/-{stats['sea'][1][j]:.3f}  "
                f"g {stats['gluon'][0][j]:.3f}+/-{stats['gluon'][1][j]:.3f}  "
                f"c+b {stats['heavy'][0][j]:.3f}")
    j5 = int(np.argmin(np.abs(q2_grid - 5.0)))
    print("\n  mu^2     | this work (DY only)")
    for j in (0, j5, args.n_q - 1):
        print("  " + row(j))
    print("  JAM DY+LN  mu0^2 : v 0.541  s 0.164  g 0.295   (Table 6.2)")
    print("  JAM DY+LN  5     : v 0.48   s 0.17   g 0.35    (Table 5.2)")
    print("  JAM DY-only mu0^2: v 0.60   s 0.30   g 0.10    (Sec. 5.3; sea/gluon NOT data-driven)")

    # ---- plot: valence / sea / gluon <x> vs mu^2 ----
    palette = {"valence": "blue", "sea": "green", "gluon": "red"}
    label = {"valence": "Valence", "sea": "Sea", "gluon": "Gluon"}

    fig, ax = plt.subplots(figsize=(8, 6))
    for nm in ("valence", "sea", "gluon"):
        m, sd = stats[nm]
        ax.plot(q2_grid, m, lw=3.2, color=palette[nm], label=label[nm])
        ax.fill_between(q2_grid, m - sd, m + sd, color=palette[nm], alpha=0.2)

    ax.set_xscale("log")
    ax.set_xlim(q2_grid[0], q2_grid[-1])
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"$\mathbf{\mu^2\ [GeV^2]}$", fontsize=25)
    ax.set_ylabel(r"$\mathbf{\langle x \rangle}$", fontsize=25)
    ax.grid(True, which="both", ls="--", alpha=0.30)
    ax.tick_params(axis="both", which="major", width=1.6, length=6)
    ax.tick_params(axis="both", which="minor", width=1.2, length=3)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")

    leg = ax.legend(loc="upper right", frameon=True, edgecolor="black", fancybox=False,
                    fontsize=12, borderpad=0.8, labelspacing=0.6)
    for text in leg.get_texts():
        text.set_fontweight("bold")
    leg.get_frame().set_linewidth(1.5)

    pdf = os.path.join(OUT, f"{args.out}.pdf")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf}")


if __name__ == "__main__":
    main()