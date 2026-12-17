#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_fit_diagnostics.py  --  6-Dataset (223-Point) NNPDF Fit Diagnostics.
"""

import argparse
import os
import pickle
import numpy as np
import torch
from scipy.stats import pearsonr

try:
    from fk_valence_contract import FKValence, DATASET_NAMES
    from run_ensemble_full import rebuild_background
    HAS_FK = True
except ImportError as e:
    print(f"Warning: Could not import FK modules ({e})")
    HAS_FK = False
    DATASET_NAMES = {
        0: "E615", 1: "NA10_194", 2: "NA10_286",
        3: "E537", 4: "E326", 5: "E444",
    }


def load_ensemble(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def calculate_arc_lengths(x_out, curves):
    dx = np.diff(x_out)
    dy = np.diff(curves, axis=1)
    return np.sum(np.sqrt(dx ** 2 + dy ** 2), axis=1)


def main():
    ap = argparse.ArgumentParser(description="Evaluate 6-Dataset Pion PDF Fit Diagnostics")
    ap.add_argument("--ensemble", type=str, default="results/ensemble_nnpdf_dy.pkl",
                    help="Path to the trained ensemble .pkl file")
    ap.add_argument("--out", type=str, default="results/fit_diagnostics_summary.txt",
                    help="Path to save the output summary text file")
    args = ap.parse_args()

    if not os.path.exists(args.ensemble):
        raise FileNotFoundError(f"Ensemble file not found: {args.ensemble}")

    ens = load_ensemble(args.ensemble)
    recs = [r for r in ens["records"] if r["converged"]]
    if not recs:
        raise ValueError("No converged replicas found in the ensemble.")

    n_reps = len(recs)
    x_out = ens["x_out"]
    n_by_ds = ens["n_by_dataset"]

    chi2_global = np.array([r["chi2_per_point"] for r in recs])
    chi2_train = np.array([r["chi2_train"] / r["n_train"] for r in recs])
    chi2_val = np.array([r["chi2_val"] / r["n_val"] for r in recs])

    mom_v = np.array([r["mom_v"] for r in recs])
    mom_sea = np.array([r["mom_sea"] for r in recs])
    mom_g = np.array([r["mom_gluon"] for r in recs])
    q_num = np.array([r["quark_number"] for r in recs])
    beta_v = np.array([r["beta_v"] for r in recs])

    valid_curves = np.array([ens["curves"][r["replica"]] for r in recs])
    arc_lengths = calculate_arc_lengths(x_out, valid_curves)

    out_lines = []
    def log(msg=""):
        print(msg)
        out_lines.append(msg)

    log("=" * 74)
    log("PION PDF 6-DATASET FIT DIAGNOSTICS REPORT")
    log(f"Ensemble           : {args.ensemble}")
    log(f"Converged Replicas : {n_reps}")
    log(f"Total Data Points  : {sum(n_by_ds.values())}")
    log("=" * 74)

    # 1. Per-Replica Chi-Squared Summary across all 6 datasets
    log("\n[1] PER-REPLICA CHI-SQUARED SUMMARY (chi^2 / N_dat)")
    log("-" * 74)
    log(f"Global chi^2 / N_tot (N={sum(n_by_ds.values()):<3}) : {chi2_global.mean():.4f} ± {chi2_global.std():.4f}")
    for d_id, d_name in DATASET_NAMES.items():
        n_pts_d = n_by_ds.get(d_id, 0)
        if n_pts_d > 0:
            c2_ds = np.array([r["chi2_by_dataset"][d_id] / n_pts_d for r in recs])
            log(f"  - {d_name:<10} (N={n_pts_d:<3}) : {c2_ds.mean():.4f} ± {c2_ds.std():.4f}")

    # 2. Central Value Fit Quality across all 6 datasets
    if HAS_FK:
        log("\n[2] CENTRAL VALUE FIT QUALITY (Ensemble Mean vs Central Data)")
        log("-" * 74)
        fk = FKValence(error_floor=ens.get("error_floor", 0.0), verbose=False)
        preds_unscaled = []
        for r in recs:
            k = r["replica"]
            xv_fk = np.interp(fk.x_grid_np, x_out, ens["curves"][k])
            p_draw = ens["sea_gluon_draws"][k]
            sea_k, glu_k = rebuild_background(fk, p_draw)
            m_g = max(1.0 - r["mom_v"] - p_draw["mom_sea"], 1e-5)
            raw = sea_k + m_g * glu_k + (fk.FK_V_np @ xv_fk)
            preds_unscaled.append(fk.norm_base_np * raw)

        mp_u = np.mean(preds_unscaled, axis=0)
        mp_t = torch.as_tensor(mp_u, dtype=fk.dtype, device=fk.device)
        c_vec_cen = fk.closed_form_norm(mp_t, fk.y).cpu().numpy()
        c2_cen_t0 = float(fk.chi2_cov(mp_t, fk.y, fk.inv_cov_t0).item()) / fk.n_points

        for d_id, d_name in DATASET_NAMES.items():
            m = fk.ds_np == d_id
            if np.any(m):
                n_pts_d = int(m.sum())
                inv_d = np.linalg.inv(fk.cov_t0_np[np.ix_(m, m)])
                diff_d = mp_u[m] - fk.y_np[m]
                c2_d = float(diff_d @ (inv_d @ diff_d)) / n_pts_d
                nb_base = fk.norm_base_np[m][0]
                log(
                    f"  - {d_name:<10} (N={n_pts_d:<3}) : t0 chi^2/N = {c2_d:.4f} | "
                    f"c_{d_id} = {c_vec_cen[d_id]:.4f} (eff_norm={nb_base*c_vec_cen[d_id]:.4f})"
                )
        log(f"\n  > COMBINED GLOBAL CENTRAL chi^2 / N_tot : {c2_cen_t0:.4f}")

    # 3. Training vs. Validation Loss
    log("\n[3] TRAINING VS. VALIDATION LOSS")
    log("-" * 74)
    mean_tr = chi2_train.mean()
    mean_val = chi2_val.mean()
    log(f"<E_tr>  (Training)   : {mean_tr:.4f} ± {chi2_train.std():.4f}")
    log(f"<E_val> (Validation) : {mean_val:.4f} ± {chi2_val.std():.4f}")
    log(f"Ratio <E_val>/<E_tr> : {mean_val / mean_tr:.4f}")

    # 4. Experimental Dataset Normalisation Factors [c_0 .. c_5]
    log("\n[4] PROFILED DATASET NORMALISATION FACTORS (c_d +/- std)")
    log("-" * 74)
    norms = np.array([r["norm_nuis"] for r in recs])
    for d_id, d_name in DATASET_NAMES.items():
        if n_by_ds.get(d_id, 0) > 0 and d_id < norms.shape[1]:
            log(f"  - c_{d_id} ({d_name:<8}) : {norms[:, d_id].mean():.4f} ± {norms[:, d_id].std():.4f}")

    # 5. Sum Rules & Momentum Fractions
    log("\n[5] SUM RULES & MOMENTUM FRACTIONS (at Q0)")
    log("-" * 74)
    log(f"Valence Number Integral : {q_num.mean():.6f} ± {q_num.std():.6f}")
    log(f"Valence Momentum (M_v)  : {mom_v.mean():.4f} ± {mom_v.std():.4f}")
    log(f"Sea Momentum     (M_s)  : {mom_sea.mean():.4f} ± {mom_sea.std():.4f}")
    log(f"Gluon Momentum   (M_g)  : {mom_g.mean():.4f} ± {mom_g.std():.4f}")
    log(f"Total Momentum Sum      : {(mom_v + mom_sea + mom_g).mean():.6f}")

    # 6. Arc-Length & Outlier Replica Filtering
    log("\n[6] ARC-LENGTH & OUTLIER REPLICAS (> 4 sigma)")
    log("-" * 74)
    L_mean, L_std = arc_lengths.mean(), arc_lengths.std()
    C_mean, C_std = chi2_global.mean(), chi2_global.std()
    log(f"Ensemble Arc-Length (L) : {L_mean:.4f} ± {L_std:.4f}")

    outliers = []
    for i, r in enumerate(recs):
        L_k, C_k = arc_lengths[i], chi2_global[i]
        rep_id = r.get("seed_replica", r["replica"])
        is_L = abs(L_k - L_mean) > 4 * L_std
        is_C = abs(C_k - C_mean) > 4 * C_std
        if is_L or is_C:
            outliers.append(rep_id)
            reasons = []
            if is_L:
                reasons.append(f"L={L_k:.2f} (>4σ)")
            if is_C:
                reasons.append(f"chi2={C_k:.2f} (>4σ)")
            log(f"  -> Replica {rep_id:<3} flagged : {' | '.join(reasons)}")
    if not outliers:
        log("  -> No >4 sigma outliers detected in arc-length or chi2.")

    # 7. Preprocessing Correlation Check
    log("\n[7] PREPROCESSING CORRELATIONS")
    log("-" * 74)
    if beta_v.std() > 1e-6:
        r_corr, p_val = pearsonr(chi2_global, beta_v)
        log(f"Pearson r[chi^2, beta_v] : {r_corr:.4f} (p-value: {p_val:.2e})")
    else:
        log("Pearson r[chi^2, beta_v] : N/A (beta_v is identical for all replicas)")

    log("=" * 74)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(out_lines) + "\n")
    print(f"Diagnostics successfully saved to {args.out}")


if __name__ == "__main__":
    main()