#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_ensemble_full.py  --  6-Dataset (223-Point) NNPDF-style valence NN ensemble:
  1. Full t0 Covariance Matrix chi2 evaluation across all 6 experiments
  2. Automated 4-sigma post-fit quality gates on chi2/N and arc-length L^(k)
"""

from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np
import torch

from fk_valence_contract import (
    FKValence,
    DATASET_NAMES,
    N_DATASETS,
    sea_shape_fixed,
    gluon_unit_shape,
)
from nn_valence_model import (
    ALPHA_V_DEFAULT,
    BETA_V_DEFAULT,
    ALPHA_V_RANGE,
    BETA_V_RANGE,
)
from train_replica import TrainConfig, train_single
from seagluon_priors import sample_sea_gluon_params

OUTDIR = "results"
X_OUT = np.logspace(-3, 0, 200) * 0.9999


def rebuild_background(fk, params):
    mom_sea = params["mom_sea"]
    xs = sea_shape_fixed(fk.x_grid_np, params, mom_sea)
    gu = gluon_unit_shape(fk.x_grid_np, params)
    return fk.FK_S_np @ xs, fk.FK_g_np @ gu


def compute_arc_length(x_grid: np.ndarray, xv_curve: np.ndarray) -> float:
    dx = np.diff(x_grid)
    dy = np.diff(xv_curve)
    return float(np.sum(np.sqrt(dx * dx + dy * dy)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-replicas", type=int, default=105,
                    help="number of candidate replicas to train before 4-sigma filtering")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--error-floor", type=float, default=0.0)
    ap.add_argument("--norm-option", default="t0_cov", choices=["t0_cov", "a", "b"])
    ap.add_argument("--hidden", default="16,16")
    ap.add_argument("--max-epochs", type=int, default=6000)
    ap.add_argument("--prior-seed", type=int, default=42)
    ap.add_argument("--fixed-bkg", action="store_true")
    ap.add_argument("--alpha-v", type=float, default=ALPHA_V_DEFAULT)
    ap.add_argument("--beta-v", type=float, default=BETA_V_DEFAULT)
    ap.add_argument(
        "--sample-preproc",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="sample frozen (alpha_v, beta_v) per replica around DY-only best fit",
    )
    ap.add_argument("--sigma-cut", type=float, default=4.0,
                    help="post-fit outlier rejection threshold in sigma (default: 4.0)")
    ap.add_argument("--tag", default="nnpdf_dy")
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    fk = FKValence(error_floor=args.error_floor)
    print(fk.summary())

    if args.sample_preproc:
        print(
            f"[preprocessing] NNPDF per-replica frozen sampling: "
            f"alpha_v in {ALPHA_V_RANGE}, beta_v in {BETA_V_RANGE} (requires_grad=False)"
        )
    else:
        print(
            f"[preprocessing] fixed frozen exponents: "
            f"alpha_v={args.alpha_v:.4f}, beta_v={args.beta_v:.4f} (requires_grad=False)"
        )

    cfg = TrainConfig(
        hidden=tuple(int(h) for h in args.hidden.split(",")),
        alpha_v=args.alpha_v,
        beta_v=args.beta_v,
        sample_preproc=args.sample_preproc,
        norm_option=args.norm_option,
        max_epochs=args.max_epochs,
    )

    n_avail = fk.replicas_np.shape[0]
    idx = list(range(args.start, min(args.start + args.n_replicas, n_avail)))

    if args.fixed_bkg:
        draws = [dict(fk.frozen_params)] * len(idx)
    else:
        draws = sample_sea_gluon_params(len(idx), seed=args.prior_seed, verbose=True)

    print(f"[ensemble] fitting replicas {idx[0]}..{idx[-1]} of {n_avail}")

    sea_central_np = fk.bkg_sea_np.copy()
    glu_central_np = fk.glu_unit_np.copy()
    sea_central_t = fk.bkg_sea.clone()
    glu_central_t = fk.glu_unit.clone()
    sea_central_mom = fk.mom_sea

    records = []
    candidates = []
    t0 = time.time()

    for j, k in enumerate(idx):
        p = draws[j]
        if args.fixed_bkg:
            sea_k, glu_k = sea_central_np, glu_central_np
            fk.mom_sea = sea_central_mom
        else:
            sea_k, glu_k = rebuild_background(fk, p)
            fk.mom_sea = p["mom_sea"]
        fk.bkg_sea_np, fk.glu_unit_np = sea_k, glu_k
        fk.bkg_sea = torch.as_tensor(sea_k, dtype=fk.dtype, device=fk.device)
        fk.glu_unit = torch.as_tensor(glu_k, dtype=fk.dtype, device=fk.device)

        res = train_single(fk, fk.replicas_np[k], seed=k, cfg=cfg, verbose=(j == 0))
        rec = {
            "replica": int(k),
            "converged": res["converged"],
            "failure": res["failure"],
            "epochs": res["epochs_run"],
            "sea_gluon_draw": {
                kk: p[kk] for kk in ("ag", "bg", "a_s", "b_s", "mom_sea")
            },
        }
        if res["converged"]:
            with torch.no_grad():
                curve = res["model"](torch.as_tensor(X_OUT, dtype=fk.dtype)).numpy()
            arc_len = compute_arc_length(X_OUT, curve)
            rec.update(
                chi2_total=res["chi2_total"],
                chi2_per_point=res["chi2_per_point"],
                chi2_train=res["chi2_train"],
                n_train=res["n_train"],
                chi2_val=res["chi2_val"],
                n_val=res["n_val"],
                A_v=res["A_v"],
                mom_v=res["mom_v"],
                mom_sea=res["mom_sea"],
                mom_gluon=res["mom_gluon"],
                quark_number=res["quark_number"],
                arc_length=arc_len,
                norm_nuis=res["norm_nuis"].tolist(),
                chi2_by_dataset=res["chi2_by_dataset"],
                alpha_v=res["alpha_v"],
                beta_v=res["beta_v"],
            )
            candidates.append({
                "rec": rec,
                "curve": curve,
                "pred": res["pred"],
                "pred_unscaled": res["pred_unscaled"],
                "weights": res["state_dict"],
                "draw": p,
            })
        records.append(rec)

        if (j + 1) % 10 == 0 or j == len(idx) - 1:
            el = time.time() - t0
            ok_cnt = sum(r["converged"] for r in records)
            c2 = np.mean([r["chi2_per_point"] for r in records if r["converged"]])
            print(
                f"  [{j+1}/{len(idx)}] ok={ok_cnt} <chi2/N>={c2:.3f} "
                f"elapsed={el/60:.1f} min ({el/(j+1):.1f} s/replica)"
            )

    fk.bkg_sea_np, fk.glu_unit_np = sea_central_np, glu_central_np
    fk.bkg_sea, fk.glu_unit = sea_central_t, glu_central_t
    fk.mom_sea = sea_central_mom

    # ---- Automated Post-Fit Quality Gates (4-sigma filtering) --------------
    if candidates:
        c2_all = np.array([c["rec"]["chi2_per_point"] for c in candidates])
        L_all = np.array([c["rec"]["arc_length"] for c in candidates])
        c2_mean, c2_std = c2_all.mean(), max(c2_all.std(), 1e-12)
        L_mean, L_std = L_all.mean(), max(L_all.std(), 1e-12)

        curves, preds, preds_unscaled, weights, used_draws = [], [], [], [], []
        n_rejected_gate = 0

        for c in candidates:
            rec = c["rec"]
            z_c2 = abs(rec["chi2_per_point"] - c2_mean) / c2_std
            z_L = abs(rec["arc_length"] - L_mean) / L_std
            if z_c2 > args.sigma_cut or z_L > args.sigma_cut:
                rec["converged"] = False
                reasons = []
                if z_c2 > args.sigma_cut:
                    reasons.append(f"chi2/N={rec['chi2_per_point']:.3f} ({z_c2:.1f} sigma)")
                if z_L > args.sigma_cut:
                    reasons.append(f"L={rec['arc_length']:.4f} ({z_L:.1f} sigma)")
                rec["failure"] = f"post-fit {args.sigma_cut}-sigma gate: " + ", ".join(reasons)
                n_rejected_gate += 1
            else:
                curves.append(c["curve"])
                preds.append(c["pred"])
                preds_unscaled.append(c["pred_unscaled"])
                weights.append(c["weights"])
                used_draws.append(c["draw"])

        accepted_idx = 0
        for r in records:
            r["seed_replica"] = r["replica"]
            if r["converged"]:
                r["replica"] = accepted_idx
                accepted_idx += 1
    else:
        curves, preds, preds_unscaled, weights, used_draws = [], [], [], [], []
        n_rejected_gate = 0

    n_by_ds_dict = {int(d): int((fk.ds_np == d).sum()) for d in range(N_DATASETS)}

    out = {
        "tag": args.tag,
        "config": cfg.as_dict(),
        "error_floor": args.error_floor,
        "norm_option": args.norm_option,
        "sea_gluon_varied": not args.fixed_bkg,
        "prior_seed": args.prior_seed,
        "x_out": X_OUT,
        "curves": np.array(curves),
        "records": records,
        "weights": weights,
        "sea_gluon_draws": used_draws,
        "n_points": fk.n_points,
        "n_by_dataset": n_by_ds_dict,
        "frozen_params": fk.frozen_params,
        "sigma_norm": fk.sigma_norm_np.tolist(),
        "runtime_s": time.time() - t0,
    }

    path = os.path.join(OUTDIR, f"ensemble_{args.tag}.pkl")
    with open(path, "wb") as fh:
        pickle.dump(out, fh)

    ok = [r for r in records if r["converged"]]
    bad = [r for r in records if not r["converged"]]
    c2 = np.array([r["chi2_per_point"] for r in ok])
    mv = np.array([r["mom_v"] for r in ok])
    mg = np.array([r["mom_gluon"] for r in ok])
    av_arr = np.array([r["alpha_v"] for r in ok])
    bv_arr = np.array([r["beta_v"] for r in ok])
    Av_arr = np.array([r["A_v"] for r in ok])
    L_arr = np.array([r["arc_length"] for r in ok])

    print("\n" + "=" * 68)
    print(f"ENSEMBLE '{args.tag}' : {len(ok)} accepted / {len(bad)} discarded "
          f"({n_rejected_gate} by {args.sigma_cut}-sigma gate)")
    print(f"  chi2/N_dat (t0)  = {c2.mean():.3f} +/- {c2.std():.3f}  (N_tot = {fk.n_points})")
    print(f"  arc-length L     = {L_arr.mean():.4f} +/- {L_arr.std():.4f}")

    if preds_unscaled:
        mp_u = np.array(preds_unscaled).mean(axis=0)
        mp_t = torch.as_tensor(mp_u, dtype=fk.dtype, device=fk.device)
        c2_cen_t0 = float(fk.chi2_cov(mp_t, fk.y, fk.inv_cov_t0).item()) / fk.n_points
        c_vec_cen = fk.closed_form_norm(mp_t, fk.y).cpu().numpy()
        print(f"  chi2/N_central   = {c2_cen_t0:.4f}   (full 6-dataset t0 covariance matrix)")
        for _d, _nm in DATASET_NAMES.items():
            _m = fk.ds_np == _d
            if np.any(_m):
                _inv_d = np.linalg.inv(fk.cov_t0_np[np.ix_(_m, _m)])
                _diff = mp_u[_m] - fk.y_np[_m]
                _c2_d = float(_diff @ (_inv_d @ _diff)) / int(_m.sum())
                print(f"       {_nm:10s} (N={int(_m.sum()):2d})  chi2/N = {_c2_d:.4f}  | c_{_d} = {c_vec_cen[_d]:.4f}")

    mode_lbl = "SAMPLED, FROZEN" if args.sample_preproc else "FIXED, FROZEN"
    print(f"  A_v (analytical) = {Av_arr.mean():.4f} +/- {Av_arr.std():.4f}")
    print(f"  alpha_v          = {av_arr.mean():.4f} +/- {av_arr.std():.4f}  ({mode_lbl})")
    print(f"  beta_v           = {bv_arr.mean():.4f} +/- {bv_arr.std():.4f}  ({mode_lbl})")
    print(f"  mom_v            = {mv.mean():.4f} +/- {mv.std():.4f}")
    print(f"  mom_sea (pinned) = {fk.mom_sea:.4f}")
    print(f"  mom_gluon        = {mg.mean():.4f} +/- {mg.std():.4f}")
    for r in bad:
        print(f"  [discarded seed={r['seed_replica']}] {r['failure']}")
    print(f"  saved {path}   ({out['runtime_s']/60:.1f} min)")
    print("=" * 68)


if __name__ == "__main__":
    main()