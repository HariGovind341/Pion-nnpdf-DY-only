#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fk_valence_contract.py  --  5-Dataset (248-Point) FastKernel Engine with Full t0 Covariance.

Datasets (0..4):
  0 : E615      (71 pts, sigma_norm = 0.16)
  1 : NA10_194  (40 pts, sigma_norm = 0.05)
  2 : NA10_286  (23 pts, sigma_norm = 0.09)
  3 : E537      (64 pts, sigma_norm = 0.08)
  4 : E326      (50 pts, sigma_norm = 0.15)
"""

from __future__ import annotations

import json
import os
import sys

import h5py
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.special import beta as beta_func

UPLOADS = "."
DEFAULT_FK = os.path.join(UPLOADS, "Pion_FK_Table.h5")
DEFAULT_MC = os.path.join(UPLOADS, "mc_replicas_500.npz")

N_DATASETS = 6
DATASET_NAMES = {
    0: "E615",
    1: "NA10_194",
    2: "NA10_286",
    3: "E537",
    4: "E326",
    5: "E444",
}
SIGMA_NORM_FALLBACK = np.array([0.16, 0.05, 0.09, 0.08, 0.15, 0.15], dtype=np.float64)

# ---------------------------------------------------------------------------
# Kinematic cuts -- applied UNIFORMLY to every dataset (previously the xF cut
# was E615-only and Q / Upsilon / phase-space cuts did not exist at all).
# ---------------------------------------------------------------------------
CUT_Q_MIN = 4.16              # GeV  (M >= 4.0 equivalent)
CUT_Q_MAX = 8.34              # GeV  (below the Upsilon region)
CUT_XF_MAX = 0.80             # higher-twist removal
CUT_E615_XF_MAX = CUT_XF_MAX  # alias kept for load_frozen_params()

# ---------------------------------------------------------------------------
# PER-DATASET kinematic windows (single place to edit the cuts).
#   XF_WINDOW[d]      = (lo, hi): keep  lo <= xF < hi ; lo=None -> no lower cut
#   SQRT_TAU_MIN[d]   = keep sqrt(tau) >= value (datasets not listed: no cut)
# Datasets: 0 E615, 1 NA10_194, 2 NA10_286, 3 E537, 4 E326, 5 E444
# E326: the published Table 6 stops at xF = 0.375, so the upper limit is
#       automatically satisfied; lo=None keeps its 32 points at xF < 0
#       (set lo=0.0 to drop them).
# ---------------------------------------------------------------------------
XF_WINDOW = {
    0: (0.0, 0.90),
    1: (0.0, 0.90),
    2: (0.0, 0.90),
    3: (0.0, 0.80),
    4: (None, 0.80),
    5: (0.0, 0.80),
}
SQRT_TAU_MIN = {1: 0.23}      # as before: only NA10_194 (its bin 0.21-0.24 is removed)
# ---- extra cuts from the first audit: OFF by default (not in the published
# ---- cut set; set to a number / True to re-enable for tests) -----------------
CUT_XF_MIN = None             # published rule is 0 <= xF, but the 83-pt E326
                              # table has 32 points at xF < 0 (kept, as intended)
CUT_X_PI_MAX = None           # e.g. 0.9; x_pi>=1 rows are exactly 0 in the FK
CUT_E326_EDGE = False         # drop top-xF acceptance-edge bin per E326 row
CUT_NA10A_TAU_MIN = 0.23

# ---------------------------------------------------------------------------
# Data unit correction (dataset id -> factor multiplying y, stat error AND
# replicas). NA10_194 and E537 are low by a flat factor ~2 that is independent
# of xF and sqrt_tau. The model-independent 1/s scaling check (s*dsigma at
# fixed (sqrt_tau, xF) must be ~energy independent) gives
# NA10_194/NA10_286 = 0.43-0.50 in the DATA but 1.05-1.08 in the FK theory,
# so the defect is in the data transcription, not in the FK table. The factor
# was previously hidden in norm_init (0.5288, 0.5185) outside the sigma_norm
# prior. VERIFY against the original HEPData tables before production; once
# FKGRID writes corrected data it sets attrs["data_unit_corrected"] = True and
# this table is ignored automatically.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# INTERIM treatment of NA10_194 (id 1) and E537 (id 3), whose absolute level is
# ~0.5 x the FK theory while E615 / NA10_286 / E326 / E444 agree with it.
# Origin NOT yet identified (see audit notes). Three switchable treatments:
#   "free_norm" : no rescaling of the data; sigma_norm = 1.0 for these two sets,
#                 i.e. their normalisation c_d is effectively free and only their
#                 SHAPE constrains the PDF.
#   "factor2"   : data and errors x 2, published sigma_norm (old behaviour).
#   "exclude"   : both datasets removed from the fit.
# Run all three and quote the spread as a systematic (about +-5% on xv in the
# data region in the 5-dataset numpy test).
# ---------------------------------------------------------------------------
#   "e537_anchored" : E537 data x E537_UNIT_FACTOR (derived from the E537 paper's
#                 own published total, see below) with its published 8% prior;
#                 NA10_194 stays free_norm.                      <-- default
E537_PUBLISHED_TOTAL_NB = 0.107          # +-0.009 nb/nucleon, M>4, xF>0 (Anassontzis et al. PRD 38, 1377)
E537_TABLE_INTEGRAL_NB = 10.52           # integral of the transcribed Table 19 (xF 0-0.8, M 4-9) in nb
# ingestion divides the table by A_W = 184; the published total needs a divisor of
# 10.52/0.107 = 98.3, so the ingested E537 data are low by 184/98.3 = 1.87
E537_UNIT_FACTOR = 184.0 / (E537_TABLE_INTEGRAL_NB / E537_PUBLISHED_TOTAL_NB)
#   "revised_na10" : E537 anchored as above AND NA10_194 treated normally (published 5% prior).
#                 USE THIS once the table contains the REVISED NA10_194 data
#                 (pion_fk_toolkit.py replace-dataset --dataset NA10_194 --csv ...).
UNEXPLAINED_FACTOR_MODE = "revised_na10"
if UNEXPLAINED_FACTOR_MODE == "revised_na10":
    DATA_UNIT_FACTOR = {3: E537_UNIT_FACTOR}
    SIGMA_NORM_OVERRIDE = {}
elif UNEXPLAINED_FACTOR_MODE == "e537_anchored":
    DATA_UNIT_FACTOR = {3: E537_UNIT_FACTOR}
    SIGMA_NORM_OVERRIDE = {1: 1.0}
elif UNEXPLAINED_FACTOR_MODE == "factor2":
    DATA_UNIT_FACTOR = {1: 2.0, 3: 2.0}
    SIGMA_NORM_OVERRIDE = {}
elif UNEXPLAINED_FACTOR_MODE == "free_norm":
    DATA_UNIT_FACTOR = {}
    SIGMA_NORM_OVERRIDE = {1: 1.0, 3: 1.0}
elif UNEXPLAINED_FACTOR_MODE == "exclude":
    DATA_UNIT_FACTOR = {}
    SIGMA_NORM_OVERRIDE = {}
else:
    raise ValueError("UNEXPLAINED_FACTOR_MODE must be 'e537_anchored', 'revised_na10', 'free_norm', 'factor2' or 'exclude'")

# ---------------------------------------------------------------------------
# Coherent (fully correlated) systematic WITHIN each invariant-mass bin, per
# dataset id. E444 (id 5): its x_F points in one mass bin share the same
# acceptance/efficiency correction, and the profiled per-bin offsets are
# +20% (M=4.22), -13% (5.73), -28% (6.37), ~0 elsewhere. Entering it as a
# covariance block (same convention as the normalisation term) is the standard
# way to treat it; the replicas get the matching shared shifts (rebuild_fk_e444).
# ---------------------------------------------------------------------------
# E444 treatment; MUST equal the e444_mode stored in the table (pion_fk_toolkit.py --e444-mode / refresh-data)
#   "as_quoted": numbers as published, no assumed systematics, E444 normalisation FREE (sigma_norm=1).
#                Matches how published fits treat it (benchmark Table VII: K = 0.623).
#   "w_factor" / "c_factor": x A^0.12 (W: 1.87, C: 1.35) + assumed 10 % + 10 % per-mass-bin systematics,
#                published 15 % normalisation prior.
E444_TREATMENT = "as_quoted"
SYS_MBIN = {5: 0.0} if E444_TREATMENT == "as_quoted" else {5: 0.10}
if E444_TREATMENT == "as_quoted":
    SIGMA_NORM_OVERRIDE = {**SIGMA_NORM_OVERRIDE, 5: 1.0}       # E444 normalisation free
elif E444_TREATMENT not in ("w_factor", "c_factor"):
    raise ValueError("E444_TREATMENT must be 'as_quoted', 'w_factor' or 'c_factor'")

MOM_SEA_FIXED = 0.16
MOM_V_DY_REF = 0.60


def analytic_shapes(x, p):
    av, bv = p["av"], p["bv"]
    a_s, b_s = p["a_s"], p["b_s"]
    ag, bg = p["ag"], p["bg"]
    mom_sea = p["mom_sea"]

    N_v = 1.0 / beta_func(av, bv + 1.0)
    xv = N_v * x ** av * (1.0 - x) ** bv

    N_s = (mom_sea / 6.0) / beta_func(a_s + 1.0, b_s + 1.0)
    xs = N_s * x ** a_s * (1.0 - x) ** b_s

    mom_v = 2.0 * av / (av + bv + 1.0)
    mom_g = max(1.0 - mom_v - mom_sea, 1e-5)
    N_g = mom_g / beta_func(ag + 1.0, bg + 1.0)
    xg = N_g * x ** ag * (1.0 - x) ** bg
    return xv, xs, xg


def sea_shape_fixed(x, p, mom_sea=MOM_SEA_FIXED):
    a_s, b_s = p["a_s"], p["b_s"]
    N_s = (mom_sea / 6.0) / beta_func(a_s + 1.0, b_s + 1.0)
    return N_s * x ** a_s * (1.0 - x) ** b_s


def gluon_unit_shape(x, p):
    ag, bg = p["ag"], p["bg"]
    return x ** ag * (1.0 - x) ** bg / beta_func(ag + 1.0, bg + 1.0)


_REF_BOUNDS = {
    "av": (0.70, 1.00), "bv": (0.80, 1.50),
    "ag": (0.30, 0.70), "bg": (3.50, 5.50),
    "a_s": (0.10, 0.35), "b_s": (1.80, 3.20),
    "mom_sea": (0.14, 0.18),
}
_REF_KEYS = ["av", "bv", "ag", "bg", "a_s", "b_s", "mom_sea"]


def load_frozen_params(fk_path=DEFAULT_FK, json_path="best_fit_params.json",
                       error_floor=0.05, verbose=True):
    if os.path.exists(json_path):
        with open(json_path) as fh:
            p = json.load(fh)
        if verbose:
            print(f"[frozen] loaded reference parameters from {json_path}")
        return {k: float(p[k]) for k in _REF_KEYS}

    cache = "best_fit_params_recovered.json"
    if os.path.exists(cache):
        with open(cache) as fh:
            p = json.load(fh)
        if verbose:
            print(f"[frozen] loaded recovered reference parameters from {cache}")
        return {k: float(p[k]) for k in _REF_KEYS}

    with h5py.File(fk_path, "r") as f:
        fk = f["fk_matrix"][:]
        rot = f["rot_VSg"][:]
        xg = f["x_grid"][:]
        y = f["y_exp"][:]
        e = f["error_exp"][:]
        mask = f["dataset_mask"][:].astype(int)
        nb = f["norm_init"][:]
    FKc = np.einsum("afi,fc->cia", fk, rot)

    d = np.load(DEFAULT_MC)
    keep = np.ones(len(y), bool)
    keep &= ~((mask == 0) & (d["xF"] >= CUT_E615_XF_MAX))
    keep &= ~((mask == 1) & (d["sqrt_tau"] < CUT_NA10A_TAU_MIN))
    sig = np.maximum(e, error_floor * np.abs(y))

    lo = np.array([_REF_BOUNDS[k][0] for k in _REF_KEYS])
    hi = np.array([_REF_BOUNDS[k][1] for k in _REF_KEYS])

    def resid(vec):
        p = dict(zip(_REF_KEYS, vec))
        xv, xs, xgl = analytic_shapes(xg, p)
        pred = nb * (FKc[0] @ xv + FKc[1] @ xs + FKc[2] @ xgl)
        return ((pred - y) / sig)[keep]

    best = None
    for seed in range(8):
        rng = np.random.default_rng(seed)
        start = lo + rng.random(len(lo)) * (hi - lo)
        try:
            r = least_squares(resid, start, bounds=(lo, hi))
        except Exception:
            continue
        c2 = float(np.sum(r.fun ** 2)) / keep.sum()
        if best is None or c2 < best[0]:
            best = (c2, r.x)

    if best is None:
        sys.exit("could not re-derive reference parameters")
    p = {k: float(v) for k, v in zip(_REF_KEYS, best[1])}
    with open(cache, "w") as fh:
        json.dump(p, fh, indent=2)
    return p


class FKValence:
    """Differentiable valence-only forward map with 5-dataset t0 covariance matrix."""

    def __init__(self, fk_path=DEFAULT_FK, mc_path=DEFAULT_MC,
                 frozen_params=None, apply_cuts=True, error_floor=0.0,
                 t0_pred=None, device="cpu", dtype=torch.float64, verbose=True):
        self.device = torch.device(device)
        self.dtype = dtype
        self.error_floor = error_floor
        self.n_datasets = N_DATASETS

        with h5py.File(fk_path, "r") as f:
            fk = f["fk_matrix"][:]
            rot = f["rot_VSg"][:]
            x_grid = f["x_grid"][:]
            y_exp = f["y_exp"][:]
            err_exp = f["error_exp"][:]
            mask = f["dataset_mask"][:].astype(int)
            norm_base = f["norm_init"][:]
            self.Q0 = float(f.attrs.get("Q0", 1.3))
            norms_baked = bool(f.attrs.get("norms_baked_in", False))
            data_unit_corrected = bool(f.attrs.get("data_unit_corrected", False))
            int_pz_fixed = bool(f.attrs.get("intPz_fixed", False))
            na10a_version = f.attrs.get("na10a_version", "original")   # old tables hold the superseded NA10_194 table
            na10a_version = na10a_version.decode() if isinstance(na10a_version, bytes) else str(na10a_version)
            e444_mode = f.attrs.get("e444_mode", "w_factor")      # tables built before this switch used w_factor
            e444_mode = e444_mode.decode() if isinstance(e444_mode, bytes) else str(e444_mode)
        if norms_baked:
            raise RuntimeError("FK table claims norms_baked_in=True")

        if not int_pz_fixed:
            print("[fk] !! WARNING: this FK table is not marked intPz_fixed. It was baked with the old kernel "
                  "(sign error in int_Pz): theory ~7-10 % too high, so every fitted normalisation c_d comes out "
                  "that much too LOW. Fix it with:  python3 pion_fk_toolkit.py fast-fix")
        if UNEXPLAINED_FACTOR_MODE == "revised_na10" and na10a_version != "revised":
            print("[fk] !! WARNING: UNEXPLAINED_FACTOR_MODE = 'revised_na10' but this table holds the ORIGINAL NA10_194 data, "
                  "which are ~2.1x too low. Its 5 % prior would then distort the PDF. Run:\n"
                  "         python3 pion_fk_toolkit.py replace-dataset --dataset NA10_194")
        if UNEXPLAINED_FACTOR_MODE in ("e537_anchored", "free_norm") and na10a_version == "revised":
            print("[fk] note: the table holds the REVISED NA10_194 data; set UNEXPLAINED_FACTOR_MODE = 'revised_na10' "
                  "so that NA10_194 gets its published 5 % prior again.")
        if e444_mode != E444_TREATMENT:
            print(f"[fk] !! WARNING: the table holds E444 data in mode '{e444_mode}' but E444_TREATMENT = "
                  f"'{E444_TREATMENT}'. Run:  python3 pion_fk_toolkit.py refresh-data --e444-mode {E444_TREATMENT}")
        mc = np.load(mc_path)
        self.mc = mc

        npts = len(y_exp)
        checks = [
            ("n_points", npts == mc["central_values"].shape[0] ==
                          mc["replicas"].shape[1]),
            ("central_values", np.allclose(y_exp, mc["central_values"])),
            ("statistical_errors", np.allclose(err_exp, mc["statistical_errors"])),
            ("dataset_ids", np.array_equal(mask, mc["dataset_ids"].astype(int))),
        ]
        bad = [n for n, ok in checks if not ok]
        if bad:
            raise RuntimeError("FK table and replica file disagree on: "
                               + ", ".join(bad))
        if verbose:
            print(f"[fk] ordering/kinematics cross-check passed on {npts} points")

        FKc = np.einsum("afi,fc->cia", fk, rot)

        # ---- data unit correction (see DATA_UNIT_FACTOR) --------------------
        # replicas = y*(1+delta_norm) + e*r is linear in (y, e), so scaling the
        # replicas by the same factor is exactly equivalent to regenerating them.
        unit = np.ones(npts)
        if not data_unit_corrected:
            for d_id, fac in DATA_UNIT_FACTOR.items():
                unit[mask == d_id] = fac
        y_exp = y_exp * unit
        err_exp = err_exp * unit
        replicas_all = mc["replicas"] * unit[None, :]

        if frozen_params is None:
            frozen_params = load_frozen_params(fk_path, verbose=verbose)
        self.frozen_params = dict(frozen_params)
        xv_ref, xs_ref, xg_ref = analytic_shapes(x_grid, self.frozen_params)
        bkg = FKc[1] @ xs_ref + FKc[2] @ xg_ref

        # ---- normalisation baseline: NO hidden prefactors --------------------
        # norm_init in the h5 holds normalisations fitted in earlier analytic
        # fits (E615 0.948, NA10_194 0.529, NA10_286 1.177, E537 0.519,
        # E326 1.130) and was further multiplied by a global
        # mom_v_analytic/MOM_V_DY_REF = 0.902 fudge. Both sat OUTSIDE the
        # sigma_norm prior, so the profiled c_d looked ~1.02 while the true
        # normalisations were 0.49 (-10 sigma) and 0.48 (-6.5 sigma). All
        # normalisation freedom now lives in c_d (t0 covariance + prior).
        norm_base = np.ones_like(norm_base)

        self.mom_sea = MOM_SEA_FIXED
        bkg_sea_full = FKc[1] @ sea_shape_fixed(x_grid, self.frozen_params,
                                                self.mom_sea)
        glu_unit_full = FKc[2] @ gluon_unit_shape(x_grid, self.frozen_params)

        xF_all, st_all, s_all = mc["xF"], mc["sqrt_tau"], mc["s"]
        Q_all = st_all * np.sqrt(s_all)
        x_pi_all = 0.5 * (xF_all + np.sqrt(xF_all ** 2 + 4.0 * st_all ** 2))

        keep = np.ones(npts, bool)
        if apply_cuts:
            cut_list = [
                ("Q < Q_min", Q_all < CUT_Q_MIN),
                ("Q > Q_max", Q_all > CUT_Q_MAX),
            ]
            for d_id in range(self.n_datasets):
                lo, hi = XF_WINDOW.get(d_id, (None, CUT_XF_MAX))
                rm = (mask == d_id) & (xF_all >= hi)
                cut_list.append((f"{DATASET_NAMES[d_id]} xF >= {hi}", rm))
                if lo is not None:
                    cut_list.append((f"{DATASET_NAMES[d_id]} xF < {lo}",
                                     (mask == d_id) & (xF_all < lo)))
            for d_id, tmin in SQRT_TAU_MIN.items():
                cut_list.append((f"{DATASET_NAMES[d_id]} sqrt_tau < {tmin}",
                                 (mask == d_id) & (st_all < tmin)))
            if CUT_XF_MIN is not None:
                cut_list.append(("xF < xF_min", xF_all < CUT_XF_MIN))
            if CUT_X_PI_MAX is not None:
                cut_list.append(("x_pi >= x_pi_max", x_pi_all >= CUT_X_PI_MAX))
            if CUT_E326_EDGE:
                edge = np.zeros(npts, bool)
                e326 = [k for k, v in DATASET_NAMES.items() if v == "E326"][0]
                for tval in np.unique(st_all[mask == e326]):
                    rows = np.where((mask == e326) & (st_all == tval))[0]
                    edge[rows[np.argmax(xF_all[rows])]] = True
                cut_list.append(("E326 acceptance edge", edge))
            cut_list.append(("dataset id", mask >= self.n_datasets))
            if UNEXPLAINED_FACTOR_MODE == "exclude":
                cut_list.append(("unexplained-factor sets", np.isin(mask, [1, 3])))
            for name, rm in cut_list:
                if verbose and np.any(keep & rm):
                    print(f"[fk] cut '{name}': removes {int((keep & rm).sum())} points")
                keep &= ~rm
        self.keep = keep
        if verbose:
            counts_str = ", ".join(
                f"{DATASET_NAMES[d]} {int((mask[keep] == d).sum())}"
                for d in range(self.n_datasets)
            )
            print(f"[fk] cuts: {npts} -> {keep.sum()} points ({counts_str})")

        self.x_grid_np = x_grid
        self.y_np = y_exp[keep]
        self.stat_np = err_exp[keep]
        self.ds_np = mask[keep]
        self.norm_base_np = norm_base[keep]
        self.FK_V_np = FKc[0][keep]
        self.FK_S_np = FKc[1][keep]
        self.FK_g_np = FKc[2][keep]
        self.bkg_np = bkg[keep]
        self.bkg_sea_np = bkg_sea_full[keep]
        self.glu_unit_np = glu_unit_full[keep]
        self.xF_np = mc["xF"][keep]
        self.sqrt_tau_np = mc["sqrt_tau"][keep]
        self.s_np = mc["s"][keep]
        self.replicas_np = replicas_all[:, keep]
        self.Q_np = Q_all[keep]
        self.x_pi_np = x_pi_all[keep]
        self.n_points = int(keep.sum())
        self.n_x = len(x_grid)

        self.uncorr_sys_np = error_floor * np.abs(self.y_np)
        self.sigma_np = np.sqrt(self.stat_np ** 2 + self.uncorr_sys_np ** 2)
        self.sigma_norm_np = SIGMA_NORM_FALLBACK.copy()
        for d_id, sn in SIGMA_NORM_OVERRIDE.items():
            if d_id < len(self.sigma_norm_np):
                self.sigma_norm_np[d_id] = sn

        t = lambda a: torch.as_tensor(a, dtype=dtype, device=self.device)
        self.x_grid = t(x_grid)
        self.FK_V = t(self.FK_V_np)
        self.bkg = t(self.bkg_np)
        self.bkg_sea = t(self.bkg_sea_np)
        self.glu_unit = t(self.glu_unit_np)
        self.norm_base = t(self.norm_base_np)
        self.sigma = t(self.sigma_np)
        self.y = t(self.y_np)
        self.sigma_norm = t(self.sigma_norm_np)
        self.ds_index = torch.as_tensor(self.ds_np, dtype=torch.long,
                                        device=self.device)

        if t0_pred is None:
            xv_dy_ref = (1.0 / beta_func(0.85, 0.92 + 1.0)) * (x_grid ** 0.85) * ((1.0 - x_grid) ** 0.92)
            m_g_ref = max(1.0 - MOM_V_DY_REF - self.mom_sea, 1e-5)
            t0_pred = self.norm_base_np * (
                self.bkg_sea_np + m_g_ref * self.glu_unit_np + self.FK_V_np @ xv_dy_ref
            )
        self.update_t0_covariance(t0_pred)

    def update_t0_covariance(self, t0_pred_np):
        t0 = np.asarray(t0_pred_np, dtype=np.float64)
        assert len(t0) == self.n_points, "t0 vector length mismatch"
        self.t0_pred_np = t0.copy()

        cov = np.diag(self.sigma_np ** 2)
        for d in range(self.n_datasets):
            m = (self.ds_np == d)
            if np.any(m):
                t0_d = t0[m]
                cov[np.ix_(m, m)] += (self.sigma_norm_np[d] ** 2) * np.outer(t0_d, t0_d)

        keys = np.round(self.sqrt_tau_np, 4)          # one key per mass bin
        for d, sm in SYS_MBIN.items():
            md = (self.ds_np == d)
            if sm > 0.0 and np.any(md):
                for kv in np.unique(keys[md]):
                    mm = md & (keys == kv)
                    cov[np.ix_(mm, mm)] += (sm ** 2) * np.outer(t0[mm], t0[mm])

        self.cov_t0_np = cov
        self.inv_cov_t0_np = np.linalg.inv(cov)
        self.cov_t0 = torch.as_tensor(self.cov_t0_np, dtype=self.dtype, device=self.device)
        self.inv_cov_t0 = torch.as_tensor(self.inv_cov_t0_np, dtype=self.dtype, device=self.device)
        self.t0_pred = torch.as_tensor(self.t0_pred_np, dtype=self.dtype, device=self.device)

    def closed_form_norm(self, a: torch.Tensor, data: torch.Tensor, mask_bool: torch.Tensor | None = None) -> torch.Tensor:
        """Compute the 5 profiled t0 normalisation scale factors [c_0, c_1, c_2, c_3, c_4]."""
        if mask_bool is None:
            mask_bool = torch.ones(self.n_points, dtype=torch.bool, device=self.device)
        f_m = float(mask_bool.sum().item()) / self.n_points
        vals = []
        for d in range(self.n_datasets):
            m = mask_bool & (self.ds_index == d)
            if not torch.any(m):
                vals.append(torch.tensor(1.0, dtype=self.dtype, device=self.device))
                continue
            ai, yi, si, t0i = a[m], data[m], self.sigma[m], self.t0_pred[m]
            S1 = torch.sum((t0i / si) ** 2)
            S2 = torch.sum(t0i * (yi - ai + t0i) / (si ** 2))
            w = f_m / (self.sigma_norm[d] ** 2)
            vals.append(torch.clamp((S2 + w) / (S1 + w), min=0.1))
        return torch.stack(vals)

    def momentum_gluon(self, mom_v, mom_sea_adj=None):
        ms = mom_sea_adj if mom_sea_adj is not None else self.mom_sea
        return torch.clamp(1.0 - mom_v - ms, min=1e-5)

    def background(self, mom_v=None, mom_sea_adj=None):
        if mom_v is None:
            return self.bkg
        return self.bkg_sea + self.momentum_gluon(mom_v, mom_sea_adj) * self.glu_unit

    def predict(self, xv_grid, norm_nuis=None, mom_v=None, mom_sea_adj=None):
        pred = self.background(mom_v, mom_sea_adj) + self.FK_V @ xv_grid
        scale = self.norm_base
        if norm_nuis is not None:
            scale = scale * norm_nuis[self.ds_index]
        return scale * pred

    def chi2_terms(self, pred, data, mask=None):
        r = (pred - data) / self.sigma
        return r * r if mask is None else (r * r)[mask]

    def chi2_cov(self, pred, data, inv_cov_sub=None):
        diff = pred - data
        C_inv = self.inv_cov_t0 if inv_cov_sub is None else inv_cov_sub
        return diff @ (C_inv @ diff)

    def norm_penalty(self, norm_nuis):
        return (((norm_nuis - 1.0) / self.sigma_norm) ** 2).sum()

    def analytic_xv(self, params=None):
        p = dict(self.frozen_params) if params is None else dict(params)
        xv, _, _ = analytic_shapes(self.x_grid_np, p)
        return torch.as_tensor(xv, dtype=self.dtype, device=self.device)

    def summary(self):
        return (f"FKValence: {self.n_points} points x {self.n_x} x-nodes across {self.n_datasets} datasets, "
                f"Q0={self.Q0} GeV, error_floor={self.error_floor}, "
                f"sigma_norm={np.round(self.sigma_norm_np, 4).tolist()}, "
                f"t0_cov=ACTIVE ({self.n_points}x{self.n_points})")


if __name__ == "__main__":
    fk = FKValence(error_floor=0.0)
    print(fk.summary())
    xv = fk.analytic_xv()
    pred = fk.predict(xv)
    c2_cov = fk.chi2_cov(pred, fk.y).item()
    c_vec = fk.closed_form_norm(pred, fk.y)
    print(f"[self-test] full t0 cov chi2/N = {c2_cov / fk.n_points:.4f}")
    print(f"[self-test] 5-dataset profiled norms = {np.round(c_vec.cpu().numpy(), 4).tolist()}")