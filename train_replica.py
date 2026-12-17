#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_replica.py  --  NNPDF-style replica training across all 223 points (6 datasets)
using the full t0 experimental covariance matrix C_ij and 6-dataset scale profiling.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, asdict

import numpy as np
import torch

from fk_valence_contract import N_DATASETS
from nn_valence_model import (
    PionValenceNN,
    positivity_grid,
    sample_preprocessing,
    ALPHA_V_DEFAULT,
    BETA_V_DEFAULT,
    ALPHA_V_RANGE,
    BETA_V_RANGE,
)


@dataclass
class TrainConfig:
    # architecture & frozen preprocessing
    hidden: tuple = (16, 16)
    activation: str = "tanh"
    alpha_v: float = ALPHA_V_DEFAULT
    beta_v: float = BETA_V_DEFAULT
    sample_preproc: bool = True
    alpha_v_range: tuple = ALPHA_V_RANGE
    beta_v_range: tuple = BETA_V_RANGE

    # loss: 't0_cov' (full t0 covariance matrix), 'b' (profiled), or 'a' (diag)
    norm_option: str = "t0_cov"
    lambda_pos: float = 1.0e3

    # momentum anchor is OFF (lambda_mom = 0.0)
    mom_v_target: float | None = None
    mom_v_target_width: float = 0.04
    lambda_mom: float = 0.0

    # optimisation
    val_frac: float = 0.2
    lr: float = 3.0e-3
    weight_decay: float = 1.0e-3
    lr_decay: float = 0.5
    lr_patience: int = 150
    max_epochs: int = 6000
    patience: int = 800
    min_epochs: int = 500
    lbfgs_polish: int = 0

    def as_dict(self):
        return asdict(self)


def _chi2_ndof(fk, pred, data, mask=None):
    r = ((pred - data) / fk.sigma) ** 2
    return r.sum() if mask is None else r[mask].sum()


def _resolve_mom_target(fk, cfg):
    if cfg.mom_v_target is not None:
        return float(cfg.mom_v_target)
    p = fk.frozen_params
    return 2.0 * p["av"] / (p["av"] + p["bv"] + 1.0)


def train_single(fk, data_vec, seed=0, cfg: TrainConfig = None, verbose=False):
    cfg = cfg or TrainConfig()
    dtype, device = fk.dtype, fk.device
    n_ds = getattr(fk, "n_datasets", N_DATASETS)
    rng = np.random.default_rng(seed)
    torch.manual_seed(int(seed))

    data = torch.as_tensor(np.asarray(data_vec), dtype=dtype, device=device)
    mom_target = _resolve_mom_target(fk, cfg)
    mom_width = float(cfg.mom_v_target_width)

    if cfg.sample_preproc:
        a_v, b_v = sample_preprocessing(rng, cfg.alpha_v_range, cfg.beta_v_range)
    else:
        a_v, b_v = float(cfg.alpha_v), float(cfg.beta_v)

    model = PionValenceNN(
        hidden=cfg.hidden,
        alpha_v=a_v,
        beta_v=b_v,
        activation=cfg.activation,
        dtype=dtype,
        seed=int(seed),
    ).to(device)

    with torch.no_grad():
        A_v_init = float(model.normalisation().item())
        qn_init = float(model.quark_number().item())
    if verbose or int(seed) == 0:
        print(
            f"  [init seed={seed}] FROZEN alpha_v = {model.alpha_v:.4f}, "
            f"beta_v = {model.beta_v:.4f} | initial A_v = {A_v_init:.4f} | "
            f"sum-rule int v(x)dx = {qn_init:.8f}"
        )

    # Stratified 80% train / 20% validation split across all N = 223 points (6 datasets)
    n = fk.n_points
    val_idx = np.zeros(n, dtype=bool)
    for d in range(n_ds):
        ds_pts = np.where(fk.ds_np == d)[0]
        if len(ds_pts) > 0:
            perm_d = rng.permutation(ds_pts)
            n_val_d = max(1, int(round(cfg.val_frac * len(ds_pts))))
            val_idx[perm_d[:n_val_d]] = True
    trn_idx = ~val_idx
    trn = torch.as_tensor(trn_idx, device=device)
    val = torch.as_tensor(val_idx, device=device)
    f_train = trn_idx.sum() / n

    # Pre-compute inverse of the t0 covariance matrix on train and val blocks
    cov_trn_np = fk.cov_t0_np[np.ix_(trn_idx, trn_idx)]
    cov_val_np = fk.cov_t0_np[np.ix_(val_idx, val_idx)]
    inv_cov_trn = torch.as_tensor(np.linalg.inv(cov_trn_np), dtype=dtype, device=device)
    inv_cov_val = torch.as_tensor(np.linalg.inv(cov_val_np), dtype=dtype, device=device)

    # Per-dataset t0 inverse covariance blocks for 6-dataset breakdown
    inv_cov_ds = {}
    for d in range(n_ds):
        m_d = (fk.ds_np == d)
        if np.any(m_d):
            inv_cov_ds[d] = torch.as_tensor(
                np.linalg.inv(fk.cov_t0_np[np.ix_(m_d, m_d)]),
                dtype=dtype,
                device=device,
            )

    params = [p for p in model.parameters() if p.requires_grad]
    x_pos = positivity_grid(dtype=dtype).to(device)
    x_fk = fk.x_grid

    def closed_form_norm_t0(a, mask_bool):
        """Returns the 6-element vector [c_0, c_1, c_2, c_3, c_4, c_5] of profiled t0 scales."""
        return fk.closed_form_norm(a, data, mask_bool)

    def losses():
        xv = model(x_fk)
        mom_v = model.momentum()
        a = fk.predict(xv, None, mom_v=mom_v)

        if cfg.norm_option == "t0_cov":
            chi2_t = fk.chi2_cov(a[trn], data[trn], inv_cov_trn)
            chi2_v = fk.chi2_cov(a[val], data[val], inv_cov_val)
            pen = cfg.lambda_pos * torch.clamp(-model(x_pos), min=0.0).pow(2).sum()
            mom_pen = (
                cfg.lambda_mom * f_train * ((mom_v - mom_target) / mom_width) ** 2
                if cfg.lambda_mom > 0.0
                else torch.zeros((), dtype=dtype, device=device)
            )
            loss = chi2_t + pen + mom_pen
        elif cfg.norm_option == "b":
            norm_nuis = closed_form_norm_t0(a.detach(), trn)
            pred = a * norm_nuis[fk.ds_index]
            chi2_t = _chi2_ndof(fk, pred, data, trn)
            chi2_v = _chi2_ndof(fk, pred, data, val)
            pen = cfg.lambda_pos * torch.clamp(-model(x_pos), min=0.0).pow(2).sum()
            mom_pen = (
                cfg.lambda_mom * f_train * ((mom_v - mom_target) / mom_width) ** 2
                if cfg.lambda_mom > 0.0
                else torch.zeros((), dtype=dtype, device=device)
            )
            loss = chi2_t + pen + mom_pen + f_train * fk.norm_penalty(norm_nuis)
        elif cfg.norm_option == "a":
            chi2_t = _chi2_ndof(fk, a, data, trn)
            chi2_v = _chi2_ndof(fk, a, data, val)
            pen = cfg.lambda_pos * torch.clamp(-model(x_pos), min=0.0).pow(2).sum()
            mom_pen = torch.zeros((), dtype=dtype, device=device)
            loss = chi2_t + pen + mom_pen
        else:
            raise ValueError("norm_option must be 't0_cov', 'b', or 'a'")

        return loss, chi2_t, chi2_v, pen, mom_pen

    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=cfg.lr_decay, patience=cfg.lr_patience, min_lr=1e-6
    )

    best = {"chi2_val": np.inf, "epoch": -1, "state": None}
    history = []
    bad_epochs = 0
    failed = None

    for epoch in range(cfg.max_epochs):
        opt.zero_grad()
        loss, c_t, c_v, pen, mpen = losses()
        if not torch.isfinite(loss):
            failed = f"non-finite loss at epoch {epoch}"
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 100.0)
        opt.step()
        sched.step(c_v.detach())

        cv = float(c_v.detach())
        history.append((float(c_t.detach()), cv))
        if cv < best["chi2_val"] - 1e-9:
            best.update(
                chi2_val=cv, epoch=epoch, state=copy.deepcopy(model.state_dict())
            )
            bad_epochs = 0
        else:
            bad_epochs += 1
            if epoch >= cfg.min_epochs and bad_epochs >= cfg.patience:
                break

    if best["state"] is None and failed is None:
        failed = "no finite validation point recorded"

    out = {
        "seed": int(seed),
        "converged": failed is None,
        "failure": failed,
        "alpha_v": model.alpha_v,
        "beta_v": model.beta_v,
        "alpha_v_init": a_v,
        "beta_v_init": b_v,
        "A_v_init": A_v_init,
        "norm_option": cfg.norm_option,
        "mom_v_target": mom_target,
        "mom_v_target_width": mom_width,
        "epochs_run": len(history),
        "best_epoch": best["epoch"],
        "history": np.array(history),
        "val_idx": val_idx,
    }
    if failed is not None:
        return out

    model.load_state_dict(best["state"])

    with torch.no_grad():
        xv_grid = model(x_fk)
        A_v_final = float(model.normalisation().item())
        mom_v_final = model.momentum()
        a_final = fk.predict(xv_grid, None, mom_v=mom_v_final)

        if cfg.norm_option in ("t0_cov", "b"):
            all_mask = torch.ones(n, dtype=torch.bool, device=device)
            norm_nuis_final = closed_form_norm_t0(a_final, all_mask)
            chi2_trn_val = float(fk.chi2_cov(a_final[trn], data[trn], inv_cov_trn).item())
            chi2_val_val = float(fk.chi2_cov(a_final[val], data[val], inv_cov_val).item())
            chi2_tot_val = float(fk.chi2_cov(a_final, data, fk.inv_cov_t0).item())
            chi2_by_ds = {
                int(d): float(
                    fk.chi2_cov(
                        a_final[fk.ds_index == d],
                        data[fk.ds_index == d],
                        inv_cov_ds[d],
                    ).item()
                )
                for d in range(n_ds)
                if d in inv_cov_ds
            }
        else:
            norm_nuis_final = torch.ones(n_ds, dtype=dtype, device=device)
            r2 = ((a_final - data) / fk.sigma) ** 2
            chi2_trn_val = float(r2[trn].sum().item())
            chi2_val_val = float(r2[val].sum().item())
            chi2_tot_val = float(r2.sum().item())
            chi2_by_ds = {
                int(d): float(r2[fk.ds_index == d].sum().item())
                for d in range(n_ds)
            }

        pred = a_final * norm_nuis_final[fk.ds_index]
        out.update(
            model=model,
            A_v=A_v_final,
            state_dict={k: v.cpu().numpy() for k, v in model.state_dict().items()},
            norm_nuis=norm_nuis_final.cpu().numpy(),
            chi2_train=chi2_trn_val,
            n_train=int(trn_idx.sum()),
            chi2_val=chi2_val_val,
            n_val=int(val_idx.sum()),
            chi2_total=chi2_tot_val,
            n_points=n,
            chi2_per_point=chi2_tot_val / n,
            mom_v=float(mom_v_final),
            mom_sea=float(fk.mom_sea),
            mom_gluon=float(fk.momentum_gluon(mom_v_final)),
            quark_number=float(model.quark_number()),
            xv_on_fk_grid=xv_grid.cpu().numpy(),
            pred=pred.cpu().numpy(),
            pred_unscaled=a_final.cpu().numpy(),
            chi2_by_dataset=chi2_by_ds,
            n_by_dataset={int(d): int((fk.ds_index == d).sum()) for d in range(n_ds)},
        )
        if (
            not np.isfinite(out["chi2_total"])
            or abs(out["quark_number"] - 1.0) > 1e-4
        ):
            out["converged"] = False
            out["failure"] = "non-finite chi2 or broken sum rule"

    if verbose:
        print(
            f"  [done seed={seed}] t0_cov chi2/N = {out['chi2_per_point']:.3f} | "
            f"A_v = {out['A_v']:.4f} | alpha_v = {out['alpha_v']:.4f} (FROZEN) | "
            f"beta_v = {out['beta_v']:.4f} (FROZEN) | mom_v = {out['mom_v']:.4f} | "
            f"norms = {np.round(out['norm_nuis'], 3).tolist()} | "
            f"epochs = {out['epochs_run']}"
        )
    return out


def evaluate_xv(result, x):
    model = result["model"]
    with torch.no_grad():
        xt = torch.as_tensor(np.asarray(x), dtype=torch.float64)
        return model(xt).cpu().numpy()


if __name__ == "__main__":
    from fk_valence_contract import FKValence

    fk = FKValence(error_floor=0.0, verbose=True)
    print(fk.summary())
    cfg = TrainConfig(max_epochs=4000, patience=600, sample_preproc=False)
    res = train_single(fk, fk.replicas_np[0], seed=0, cfg=cfg, verbose=True)
    print(
        "6-dataset norm nuisances:",
        np.round(res["norm_nuis"], 4),
        " A_v:",
        round(res["A_v"], 4),
        " quark number:",
        round(res["quark_number"], 8),
        " mom_v:",
        round(res["mom_v"], 4),
    )