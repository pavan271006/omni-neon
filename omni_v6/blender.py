"""Omni-Neon V6 - Universal Caruana Calibrated Blender & Level-2 Multi-Layer Stacker.

Core components:
  1. Cross-fitted temperatures with at least 500 rows and 50 examples per class.
  2. Bagged Caruana selection on normalized log loss + ranking error for binary
     tasks, log loss for multiclass tasks and RMSE for regression.
  3. Post-blend L2-regularized Temperature + Prior-Bias calibration (post_T_bias).
  4. Strictly OOF-gated Level-2 Multi-Layer Stacker (L2-LGBM + L2-XGB + L2-Linear) for binary,
     multiclass, and regression, plus legacy Stage-2 Residual LightGBM fallback.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, logit, softmax
from scipy.stats import rankdata
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error
from .integrity import make_cv_splits, safe_probs, safe_reg
from .models import _make_internal_es_split

TEMP_MIN_N = 500
TEMP_MIN_CLASS = 50
STACK_MIN_N = 1_500
BLEND_BAGS = 16


def _stack_limits(n: int, min_gain_pct: float) -> tuple[float, tuple[float, ...]]:
    """Apply the same small-sample policy to residual and multi-model stacks."""
    gain = max(min_gain_pct, 0.50) if n < 5_000 else min_gain_pct
    return gain, ((0.25, 0.50) if n < 3_000 else (0.25, 0.50, 0.75, 1.0))


def metric_error(kind: str, y_true: np.ndarray, p: np.ndarray) -> float:
    if kind == "regression":
        return float(root_mean_squared_error(y_true, np.asarray(p, dtype=np.float64).reshape(-1)))
    if kind == "binary":
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(1.0 - roc_auc_score(y_true, np.clip(p[:, 1], 1e-12, 1.0 - 1e-12)))
    return float(log_loss(y_true, np.clip(p, 1e-12, 1.0), labels=list(range(p.shape[1]))))


def should_temp_scale(
    y_val: np.ndarray,
    kind: str,
    n_cls: int | None = None,
    *,
    min_n: int = TEMP_MIN_N,
    min_class: int = TEMP_MIN_CLASS,
) -> bool:
    """Universal sample-size guard preventing tiny-split logit sharpening collapse."""
    if kind == "regression" or len(y_val) < int(min_n):
        return False
    minlen = int(n_cls) if n_cls is not None else 2
    cnts = np.bincount(y_val.astype(int), minlength=max(2, minlen))
    return len(cnts) >= 2 and int(cnts.min()) >= int(min_class)


def fit_temperature(
    p_val: np.ndarray,
    y_val: np.ndarray,
    kind: str,
    *,
    min_n: int = TEMP_MIN_N,
    min_class: int = TEMP_MIN_CLASS,
    l2_logt: float = 0.005,
) -> float:
    if kind == "regression" or not should_temp_scale(y_val, kind, n_cls=p_val.shape[1], min_n=min_n, min_class=min_class):
        return 1.0
    lp = np.log(np.clip(p_val, 1e-9, 1.0))
    rows = np.arange(len(y_val))
    yi = y_val.astype(int)

    def obj(t: np.ndarray) -> float:
        log_t = float(np.clip(t[0], -2.0, 2.0))
        tv = float(np.exp(log_t))
        ls = log_softmax(lp / tv, axis=1)
        return float(-np.mean(ls[rows, yi])) + float(l2_logt) * (log_t ** 2)

    res = minimize(obj, [0.0], method="Nelder-Mead")
    if not np.all(np.isfinite(res.x)):
        return 1.0
    return float(np.exp(np.clip(res.x[0], -2.0, 2.0)))


def apply_temperature(p: np.ndarray, t: float, kind: str) -> np.ndarray:
    if kind == "regression" or abs(t - 1.0) < 1e-5:
        return p
    return softmax(np.log(np.clip(p, 1e-9, 1.0)) / max(0.12, float(t)), axis=1)


def crossfit_temperature(
    p_oof: np.ndarray,
    y_eval: np.ndarray,
    kind: str,
    splits: list[tuple[np.ndarray, np.ndarray]],
    *,
    min_n: int = TEMP_MIN_N,
    min_class: int = TEMP_MIN_CLASS,
    l2_logt: float | None = None,
) -> tuple[float, np.ndarray]:
    """Avoid mixing calibrated and raw margins across folds or during deployment."""
    if kind == "regression" or len(splits) < 2:
        return 1.0, p_oof
    if any(not should_temp_scale(y_eval[tr], kind, p_oof.shape[1], min_n=min_n, min_class=min_class)
           for tr, _ in splits):
        return 1.0, p_oof
    if len(np.unique(np.concatenate([va for _, va in splits]))) != len(y_eval):
        return 1.0, p_oof
    eff_l2 = float(l2_logt) if l2_logt is not None else max(0.005, 5.0 / max(1, len(y_eval)))
    t_full = fit_temperature(p_oof, y_eval, kind, min_n=min_n, min_class=min_class, l2_logt=eff_l2)
    p_cal = np.array(p_oof, dtype=np.float64, copy=True)
    for tr_k, va_k in splits:
        t_k = fit_temperature(p_oof[tr_k], y_eval[tr_k], kind, min_n=min_n, min_class=min_class, l2_logt=eff_l2)
        p_cal[va_k] = apply_temperature(p_oof[va_k], t_k, kind)
    return t_full, safe_probs(p_cal, p_oof.shape[1])


def fit_temperature_bias(
    p_val: np.ndarray, y_val: np.ndarray, kind: str,
    *, l2_bias: float = 0.01, l2_logt: float = 0.005,
    min_n: int = TEMP_MIN_N, min_class: int = TEMP_MIN_CLASS,
) -> tuple[float, np.ndarray | None]:
    """Post-blend L2-regularized Temperature + Prior-Bias calibration."""
    if kind == "regression":
        return 1.0, None
    c = p_val.shape[1]
    if not should_temp_scale(y_val, kind, n_cls=c, min_n=min_n, min_class=min_class):
        return 1.0, None
    lp = np.log(np.clip(p_val, 1e-9, 1.0))
    rows = np.arange(len(y_val))
    yi = y_val.astype(int)

    def obj(params: np.ndarray) -> float:
        log_t = float(params[0])
        tv = float(np.exp(log_t))
        bias = params[1:]
        ls = log_softmax(lp / tv + bias[None, :], axis=1)
        nll = float(-np.mean(ls[rows, yi]))
        return nll + l2_bias * float(np.sum(bias ** 2)) + l2_logt * (log_t ** 2)

    bounds = [(-1.5, 1.5)] + [(-6.0, 6.0)] * c
    res = minimize(obj, np.zeros(1 + c, dtype=np.float64), method="L-BFGS-B", bounds=bounds)
    if not np.all(np.isfinite(res.x)):
        return 1.0, None
    return float(np.exp(np.clip(res.x[0], -1.5, 1.5))), np.asarray(res.x[1:], dtype=np.float64)


def apply_temperature_bias(
    p: np.ndarray,
    t: float,
    bias: np.ndarray | None,
    kind: str,
    *,
    vec_scale: np.ndarray | None = None,
) -> np.ndarray:
    if kind == "regression" or (abs(t - 1.0) < 1e-5 and bias is None and vec_scale is None):
        return p
    lp = np.log(np.clip(p, 1e-9, 1.0))
    if vec_scale is not None:
        lc = lp - np.mean(lp, axis=1, keepdims=True)
        z = lc * np.clip(np.asarray(vec_scale, dtype=np.float64), 0.12, 8.0)[None, :]
    else:
        z = lp / max(0.12, float(t))
    if bias is not None:
        z = z + np.asarray(bias, dtype=np.float64)[None, :]
    return softmax(z, axis=1)


def _fit_vector_scale_raw(
    p_val: np.ndarray,
    y_val: np.ndarray,
    *,
    l2_scale: float = 0.005,
    l2_bias: float = 0.01,
) -> tuple[np.ndarray, np.ndarray] | None:
    c = p_val.shape[1]
    lp = np.log(np.clip(p_val, 1e-9, 1.0))
    lc = lp - np.mean(lp, axis=1, keepdims=True)
    rows = np.arange(len(y_val))
    yi = np.asarray(y_val, dtype=int)

    def obj(params: np.ndarray) -> float:
        log_a = params[:c]
        a = np.exp(log_a)
        b = params[c:]
        ls = log_softmax(lc * a[None, :] + b[None, :], axis=1)
        nll = float(-np.mean(ls[rows, yi]))
        return nll + float(l2_scale) * float(np.sum(log_a ** 2)) + float(l2_bias) * float(np.sum(b ** 2))

    bounds = [(-1.5, 1.5)] * c + [(-6.0, 6.0)] * c
    res = minimize(obj, np.zeros(2 * c, dtype=np.float64), method="L-BFGS-B", bounds=bounds)
    if not np.all(np.isfinite(res.x)):
        return None
    return np.exp(np.clip(res.x[:c], -1.5, 1.5)), np.asarray(res.x[c:], dtype=np.float64)


def fit_vector_calibration_gated(
    p_oof: np.ndarray,
    y_eval: np.ndarray,
    kind: str,
    splits: list[tuple[np.ndarray, np.ndarray]],
    *,
    l2_scale: float | None = None,
    l2_bias: float = 0.01,
    l2_logt: float | None = None,
    min_n: int = 1000,
    min_class: int = TEMP_MIN_CLASS,
    min_gain_pct: float = 0.25,
    oof_cal_out: dict[str, np.ndarray] | None = None,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """OOF-gated multiclass L2-regularized Vector Scaling (CalArena): beats scalar T+bias strictly OOF or falls back.

    When `oof_cal_out` is supplied, populates `oof_cal_out['oof']` with strictly cross-fitted OOF calibrated
    probabilities (never in-sample fitted on `y_eval`), preventing downstream leakage into L2/conformal/thresholds.
    """
    eff_l2_t = float(l2_logt) if l2_logt is not None else max(0.005, 5.0 / max(1, len(y_eval)))
    eff_l2_s = float(l2_scale) if l2_scale is not None else max(0.003, 4.0 / max(1, len(y_eval)))
    t_s, b_s = fit_temperature_bias(p_oof, y_eval, kind, l2_bias=l2_bias, l2_logt=eff_l2_t)

    if kind == "regression":
        if oof_cal_out is not None:
            oof_cal_out["oof"] = p_oof
        return 1.0, None, None

    c = p_oof.shape[1]
    ev_all = np.sort(np.unique(np.concatenate([va for _, va in splits]))) if len(splits) >= 2 else np.empty(0, dtype=np.int64)
    full_cov = len(ev_all) == len(y_eval)

    def _crossfit_scalar_oof() -> tuple[bool, np.ndarray]:
        if len(splits) < 2 or (abs(t_s - 1.0) < 1e-5 and b_s is None):
            return False, p_oof
        if not full_cov and len(ev_all) < max(TEMP_MIN_N, len(y_eval) // 2):
            return False, p_oof
        if any(not should_temp_scale(y_eval[tr], kind, n_cls=c, min_n=TEMP_MIN_N, min_class=TEMP_MIN_CLASS) for tr, _ in splits):
            return False, p_oof
        out_cf = np.array(p_oof, dtype=np.float64, copy=True)
        first_tb: tuple[float, np.ndarray | None] | None = None
        for tr_k, va_k in splits:
            tk, bk = fit_temperature_bias(
                p_oof[tr_k], y_eval[tr_k], kind, l2_bias=l2_bias, l2_logt=eff_l2_t,
                min_n=TEMP_MIN_N, min_class=TEMP_MIN_CLASS,
            )
            if first_tb is None:
                first_tb = (tk, bk)
            out_cf[va_k] = apply_temperature_bias(p_oof[va_k], tk, bk, kind)
        if not full_cov and first_tb is not None:
            cov_m = np.zeros(len(y_eval), dtype=bool)
            cov_m[ev_all] = True
            if not np.all(cov_m):
                out_cf[~cov_m] = apply_temperature_bias(p_oof[~cov_m], first_tb[0], first_tb[1], kind)
        return True, safe_probs(out_cf, c)

    def _scalar_result() -> tuple[float, np.ndarray | None, np.ndarray | None]:
        ok_cf, cf_oof = _crossfit_scalar_oof()
        if oof_cal_out is not None:
            oof_cal_out["oof"] = cf_oof if ok_cf else p_oof
        if not ok_cf:
            return 1.0, None, None
        return t_s, b_s, None

    if kind != "multiclass" or len(splits) < 2:
        return _scalar_result()
    if c < 3 or c > 20 or not should_temp_scale(y_eval, kind, n_cls=c, min_n=min_n, min_class=min_class):
        return _scalar_result()
    fold_min_n = max(400, min_n // 2)
    fold_min_c = max(25, min_class // 2)
    if any(not should_temp_scale(y_eval[tr], kind, n_cls=c, min_n=fold_min_n, min_class=fold_min_c) for tr, _ in splits):
        return _scalar_result()
    if len(ev_all) < max(200, len(y_eval) // 2):
        return _scalar_result()

    oof_tb = np.array(p_oof, dtype=np.float64, copy=True)
    oof_vs = np.array(p_oof, dtype=np.float64, copy=True)
    first_tb_mc: tuple[float, np.ndarray | None] | None = None
    first_vs_mc: tuple[np.ndarray, np.ndarray] | None = None
    for tr_k, va_k in splits:
        tk, bk = fit_temperature_bias(
            p_oof[tr_k], y_eval[tr_k], kind, l2_bias=l2_bias, l2_logt=eff_l2_t,
            min_n=fold_min_n, min_class=fold_min_c,
        )
        if first_tb_mc is None:
            first_tb_mc = (tk, bk)
        oof_tb[va_k] = apply_temperature_bias(p_oof[va_k], tk, bk, kind)
        vs_k = _fit_vector_scale_raw(p_oof[tr_k], y_eval[tr_k], l2_scale=eff_l2_s, l2_bias=l2_bias)
        if vs_k is None:
            return _scalar_result()
        if first_vs_mc is None:
            first_vs_mc = vs_k
        oof_vs[va_k] = apply_temperature_bias(p_oof[va_k], 1.0, vs_k[1], kind, vec_scale=vs_k[0])
    if not full_cov:
        cov_m = np.zeros(len(y_eval), dtype=bool)
        cov_m[ev_all] = True
        if not np.all(cov_m):
            if first_tb_mc is not None:
                oof_tb[~cov_m] = apply_temperature_bias(p_oof[~cov_m], first_tb_mc[0], first_tb_mc[1], kind)
            if first_vs_mc is not None:
                oof_vs[~cov_m] = apply_temperature_bias(p_oof[~cov_m], 1.0, first_vs_mc[1], kind, vec_scale=first_vs_mc[0])

    yi_ev = np.asarray(y_eval[ev_all], dtype=int)
    err_tb = float(log_loss(yi_ev, np.clip(oof_tb[ev_all], 1e-12, 1.0), labels=list(range(c))))
    err_vs = float(log_loss(yi_ev, np.clip(oof_vs[ev_all], 1e-12, 1.0), labels=list(range(c))))
    gain = 100.0 * (err_tb - err_vs) / max(1e-12, err_tb)
    if not np.isfinite(gain) or gain < float(min_gain_pct):
        if oof_cal_out is not None:
            oof_cal_out["oof"] = safe_probs(oof_tb, c)
        return t_s, b_s, None
    vs_full = _fit_vector_scale_raw(p_oof, y_eval, l2_scale=eff_l2_s, l2_bias=l2_bias)
    if vs_full is None:
        if oof_cal_out is not None:
            oof_cal_out["oof"] = safe_probs(oof_tb, c)
        return t_s, b_s, None
    if oof_cal_out is not None:
        oof_cal_out["oof"] = safe_probs(oof_vs, c)
    return 1.0, vs_full[1], vs_full[0]


def combine_preds(preds: list[np.ndarray], weights: np.ndarray, kind: str) -> np.ndarray:
    w = np.maximum(0.0, np.asarray(weights, dtype=np.float64))
    w = w / max(1e-12, float(w.sum()))
    if kind == "regression":
        out = np.zeros(len(preds[0]), dtype=np.float64)
        for wi, pi in zip(w, preds):
            if wi > 0:
                out += wi * np.asarray(pi, dtype=np.float64).reshape(-1)
        return out
    if kind == "binary":
        z = np.zeros(len(preds[0]), dtype=np.float64)
        for wi, pi in zip(w, preds):
            if wi > 0:
                z += wi * logit(np.clip(pi[:, 1], 1e-7, 1.0 - 1e-7))
        p1 = expit(np.clip(z, -30.0, 30.0))
        return np.column_stack([1.0 - p1, p1])
    z = np.zeros_like(preds[0], dtype=np.float64)
    for wi, pi in zip(w, preds):
        if wi > 0:
            z += wi * np.log(np.clip(pi, 1e-9, 1.0))
    return softmax(z, axis=1)


def selection_error(kind: str, y_true: np.ndarray, p: np.ndarray) -> float:
    """Strictly proper scoring rule for ensemble weight selection (LogLoss / RMSE)."""
    if kind == "regression":
        return float(root_mean_squared_error(y_true, np.asarray(p, dtype=np.float64).reshape(-1)))
    return float(log_loss(y_true, np.clip(p, 1e-9, 1.0), labels=list(range(p.shape[1]))))


def _fast_binary_auc(pos_mask: np.ndarray, n_pos: int, n_neg: int, scores: np.ndarray) -> float:
    if n_pos <= 0 or n_neg <= 0:
        return 0.5
    ranks = rankdata(scores, method="average")
    sum_pos = float(np.sum(ranks[pos_mask]))
    return (sum_pos - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def _stratified_bootstrap_idx(
    yv: np.ndarray,
    kind: str,
    n_target: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(yv)
    if kind == "regression":
        return rng.integers(0, n, size=n_target)
    yi = np.asarray(yv, dtype=np.int64).reshape(-1)
    uniq = np.unique(yi)
    if len(uniq) < 2:
        return rng.integers(0, n, size=n_target)
    parts: list[np.ndarray] = []
    remaining = n_target
    for ci, cls_val in enumerate(uniq):
        cls_idx = np.where(yi == cls_val)[0]
        if ci == len(uniq) - 1:
            k = max(1, remaining)
        else:
            k = max(1, int(round(n_target * (len(cls_idx) / float(n)))))
            k = min(k, max(1, remaining - (len(uniq) - 1 - ci)))
        parts.append(rng.choice(cls_idx, size=k, replace=True))
        remaining -= k
    return np.concatenate(parts)


def caruana_weights(
    pvs: list[np.ndarray],
    yv: np.ndarray,
    kind: str,
    n_iter: int = 40,
    *,
    n_bags: int = BLEND_BAGS,
    seed: int = 42,
) -> np.ndarray:
    """Bagged, metric-aligned Caruana ensemble selection (prevents outlier & single-model collapse)."""
    m = len(pvs)
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    n = len(yv)

    if kind == "regression":
        rep = np.stack([np.asarray(p, dtype=np.float64).reshape(-1) for p in pvs], axis=0)
        y_a = np.asarray(yv, dtype=np.float64).reshape(-1)

        def _make_scorer(idx: np.ndarray):
            ys = y_a[idx]
            def _score(vec: np.ndarray) -> float:
                d = vec - ys
                return float(np.sqrt(np.mean(d * d)))
            return _score

    elif kind == "binary":
        rep = np.stack([logit(np.clip(np.asarray(p, dtype=np.float64)[:, 1], 1e-7, 1.0 - 1e-7)) for p in pvs], axis=0)
        y_i = np.asarray(yv, dtype=np.int64).reshape(-1)
        y_f = y_i.astype(np.float64)
        pos_full = (y_i == 1)
        n_pos_f = int(pos_full.sum())
        n_neg_f = int(n - n_pos_f)
        has_two_full = (n_pos_f > 0 and n_neg_f > 0)

        ll_indiv: list[float] = []
        ra_indiv: list[float] = []
        for j in range(m):
            p1 = expit(np.clip(rep[j], -30.0, 30.0))
            p1c = np.clip(p1, 1e-9, 1.0 - 1e-9)
            ll_indiv.append(float(-np.mean(y_f * np.log(p1c) + (1.0 - y_f) * np.log(1.0 - p1c))))
            if has_two_full:
                ra_indiv.append(1.0 - _fast_binary_auc(pos_full, n_pos_f, n_neg_f, p1))
        fin_ll = [x for x in ll_indiv if np.isfinite(x)]
        fin_ra = [x for x in ra_indiv if np.isfinite(x)]
        s_ll = max(1e-6, float(np.median(fin_ll))) if fin_ll else 1.0
        s_ra = max(1e-4, float(np.median(fin_ra))) if fin_ra else 1.0

        def _make_scorer(idx: np.ndarray):
            yfs = y_f[idx]
            pm = (y_i[idx] == 1)
            np_s = int(pm.sum())
            nn_s = int(len(idx) - np_s)
            two_s = (np_s > 0 and nn_s > 0)
            def _score(z_vec: np.ndarray) -> float:
                ll = float(np.mean(np.logaddexp(0.0, z_vec) - yfs * z_vec))
                if not np.isfinite(ll):
                    return 1e30
                if two_s:
                    ra = 1.0 - _fast_binary_auc(pm, np_s, nn_s, z_vec)
                    return 0.5 * (ll / s_ll) + 0.5 * (ra / s_ra)
                return ll / s_ll
            return _score

    else:
        rep = np.stack([np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1.0)) for p in pvs], axis=0)
        y_i = np.asarray(yv, dtype=np.int64).reshape(-1)

        def _make_scorer(idx: np.ndarray):
            yis = y_i[idx]
            rows = np.arange(len(idx))
            def _score(z_mat: np.ndarray) -> float:
                ls = log_softmax(z_mat, axis=1)
                return float(-np.mean(ls[rows, yis]))
            return _score

    def _greedy_on_slice(idx: np.ndarray, cand_models: list[int], steps: int) -> np.ndarray:
        scorer = _make_scorer(idx)
        sub_reps = [rep[j, idx] for j in cand_models]
        indiv = [scorer(sr) for sr in sub_reps]
        b0_pos = int(np.argmin([e if np.isfinite(e) else 1e30 for e in indiv]))
        cnt = np.zeros(m, dtype=np.float64)
        cnt[cand_models[b0_pos]] = 1.0
        acc = sub_reps[b0_pos].copy()
        best_e = indiv[b0_pos] if np.isfinite(indiv[b0_pos]) else 1e30
        best_cnt = cnt.copy()
        for step in range(2, steps + 1):
            step_e = 1e30
            step_pos = b0_pos
            inv_s = 1.0 / float(step)
            for pos_j, sr in enumerate(sub_reps):
                e = scorer((acc + sr) * inv_s)
                if np.isfinite(e) and e < step_e:
                    step_e = e
                    step_pos = pos_j
            acc += sub_reps[step_pos]
            cnt[cand_models[step_pos]] += 1.0
            if step_e < best_e - 1e-9:
                best_e = step_e
                best_cnt = cnt.copy()
        return best_cnt / max(1.0, float(best_cnt.sum()))

    full_idx = np.arange(n, dtype=np.int64)
    full_scorer = _make_scorer(full_idx)
    full_indiv = [full_scorer(rep[j]) for j in range(m)]
    fin_ranked = sorted(
        [(float(e), j) for j, e in enumerate(full_indiv) if np.isfinite(e)],
        key=lambda t: t[0],
    )
    if not fin_ranked:
        w_out = np.zeros(m, dtype=np.float64)
        w_out[0] = 1.0
        return w_out
    best_single_e, best_single = fin_ranked[0]

    # Pre-prune clearly lagging learners before bootstrap bagging so weak models cannot hijack
    # small/medium OOF bags, while preserving at least the top-5 models for cross-family diversity.
    pool_tol = 1.08 if kind == "regression" else 1.06
    top_floor = {j for _, j in fin_ranked[: min(len(fin_ranked), 5)]}
    pool = sorted(
        j for e, j in fin_ranked
        if (j in top_floor) or (e <= best_single_e * pool_tol + 1e-9)
    )

    if int(n_bags) <= 1:
        return _greedy_on_slice(full_idx, pool, max(1, int(n_iter)))

    n_bag_rows = min(n, 25_000)
    close_tol = 1.05 if kind == "regression" else 1.045
    close = np.array([j for j in pool if full_indiv[j] <= best_single_e * close_tol + 1e-9], dtype=np.int64)
    use_model_bag = (len(pool) >= 5 and len(close) >= 3)
    k_sub = max(3, int(round(0.80 * len(pool)))) if use_model_bag else len(pool)
    bag_steps = max(1, min(30, int(n_iter)))
    rng = np.random.default_rng(int(seed))

    bag_ws: list[np.ndarray] = []
    for _ in range(int(n_bags)):
        idx = _stratified_bootstrap_idx(yv, kind, n_bag_rows, rng)
        cands = sorted(rng.choice(pool, size=k_sub, replace=False).tolist()) if use_model_bag else pool
        bag_ws.append(_greedy_on_slice(idx, cands, bag_steps))

    w_avg = np.mean(bag_ws, axis=0)
    if np.any(w_avg >= 0.01):
        w_avg = np.where(w_avg >= 0.01, w_avg, 0.0)
    w_sum = float(w_avg.sum())
    if w_sum <= 0.0 or not np.all(np.isfinite(w_avg)):
        w_out = np.zeros(m, dtype=np.float64)
        w_out[best_single] = 1.0
        return w_out
    w_avg = w_avg / w_sum

    # A full-sample winner is itself noisy. Keep bagging when several near-tied candidates
    # are competitive, and OOF-gate small-N shrinkage so lagging models never dilute top learners.
    uncertain = kind == "binary" and n < STACK_MIN_N and len(close) >= 2
    w_best = np.zeros(m, dtype=np.float64)
    w_best[best_single] = 1.0
    e_bag = full_scorer(np.tensordot(w_avg, rep, axes=(0, 0)))
    if not np.isfinite(e_bag):
        return w_best
    if e_bag > best_single_e * 1.005 + 1e-9:
        w_half = 0.5 * (w_avg + w_best)
        e_half = full_scorer(np.tensordot(w_half, rep, axes=(0, 0)))
        if np.isfinite(e_half) and (uncertain or e_half <= best_single_e * 1.002 + 1e-9):
            w_avg = w_half
            e_bag = e_half
        else:
            return w_best
    if uncertain and np.max(w_avg) > 0.5:
        strength = 0.15 * (1.0 - n / STACK_MIN_N)
        w_sh = w_avg * (1.0 - strength)
        w_sh[close] += strength / len(close)
        e_sh = full_scorer(np.tensordot(w_sh, rep, axes=(0, 0)))
        if np.isfinite(e_sh) and e_sh <= e_bag * 1.002 + 1e-9:
            w_avg = w_sh
            e_bag = e_sh
    else:
        # Prevent single-model over-concentration when >=2 models are virtually tied on OOF (<=2.5% gap)
        tight = np.array([j for j in pool if full_indiv[j] <= best_single_e * 1.025 + 1e-9], dtype=np.int64)
        if len(tight) >= 2 and float(np.max(w_avg)) > 0.55:
            strength = 0.15
            w_sh = w_avg * (1.0 - strength)
            w_sh[tight] += strength / len(tight)
            e_sh = full_scorer(np.tensordot(w_sh, rep, axes=(0, 0)))
            if np.isfinite(e_sh) and e_sh <= e_bag * 1.0015 + 1e-9:
                w_avg = w_sh
    return w_avg


def _inner_es_split(
    y_sub: np.ndarray,
    kind: str,
    n_cls: int,
    seed: int,
    *,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Use the same group and time constraints as the base models."""
    if len(y_sub) < 200:
        return None
    return _make_internal_es_split(
        y_sub, kind, n_cls, frac=0.15, max_es=2_000, seed=seed,
        groups=groups, time_order=time_order,
    )


@dataclass
class ResidualBoostState:
    alpha: float = 0.0
    models: list[Any] = field(default_factory=list)
    cols: list[str] = field(default_factory=list)
    oof_gain_pct: float = 0.0
    oof_pred: np.ndarray | None = None


def _rename_pos_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [f"f{i}" for i in range(out.shape[1])]
    return out


def compute_conformal_calibration(
    y_true: np.ndarray,
    oof_pred: np.ndarray,
    kind: str,
    n_cls: int = 2,
) -> dict[str, Any]:
    """Finite-sample split-conformal uncertainty calibration directly from strict OOF predictions (0s extra cost)."""
    n = len(y_true)
    if n < 10:
        return {}
    if kind == "regression":
        y_a = np.asarray(y_true, dtype=np.float64).reshape(-1)
        p_a = np.asarray(oof_pred, dtype=np.float64).reshape(-1)
        ok = np.isfinite(y_a) & np.isfinite(p_a)
        if int(ok.sum()) < 10:
            return {}
        res = np.abs(y_a[ok] - p_a[ok])
        m = len(res)
        q90 = float(np.quantile(res, min(1.0, np.ceil(0.90 * (m + 1)) / m)))
        q95 = float(np.quantile(res, min(1.0, np.ceil(0.95 * (m + 1)) / m)))
        return {"kind": "regression", "q90": q90, "q95": q95, "n_cal": int(m)}
    yi = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pr = safe_probs(oof_pred, max(2, n_cls))
    ok = (yi >= 0) & (yi < pr.shape[1])
    if int(ok.sum()) < 10:
        return {}
    scores = 1.0 - pr[np.where(ok)[0], yi[ok]]
    m = len(scores)
    q90 = float(np.quantile(scores, min(1.0, np.ceil(0.90 * (m + 1)) / m)))
    return {"kind": kind, "q90_nonconf": q90, "p_thresh_90": max(0.0, 1.0 - q90), "n_cal": int(m)}


def fit_optimal_binary_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    min_n: int = 100,
    min_pos: int = 5,
    imbalance_cutoff: float = 0.20,
    min_f1_gain: float = 0.02,
) -> float:
    """Strictly OOF-derived F1 threshold for imbalanced binary tables (leaves probabilities untouched)."""
    yi = np.asarray(y_true, dtype=np.int64).reshape(-1)
    n = len(yi)
    if n < int(min_n):
        return 0.50
    p1 = np.clip(safe_probs(probs, 2)[:, 1], 1e-9, 1.0 - 1e-9)
    n_pos = int(np.sum(yi == 1))
    n_neg = int(n - n_pos)
    if n_pos < int(min_pos) or n_neg < int(min_pos):
        return 0.50
    prev = min(n_pos, n_neg) / float(n)
    if prev >= float(imbalance_cutoff):
        return 0.50

    # Symmetrically optimize minority-class F1 whether class 1 or class 0 is rare
    pos_is_rare = n_pos <= n_neg
    y_min = (yi == 1).astype(np.int64) if pos_is_rare else (yi == 0).astype(np.int64)
    p_min = p1 if pos_is_rare else (1.0 - p1)
    n_min = n_pos if pos_is_rare else n_neg

    tp_50 = int(np.sum((p_min >= 0.50) & (y_min == 1)))
    pp_50 = int(np.sum(p_min >= 0.50))
    f1_50 = (2.0 * tp_50 / float(pp_50 + n_min)) if (pp_50 + n_min) > 0 else 0.0

    order = np.argsort(-p_min, kind="mergesort")
    y_s = y_min[order]
    p_s = p_min[order]
    tp = np.cumsum(y_s, dtype=np.float64)
    pp = np.arange(1, n + 1, dtype=np.float64)
    distinct = np.r_[p_s[:-1] != p_s[1:], True]
    t_cand = p_s[distinct]
    f1_cand = (2.0 * tp[distinct]) / np.maximum(1.0, pp[distinct] + float(n_min))
    valid = (t_cand >= 0.02) & (t_cand <= 0.85) & np.isfinite(f1_cand)
    if not np.any(valid):
        return 0.50
    f1_v = f1_cand[valid]
    t_v = t_cand[valid]
    best_i = int(np.argmax(f1_v))
    if float(f1_v[best_i]) < f1_50 + float(min_f1_gain):
        return 0.50
    t_min = float(np.clip(t_v[best_i], 0.02, 0.85))
    return round(t_min if pos_is_rare else (1.0 - t_min), 4)


def fit_residual_booster(
    Xv_num: pd.DataFrame,
    yv: np.ndarray,
    base_val: np.ndarray,
    kind: str,
    *,
    min_gain_pct: float = 0.20,
    seed: int = 42,
    n_jobs: int = 4,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
) -> ResidualBoostState:
    """Fit 5-fold conservative OOF Residual LightGBM on top of Stage-1 ensemble prior (group/time-safe)."""
    n = len(yv)
    if kind not in ("binary", "regression") or n < STACK_MIN_N or Xv_num.shape[1] == 0:
        return ResidualBoostState()
    if kind == "binary" and int(np.bincount(yv.astype(int), minlength=2).min()) < 15:
        return ResidualBoostState()
    try:
        import lightgbm as lgb
    except Exception:
        return ResidualBoostState()

    cols = list(Xv_num.columns)
    X_fit = _rename_pos_cols(Xv_num)
    splits, _ = make_cv_splits(n, yv, kind, 2 if kind == "binary" else 0, 5, groups=groups, time_order=time_order, seed=seed)
    ev_idx = np.sort(np.unique(np.concatenate([va for _, va in splits])))
    if len(ev_idx) < STACK_MIN_N:
        return ResidualBoostState()
    eff_min_gain, cand_alphas = _stack_limits(len(ev_idx), min_gain_pct)
    models: list[Any] = []
    if kind == "regression":
        base_v = np.asarray(base_val, dtype=np.float64).reshape(-1)
        res_y = np.asarray(yv, dtype=np.float64) - base_v
        base_oof = float(root_mean_squared_error(yv[ev_idx], base_v[ev_idx]))
        oof_d = np.zeros(n, dtype=np.float64)
        for fi, (tr_i, va_i) in enumerate(splits):
            g_tr = groups[tr_i] if (groups is not None and len(groups) == n) else None
            t_tr = time_order[tr_i] if (time_order is not None and len(time_order) == n) else None
            es = _inner_es_split(res_y[tr_i], "regression", 0, seed + fi, groups=g_tr, time_order=t_tr)
            m = lgb.LGBMRegressor(
                n_estimators=350 if es is not None else 120, learning_rate=0.02, num_leaves=15,
                min_child_samples=max(20, len(tr_i) // 30), subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=12.0, random_state=seed + fi, verbose=-1, n_jobs=n_jobs,
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
                if es is not None:
                    ti_in, es_in = tr_i[es[0]], tr_i[es[1]]
                    m.fit(
                        X_fit.iloc[ti_in], res_y[ti_in],
                        eval_X=X_fit.iloc[es_in], eval_y=res_y[es_in],
                        callbacks=[lgb.early_stopping(25, verbose=False)],
                    )
                else:
                    m.fit(X_fit.iloc[tr_i], res_y[tr_i])
            oof_d[va_i] = m.predict(X_fit.iloc[va_i])
            models.append(m)
        best_a, best_e = 0.0, base_oof
        for a in cand_alphas:
            e = float(root_mean_squared_error(yv[ev_idx], base_v[ev_idx] + a * oof_d[ev_idx]))
            if e < best_e:
                best_e, best_a = e, a
        gain = 100.0 * (base_oof - best_e) / max(1e-12, base_oof)
        if gain < eff_min_gain:
            return ResidualBoostState(alpha=0.0, oof_gain_pct=round(gain, 3))
        oof_out = safe_reg(base_v + best_a * oof_d)
        return ResidualBoostState(alpha=best_a, models=models, cols=cols, oof_gain_pct=round(gain, 3), oof_pred=oof_out)

    # Binary residual boosting on logit init_score
    base_lv = logit(np.clip(base_val[:, 1], 1e-6, 1.0 - 1e-6))
    yi = yv.astype(int)
    base_oof = selection_error("binary", yi[ev_idx], base_val[ev_idx])
    oof_dl = np.zeros(n, dtype=np.float64)
    for fi, (tr_i, va_i) in enumerate(splits):
        if len(np.unique(yi[tr_i])) < 2:
            continue
        g_tr = groups[tr_i] if (groups is not None and len(groups) == n) else None
        t_tr = time_order[tr_i] if (time_order is not None and len(time_order) == n) else None
        es = _inner_es_split(yi[tr_i], "binary", 2, seed + fi, groups=g_tr, time_order=t_tr)
        m = lgb.LGBMClassifier(
            objective="binary", n_estimators=280 if es is not None else 100, learning_rate=0.02, num_leaves=15,
            min_child_samples=max(20, len(tr_i) // 30), subsample=0.8, subsample_freq=1,
            colsample_bytree=0.7, reg_lambda=12.0, random_state=seed + fi, verbose=-1, n_jobs=n_jobs,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
            if es is not None:
                ti_in, es_in = tr_i[es[0]], tr_i[es[1]]
                m.fit(
                    X_fit.iloc[ti_in], yi[ti_in], init_score=base_lv[ti_in],
                    eval_X=X_fit.iloc[es_in], eval_y=yi[es_in], eval_init_score=[base_lv[es_in]],
                    callbacks=[lgb.early_stopping(25, verbose=False)],
                )
            else:
                m.fit(X_fit.iloc[tr_i], yi[tr_i], init_score=base_lv[tr_i])
        oof_dl[va_i] = m.predict(X_fit.iloc[va_i], raw_score=True)
        models.append(m)
    if not models:
        return ResidualBoostState()
    base_auc_r = float(roc_auc_score(yi[ev_idx], base_val[ev_idx, 1])) if len(np.unique(yi[ev_idx])) >= 2 else None
    best_a, best_e = 0.0, base_oof
    for a in cand_alphas:
        p1 = expit(np.clip(base_lv[ev_idx] + a * oof_dl[ev_idx], -30.0, 30.0))
        if base_auc_r is not None:
            try:
                if float(roc_auc_score(yi[ev_idx], p1)) < base_auc_r - 0.0002:
                    continue
            except Exception:
                pass
        e = selection_error("binary", yi[ev_idx], np.column_stack([1.0 - p1, p1]))
        if e < best_e:
            best_e, best_a = e, a
    gain = 100.0 * (base_oof - best_e) / max(1e-12, base_oof)
    if gain < eff_min_gain:
        return ResidualBoostState(alpha=0.0, oof_gain_pct=round(gain, 3))
    p1_full = expit(np.clip(base_lv + best_a * oof_dl, -30.0, 30.0))
    oof_out_b = safe_probs(np.column_stack([1.0 - p1_full, p1_full]), 2)
    return ResidualBoostState(alpha=best_a, models=models, cols=cols, oof_gain_pct=round(gain, 3), oof_pred=oof_out_b)


def apply_residual_booster(
    state: ResidualBoostState,
    X_num: pd.DataFrame,
    base_pred: np.ndarray,
    kind: str,
) -> np.ndarray:
    if state.alpha <= 0.0 or not state.models or len(X_num) == 0:
        return base_pred
    sub = pd.DataFrame({c: X_num[c] if c in X_num.columns else np.float32(np.nan) for c in state.cols}, index=X_num.index)
    Xin = _rename_pos_cols(sub)
    if kind == "regression":
        delta = np.mean([np.asarray(m.predict(Xin), dtype=np.float64).reshape(-1) for m in state.models], axis=0)
        return safe_reg(np.asarray(base_pred, dtype=np.float64).reshape(-1) + state.alpha * delta)
    base_l = logit(np.clip(base_pred[:, 1], 1e-6, 1.0 - 1e-6))
    dl = np.mean([np.asarray(m.predict(Xin, raw_score=True), dtype=np.float64).reshape(-1) for m in state.models], axis=0)
    p1 = expit(np.clip(base_l + state.alpha * dl, -30.0, 30.0))
    return safe_probs(np.column_stack([1.0 - p1, p1]), 2)


@dataclass
class Level2StackState:
    """Strictly OOF-gated Level-2 Multi-Layer Stacker (binary, multiclass, regression)."""
    alpha: float = 0.0
    used_keys: list[str] = field(default_factory=list)
    raw_cols: list[str] = field(default_factory=list)
    active_learners: list[str] = field(default_factory=list)
    lgb_models: list[Any] = field(default_factory=list)
    xgb_models: list[Any] = field(default_factory=list)
    lin_models: list[Any] = field(default_factory=list)
    n_classes: int = 2
    y_mu: float = 0.0
    y_sd: float = 1.0
    oof_gain_pct: float = 0.0


def _l2_meta_features(
    preds_map: dict[str, np.ndarray],
    used_keys: list[str],
    base_pred: np.ndarray,
    X_raw_num: pd.DataFrame,
    raw_cols: list[str],
    kind: str,
    n_cls: int,
    y_mu: float,
    y_sd: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic row-wise L2 meta-feature matrices (exact B=1 == B=N parity)."""
    n = len(base_pred)
    sd_safe = max(1e-9, float(y_sd))
    if kind == "regression":
        cols = [(np.asarray(preds_map[k], dtype=np.float64).reshape(-1) - y_mu) / sd_safe for k in used_keys]
        M = np.column_stack(cols)
        b_s = (np.asarray(base_pred, dtype=np.float64).reshape(-1) - y_mu) / sd_safe
        dis = np.column_stack([
            b_s,
            np.std(M, axis=1),
            np.max(M, axis=1) - np.min(M, axis=1),
            np.median(M, axis=1) - b_s,
        ])
        Z_mod = np.nan_to_num(np.column_stack([M, dis]), nan=0.0, posinf=10.0, neginf=-10.0)
        base_margin = np.asarray(base_pred, dtype=np.float64).reshape(-1)
    elif kind == "binary":
        cols = [logit(np.clip(np.asarray(preds_map[k], dtype=np.float64)[:, 1], 1e-6, 1.0 - 1e-6)) for k in used_keys]
        M = np.column_stack(cols)
        b_l = logit(np.clip(np.asarray(base_pred, dtype=np.float64)[:, 1], 1e-6, 1.0 - 1e-6))
        dis = np.column_stack([
            b_l,
            np.std(M, axis=1),
            np.max(M, axis=1) - np.min(M, axis=1),
            np.median(M, axis=1) - b_l,
        ])
        Z_mod = np.nan_to_num(np.column_stack([M, dis]), nan=0.0, posinf=15.0, neginf=-15.0)
        base_margin = b_l
    else:
        lp_list = [np.log(np.clip(np.asarray(preds_map[k], dtype=np.float64), 1e-6, 1.0)) for k in used_keys]
        stack_lp = np.stack(lp_list, axis=0)  # (K, N, C)
        b_lp = np.log(np.clip(np.asarray(base_pred, dtype=np.float64), 1e-6, 1.0))
        b_p = np.clip(np.asarray(base_pred, dtype=np.float64), 1e-9, 1.0)
        ent = -np.sum(b_p * np.log(b_p), axis=1, keepdims=True)
        std_c = np.std(stack_lp, axis=0)  # (N, C)
        parts = [lp.reshape(n, n_cls) for lp in lp_list] + [b_lp, std_c, ent]
        Z_mod = np.nan_to_num(np.concatenate(parts, axis=1), nan=0.0, posinf=0.0, neginf=-15.0)
        base_margin = b_lp

    if raw_cols:
        sub = pd.DataFrame({c: X_raw_num[c] if c in X_raw_num.columns else np.nan for c in raw_cols}, index=X_raw_num.index)
        R = sub.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        R = np.where(np.isfinite(R), R, np.nan)
        Z_full = np.column_stack([Z_mod, R])
    else:
        Z_full = Z_mod
    return Z_full.astype(np.float32), Z_mod.astype(np.float32), base_margin


def _select_l2_raw_cols(X_num: pd.DataFrame, max_k: int) -> list[str]:
    """Keep a stable schema across folds favoring informative non-indicator, non-constant features."""
    if X_num.shape[1] <= max_k:
        return list(X_num.columns)
    scored: list[tuple[int, int, int, str]] = []
    for idx, c in enumerate(X_num.columns):
        s = X_num[c]
        nun = int(s.nunique(dropna=True))
        if nun <= 1:
            continue
        is_orig = 0 if str(c).endswith(("__isna", "__freq")) else 1
        cnt = int(s.count())
        scored.append((is_orig, cnt, -idx, str(c)))
    if not scored:
        return list(X_num.columns[:max_k])
    scored.sort(reverse=True)
    return [c for _, _, _, c in scored[:max_k]]


def _l2_combine_space(preds: list[np.ndarray], kind: str, n_cls: int) -> np.ndarray:
    if kind == "regression":
        return safe_reg(np.mean(preds, axis=0))
    if kind == "binary":
        z = np.mean([logit(np.clip(p[:, 1], 1e-6, 1.0 - 1e-6)) for p in preds], axis=0)
        p1 = expit(np.clip(z, -30.0, 30.0))
        return safe_probs(np.column_stack([1.0 - p1, p1]), 2)
    z = np.mean([np.log(np.clip(p, 1e-6, 1.0)) for p in preds], axis=0)
    return safe_probs(softmax(z, axis=1), n_cls)


def fit_level2_stacker(
    preds_map: dict[str, np.ndarray],
    used_keys: list[str],
    X_ev_num: pd.DataFrame,
    y_eval: np.ndarray,
    base_oof: np.ndarray,
    kind: str,
    n_cls: int,
    *,
    min_gain_pct: float = 0.15,
    seed: int = 42,
    n_jobs: int = 4,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
) -> tuple[Level2StackState, np.ndarray]:
    """Fit 5-fold strictly OOF-gated Level-2 Multi-Layer Stacker (group/time-safe)."""
    n = len(y_eval)
    if n < STACK_MIN_N or len(used_keys) < 3:
        return Level2StackState(), base_oof
    if kind != "regression":
        if n_cls > 20:
            return Level2StackState(), base_oof
        cnts = np.bincount(y_eval.astype(int), minlength=max(2, n_cls))
        if int(cnts.min()) < 25:
            return Level2StackState(), base_oof

    sel_keys = list(used_keys[: (6 if kind == "multiclass" else 10)])
    raw_cols = _select_l2_raw_cols(X_ev_num, max_k=16 if kind == "multiclass" else 24)
    y_mu = float(np.mean(y_eval)) if kind == "regression" else 0.0
    y_sd = float(max(1e-9, np.std(y_eval))) if kind == "regression" else 1.0

    Z_full, Z_mod, base_margin = _l2_meta_features(
        preds_map, sel_keys, base_oof, X_ev_num, raw_cols, kind, n_cls, y_mu, y_sd,
    )
    splits, _ = make_cv_splits(
        n, y_eval, kind, max(2, n_cls), 5, groups=groups, time_order=time_order, seed=seed,
    )
    ev_idx = np.sort(np.unique(np.concatenate([va for _, va in splits])))
    if len(ev_idx) < STACK_MIN_N:
        return Level2StackState(), base_oof
    eff_min_gain, cand_alphas = _stack_limits(len(ev_idx), min_gain_pct)
    if kind == "regression":
        y_arr = np.asarray(y_eval, dtype=np.float64)
        res_y = y_arr - base_margin
        base_err = selection_error("regression", y_arr[ev_idx], base_margin[ev_idx])
        base_auc = 0.0
    else:
        yi = y_eval.astype(int)
        y_arr = yi
        res_y = None
        base_err = selection_error(kind, yi[ev_idx], base_oof[ev_idx])
        base_auc = float(roc_auc_score(yi[ev_idx], np.clip(base_oof[ev_idx, 1], 1e-12, 1.0 - 1e-12))) if kind == "binary" and len(np.unique(yi[ev_idx])) >= 2 else 0.0

    lgb_models: list[Any] = []
    xgb_models: list[Any] = []
    lin_models: list[Any] = []
    oof_candidates: dict[str, np.ndarray] = {}

    # 1. L2-LGBM (shallow regularized residual stacker on Z_full, leak-free internal ES)
    try:
        import lightgbm as lgb
        oof_l = np.array(base_oof, dtype=np.float64, copy=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
            for fi, (tr_i, va_i) in enumerate(splits):
                if kind != "regression" and len(np.unique(y_arr[tr_i])) < n_cls:
                    continue
                g_tr = groups[tr_i] if (groups is not None and len(groups) == n) else None
                t_tr = time_order[tr_i] if (time_order is not None and len(time_order) == n) else None
                es = _inner_es_split(y_arr[tr_i], kind, n_cls, seed + fi, groups=g_tr, time_order=t_tr)
                kw = dict(
                    n_estimators=260 if es is not None else 100, learning_rate=0.02, num_leaves=15, max_depth=4,
                    min_child_samples=max(25, len(tr_i) // 25), subsample=0.80, subsample_freq=1,
                    colsample_bytree=0.70, reg_alpha=1.0, reg_lambda=15.0,
                    random_state=seed + fi, verbose=-1, n_jobs=n_jobs,
                )
                if kind == "regression":
                    m = lgb.LGBMRegressor(objective="regression", **kw)
                    if es is not None:
                        ti_in, es_in = tr_i[es[0]], tr_i[es[1]]
                        m.fit(Z_full[ti_in], res_y[ti_in], eval_X=Z_full[es_in], eval_y=res_y[es_in], callbacks=[lgb.early_stopping(25, verbose=False)])
                    else:
                        m.fit(Z_full[tr_i], res_y[tr_i])
                    oof_l[va_i] = base_margin[va_i] + m.predict(Z_full[va_i])
                elif kind == "binary":
                    m = lgb.LGBMClassifier(objective="binary", **kw)
                    if es is not None:
                        ti_in, es_in = tr_i[es[0]], tr_i[es[1]]
                        m.fit(
                            Z_full[ti_in], y_arr[ti_in], init_score=base_margin[ti_in],
                            eval_X=Z_full[es_in], eval_y=y_arr[es_in], eval_init_score=[base_margin[es_in]],
                            callbacks=[lgb.early_stopping(25, verbose=False)],
                        )
                    else:
                        m.fit(Z_full[tr_i], y_arr[tr_i], init_score=base_margin[tr_i])
                    dl = np.asarray(m.predict(Z_full[va_i], raw_score=True), dtype=np.float64).reshape(-1)
                    p1 = expit(np.clip(base_margin[va_i] + dl, -30.0, 30.0))
                    oof_l[va_i] = np.column_stack([1.0 - p1, p1])
                else:
                    m = lgb.LGBMClassifier(objective="multiclass", num_class=n_cls, **kw)
                    if es is not None:
                        ti_in, es_in = tr_i[es[0]], tr_i[es[1]]
                        m.fit(
                            Z_full[ti_in], y_arr[ti_in], init_score=base_margin[ti_in].ravel(order="F"),
                            eval_X=Z_full[es_in], eval_y=y_arr[es_in], eval_init_score=[base_margin[es_in].ravel(order="F")],
                            callbacks=[lgb.early_stopping(25, verbose=False)],
                        )
                    else:
                        m.fit(Z_full[tr_i], y_arr[tr_i], init_score=base_margin[tr_i].ravel(order="F"))
                    dl = np.asarray(m.predict(Z_full[va_i], raw_score=True), dtype=np.float64).reshape(-1, n_cls)
                    oof_l[va_i] = softmax(base_margin[va_i] + dl, axis=1)
                lgb_models.append(m)
        if lgb_models:
            oof_candidates["l2_lgb"] = safe_reg(oof_l) if kind == "regression" else safe_probs(oof_l, n_cls)
    except Exception:
        lgb_models = []

    # 2. L2-XGB (depth-3 regularized residual stacker on Z_full, leak-free internal ES)
    try:
        import xgboost as xgb
        oof_x = np.array(base_oof, dtype=np.float64, copy=True)
        for fi, (tr_i, va_i) in enumerate(splits):
            if kind != "regression" and len(np.unique(y_arr[tr_i])) < n_cls:
                continue
            g_tr = groups[tr_i] if (groups is not None and len(groups) == n) else None
            t_tr = time_order[tr_i] if (time_order is not None and len(time_order) == n) else None
            es = _inner_es_split(y_arr[tr_i], kind, n_cls, seed + 17 + fi, groups=g_tr, time_order=t_tr)
            kw_x: dict[str, Any] = dict(
                n_estimators=260 if es is not None else 100, learning_rate=0.02, max_depth=3, min_child_weight=10.0,
                subsample=0.80, colsample_bytree=0.70, reg_alpha=1.0, reg_lambda=15.0,
                tree_method="hist", device="cpu",
                random_state=seed + 17 + fi, n_jobs=n_jobs,
            )
            if es is not None:
                kw_x["early_stopping_rounds"] = 25
            if kind == "regression":
                m = xgb.XGBRegressor(eval_metric="rmse", **kw_x)
                if es is not None:
                    ti_in, es_in = tr_i[es[0]], tr_i[es[1]]
                    m.fit(Z_full[ti_in], res_y[ti_in], eval_set=[(Z_full[es_in], res_y[es_in])], verbose=False)
                else:
                    m.fit(Z_full[tr_i], res_y[tr_i], verbose=False)
                oof_x[va_i] = base_margin[va_i] + m.predict(Z_full[va_i])
            elif kind == "binary":
                m = xgb.XGBClassifier(eval_metric="logloss", **kw_x)
                if es is not None:
                    ti_in, es_in = tr_i[es[0]], tr_i[es[1]]
                    m.fit(
                        Z_full[ti_in], y_arr[ti_in], base_margin=base_margin[ti_in],
                        eval_set=[(Z_full[es_in], y_arr[es_in])], base_margin_eval_set=[base_margin[es_in]],
                        verbose=False,
                    )
                else:
                    m.fit(Z_full[tr_i], y_arr[tr_i], base_margin=base_margin[tr_i], verbose=False)
                oof_x[va_i] = m.predict_proba(Z_full[va_i], base_margin=base_margin[va_i])
            else:
                m = xgb.XGBClassifier(objective="multi:softprob", num_class=n_cls, eval_metric="mlogloss", **kw_x)
                if es is not None:
                    ti_in, es_in = tr_i[es[0]], tr_i[es[1]]
                    m.fit(
                        Z_full[ti_in], y_arr[ti_in], base_margin=base_margin[ti_in],
                        eval_set=[(Z_full[es_in], y_arr[es_in])], base_margin_eval_set=[base_margin[es_in]],
                        verbose=False,
                    )
                else:
                    m.fit(Z_full[tr_i], y_arr[tr_i], base_margin=base_margin[tr_i], verbose=False)
                oof_x[va_i] = m.predict_proba(Z_full[va_i], base_margin=base_margin[va_i])
            xgb_models.append(m)
        if xgb_models:
            oof_candidates["l2_xgb"] = safe_reg(oof_x) if kind == "regression" else safe_probs(oof_x, n_cls)
    except Exception:
        xgb_models = []

    # 3. L2-Linear (signed L2 debiasing strictly on Z_mod without raw features)
    try:
        from sklearn.linear_model import LogisticRegression, RidgeCV
        from sklearn.preprocessing import StandardScaler
        oof_lin = np.array(base_oof, dtype=np.float64, copy=True)
        for tr_i, va_i in splits:
            if kind != "regression" and len(np.unique(y_arr[tr_i])) < n_cls:
                continue
            sc = StandardScaler().fit(Z_mod[tr_i])
            Zm_tr = np.clip(sc.transform(Z_mod[tr_i]), -12.0, 12.0)
            Zm_va = np.clip(sc.transform(Z_mod[va_i]), -12.0, 12.0)
            if kind == "regression":
                lm = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(Zm_tr, (y_arr[tr_i] - y_mu) / y_sd)
                oof_lin[va_i] = lm.predict(Zm_va) * y_sd + y_mu
            else:
                lm = LogisticRegression(C=0.25, max_iter=300, random_state=seed).fit(Zm_tr, y_arr[tr_i])
                oof_lin[va_i] = lm.predict_proba(Zm_va)
            lin_models.append((sc, lm))
        if lin_models:
            oof_candidates["l2_lin"] = safe_reg(oof_lin) if kind == "regression" else safe_probs(oof_lin, n_cls)
    except Exception:
        lin_models = []

    # Keep only learners whose strict OOF proper score beats Level-1 base_oof on ev_idx
    kept_names: list[str] = []
    kept_oofs: list[np.ndarray] = []
    for name, op in oof_candidates.items():
        if not np.all(np.isfinite(op[ev_idx])):
            continue
        err = selection_error(kind, y_arr[ev_idx], op[ev_idx])
        if np.isfinite(err) and err < base_err - 1e-6:
            kept_names.append(name)
            kept_oofs.append(op)
    if not kept_names:
        return Level2StackState(), base_oof

    l2_oof_avg = _l2_combine_space(kept_oofs, kind, n_cls)
    best_a, best_e = 0.0, base_err
    best_pred = base_oof
    check_bin_auc = (kind == "binary") and (len(np.unique(y_arr[ev_idx])) >= 2)
    for a in cand_alphas:
        cand = combine_preds([base_oof, l2_oof_avg], np.array([1.0 - a, a], dtype=np.float64), kind)
        e = selection_error(kind, y_arr[ev_idx], cand[ev_idx])
        if not np.isfinite(e) or e >= best_e:
            continue
        if check_bin_auc:
            auc_c = float(roc_auc_score(y_arr[ev_idx], np.clip(cand[ev_idx, 1], 1e-12, 1.0 - 1e-12)))
            if auc_c < base_auc - 0.0002:
                continue
        best_e, best_a, best_pred = e, a, cand

    gain = 100.0 * (base_err - best_e) / max(1e-12, base_err)
    if gain < eff_min_gain or best_a <= 0.0:
        return Level2StackState(alpha=0.0, oof_gain_pct=round(gain, 3)), base_oof

    state = Level2StackState(
        alpha=float(best_a),
        used_keys=sel_keys,
        raw_cols=raw_cols,
        active_learners=kept_names,
        lgb_models=lgb_models if "l2_lgb" in kept_names else [],
        xgb_models=xgb_models if "l2_xgb" in kept_names else [],
        lin_models=lin_models if "l2_lin" in kept_names else [],
        n_classes=int(n_cls),
        y_mu=float(y_mu),
        y_sd=float(y_sd),
        oof_gain_pct=round(gain, 3),
    )
    return state, (safe_reg(best_pred) if kind == "regression" else safe_probs(best_pred, n_cls))


def apply_level2_stacker(
    state: Level2StackState,
    preds_map: dict[str, np.ndarray],
    X_q_num: pd.DataFrame,
    base_pred: np.ndarray,
    kind: str,
) -> np.ndarray:
    """Apply fitted Level-2 stacker to test/query rows (strict B=1 == B=N parity)."""
    if state.alpha <= 0.0 or not state.active_learners:
        return base_pred
    if not all(k in preds_map for k in state.used_keys):
        return base_pred
    n_cls = int(state.n_classes)
    Z_full, Z_mod, base_margin = _l2_meta_features(
        preds_map, state.used_keys, base_pred, X_q_num, state.raw_cols, kind, n_cls, state.y_mu, state.y_sd,
    )
    learner_preds: list[np.ndarray] = []

    if "l2_lgb" in state.active_learners and state.lgb_models:
        if kind == "regression":
            d_avg = np.mean([np.asarray(m.predict(Z_full), dtype=np.float64).reshape(-1) for m in state.lgb_models], axis=0)
            learner_preds.append(safe_reg(base_margin + d_avg))
        elif kind == "binary":
            dl = np.mean([np.asarray(m.predict(Z_full, raw_score=True), dtype=np.float64).reshape(-1) for m in state.lgb_models], axis=0)
            p1 = expit(np.clip(base_margin + dl, -30.0, 30.0))
            learner_preds.append(safe_probs(np.column_stack([1.0 - p1, p1]), 2))
        else:
            dl = np.mean([np.asarray(m.predict(Z_full, raw_score=True), dtype=np.float64).reshape(-1, n_cls) for m in state.lgb_models], axis=0)
            learner_preds.append(safe_probs(softmax(base_margin + dl, axis=1), n_cls))

    if "l2_xgb" in state.active_learners and state.xgb_models:
        if kind == "regression":
            d_avg = np.mean([np.asarray(m.predict(Z_full), dtype=np.float64).reshape(-1) for m in state.xgb_models], axis=0)
            learner_preds.append(safe_reg(base_margin + d_avg))
        else:
            ps = [np.asarray(m.predict_proba(Z_full, base_margin=base_margin), dtype=np.float64) for m in state.xgb_models]
            learner_preds.append(_l2_combine_space(ps, kind, n_cls))

    if "l2_lin" in state.active_learners and state.lin_models:
        if kind == "regression":
            ps = [lm.predict(np.clip(sc.transform(Z_mod), -12.0, 12.0)) * state.y_sd + state.y_mu for sc, lm in state.lin_models]
            learner_preds.append(safe_reg(np.mean(ps, axis=0)))
        else:
            ps = [np.asarray(lm.predict_proba(np.clip(sc.transform(Z_mod), -12.0, 12.0)), dtype=np.float64) for sc, lm in state.lin_models]
            learner_preds.append(_l2_combine_space(ps, kind, n_cls))

    if not learner_preds:
        return base_pred
    l2_avg = _l2_combine_space(learner_preds, kind, n_cls)
    out = combine_preds([base_pred, l2_avg], np.array([1.0 - state.alpha, state.alpha], dtype=np.float64), kind)
    return safe_reg(out) if kind == "regression" else safe_probs(out, n_cls)
