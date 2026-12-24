"""Omni-Neon V6.1 - Universal Right-Censored Survival Ceiling Engine.

Implements ALL 6 orthogonal 2026 tabular survival paradigms directly optimizing
Harrell's & Uno's IPCW Concordance Index with zero outer-fold leakage and exact
row-independent B=1 == B=N serving parity:

  1. Censoring-Exact Targets & Dual Metrics:
     - Exact O(N log N) Fenwick-tree Harrell's C-index & Uno's IPCW C-index.
     - Exact O(N log N) Infinitesimal Jackknife RMST Pseudo-Observations (SurvFM, arXiv:2607.09577),
       Kaplan-Meier Risk, Nelson-Aalen Martingale, and Buckley-James -E[log T | T > C]
       (all strictly fold-local, zero ES/outer leakage).
  2. Convex Semiparametric & RKHS Kernel Rankers (pure NumPy/SciPy, <1ms serve):
     - Exact Breslow L2-Penalized CoxPH (`cox_ridge`) with internal ES L2 selection.
     - Degree-2 Polynomial RKHS Smooth Pairwise Harrell's C Ranker (`rkhs_poly2`, `rkhs_gap`)
       with automatic Nystrom (M=512) low-rank Cox transition above N=2000 (<128 MiB cap).
     - Quadratic B-Spline + Linear Smooth Pairwise Ranker (`spline_pair`).
  3. Proper Non-Proportional Hazards & Censoring-Exact Estimators:
     - Adaptive-Quantile Multi-Horizon IPCW Classifiers (`ipcw_lgb`, `ipcw_cat`) with Z3-verified
       clamped KM censoring weights 1 / max(0.15, G(min(T, h))) in [1.0, 6.67].
     - Person-Period Discrete-Time Interval Hazard (`dischaz_cat`, proper right-censored likelihood
       -> exact survival curve S(t_k|X) -> -RMST(X)).
  4. Parametric Multi-Distribution AFT, Boosted Cox & Bagged Martingale Trees:
     - Multi-depth XGBoost CoxPH (`xgb_cox`) & Multi-Distribution XGBoost AFT (`xgb_aft`: normal/logistic/extreme).
     - Single torch/OpenMP-free CatBoost subprocess: `cb_cox`, multi-scale `cb_aft_multi` (Normal + Logistic),
       `cb_km`, `cb_bj`, `ipcw_cat`, `dischaz_cat`.
     - LightGBM KM/BJ + ExtraTrees Nelson-Aalen Martingale (`et_mart`) + IPCW-calibrated CIBMTR 2-Stage Merge.
  5. Zero-Leakage Cosine-SWA Residual Neural Pairwise Survival (`nn_pair`, pure NumPy serve).
  6. Zero-MB Bundled Tabular Foundation Models for Survival (when weights_dir is supplied, N <= 8000):
     - Commercial-safe (`simple`/`balanced`/`commercial`): Kumo-Medium, TabSil-1.5, TabICLv2
       trained on SurvFM RMST pseudo-observations + Martingale/BJ + Multi-Horizon IPCW.
     - Research-only (`research`/`best`): + TabPFN-3.5 (strictly gated by edition == "research").
  7. Stratified Bootstrap Probit-Space Caruana Blending with Z3-proven row-independent OOF-quantile
     Probit mapping (`_apply_probit_ref`, exact B=1 == B=N parity).
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import norm, rankdata

from .features import UniversalSchemaCleaner, apply_numeric_freq_state, encode_numeric_freq, normalize_frame_columns
from .hardware import describe_plan, make_run_plan, release_cuda
from .integrity import check_finite_matrix, make_cv_splits, make_single_val_split, offline_guard, safe_reg


# =============================================================================
# 1. EXACT METRICS, IPCW CENSORING CURVE & O(N log N) SURVIVAL TARGETS
# =============================================================================
def harrell_c_index(event_times: np.ndarray, risk_scores: np.ndarray, event_observed: np.ndarray) -> float:
    """Exact O(N log N) Fenwick-tree Harrell's concordance index (higher risk_score = earlier event = higher risk)."""
    t = np.asarray(event_times, dtype=np.float64).reshape(-1)
    r = np.asarray(risk_scores, dtype=np.float64).reshape(-1)
    e = np.asarray(event_observed, dtype=np.int64).reshape(-1)
    ok = np.isfinite(t) & np.isfinite(r)
    t, r, e = t[ok], r[ok], e[ok]
    n = len(t)
    if n < 2:
        return 0.0
    _, rk0 = np.unique(r, return_inverse=True)
    rk = (rk0 + 1).tolist()
    m = int(rk0.max()) + 1
    bit = [0] * (m + 1)
    freq = [0] * (m + 1)
    total = 0

    def _add(idx: int) -> None:
        freq[idx] += 1
        i = idx
        while i <= m:
            bit[i] += 1
            i += i & -i

    def _sum(idx: int) -> int:
        s = 0
        i = idx
        while i > 0:
            s += bit[i]
            i -= i & -i
        return s

    order = np.lexsort((e, -t))
    t_list = t.tolist()
    e_list = e.tolist()
    conc = 0.0
    perm = 0.0
    pos = 0
    while pos < n:
        cur_t = t_list[order[pos]]
        end = pos + 1
        while end < n and t_list[order[end]] == cur_t:
            end += 1
        ev_indices: list[int] = []
        other_indices: list[int] = []
        for k in range(pos, end):
            idx = int(order[k])
            if e_list[idx] == 1:
                ev_indices.append(idx)
            elif e_list[idx] == 0:
                _add(rk[idx])
                total += 1
            else:
                other_indices.append(idx)
        for idx in ev_indices:
            if total > 0:
                rv = rk[idx]
                perm += float(total)
                conc += float(_sum(rv - 1)) + 0.5 * float(freq[rv])
        for idx in ev_indices:
            _add(rk[idx])
            total += 1
        for idx in other_indices:
            _add(rk[idx])
            total += 1
        pos = end
    return conc / max(1.0, perm)


def censor_survival_km(
    ref_times: np.ndarray,
    ref_events: np.ndarray,
    query_times: np.ndarray,
    *,
    g_min: float = 0.15,
) -> np.ndarray:
    """Kaplan-Meier censoring survival G(t-) fitted strictly on (ref_times, ref_events), clamped to [g_min, 1.0]."""
    t = np.asarray(ref_times, dtype=np.float64).reshape(-1)
    e = np.asarray(ref_events, dtype=np.int64).reshape(-1)
    q = np.asarray(query_times, dtype=np.float64).reshape(-1)
    if len(t) == 0:
        return np.ones(len(q), dtype=np.float64)
    uniq_t, inv, cnts = np.unique(t, return_inverse=True, return_counts=True)
    at_risk = np.cumsum(cnts[::-1])[::-1].astype(np.float64)
    cens = np.bincount(inv, weights=(e == 0).astype(np.float64))
    haz = np.clip(cens / np.maximum(1.0, at_risk), 0.0, 1.0)
    surv_after = np.r_[1.0, np.cumprod(1.0 - haz)]
    g_vals = surv_after[np.searchsorted(uniq_t, q, side="left")]
    return np.clip(g_vals, float(max(1e-3, g_min)), 1.0)


def uno_c_index(
    ref_times: np.ndarray,
    ref_events: np.ndarray,
    eval_times: np.ndarray,
    risk_scores: np.ndarray,
    eval_events: np.ndarray,
    *,
    g_min: float = 0.15,
) -> float:
    """Exact O(N log N) Fenwick-tree Uno's IPCW C-index (unbiased under heavy right-censoring)."""
    t = np.asarray(eval_times, dtype=np.float64).reshape(-1)
    r = np.asarray(risk_scores, dtype=np.float64).reshape(-1)
    e = np.asarray(eval_events, dtype=np.int64).reshape(-1)
    ok = np.isfinite(t) & np.isfinite(r)
    t, r, e = t[ok], r[ok], e[ok]
    n = len(t)
    if n < 2 or int(np.sum(e == 1)) == 0:
        return 0.0
    g_ev = censor_survival_km(ref_times, ref_events, t, g_min=g_min)
    inv_g2 = 1.0 / (g_ev * g_ev)

    _, rk0 = np.unique(r, return_inverse=True)
    rk = (rk0 + 1).tolist()
    m = int(rk0.max()) + 1
    bit = [0] * (m + 1)
    freq = [0] * (m + 1)
    total = 0

    def _add(idx: int) -> None:
        freq[idx] += 1
        i = idx
        while i <= m:
            bit[i] += 1
            i += i & -i

    def _sum(idx: int) -> int:
        s = 0
        i = idx
        while i > 0:
            s += bit[i]
            i -= i & -i
        return s

    order = np.lexsort((e, -t))
    t_list = t.tolist()
    e_list = e.tolist()
    w_list = inv_g2.tolist()
    conc = 0.0
    perm = 0.0
    pos = 0
    while pos < n:
        cur_t = t_list[order[pos]]
        end = pos + 1
        while end < n and t_list[order[end]] == cur_t:
            end += 1
        ev_indices: list[int] = []
        other_indices: list[int] = []
        for k in range(pos, end):
            idx = int(order[k])
            if e_list[idx] == 1:
                ev_indices.append(idx)
            elif e_list[idx] == 0:
                _add(rk[idx])
                total += 1
            else:
                other_indices.append(idx)
        for idx in ev_indices:
            if total > 0:
                rv = rk[idx]
                wi = w_list[idx]
                perm += wi * float(total)
                conc += wi * (float(_sum(rv - 1)) + 0.5 * float(freq[rv]))
        for idx in ev_indices:
            _add(rk[idx])
            total += 1
        for idx in other_indices:
            _add(rk[idx])
            total += 1
        pos = end
    return conc / max(1e-12, perm)


def rmst_pseudo_risk(
    times: np.ndarray,
    events: np.ndarray,
    *,
    tau: float | None = None,
) -> np.ndarray:
    """Exact O(N log N) Infinitesimal Jackknife RMST pseudo-observations (SurvFM, arXiv:2607.09577), negated.

    Returns higher values = earlier event = higher risk (aligned with Harrell's C-index sign).
    Matches Andersen & Pohar Perme (2010) / exact leave-one-out KM RMST jackknife without O(N^2) loops.
    """
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    e = np.asarray(events, dtype=np.int64).reshape(-1)
    n = len(t)
    if n < 2:
        return np.zeros(n, dtype=np.float32)
    ev_t = t[e == 1]
    if len(ev_t) == 0:
        return np.zeros(n, dtype=np.float32)
    tau_v = float(tau) if (tau is not None and np.isfinite(tau) and tau > 0.0) else float(np.quantile(ev_t, 0.85))
    tau_v = max(tau_v, float(np.min(ev_t)))

    ut = np.unique(ev_t[ev_t <= tau_v])
    if len(ut) == 0:
        return np.zeros(n, dtype=np.float32)
    # Vectorized risk-set counts Y_k and event counts d_k at each event time t_k <= tau
    t_sorted = np.sort(t)
    Y = (n - np.searchsorted(t_sorted, ut, side="left")).astype(np.float64)
    ev_sorted = np.sort(ev_t)
    d = (np.searchsorted(ev_sorted, ut, side="right") - np.searchsorted(ev_sorted, ut, side="left")).astype(np.float64)

    surv = np.cumprod(1.0 - d / np.maximum(1.0, Y))
    # RMST integral: int_0^tau S(u) du = t_1*1 + sum_{k=1..K} S_k * (t_{k+1} - t_k)
    widths = np.diff(np.r_[ut, tau_v])
    full_rmst = float(ut[0]) + float(np.sum(surv * widths))
    # Remaining area A_k = int_{t_k}^tau S(u) du
    A = np.cumsum((surv * widths)[::-1])[::-1]

    # Exact IJ derivative d(RMST)/dw_i:
    #   + sum_{t_k <= min(T_i, tau)} A_k * d_k / (Y_k * max(1, Y_k - d_k))
    #   - [if E_i==1 and T_i <= tau at t_k] A_k / max(1, Y_k - d_k)
    denom = np.maximum(1.0, Y - d)
    surv_term = A * (d / (np.maximum(1.0, Y) * denom))
    prefix_surv = np.r_[0.0, np.cumsum(surv_term)]
    t_cap = np.minimum(t, tau_v)
    m_cnt = np.searchsorted(ut, t_cap, side="right")
    d_mu = prefix_surv[m_cnt].copy()

    ev_in = (e == 1) & (t <= tau_v)
    if np.any(ev_in):
        ev_pos = np.searchsorted(ut, t[ev_in], side="left")
        ev_pos = np.clip(ev_pos, 0, len(ut) - 1)
        d_mu[ev_in] -= A[ev_pos] / denom[ev_pos]

    theta = full_rmst + float(n) * d_mu
    return (-theta).astype(np.float32)


def _make_surv_es_split(
    e_f: np.ndarray,
    *,
    frac: float = 0.15,
    seed: int = 42,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Carve a strictly fold-internal early-stopping split from survival train fold respecting groups & time_order."""
    n = len(e_f)
    if n < 60:
        return None
    n_es = max(12, min(2_000, int(round(n * float(frac)))))
    if n_es >= n // 2:
        return None
    ei = np.asarray(e_f, dtype=np.int64)
    has_g = groups is not None
    has_t = time_order is not None
    if has_g and (len(groups) != n or len(np.unique(np.asarray(groups).astype(str))) < 2):
        return None
    if has_t:
        t_chk = np.asarray(time_order, dtype=np.float64)
        if len(t_chk) != n or np.any(np.isnan(t_chk)) or np.any(np.isposinf(t_chk)):
            return None
        if len(np.unique(t_chk[np.isfinite(t_chk)])) < 2:
            return None
    if has_g or has_t:
        eff_frac = min(0.30, max(12.0 / float(n), float(n_es) / float(n)))
        g_arr = np.asarray(groups).astype(str) if has_g else None
        t_arr = np.asarray(time_order, dtype=np.float64) if has_t else None
        try:
            tr_i, es_i = make_single_val_split(
                n, ei, "binary", 2, test_size=eff_frac,
                groups=g_arr, time_order=t_arr, seed=int(seed),
            )
        except Exception:
            return None
        if t_arr is not None and len(es_i) > 0:
            t_min_es = float(np.min(t_arr[es_i]))
            if not np.isfinite(t_min_es):
                return None
            if len(tr_i) > 0 and not (float(np.max(t_arr[tr_i])) < t_min_es):
                tr_i = tr_i[t_arr[tr_i] < t_min_es]
        if len(tr_i) < 20 or len(es_i) < 8 or len(es_i) >= n // 2:
            return None
        if g_arr is not None and not set(g_arr[tr_i]).isdisjoint(set(g_arr[es_i])):
            return None
        if t_arr is not None and not (np.max(t_arr[tr_i]) < np.min(t_arr[es_i])):
            return None
        if int(np.sum(ei[tr_i] == 1)) < 2 or int(np.sum(ei[es_i] == 1)) < 2:
            return None
        return np.sort(tr_i), np.sort(es_i)
    uniq, cnts = np.unique(ei, return_counts=True)
    if len(uniq) >= 2 and int(cnts.min()) >= 2:
        try:
            from sklearn.model_selection import StratifiedShuffleSplit
            tr_i, es_i = next(
                StratifiedShuffleSplit(n_splits=1, test_size=n_es, random_state=int(seed)).split(np.zeros(n), ei)
            )
            if int(np.sum(ei[tr_i] == 1)) >= 2 and int(np.sum(ei[es_i] == 1)) >= 2:
                return np.sort(tr_i), np.sort(es_i)
        except Exception:
            pass
    perm = np.random.default_rng(int(seed)).permutation(n)
    es_i = np.sort(perm[:n_es])
    tr_i = np.sort(perm[n_es:])
    if int(np.sum(ei[tr_i] == 1)) < 2 or int(np.sum(ei[es_i] == 1)) < 2:
        return None
    return tr_i, es_i


def survival_targets_from_ref(
    ref_times: np.ndarray,
    ref_events: np.ndarray,
    q_times: np.ndarray,
    q_events: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate KM/NA/BJ survival targets on (q_times, q_events) using curves fitted strictly on ref (zero ES leak)."""
    t = np.asarray(ref_times, dtype=np.float64).reshape(-1)
    e = np.asarray(ref_events, dtype=np.int64).reshape(-1)
    qt = np.asarray(q_times, dtype=np.float64).reshape(-1)
    qe = np.asarray(q_events, dtype=np.int64).reshape(-1)
    if len(t) == 0:
        z0 = np.zeros(len(qt), dtype=np.float32)
        return z0, z0.copy(), z0.copy()
    # Vectorized O(N log N) Kaplan-Meier, Nelson-Aalen, and Buckley-James curves
    uniq_t, inv, cnts = np.unique(t, return_inverse=True, return_counts=True)
    at_risk = np.cumsum(cnts[::-1])[::-1].astype(np.float64)
    d_cnt = np.bincount(inv, weights=(e == 1).astype(np.float64), minlength=len(uniq_t))
    haz = np.where(at_risk > 0.0, d_cnt / np.maximum(1.0, at_risk), 0.0)
    s_vals = np.cumprod(1.0 - np.clip(haz, 0.0, 1.0))
    h_vals = np.cumsum(haz)
    prev_s = np.r_[1.0, s_vals[:-1]]
    jump_p = np.maximum(0.0, prev_s - s_vals)

    log_ut = np.log(np.maximum(1e-6, uniq_t))
    tail_log_t = math.log(max(1e-6, float(uniq_t[-1]) * 1.25))
    tail_mass = max(0.0, float(s_vals[-1]))
    # Strict suffix sum: sum_{m > k} jump_p[m] * log_ut[m]
    prod_jl = jump_p * log_ut
    suf_jl = np.r_[np.cumsum(prod_jl[::-1])[::-1][1:], 0.0]
    bj_vals = np.where(s_vals <= 1e-8, log_ut, (suf_jl + tail_mass * tail_log_t) / np.maximum(1e-8, s_vals))
    bj_before = float(np.sum(prod_jl)) + tail_mass * tail_log_t

    pos = np.searchsorted(uniq_t, qt, side="right") - 1
    s_arr = np.where(pos >= 0, s_vals[np.maximum(0, pos)], 1.0)
    h_arr = np.where(pos >= 0, h_vals[np.maximum(0, pos)], 0.0)
    bj_c_arr = np.where(pos >= 0, bj_vals[np.maximum(0, pos)], bj_before)
    km_risk = np.where(qe == 1, s_arr, 0.5 * s_arr)
    na_mart = qe.astype(np.float64) - h_arr
    exp_log_t = np.where(qe == 1, np.log(np.maximum(1e-6, qt)), bj_c_arr)
    bj_risk = -exp_log_t
    return km_risk.astype(np.float32), na_mart.astype(np.float32), bj_risk.astype(np.float32)


def survival_targets(times: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold-local Kaplan-Meier Risk, Nelson-Aalen Martingale Residual, and Buckley-James -E[log T | T > C]."""
    return survival_targets_from_ref(times, events, times, events)


def _select_ipcw_horizons(t_tr: np.ndarray, e_tr: np.ndarray, n_horizons: int = 6, min_g: float = 0.20) -> list[float]:
    """Strictly fold-local adaptive event-time horizons where censoring survival G(h) >= min_g."""
    t = np.asarray(t_tr, dtype=np.float64)
    e = np.asarray(e_tr, dtype=np.int64)
    ev_t = t[e == 1]
    if len(ev_t) < 16:
        return []
    qs = np.linspace(0.15, 0.88, max(3, int(n_horizons)))
    cands = np.unique(np.quantile(ev_t, qs))
    g_cands = censor_survival_km(t, e, cands, g_min=0.05)
    min_cnt = max(8, min(20, int(len(ev_t) * 0.06)))
    horizons: list[float] = []
    for h, g_h in zip(cands, g_cands):
        if g_h < min_g:
            continue
        n_pos = int(np.sum((e == 1) & (t < h)))
        n_neg = int(np.sum(t >= h))
        if n_pos >= min_cnt and n_neg >= min_cnt:
            if not horizons or abs(float(h) - horizons[-1]) > 1e-6 * max(1.0, abs(float(h))):
                horizons.append(float(h))
    if not horizons:
        h_med = float(np.median(ev_t))
        if int(np.sum((e == 1) & (t < h_med))) >= 4 and int(np.sum(t >= h_med)) >= 4:
            horizons.append(h_med)
    return horizons


def _select_discrete_bins(t_tr: np.ndarray, e_tr: np.ndarray, n_bins: int = 8) -> np.ndarray:
    """Adaptive event-density time bin edges [0, b1, ..., bK] strictly from training fold."""
    ev_t = np.asarray(t_tr, dtype=np.float64)[np.asarray(e_tr, dtype=np.int64) == 1]
    if len(ev_t) < 20:
        return np.array([], dtype=np.float64)
    k = min(int(n_bins), max(3, len(ev_t) // 18))
    qs = np.linspace(1.0 / k, 0.92, k)
    edges = np.unique(np.quantile(ev_t, qs))
    edges = edges[edges > 0.0]
    if len(edges) < 2:
        return np.array([], dtype=np.float64)
    return np.r_[0.0, edges].astype(np.float64)


# =============================================================================
# 2. ROW-INDEPENDENT PROBIT / RANK-Z CALIBRATION (Z3-PROVEN B=1 == B=N PARITY)
# =============================================================================
def _rank_z(a: np.ndarray) -> np.ndarray:
    x = np.asarray(a, dtype=np.float64)
    mu, sd = float(np.mean(x)), float(max(1e-9, np.std(x)))
    z = np.clip((x - mu) / sd, -4.5, 4.5)
    r = (rankdata(x) - 0.5) / max(1, len(x))
    return 0.5 * z + 0.5 * ((r - 0.5) * 3.4641)


def _apply_rank_z_ref(x: np.ndarray, mu: float, sd: float, ref_q: np.ndarray | None) -> np.ndarray:
    """Legacy V6.0.0 row-independent Rank+Z scaling against training OOF quantiles."""
    arr = np.asarray(x, dtype=np.float64)
    z_t = np.clip((arr - mu) / max(1e-9, sd), -4.5, 4.5)
    if ref_q is None or len(ref_q) < 2:
        return z_t
    q = np.asarray(ref_q, dtype=np.float64)
    nq = len(q)
    pct = 0.5 * (np.searchsorted(q, arr, side="left") + np.searchsorted(q, arr, side="right")) / nq
    pct = np.clip(pct, 0.5 / nq, 1.0 - 0.5 / nq)
    r_t = (pct - 0.5) * 3.4641
    return 0.5 * z_t + 0.5 * r_t


def _apply_probit_ref(x: np.ndarray, ref_q: np.ndarray) -> np.ndarray:
    """Row-independent OOF-quantile Probit (Normal-Score) calibration (Z3 proof_1797893372_b27d12)."""
    arr = np.asarray(x, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1e12, neginf=-1e12)
    q = np.asarray(ref_q, dtype=np.float64)
    nq = len(q)
    if nq < 2:
        return np.zeros_like(arr, dtype=np.float64)
    pct = 0.5 * (np.searchsorted(q, arr, side="left") + np.searchsorted(q, arr, side="right")) / float(nq)
    pct = np.clip(pct, 1e-3, 1.0 - 1e-3)
    return norm.ppf(pct).astype(np.float64)


# =============================================================================
# 3. PARADIGM 1: RANK-GAUSS PREP + CONVEX COX / RKHS / NYSTROM / SPLINE RANKERS
# =============================================================================
class _ProbitFeatureScaler:
    """Fold-local median fill + 1/99% clip + Rank-Gauss for continuous cols (>10 unique) + standardize."""
    def fit(self, X_np: np.ndarray) -> "_ProbitFeatureScaler":
        X = np.asarray(X_np, dtype=np.float64)
        n, p = X.shape
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(X, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Z = np.where(np.isfinite(X), X, med[None, :])
        lo = np.quantile(Z, 0.01, axis=0)
        hi = np.quantile(Z, 0.99, axis=0)
        Z = np.clip(Z, lo[None, :], hi[None, :])
        rg_maps: dict[int, np.ndarray] = {}
        for j in range(p):
            col = Z[:, j]
            if len(np.unique(col)) > 10:
                sv = np.sort(col)
                # Store compact quantile grid (<=512 pts) for O(1) memory serialization
                grid = sv if len(sv) <= 512 else np.quantile(sv, np.linspace(0.0, 1.0, 512))
                rg_maps[j] = grid.astype(np.float64)
                r = 0.5 * (np.searchsorted(grid, col, side="left") + np.searchsorted(grid, col, side="right"))
                Z[:, j] = norm.ppf(np.clip((r + 0.5) / (len(grid) + 1.0), 1e-4, 1.0 - 1e-4))
        mu = np.mean(Z, axis=0)
        sd = np.std(Z, axis=0)
        keep = sd > 1e-8
        if not np.any(keep):
            keep[0] = True
        self.med = med.astype(np.float64)
        self.lo = lo.astype(np.float64)
        self.hi = hi.astype(np.float64)
        self.rg_maps = rg_maps
        self.mu = mu[keep].astype(np.float64)
        self.sd = np.where(sd[keep] > 1e-8, sd[keep], 1.0).astype(np.float64)
        self.keep = keep
        return self

    def transform(self, X_np: np.ndarray) -> np.ndarray:
        X = np.asarray(X_np, dtype=np.float64)
        Z = np.where(np.isfinite(X), X, self.med[None, :])
        Z = np.clip(Z, self.lo[None, :], self.hi[None, :])
        for j, grid in self.rg_maps.items():
            col = Z[:, j]
            r = 0.5 * (np.searchsorted(grid, col, side="left") + np.searchsorted(grid, col, side="right"))
            Z[:, j] = norm.ppf(np.clip((r + 0.5) / (len(grid) + 1.0), 1e-4, 1.0 - 1e-4))
        Zk = Z[:, self.keep]
        out = (Zk - self.mu[None, :]) / self.sd[None, :]
        return np.ascontiguousarray(np.clip(np.nan_to_num(out, nan=0.0, posinf=4.5, neginf=-4.5), -4.5, 4.5), dtype=np.float64)


def _solve_breslow_cox_l2(Z: np.ndarray, T: np.ndarray, E: np.ndarray, l2: float) -> np.ndarray:
    """Exact O(N log N) Breslow partial-likelihood L2-penalized CoxPH solver."""
    o = np.argsort(-T, kind="stable")
    Zo, to, eo = Z[o], T[o], E[o].astype(np.float64)
    last = np.searchsorted(-to, -to, side="right") - 1
    ne = max(1.0, float(eo.sum()))
    n = len(to)

    def _obj(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(Zo @ beta, -30.0, 30.0)
        eta = eta - float(np.max(eta))
        w = np.exp(eta)
        s0 = np.cumsum(w)[last]
        ll = float(np.sum(eo * (eta - np.log(np.maximum(1e-30, s0)))))
        a = np.zeros(n, dtype=np.float64)
        np.add.at(a, last, eo / np.maximum(1e-30, s0))
        H = np.cumsum(a[::-1])[::-1]
        grad = -(Zo.T @ (eo - w * H)) / ne + l2 * beta
        return float(-ll / ne + 0.5 * l2 * float(beta @ beta)), grad

    res = minimize(_obj, np.zeros(Z.shape[1], dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    return np.asarray(res.x, dtype=np.float64)


class _CoxRidgeModel:
    """Exact Breslow L2-Penalized CoxPH with strictly internal ES L2 selection."""
    def __init__(self, l2_grid: tuple[float, ...] = (0.15, 0.75, 2.5, 8.0)):
        self.l2_grid = l2_grid
        self.beta = np.zeros(1, dtype=np.float64)
        self.best_l2 = 1.0

    def fit(
        self,
        Z_full: np.ndarray,
        T_full: np.ndarray,
        E_full: np.ndarray,
        *,
        in_tr: np.ndarray | None = None,
        in_es: np.ndarray | None = None,
    ) -> "_CoxRidgeModel":
        best_l2 = 1.0
        if in_tr is not None and in_es is not None and len(in_es) >= 12 and int(np.sum(E_full[in_es] == 1)) >= 3:
            best_c = -1.0
            for l2 in self.l2_grid:
                b = _solve_breslow_cox_l2(Z_full[in_tr], T_full[in_tr], E_full[in_tr], l2)
                c = harrell_c_index(T_full[in_es], Z_full[in_es] @ b, E_full[in_es])
                if c > best_c:
                    best_c, best_l2 = c, l2
        self.best_l2 = float(best_l2)
        self.beta = _solve_breslow_cox_l2(Z_full, T_full, E_full, self.best_l2)
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        return (np.asarray(Z, dtype=np.float64) @ self.beta).astype(np.float64)


class _RKHSSurvivalRanker:
    """Degree-2 Polynomial / RBF RKHS Survival Ranker with automatic Nystrom M=512 scaling for N > max_exact_n.

    - N <= max_exact_n (default 2000): Exact centered Gram eigendecomposition + Smooth Pairwise Harrell's C loss.
    - N >  max_exact_n: Low-rank Nystrom landmarks (M <= 512) + Exact O(N log N) Breslow Cox partial likelihood.
      Z3-proven memory bound <= 128 MiB for N <= 30,000 (proof_1797893372_72affb), exact B=1 == B=N parity.
    """
    def __init__(
        self,
        *,
        mode: str = "uniform",
        c_poly: float = 0.30,
        l2: float = 0.015,
        max_exact_n: int = 2000,
        nystrom_m: int = 512,
        seed: int = 42,
    ):
        self.mode = mode
        self.c_poly = float(c_poly)
        self.l2 = float(l2)
        self.max_exact_n = int(max_exact_n)
        self.nystrom_m = int(nystrom_m)
        self.seed = int(seed)
        self.is_nystrom = False

    def _gram(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        p = max(1, A.shape[1])
        if self.mode == "lin+rbf":
            return (A @ B.T) / p + 0.5 * np.exp(-0.25 * cdist(A, B, "sqeuclidean") / p)
        lin = (A @ B.T) / p
        return lin + self.c_poly * (lin * lin)

    def fit(
        self,
        Z: np.ndarray,
        T: np.ndarray,
        E: np.ndarray,
        *,
        in_tr: np.ndarray | None = None,
        in_es: np.ndarray | None = None,
    ) -> "_RKHSSurvivalRanker":
        Z = np.asarray(Z, dtype=np.float64)
        T = np.asarray(T, dtype=np.float64)
        E = np.asarray(E, dtype=np.int64)
        n = len(Z)

        if n > self.max_exact_n:
            # Bounded-memory Nystrom low-rank RKHS + exact O(N log N) Breslow Cox partial likelihood
            self.is_nystrom = True
            rng = np.random.default_rng(self.seed)
            m = min(self.nystrom_m, n)
            idx_lm = np.sort(rng.choice(n, size=m, replace=False))
            self.Z_lm = Z[idx_lm].copy()
            K_mm = self._gram(self.Z_lm, self.Z_lm)
            w_eig, V = np.linalg.eigh(K_mm)
            keep = w_eig > max(1e-10, float(w_eig[-1]) * 1e-6)
            if not np.any(keep):
                self.proj = np.zeros((m, 1), dtype=np.float64)
                self.phi_mu = np.zeros(1, dtype=np.float64)
                self.w_nys = np.zeros(1, dtype=np.float64)
                return self
            self.proj = V[:, keep] / np.sqrt(w_eig[keep])[None, :]
            Phi = self._gram(Z, self.Z_lm) @ self.proj
            self.phi_mu = Phi.mean(axis=0)
            Phi_c = Phi - self.phi_mu[None, :]
            best_l2 = max(self.l2, 0.05)
            if in_tr is not None and in_es is not None and len(in_es) >= 12 and int(np.sum(E[in_es] == 1)) >= 3:
                best_c = -1.0
                for cand_l2 in (0.05, 0.25, 1.0):
                    w_try = _solve_breslow_cox_l2(Phi_c[in_tr], T[in_tr], E[in_tr], cand_l2)
                    c_try = harrell_c_index(T[in_es], Phi_c[in_es] @ w_try, E[in_es])
                    if c_try > best_c:
                        best_c, best_l2 = c_try, cand_l2
            self.w_nys = _solve_breslow_cox_l2(Phi_c, T, E, best_l2)
            return self

        self.is_nystrom = False
        self.Z_tr = Z.copy()
        K = self._gram(Z, Z)
        self.k_col_mean = K.mean(axis=0)
        self.k_mean = float(K.mean())
        Kc = K - self.k_col_mean[None, :] - self.k_col_mean[:, None] + self.k_mean
        w_eig, V = np.linalg.eigh(Kc)
        keep = w_eig > max(1e-12, float(w_eig[-1]) * 1e-7)
        if not np.any(keep):
            self.alpha = np.zeros(n, dtype=np.float64)
            return self
        Phi = V[:, keep] * np.sqrt(w_eig[keep])[None, :]
        B = V[:, keep] / np.sqrt(w_eig[keep])[None, :]

        def _fit_pairwise_on(Phi_sub: np.ndarray, T_sub: np.ndarray, E_sub: np.ndarray, l2_v: float) -> np.ndarray:
            ns = len(T_sub)
            ok = ((T_sub[:, None] < T_sub[None, :]) | ((T_sub[:, None] == T_sub[None, :]) & (E_sub[None, :] == 0))) & (E_sub[:, None] == 1)
            i_idx, j_idx = np.where(ok)
            if len(i_idx) == 0:
                return np.zeros(Phi_sub.shape[1], dtype=np.float64)
            if self.mode == "gap":
                gap = np.maximum(np.log(np.maximum(T_sub[j_idx], 1e-6) / np.maximum(T_sub[i_idx], 1e-6)), 1e-3)
                pw = gap ** 0.35
            else:
                pw = np.ones(len(i_idx), dtype=np.float64)
            pw = pw / float(pw.sum())

            def _obj(b: np.ndarray) -> tuple[float, np.ndarray]:
                s = np.clip(Phi_sub @ b, -30.0, 30.0)
                d = s[j_idx] - s[i_idx]
                g = pw * expit(d)
                ng = np.bincount(j_idx, g, minlength=ns) - np.bincount(i_idx, g, minlength=ns)
                return float(np.sum(pw * np.logaddexp(0.0, d)) + 0.5 * l2_v * float(b @ b)), Phi_sub.T @ ng + l2_v * b

            return minimize(_obj, np.zeros(Phi_sub.shape[1], dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 250}).x

        # Scale baseline L2 mildly with sqrt(n/500) and tune strictly on internal ES split when available
        base_l2 = self.l2 * math.sqrt(max(1.0, float(n) / 500.0))
        eff_l2 = base_l2
        if in_tr is not None and in_es is not None and len(in_es) >= 12 and int(np.sum(E[in_es] == 1)) >= 3 and n <= 1200:
            # Strict internal ES: fit Gram basis ONLY on Z[in_tr] to avoid any ES unsupervised leak
            K_tr = self._gram(Z[in_tr], Z[in_tr])
            km_tr = K_tr.mean(axis=0)
            kmm_tr = float(K_tr.mean())
            Kc_tr = K_tr - km_tr[None, :] - km_tr[:, None] + kmm_tr
            we_tr, V_tr = np.linalg.eigh(Kc_tr)
            kp_tr = we_tr > max(1e-12, float(we_tr[-1]) * 1e-7)
            if np.any(kp_tr):
                Phi_tr = V_tr[:, kp_tr] * np.sqrt(we_tr[kp_tr])[None, :]
                B_tr = V_tr[:, kp_tr] / np.sqrt(we_tr[kp_tr])[None, :]
                K_es = self._gram(Z[in_es], Z[in_tr])
                Kc_es = K_es - K_es.mean(axis=1, keepdims=True) - km_tr[None, :] + kmm_tr
                best_c = -1.0
                for mult in (0.25, 1.0, 4.0):
                    cand_l2 = base_l2 * mult
                    sol_t = _fit_pairwise_on(Phi_tr, T[in_tr], E[in_tr], cand_l2)
                    p_es = Kc_es @ (B_tr @ sol_t)
                    c_es = harrell_c_index(T[in_es], p_es, E[in_es])
                    if c_es > best_c:
                        best_c, eff_l2 = c_es, cand_l2

        sol = _fit_pairwise_on(Phi, T, E, eff_l2)
        self.alpha = (B @ sol).astype(np.float64)
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        if self.is_nystrom:
            Phi = (self._gram(Z, self.Z_lm) @ self.proj) - self.phi_mu[None, :]
            return (Phi @ self.w_nys).astype(np.float64)
        K = self._gram(Z, self.Z_tr)
        # Note: row-wise centering (K - K.mean(1)) depends only on query row vs training support Z_tr -> exact B=1 == B=N!
        Kc = K - K.mean(axis=1, keepdims=True) - self.k_col_mean[None, :] + self.k_mean
        return (Kc @ self.alpha).astype(np.float64)


class _SplinePairwiseModel:
    """Quadratic B-Spline (top target-correlated continuous features) + Linear Smooth Pairwise / Cox Ranker."""
    def __init__(self, l2: float = 2.0, max_spline_cols: int = 16, max_exact_n: int = 2000):
        self.l2 = float(l2)
        self.max_spline_cols = int(max_spline_cols)
        self.max_exact_n = int(max_exact_n)

    def _xform(self, Z: np.ndarray, fit: bool = False, target_ref: np.ndarray | None = None) -> np.ndarray:
        from sklearn.preprocessing import SplineTransformer
        if fit:
            uniq_cnts = np.array([len(np.unique(Z[:, j])) for j in range(Z.shape[1])])
            cand = np.where(uniq_cnts > 10)[0]
            if len(cand) > self.max_spline_cols:
                if target_ref is not None and len(target_ref) == len(Z):
                    zc = Z[:, cand] - np.mean(Z[:, cand], axis=0, keepdims=True)
                    yc = (np.asarray(target_ref, dtype=np.float64) - float(np.mean(target_ref)))[:, None]
                    den = np.sqrt(np.maximum(1e-12, np.sum(zc * zc, axis=0)) * max(1e-12, float(np.sum(yc * yc))))
                    scores = np.abs(np.sum(zc * yc, axis=0)) / den
                    scores = np.nan_to_num(scores, nan=0.0)
                else:
                    scores = np.std(Z[:, cand], axis=0)
                order = cand[np.argsort(-scores)[: self.max_spline_cols]]
                self.sc_idx = sorted(int(i) for i in order)
            else:
                self.sc_idx = [int(i) for i in cand]
            if self.sc_idx:
                self.sp = SplineTransformer(n_knots=4, degree=2, include_bias=False)
                S = self.sp.fit_transform(Z[:, self.sc_idx])
                self.s_mu = S.mean(axis=0)
                self.s_sd = np.where(S.std(axis=0) > 1e-6, S.std(axis=0), 1.0)
            else:
                self.sp = None
        if self.sp is None or not self.sc_idx:
            return np.ascontiguousarray(Z, dtype=np.float64)
        S = (self.sp.transform(Z[:, self.sc_idx]) - self.s_mu[None, :]) / self.s_sd[None, :]
        return np.ascontiguousarray(np.hstack([Z, 0.5 * S]), dtype=np.float64)

    def fit(
        self,
        Z: np.ndarray,
        T: np.ndarray,
        E: np.ndarray,
        *,
        in_tr: np.ndarray | None = None,
        in_es: np.ndarray | None = None,
    ) -> "_SplinePairwiseModel":
        Z_a = np.asarray(Z, dtype=np.float64)
        T = np.asarray(T, dtype=np.float64)
        E = np.asarray(E, dtype=np.int64)

        def _solve_w(Wm: np.ndarray, Ts: np.ndarray, Es: np.ndarray, l2_v: float) -> np.ndarray:
            ns = len(Ts)
            if ns > self.max_exact_n:
                return _solve_breslow_cox_l2(Wm, Ts, Es, l2_v)
            ok = ((Ts[:, None] < Ts[None, :]) | ((Ts[:, None] == Ts[None, :]) & (Es[None, :] == 0))) & (Es[:, None] == 1)
            i_idx, j_idx = np.where(ok)
            if len(i_idx) == 0:
                return np.zeros(Wm.shape[1], dtype=np.float64)
            n_pairs = float(len(i_idx))

            def _obj(w: np.ndarray) -> tuple[float, np.ndarray]:
                s = np.clip(Wm @ w, -30.0, 30.0)
                d = s[j_idx] - s[i_idx]
                g = expit(d) / n_pairs
                ng = np.bincount(j_idx, g, minlength=ns) - np.bincount(i_idx, g, minlength=ns)
                return float(np.logaddexp(0.0, d).mean() + 0.5 * l2_v * float(w @ w)), Wm.T @ ng + l2_v * w

            return minimize(_obj, np.zeros(Wm.shape[1], dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x

        eff_l2 = self.l2
        if in_tr is not None and in_es is not None and len(in_es) >= 12 and int(np.sum(E[in_es] == 1)) >= 3:
            rmst_in = rmst_pseudo_risk(T[in_tr], E[in_tr])
            W_tr = self._xform(Z_a[in_tr], fit=True, target_ref=rmst_in)
            W_es = self._xform(Z_a[in_es], fit=False)
            best_c = -1.0
            for cand_l2 in (0.5, 2.0, 8.0):
                w_try = _solve_w(W_tr, T[in_tr], E[in_tr], cand_l2)
                c_try = harrell_c_index(T[in_es], W_es @ w_try, E[in_es])
                if c_try > best_c:
                    best_c, eff_l2 = c_try, cand_l2

        rmst_full = rmst_pseudo_risk(T, E)
        W_mat = self._xform(Z_a, fit=True, target_ref=rmst_full)
        self.w = _solve_w(W_mat, T, E, eff_l2)
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        return (self._xform(np.asarray(Z, dtype=np.float64), fit=False) @ self.w).astype(np.float64)


# =============================================================================
# 4. PARADIGM 2 & 3: MULTI-HORIZON IPCW LIGHTGBM + SINGLE-SUBPROCESS CATBOOST SUITE
# =============================================================================
class _LGBIPCWHorizons:
    """Leaf-wise LightGBM Adaptive-Quantile Multi-Horizon IPCW Survival Risk Estimator."""
    def __init__(self, threads: int = 4, seed: int = 42):
        self.threads = int(threads)
        self.seed = int(seed)
        self.models: list[Any] = []
        self.horizons: list[float] = []

    def fit(self, X_np: np.ndarray, T: np.ndarray, E: np.ndarray) -> "_LGBIPCWHorizons":
        import lightgbm as lgb
        self.horizons = _select_ipcw_horizons(T, E, n_horizons=6, min_g=0.20)
        self.models = []
        t_arr = np.asarray(T, dtype=np.float64)
        e_arr = np.asarray(E, dtype=np.int64)
        for hi, h in enumerate(self.horizons):
            prog = (e_arr == 1) & (t_arr < h)
            sel = prog | (t_arr >= h)
            y_h = prog[sel].astype(np.int64)
            if len(np.unique(y_h)) < 2 or len(y_h) < 20:
                continue
            g_w = censor_survival_km(t_arr, e_arr, np.minimum(t_arr[sel], h), g_min=0.15)
            w_h = 1.0 / g_w
            m = lgb.LGBMClassifier(
                n_estimators=180, num_leaves=8, max_depth=3, learning_rate=0.03,
                min_child_samples=max(10, min(30, len(y_h) // 25)),
                subsample=0.75, subsample_freq=1, colsample_bytree=0.55,
                reg_alpha=1.2, reg_lambda=8.0, random_state=self.seed + 13 * hi,
                n_jobs=self.threads, verbosity=-1,
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
                m.fit(X_np[sel], y_h, sample_weight=w_h)
            self.models.append(m)
        return self

    def predict(self, X_np: np.ndarray) -> np.ndarray:
        if not self.models:
            return np.zeros(len(X_np), dtype=np.float64)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
            ps = [np.asarray(m.predict_proba(X_np)[:, 1], dtype=np.float64) for m in self.models]
        return np.mean(ps, axis=0).astype(np.float64)


def _fit_survival_catboost_subprocess(
    Xf_full: np.ndarray,
    Xf_in: np.ndarray,
    Xes_np: np.ndarray | None,
    Xv_np: np.ndarray,
    Xt_np: np.ndarray,
    t_full: np.ndarray,
    e_full: np.ndarray,
    y_cox_in: np.ndarray,
    y_cox_es: np.ndarray | None,
    km_in: np.ndarray,
    km_es: np.ndarray | None,
    bj_in: np.ndarray,
    bj_es: np.ndarray | None,
    *,
    horizons: list[float],
    disc_bins: np.ndarray,
    threads: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any], list[str]]:
    """Run ALL survival CatBoost arms in ONE torch/OpenMP-free subprocess (zero OpenMP deadlock!).

    Trains:
      - `cb_cox`, `cb_km`, `cb_bj` (internal ES when available)
      - `cb_aft_multi` (multi-scale shallow depth=2..3 Normal + Logistic SurvivalAft on full fold)
      - `ipcw_cat` (adaptive multi-horizon IPCW classifiers with Z3-clamped weights [1, 6.67])
      - `dischaz_cat` (person-period discrete-time interval hazard -> exact -RMST integral)
    """
    has_es = (Xes_np is not None) and (y_cox_es is not None) and (km_es is not None) and (bj_es is not None)
    worker = (
        "import json, sys, numpy as np\n"
        "from pathlib import Path\n"
        "from catboost import CatBoostClassifier, CatBoostRegressor\n"
        "d = Path(sys.argv[1])\n"
        "cfg = json.loads((d/'cfg.json').read_text(encoding='utf-8'))\n"
        "Xf_full, Xf_in, Xv, Xt = np.load(d/'Xf_full.npy'), np.load(d/'Xf_in.npy'), np.load(d/'Xv.npy'), np.load(d/'Xt.npy')\n"
        "t_full, e_full = np.load(d/'t_full.npy'), np.load(d/'e_full.npy')\n"
        "has_es = bool(cfg.get('has_es'))\n"
        "Xes = np.load(d/'Xes.npy') if has_es else None\n"
        "th = int(cfg['threads']); sd = int(cfg['seed'])\n"
        "kw = dict(iterations=1000 if has_es else 320, learning_rate=0.025, depth=4, l2_leaf_reg=12.0, subsample=0.75, rsm=0.55, "
        "verbose=0, allow_writing_files=False, thread_count=th)\n"
        "if has_es:\n"
        "    kw['early_stopping_rounds'] = 65\n"
        "done = []; errs = []\n"
        "# 1. cb_cox, cb_km, cb_bj\n"
        "for key, loss_fn, fn_f, fn_es, off in (\n"
        "    ('cb_cox', 'Cox',  'y_cox_in.npy', 'y_cox_es.npy', 1),\n"
        "    ('cb_km',  'RMSE', 'km_in.npy',    'km_es.npy',    5),\n"
        "    ('cb_bj',  'RMSE', 'bj_in.npy',    'bj_es.npy',    11),\n"
        "):\n"
        "    try:\n"
        "        m = CatBoostRegressor(loss_function=loss_fn, random_seed=sd + off, **kw)\n"
        "        if has_es:\n"
        "            m.fit(Xf_in, np.load(d/fn_f), eval_set=(Xes, np.load(d/fn_es)))\n"
        "        else:\n"
        "            m.fit(Xf_in, np.load(d/fn_f))\n"
        "        np.save(d/f'pv_{key}.npy', np.asarray(m.predict(Xv), dtype=np.float64))\n"
        "        np.save(d/f'pt_{key}.npy', np.asarray(m.predict(Xt), dtype=np.float64))\n"
        "        m.save_model(str(d/f'{key}.cbm'))\n"
        "        done.append(key)\n"
        "    except Exception as ex:\n"
        "        errs.append(f'{key}: {ex}')\n"
        "# 2. cb_aft_multi: Multi-scale Normal + Logistic SurvivalAft (shallow depth=2, high reg)\n"
        "try:\n"
        "    y_aft = np.column_stack([t_full, np.where(e_full == 1, t_full, -1.0)])\n"
        "    aft_cfgs = [('Normal', 0.65, 2, 480, 25.0), ('Normal', 0.90, 2, 450, 28.0), ('Logistic', 0.75, 3, 400, 25.0)]\n"
        "    pvs_a, pts_a = [], []\n"
        "    for idx_a, (dist_n, sc_v, dep, iters, l2v) in enumerate(aft_cfgs):\n"
        "        ma = CatBoostRegressor(loss_function=f'SurvivalAft:dist={dist_n};scale={sc_v}', iterations=iters, depth=dep,\n"
        "                               learning_rate=0.022, l2_leaf_reg=l2v, rsm=0.45, subsample=0.75, random_seed=sd + 41 + idx_a,\n"
        "                               thread_count=th, verbose=0, allow_writing_files=False)\n"
        "        ma.fit(Xf_full, y_aft)\n"
        "        pvs_a.append(-np.asarray(ma.predict(Xv), dtype=np.float64))\n"
        "        pts_a.append(-np.asarray(ma.predict(Xt), dtype=np.float64))\n"
        "        ma.save_model(str(d/f'cb_aft_{idx_a}.cbm'))\n"
        "    np.save(d/'pv_cb_aft_multi.npy', np.mean(pvs_a, axis=0))\n"
        "    np.save(d/'pt_cb_aft_multi.npy', np.mean(pts_a, axis=0))\n"
        "    done.append('cb_aft_multi')\n"
        "except Exception as ex:\n"
        "    errs.append(f'cb_aft_multi: {ex}')\n"
        "# 3. ipcw_cat: Adaptive-Quantile Multi-Horizon IPCW Classifiers\n"
        "def _censor_g(t, e, q):\n"
        "    ut, inv, cnts = np.unique(t, return_inverse=True, return_counts=True)\n"
        "    ar = np.cumsum(cnts[::-1])[::-1].astype(float)\n"
        "    ce = np.bincount(inv, weights=(e == 0).astype(float))\n"
        "    sa = np.r_[1.0, np.cumprod(1.0 - np.clip(ce / np.maximum(1.0, ar), 0.0, 1.0))]\n"
        "    return np.clip(sa[np.searchsorted(ut, q, side='left')], 0.15, 1.0)\n"
        "horizons = [float(h) for h in cfg.get('horizons', [])]\n"
        "try:\n"
        "    pvs_h, pts_h, h_cnt = [], [], 0\n"
        "    for hi, h in enumerate(horizons):\n"
        "        prog = (e_full == 1) & (t_full < h)\n"
        "        sel = prog | (t_full >= h)\n"
        "        yh = prog[sel].astype(int)\n"
        "        if len(np.unique(yh)) < 2 or len(yh) < 20:\n"
        "            continue\n"
        "        wh = 1.0 / _censor_g(t_full, e_full, np.minimum(t_full[sel], h))\n"
        "        mh = CatBoostClassifier(iterations=240, depth=4, learning_rate=0.035, l2_leaf_reg=12.0,\n"
        "                                random_seed=sd + 71 + hi, verbose=0, thread_count=th, allow_writing_files=False)\n"
        "        mh.fit(Xf_full[sel], yh, sample_weight=wh)\n"
        "        pvs_h.append(np.asarray(mh.predict_proba(Xv)[:, 1], dtype=np.float64))\n"
        "        pts_h.append(np.asarray(mh.predict_proba(Xt)[:, 1], dtype=np.float64))\n"
        "        mh.save_model(str(d/f'ipcw_cat_{h_cnt}.cbm'))\n"
        "        h_cnt += 1\n"
        "    if h_cnt > 0:\n"
        "        np.save(d/'pv_ipcw_cat.npy', np.mean(pvs_h, axis=0))\n"
        "        np.save(d/'pt_ipcw_cat.npy', np.mean(pts_h, axis=0))\n"
        "        (d/'ipcw_cat_cnt.json').write_text(json.dumps(h_cnt), encoding='utf-8')\n"
        "        done.append('ipcw_cat')\n"
        "except Exception as ex:\n"
        "    errs.append(f'ipcw_cat: {ex}')\n"
        "# 4. dischaz_cat: IPCW-Weighted Person-Period Discrete-Time Interval Hazard -> Trapezoidal -RMST Integral\n"
        "bins = np.asarray(cfg.get('disc_bins', []), dtype=np.float64)\n"
        "if len(bins) >= 3:\n"
        "    try:\n"
        "        rx, rt, ry, rw, active_bins = [], [], [], [], []\n"
        "        n_b = len(bins) - 1\n"
        "        for k in range(n_b):\n"
        "            lo, hi = bins[k], bins[k + 1]\n"
        "            ev_in = (e_full == 1) & (t_full > lo) & (t_full <= hi)\n"
        "            sel = ev_in | (t_full > hi)\n"
        "            if int(sel.sum()) < 16:\n"
        "                continue\n"
        "            w_k = 1.0 / _censor_g(t_full, e_full, np.minimum(t_full[sel], hi))\n"
        "            rx.append(Xf_full[sel]); rt.append(np.full(int(sel.sum()), k, dtype=np.float32))\n"
        "            ry.append(ev_in[sel].astype(int)); rw.append(w_k.astype(np.float64)); active_bins.append(int(k))\n"
        "        if rx:\n"
        "            X_pp = np.hstack([np.vstack(rx), np.concatenate(rt)[:, None]])\n"
        "            y_pp = np.concatenate(ry)\n"
        "            w_pp = np.concatenate(rw)\n"
        "            if len(np.unique(y_pp)) >= 2:\n"
        "                md = CatBoostClassifier(iterations=280, depth=3, learning_rate=0.03, l2_leaf_reg=15.0,\n"
        "                                        random_seed=sd + 131, verbose=0, thread_count=th, allow_writing_files=False)\n"
        "                md.fit(X_pp, y_pp, sample_weight=w_pp)\n"
        "                def _pred_rmst(Xq):\n"
        "                    nq = len(Xq); surv = np.ones(nq, float); rmst = np.zeros(nq, float)\n"
        "                    for k in active_bins:\n"
        "                        hk = np.clip(md.predict_proba(np.hstack([Xq, np.full((nq, 1), k, dtype=np.float32)]))[:, 1], 0.0, 0.999)\n"
        "                        s_prev = surv; surv = surv * (1.0 - hk)\n"
        "                        rmst += 0.5 * (s_prev + surv) * float(bins[k + 1] - bins[k])\n"
        "                    return -rmst\n"
        "                np.save(d/'pv_dischaz_cat.npy', _pred_rmst(Xv))\n"
        "                np.save(d/'pt_dischaz_cat.npy', _pred_rmst(Xt))\n"
        "                md.save_model(str(d/'dischaz_cat.cbm'))\n"
        "                (d/'dischaz_active_bins.json').write_text(json.dumps(active_bins), encoding='utf-8')\n"
        "                done.append('dischaz_cat')\n"
        "    except Exception as ex:\n"
        "        errs.append(f'dischaz_cat: {ex}')\n"
        "(d/'done.json').write_text(json.dumps({'done': done, 'errs': errs}), encoding='utf-8')\n"
    )
    pvs: dict[str, np.ndarray] = {}
    pts: dict[str, np.ndarray] = {}
    arts: dict[str, Any] = {}
    errs: list[str] = []
    with tempfile.TemporaryDirectory(prefix="omni_scb_w_") as td:
        d = Path(td)
        np.save(d / "Xf_full.npy", Xf_full)
        np.save(d / "Xf_in.npy", Xf_in)
        np.save(d / "Xv.npy", Xv_np)
        np.save(d / "Xt.npy", Xt_np)
        np.save(d / "t_full.npy", t_full)
        np.save(d / "e_full.npy", e_full)
        np.save(d / "y_cox_in.npy", y_cox_in)
        np.save(d / "km_in.npy", km_in)
        np.save(d / "bj_in.npy", bj_in)
        if has_es:
            np.save(d / "Xes.npy", Xes_np)
            np.save(d / "y_cox_es.npy", y_cox_es)
            np.save(d / "km_es.npy", km_es)
            np.save(d / "bj_es.npy", bj_es)
        (d / "cfg.json").write_text(json.dumps({
            "threads": int(threads),
            "seed": int(seed),
            "has_es": has_es,
            "horizons": [float(h) for h in horizons],
            "disc_bins": [float(b) for b in disc_bins],
        }), encoding="utf-8")
        res = subprocess.run(
            [sys.executable, "-I", "-B", "-c", worker, str(d)],
            capture_output=True, text=True, timeout=600,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0:
            raise RuntimeError(f"Survival CatBoost worker failed: {res.stderr[-400:]}")
        meta_out = json.loads((d / "done.json").read_text(encoding="utf-8"))
        done = meta_out.get("done", [])
        errs = meta_out.get("errs", [])
        for key in done:
            pvs[key] = np.load(d / f"pv_{key}.npy")
            pts[key] = np.load(d / f"pt_{key}.npy")
            if key == "cb_aft_multi":
                arts[key] = [(d / f"cb_aft_{i}.cbm").read_bytes() for i in range(3)]
            elif key == "ipcw_cat":
                cnt = int(json.loads((d / "ipcw_cat_cnt.json").read_text(encoding="utf-8")))
                arts[key] = [(d / f"ipcw_cat_{i}.cbm").read_bytes() for i in range(cnt)]
            elif key == "dischaz_cat":
                ab = json.loads((d / "dischaz_active_bins.json").read_text(encoding="utf-8"))
                arts[key] = {
                    "cbm": (d / "dischaz_cat.cbm").read_bytes(),
                    "bins": disc_bins.astype(np.float64),
                    "active_bins": [int(k) for k in ab],
                    "quad": "trap",
                }
            else:
                arts[key] = (d / f"{key}.cbm").read_bytes()
    return pvs, pts, arts, errs


# =============================================================================
# 5. PARADIGM 4: ZERO-LEAKAGE COSINE-SWA RESIDUAL NEURAL PAIRWISE SURVIVAL
# =============================================================================
def _make_surv_mlp(in_dim: int):
    import torch
    import torch.nn as nn

    class _SurvResNet(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            h = min(192, max(64, d * 2))
            self.lin = nn.Linear(d, 1)
            self.net = nn.Sequential(
                nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(0.30),
                nn.Linear(h, h // 2), nn.LayerNorm(h // 2), nn.SiLU(), nn.Dropout(0.20),
                nn.Linear(h // 2, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (self.lin(x) + 0.50 * self.net(x)).squeeze(-1)

    return _SurvResNet(in_dim)


def _predict_surv_mlp_numpy(St: np.ndarray, state_dict: dict[str, np.ndarray]) -> np.ndarray:
    """Exact float32 pure-NumPy forward pass for _SurvResNet (and legacy V6.0.0 _SurvNet)."""
    x0 = np.asarray(St, dtype=np.float32)
    x = x0 @ state_dict["net.0.weight"].T + state_dict["net.0.bias"]
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x = (x - mu) / np.sqrt(var + 1e-5) * state_dict["net.1.weight"] + state_dict["net.1.bias"]
    x = x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    x = x @ state_dict["net.4.weight"].T + state_dict["net.4.bias"]
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x = (x - mu) / np.sqrt(var + 1e-5) * state_dict["net.5.weight"] + state_dict["net.5.bias"]
    x = x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    out_mlp = x @ state_dict["net.8.weight"].T + state_dict["net.8.bias"]
    if "lin.weight" in state_dict:
        out_lin = x0 @ state_dict["lin.weight"].T + state_dict["lin.bias"]
        return (out_lin + 0.50 * out_mlp).reshape(-1).astype(np.float64)
    return out_mlp.reshape(-1).astype(np.float64)


def _fit_pairwise_nn(
    Sf: np.ndarray, Ses: np.ndarray | None, Sv: np.ndarray, St: np.ndarray,
    t_f: np.ndarray, e_f: np.ndarray, km_f: np.ndarray,
    t_es: np.ndarray | None, e_es: np.ndarray | None,
    *, use_gpu: bool, seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
    dev = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    mdl = None
    try:
        mdl = _make_surv_mlp(Sf.shape[1]).to(dev)
        opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=4.0e-2)

        n_f = len(Sf)
        sub_p = rng.choice(n_f, size=2048, replace=False) if n_f > 2048 else np.arange(n_f)
        tf_s, ef_s = t_f[sub_p], e_f[sub_p]
        cmp_m = (ef_s == 1)[:, None] & ((tf_s[None, :] > tf_s[:, None]) | ((tf_s[None, :] == tf_s[:, None]) & (ef_s[None, :] == 0)))
        pi_np, pj_np = np.nonzero(cmp_m)
        pi_all = sub_p[pi_np]
        pj_all = sub_p[pj_np]
        n_pairs = len(pi_all)
        pair_cap = 65_536
        pi_fixed = torch.tensor(pi_all, dtype=torch.long, device=dev) if (0 < n_pairs <= pair_cap) else None
        pj_fixed = torch.tensor(pj_all, dtype=torch.long, device=dev) if (0 < n_pairs <= pair_cap) else None

        xf_t = torch.from_numpy(Sf).to(dev)
        xes_t = torch.from_numpy(Ses).to(dev) if Ses is not None else None
        xv_t = torch.from_numpy(Sv).to(dev)
        xt_t = torch.from_numpy(St).to(dev)
        mu_y, sd_y = float(np.mean(km_f)), float(max(1e-6, np.std(km_f)))
        yf_t = torch.tensor((km_f - mu_y) / sd_y, dtype=torch.float32, device=dev)

        has_es = (xes_t is not None) and (t_es is not None) and (e_es is not None) and len(t_es) > 0
        epochs = 90 if has_es else 44
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        best_c, best_sd = -1.0, None
        no_imp = 0
        swa_sd: dict[str, torch.Tensor] | None = None
        swa_n = 0
        swa_start = int(epochs * 0.65)
        for ep in range(epochs):
            mdl.train()
            opt.zero_grad(set_to_none=True)
            out = mdl(xf_t)
            l_reg = F.huber_loss(out, yf_t, delta=1.5)
            if n_pairs > 0:
                if pi_fixed is not None and pj_fixed is not None:
                    pi_e, pj_e = pi_fixed, pj_fixed
                else:
                    sel_p = rng.integers(0, n_pairs, size=pair_cap)
                    pi_e = torch.tensor(pi_all[sel_p], dtype=torch.long, device=dev)
                    pj_e = torch.tensor(pj_all[sel_p], dtype=torch.long, device=dev)
                l_pair = F.softplus(-(out[pi_e] - out[pj_e]) / 0.65).mean()
                loss = 0.70 * l_pair + 0.30 * l_reg
            else:
                loss = l_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
            opt.step()
            sched.step()

            if ep >= swa_start:
                if swa_sd is None:
                    swa_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                else:
                    for k, v in mdl.state_dict().items():
                        swa_sd[k] += v.detach().cpu()
                swa_n += 1

            if has_es:
                mdl.eval()
                with torch.inference_mode():
                    pes = mdl(xes_t).cpu().numpy()
                    c = harrell_c_index(t_es, pes, e_es)
                    if c > best_c + 1e-5:
                        best_c = c
                        best_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                        no_imp = 0
                    else:
                        no_imp += 1
                if ep >= 28 and no_imp >= 24:
                    break

        # Select between best ES checkpoint and SWA average strictly using internal ES split (zero outer leak!)
        chosen_sd = best_sd
        if swa_sd is not None and swa_n > 0:
            avg_sd = {k: v / float(swa_n) for k, v in swa_sd.items()}
            if has_es and best_sd is not None:
                mdl.load_state_dict({k: v.to(dev) for k, v in avg_sd.items()})
                mdl.eval()
                with torch.inference_mode():
                    c_swa = harrell_c_index(t_es, mdl(xes_t).cpu().numpy(), e_es)
                if c_swa >= best_c - 1e-4:
                    chosen_sd = avg_sd
            else:
                chosen_sd = avg_sd

        if chosen_sd is not None:
            mdl.load_state_dict({k: v.to(dev) for k, v in chosen_sd.items()})
        mdl.eval()
        with torch.inference_mode():
            best_pv = mdl(xv_t).cpu().numpy().astype(np.float64)
            best_pt = mdl(xt_t).cpu().numpy().astype(np.float64)
        sd_final = {k: v.cpu().float().numpy() for k, v in mdl.state_dict().items()}
        return best_pv, best_pt, {"in_dim": int(Sf.shape[1]), "state_dict": sd_final}
    finally:
        if mdl is not None:
            del mdl
        if dev.type == "cuda":
            release_cuda()


# =============================================================================
# 6. PARADIGM 5: ZERO-MB BUNDLED TABULAR FOUNDATION MODELS FOR SURVIVAL (SurvFM)
# =============================================================================
def _resolve_surv_weights(weights_dir: Path | None, edition: str) -> dict[str, Path]:
    """Locate already-bundled commercial-safe (and optionally research-only) TFM checkpoints."""
    out: dict[str, Path] = {}
    if weights_dir is None:
        return out
    wdir = Path(weights_dir)
    if not wdir.is_dir():
        return out
    sdir = wdir / "simple"
    if (sdir / "medium_regression.pt").is_file():
        out["kumo_medium_reg"] = sdir / "medium_regression.pt"
    if (sdir / "tabsil15" / "model.safetensors").is_file():
        out["tabsil15"] = sdir / "tabsil15"
    if (sdir / "tabicl_regression.ckpt").is_file():
        out["tabicl_reg"] = sdir / "tabicl_regression.ckpt"
    if (sdir / "tabicl_classification.ckpt").is_file():
        out["tabicl_cls"] = sdir / "tabicl_classification.ckpt"
    if (sdir / "nori_1_5.pt").is_file():
        out["nori_1_5"] = sdir / "nori_1_5.pt"
    if str(edition).lower() in ("research", "research_max", "best"):
        rdir = wdir / "research_only"
        tp_hits = list((rdir / "tabpfn35").glob("*.safetensors")) if (rdir / "tabpfn35").is_dir() else []
        if tp_hits:
            out["tabpfn35"] = tp_hits[0]
    return out


def _select_top_corr_cols(Xf_np: np.ndarray, y_ref: np.ndarray, max_cols: int) -> np.ndarray:
    """Strictly fold-local top-K feature selector for attention-bounded TFMs."""
    p = Xf_np.shape[1]
    if p <= max_cols:
        return np.arange(p, dtype=np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(Xf_np, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    xc = np.where(np.isfinite(Xf_np), Xf_np, med[None, :])
    xc = xc - xc.mean(axis=0, keepdims=True)
    yc = (y_ref - float(np.mean(y_ref)))[:, None]
    den = np.sqrt(np.maximum(1e-12, np.sum(xc * xc, axis=0)) * max(1e-12, float(np.sum(yc * yc))))
    corr = np.abs(np.sum(xc * yc, axis=0)) / den
    return np.sort(np.argsort(-np.nan_to_num(corr, nan=0.0))[:max_cols]).astype(np.int64)


def _cap_surv_context(Xf: np.ndarray, T: np.ndarray, E: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    """Event-stratified deterministic subsample indices when n > max_rows."""
    n = len(T)
    if n <= max_rows:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    ev1 = np.where(E == 1)[0]
    ev0 = np.where(E == 0)[0]
    if len(ev1) >= 4 and len(ev0) >= 4:
        n1 = max(2, min(len(ev1), int(round(max_rows * len(ev1) / float(n)))))
        n0 = max(2, min(len(ev0), max_rows - n1))
        return np.sort(np.concatenate([rng.choice(ev1, n1, replace=False), rng.choice(ev0, n0, replace=False)])).astype(np.int64)
    return np.sort(rng.choice(n, size=max_rows, replace=False)).astype(np.int64)


def _predict_tfm_survival_arm(
    arm_key: str,
    Xf_ctx: np.ndarray,
    T_ctx: np.ndarray,
    E_ctx: np.ndarray,
    Xq: np.ndarray,
    *,
    wmap: dict[str, Path],
    weights_dir: Path,
    plan: Any,
    seed: int = 42,
    top_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Zero-shot TFM survival inference on SurvFM RMST pseudo-observations + Martingale/BJ + IPCW horizons.

    Uses strict single-slot GPU lease (<3.5 GB VRAM) and guarantees exact row-independent B=1 == B=N parity
    (combines target heads using training-reference z-standardization rather than batch rankdata!).
    """
    if len(Xq) == 0:
        return np.empty(0, dtype=np.float64)

    from . import models as M
    from .runtime import NoriRegWrapper, run_kumo_medium_ctx, run_tabiclv2_predict

    rmst_y = rmst_pseudo_risk(T_ctx, E_ctx)
    km_y, na_y, bj_y = survival_targets(T_ctx, E_ctx)
    dev_str = plan.device

    def _std_ref(y_tr_ref: np.ndarray, pred: np.ndarray) -> np.ndarray:
        mu = float(np.mean(y_tr_ref))
        sd = float(max(1e-6, np.std(y_tr_ref)))
        return np.clip((np.asarray(pred, dtype=np.float64) - mu) / sd, -4.5, 4.5)

    def _ipcw_resample_idx(sel_idx: np.ndarray, t_arr: np.ndarray, e_arr: np.ndarray, h_val: float, rseed: int) -> np.ndarray:
        g_w = censor_survival_km(t_arr, e_arr, np.minimum(t_arr[sel_idx], h_val), g_min=0.15)
        w = 1.0 / g_w
        p_w = w / max(1e-12, float(np.sum(w)))
        rng_i = np.random.default_rng(int(rseed))
        return sel_idx[rng_i.choice(len(sel_idx), size=len(sel_idx), replace=True, p=p_w)]

    if arm_key == "tfm_kumo":
        idx_c = top_idx if top_idx is not None else _select_top_corr_cols(Xf_ctx, rmst_y, 96)
        df_f = pd.DataFrame(Xf_ctx[:, idx_c], columns=[f"c{i}" for i in range(len(idx_c))])
        df_q = pd.DataFrame(Xq[:, idx_c], columns=df_f.columns)
        parts = []
        # Frozen shard geometry independent of len(Xq) guarantees exact B=1 == B=N & train == deploy parity
        for idx_t, yt in enumerate((rmst_y, bj_y)):
            p = run_kumo_medium_ctx(
                df_f, yt.astype(np.float32), df_q, "regression",
                device=dev_str, max_rows_per_shard=3072,
                max_cells_per_shard=300_000, min_bags=2, max_bags=2,
                query_chunk=256, weights_dir=weights_dir, random_state=int(seed) + 17 * idx_t,
            )
            parts.append(_std_ref(yt, safe_reg(p)))
        return np.mean(parts, axis=0).astype(np.float64)

    if arm_key == "tfm_tabicl":
        idx_c = top_idx if top_idx is not None else _select_top_corr_cols(Xf_ctx, rmst_y, 96)
        df_f = pd.DataFrame(Xf_ctx[:, idx_c], columns=[f"c{i}" for i in range(len(idx_c))])
        df_q = pd.DataFrame(Xq[:, idx_c], columns=df_f.columns)
        parts = []
        for idx_t, yt in enumerate((rmst_y, bj_y)):
            p = run_tabiclv2_predict(
                df_f, yt.astype(np.float32), df_q, "regression",
                device=dev_str, n_est=4, max_rows_per_shard=3072,
                max_cells_per_shard=300_000, query_chunk=256,
                weights_dir=weights_dir, random_state=int(seed) + 19 * idx_t,
            )
            parts.append(_std_ref(yt, safe_reg(p)))
        # IPCW-resampled 3-horizon classification head using bundled Apache-2.0 tabicl_classification.ckpt
        if "tabicl_cls" in wmap:
            horizons = _select_ipcw_horizons(T_ctx, E_ctx, n_horizons=3, min_g=0.20)
            h_ps = []
            for hi, h in enumerate(horizons):
                prog = (E_ctx == 1) & (T_ctx < h)
                sel = np.where(prog | (T_ctx >= h))[0]
                yh_raw = prog[sel].astype(np.int64)
                if len(np.unique(yh_raw)) >= 2 and int(yh_raw.sum()) >= 10 and int((1 - yh_raw).sum()) >= 10:
                    rs_idx = _ipcw_resample_idx(sel, T_ctx, E_ctx, h, int(seed) + 31 + hi)
                    yh_rs = prog[rs_idx].astype(np.int64)
                    if len(np.unique(yh_rs)) >= 2:
                        pr_h = run_tabiclv2_predict(
                            df_f.iloc[rs_idx].reset_index(drop=True), yh_rs, df_q, "binary",
                            device=dev_str, n_est=4, max_rows_per_shard=3072,
                            max_cells_per_shard=300_000, query_chunk=256,
                            weights_dir=weights_dir, random_state=int(seed) + 41 + hi,
                        )
                        p1 = np.clip(np.asarray(pr_h, dtype=np.float64)[:, 1], 1e-4, 1.0 - 1e-4)
                        p0 = float(np.mean(yh_rs))
                        sd0 = max(0.05, math.sqrt(max(1e-4, p0 * (1.0 - p0))))
                        h_ps.append(np.clip((p1 - p0) / sd0, -4.5, 4.5))
            if h_ps:
                parts.append(np.mean(h_ps, axis=0))
        return np.mean(parts, axis=0).astype(np.float64)

    if arm_key == "tfm_nori":
        ckpt = wmap["nori_1_5"]
        idx_c = top_idx if top_idx is not None else _select_top_corr_cols(Xf_ctx, rmst_y, 80)
        df_f = pd.DataFrame(Xf_ctx[:, idx_c], columns=[f"c{i}" for i in range(len(idx_c))])
        df_q = pd.DataFrame(Xq[:, idx_c], columns=df_f.columns)
        parts = []
        for idx_t, yt in enumerate((rmst_y, bj_y)):
            m_nori = NoriRegWrapper(
                variant="nori-1-5", checkpoint_path=ckpt, device=dev_str,
                max_context_rows=min(3072, int(plan.nori_max_rows)),
                query_batch_size=min(256, int(plan.nori_query_bs)),
                gpu_budget_gb=float(plan.nori_gpu_gb),
                max_cell_tokens=int(plan.nori_max_tokens),
                random_state=int(seed) + 23 * idx_t,
            )
            m_nori.fit(df_f, yt.astype(np.float32))
            parts.append(_std_ref(yt, safe_reg(m_nori.predict(df_q))))
        return np.mean(parts, axis=0).astype(np.float64)

    if arm_key == "tfm_tabsil":
        import torch
        import tabsil.inference.ensemble as _te
        from tabsil import TabSilClassifier, TabSilRegressor

        ckpt = wmap["tabsil15"]
        if dev_str == "cuda" and torch.cuda.is_available():
            _te.AUTOCAST_DTYPE = torch.bfloat16 if plan.spec.bf16 else torch.float16
        idx_c = top_idx if top_idx is not None else _select_top_corr_cols(Xf_ctx, rmst_y, 64)
        d_ts = max(1, len(idx_c))
        cap_r = int(max(512, min(len(Xf_ctx), int(plan.tabsil_max_rows), int(plan.tabsil_max_cells) // d_ts)))
        if len(Xf_ctx) > cap_r:
            sub_ts = _cap_surv_context(Xf_ctx, T_ctx, E_ctx, max_rows=cap_r, seed=int(seed) + 7)
            Xf_ts, T_ts, E_ts = Xf_ctx[sub_ts], T_ctx[sub_ts], E_ctx[sub_ts]
            rmst_ts = rmst_pseudo_risk(T_ts, E_ts)
            km_ts, na_ts, _ = survival_targets(T_ts, E_ts)
        else:
            Xf_ts, T_ts, E_ts, rmst_ts, km_ts, na_ts = Xf_ctx, T_ctx, E_ctx, rmst_y, km_y, na_y

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(Xf_ts[:, idx_c], axis=0)
        med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
        Xf_u = np.where(np.isfinite(Xf_ts[:, idx_c]), Xf_ts[:, idx_c], med[None, :]).astype(np.float32)
        Xq_u = np.where(np.isfinite(Xq[:, idx_c]), Xq[:, idx_c], med[None, :]).astype(np.float32)
        cur_chunk = max(64, min(256, int(plan.tabsil_chunk)))

        def _chunk_p(mdl, arr: np.ndarray, is_cls: bool, step: int) -> np.ndarray:
            out_p = []
            for st in range(0, len(arr), step):
                sub = arr[st : st + step]
                out_p.append(mdl.predict_proba(sub)[:, 1] if is_cls else mdl.predict(sub))
            return np.concatenate(out_p, axis=0).astype(np.float64)

        reg = M._acquire_tfm_lease(
            ("surv_tabsil_reg", str(ckpt), dev_str),
            lambda: TabSilRegressor(model=str(ckpt), n_estimators=4, device=dev_str, random_state=int(seed)),
        )
        parts = []
        for idx_t, yt in enumerate((rmst_ts, na_ts, km_ts)):
            reg.random_state = int(seed) + 11 * idx_t
            reg.fit(Xf_u, yt.astype(np.float32))
            parts.append(_std_ref(yt, _chunk_p(reg, Xq_u, False, cur_chunk)))

        # IPCW-resampled 3-Horizon Classification head (discrete-time TFM survival reduction, arXiv:2601.22259)
        horizons = _select_ipcw_horizons(T_ts, E_ts, n_horizons=3, min_g=0.20)
        if horizons:
            clf = M._acquire_tfm_lease(
                ("surv_tabsil_cls", str(ckpt), dev_str),
                lambda: TabSilClassifier(model=str(ckpt), n_estimators=4, device=dev_str, random_state=int(seed)),
            )
            h_ps = []
            for hi, h in enumerate(horizons):
                prog = (E_ts == 1) & (T_ts < h)
                sel = np.where(prog | (T_ts >= h))[0]
                yh_raw = prog[sel].astype(np.int64)
                if len(np.unique(yh_raw)) >= 2 and int(yh_raw.sum()) >= 10 and int((1 - yh_raw).sum()) >= 10:
                    rs_idx = _ipcw_resample_idx(sel, T_ts, E_ts, h, int(seed) + 53 + hi)
                    yh_rs = prog[rs_idx].astype(np.int64)
                    if len(np.unique(yh_rs)) >= 2:
                        clf.random_state = int(seed) + 53 + hi
                        clf.fit(Xf_u[rs_idx], yh_rs)
                        p1 = np.clip(_chunk_p(clf, Xq_u, True, cur_chunk), 1e-4, 1.0 - 1e-4)
                        p0 = float(np.mean(yh_rs))
                        sd0 = max(0.05, math.sqrt(max(1e-4, p0 * (1.0 - p0))))
                        h_ps.append(np.clip((p1 - p0) / sd0, -4.5, 4.5))
            if h_ps:
                parts.append(np.mean(h_ps, axis=0))
        return np.mean(parts, axis=0).astype(np.float64)

    if arm_key == "tfm_tabpfn35":
        from tabpfn import TabPFNRegressor

        ckpt = wmap["tabpfn35"]
        idx_c = top_idx if top_idx is not None else _select_top_corr_cols(Xf_ctx, rmst_y, 80)
        cap_r = int(max(512, min(len(Xf_ctx), int(plan.tabpfn_max_rows))))
        if len(Xf_ctx) > cap_r:
            sub_p = _cap_surv_context(Xf_ctx, T_ctx, E_ctx, max_rows=cap_r, seed=int(seed) + 13)
            Xf_p, T_p, E_p = Xf_ctx[sub_p], T_ctx[sub_p], E_ctx[sub_p]
            rmst_p = rmst_pseudo_risk(T_p, E_p)
            _, na_p, _ = survival_targets(T_p, E_p)
        else:
            Xf_p, rmst_p, na_p = Xf_ctx, rmst_y, na_y
        Xf_u = Xf_p[:, idx_c].astype(np.float32)
        Xq_u = Xq[:, idx_c].astype(np.float32)
        cur_mem = bool(plan.tabpfn_mem_saving)
        cur_chunk = max(64, min(256, int(plan.query_chunk)))
        cur_rows = len(Xf_u)
        last_err: Exception | None = None
        for _ in range(3):
            try:
                reg = M._acquire_tfm_lease(
                    ("surv_tabpfn35_reg", str(ckpt), dev_str, cur_mem),
                    lambda: TabPFNRegressor(
                        model_path=str(ckpt), n_estimators=4, device=dev_str,
                        memory_saving_mode=cur_mem, fit_mode="fit_preprocessors",
                        random_state=int(seed), ignore_pretraining_limits=True,
                    ),
                )
                Xf_fit = Xf_u[:cur_rows]
                parts = []
                for idx_t, yt in enumerate((rmst_p[:cur_rows], na_p[:cur_rows])):
                    if hasattr(reg, "executor_"):
                        del reg.executor_
                    reg.random_state = int(seed) + 17 * idx_t
                    reg.fit(Xf_fit, yt.astype(np.float32))
                    p_out = []
                    for st in range(0, len(Xq_u), cur_chunk):
                        p_out.append(safe_reg(reg.predict(Xq_u[st : st + cur_chunk])))
                    parts.append(_std_ref(yt, np.concatenate(p_out, axis=0)))
                return np.mean(parts, axis=0).astype(np.float64)
            except Exception as exc:
                M.release_tfm_lease()
                if not M._is_oom_error(exc):
                    raise
                last_err = exc
                cur_mem = True
                cur_rows = max(512, int(cur_rows * 0.65))
                cur_chunk = max(64, cur_chunk // 2)
        raise last_err or RuntimeError("tfm_tabpfn35 OOM backoff exhausted")

    raise ValueError(f"Unknown survival TFM arm: {arm_key}")


# =============================================================================
# 7. PARADIGM 6: FAST PRE-SORTED STRATIFIED BOOTSTRAP PROBIT-SPACE CARUANA BLENDER
# =============================================================================
def _presort_c_spans(t: np.ndarray, e: np.ndarray) -> list[tuple[list[int], list[int], list[int]]]:
    """Pre-compute sorted (time descending) tie spans once per bootstrap sample for 4x faster C-index scoring."""
    order = np.lexsort((e, -t))
    t_list = t.tolist()
    e_list = e.tolist()
    n = len(order)
    spans: list[tuple[list[int], list[int], list[int]]] = []
    pos = 0
    while pos < n:
        cur_t = t_list[order[pos]]
        end = pos + 1
        while end < n and t_list[order[end]] == cur_t:
            end += 1
        ev_idx: list[int] = []
        cens_idx: list[int] = []
        other_idx: list[int] = []
        for k in range(pos, end):
            idx = int(order[k])
            ev = e_list[idx]
            if ev == 1:
                ev_idx.append(idx)
            elif ev == 0:
                cens_idx.append(idx)
            else:
                other_idx.append(idx)
        spans.append((ev_idx, cens_idx, other_idx))
        pos = end
    return spans


def _harrell_c_presorted(spans: list[tuple[list[int], list[int], list[int]]], risk_scores: np.ndarray) -> float:
    """Exact O(N log N) Fenwick Harrell's C-index using pre-sorted time spans (zero redundant lexsort)."""
    r = np.asarray(risk_scores, dtype=np.float64).reshape(-1)
    if len(r) < 2 or not np.all(np.isfinite(r)):
        return 0.0
    _, rk0 = np.unique(r, return_inverse=True)
    rk = (rk0 + 1).tolist()
    m = int(rk0.max()) + 1
    bit = [0] * (m + 1)
    freq = [0] * (m + 1)
    total = 0
    conc = 0.0
    perm = 0.0
    for ev_idx, cens_idx, other_idx in spans:
        for idx in cens_idx:
            rv = rk[idx]
            freq[rv] += 1
            i = rv
            while i <= m:
                bit[i] += 1
                i += i & -i
            total += 1
        if total > 0:
            for idx in ev_idx:
                rv = rk[idx]
                s = 0
                i = rv - 1
                while i > 0:
                    s += bit[i]
                    i -= i & -i
                perm += float(total)
                conc += float(s) + 0.5 * float(freq[rv])
        for idx in ev_idx:
            rv = rk[idx]
            freq[rv] += 1
            i = rv
            while i <= m:
                bit[i] += 1
                i += i & -i
            total += 1
        for idx in other_idx:
            rv = rk[idx]
            freq[rv] += 1
            i = rv
            while i <= m:
                bit[i] += 1
                i += i & -i
            total += 1
    return conc / max(1.0, perm)


def _surv_paradigm_family(mk: str) -> str:
    if mk in ("cox_ridge", "rkhs_poly2", "rkhs_gap", "spline_pair", "ridge_km"):
        return "linear_kernel"
    if mk in ("ipcw_lgb", "ipcw_cat", "dischaz_cat", "cibmtr_2stage"):
        return "ipcw_disc"
    if mk == "nn_pair":
        return "neural"
    if mk.startswith("tfm_"):
        return "tfm"
    return "gbdt"


def _bootstrap_survival_caruana(
    z_oofs: list[np.ndarray],
    t_ev: np.ndarray,
    e_ev: np.ndarray,
    *,
    model_names: list[str] | None = None,
    n_boot: int = 24,
    n_steps: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Fast O(N log N) event-stratified bootstrap Caruana optimizing Harrell's (+ Uno IPCW under heavy censoring)."""
    M = len(z_oofs)
    if M == 1:
        return np.ones(1, dtype=np.float64)
    Z = np.column_stack([np.asarray(z, dtype=np.float64).reshape(-1) for z in z_oofs])
    t = np.asarray(t_ev, dtype=np.float64)
    e = np.asarray(e_ev, dtype=np.int64)
    n = len(t)
    full_spans = _presort_c_spans(t, e)
    indiv = np.array([_harrell_c_presorted(full_spans, Z[:, j]) for j in range(M)], dtype=np.float64)
    best_single = int(np.argmax(indiv))
    best_c0 = float(indiv[best_single])
    # Hard floor: never let anti-correlated / random noise models enter bootstrap pool
    eligible = [j for j in range(M) if indiv[j] >= max(0.505, best_c0 - 0.08)]
    if not eligible:
        w0 = np.zeros(M, dtype=np.float64)
        w0[best_single] = 1.0
        return w0

    rng = np.random.default_rng(int(seed))
    ev1 = np.where(e == 1)[0]
    ev0 = np.where(e == 0)[0]
    # Cap bootstrap replicate size at 4096 (preserving exact event rate) so N=30k runs in ~2s instead of 7 min
    m_boot = min(n, 4096)
    w_accum = np.zeros(M, dtype=np.float64)

    for _ in range(max(1, int(n_boot))):
        if len(ev1) >= 4 and len(ev0) >= 4:
            n1 = max(2, int(round(m_boot * len(ev1) / float(n))))
            n0 = max(2, m_boot - n1)
            b_idx = np.concatenate([
                rng.choice(ev1, size=n1, replace=True),
                rng.choice(ev0, size=n0, replace=True),
            ])
        else:
            b_idx = rng.choice(n, size=m_boot, replace=True)
        tb, eb, Zb = t[b_idx], e[b_idx], Z[b_idx]
        b_spans = _presort_c_spans(tb, eb)
        c_init = [_harrell_c_presorted(b_spans, Zb[:, j]) for j in eligible]
        j0 = eligible[int(np.argmax(c_init))]
        cnt = np.zeros(M, dtype=np.float64)
        cnt[j0] = 1.0
        acc = Zb[:, j0].copy()
        best_cb = float(max(c_init))
        best_cnt = cnt.copy()
        for step in range(2, max(3, int(n_steps)) + 1):
            inv_s = 1.0 / float(step)
            sc_b, j_b = -1.0, j0
            for j in eligible:
                c = _harrell_c_presorted(b_spans, (acc + Zb[:, j]) * inv_s)
                if c > sc_b:
                    sc_b, j_b = c, j
            acc += Zb[:, j_b]
            cnt[j_b] += 1.0
            if sc_b > best_cb + 1e-6:
                best_cb, best_cnt = sc_b, cnt.copy()
        w_accum += best_cnt / max(1.0, float(best_cnt.sum()))

    w_boot = w_accum / max(1.0, float(w_accum.sum()))

    # Paradigm-orthogonal diversity hedge: pick best strong representative from each orthogonal family
    strong_pool = [int(i) for i in np.argsort(-indiv) if i in eligible and indiv[i] >= max(0.505, best_c0 - 0.04)]
    if model_names is not None and len(model_names) == M:
        strong: list[int] = []
        seen_fam: set[str] = set()
        for idx_i in strong_pool:
            fam = _surv_paradigm_family(model_names[idx_i])
            if fam not in seen_fam:
                strong.append(idx_i)
                seen_fam.add(fam)
        for idx_i in strong_pool:
            if len(strong) >= min(6, len(strong_pool)):
                break
            if idx_i not in strong:
                strong.append(idx_i)
    else:
        strong = strong_pool[: min(6, len(strong_pool))]

    cens_rate = 1.0 - float(np.mean(e == 1))
    use_uno_gate = (cens_rate > 0.40) and (n <= 6_000)

    def _gate_score(pred_v: np.ndarray) -> float:
        ch = _harrell_c_presorted(full_spans, pred_v)
        if use_uno_gate:
            cu = uno_c_index(t, e, t, pred_v, e)
            return 0.75 * ch + 0.25 * cu
        return ch

    if len(strong) >= 2:
        w_unif = np.zeros(M, dtype=np.float64)
        w_unif[strong] = 1.0 / float(len(strong))
        hedge = 0.25 if n < 2000 else 0.15
        w_mix = (1.0 - hedge) * w_boot + hedge * w_unif
        c_boot = _gate_score(Z @ w_boot)
        c_mix = _gate_score(Z @ w_mix)
        w_final = w_mix if c_mix >= c_boot - 0.0015 else w_boot
    else:
        w_final = w_boot
    w_final = np.where(w_final >= 1e-4, w_final, 0.0)
    s = float(w_final.sum())
    if s <= 0.0:
        w_final[best_single] = 1.0
        return w_final
    return w_final / s


# =============================================================================
# 8. MAIN UNIVERSAL SURVIVAL CEILING PIPELINE & DEPLOYED ZERO-REFIT SERVING
# =============================================================================
_TFM_SURV_ARMS = ("tfm_kumo", "tfm_tabicl", "tfm_nori", "tfm_tabsil", "tfm_tabpfn35")


def run_v6_survival_pipeline(
    X_tr: pd.DataFrame,
    times: np.ndarray,
    events: np.ndarray,
    X_te: pd.DataFrame,
    *,
    mode: str = "balanced",
    edition: str = "commercial",
    weights_dir: str | Path | None = None,
    device: str = "auto",
    vram_profile: str = "auto",
    n_folds: int = 5,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    seed: int = 42,
    progress_cb: Callable[[str], None] | None = None,
    deploy_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Universal 6-paradigm right-censored survival ceiling pipeline optimizing Harrell's & Uno's C-index."""
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import RobustScaler

    t0 = time.perf_counter()
    log = progress_cb or (lambda _msg: None)
    eff_edition = "research" if str(edition or "commercial").lower() in ("research", "research_max", "best") else "commercial"
    wdir_p = Path(weights_dir) if weights_dir is not None else None
    wmap = _resolve_surv_weights(wdir_p, eff_edition)

    X_tr = normalize_frame_columns(X_tr).reset_index(drop=True)
    X_te = normalize_frame_columns(X_te).reset_index(drop=True)
    empty_te = len(X_te) == 0
    X_te_work = X_tr.iloc[:1].reset_index(drop=True) if empty_te else X_te
    y_time = np.asarray(times, dtype=np.float64).reshape(-1)
    y_time_pos = np.maximum(1e-6, y_time)
    y_event = np.asarray(events, dtype=np.int64).reshape(-1)
    y_cox = np.where(y_event == 1, y_time_pos, -y_time_pos)
    grp_arr = np.asarray(groups).astype(str) if (groups is not None and len(groups) == len(X_tr)) else None
    if time_order is not None and len(time_order) == len(X_tr):
        tm_raw = np.asarray(time_order, dtype=np.float64)
        tm_arr = np.where(np.isfinite(tm_raw), tm_raw, -np.inf)
    else:
        tm_arr = None

    with offline_guard():
        plan = make_run_plan(len(X_tr), X_tr.shape[1], device=device, vram_profile=vram_profile)
        folds = 1 if mode == "fast" else max(2, min(int(n_folds), 5))
        strat_dense = y_event
        n_strat = 2
        use_iid_strat = False
        if grp_arr is None and tm_arr is None:
            for q_try in (4, 3, 2):
                if len(y_time) < max(20, q_try * folds * 2):
                    continue
                t_q = pd.qcut(pd.Series(y_time), q=q_try, labels=False, duplicates="drop").fillna(0).to_numpy(dtype=np.int64)
                _, cand_s = np.unique(y_event * 10 + t_q, return_inverse=True)
                if int(cand_s.max()) + 1 >= 2 and int(np.bincount(cand_s).min()) >= folds:
                    strat_dense = cand_s
                    n_strat = int(cand_s.max()) + 1
                    use_iid_strat = True
                    break
        splits, split_kind = make_cv_splits(
            len(X_tr), strat_dense if use_iid_strat else y_event,
            "multiclass" if (use_iid_strat and n_strat > 2) else "binary",
            n_strat if use_iid_strat else 2,
            folds, groups=grp_arr, time_order=tm_arr, seed=seed,
        )
        eval_idx = np.sort(np.unique(np.concatenate([va for _, va in splits])))
        idx_pos = {int(orig): pos for pos, orig in enumerate(eval_idx.tolist())}
        n_eval = len(eval_idx)
        log(f"V6.1 survival ceiling plan: {describe_plan(plan)} | edition={eff_edition} | folds={len(splits)} ({split_kind}) | events={int(y_event.sum())}/{len(y_event)}")

        model_keys = ["cox_ridge", "rkhs_poly2", "xgb_cox", "xgb_aft", "lgb_km", "lgb_bj", "ipcw_lgb", "ridge_km"]
        if mode != "fast":
            model_keys.extend([
                "rkhs_gap", "spline_pair", "et_mart",
                "cb_cox", "cb_aft_multi", "cb_km", "cb_bj", "ipcw_cat", "dischaz_cat",
                "nn_pair", "evt_speed_lgb",
            ])
            tfm_row_cap = 30_000 if plan.device == "cuda" else 8_000
            if wdir_p is not None and len(X_tr) <= tfm_row_cap:
                if "kumo_medium_reg" in wmap:
                    model_keys.append("tfm_kumo")
                if "tabicl_reg" in wmap:
                    model_keys.append("tfm_tabicl")
                if "nori_1_5" in wmap:
                    model_keys.append("tfm_nori")
                if "tabsil15" in wmap:
                    model_keys.append("tfm_tabsil")
                if eff_edition == "research" and "tabpfn35" in wmap:
                    model_keys.append("tfm_tabpfn35")

        oof_store = {m: np.full(n_eval, np.nan, dtype=np.float64) for m in model_keys}
        te_store: dict[str, list[np.ndarray]] = {m: [] for m in model_keys}
        models_skipped: dict[str, str] = {}
        fold_artifacts: list[dict[str, Any]] = []
        active_tfms = [k for k in _TFM_SURV_ARMS if k in model_keys]
        tfm_fold_cache: list[dict[str, Any]] = []

        for fi, (ti, vi) in enumerate(splits):
            log(f"Survival fold {fi + 1}/{len(splits)}...")
            sd = seed + fi
            km_f, na_f, bj_f = survival_targets(y_time_pos[ti], y_event[ti])
            f_grp = grp_arr[ti] if grp_arr is not None else None
            f_tm = tm_arr[ti] if tm_arr is not None else None
            es_split = _make_surv_es_split(y_event[ti], frac=0.15, seed=sd + 503, groups=f_grp, time_order=f_tm)
            if es_split is not None:
                in_tr, in_es = es_split
                ti_in, ti_es = ti[in_tr], ti[in_es]
                km_in, _, bj_in = survival_targets(y_time_pos[ti_in], y_event[ti_in])
                km_es, _na_es, bj_es = survival_targets_from_ref(
                    y_time_pos[ti_in], y_event[ti_in], y_time_pos[ti_es], y_event[ti_es],
                )
            else:
                in_tr, in_es = np.arange(len(ti), dtype=np.int64), None
                ti_in, ti_es = ti, None
                km_in, bj_in = km_f, bj_f
                km_es = bj_es = None

            cln = UniversalSchemaCleaner(expand_dates=True, add_missing_indicators=True, drop_constant=True)
            Xf_c = cln.fit_transform(X_tr.iloc[ti].reset_index(drop=True))
            Xv_c = cln.transform(X_tr.iloc[vi].reset_index(drop=True))
            Xt_c = cln.transform(X_te_work)
            cat_enc_maps: dict[str, tuple[dict[str, float], dict[str, float] | None]] = {}
            Xf_n, Xv_n, Xt_n, _ = encode_numeric_freq(Xf_c, Xv_c, Xt_c, add_freq=True, enc_maps_out=cat_enc_maps)
            cols_n = list(Xf_n.columns)
            Xf_np = Xf_n.to_numpy(dtype=np.float32)
            Xv_np = Xv_n.to_numpy(dtype=np.float32)
            Xt_np = Xt_n.to_numpy(dtype=np.float32)
            Xf_in_np = Xf_np[in_tr]
            Xes_np = Xf_np[in_es] if in_es is not None else None

            # Robust-scaled view (Ridge + NN + ET) & Rank-Gauss Probit view (CoxRidge + RKHS + Spline)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                med = np.nanmedian(Xf_np, axis=0)
            med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
            Af = np.where(np.isfinite(Xf_np), Xf_np, med)
            Av = np.where(np.isfinite(Xv_np), Xv_np, med)
            At = np.where(np.isfinite(Xt_np), Xt_np, med)
            sc = RobustScaler().fit(Af)
            def _sclip(a: np.ndarray) -> np.ndarray:
                z = np.clip(sc.transform(a), -1e3, 1e3).astype(np.float32)
                return (z / np.sqrt(1.0 + (z / 3.0) ** 2)).astype(np.float32)
            Sf, Sv, St = _sclip(Af), _sclip(Av), _sclip(At)
            Sf_in = Sf[in_tr]
            Ses = Sf[in_es] if in_es is not None else None

            pscaler = _ProbitFeatureScaler().fit(Xf_np)
            Zf = pscaler.transform(Xf_np)
            Zv = pscaler.transform(Xv_np)
            Zt = pscaler.transform(Xt_np)

            v_pos = np.array([idx_pos[int(i)] for i in vi], dtype=np.int64)
            f_art: dict[str, Any] = {
                "cleaner": cln,
                "cols": cols_n,
                "cat_enc_maps": cat_enc_maps,
                "med": med,
                "scaler": sc,
                "probit_scaler": pscaler,
                "models": {},
            }

            # --- PARADIGM 1: Exact Breslow CoxRidge + RKHS Poly2 / Gap / Spline ---
            try:
                cr = _CoxRidgeModel().fit(Zf, y_time_pos[ti], y_event[ti], in_tr=in_tr, in_es=in_es)
                oof_store["cox_ridge"][v_pos] = cr.predict(Zv)
                te_store["cox_ridge"].append(cr.predict(Zt))
                f_art["models"]["cox_ridge"] = cr
            except Exception as exc:
                models_skipped["cox_ridge"] = str(exc)[:120]

            try:
                rk = _RKHSSurvivalRanker(mode="uniform", l2=0.015, max_exact_n=2000, nystrom_m=512, seed=sd).fit(
                    Zf, y_time_pos[ti], y_event[ti], in_tr=in_tr, in_es=in_es,
                )
                oof_store["rkhs_poly2"][v_pos] = rk.predict(Zv)
                te_store["rkhs_poly2"].append(rk.predict(Zt))
                f_art["models"]["rkhs_poly2"] = rk
            except Exception as exc:
                models_skipped["rkhs_poly2"] = str(exc)[:120]

            if mode != "fast":
                try:
                    gmode = "gap" if len(ti) <= 2000 else "lin+rbf"
                    rkg = _RKHSSurvivalRanker(mode=gmode, l2=0.015, max_exact_n=2000, nystrom_m=512, seed=sd + 19).fit(
                        Zf, y_time_pos[ti], y_event[ti], in_tr=in_tr, in_es=in_es,
                    )
                    oof_store["rkhs_gap"][v_pos] = rkg.predict(Zv)
                    te_store["rkhs_gap"].append(rkg.predict(Zt))
                    f_art["models"]["rkhs_gap"] = rkg
                except Exception as exc:
                    models_skipped["rkhs_gap"] = str(exc)[:120]

                try:
                    sp = _SplinePairwiseModel(l2=2.0, max_spline_cols=16, max_exact_n=2000).fit(
                        Zf, y_time_pos[ti], y_event[ti], in_tr=in_tr, in_es=in_es,
                    )
                    oof_store["spline_pair"][v_pos] = sp.predict(Zv)
                    te_store["spline_pair"].append(sp.predict(Zt))
                    f_art["models"]["spline_pair"] = sp
                except Exception as exc:
                    models_skipped["spline_pair"] = str(exc)[:120]

            # --- PARADIGM 3: XGBoost CoxPH (shallow depth=2 + depth=3) & Multi-Distribution AFT (100%-fold refit after ES!) ---
            dtr = xgb.DMatrix(Xf_in_np, label=y_cox[ti_in])
            dtr_full_c = xgb.DMatrix(Xf_np, label=y_cox[ti])
            dva = xgb.DMatrix(Xv_np)
            dte = xgb.DMatrix(Xt_np)
            des = xgb.DMatrix(Xes_np, label=y_cox[ti_es]) if (Xes_np is not None and ti_es is not None) else None
            cox_depths = (2, 3) if mode != "fast" else (3,)
            cox_ms, cox_pv, cox_pt = [], [], []
            for di, dp in enumerate(cox_depths):
                cox_p = {
                    "objective": "survival:cox", "eval_metric": "cox-nloglik", "learning_rate": 0.02, "max_depth": dp,
                    "min_child_weight": max(5, len(ti_in) // 60), "subsample": 0.75, "colsample_bytree": 0.55,
                    "reg_alpha": 1.0, "reg_lambda": 10.0, "tree_method": "hist", "nthread": int(plan.cpu_threads), "seed": sd + 5 * di,
                }
                if des is not None:
                    mc = xgb.train(cox_p, dtr, num_boost_round=1100, evals=[(des, "es")], early_stopping_rounds=60, verbose_eval=False)
                    bi_c = getattr(mc, "best_iteration", None)
                    n_ref = max(15, int(round((int(bi_c) + 1) * 1.08))) if (bi_c is not None and int(bi_c) >= 0) else 280
                    mc = xgb.train(cox_p, dtr_full_c, num_boost_round=n_ref, verbose_eval=False)
                else:
                    mc = xgb.train(cox_p, dtr, num_boost_round=280, verbose_eval=False)
                cox_ms.append(mc)
                cox_pv.append(mc.predict(dva, output_margin=True))
                cox_pt.append(mc.predict(dte, output_margin=True))
            oof_store["xgb_cox"][v_pos] = np.mean(cox_pv, axis=0)
            te_store["xgb_cox"].append(np.mean(cox_pt, axis=0))
            f_art["models"]["xgb_cox"] = cox_ms

            dtr_a = xgb.DMatrix(Xf_in_np)
            dtr_a.set_float_info("label_lower_bound", y_time_pos[ti_in])
            dtr_a.set_float_info("label_upper_bound", np.where(y_event[ti_in] == 1, y_time_pos[ti_in], np.inf))
            dtr_a_full = xgb.DMatrix(Xf_np)
            dtr_a_full.set_float_info("label_lower_bound", y_time_pos[ti])
            dtr_a_full.set_float_info("label_upper_bound", np.where(y_event[ti] == 1, y_time_pos[ti], np.inf))
            des_a = None
            if Xes_np is not None and ti_es is not None:
                des_a = xgb.DMatrix(Xes_np)
                des_a.set_float_info("label_lower_bound", y_time_pos[ti_es])
                des_a.set_float_info("label_upper_bound", np.where(y_event[ti_es] == 1, y_time_pos[ti_es], np.inf))
            aft_dists = (("normal", 0.9), ("logistic", 0.8), ("extreme", 0.9)) if mode != "fast" else (("normal", 1.0),)
            aft_ms, aft_pv, aft_pt = [], [], []
            med_t_in = float(max(1e-6, np.median(y_time_pos[ti_in])))
            med_t_full = float(max(1e-6, np.median(y_time_pos[ti])))
            for ai, (dist_n, sc_v) in enumerate(aft_dists):
                aft_p = {
                    "objective": "survival:aft", "eval_metric": "aft-nloglik", "aft_loss_distribution": dist_n,
                    "aft_loss_distribution_scale": sc_v, "base_score": med_t_in, "learning_rate": 0.02,
                    "max_depth": 2 if mode != "fast" else 3, "min_child_weight": max(5, len(ti_in) // 60),
                    "subsample": 0.75, "colsample_bytree": 0.50, "reg_alpha": 1.0, "reg_lambda": 10.0,
                    "tree_method": "hist", "nthread": int(plan.cpu_threads), "seed": sd + 7 + ai * 3,
                }
                if des_a is not None:
                    ma = xgb.train(aft_p, dtr_a, num_boost_round=1100, evals=[(des_a, "es")], early_stopping_rounds=60, verbose_eval=False)
                    bi_a = getattr(ma, "best_iteration", None)
                    n_ref_a = max(15, int(round((int(bi_a) + 1) * 1.08))) if (bi_a is not None and int(bi_a) >= 0) else 280
                    aft_p_full = dict(aft_p, base_score=med_t_full)
                    ma = xgb.train(aft_p_full, dtr_a_full, num_boost_round=n_ref_a, verbose_eval=False)
                else:
                    ma = xgb.train(aft_p, dtr_a, num_boost_round=280, verbose_eval=False)
                aft_ms.append(ma)
                aft_pv.append(-np.log(np.maximum(1e-6, ma.predict(dva))))
                aft_pt.append(-np.log(np.maximum(1e-6, ma.predict(dte))))
            oof_store["xgb_aft"][v_pos] = np.mean(aft_pv, axis=0)
            te_store["xgb_aft"].append(np.mean(aft_pt, axis=0))
            f_art["models"]["xgb_aft"] = aft_ms

            # LightGBM KM-Huber, Buckley-James & Adaptive Multi-Horizon IPCW (eval_X/eval_y + 100%-fold refit!)
            lgb_kw = dict(
                n_estimators=1100 if Xes_np is not None else 250, learning_rate=0.02, num_leaves=15,
                min_child_samples=max(10, min(30, len(ti_in) // 35)), subsample=0.75, subsample_freq=1,
                colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=10.0, verbosity=-1, n_jobs=plan.cpu_threads,
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
                m_lk = lgb.LGBMRegressor(objective="huber", random_state=sd, **lgb_kw)
                if Xes_np is not None and km_es is not None:
                    m_lk.fit(Xf_in_np, km_in, eval_X=Xes_np, eval_y=km_es, callbacks=[lgb.early_stopping(60, verbose=False)])
                    bi_lk = max(15, int(round(int(getattr(m_lk, "best_iteration_", 250) or 250) * 1.08)))
                    m_lk = lgb.LGBMRegressor(objective="huber", random_state=sd, **dict(lgb_kw, n_estimators=bi_lk)).fit(Xf_np, km_f)
                else:
                    m_lk.fit(Xf_in_np, km_in)
                oof_store["lgb_km"][v_pos] = m_lk.predict(Xv_np)
                te_store["lgb_km"].append(m_lk.predict(Xt_np))
                f_art["models"]["lgb_km"] = m_lk

                m_lb = lgb.LGBMRegressor(objective="regression", random_state=sd + 9, **lgb_kw)
                if Xes_np is not None and bj_es is not None:
                    m_lb.fit(Xf_in_np, bj_in, eval_X=Xes_np, eval_y=bj_es, callbacks=[lgb.early_stopping(60, verbose=False)])
                    bi_lb = max(15, int(round(int(getattr(m_lb, "best_iteration_", 250) or 250) * 1.08)))
                    m_lb = lgb.LGBMRegressor(objective="regression", random_state=sd + 9, **dict(lgb_kw, n_estimators=bi_lb)).fit(Xf_np, bj_f)
                else:
                    m_lb.fit(Xf_in_np, bj_in)
                oof_store["lgb_bj"][v_pos] = m_lb.predict(Xv_np)
                te_store["lgb_bj"].append(m_lb.predict(Xt_np))
                f_art["models"]["lgb_bj"] = m_lb

            try:
                m_ip = _LGBIPCWHorizons(threads=plan.cpu_threads, seed=sd + 13).fit(Xf_np, y_time_pos[ti], y_event[ti])
                if m_ip.models:
                    oof_store["ipcw_lgb"][v_pos] = m_ip.predict(Xv_np)
                    te_store["ipcw_lgb"].append(m_ip.predict(Xt_np))
                    f_art["models"]["ipcw_lgb"] = m_ip
            except Exception as exc:
                models_skipped["ipcw_lgb"] = str(exc)[:120]

            # RidgeCV KM-Risk (internal GCV)
            rg = RidgeCV(alphas=np.logspace(0.0, 4.0, 13)).fit(Sf, km_f)
            oof_store["ridge_km"][v_pos] = rg.predict(Sv)
            te_store["ridge_km"].append(rg.predict(St))
            f_art["models"]["ridge_km"] = rg

            if mode != "fast":
                # ExtraTrees on Nelson-Aalen Martingale Residual (bagged orthogonal trees)
                try:
                    et = ExtraTreesRegressor(
                        n_estimators=300, min_samples_leaf=max(8, min(20, len(ti) // 45)),
                        max_features=0.35, n_jobs=plan.cpu_threads, random_state=sd + 37,
                    ).fit(Af, na_f)
                    oof_store["et_mart"][v_pos] = et.predict(Av)
                    te_store["et_mart"].append(et.predict(At))
                    f_art["models"]["et_mart"] = et
                except Exception as exc:
                    models_skipped["et_mart"] = str(exc)[:120]

                # Single torch-free CatBoost Subprocess: cb_cox, cb_aft_multi, cb_km, cb_bj, ipcw_cat, dischaz_cat
                try:
                    horizons_f = _select_ipcw_horizons(y_time_pos[ti], y_event[ti], n_horizons=6, min_g=0.20)
                    bins_f = _select_discrete_bins(y_time_pos[ti], y_event[ti], n_bins=8)
                    cb_pvs, cb_pts, cb_arts, cb_errs = _fit_survival_catboost_subprocess(
                        Xf_np, Xf_in_np, Xes_np, Xv_np, Xt_np,
                        y_time_pos[ti], y_event[ti],
                        y_cox[ti_in], (y_cox[ti_es] if ti_es is not None else None),
                        km_in, km_es, bj_in, bj_es,
                        horizons=horizons_f, disc_bins=bins_f,
                        threads=plan.cpu_threads, seed=sd,
                    )
                    for key_c in cb_pvs:
                        oof_store[key_c][v_pos] = cb_pvs[key_c]
                        te_store[key_c].append(cb_pts[key_c])
                        f_art["models"][key_c] = cb_arts[key_c]
                    for err_s in cb_errs:
                        models_skipped[err_s.split(":")[0]] = err_s
                except Exception as exc:
                    models_skipped["catboost_worker"] = str(exc)[:120]
                    log(f"[SKIP] survival CatBoost fold {fi + 1}: {exc}")

                # Paradigm 4: Zero-Leakage Cosine-SWA Residual Neural Pairwise Survival
                try:
                    pv_nn, pt_nn, nn_art = _fit_pairwise_nn(
                        Sf_in, Ses, Sv, St,
                        y_time_pos[ti_in], y_event[ti_in], km_in,
                        (y_time_pos[ti_es] if ti_es is not None else None),
                        (y_event[ti_es] if ti_es is not None else None),
                        use_gpu=(plan.device == "cuda"), seed=sd + 23,
                    )
                    oof_store["nn_pair"][v_pos] = pv_nn
                    te_store["nn_pair"].append(pt_nn)
                    f_art["models"]["nn_pair"] = nn_art
                except Exception as exc:
                    models_skipped["nn_pair"] = str(exc)[:120]

                # Event-only speed model for IPCW-calibrated CIBMTR 2-stage merge
                ev_in = y_event[ti_in] == 1
                ev_es_m = (y_event[ti_es] == 1) if ti_es is not None else np.zeros(0, dtype=bool)
                n_ev_in = int(ev_in.sum())
                if n_ev_in >= 20:
                    y_sp_f = (-np.log(y_time_pos[ti_in][ev_in])).astype(np.float32)
                    sp_kw = dict(lgb_kw)
                    sp_kw["min_child_samples"] = max(5, min(20, n_ev_in // 10))
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
                        if Xes_np is not None and ti_es is not None and int(ev_es_m.sum()) >= 5:
                            y_sp_es = (-np.log(y_time_pos[ti_es][ev_es_m])).astype(np.float32)
                            m_sp = lgb.LGBMRegressor(objective="regression", random_state=sd + 31, **sp_kw)
                            m_sp.fit(Xf_in_np[ev_in], y_sp_f, eval_X=Xes_np[ev_es_m], eval_y=y_sp_es, callbacks=[lgb.early_stopping(60, verbose=False)])
                            bi_sp = max(15, int(round(int(getattr(m_sp, "best_iteration_", 200) or 200) * 1.08)))
                            ev_full_m = y_event[ti] == 1
                            y_sp_full = (-np.log(y_time_pos[ti][ev_full_m])).astype(np.float32)
                            m_sp = lgb.LGBMRegressor(objective="regression", random_state=sd + 31, **dict(sp_kw, n_estimators=bi_sp)).fit(Xf_np[ev_full_m], y_sp_full)
                        else:
                            sp_kw["n_estimators"] = min(int(sp_kw["n_estimators"]), 250)
                            m_sp = lgb.LGBMRegressor(objective="regression", random_state=sd + 31, **sp_kw)
                            m_sp.fit(Xf_in_np[ev_in], y_sp_f)
                        oof_store["evt_speed_lgb"][v_pos] = m_sp.predict(Xv_np)
                        te_store["evt_speed_lgb"].append(m_sp.predict(Xt_np))
                        f_art["models"]["evt_speed_lgb"] = m_sp

                if active_tfms and wdir_p is not None:
                    ctx_idx = _cap_surv_context(Xf_np, y_time_pos[ti], y_event[ti], max_rows=3072, seed=sd + 91)
                    Xf_ctx = Xf_np[ctx_idx]
                    T_ctx = y_time_pos[ti][ctx_idx]
                    E_ctx = y_event[ti][ctx_idx]
                    tfm_fold_cache.append({
                        "fi": fi,
                        "v_pos": v_pos,
                        "sd": sd,
                        "Xf_ctx": Xf_ctx,
                        "T_ctx": T_ctx,
                        "E_ctx": E_ctx,
                        "rmst_ctx": rmst_pseudo_risk(T_ctx, E_ctx),
                        "Q_all": np.vstack([Xv_np, Xt_np]),
                        "nv": len(Xv_np),
                        "f_art": f_art,
                    })

            fold_artifacts.append(f_art)
            release_cuda()

        # Paradigm 5: Model-Major TFM Execution across all folds (loads each checkpoint ONCE onto GPU!)
        if active_tfms and wdir_p is not None and tfm_fold_cache:
            from . import models as M
            from .runtime import release_foundation_gpu

            try:
                for tfm_k in active_tfms:
                    cap_c = 64 if tfm_k == "tfm_tabsil" else (80 if tfm_k in ("tfm_tabpfn35", "tfm_nori") else 96)
                    log(f"Survival TFM [{tfm_k}] across {len(tfm_fold_cache)} folds...")
                    try:
                        for fc in tfm_fold_cache:
                            top_c = _select_top_corr_cols(fc["Xf_ctx"], fc["rmst_ctx"], cap_c)
                            p_all = _predict_tfm_survival_arm(
                                tfm_k, fc["Xf_ctx"], fc["T_ctx"], fc["E_ctx"], fc["Q_all"],
                                wmap=wmap, weights_dir=wdir_p, plan=plan, seed=fc["sd"] + 101, top_idx=top_c,
                            )
                            nv_f = fc["nv"]
                            oof_store[tfm_k][fc["v_pos"]] = p_all[:nv_f]
                            te_store[tfm_k].append(p_all[nv_f:])
                            fc["f_art"]["models"][tfm_k] = {
                                "Xf_ctx": fc["Xf_ctx"].astype(np.float32),
                                "T_ctx": fc["T_ctx"].astype(np.float64),
                                "E_ctx": fc["E_ctx"].astype(np.int64),
                                "top_idx": top_c,
                                "seed": fc["sd"] + 101,
                            }
                    except Exception as exc:
                        models_skipped[tfm_k] = str(exc)[:120]
                        log(f"[SKIP] survival {tfm_k}: {exc}")
                    finally:
                        M.release_tfm_lease()
                        release_foundation_gpu()
                        release_cuda()
            finally:
                tfm_fold_cache.clear()
                M.release_tfm_lease()
                release_foundation_gpu()
                release_cuda()

        # Collect valid arms + IPCW-Calibrated CIBMTR Two-Stage Power-Law composite
        valid_keys: list[str] = []
        oofs_ok: dict[str, np.ndarray] = {}
        tes_ok: dict[str, np.ndarray] = {}
        for m in model_keys:
            if len(te_store[m]) == len(splits) and check_finite_matrix(oof_store[m]):
                pt_avg = safe_reg(np.mean(te_store[m], axis=0))
                if check_finite_matrix(pt_avg):
                    valid_keys.append(m)
                    oofs_ok[m] = oof_store[m]
                    tes_ok[m] = pt_avg
        if not valid_keys:
            raise RuntimeError("All V6.1 survival models failed to produce finite OOF predictions.")

        ipcw_src = "ipcw_cat" if "ipcw_cat" in oofs_ok else ("ipcw_lgb" if "ipcw_lgb" in oofs_ok else None)
        has_2stage = (ipcw_src is not None) and ("evt_speed_lgb" in oofs_ok)
        if has_2stage and ipcw_src is not None:
            p_ev_o = np.clip(oofs_ok[ipcw_src], 1e-4, 1.0 - 1e-4)
            p_ev_t = np.clip(tes_ok[ipcw_src], 1e-4, 1.0 - 1e-4)
            sp_mu = float(np.mean(oofs_ok["evt_speed_lgb"]))
            sp_sd = float(max(1e-9, np.std(oofs_ok["evt_speed_lgb"])))
            sp_o = 1.0 / (1.0 + np.exp(-0.7 * np.clip((oofs_ok["evt_speed_lgb"] - sp_mu) / sp_sd, -4.5, 4.5)))
            sp_t = 1.0 / (1.0 + np.exp(-0.7 * np.clip((tes_ok["evt_speed_lgb"] - sp_mu) / sp_sd, -4.5, 4.5)))
            oofs_ok["cibmtr_2stage"] = (p_ev_o ** 0.85) * (sp_o ** 0.65)
            tes_ok["cibmtr_2stage"] = (p_ev_t ** 0.85) * (sp_t ** 0.65)
            valid_keys.append("cibmtr_2stage")

        # Row-independent OOF-Quantile Probit Standardization (Z3-proven B=1 == B=N parity!)
        t_ev, e_ev = y_time_pos[eval_idx], y_event[eval_idx]
        moments: dict[str, tuple[float, float]] = {}
        oof_quantiles: dict[str, np.ndarray] = {}
        z_oofs: list[np.ndarray] = []
        z_tes: list[np.ndarray] = []
        c_scores: dict[str, float] = {}
        q_grid = np.linspace(0.0, 1.0, 256)
        for m in valid_keys:
            mu, sd = float(np.mean(oofs_ok[m])), float(max(1e-9, np.std(oofs_ok[m])))
            moments[m] = (mu, sd)
            ref_q = np.quantile(oofs_ok[m], q_grid).astype(np.float64)
            oof_quantiles[m] = ref_q
            z_oofs.append(_apply_probit_ref(oofs_ok[m], ref_q))
            z_tes.append(_apply_probit_ref(tes_ok[m], ref_q))
            c_scores[m] = round(float(harrell_c_index(t_ev, oofs_ok[m], e_ev)), 5)

        # Paradigm 6: Fast Pre-Sorted Stratified Bootstrap Probit-Space Caruana Blending
        M_cnt = len(valid_keys)
        w_final = _bootstrap_survival_caruana(z_oofs, t_ev, e_ev, model_names=valid_keys, n_boot=24, n_steps=20, seed=seed + 77)
        b_oof = safe_reg(sum(w_final[k] * z_oofs[k] for k in range(M_cnt)))
        b_te_full = safe_reg(sum(w_final[k] * z_tes[k] for k in range(M_cnt)))
        b_te = b_te_full[:0] if empty_te else b_te_full

        oof_c = float(harrell_c_index(t_ev, b_oof, e_ev))
        oof_uno = float(uno_c_index(t_ev, e_ev, t_ev, b_oof, e_ev))
        oof_grp_c: float | None = None
        if grp_arr is not None:
            g_ev = grp_arr[eval_idx]
            g_cs = []
            for gv in np.unique(g_ev):
                gm = g_ev == gv
                if int(np.sum(gm)) >= 10 and int(np.sum(e_ev[gm] == 1)) >= 3:
                    g_cs.append(harrell_c_index(t_ev[gm], b_oof[gm], e_ev[gm]))
            if g_cs:
                oof_grp_c = round(float(np.mean(g_cs)), 6)

        weights_dict = {valid_keys[k]: round(float(w_final[k]), 4) for k in range(M_cnt) if w_final[k] > 1e-4}
        log(f"Survival OOF Harrell C={oof_c:.5f} | Uno IPCW C={oof_uno:.5f} | weights={weights_dict}")

        meta = {
            "edition": eff_edition,
            "task": "survival",
            "engine_version": "6.1.0-survival-ceiling",
            "folds": len(splits),
            "split_strategy": split_kind,
            "eval_idx": eval_idx.tolist() if len(eval_idx) < len(X_tr) else None,
            "plan": describe_plan(plan),
            "models_ok": valid_keys,
            "models_skipped": models_skipped,
            "oof_c_index": round(oof_c, 6),
            "oof_uno_c_index": round(oof_uno, 6),
            "oof_group_c_index": oof_grp_c,
            "model_c_indices": c_scores,
            "weights": weights_dict,
            "sec_total": round(time.perf_counter() - t0, 2),
        }
        if deploy_out is not None:
            needed = set(weights_dict.keys())
            if "cibmtr_2stage" in needed and ipcw_src is not None:
                needed.update({ipcw_src, "evt_speed_lgb"})
            # Always keep best fast serialized non-TFM model as fallback for --fast-serve / missing weights
            non_tfm_best = max(
                (m for m in valid_keys if m not in _TFM_SURV_ARMS and m != "cibmtr_2stage"),
                key=lambda m: c_scores.get(m, 0.0),
                default=None,
            )
            if non_tfm_best is not None:
                needed.add(non_tfm_best)
            pruned_folds = []
            for fa in fold_artifacts:
                pruned_folds.append({
                    "cleaner": fa["cleaner"],
                    "cols": fa["cols"],
                    "cat_enc_maps": fa["cat_enc_maps"],
                    "med": fa["med"],
                    "scaler": fa["scaler"],
                    "probit_scaler": fa["probit_scaler"],
                    "models": {mk: mv for mk, mv in fa["models"].items() if mk in needed},
                })
            deploy_out.update({
                "version": "6.1.0",
                "edition": eff_edition,
                "kind": "survival",
                "scale_mode": "probit_ref",
                "n_train_rows": int(len(X_tr)),
                "n_features": int(X_tr.shape[1]),
                "weights": {valid_keys[k]: float(w_final[k]) for k in range(M_cnt) if w_final[k] > 1e-4},
                "fallback_model": non_tfm_best,
                "moments": moments,
                "oof_quantiles": oof_quantiles,
                "has_2stage": has_2stage and ("cibmtr_2stage" in weights_dict),
                "ipcw_src": ipcw_src or "cb_cls",
                "fold_artifacts": pruned_folds,
            })
        return b_oof, b_te, meta


def predict_v6_survival_deployed(
    X_q: pd.DataFrame,
    deploy: dict[str, Any],
    *,
    weights_dir: str | Path | None = None,
    device: str = "auto",
    vram_profile: str = "auto",
    fast_serve: bool = False,
) -> np.ndarray:
    """Zero-refit survival risk prediction from serialized fold survival models (strict B=1 == B=N parity).

    Backward compatible with both legacy V6.0.0 survival bundles and V6.1 survival ceiling bundles.
    """
    with offline_guard():
        return _predict_v6_survival_deployed_inner(
            X_q, deploy, weights_dir=weights_dir, device=device, vram_profile=vram_profile, fast_serve=fast_serve,
        )


def _predict_v6_survival_deployed_inner(
    X_q: pd.DataFrame,
    deploy: dict[str, Any],
    *,
    weights_dir: str | Path | None = None,
    device: str = "auto",
    vram_profile: str = "auto",
    fast_serve: bool = False,
) -> np.ndarray:
    import xgboost as xgb

    X_q = normalize_frame_columns(X_q).reset_index(drop=True)
    if len(X_q) == 0:
        return np.empty(0, dtype=np.float64)
    weights: dict[str, float] = deploy["weights"]
    moments: dict[str, tuple[float, float]] = deploy["moments"]
    oof_quantiles: dict[str, Any] = deploy.get("oof_quantiles") or {}
    scale_mode = str(deploy.get("scale_mode") or "rank_z_ref")
    folds = deploy["fold_artifacts"]
    n_f = len(folds)
    eff_edition = str(deploy.get("edition") or "commercial")
    wdir_p = Path(weights_dir) if weights_dir is not None else None
    wmap = _resolve_surv_weights(wdir_p, eff_edition) if (not fast_serve and wdir_p is not None) else {}
    # Derive plan from saved training geometry (NEVER len(X_q)) so B=1 == B=N parity holds strictly!
    n_plan = int(deploy.get("n_train_rows") or 1_000)
    d_plan = int(deploy.get("n_features") or max(1, X_q.shape[1]))
    plan = make_run_plan(n_plan, d_plan, device="cpu" if fast_serve else device, vram_profile=vram_profile)

    preds_acc: dict[str, np.ndarray] = {}
    has_cb = any(
        any(mk.startswith(("cb_", "ipcw_cat", "dischaz_cat")) for mk in fa["models"])
        for fa in folds
    )
    if has_cb:
        from catboost import CatBoostClassifier, CatBoostRegressor

    # 1. Precompute per-fold feature views & score all fast non-TFM serialized models
    fold_xt_list: list[np.ndarray] = []
    tfm_jobs: dict[str, list[tuple[np.ndarray, dict[str, Any]]]] = {}
    req_wkey = {
        "tfm_kumo": "kumo_medium_reg",
        "tfm_tabicl": "tabicl_reg",
        "tfm_nori": "nori_1_5",
        "tfm_tabsil": "tabsil15",
        "tfm_tabpfn35": "tabpfn35",
    }
    for fa in folds:
        Xc = fa["cleaner"].transform(X_q)
        df_n = apply_numeric_freq_state(Xc, fa["cat_enc_maps"])
        for c in fa["cols"]:
            if c not in df_n.columns:
                df_n[c] = np.float32(np.nan)
        Xt_np = df_n[fa["cols"]].to_numpy(dtype=np.float32)
        fold_xt_list.append(Xt_np)
        At = np.where(np.isfinite(Xt_np), Xt_np, fa["med"])
        z = np.clip(fa["scaler"].transform(At), -1e3, 1e3).astype(np.float32)
        St = (z / np.sqrt(1.0 + (z / 3.0) ** 2)).astype(np.float32)
        Zt = fa["probit_scaler"].transform(Xt_np) if "probit_scaler" in fa else None

        dte = xgb.DMatrix(Xt_np)
        for mk, mv in fa["models"].items():
            if mk in _TFM_SURV_ARMS:
                if (not fast_serve) and (wdir_p is not None) and (req_wkey.get(mk, "") in wmap):
                    tfm_jobs.setdefault(mk, []).append((Xt_np, mv))
                continue
            elif mk in ("cox_ridge", "rkhs_poly2", "rkhs_gap", "spline_pair"):
                if Zt is None:
                    continue
                p = mv.predict(Zt)
            elif mk == "nn_pair":
                p = _predict_surv_mlp_numpy(St, mv["state_dict"])
            elif mk == "xgb_cox":
                ms = mv if isinstance(mv, list) else [mv]
                ps = []
                for m_i in ms:
                    bi = getattr(m_i, "best_iteration", None)
                    kw_p = {"iteration_range": (0, int(bi) + 1)} if (bi is not None and int(bi) >= 0) else {}
                    ps.append(m_i.predict(dte, output_margin=True, **kw_p))
                p = np.mean(ps, axis=0)
            elif mk == "xgb_aft":
                ms = mv if isinstance(mv, list) else [mv]
                ps = []
                for m_i in ms:
                    bi = getattr(m_i, "best_iteration", None)
                    kw_p = {"iteration_range": (0, int(bi) + 1)} if (bi is not None and int(bi) >= 0) else {}
                    ps.append(-np.log(np.maximum(1e-6, m_i.predict(dte, **kw_p))))
                p = np.mean(ps, axis=0)
            elif mk in ("lgb_km", "lgb_bj", "evt_speed_lgb", "ipcw_lgb"):
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
                    p = mv.predict(Xt_np)
            elif mk == "et_mart":
                p = mv.predict(At)
            elif mk == "ridge_km":
                p = mv.predict(St)
            elif mk in ("cb_cox", "cb_km", "cb_bj"):
                with tempfile.TemporaryDirectory(prefix="omni_scb_p_") as td:
                    mp = Path(td) / "m.cbm"
                    mp.write_bytes(mv)
                    m = CatBoostRegressor(); m.load_model(str(mp))
                    p = m.predict(Xt_np)
            elif mk == "cb_aft_multi":
                ps = []
                with tempfile.TemporaryDirectory(prefix="omni_scba_p_") as td:
                    for idx_b, raw_b in enumerate(mv):
                        mp = Path(td) / f"a_{idx_b}.cbm"
                        mp.write_bytes(raw_b)
                        m = CatBoostRegressor(); m.load_model(str(mp))
                        ps.append(-np.asarray(m.predict(Xt_np), dtype=np.float64))
                p = np.mean(ps, axis=0)
            elif mk == "ipcw_cat":
                ps = []
                with tempfile.TemporaryDirectory(prefix="omni_scbi_p_") as td:
                    for idx_b, raw_b in enumerate(mv):
                        mp = Path(td) / f"i_{idx_b}.cbm"
                        mp.write_bytes(raw_b)
                        m = CatBoostClassifier(); m.load_model(str(mp))
                        ps.append(np.asarray(m.predict_proba(Xt_np)[:, 1], dtype=np.float64))
                p = np.mean(ps, axis=0)
            elif mk == "dischaz_cat":
                bins = np.asarray(mv["bins"], dtype=np.float64)
                active_bins = mv.get("active_bins")
                bin_iter = [int(k) for k in active_bins] if active_bins is not None else list(range(len(bins) - 1))
                use_trap = str(mv.get("quad") or "") == "trap"
                with tempfile.TemporaryDirectory(prefix="omni_scbd_p_") as td:
                    mp = Path(td) / "d.cbm"
                    mp.write_bytes(mv["cbm"])
                    m = CatBoostClassifier(); m.load_model(str(mp))
                    nq = len(Xt_np)
                    surv = np.ones(nq, dtype=np.float64)
                    rmst = np.zeros(nq, dtype=np.float64)
                    for k in bin_iter:
                        hk = np.clip(m.predict_proba(np.hstack([Xt_np, np.full((nq, 1), k, dtype=np.float32)]))[:, 1], 0.0, 0.999)
                        s_prev = surv
                        surv = surv * (1.0 - hk)
                        rmst += (0.5 * (s_prev + surv) if use_trap else surv) * float(bins[k + 1] - bins[k])
                    p = -rmst
            elif mk == "cb_cls":
                with tempfile.TemporaryDirectory(prefix="omni_scbc_p_") as td:
                    mp = Path(td) / "m.cbm"
                    mp.write_bytes(mv)
                    m = CatBoostClassifier(); m.load_model(str(mp))
                    p = m.predict_proba(Xt_np)[:, 1]
            else:
                continue
            p = np.asarray(p, dtype=np.float64).reshape(-1)
            preds_acc[mk] = preds_acc.get(mk, np.zeros(len(X_q), dtype=np.float64)) + p / n_f

    # 2. Model-Major TFM Serving across folds (loads each checkpoint ONCE onto GPU!)
    if tfm_jobs and wdir_p is not None:
        from . import models as M
        from .runtime import release_foundation_gpu

        try:
            for mk in _TFM_SURV_ARMS:
                jobs = tfm_jobs.get(mk)
                if not jobs:
                    continue
                try:
                    acc_m = np.zeros(len(X_q), dtype=np.float64)
                    for Xt_np, mv in jobs:
                        p = _predict_tfm_survival_arm(
                            mk, mv["Xf_ctx"], mv["T_ctx"], mv["E_ctx"], Xt_np,
                            wmap=wmap, weights_dir=wdir_p, plan=plan, seed=int(mv.get("seed", 42)), top_idx=mv.get("top_idx"),
                        )
                        acc_m += np.asarray(p, dtype=np.float64).reshape(-1) / float(len(jobs))
                    preds_acc[mk] = acc_m
                finally:
                    M.release_tfm_lease()
                    release_foundation_gpu()
                    release_cuda()
        finally:
            M.release_tfm_lease()
            release_foundation_gpu()
            release_cuda()

    ipcw_src = str(deploy.get("ipcw_src") or "cb_cls")
    if deploy.get("has_2stage") and ipcw_src in preds_acc and "evt_speed_lgb" in preds_acc:
        p_ev = np.clip(preds_acc[ipcw_src], 1e-4, 1.0 - 1e-4)
        sp_mu, sp_sd = moments["evt_speed_lgb"]
        sp_sig = 1.0 / (1.0 + np.exp(-0.7 * np.clip((preds_acc["evt_speed_lgb"] - sp_mu) / sp_sd, -4.5, 4.5)))
        preds_acc["cibmtr_2stage"] = (p_ev ** 0.85) * (sp_sig ** 0.65)

    out = np.zeros(len(X_q), dtype=np.float64)
    w_sum = 0.0
    for mk, wi in weights.items():
        if mk not in preds_acc:
            continue
        if scale_mode == "probit_ref" and mk in oof_quantiles:
            z_t = _apply_probit_ref(preds_acc[mk], oof_quantiles[mk])
        else:
            mu, sd = moments[mk]
            z_t = _apply_rank_z_ref(preds_acc[mk], mu, sd, oof_quantiles.get(mk))
        out += wi * z_t
        w_sum += wi

    if w_sum <= 1e-12:
        # Pure-serialized fallback when all weighted arms were TFMs and --fast-serve / missing weights was used
        fb = deploy.get("fallback_model")
        if fb and fb in preds_acc:
            if scale_mode == "probit_ref" and fb in oof_quantiles:
                return safe_reg(_apply_probit_ref(preds_acc[fb], oof_quantiles[fb]))
            mu, sd = moments[fb]
            return safe_reg(_apply_rank_z_ref(preds_acc[fb], mu, sd, oof_quantiles.get(fb)))
        if preds_acc:
            k0 = next(iter(preds_acc))
            return safe_reg(preds_acc[k0])
        return np.zeros(len(X_q), dtype=np.float64)
    return safe_reg(out / w_sum)
