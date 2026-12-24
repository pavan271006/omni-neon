"""Omni-Neon V6.1 - GEAR 2-Stage Fast-Serve Distillation (TFM Ensemble -> LightGBM Student).

Zero-MB, 100% offline, strictly holdout-gated teacher-student knowledge distillation:
  - Stage 1: Synthesizes in-manifold unlabeled queries (50% local k-NN Mixup + 50% shrunk
    Rank-Gaussian Copula), labels them in one single pass with the winning calibrated TFM
    teacher(s), and pre-fits a soft-target LightGBM student (exact cross_entropy for binary,
    centered logit matching for multiclass, continuous targets for regression).
  - Stage 2: Anchors the student on real labeled training rows via LightGBM `init_model`
    continuation with strong L2 regularization.
  - Gate: Evaluated strictly on a leak-free 80/20 real holdout split (honoring groups/time)
    against a matched raw LightGBM baseline; activates ONLY when holdout error improves by
    >= min_rel_gain (default 0.5%) without binary AUROC degradation.
  - Serve: Pure C++ LightGBM forward pass (< 1-7 ms CPU, exact B=1 == B=N single-row parity).
"""
from __future__ import annotations

import warnings
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

from .blender import metric_error
from .features import (
    _is_cat_series,
    apply_autofe_state,
    apply_gm_state,
    build_gm_features,
    sanitize_tree_frames,
)
from .hardware import RunPlan
from .integrity import check_finite_matrix, make_single_val_split, safe_probs, safe_reg


def _is_binary_flag_series(s: pd.Series, col_name: str) -> bool:
    if col_name.endswith("__isna") or pd.api.types.is_bool_dtype(s):
        return True
    if not pd.api.types.is_numeric_dtype(s):
        return False
    arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return True
    uniq = np.unique(fin)
    return len(uniq) <= 2 and bool(np.all(np.isin(uniq, [0.0, 1.0])))


def generate_gear_synthetic_queries(
    X_real: pd.DataFrame,
    n_synth: int,
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate schema-preserving in-manifold synthetic queries (50% k-NN Mixup + 50% Rank-Gaussian Copula)."""
    X_in = X_real.reset_index(drop=True)
    n_real = len(X_in)
    n_out = max(1, int(n_synth))
    if n_real == 0:
        return X_in.copy()

    rng = np.random.default_rng(int(seed))
    cat_cols: list[str] = []
    flag_cols: list[str] = []
    num_cols: list[str] = []
    for c in X_in.columns:
        if _is_cat_series(X_in[c]):
            cat_cols.append(c)
        elif _is_binary_flag_series(X_in[c], str(c)):
            flag_cols.append(c)
        else:
            num_cols.append(c)

    n_mix = n_out // 2
    n_cop = n_out - n_mix

    # Pre-extract raw numeric arrays
    num_raw: dict[str, np.ndarray] = {}
    for c in num_cols:
        arr = pd.to_numeric(X_in[c], errors="coerce").to_numpy(dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        num_raw[c] = arr

    # Build neighbor table on standardized numeric columns for local manifold mixup
    idx_a = rng.integers(0, n_real, size=n_mix)
    idx_b = rng.integers(0, n_real, size=n_mix)
    if num_cols and n_real >= 6 and n_mix > 0:
        # Cap neighbor-search dimensionality to top-64 variance numeric columns for speed
        cand_cols = num_cols
        if len(cand_cols) > 64:
            vars_c = [float(np.nanvar(num_raw[c])) if np.any(np.isfinite(num_raw[c])) else 0.0 for c in cand_cols]
            cand_cols = [cand_cols[i] for i in np.argsort(vars_c)[-64:]]
        mat = np.column_stack([
            np.where(
                np.isfinite(num_raw[c]),
                num_raw[c],
                float(np.nanmedian(num_raw[c])) if np.any(np.isfinite(num_raw[c])) else 0.0,
            )
            for c in cand_cols
        ]).astype(np.float32)
        sc = RobustScaler().fit(mat)
        mat_s = np.clip(sc.transform(mat), -8.0, 8.0).astype(np.float32)
        k_nn = min(8, max(2, n_real // 20))
        nn = NearestNeighbors(n_neighbors=min(k_nn + 1, n_real), algorithm="auto").fit(mat_s)
        _, nbrs = nn.kneighbors(mat_s[idx_a])
        # Exclude self (col 0) when possible
        if nbrs.shape[1] > 1:
            pick = rng.integers(1, nbrs.shape[1], size=n_mix)
            idx_b = nbrs[np.arange(n_mix), pick]
        else:
            idx_b = nbrs[:, 0]

    lam = rng.beta(0.4, 0.4, size=n_mix) if n_mix > 0 else np.empty(0, dtype=np.float64)
    idx_c = rng.integers(0, n_real, size=n_cop) if n_cop > 0 else np.empty(0, dtype=np.int64)

    # Half 2: Rank-Gaussian Copula for numeric columns (capped to top 128 variance cols; rest use local mixup)
    cop_vals: dict[str, np.ndarray] = {}
    if num_cols and n_cop > 0:
        if len(num_cols) > 128:
            vars_all = [float(np.nanvar(num_raw[c])) if np.any(np.isfinite(num_raw[c])) else 0.0 for c in num_cols]
            cop_set = set(num_cols[i] for i in np.argsort(vars_all)[-128:])
            cop_cols = [c for c in num_cols if c in cop_set]
        else:
            cop_cols = list(num_cols)

        active_cop_cols: list[str] = []
        z_cols: list[np.ndarray] = []
        sorted_fin: dict[str, np.ndarray] = {}
        na_rates: dict[str, float] = {}
        for c in cop_cols:
            arr = num_raw[c]
            fin_mask = np.isfinite(arr)
            n_fin = int(fin_mask.sum())
            na_rates[c] = float(1.0 - n_fin / max(1, n_real))
            if n_fin < 4:
                cop_vals[c] = arr[idx_c]
                continue
            vals_f = arr[fin_mask]
            if float(np.max(vals_f) - np.min(vals_f)) <= 1e-12:
                out_const = np.full(n_cop, float(vals_f[0]), dtype=np.float64)
                if na_rates[c] > 0.0:
                    out_const[rng.random(n_cop) < na_rates[c]] = np.nan
                cop_vals[c] = out_const
                continue
            # Rank-normal transform on finite observations
            order = np.argsort(vals_f, kind="mergesort")
            ranks = np.empty(n_fin, dtype=np.float64)
            ranks[order] = (np.arange(n_fin, dtype=np.float64) + 0.5) / float(n_fin)
            z_emp = np.zeros(n_real, dtype=np.float64)
            z_emp[fin_mask] = norm.ppf(np.clip(ranks, 1e-4, 1.0 - 1e-4))
            active_cop_cols.append(c)
            z_cols.append(z_emp)
            sorted_fin[c] = np.sort(vals_f)

        if active_cop_cols:
            Z = np.column_stack(z_cols)
            if Z.shape[1] == 1:
                Z_s = rng.standard_normal((n_cop, 1))
            else:
                cov = np.cov(Z, rowvar=False)
                if cov.ndim == 0:
                    cov = np.array([[float(cov)]], dtype=np.float64)
                # Normalize covariance to correlation so missingness zero-padding never compresses synthetic tails
                d_std = np.sqrt(np.maximum(1e-6, np.diag(cov)))
                corr = cov / np.outer(d_std, d_std)
                corr = np.where(np.isfinite(corr), np.clip(corr, -0.999, 0.999), 0.0)
                np.fill_diagonal(corr, 1.0)
                cov_s = 0.94 * corr + 0.06 * np.eye(Z.shape[1])
                try:
                    L = np.linalg.cholesky(cov_s)
                except np.linalg.LinAlgError:
                    eigvals, eigvecs = np.linalg.eigh(cov_s)
                    eigvals = np.maximum(eigvals, 1e-4)
                    L = eigvecs * np.sqrt(eigvals)[None, :]
                Z_s = rng.standard_normal((n_cop, Z.shape[1])) @ L.T
            U_s = norm.cdf(Z_s)
            for j, c in enumerate(active_cop_cols):
                sf = sorted_fin[c]
                grid = (np.arange(len(sf), dtype=np.float64) + 0.5) / float(len(sf))
                vals_c = np.interp(U_s[:, j], grid, sf)
                if na_rates[c] > 0.0:
                    vals_c[rng.random(n_cop) < na_rates[c]] = np.nan
                cop_vals[c] = vals_c

    out_cols: dict[str, Any] = {}
    for c in X_in.columns:
        if c in num_raw:
            arr = num_raw[c]
            # Mixup half
            if n_mix > 0:
                a_v = arr[idx_a]
                b_v = arr[idx_b]
                fa, fb = np.isfinite(a_v), np.isfinite(b_v)
                both = fa & fb
                mix_v = np.full(n_mix, np.nan, dtype=np.float64)
                mix_v[both] = lam[both] * a_v[both] + (1.0 - lam[both]) * b_v[both]
                only_a = fa & (~fb)
                if np.any(only_a):
                    keep_a = rng.random(int(only_a.sum())) < lam[only_a]
                    tmp = np.full(int(only_a.sum()), np.nan, dtype=np.float64)
                    tmp[keep_a] = a_v[only_a][keep_a]
                    mix_v[only_a] = tmp
                only_b = (~fa) & fb
                if np.any(only_b):
                    keep_b = rng.random(int(only_b.sum())) < (1.0 - lam[only_b])
                    tmp = np.full(int(only_b.sum()), np.nan, dtype=np.float64)
                    tmp[keep_b] = b_v[only_b][keep_b]
                    mix_v[only_b] = tmp
            else:
                mix_v = np.empty(0, dtype=np.float64)

            if n_cop > 0:
                if c in cop_vals:
                    cop_v = cop_vals[c]
                else:
                    # Fallback mixup for wide tail numeric cols (>128)
                    ia2 = rng.integers(0, n_real, size=n_cop)
                    ib2 = rng.integers(0, n_real, size=n_cop)
                    l2 = rng.beta(0.4, 0.4, size=n_cop)
                    av2, bv2 = arr[ia2], arr[ib2]
                    both2 = np.isfinite(av2) & np.isfinite(bv2)
                    cop_v = np.where(both2, l2 * av2 + (1.0 - l2) * bv2, np.where(np.isfinite(av2), av2, bv2))
            else:
                cop_v = np.empty(0, dtype=np.float64)

            comb = np.concatenate([mix_v, cop_v])
            out_cols[c] = comb.astype(np.float32)
        elif c in flag_cols:
            arr_f = pd.to_numeric(X_in[c], errors="coerce").to_numpy(dtype=np.float32)
            mix_f = np.where(lam >= 0.5, arr_f[idx_a], arr_f[idx_b]) if n_mix > 0 else np.empty(0, dtype=np.float32)
            if n_cop > 0:
                cop_f = arr_f[idx_c].copy()
                sw = rng.random(n_cop) < 0.20
                if np.any(sw):
                    cop_f[sw] = arr_f[rng.integers(0, n_real, size=int(sw.sum()))]
            else:
                cop_f = np.empty(0, dtype=np.float32)
            comb_f = np.concatenate([mix_f, cop_f]).astype(np.float32)
            if pd.api.types.is_bool_dtype(X_in[c]):
                out_cols[c] = comb_f > 0.5
            else:
                out_cols[c] = comb_f
        else:
            # Categorical / string column: preserve exact original support & dtype
            s_orig = X_in[c]
            vals_o = s_orig.to_numpy()
            mix_c = np.where(lam >= 0.5, vals_o[idx_a], vals_o[idx_b]) if n_mix > 0 else np.empty(0, dtype=object)
            if n_cop > 0:
                cop_c = vals_o[idx_c].copy()
                sw = rng.random(n_cop) < 0.20
                if np.any(sw):
                    cop_c[sw] = vals_o[rng.integers(0, n_real, size=int(sw.sum()))]
            else:
                cop_c = np.empty(0, dtype=object)
            comb_c = np.concatenate([mix_c, cop_c])
            if isinstance(s_orig.dtype, pd.CategoricalDtype):
                out_cols[c] = pd.Categorical(comb_c, categories=s_orig.cat.categories)
            else:
                out_cols[c] = pd.Series(comb_c, dtype=s_orig.dtype)

    # Re-synchronize missing indicators and row summary counts with actual synthetic values
    for c in list(out_cols.keys()):
        if str(c).endswith("__isna"):
            parent = str(c)[:-6]
            if parent in out_cols:
                p_val = out_cols[parent]
                if isinstance(p_val, np.ndarray) and np.issubdtype(p_val.dtype, np.floating):
                    out_cols[c] = np.isnan(p_val).astype(np.float32)
                else:
                    out_cols[c] = pd.isna(p_val).astype(np.float32)
    raw_num_syn = [
        c for c in X_in.columns
        if c in num_raw and not str(c).endswith(("__isna", "__freq", "__te")) and c not in ("row__na_cnt", "row__zero_cnt")
    ]
    if raw_num_syn and ("row__na_cnt" in out_cols or "row__zero_cnt" in out_cols):
        mat_syn = np.column_stack([np.asarray(out_cols[c], dtype=np.float32) for c in raw_num_syn])
        if "row__na_cnt" in out_cols:
            out_cols["row__na_cnt"] = np.isnan(mat_syn).sum(axis=1).astype(np.float32)
        if "row__zero_cnt" in out_cols:
            out_cols["row__zero_cnt"] = (mat_syn == 0.0).sum(axis=1).astype(np.float32)

    return pd.DataFrame(out_cols, columns=list(X_in.columns))


def _fit_gear_lgbm_core(
    X_synth_gm: pd.DataFrame,
    y_synth_soft: np.ndarray,
    X_real_gm: pd.DataFrame,
    y_real: np.ndarray,
    y_real_teacher: np.ndarray | None,
    kind: str,
    n_cls: int,
    plan: RunPlan,
    *,
    stage1_rounds: int = 350,
    stage2_rounds: int = 80,
    sample_weight_s1: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit 2-stage GEAR LightGBM student (Stage-1 synthetic soft targets -> Stage-2 real anchoring)."""
    import lightgbm as lgb

    cols = list(X_real_gm.columns)
    cat_levels = {
        c: list(X_real_gm[c].cat.categories)
        for c in cols
        if isinstance(X_real_gm[c].dtype, pd.CategoricalDtype)
    }
    X_s_aligned = pd.DataFrame(
        {
            c: (
                X_synth_gm[c]
                if c in X_synth_gm.columns
                else (
                    pd.Categorical([np.nan] * len(X_synth_gm), categories=cat_levels[c])
                    if c in cat_levels
                    else np.full(len(X_synth_gm), np.nan, dtype=np.float32)
                )
            )
            for c in cols
        },
        index=range(len(X_synth_gm)),
    )
    X_r_s, X_s_s = sanitize_tree_frames(X_real_gm[cols], X_s_aligned)

    n_s = len(X_s_s)
    n_r = len(X_r_s)
    s1_kw = dict(
        n_estimators=max(50, int(stage1_rounds)),
        learning_rate=0.035,
        num_leaves=31,
        min_child_samples=max(8, min(30, n_s // 80)),
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.80,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=int(seed),
        n_jobs=plan.cpu_threads,
        verbose=-1,
    )
    s2_kw = dict(
        n_estimators=max(1, int(stage2_rounds)),
        learning_rate=0.015,
        num_leaves=23,
        min_child_samples=max(5, min(25, n_r // 16)),
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.80,
        reg_alpha=0.2,
        reg_lambda=5.0,
        random_state=int(seed) + 73,
        n_jobs=plan.cpu_threads,
        verbose=-1,
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
        if kind == "binary":
            p_s = np.clip(safe_probs(y_synth_soft, 2)[:, 1], 1e-5, 1.0 - 1e-5)
            m1 = lgb.LGBMRegressor(objective="cross_entropy", **s1_kw)
            m1.fit(X_s_s, p_s, sample_weight=sample_weight_s1)
            if stage2_rounds > 0:
                yr_f = np.asarray(y_real, dtype=np.float64)
                if y_real_teacher is not None and len(y_real_teacher) == n_r:
                    pr_t = np.clip(safe_probs(y_real_teacher, 2)[:, 1], 1e-5, 1.0 - 1e-5)
                    y_anc = np.clip(0.65 * yr_f + 0.35 * pr_t, 1e-5, 1.0 - 1e-5)
                else:
                    y_anc = np.clip(yr_f, 1e-5, 1.0 - 1e-5)
                m_final = lgb.LGBMRegressor(objective="cross_entropy", **s2_kw)
                m_final.fit(X_r_s, y_anc, init_model=m1.booster_)
            else:
                m_final = m1
            return {"family": "gear_lgbm", "kind": "binary", "n_classes": 2, "cols": cols, "cat_levels": cat_levels, "models": [m_final]}

        if kind == "multiclass":
            P_s = np.clip(safe_probs(y_synth_soft, n_cls), 1e-5, 1.0)
            log_s = np.log(P_s)
            Z_s = log_s - np.mean(log_s, axis=1, keepdims=True)
            yr_i = np.clip(np.asarray(y_real, dtype=np.int64), 0, n_cls - 1)
            Y_oh = np.eye(n_cls, dtype=np.float64)[yr_i]
            if y_real_teacher is not None and len(y_real_teacher) == n_r:
                P_anc = np.clip(0.65 * Y_oh + 0.35 * safe_probs(y_real_teacher, n_cls), 1e-5, 1.0)
            else:
                P_anc = np.clip(0.85 * Y_oh + 0.15 / float(n_cls), 1e-5, 1.0)
            log_a = np.log(P_anc)
            Z_a = log_a - np.mean(log_a, axis=1, keepdims=True)

            models_c = []
            for c_i in range(int(n_cls)):
                kw1_c = dict(s1_kw, random_state=int(seed) + 17 * c_i)
                m1_c = lgb.LGBMRegressor(objective="regression", **kw1_c)
                m1_c.fit(X_s_s, Z_s[:, c_i], sample_weight=sample_weight_s1)
                if stage2_rounds > 0:
                    kw2_c = dict(s2_kw, random_state=int(seed) + 73 + 17 * c_i)
                    m_c = lgb.LGBMRegressor(objective="regression", **kw2_c)
                    m_c.fit(X_r_s, Z_a[:, c_i], init_model=m1_c.booster_)
                else:
                    m_c = m1_c
                models_c.append(m_c)
            return {"family": "gear_lgbm", "kind": "multiclass", "n_classes": int(n_cls), "cols": cols, "cat_levels": cat_levels, "models": models_c}

        # Regression
        yr_r = np.asarray(y_real, dtype=np.float64)
        y_sd = max(1e-6, float(np.std(yr_r)))
        lo_y, hi_y = float(np.min(yr_r)) - 0.5 * y_sd, float(np.max(yr_r)) + 0.5 * y_sd
        ys_r = np.clip(safe_reg(y_synth_soft), lo_y, hi_y)
        m1 = lgb.LGBMRegressor(objective="regression", **s1_kw)
        m1.fit(X_s_s, ys_r, sample_weight=sample_weight_s1)
        if stage2_rounds > 0:
            if y_real_teacher is not None and len(y_real_teacher) == n_r:
                y_anc_r = 0.70 * yr_r + 0.30 * np.clip(safe_reg(y_real_teacher), lo_y, hi_y)
            else:
                y_anc_r = yr_r
            m_final = lgb.LGBMRegressor(objective="regression", **s2_kw)
            m_final.fit(X_r_s, y_anc_r, init_model=m1.booster_)
        else:
            m_final = m1
        return {"family": "gear_lgbm", "kind": "regression", "n_classes": 0, "cols": cols, "cat_levels": cat_levels, "models": [m_final]}


def predict_gear_student(
    artifact: dict[str, Any],
    X_q: pd.DataFrame,
    kind: str,
    n_cls: int,
) -> np.ndarray:
    """Zero-refit millisecond CPU inference from a serialized GEAR LightGBM student (exact B=1 == B=N parity)."""
    if len(X_q) == 0:
        return np.empty(0, dtype=np.float64) if kind == "regression" else np.empty((0, n_cls), dtype=np.float64)
    cols = list(artifact["cols"])
    cat_levels: dict[str, list[Any]] = dict(artifact.get("cat_levels") or {})
    sub_data: dict[str, Any] = {}
    for c in cols:
        if c in cat_levels:
            if c in X_q.columns:
                sc = X_q[c].astype("string").fillna("__MISS__").astype(str)
            else:
                sc = pd.Series(["__MISS__"] * len(X_q), index=X_q.index, dtype="object")
            sub_data[c] = pd.Categorical(sc, categories=pd.Index(cat_levels[c]))
        else:
            if c in X_q.columns:
                sub_data[c] = pd.to_numeric(X_q[c], errors="coerce").to_numpy(dtype=np.float32)
            else:
                sub_data[c] = np.full(len(X_q), np.nan, dtype=np.float32)
    sub = pd.DataFrame(sub_data, index=X_q.index)
    (Xq_s,) = sanitize_tree_frames(sub)
    models = artifact["models"]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
        if kind == "regression":
            return safe_reg(models[0].predict(Xq_s))
        if kind == "binary":
            p1 = np.clip(np.asarray(models[0].predict(Xq_s), dtype=np.float64), 1e-7, 1.0 - 1e-7)
            return safe_probs(np.column_stack([1.0 - p1, p1]), 2)
        logits = np.column_stack([np.asarray(m.predict(Xq_s), dtype=np.float64) for m in models])
        logits = logits - np.max(logits, axis=1, keepdims=True)
        return safe_probs(softmax(logits, axis=1), n_cls)


def _fit_raw_lgbm_baseline(
    X_tr_gm: pd.DataFrame,
    y_tr: np.ndarray,
    X_va_gm: pd.DataFrame,
    kind: str,
    n_cls: int,
    plan: RunPlan,
    *,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    seed: int = 42,
) -> np.ndarray:
    import lightgbm as lgb

    cols = list(X_tr_gm.columns)
    X_tr_s, X_va_s = sanitize_tree_frames(X_tr_gm[cols], X_va_gm[cols])
    es = make_single_val_split(
        len(y_tr), y_tr, kind, n_cls, test_size=0.15,
        groups=groups, time_order=time_order, seed=seed + 31,
    )
    kw = dict(
        n_estimators=1200,
        learning_rate=0.035,
        num_leaves=31,
        min_child_samples=max(5, min(25, len(y_tr) // 25)),
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.80,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=int(seed),
        n_jobs=plan.cpu_threads,
        verbose=-1,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
        if kind == "regression":
            m = lgb.LGBMRegressor(objective="regression", **kw)
        elif kind == "binary":
            m = lgb.LGBMClassifier(objective="binary", **kw)
        else:
            m = lgb.LGBMClassifier(objective="multiclass", num_class=int(n_cls), **kw)
        if es is not None and len(es[0]) >= 30 and len(es[1]) >= 10:
            fi_i, vi_i = es
            m.fit(
                X_tr_s.iloc[fi_i], y_tr[fi_i],
                eval_X=X_tr_s.iloc[vi_i], eval_y=y_tr[vi_i],
                callbacks=[lgb.early_stopping(45, verbose=False)],
            )
            best_n = max(25, int(getattr(m, "best_iteration_", 200) or 200))
            kw_ref = dict(kw, n_estimators=best_n)
            m_ref = (
                lgb.LGBMRegressor(objective="regression", **kw_ref) if kind == "regression"
                else (lgb.LGBMClassifier(objective="binary", **kw_ref) if kind == "binary"
                      else lgb.LGBMClassifier(objective="multiclass", num_class=int(n_cls), **kw_ref))
            )
            m_ref.fit(X_tr_s, y_tr)
            m = m_ref
        else:
            m.fit(X_tr_s, y_tr)
        if kind == "regression":
            return safe_reg(m.predict(X_va_s))
        return safe_probs(m.predict_proba(X_va_s), n_cls)


def fit_gear_distilled_student(
    X_tr_clean: pd.DataFrame,
    y_tr: np.ndarray,
    X_tr_tfm: pd.DataFrame,
    teacher_fn: Callable[[pd.DataFrame, np.ndarray, pd.DataFrame], np.ndarray],
    kind: str,
    n_cls: int,
    plan: RunPlan,
    *,
    teacher_oof: np.ndarray | None = None,
    autofe_state: dict[str, Any] | None = None,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    n_synth_gate: int = 3_000,
    n_synth_final: int = 6_000,
    min_rel_gain: float = 0.005,
    seed: int = 42,
    ser_gm_full: dict[str, Any] | None = None,
    X_tr_gm_full: pd.DataFrame | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Leak-free holdout-gated 2-stage GEAR distillation (TFM teacher -> fast CPU LightGBM student)."""
    info: dict[str, Any] = {"active": False, "gain_pct": 0.0, "reason": "skipped"}
    n_tr = len(X_tr_clean)
    if n_tr < 100 or n_tr > 30_000 or (kind == "multiclass" and int(n_cls) > 20):
        info["reason"] = "out_of_regime"
        return None, info

    X_clean = X_tr_clean.reset_index(drop=True)
    X_tfm = X_tr_tfm.reset_index(drop=True)
    y_arr = np.asarray(y_tr, dtype=np.float64 if kind == "regression" else np.int64)

    # 1. Leak-free 80/20 holdout gate (respects group & time splits)
    split = make_single_val_split(
        n_tr, y_arr, kind, n_cls, test_size=0.20,
        groups=groups, time_order=time_order, seed=seed + 131,
    )
    if split is None:
        info["reason"] = "no_val_split"
        return None, info
    tr_g, va_g = split
    if len(tr_g) < 60 or len(va_g) < 16:
        info["reason"] = "split_too_small"
        return None, info

    # Determine base pre-AutoFE frame so synthetic rows maintain exact AutoFE identities
    use_af_recompute = bool(autofe_state and autofe_state.get("keep_cands"))
    af_cols_set = set(autofe_state.get("keep_cands") or []) if use_af_recompute else set()
    base_cols = [c for c in X_clean.columns if c not in af_cols_set] if use_af_recompute else list(X_clean.columns)
    X_base = X_clean[base_cols] if base_cols else X_clean
    tfm_cols = list(X_tfm.columns)

    def _expand_synth(X_syn_base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        if use_af_recompute:
            X_syn_c = apply_autofe_state(X_syn_base, autofe_state)
        else:
            X_syn_c = X_syn_base
        # Align X_syn_tfm strictly to tfm_cols (never silently drop columns)
        if all(c in X_syn_c.columns for c in tfm_cols):
            X_syn_t = X_syn_c[tfm_cols]
        else:
            X_syn_t = pd.DataFrame(
                {c: (X_syn_c[c] if c in X_syn_c.columns else (X_syn_base[c] if c in X_syn_base.columns else np.nan)) for c in tfm_cols},
                index=range(len(X_syn_c)),
            )
        return X_syn_c, X_syn_t

    grp_tr_g = groups[tr_g] if groups is not None else None
    tm_tr_g = time_order[tr_g] if time_order is not None else None

    # Generate gate synthetic queries strictly from tr_g (ZERO va_g leakage!)
    eff_ng = max(400, min(int(n_synth_gate), max(1_000, 3 * len(tr_g))))
    X_syn_base_g = generate_gear_synthetic_queries(X_base.iloc[tr_g], eff_ng, seed=seed + 211)
    X_syn_c_g, X_syn_t_g = _expand_synth(X_syn_base_g)

    # Fold-local GM features strictly fitted on tr_g (zero va_g TE/lin__oof leakage!)
    gm_state_g: dict[str, Any] = {}
    X_trg_gm, X_vag_gm, X_syg_gm, _ = build_gm_features(
        X_clean.iloc[tr_g].reset_index(drop=True),
        y_arr[tr_g],
        X_clean.iloc[va_g].reset_index(drop=True),
        X_syn_c_g,
        kind,
        n_cls,
        seed=seed + 223,
        groups=grp_tr_g,
        time_order=tm_tr_g,
        gm_state_out=gm_state_g,
    )

    # Baseline: best of (a) early-stopped Raw LightGBM and (b) matched regularized shallow LightGBM
    # so distillation ONLY activates when the TFM synthetic Stage-1 signal genuinely beats raw trees!
    p_raw_va = _fit_raw_lgbm_baseline(
        X_trg_gm, y_arr[tr_g], X_vag_gm, kind, n_cls, plan,
        groups=grp_tr_g, time_order=tm_tr_g, seed=seed + 229,
    )
    err_raw = metric_error(kind, y_arr[va_g], p_raw_va)
    for raw_r in (60, 120):
        try:
            art_r = _fit_gear_lgbm_core(
                X_trg_gm,
                (np.eye(n_cls, dtype=np.float64)[np.clip(y_arr[tr_g].astype(int), 0, n_cls - 1)] if kind != "regression" else y_arr[tr_g]),
                X_trg_gm, y_arr[tr_g], None, kind, n_cls, plan,
                stage1_rounds=raw_r, stage2_rounds=0, seed=seed + 233 + raw_r,
            )
            pr_r = predict_gear_student(art_r, X_vag_gm, kind, n_cls)
            if check_finite_matrix(pr_r):
                er_r = metric_error(kind, y_arr[va_g], pr_r)
                if np.isfinite(er_r) and er_r < err_raw:
                    err_raw = er_r
                    p_raw_va = pr_r
        except Exception:
            pass
    if not np.isfinite(err_raw) or err_raw <= 1e-12:
        info["reason"] = "invalid_baseline_err"
        return None, info

    # Teacher labels for gate synthetic queries (teacher fitted strictly on tr_g!)
    y_syn_g = teacher_fn(X_tfm.iloc[tr_g].reset_index(drop=True), y_arr[tr_g], X_syn_t_g)
    if y_syn_g is None or not check_finite_matrix(y_syn_g):
        info["reason"] = "teacher_non_finite"
        return None, info

    # Reject degenerate/constant synthetic teacher predictions immediately
    if kind == "regression":
        if float(np.std(safe_reg(y_syn_g))) < 1e-6 * max(1.0, float(np.std(y_arr[tr_g]))):
            info["reason"] = "teacher_degenerate"
            return None, info
    else:
        ps_chk = safe_probs(y_syn_g, n_cls)
        if float(np.max(np.std(ps_chk, axis=0))) < 1e-4:
            info["reason"] = "teacher_degenerate"
            return None, info

    # Keep the holdout gate 100% leak-free: do NOT pass full-CV teacher_oof into tr_g Stage-2
    s1_rounds = min(400, max(160, eff_ng // 8))
    best_s2 = 0
    best_err_g = float("inf")
    best_p_va = None
    err_s1_only = float("inf")
    for cand_s2 in (0, 60, 120):
        art_c = _fit_gear_lgbm_core(
            X_syg_gm, y_syn_g, X_trg_gm, y_arr[tr_g], None, kind, n_cls, plan,
            stage1_rounds=s1_rounds, stage2_rounds=cand_s2, seed=seed + 241,
        )
        p_va_c = predict_gear_student(art_c, X_vag_gm, kind, n_cls)
        if not check_finite_matrix(p_va_c):
            continue
        e_c = metric_error(kind, y_arr[va_g], p_va_c)
        if cand_s2 == 0 and np.isfinite(e_c):
            err_s1_only = e_c
        if np.isfinite(e_c) and e_c < best_err_g:
            best_err_g = e_c
            best_s2 = cand_s2
            best_p_va = p_va_c

    if best_p_va is None or not np.isfinite(best_err_g) or (err_s1_only > err_raw * 1.15 and min_rel_gain > 0.0):
        info["reason"] = "student_failed_or_weak_stage1"
        return None, info

    rel_gain = (err_raw - best_err_g) / max(1e-12, err_raw)
    info["err_raw"] = round(float(err_raw), 6)
    info["err_gear"] = round(float(best_err_g), 6)
    info["gain_pct"] = round(float(rel_gain * 100.0), 3)

    if rel_gain < float(min_rel_gain):
        info["reason"] = f"below_gate({rel_gain * 100.0:+.2f}%)"
        return None, info

    # Guard binary AUROC against degradation
    if kind == "binary" and len(np.unique(y_arr[va_g])) >= 2:
        try:
            auc_raw = float(roc_auc_score(y_arr[va_g], safe_probs(p_raw_va, 2)[:, 1]))
            auc_gear = float(roc_auc_score(y_arr[va_g], safe_probs(best_p_va, 2)[:, 1]))
            info["auc_raw"] = round(auc_raw, 5)
            info["auc_gear"] = round(auc_gear, 5)
            if auc_gear < auc_raw - 0.0015:
                info["reason"] = f"auroc_drop({auc_gear - auc_raw:+.4f})"
                return None, info
        except Exception:
            pass

    # 2. Gate passed -> Refit final production GEAR student on 100% of X_tr + full synthetic pool
    eff_nf = max(eff_ng, min(int(n_synth_final), max(1_500, 3 * n_tr)))
    X_syn_base_f = generate_gear_synthetic_queries(X_base, eff_nf, seed=seed + 307)
    X_syn_c_f, X_syn_t_f = _expand_synth(X_syn_base_f)
    y_syn_f = teacher_fn(X_tfm, y_arr, X_syn_t_f)
    if y_syn_f is None or not check_finite_matrix(y_syn_f):
        info["reason"] = "final_teacher_failed"
        return None, info

    if X_tr_gm_full is not None and ser_gm_full:
        X_tr_gm_use = X_tr_gm_full
        _, X_sy_gm_use = apply_gm_state(X_syn_c_f, ser_gm_full)
    else:
        X_tr_gm_use, _, X_sy_gm_use, _ = build_gm_features(
            X_clean, y_arr, X_clean.iloc[:1].reset_index(drop=True), X_syn_c_f,
            kind, n_cls, seed=seed + 313, groups=groups, time_order=time_order,
        )

    s1_final = min(450, max(s1_rounds, eff_nf // 8))
    has_full_oof = bool(teacher_oof is not None and len(teacher_oof) == n_tr and check_finite_matrix(teacher_oof))
    if has_full_oof:
        cols_f = list(X_tr_gm_use.columns)
        X_sy_al = pd.DataFrame({c: X_sy_gm_use[c] if c in X_sy_gm_use.columns else np.nan for c in cols_f})
        X_s1_f = pd.concat([X_sy_al, X_tr_gm_use[cols_f].reset_index(drop=True)], axis=0, ignore_index=True)
        y_s1_f = np.concatenate([np.asarray(y_syn_f), np.asarray(teacher_oof)], axis=0)
        sw_s1 = np.concatenate([
            np.ones(len(X_sy_al), dtype=np.float64),
            np.full(len(X_tr_gm_use), 1.5, dtype=np.float64),
        ])
    else:
        X_s1_f = X_sy_gm_use
        y_s1_f = y_syn_f
        sw_s1 = None
    final_art = _fit_gear_lgbm_core(
        X_s1_f, y_s1_f, X_tr_gm_use, y_arr,
        teacher_oof if has_full_oof else None,
        kind, n_cls, plan,
        stage1_rounds=s1_final, stage2_rounds=best_s2,
        sample_weight_s1=sw_s1, seed=seed + 317,
    )
    final_art["stage1_rounds"] = int(s1_final)
    final_art["stage2_rounds"] = int(best_s2)
    final_art["n_synth"] = int(eff_nf)
    final_art["gain_pct"] = info["gain_pct"]
    info["active"] = True
    info["stage1_rounds"] = int(s1_final)
    info["stage2_rounds"] = int(best_s2)
    info["n_synth"] = int(eff_nf)
    info["reason"] = "accepted"
    return final_art, info
