"""Omni-Neon V6 - Unified Multi-Family Model Wrappers.

Every model receives the SAME fold-local UniversalSchemaCleaner features:
  - TFMs: Kumo-Medium, Kumo-Large (OpenMDW-1.1), TabSil-1.5 (Apache-2.0, multi-bag +
    rare_bal Bayes shift), TabICLv2 (Apache-2.0, hybrid retrieval >40k), Nori-1.5 (reg <=60k),
    and isolated research-only TabPFN-3.5 / Causilo 1.5 (cls/reg).
  - Deep Tabular NNs: TabM Tree-PLE (ICLR 2025, Apache-2.0/MIT) & RealMLP-PLR (NeurIPS 2024).
  - GBDTs: LightGBM (raw + gm_xt + deep + log1p), XGBoost (raw + deep gm_te + log1p), CatBoost (GPU/CPU).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedShuffleSplit

from .features import encode_numeric_freq, sanitize_tree_frames, select_top_cols
from .hardware import RunPlan, release_cuda
from .integrity import make_single_val_split, safe_probs, safe_reg

# Strict single-slot GPU lease for external foundation transformers (TabSil-1.5, TabPFN-3.5, Causilo-1.5).
# Keeps AT MOST ONE loaded checkpoint hot across consecutive folds (0 extra VRAM/RAM, max_diff=0.00e+00).
_ACTIVE_TFM_LEASE: tuple[Any, Any] | None = None


def release_tfm_lease() -> None:
    """Immediately drop any hot external TFM lease and reclaim GPU/host memory."""
    global _ACTIVE_TFM_LEASE
    if _ACTIVE_TFM_LEASE is not None:
        import gc
        _ACTIVE_TFM_LEASE = None
        gc.collect()
    try:
        import sys as _sys
        tp_ml = _sys.modules.get("tabpfn.model_loading")
        if tp_ml is not None:
            if hasattr(tp_ml, "clear_built_model_cache"):
                tp_ml.clear_built_model_cache()
            cached_fn = getattr(tp_ml, "_load_checkpoint_cached", None)
            if cached_fn is not None and hasattr(cached_fn, "cache_clear"):
                cached_fn.cache_clear()
    except Exception:
        pass
    release_cuda()


def _acquire_tfm_lease(key: tuple[Any, ...], factory: Any) -> Any:
    """Return hot model for `key`, or release any previous GPU model and instantiate once."""
    global _ACTIVE_TFM_LEASE
    if _ACTIVE_TFM_LEASE is not None and _ACTIVE_TFM_LEASE[0] == key:
        return _ACTIVE_TFM_LEASE[1]
    release_tfm_lease()
    try:
        from .runtime import release_foundation_gpu
        release_foundation_gpu()
    except Exception:
        pass
    mdl = factory()
    _ACTIVE_TFM_LEASE = (key, mdl)
    return mdl


def _cap_context(
    Xf: pd.DataFrame | np.ndarray,
    yf: np.ndarray,
    max_rows: int,
    *,
    kind: str,
    seed: int = 42,
    balance_rare: bool = False,
) -> tuple[pd.DataFrame | np.ndarray, np.ndarray, float | None]:
    n = len(yf)
    if n <= max_rows and not balance_rare:
        return Xf, yf, None
    rng = np.random.default_rng(seed)
    if balance_rare and kind == "binary":
        pos = np.where(yf == 1)[0]
        neg = np.where(yf == 0)[0]
        if len(pos) >= 5 and len(neg) >= 5:
            min_is_pos = len(pos) <= len(neg)
            min_idx = pos if min_is_pos else neg
            maj_idx = neg if min_is_pos else pos
            if n <= max_rows and (len(min_idx) / float(n)) >= 0.25:
                return Xf, yf, None
            p_true = float(len(pos) / n)
            n_min = min(len(min_idx), max(100, int(max_rows * 0.30)))
            target_maj = max(256, int(round(n_min * 3.0)))
            n_maj = min(len(maj_idx), max(n_min, min(max(1, max_rows - n_min), target_maj)))
            n_pos = n_min if min_is_pos else n_maj
            n_neg = n_maj if min_is_pos else n_min
            sel = np.sort(np.concatenate([
                rng.choice(pos, size=n_pos, replace=False),
                rng.choice(neg, size=n_neg, replace=False),
            ]))
            p_bag = float(n_pos / len(sel))
            shift = float(np.log((p_bag * (1.0 - p_true)) / max(1e-12, p_true * (1.0 - p_bag))))
            sub = Xf.iloc[sel].reset_index(drop=True) if isinstance(Xf, pd.DataFrame) else Xf[sel]
            return sub, yf[sel], shift
        if n <= max_rows:
            return Xf, yf, None
    if kind in ("binary", "multiclass") and n > max_rows:
        classes, cnts = np.unique(yf, return_counts=True)
        if len(classes) >= 2 and max_rows >= len(classes):
            if int(cnts.min()) >= 2 and (n - max_rows) >= len(classes):
                sel, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=max_rows, random_state=seed).split(np.zeros(n), yf))
                sel = np.sort(sel)
            else:
                alloc = np.maximum(1, np.floor(cnts / float(n) * max_rows).astype(int))
                while int(alloc.sum()) > max_rows:
                    alloc[int(np.argmax(alloc))] -= 1
                while int(alloc.sum()) < max_rows:
                    alloc[int(np.argmax(cnts - alloc))] += 1
                parts = [
                    rng.choice(np.where(yf == c)[0], size=min(int(a), int(cnt)), replace=False)
                    for c, a, cnt in zip(classes, alloc, cnts)
                ]
                sel = np.sort(np.concatenate(parts)).astype(np.int64)
            sub = Xf.iloc[sel].reset_index(drop=True) if isinstance(Xf, pd.DataFrame) else Xf[sel]
            return sub, yf[sel], None
    sel = np.sort(rng.choice(n, size=min(n, max_rows), replace=False))
    sub = Xf.iloc[sel].reset_index(drop=True) if isinstance(Xf, pd.DataFrame) else Xf[sel]
    return sub, yf[sel], None


def _apply_prior_shift(probs: np.ndarray, shift: float | None) -> np.ndarray:
    if shift is None or abs(shift) < 1e-6:
        return probs
    z = logit(np.clip(probs[:, 1], 1e-7, 1.0 - 1e-7)) - float(shift)
    p1 = expit(np.clip(z, -30.0, 30.0))
    return np.column_stack([1.0 - p1, p1])


def _chunked_predict(model: Any, X_np: np.ndarray, kind: str, n_cls: int, chunk: int = 256) -> np.ndarray:
    if len(X_np) == 0:
        return np.empty(0, dtype=np.float64) if kind == "regression" else np.empty((0, n_cls), dtype=np.float64)
    step = max(32, chunk)
    parts = []
    for st in range(0, len(X_np), step):
        sub = X_np[st: st + step]
        if kind == "regression":
            parts.append(safe_reg(model.predict(sub)))
        else:
            parts.append(safe_probs(model.predict_proba(sub), n_cls))
    return np.concatenate(parts, axis=0)


def _prune_wide_cols(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame, kind: str,
    *, trigger: int = 160, keep: int = 128,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if Xf.shape[1] <= trigger:
        return Xf, Xv, Xt
    Xf_n, Xv_n, Xt_n, _ = encode_numeric_freq(Xf, Xv, Xt, add_freq=False)
    Xf_n, _, _ = select_top_cols(Xf_n, yf, Xv_n, Xt_n, keep, kind)
    keep_c = [c for c in Xf_n.columns if c in Xf.columns]
    return Xf[keep_c], Xv[keep_c], Xt[keep_c]


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return isinstance(exc, MemoryError) or ("out of memory" in msg) or ("cuda error" in msg)


def fit_predict_kumo_medium(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, n_cls: int, plan: RunPlan,
    *, weights_dir: Path | None = None, n_seeds: int = 1, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    from .runtime import run_kumo_medium_ctx
    Xf, Xv, Xt = _prune_wide_cols(Xf, yf, Xv, Xt, kind)
    Q = pd.concat([Xv, Xt], axis=0, ignore_index=True)
    hi_gpu = plan.vram_budget_mib >= 12_000 and plan.ram_budget_mib >= 4_096
    cap_trig = 48_000 if hi_gpu else 35_000
    cap_to = 48_000 if hi_gpu else 24_000
    nv = len(Xv)
    eff_seeds = max(1, int(n_seeds))
    pv_list, pt_list = [], []
    for s_i in range(eff_seeds):
        b_seed = seed + 101 * s_i
        if len(Xf) > cap_trig:
            Xf_u, yf_u, _ = _cap_context(Xf, yf, cap_to, kind=kind, seed=b_seed)
        else:
            Xf_u, yf_u = Xf, yf
        out = run_kumo_medium_ctx(
            Xf_u, yf_u, Q, kind,
            device=plan.device,
            max_rows_per_shard=plan.kumo_max_rows,
            max_cells_per_shard=plan.kumo_max_cells,
            min_bags=max(1, plan.kumo_bags),
            max_bags=plan.kumo_bags,
            query_chunk=plan.query_chunk,
            weights_dir=weights_dir,
            random_state=b_seed,
        )
        if kind == "regression":
            pv_list.append(safe_reg(out[:nv]))
            pt_list.append(safe_reg(out[nv:]))
        else:
            pv_list.append(safe_probs(out[:nv], n_cls))
            pt_list.append(safe_probs(out[nv:], n_cls))
    if kind == "regression":
        return safe_reg(np.mean(pv_list, axis=0)), safe_reg(np.mean(pt_list, axis=0))
    return safe_probs(np.mean(pv_list, axis=0), n_cls), safe_probs(np.mean(pt_list, axis=0), n_cls)


def _plan_local_context_clusters(
    Xf: pd.DataFrame,
    yf: np.ndarray,
    Q: pd.DataFrame,
    kind: str,
    n_cls: int,
    cap_rows: int,
    plan: RunPlan,
    *,
    n_clusters: int = 4,
    seed: int = 42,
) -> list[tuple[int, np.ndarray, np.ndarray]] | None:
    """Importance-weighted 50% Stratified Global + 50% Cluster-Local context planner (exact B=1 == B=N parity).

    Fits feature weights, scaler, cluster centroids and nearest-neighbor index strictly on (Xf, yf),
    assigning each query row independently and returning true cluster IDs for query-batch-invariant seeding.
    """
    n_f = len(Xf)
    eff_cap = max(64, int(cap_rows))
    if n_f <= eff_cap or len(Q) == 0 or int(n_clusters) < 2:
        return None
    if kind != "regression":
        yi_all = np.asarray(yf, dtype=np.int64)
        cnts = np.bincount(yi_all, minlength=max(2, n_cls))
        if int(cnts.min()) < 4 or float(cnts.min() / max(1, n_f)) < 0.03:
            return None
    import lightgbm as lgb
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import RobustScaler

    Xf_n, _, Q_n, _ = encode_numeric_freq(Xf, Xf.iloc[:1].reset_index(drop=True), Q, add_freq=False)
    med = Xf_n.median(numeric_only=True)
    Af = Xf_n.fillna(med).fillna(0.0).to_numpy(dtype=np.float32)
    Aq = Q_n.fillna(med).fillna(0.0).to_numpy(dtype=np.float32)
    rng = np.random.default_rng(seed)
    sub_n = min(len(Af), 15_000)
    idx_s = rng.choice(len(Af), size=sub_n, replace=False) if len(Af) > sub_n else np.arange(len(Af))
    kw = dict(n_estimators=60, learning_rate=0.08, num_leaves=31, random_state=seed, verbose=-1, n_jobs=plan.cpu_threads)
    w = np.ones(Af.shape[1], dtype=np.float32)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if kind == "regression":
                gm = lgb.LGBMRegressor(**kw).fit(Af[idx_s], yf[idx_s])
            else:
                uniq_s, yi_d = np.unique(np.asarray(yf[idx_s], dtype=np.int64), return_inverse=True)
                if len(uniq_s) == 2:
                    gm = lgb.LGBMClassifier(objective="binary", **kw).fit(Af[idx_s], yi_d)
                elif len(uniq_s) > 2:
                    gm = lgb.LGBMClassifier(objective="multiclass", num_class=len(uniq_s), **kw).fit(Af[idx_s], yi_d)
                else:
                    gm = None
        if gm is not None:
            imp = np.asarray(gm.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
            if imp.shape == (Af.shape[1],) and float(imp.sum()) > 0.0:
                w = np.sqrt(imp / imp.sum() * Af.shape[1] + 0.05).astype(np.float32)
    except Exception:
        pass

    sc = RobustScaler().fit(Af[idx_s])
    Sf = np.clip(sc.transform(Af), -10.0, 10.0).astype(np.float32) * w
    Sq = np.clip(sc.transform(Aq), -10.0, 10.0).astype(np.float32) * w
    k_eff = min(int(n_clusters), max(2, n_f // max(500, eff_cap // 2)))
    km = MiniBatchKMeans(n_clusters=k_eff, random_state=seed, batch_size=2048, n_init=3).fit(Sf)
    q_lbl = km.predict(Sq)

    half = max(32, eff_cap // 2)
    local_need = max(1, eff_cap - half)
    g_idx = _cap_context(np.arange(n_f), yf, half, kind=kind, seed=seed)[0]
    gset = set(g_idx.tolist())
    n_nbr = min(len(Sf), half + local_need + 64)
    nn = NearestNeighbors(n_neighbors=n_nbr, algorithm="auto", n_jobs=plan.cpu_threads).fit(Sf)

    clusters: list[tuple[int, np.ndarray, np.ndarray]] = []
    for c in range(k_eff):
        qmask = np.where(q_lbl == c)[0]
        if len(qmask) == 0:
            continue
        _, nbrs = nn.kneighbors(km.cluster_centers_[c: c + 1], n_neighbors=n_nbr)
        l_extra = [i for i in nbrs[0].tolist() if i not in gset][:local_need]
        sel = np.sort(np.array(list(gset) + l_extra, dtype=np.int64))
        if kind != "regression" and len(np.unique(yf[sel])) < n_cls:
            sel = _cap_context(np.arange(n_f), yf, eff_cap, kind=kind, seed=seed + c)[0]
        clusters.append((int(c), sel, qmask))
    return clusters if clusters else None


def fit_predict_kumo_large(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, n_cls: int, plan: RunPlan,
    *, weights_dir: Path | None = None, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """VRAM-safe 1-estimator-streaming Kumo-Large with LoCalPFN cluster-local retrieval when n > ctx_cap."""
    from .runtime import run_kumo_hardcapped
    Xf, Xv, Xt = _prune_wide_cols(Xf, yf, Xv, Xt, kind)
    Q = pd.concat([Xv, Xt], axis=0, ignore_index=True)
    nv = len(Xv)
    d_eff = max(1, Xf.shape[1])
    eff_cap = min(int(plan.kumo_large_max_rows), max(256, int(plan.kumo_large_max_cells) // d_eff))
    if plan.device == "cuda" and len(Xf) > int(eff_cap * 1.35):
        try:
            clusters = _plan_local_context_clusters(Xf, yf, Q, kind, n_cls, eff_cap, plan, n_clusters=4, seed=seed)
            if clusters:
                out = np.zeros(len(Q), dtype=np.float64) if kind == "regression" else np.zeros((len(Q), n_cls), dtype=np.float64)
                for c_id, sel, qmask in clusters:
                    out[qmask] = run_kumo_hardcapped(
                        Xf.iloc[sel].reset_index(drop=True), yf[sel], Q.iloc[qmask].reset_index(drop=True), kind,
                        device=plan.device, n_est=plan.kumo_large_est,
                        max_rows=plan.kumo_large_max_rows, max_cells=plan.kumo_large_max_cells,
                        query_chunk=plan.query_chunk, shard_across_est=True,
                        weights_dir=weights_dir, random_state=seed + c_id,
                    )
                    release_cuda()
                if kind == "regression":
                    return safe_reg(out[:nv]), safe_reg(out[nv:])
                return safe_probs(out[:nv], n_cls), safe_probs(out[nv:], n_cls)
        except Exception:
            release_cuda()
    out = run_kumo_hardcapped(
        Xf, yf, Q, kind,
        device=plan.device,
        n_est=plan.kumo_large_est,
        max_rows=plan.kumo_large_max_rows,
        max_cells=plan.kumo_large_max_cells,
        query_chunk=plan.query_chunk,
        shard_across_est=True,
        weights_dir=weights_dir,
        random_state=seed,
    )
    if kind == "regression":
        return safe_reg(out[:nv]), safe_reg(out[nv:])
    return safe_probs(out[:nv], n_cls), safe_probs(out[nv:], n_cls)


def _hybrid_retrieval_tabiclv2(
    Xf: pd.DataFrame, yf: np.ndarray, Q: pd.DataFrame,
    kind: str, n_cls: int, plan: RunPlan, cap_rows: int,
    *, weights_dir: Path | None = None, seed: int = 42, n_clusters: int = 8,
) -> np.ndarray:
    """Importance-weighted 50% Stratified Global + 50% Cluster-Local Retrieval for TabICLv2 (>40k rows)."""
    from .runtime import run_tabiclv2_predict

    clusters = _plan_local_context_clusters(Xf, yf, Q, kind, n_cls, cap_rows, plan, n_clusters=n_clusters, seed=seed)
    if not clusters:
        raise RuntimeError("Local context planning unavailable for TabICLv2.")
    out = np.zeros(len(Q), dtype=np.float64) if kind == "regression" else np.zeros((len(Q), n_cls), dtype=np.float64)
    for c_id, sel, qmask in clusters:
        out[qmask] = run_tabiclv2_predict(
            Xf.iloc[sel].reset_index(drop=True), yf[sel], Q.iloc[qmask].reset_index(drop=True), kind,
            device=plan.device,
            n_est=plan.tabicl_est,
            max_rows_per_shard=plan.tabicl_max_rows,
            max_cells_per_shard=plan.tabicl_max_cells,
            query_chunk=plan.query_chunk,
            weights_dir=weights_dir,
            random_state=seed + c_id,
        )
        release_cuda()
    return out


def fit_predict_tabiclv2(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, n_cls: int, plan: RunPlan,
    *, weights_dir: Path | None = None, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    from .runtime import run_tabiclv2_predict
    Xf, Xv, Xt = _prune_wide_cols(Xf, yf, Xv, Xt, kind)
    Q = pd.concat([Xv, Xt], axis=0, ignore_index=True)
    nv = len(Xv)
    hi_gpu = plan.vram_budget_mib >= 12_000 and plan.ram_budget_mib >= 4_096
    hyb_trig = 50_000 if hi_gpu else 40_000
    use_hyb = False
    if len(Xf) > hyb_trig and plan.device == "cuda":
        if kind == "regression":
            use_hyb = True
        else:
            cnts = np.bincount(yf.astype(int), minlength=n_cls)
            use_hyb = float(cnts.min() / max(1, len(yf))) >= 0.05
    if use_hyb:
        try:
            d_eff = max(1, Xf.shape[1])
            cap_plan = min(int(plan.tabicl_max_rows), max(512, int(plan.tabicl_max_cells) // d_eff))
            cap_hyb = min(cap_plan, 16_000 if hi_gpu else 10_000)
            out = _hybrid_retrieval_tabiclv2(
                Xf, yf, Q, kind, n_cls, plan, cap_rows=cap_hyb, weights_dir=weights_dir, seed=seed,
            )
            if kind == "regression":
                return safe_reg(out[:nv]), safe_reg(out[nv:])
            return safe_probs(out[:nv], n_cls), safe_probs(out[nv:], n_cls)
        except Exception:
            pass
    cap_lim = 48_000 if hi_gpu else 40_000
    cap_to = 48_000 if hi_gpu else 30_000
    if len(Xf) > cap_lim:
        Xf_u, yf_u, _ = _cap_context(Xf, yf, cap_to, kind=kind, seed=seed)
    else:
        Xf_u, yf_u = Xf, yf
    out = run_tabiclv2_predict(
        Xf_u, yf_u, Q, kind,
        device=plan.device,
        n_est=plan.tabicl_est,
        max_rows_per_shard=plan.tabicl_max_rows,
        max_cells_per_shard=plan.tabicl_max_cells,
        query_chunk=plan.query_chunk,
        weights_dir=weights_dir,
        random_state=seed,
    )
    if kind == "regression":
        return safe_reg(out[:nv]), safe_reg(out[nv:])
    return safe_probs(out[:nv], n_cls), safe_probs(out[nv:], n_cls)


def fit_predict_nori(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, plan: RunPlan, ckpt_path: Path, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    if kind != "regression":
        raise ValueError("Nori-1.5 supports regression only.")
    from .runtime import NoriRegWrapper
    m = NoriRegWrapper(
        variant="nori-1-5", checkpoint_path=ckpt_path, device=plan.device,
        max_context_rows=plan.nori_max_rows, query_batch_size=plan.nori_query_bs,
        gpu_budget_gb=plan.nori_gpu_gb, max_cell_tokens=plan.nori_max_tokens,
        random_state=seed,
    )
    m.fit(Xf, yf)
    Q = pd.concat([Xv, Xt], axis=0, ignore_index=True)
    nv = len(Xv)
    out = safe_reg(m.predict(Q))
    return out[:nv], out[nv:]


def fit_predict_tabsil15_multibag(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, n_cls: int, plan: RunPlan, ckpt_dir: Path,
    *, rare_bal: bool = False, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-bag overlapping context TabSil-1.5 (Apache-2.0) with optional rare_bal Bayes shift & OOM guard."""
    from tabsil import TabSilClassifier, TabSilRegressor
    try:
        import torch as _th_ts
        import tabsil.inference.ensemble as _te_ts
        _te_ts.AUTOCAST_DTYPE = _th_ts.bfloat16 if plan.spec.bf16 else _th_ts.float16
    except Exception:
        pass

    Xf_d, Xv_d, Xt_d, _ = encode_numeric_freq(Xf, Xv, Xt, add_freq=True)
    Xf_d, Xv_d, Xt_d = select_top_cols(Xf_d, yf, Xv_d, Xt_d, 80, kind)
    d_cur = max(1, Xf_d.shape[1])
    max_r = int(max(512, min(plan.tabsil_max_rows, plan.tabsil_max_cells // d_cur)))
    n_bags = plan.tabsil_bags if (len(Xf_d) > max_r or rare_bal) else 1
    hi_gpu = plan.vram_budget_mib >= 12_000 and plan.ram_budget_mib >= 4_096
    # Keep n_est=4 on <12 GiB GPUs when n>1500 or d>30 to stay strictly under 8 GiB VRAM (zero WDDM shared-RAM spill)
    n_est = 8 if hi_gpu else (4 if (len(Xf_d) > 1_500 or d_cur > 30) else 8)

    Xv_np = Xv_d.to_numpy(dtype=np.float32)
    Xt_np = Xt_d.to_numpy(dtype=np.float32)
    pv_list, pt_list = [], []
    cur_r = max_r
    cur_chunk = max(64, int(plan.tabsil_chunk))
    cur_est = int(n_est)

    # LoCalPFN cluster-local retrieval when training rows exceed TabSil context cap (exact B=1 == B=N parity)
    if (not rare_bal) and plan.device == "cuda" and len(Xf_d) > int(cur_r * 1.35):
        try:
            Q_d = pd.concat([Xv_d, Xt_d], axis=0, ignore_index=True)
            Q_np = Q_d.to_numpy(dtype=np.float32)
            clusters = _plan_local_context_clusters(Xf_d, yf, Q_d, kind, n_cls, cur_r, plan, n_clusters=6, seed=seed)
            if clusters:
                cls_t = TabSilRegressor if kind == "regression" else TabSilClassifier
                out_loc = np.zeros(len(Q_d), dtype=np.float64) if kind == "regression" else np.zeros((len(Q_d), n_cls), dtype=np.float64)
                Xf_np_all = Xf_d.to_numpy(dtype=np.float32)
                for c_id, sel, qmask in clusters:
                    lkey_c = ("tabsil15", str(ckpt_dir.resolve()), kind, plan.device, int(cur_est))
                    m_c = _acquire_tfm_lease(
                        lkey_c,
                        lambda: cls_t(model=str(ckpt_dir), n_estimators=cur_est, device=plan.device, random_state=seed + 37 * c_id),
                    )
                    m_c.random_state = seed + 37 * c_id
                    m_c.fit(Xf_np_all[sel], yf[sel])
                    out_loc[qmask] = _chunked_predict(m_c, Q_np[qmask], kind, n_cls, chunk=cur_chunk)
                    release_cuda()
                nv = len(Xv_d)
                if kind == "regression":
                    return safe_reg(out_loc[:nv]), safe_reg(out_loc[nv:])
                return safe_probs(out_loc[:nv], n_cls), safe_probs(out_loc[nv:], n_cls)
        except Exception:
            release_tfm_lease()
            release_cuda()

    nv_ts = len(Xv_np)
    Q_np_ts = np.vstack([Xv_np, Xt_np]) if (len(Xv_np) > 0 and len(Xt_np) > 0) else (Xv_np if len(Xv_np) > 0 else Xt_np)
    for b in range(n_bags):
        cls = TabSilRegressor if kind == "regression" else TabSilClassifier
        b_seed = seed + 101 * b
        last_err: Exception | None = None
        for _ in range(3):
            Xf_s, yf_s, pshift = _cap_context(
                Xf_d, yf, cur_r, kind=kind, seed=b_seed, balance_rare=rare_bal,
            )
            lkey = ("tabsil15", str(ckpt_dir.resolve()), kind, plan.device, int(cur_est))
            try:
                m = _acquire_tfm_lease(
                    lkey,
                    lambda: cls(model=str(ckpt_dir), n_estimators=cur_est, device=plan.device, random_state=b_seed),
                )
                m.random_state = b_seed
                m.fit(Xf_s.to_numpy(dtype=np.float32), yf_s)
                pq_b = _chunked_predict(m, Q_np_ts, kind, n_cls, chunk=cur_chunk)
                pv_b, pt_b = pq_b[:nv_ts], pq_b[nv_ts:]
                last_err = None
                break
            except Exception as exc:
                release_tfm_lease()
                if not _is_oom_error(exc):
                    raise
                last_err = exc
                cur_r = max(512, int(cur_r * 0.65))
                cur_chunk = max(64, cur_chunk // 2)
                cur_est = min(cur_est, 4)
        if last_err is not None:
            raise last_err
        if rare_bal and kind == "binary":
            pv_b = _apply_prior_shift(pv_b, pshift)
            pt_b = _apply_prior_shift(pt_b, pshift)
        pv_list.append(pv_b)
        pt_list.append(pt_b)

    if kind == "regression":
        return safe_reg(np.mean(pv_list, axis=0)), safe_reg(np.mean(pt_list, axis=0))
    return safe_probs(np.mean(pv_list, axis=0), n_cls), safe_probs(np.mean(pt_list, axis=0), n_cls)


def fit_predict_tabpfn35(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, n_cls: int, plan: RunPlan, ckpt_path: Path,
    *, rare_bal: bool = False, n_bags: int | None = None,
    group_col: str | None = None, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Research-only TabPFN-3.5 (isolated - never invoked in commercial edition) with native group_col, multi-bag, KV-cache & OOM fallback."""
    from tabpfn import TabPFNClassifier, TabPFNRegressor

    # Preserve native UniversalSchemaCleaner DataFrame (categoricals + NaNs) when <=120 cols
    use_native = Xf.shape[1] <= 120
    cached_num: tuple[pd.DataFrame, np.ndarray, np.ndarray] | None = None

    def _get_num_fallback() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        nonlocal cached_num
        if cached_num is None:
            Xf_d, Xv_d, Xt_d, _ = encode_numeric_freq(Xf, Xv, Xt, add_freq=True)
            Xf_d, Xv_d, Xt_d = select_top_cols(Xf_d, yf, Xv_d, Xt_d, 120, kind)
            cached_num = (Xf_d, Xv_d.to_numpy(dtype=np.float32), Xt_d.to_numpy(dtype=np.float32))
        return cached_num

    eff_group_col: str | None = None
    if use_native:
        Xf_in, Xv_in, Xt_in = Xf.reset_index(drop=True), Xv.reset_index(drop=True), Xt.reset_index(drop=True)
        # Activate native non-transductive TabPFN group_col (is_group_id=True) strictly when present with repeated groups.
        # Never enables transductive presets="grouped" so strict B=1 == B=N single-row parity holds.
        if (
            group_col
            and isinstance(group_col, str)
            and group_col in Xf_in.columns
            and group_col in Xv_in.columns
            and group_col in Xt_in.columns
        ):
            g_clean_f = Xf_in[group_col].astype("string").fillna("__OMNI_GRP_NA__").astype(str)
            n_uniq_g = int(g_clean_f.nunique(dropna=False))
            if 2 <= n_uniq_g < len(Xf_in):
                eff_group_col = group_col
                Xf_in = Xf_in.copy()
                Xv_in = Xv_in.copy()
                Xt_in = Xt_in.copy()
                Xf_in[group_col] = g_clean_f
                Xv_in[group_col] = Xv_in[group_col].astype("string").fillna("__OMNI_GRP_NA__").astype(str)
                Xt_in[group_col] = Xt_in[group_col].astype("string").fillna("__OMNI_GRP_NA__").astype(str)
    else:
        Xf_d, Xv_d_np, Xt_d_np = _get_num_fallback()
        Xf_in, Xv_in, Xt_in = Xf_d, pd.DataFrame(Xv_d_np, columns=Xf_d.columns), pd.DataFrame(Xt_d_np, columns=Xf_d.columns)

    cur_rows = int(plan.tabpfn_max_rows)
    d_pfn = max(1, int(Xf_in.shape[1]))
    cur_est = int(plan.tabpfn_est)
    cur_chunk = max(64, int(plan.query_chunk))
    if plan.device == "cuda" and plan.vram_budget_mib < 10_000.0:
        if d_pfn >= 50:
            cur_chunk = min(cur_chunk, 512)
        elif d_pfn <= 16 and cur_est <= 4 and plan.vram_budget_mib >= 5_000.0 and (len(Xv_in) + len(Xt_in)) >= 2_000:
            cur_chunk = max(cur_chunk, 2048)
    cur_mem_save = bool(plan.tabpfn_mem_saving)
    # Use 4x-faster KV-cache only when query set is sizable AND host RAM / GPU VRAM has clear headroom (zero swap!)
    q_total = len(Xv_in) + len(Xt_in)
    can_gpu_kv = (plan.device == "cuda") and (plan.vram_budget_mib >= 20_000.0)
    can_host_kv = (plan.device == "cuda") and (plan.ram_budget_mib >= 7_000.0) and (plan.vram_budget_mib >= 5_500.0)
    use_kv_cache = bool(q_total >= 1_500 and (can_gpu_kv or can_host_kv))

    if n_bags is None:
        eff_bags = 2 if (len(Xf_in) > 2 * cur_rows and plan.device == "cuda") else 1
    else:
        eff_bags = max(1, int(n_bags)) if (len(Xf_in) > cur_rows or rare_bal) else 1

    def _predict_chunks(mdl: Any, df_or_arr: pd.DataFrame | np.ndarray, step: int) -> np.ndarray:
        n_q = len(df_or_arr)
        if n_q == 0:
            return np.empty(0, dtype=np.float64) if kind == "regression" else np.empty((0, n_cls), dtype=np.float64)
        st_sz = max(32, int(step))
        parts = []
        is_df = isinstance(df_or_arr, pd.DataFrame)
        for st in range(0, n_q, st_sz):
            sub = df_or_arr.iloc[st: st + st_sz] if is_df else df_or_arr[st: st + st_sz]
            if kind == "regression":
                parts.append(safe_reg(mdl.predict(sub)))
            else:
                parts.append(safe_probs(mdl.predict_proba(sub), n_cls))
        return np.concatenate(parts, axis=0)

    # LoCalPFN cluster-local retrieval when n > ctx_cap: 1x total query passes with 4x manifold coverage!
    if (not rare_bal) and plan.device == "cuda" and len(Xf_in) > int(cur_rows * 1.35):
        try:
            Q_in = pd.concat([Xv_in, Xt_in], axis=0, ignore_index=True)
            clusters = _plan_local_context_clusters(Xf_in, yf, Q_in, kind, n_cls, cur_rows, plan, n_clusters=4, seed=seed)
            if clusters:
                out_loc = np.zeros(len(Q_in), dtype=np.float64) if kind == "regression" else np.zeros((len(Q_in), n_cls), dtype=np.float64)
                lkey_c = ("tabpfn35", str(ckpt_path.resolve()), kind, plan.device, int(cur_est), bool(cur_mem_save), False, False, eff_group_col)
                for c_id, sel, qmask in clusters:
                    kw_c: dict[str, Any] = dict(
                        model_path=str(ckpt_path), device=plan.device, n_estimators=cur_est,
                        ignore_pretraining_limits=True, memory_saving_mode=cur_mem_save,
                        fit_mode="fit_preprocessors", random_state=seed + 37 * c_id,
                    )
                    if eff_group_col is not None and use_native:
                        kw_c["group_col"] = eff_group_col
                    fit_c = Xf_in.iloc[sel].reset_index(drop=True) if use_native else Xf_in.iloc[sel].to_numpy(dtype=np.float32)
                    q_c = Q_in.iloc[qmask].reset_index(drop=True) if use_native else Q_in.iloc[qmask].to_numpy(dtype=np.float32)
                    m_c = _acquire_tfm_lease(
                        lkey_c,
                        lambda: TabPFNRegressor(**kw_c) if kind == "regression" else TabPFNClassifier(**kw_c),
                    )
                    if hasattr(m_c, "executor_"):
                        del m_c.executor_
                    m_c.random_state = seed + 37 * c_id
                    m_c.fit(fit_c, yf[sel])
                    out_loc[qmask] = _predict_chunks(m_c, q_c, cur_chunk)
                    release_cuda()
                nv = len(Xv_in)
                if kind == "regression":
                    return safe_reg(out_loc[:nv]), safe_reg(out_loc[nv:])
                return safe_probs(out_loc[:nv], n_cls), safe_probs(out_loc[nv:], n_cls)
        except Exception:
            release_tfm_lease()
            release_cuda()

    pv_list, pt_list = [], []
    nv_pfn = len(Xv_in)
    for b in range(eff_bags):
        b_seed = seed + 101 * b
        last_err: Exception | None = None
        pv_b = pt_b = None
        pshift = None
        cur_kv = use_kv_cache
        cur_native = use_native
        for _ in range(4):
            if cur_native:
                X_src_f, X_src_v, X_src_t = Xf_in, Xv_in, Xt_in
                Q_src = pd.concat([X_src_v, X_src_t], axis=0, ignore_index=True)
            else:
                X_src_f, X_src_v, X_src_t = _get_num_fallback()
                Q_src = np.vstack([X_src_v, X_src_t]) if (len(X_src_v) > 0 and len(X_src_t) > 0) else (X_src_v if len(X_src_v) > 0 else X_src_t)

            Xf_s, yf_s, pshift = _cap_context(X_src_f, yf, cur_rows, kind=kind, seed=b_seed, balance_rare=rare_bal)
            fit_x = Xf_s if cur_native else Xf_s.to_numpy(dtype=np.float32)
            bag_group_col = eff_group_col if cur_native else None
            kw: dict[str, Any] = dict(
                model_path=str(ckpt_path), device=plan.device, n_estimators=cur_est,
                ignore_pretraining_limits=True, memory_saving_mode=cur_mem_save,
                fit_mode="fit_with_cache" if cur_kv else "fit_preprocessors",
                random_state=b_seed,
            )
            if bag_group_col is not None:
                kw["group_col"] = bag_group_col
            if cur_kv:
                kw["kv_cache_on_host"] = not can_gpu_kv
                kw["kv_cache_precision"] = "auto"
                kw["inference_precision"] = "autocast"
            lkey = (
                "tabpfn35", str(ckpt_path.resolve()), kind, plan.device, int(cur_est),
                bool(cur_mem_save), bool(cur_kv), bool(can_gpu_kv), bag_group_col,
            )
            try:
                if cur_kv:
                    # KV-cache retains context buffers; instantiate fresh & drop after predict
                    release_tfm_lease()
                    m = TabPFNRegressor(**kw) if kind == "regression" else TabPFNClassifier(**kw)
                    try:
                        m.fit(fit_x, yf_s)
                        pq_b = _predict_chunks(m, Q_src, cur_chunk)
                        pv_b, pt_b = pq_b[:nv_pfn], pq_b[nv_pfn:]
                    finally:
                        del m
                        release_cuda()
                else:
                    m = _acquire_tfm_lease(
                        lkey,
                        lambda: TabPFNRegressor(**kw) if kind == "regression" else TabPFNClassifier(**kw),
                    )
                    if hasattr(m, "executor_"):
                        del m.executor_
                    m.random_state = b_seed
                    m.fit(fit_x, yf_s)
                    pq_b = _predict_chunks(m, Q_src, cur_chunk)
                    pv_b, pt_b = pq_b[:nv_pfn], pq_b[nv_pfn:]
                last_err = None
                break
            except Exception as exc:
                release_tfm_lease()
                last_err = exc
                if _is_oom_error(exc):
                    if cur_kv:
                        cur_kv = False
                    else:
                        cur_mem_save = True
                        cur_rows = max(1_500, int(cur_rows * 0.65))
                        cur_chunk = max(64, cur_chunk // 2)
                        cur_est = min(cur_est, 4)
                elif cur_native:
                    cur_native = False
                    cur_kv = False
                else:
                    raise
        if last_err is not None or pv_b is None or pt_b is None:
            raise last_err or RuntimeError("TabPFN-3.5 bag failed")
        if rare_bal and kind == "binary":
            pv_b = _apply_prior_shift(pv_b, pshift)
            pt_b = _apply_prior_shift(pt_b, pshift)
        pv_list.append(pv_b)
        pt_list.append(pt_b)

    if kind == "regression":
        return safe_reg(np.mean(pv_list, axis=0)), safe_reg(np.mean(pt_list, axis=0))
    return safe_probs(np.mean(pv_list, axis=0), n_cls), safe_probs(np.mean(pt_list, axis=0), n_cls)


def fit_predict_causilo15(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, plan: RunPlan, ckpt_dir: Path, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Research-only Causilo 1.5 regression (Nums AI non-comm weights, isolated - never in commercial)."""
    if kind != "regression":
        raise ValueError("Causilo 1.5 checkpoint supports regression only.")
    czip = str((ckpt_dir / "causilo.zip").resolve())
    if Path(czip).is_file() and czip not in sys.path:
        sys.path.insert(0, czip)
    from causilo import CausiloRegressor
    from .runtime import encode, log_quantiles_to_orig

    Xf, Xv, Xt = _prune_wide_cols(Xf, yf, Xv, Xt, kind)
    hi_gpu = plan.vram_budget_mib >= 12_000 and plan.ram_budget_mib >= 4_096
    cap_trig = 36_000 if hi_gpu else 24_000
    cap_to = 28_000 if hi_gpu else 18_000
    dev = "cuda:0" if plan.device == "cuda" else "cpu"
    Q = pd.concat([Xv, Xt], axis=0, ignore_index=True)
    nv = len(Xv)

    # LoCalPFN cluster-local retrieval when n > cap_trig for Causilo-1.5 regression
    if plan.device == "cuda" and len(Xf) > cap_trig:
        try:
            clusters = _plan_local_context_clusters(Xf, yf, Q, kind, 0, cap_to, plan, n_clusters=4, seed=seed)
            if clusters:
                out_loc = np.zeros(len(Q), dtype=np.float64)
                budget_b = {dev: int(max(1200.0, plan.causilo_budget_mib) * (2 ** 20))}
                for c_id, sel, qmask in clusters:
                    v_c, u_c = encode(np.asarray(yf[sel], dtype=np.float64))
                    if u_c.mode == "constant":
                        out_loc[qmask] = u_c.center
                        continue
                    vm_c = float(np.min(v_c))
                    sk_c = float(pd.Series(v_c).skew()) if len(v_c) > 3 else 0.0
                    ul_c = (vm_c > 0.0) and (sk_c > 1.0)
                    ul1_c = (not ul_c) and (vm_c >= 0.0) and (sk_c > 1.5)
                    lkey_c = ("causilo15_reg", str(ckpt_dir.resolve()), dev, int(plan.causilo_est), int(max(1200.0, plan.causilo_budget_mib)))
                    m_c = _acquire_tfm_lease(
                        lkey_c,
                        lambda: CausiloRegressor(
                            n_estimators=plan.causilo_est, device=dev, device_memory_budget_bytes=budget_b,
                            checkpoint_path=str(ckpt_dir.resolve()), random_state=seed + c_id,
                        ),
                    )
                    m_c.random_state = seed + c_id
                    Xf_c_sub = Xf.iloc[sel].reset_index(drop=True)
                    Q_c_sub = Q.iloc[qmask].reset_index(drop=True)
                    if ul_c:
                        vl = np.log(v_c); m_c.fit(Xf_c_sub, vl)
                        pc = log_quantiles_to_orig(np.asarray(m_c.predict(Q_c_sub, output_type="raw"), dtype=np.float64), vl, is_log1p=False)
                    elif ul1_c:
                        vl = np.log1p(v_c); m_c.fit(Xf_c_sub, vl)
                        pc = log_quantiles_to_orig(np.asarray(m_c.predict(Q_c_sub, output_type="raw"), dtype=np.float64), vl, is_log1p=True)
                    else:
                        m_c.fit(Xf_c_sub, v_c)
                        pc = np.asarray(m_c.predict(Q_c_sub, output_type="mean"), dtype=np.float64)
                    out_loc[qmask] = u_c.decode(pc).reshape(-1)
                    release_cuda()
                return safe_reg(out_loc[:nv]), safe_reg(out_loc[nv:])
        except Exception:
            release_tfm_lease()
            release_cuda()

    if len(Xf) > cap_trig:
        Xf_s, yf_s, _ = _cap_context(Xf, yf, cap_to, kind=kind, seed=seed)
    else:
        Xf_s, yf_s = Xf, yf

    v_f, units = encode(np.asarray(yf_s, dtype=np.float64))
    if units.mode == "constant":
        return np.full(len(Xv), units.center), np.full(len(Xt), units.center)
    vmin = float(np.min(v_f))
    skew = float(pd.Series(v_f).skew()) if len(v_f) > 3 else 0.0
    use_log = (vmin > 0.0) and (skew > 1.0)
    use_log1p = (not use_log) and (vmin >= 0.0) and (skew > 1.5)

    attempts = [(plan.causilo_budget_mib, plan.causilo_est)]
    if plan.device == "cuda" and (plan.causilo_budget_mib > 3200.0 or plan.causilo_est > 4):
        attempts.append((min(3200.0, plan.causilo_budget_mib), 4))
    last_err: Exception | None = None
    for b_mib, n_e in attempts:
        budget_bytes = {dev: int(max(1200.0, b_mib) * (2 ** 20))} if plan.device == "cuda" else None
        lkey = ("causilo15_reg", str(ckpt_dir.resolve()), dev, int(n_e), int(max(1200.0, b_mib)) if plan.device == "cuda" else 0)
        try:
            m = _acquire_tfm_lease(
                lkey,
                lambda: CausiloRegressor(
                    n_estimators=n_e, device=dev, device_memory_budget_bytes=budget_bytes,
                    checkpoint_path=str(ckpt_dir.resolve()), random_state=seed,
                ),
            )
            m.random_state = seed
            if use_log:
                v_log = np.log(v_f)
                m.fit(Xf_s, v_log)
                p = log_quantiles_to_orig(np.asarray(m.predict(Q, output_type="raw"), dtype=np.float64), v_log, is_log1p=False)
            elif use_log1p:
                v_log = np.log1p(v_f)
                m.fit(Xf_s, v_log)
                p = log_quantiles_to_orig(np.asarray(m.predict(Q, output_type="raw"), dtype=np.float64), v_log, is_log1p=True)
            else:
                m.fit(Xf_s, v_f)
                p = np.asarray(m.predict(Q, output_type="mean"), dtype=np.float64)
            p = units.decode(p).reshape(-1)
            last_err = None
            break
        except Exception as exc:
            release_tfm_lease()
            if not _is_oom_error(exc):
                raise
            last_err = exc
    if last_err is not None:
        raise last_err
    return safe_reg(p[:nv]), safe_reg(p[nv:])


def fit_predict_causilo15_cls(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, n_cls: int, plan: RunPlan, ckpt_dir: Path, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Research-only Causilo 1.5 classifier (Nums AI non-comm weights, isolated - never in commercial)."""
    if kind == "regression" or n_cls > 10:
        raise ValueError("Causilo 1.5 classifier supports classification with <= 10 classes.")
    if len(Xf) > 20_000 and Xf.shape[1] > 150:
        raise ValueError("Causilo 1.5 classifier skipped on huge wide table.")
    czip = str((ckpt_dir.parent / "causilo" / "causilo.zip").resolve())
    if Path(czip).is_file() and czip not in sys.path:
        sys.path.insert(0, czip)
    from causilo import CausiloClassifier

    Xf, Xv, Xt = _prune_wide_cols(Xf, yf, Xv, Xt, kind)
    hi_gpu = plan.vram_budget_mib >= 12_000 and plan.ram_budget_mib >= 4_096
    cap_trig = 32_000 if hi_gpu else 20_000
    cap_to = 24_000 if hi_gpu else 16_000
    dev = "cuda:0" if plan.device == "cuda" else "cpu"
    Q = pd.concat([Xv, Xt], axis=0, ignore_index=True)
    q_step = 8192 if hi_gpu else 4096
    nv = len(Xv)

    # LoCalPFN cluster-local retrieval when n > cap_trig for Causilo-1.5 classification
    if plan.device == "cuda" and len(Xf) > cap_trig:
        try:
            clusters = _plan_local_context_clusters(Xf, yf, Q, kind, n_cls, cap_to, plan, n_clusters=4, seed=seed)
            if clusters:
                out_loc = np.zeros((len(Q), n_cls), dtype=np.float64)
                budget_b = {dev: int(max(1200.0, plan.causilo_budget_mib) * (2 ** 20))}
                for c_id, sel, qmask in clusters:
                    lkey_c = ("causilo15_cls", str(ckpt_dir.resolve()), dev, int(plan.causilo_est), int(max(1200.0, plan.causilo_budget_mib)))
                    m_c = _acquire_tfm_lease(
                        lkey_c,
                        lambda: CausiloClassifier(
                            n_estimators=plan.causilo_est, device=dev, device_memory_budget_bytes=budget_b,
                            checkpoint_path=str(ckpt_dir.resolve()), random_state=seed + c_id,
                        ),
                    )
                    m_c.random_state = seed + c_id
                    m_c.fit(Xf.iloc[sel].reset_index(drop=True), yf[sel])
                    Qc = Q.iloc[qmask].reset_index(drop=True)
                    if len(Qc) > q_step * 2:
                        out_loc[qmask] = np.concatenate(
                            [np.asarray(m_c.predict_proba(Qc.iloc[i:i + q_step]), dtype=np.float64) for i in range(0, len(Qc), q_step)],
                            axis=0,
                        )
                    else:
                        out_loc[qmask] = np.asarray(m_c.predict_proba(Qc), dtype=np.float64)
                    release_cuda()
                return safe_probs(out_loc[:nv], n_cls), safe_probs(out_loc[nv:], n_cls)
        except Exception:
            release_tfm_lease()
            release_cuda()

    if len(Xf) > cap_trig:
        Xf_s, yf_s, _ = _cap_context(Xf, yf, cap_to, kind=kind, seed=seed)
    else:
        Xf_s, yf_s = Xf, yf

    attempts = [(plan.causilo_budget_mib, plan.causilo_est, q_step)]
    if plan.device == "cuda" and (plan.causilo_budget_mib > 3200.0 or plan.causilo_est > 4):
        attempts.append((min(3200.0, plan.causilo_budget_mib), 4, 4096))
    last_err: Exception | None = None
    for b_mib, n_e, step in attempts:
        budget_bytes = {dev: int(max(1200.0, b_mib) * (2 ** 20))} if plan.device == "cuda" else None
        lkey = ("causilo15_cls", str(ckpt_dir.resolve()), dev, int(n_e), int(max(1200.0, b_mib)) if plan.device == "cuda" else 0)
        try:
            m = _acquire_tfm_lease(
                lkey,
                lambda: CausiloClassifier(
                    n_estimators=n_e, device=dev, device_memory_budget_bytes=budget_bytes,
                    checkpoint_path=str(ckpt_dir.resolve()), random_state=seed,
                ),
            )
            m.random_state = seed
            m.fit(Xf_s, yf_s)
            if len(Q) > step * 2:
                pr = np.concatenate([np.asarray(m.predict_proba(Q.iloc[i:i + step]), dtype=np.float64) for i in range(0, len(Q), step)], axis=0)
            else:
                pr = np.asarray(m.predict_proba(Q), dtype=np.float64)
            last_err = None
            break
        except Exception as exc:
            release_tfm_lease()
            if not _is_oom_error(exc):
                raise
            last_err = exc
    if last_err is not None:
        raise last_err
    return safe_probs(pr[:nv], n_cls), safe_probs(pr[nv:], n_cls)


def _make_internal_es_split(
    yf: np.ndarray,
    kind: str,
    n_cls: int,
    *,
    frac: float = 0.14,
    max_es: int = 4_000,
    seed: int = 42,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Carve a strictly fold-internal early-stopping split from (Xf, yf) respecting groups & time_order."""
    n = len(yf)
    if n < 80:
        return None
    n_es = max(12, min(int(max_es), int(round(n * float(frac)))))
    has_g = groups is not None
    has_t = time_order is not None
    if has_g and (len(groups) != n or len(np.unique(np.asarray(groups).astype(str))) < 2):
        return None
    if has_t:
        t_chk = np.asarray(time_order, dtype=np.float64)
        if len(t_chk) != n or np.any(np.isnan(t_chk)) or np.any(np.isposinf(t_chk)):
            return None
        fin_u = np.unique(t_chk[np.isfinite(t_chk)])
        if len(fin_u) < 2:
            return None
    if has_g or has_t:
        eff_frac = min(0.35, max(12.0 / float(n), float(n_es) / float(n)))
        g_arr = np.asarray(groups).astype(str) if has_g else None
        t_arr = np.asarray(time_order, dtype=np.float64) if has_t else None
        # The parser marks undated rows as -inf. Never use them on either side
        # of the internal validation boundary. Keep indices relative to the full fold.
        known = np.flatnonzero(np.isfinite(t_arr)) if has_t else np.arange(n)
        try:
            tr_i, es_i = make_single_val_split(
                len(known), np.asarray(yf)[known], kind, max(2, n_cls), test_size=eff_frac,
                groups=g_arr[known] if has_g else None,
                time_order=t_arr[known] if has_t else None, seed=int(seed),
            )
        except ValueError:
            return None
        tr_i, es_i = known[tr_i], known[es_i]
        if len(tr_i) < 20 or len(es_i) < 8 or len(es_i) >= n // 2:
            return None
        if g_arr is not None and not set(g_arr[tr_i]).isdisjoint(set(g_arr[es_i])):
            return None
        if t_arr is not None and not (np.max(t_arr[tr_i]) < np.min(t_arr[es_i])):
            return None
        if kind in ("binary", "multiclass"):
            yi = np.asarray(yf, dtype=np.int64)
            n_u = len(np.unique(yi))
            if n_u < 2 or len(np.unique(yi[tr_i])) < n_u or len(np.unique(yi[es_i])) < min(2, n_u):
                return None
        return np.sort(tr_i), np.sort(es_i)
    if kind in ("binary", "multiclass"):
        yi = np.asarray(yf, dtype=np.int64)
        uniq, cnts = np.unique(yi, return_counts=True)
        n_u = len(uniq)
        if n_u < 2 or int(cnts.min()) < 2:
            return None
        n_es = max(n_es, n_u * 2)
        if n_es >= n // 2 or (n - n_es) < n_u:
            return None
        try:
            tr_i, es_i = next(
                StratifiedShuffleSplit(n_splits=1, test_size=n_es, random_state=int(seed)).split(np.zeros(n), yi)
            )
        except Exception:
            return None
        if len(np.unique(yi[tr_i])) < n_u or len(np.unique(yi[es_i])) < n_u:
            return None
        return np.sort(tr_i), np.sort(es_i)
    if n_es >= n // 2:
        return None
    perm = np.random.default_rng(int(seed)).permutation(n)
    es_i = np.sort(perm[:n_es])
    tr_i = np.sort(perm[n_es:])
    return tr_i, es_i


def _refit_stopped_tree(model: Any, family: str, X: pd.DataFrame, y: np.ndarray) -> Any:
    """Refit at the selected round count, with no validation rows or labels from outside X."""
    from sklearn.base import clone

    if family == "lgbm":
        rounds = int(model.best_iteration_)
        options = {}
    elif family == "xgb":
        # XGBoost uses a zero-based iteration index. LightGBM reports a count.
        rounds = int(model.best_iteration) + 1
        options = {"early_stopping_rounds": None}
    else:
        raise ValueError(f"Unsupported tree family {family}")
    if rounds <= 0:
        return model
    refit = clone(model).set_params(n_estimators=rounds, **options)
    try:
        refit.fit(X, y)
    except Exception as exc:
        if not (isinstance(exc, MemoryError) or _is_oom_error(exc)):
            raise
        warnings.warn(f"Full-fold {family} refit exceeded memory. Using the stopped tree.",
                      RuntimeWarning, stacklevel=2)
        return model
    return refit


def _tree_predictions(
    model: Any, family: str, Xf: pd.DataFrame, y: np.ndarray,
    Xv: pd.DataFrame, Xt: pd.DataFrame, kind: str, n_cls: int,
    es_split: tuple[np.ndarray, np.ndarray] | None, log1p: bool,
    *, refit_full_fold: bool = True, fixed_duan: float | None = None,
) -> tuple[Any, np.ndarray, np.ndarray, float]:
    """Use the early-stopping model for residuals before optional full-fold refit."""
    factor = 1.0
    if kind == "regression" and log1p:
        if fixed_duan is not None and np.isfinite(fixed_duan) and fixed_duan > 0.0:
            factor = float(np.clip(fixed_duan, 0.5, 5.0))
        else:
            idx = es_split[1] if es_split is not None else slice(None)
            residual = y[idx] - model.predict(Xf.iloc[idx])
            factor = float(np.clip(np.mean(np.exp(np.clip(residual, -20, 20))), 0.5, 5.0))
    if es_split is not None and refit_full_fold:
        model = _refit_stopped_tree(model, family, Xf, y)

    # Only move the final booster. The early-stopping fit and full-fold refit
    # both stay on the selected training device. Small host-side binary batches
    # can use XGBoost's CPU in-place predictor without a CUDA DMatrix fallback.
    if (family == "xgb" and kind == "binary" and len(Xf) <= 5_000
            and Xf.shape[1] <= 128 and len(Xv) + len(Xt) <= 5_000
            and str(getattr(model, "device", "")).split(":")[0] == "cuda"):
        model.set_params(device="cpu")

    def predict(x):
        if kind != "regression":
            return safe_probs(model.predict_proba(x), n_cls)
        p = model.predict(x)
        if log1p:
            p = _inverse_log1p_mean(p, factor)
        return safe_reg(p)

    return model, predict(Xv), predict(Xt), factor


def _inverse_log1p_mean(p: np.ndarray, factor: float) -> np.ndarray:
    """E[y|X] = exp(log(1+y) prediction) * E[exp(residual)] - 1."""
    return np.maximum(0.0, np.expm1(np.clip(p, -20.0, 40.0) + np.log(factor)))


def _safe_yj_z_bounds(
    pt: Any,
    z_bounds: tuple[float, float],
    *,
    z_data_range: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Clamp Yeo-Johnson standardized bounds strictly inside vertical asymptotes without collapsing real data."""
    z_lo, z_hi = float(z_bounds[0]), float(z_bounds[1])
    lam = float(np.asarray(pt.lambdas_).reshape(-1)[0])
    sc = getattr(pt, "_scaler", None)
    mu = float(np.asarray(sc.mean_).reshape(-1)[0]) if (sc is not None and hasattr(sc, "mean_")) else 0.0
    sd = max(1e-12, float(np.asarray(sc.scale_).reshape(-1)[0])) if (sc is not None and hasattr(sc, "scale_")) else 1.0
    if lam < -1e-6:
        w_asym = -1.0 / lam
        if z_data_range is not None:
            w_dmax = mu + float(z_data_range[1]) * sd
            w_cap = (0.5 * (w_dmax + w_asym)) if w_dmax < w_asym else (w_asym - 1e-6 * max(1.0, abs(w_asym)))
        else:
            w_cap = w_asym - max(1e-5 * abs(w_asym), 0.05 * max(1e-6, abs(w_asym - mu)))
        z_hi = min(z_hi, (w_cap - mu) / sd)
    if lam > 2.0 + 1e-6:
        w_asym = 1.0 / (2.0 - lam)
        if z_data_range is not None:
            w_dmin = mu + float(z_data_range[0]) * sd
            w_cap = (0.5 * (w_dmin + w_asym)) if w_dmin > w_asym else (w_asym + 1e-6 * max(1.0, abs(w_asym)))
        else:
            w_cap = w_asym + max(1e-5 * abs(w_asym), 0.05 * max(1e-6, abs(mu - w_asym)))
        z_lo = max(z_lo, (w_cap - mu) / sd)
    if z_lo >= z_hi:
        mid = 0.5 * (z_lo + z_hi)
        z_lo, z_hi = mid - 1e-3, mid + 1e-3
    return float(z_lo), float(z_hi)


def _fit_yeo_johnson_target(y: np.ndarray) -> tuple[Any, np.ndarray, tuple[float, float], tuple[float, float]]:
    """Fit sklearn Yeo-Johnson PowerTransformer on robustly centered/scaled targets with asymptote-safe bounds."""
    from sklearn.preprocessing import PowerTransformer

    y_raw = np.asarray(y, dtype=np.float64).reshape(-1)
    y_center = float(np.median(y_raw))
    iqr = float(np.subtract(*np.percentile(y_raw, [75, 25])))
    y_scale = iqr if (np.isfinite(iqr) and iqr > 1e-6) else float(np.std(y_raw))
    if not np.isfinite(y_scale) or y_scale <= 1e-9:
        y_scale = 1.0
    y_arr = ((y_raw - y_center) / y_scale).reshape(-1, 1)
    pt = PowerTransformer(method="yeo-johnson", standardize=True)
    z = pt.fit_transform(y_arr).reshape(-1)
    if not np.all(np.isfinite(z)) or float(np.std(z)) < 1e-9:
        raise ValueError("Yeo-Johnson target transform produced degenerate values.")
    y_min, y_max = float(np.min(y_arr)), float(np.max(y_arr))
    y_span = max(y_max - y_min, float(np.std(y_arr)), 1e-6)
    y_cap_lo = y_min - 2.5 * y_span
    y_cap_hi = y_max + 3.0 * y_span
    z_caps = pt.transform(np.array([[y_cap_lo], [y_cap_hi]], dtype=np.float64)).reshape(-1)
    z_dmin, z_dmax = float(np.min(z)), float(np.max(z))
    z_lo = max(z_dmin - 2.5, float(z_caps[0])) if np.isfinite(z_caps[0]) else (z_dmin - 2.5)
    z_hi = min(z_dmax + 2.5, float(z_caps[1])) if np.isfinite(z_caps[1]) else (z_dmax + 2.5)
    z_lo, z_hi = _safe_yj_z_bounds(pt, (z_lo, z_hi), z_data_range=(z_dmin, z_dmax))
    return pt, z.astype(np.float64), (z_lo, z_hi), (y_center, y_scale)


def _inverse_yeo_johnson_smeared(
    z_pred: np.ndarray,
    pt: Any,
    res_q: np.ndarray,
    z_bounds: tuple[float, float],
    *,
    y_affine: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """Unbiased conditional mean E[g^{-1}(z_hat + eps)] via 21-point empirical ES residual quadrature (B=1==B=N)."""
    zp = np.asarray(z_pred, dtype=np.float64).reshape(-1)
    rq = np.asarray(res_q, dtype=np.float64).reshape(-1)
    if len(zp) == 0:
        return np.empty(0, dtype=np.float64)
    z_lo, z_hi = float(z_bounds[0]), float(z_bounds[1])
    if z_lo >= z_hi:
        z_lo, z_hi = _safe_yj_z_bounds(pt, z_bounds)
    zp_c = np.clip(zp, z_lo, z_hi)
    grid = np.clip(zp_c[:, None] + rq[None, :], z_lo, z_hi)
    inv = pt.inverse_transform(grid.reshape(-1, 1)).reshape(len(zp), len(rq))
    inv = np.where(np.isfinite(inv), inv, np.nan)
    mean_v = np.nanmean(inv, axis=1)
    fallback = pt.inverse_transform(zp_c.reshape(-1, 1)).reshape(-1)
    y_c, y_s = float(y_affine[0]), float(y_affine[1])
    y_out = np.where(np.isfinite(mean_v), mean_v, fallback) * y_s + y_c
    return safe_reg(y_out)


def fit_predict_lgbm(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, n_cls: int, plan: RunPlan,
    *, extra_trees: bool = False, log1p: bool = False, yeo_johnson: bool = False,
    deep: bool = False, n_bags: int | None = None,
    params_override: dict[str, Any] | None = None, artifact_out: dict[str, Any] | None = None,
    groups: np.ndarray | None = None, time_order: np.ndarray | None = None,
    refit_full_fold: bool = True, fixed_n_estimators: int | None = None,
    best_iters_out: list[int] | None = None, duans_out: list[float] | None = None,
    fixed_duan: float | None = None, yj_res_out: list[np.ndarray] | None = None,
    fixed_yj_res: np.ndarray | None = None, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    import lightgbm as lgb

    Xf_s, Xv_s, Xt_s = sanitize_tree_frames(Xf, Xv, Xt)
    use_yj = bool(yeo_johnson and (not log1p) and kind == "regression")
    yj_pt = None
    yj_bounds = (-10.0, 10.0)
    yj_affine = (0.0, 1.0)
    if use_yj:
        yj_pt, yf_fit, yj_bounds, yj_affine = _fit_yeo_johnson_target(yf)
    elif log1p and kind == "regression":
        yf_fit = np.log1p(np.maximum(0.0, yf))
    else:
        yf_fit = yf
    eff_bags = max(1, int(n_bags)) if n_bags is not None else (3 if len(Xf_s) <= plan.gbdt_bag_max_rows else 1)
    use_deep = bool(deep and len(Xf_s) >= 3_200)
    pvs, pts = [], []
    fitted_models: list[Any] = []
    duan_factors: list[float] = []
    yj_res_qs: list[np.ndarray] = []
    for b in range(eff_bags):
        b_seed = seed + 101 * b
        es_split = (
            None
            if fixed_n_estimators is not None
            else _make_internal_es_split(yf, kind, n_cls, frac=0.14, seed=b_seed, groups=groups, time_order=time_order)
        )
        n_fit = len(es_split[0]) if es_split is not None else len(Xf_s)
        common = dict(
            n_estimators=2600 if use_deep else 2200,
            learning_rate=0.02 if use_deep else 0.03,
            num_leaves=(127 if n_fit >= 8_000 else 63) if use_deep else (63 if n_fit >= 8_000 else 31),
            min_child_samples=max(20, min(50, n_fit // 60)) if use_deep else max(5, min(30, n_fit // 40)),
            subsample=0.80 if use_deep else 0.85,
            subsample_freq=1,
            colsample_bytree=0.55 if use_deep else 0.80,
            reg_alpha=0.5 if use_deep else 0.1,
            reg_lambda=8.0 if use_deep else 1.5,
            extra_trees=extra_trees,
            colsample_bynode=0.5 if extra_trees else 1.0,
            max_bin=127 if extra_trees else 255,
            random_state=b_seed, n_jobs=plan.cpu_threads, verbose=-1,
        )
        if params_override:
            common.update(params_override)
            common["random_state"] = b_seed
        if fixed_n_estimators is not None:
            X_in_tr, y_in_tr = Xf_s, yf_fit
            common["n_estimators"] = max(30, min(3000, int(fixed_n_estimators)))
            fit_kw: dict[str, Any] = {}
        elif es_split is not None:
            tr_i, es_i = es_split
            X_in_tr, y_in_tr = Xf_s.iloc[tr_i], yf_fit[tr_i]
            fit_kw = {
                "eval_X": Xf_s.iloc[es_i], "eval_y": yf_fit[es_i],
                "callbacks": [lgb.early_stopping(80, verbose=False)],
            }
        else:
            X_in_tr, y_in_tr = Xf_s, yf_fit
            common["n_estimators"] = min(int(common.get("n_estimators", 300)), 300)
            fit_kw = {}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
            if kind == "regression":
                m = lgb.LGBMRegressor(objective="regression", **common)
            elif kind == "binary":
                m = lgb.LGBMClassifier(objective="binary", **common)
            else:
                m = lgb.LGBMClassifier(objective="multiclass", num_class=n_cls, **common)
            m.fit(X_in_tr, y_in_tr, **fit_kw)
            if best_iters_out is not None and es_split is not None:
                bi = int(getattr(m, "best_iteration_", 0) or 0)
                if bi > 0:
                    best_iters_out.append(bi)
            if use_yj and yj_pt is not None:
                if fixed_yj_res is not None and len(fixed_yj_res) > 0:
                    res_q = np.asarray(fixed_yj_res, dtype=np.float64)
                else:
                    res_idx = es_split[1] if es_split is not None else slice(None)
                    res_z = yf_fit[res_idx] - np.asarray(m.predict(Xf_s.iloc[res_idx]), dtype=np.float64)
                    res_q = np.clip(np.quantile(res_z[np.isfinite(res_z)], np.linspace(0.025, 0.975, 21)), -3.5, 3.5) if np.any(np.isfinite(res_z)) else np.zeros(21)
                    if yj_res_out is not None and es_split is not None:
                        yj_res_out.append(res_q.astype(np.float64))
                if es_split is not None and refit_full_fold:
                    m = _refit_stopped_tree(m, "lgbm", Xf_s, yf_fit)
                pv = _inverse_yeo_johnson_smeared(m.predict(Xv_s), yj_pt, res_q, yj_bounds, y_affine=yj_affine)
                pt = _inverse_yeo_johnson_smeared(m.predict(Xt_s), yj_pt, res_q, yj_bounds, y_affine=yj_affine)
                yj_res_qs.append(res_q.astype(np.float64))
            else:
                m, pv, pt, duan = _tree_predictions(
                    m, "lgbm", Xf_s, yf_fit, Xv_s, Xt_s, kind, n_cls, es_split, log1p,
                    refit_full_fold=refit_full_fold, fixed_duan=fixed_duan,
                )
                if log1p and kind == "regression":
                    duan_factors.append(duan)
                    if duans_out is not None:
                        duans_out.append(duan)
        if artifact_out is not None:
            fitted_models.append(m)
        pvs.append(pv)
        pts.append(pt)
    if artifact_out is not None:
        artifact_out.clear()
        artifact_out.update({
            "family": "lgbm",
            "smear_before_inverse": True,
            "models": fitted_models,
            "cols": list(Xf.columns),
            "log1p": bool(log1p and kind == "regression"),
            "duan": duan_factors,
            "yeo_johnson": bool(use_yj),
            "yj_pt": yj_pt if use_yj else None,
            "yj_bounds": yj_bounds if use_yj else None,
            "yj_affine": yj_affine if use_yj else None,
            "yj_res_qs": yj_res_qs if use_yj else None,
        })
    if kind == "regression":
        return safe_reg(np.mean(pvs, axis=0)), safe_reg(np.mean(pts, axis=0))
    return safe_probs(np.mean(pvs, axis=0), n_cls), safe_probs(np.mean(pts, axis=0), n_cls)


def fit_predict_xgb(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, n_cls: int, plan: RunPlan,
    *, log1p: bool = False, deep: bool = False, n_bags: int | None = None,
    params_override: dict[str, Any] | None = None, artifact_out: dict[str, Any] | None = None,
    groups: np.ndarray | None = None, time_order: np.ndarray | None = None,
    refit_full_fold: bool = True, fixed_n_estimators: int | None = None,
    best_iters_out: list[int] | None = None, duans_out: list[float] | None = None,
    fixed_duan: float | None = None, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    import xgboost as xgb

    Xf_s, Xv_s, Xt_s = sanitize_tree_frames(Xf, Xv, Xt)
    yf_fit = np.log1p(np.maximum(0.0, yf)) if (log1p and kind == "regression") else yf
    eff_bags = max(1, int(n_bags)) if n_bags is not None else (3 if len(Xf_s) <= plan.gbdt_bag_max_rows else 1)
    use_deep = bool(deep and len(Xf_s) >= 3_200)
    pvs, pts = [], []
    fitted_models: list[Any] = []
    duan_factors: list[float] = []
    # CPU hist is 2.6x-4.7x faster and equal/better accuracy on small/medium tables (zero CUDA DMatrix overhead)
    xgb_dev = "cuda" if (plan.device == "cuda" and (len(Xf_s) > 25_000 or Xf_s.shape[1] > 128)) else "cpu"
    for b in range(eff_bags):
        b_seed = seed + 101 * b
        es_split = (
            None
            if fixed_n_estimators is not None
            else _make_internal_es_split(yf, kind, n_cls, frac=0.14, seed=b_seed, groups=groups, time_order=time_order)
        )
        m = None
        for dev_try in ([xgb_dev, "cpu"] if xgb_dev == "cuda" else ["cpu"]):
            common = dict(
                n_estimators=2200,
                learning_rate=0.025 if use_deep else 0.03,
                max_depth=8 if use_deep else 6,
                min_child_weight=3.0 if use_deep else 1.5,
                subsample=0.80 if use_deep else 0.85,
                colsample_bytree=0.65 if use_deep else 0.80,
                reg_alpha=0.2 if use_deep else 0.1,
                reg_lambda=5.0 if use_deep else 2.0,
                tree_method="hist", device=dev_try,
                enable_categorical=True, max_cat_to_onehot=4,
                early_stopping_rounds=80, random_state=b_seed, n_jobs=plan.cpu_threads,
            )
            if params_override:
                common.update(params_override)
                common["random_state"] = b_seed
                common["device"] = dev_try
            if fixed_n_estimators is not None:
                X_in_tr, y_in_tr = Xf_s, yf_fit
                common.pop("early_stopping_rounds", None)
                common["n_estimators"] = max(30, min(3000, int(fixed_n_estimators)))
                fit_kw: dict[str, Any] = {"verbose": False}
            elif es_split is not None:
                tr_i, es_i = es_split
                X_in_tr, y_in_tr = Xf_s.iloc[tr_i], yf_fit[tr_i]
                fit_kw = {"eval_set": [(Xf_s.iloc[es_i], yf_fit[es_i])], "verbose": False}
            else:
                X_in_tr, y_in_tr = Xf_s, yf_fit
                common.pop("early_stopping_rounds", None)
                common["n_estimators"] = min(int(common.get("n_estimators", 300)), 300)
                fit_kw = {"verbose": False}
            try:
                if kind == "regression":
                    m = xgb.XGBRegressor(eval_metric="rmse", **common)
                elif kind == "binary":
                    m = xgb.XGBClassifier(eval_metric="logloss", **common)
                else:
                    m = xgb.XGBClassifier(objective="multi:softprob", num_class=n_cls, eval_metric="mlogloss", **common)
                m.fit(X_in_tr, y_in_tr, **fit_kw)
                break
            except Exception as exc:
                if dev_try == "cpu" or not _is_oom_error(exc):
                    raise
                release_cuda()
                xgb_dev = "cpu"
        if best_iters_out is not None and es_split is not None:
            bi = int(getattr(m, "best_iteration", -1)) + 1
            if bi > 0:
                best_iters_out.append(bi)
        m, pv, pt, duan = _tree_predictions(
            m, "xgb", Xf_s, yf_fit, Xv_s, Xt_s, kind, n_cls, es_split, log1p,
            refit_full_fold=refit_full_fold, fixed_duan=fixed_duan,
        )
        if xgb_dev == "cuda":
            release_cuda()
        if log1p and kind == "regression":
            duan_factors.append(duan)
            if duans_out is not None:
                duans_out.append(duan)
        if artifact_out is not None:
            try:
                m.set_params(device="cpu")
            except Exception:
                pass
            fitted_models.append(m)
        pvs.append(pv)
        pts.append(pt)
    if artifact_out is not None:
        artifact_out.clear()
        artifact_out.update({
            "family": "xgb",
            "smear_before_inverse": True,
            "models": fitted_models,
            "cols": list(Xf.columns),
            "log1p": bool(log1p and kind == "regression"),
            "duan": duan_factors,
        })
    if kind == "regression":
        return safe_reg(np.mean(pvs, axis=0)), safe_reg(np.mean(pts, axis=0))
    return safe_probs(np.mean(pvs, axis=0), n_cls), safe_probs(np.mean(pts, axis=0), n_cls)


def _catboost_gpu_limits(plan: RunPlan, rows: int, columns: int) -> dict[str, float | str]:
    """Bound CatBoost's independent CUDA allocator, including page-locked host RAM."""
    if plan.device != "cuda" or plan.spec.vram_total_mib <= 0:
        return {}
    budget = plan.vram_budget_mib
    if rows <= 5_000 and columns <= 128:
        budget = min(budget, 2_048.0)
    return {
        "gpu_ram_part": min(0.95, budget / plan.spec.vram_total_mib),
        # This CatBoost build parses pinned_memory_bytes as a string.
        "pinned_memory_size": f"{int(min(1_024, max(64, plan.ram_budget_mib / 8)))}mb",
    }


def fit_predict_catboost(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, n_cls: int, plan: RunPlan, *, artifact_out: dict[str, Any] | None = None,
    groups: np.ndarray | None = None, time_order: np.ndarray | None = None, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """CatBoost with native ordered categoricals in a clean torch/OpenMP-free subprocess."""
    Xf_c, Xv_c, Xt_c = Xf.copy(), Xv.copy(), Xt.copy()
    # Drop raw high-cardinality prose columns (already embedded via MiniLM/TF-IDF or pure free-text) so CPU CatBoost avoids CTR stalls
    all_cols_set = set(Xf_c.columns)
    drop_prose: list[str] = []
    for c in list(Xf_c.columns):
        if Xf_c[c].dtype == object or isinstance(Xf_c[c].dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(Xf_c[c]):
            if any(f"{c}{suf}" in all_cols_set for suf in ("__txt_probe", "__txt_p0", "__txt_p1", "__emb0")):
                drop_prose.append(c)
                continue
            if len(Xf_c) >= 40:
                sf_p = Xf_c[c].astype("string").dropna()
                nun_p = int(sf_p.nunique())
                if nun_p >= 30 and (nun_p / max(1, len(sf_p))) >= 0.70:
                    if float(sf_p.head(100).str.count(" ").mean()) >= 1.0:
                        drop_prose.append(c)
                    elif (nun_p / max(1, len(sf_p))) >= 0.95:
                        # Drop near-unique string IDs that carry no generalizable CTR signal and stall CPU CatBoost
                        drop_prose.append(c)
    if drop_prose and len(drop_prose) < Xf_c.shape[1]:
        Xf_c = Xf_c.drop(columns=drop_prose)
        Xv_c = Xv_c.drop(columns=drop_prose, errors="ignore")
        Xt_c = Xt_c.drop(columns=drop_prose, errors="ignore")

    cats: list[str] = []
    hi_card_cat = False
    for c in Xf_c.columns:
        if Xf_c[c].dtype == object or isinstance(Xf_c[c].dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(Xf_c[c]):
            cats.append(c)
            Xf_c[c] = Xf_c[c].astype("string").fillna("__MISS__").astype(str)
            Xv_c[c] = Xv_c[c].astype("string").fillna("__MISS__").astype(str)
            Xt_c[c] = Xt_c[c].astype("string").fillna("__MISS__").astype(str)
            if int(Xf_c[c].nunique()) > 32:
                hi_card_cat = True
        else:
            Xf_c[c] = pd.to_numeric(Xf_c[c], errors="coerce").astype(np.float32)
            Xv_c[c] = pd.to_numeric(Xv_c[c], errors="coerce").astype(np.float32)
            Xt_c[c] = pd.to_numeric(Xt_c[c], errors="coerce").astype(np.float32)

    es_split = _make_internal_es_split(yf, kind, n_cls, frac=0.14, seed=seed, groups=groups, time_order=time_order)
    worker = (
        "import json, sys, numpy as np, pandas as pd\n"
        "from pathlib import Path\n"
        "from catboost import CatBoostClassifier, CatBoostRegressor, Pool\n"
        "d = Path(sys.argv[1]); cfg = json.loads((d/'cfg.json').read_text(encoding='utf-8'))\n"
        "Xf, Xv, Xt = pd.read_pickle(d/'Xf.pkl'), pd.read_pickle(d/'Xv.pkl'), pd.read_pickle(d/'Xt.pkl')\n"
        "yf = np.load(d/'yf.npy')\n"
        "cats = cfg['cats'] or None\n"
        "pf, pv_p, pt_p = Pool(Xf, yf, cat_features=cats), Pool(Xv, cat_features=cats), Pool(Xt, cat_features=cats)\n"
        "pes = Pool(pd.read_pickle(d/'Xes.pkl'), np.load(d/'yes.npy'), cat_features=cats) if cfg.get('has_es') else None\n"
        "base_kw = dict(iterations=2200, learning_rate=0.04, depth=cfg['depth'], l2_leaf_reg=3.0, random_seed=cfg['seed'], verbose=0, allow_writing_files=False, thread_count=cfg['threads'])\n"
        "if pes is not None:\n"
        "    base_kw['early_stopping_rounds'] = 80\n"
        "else:\n"
        "    base_kw['iterations'] = 400\n"
        "def run(t):\n"
        "    kw = dict(base_kw); kw['task_type'] = t\n"
        "    if t == 'GPU': kw.update(cfg['gpu_limits'])\n"
        "    if t == 'CPU':\n"
        "        kw['depth'] = 6\n"
        "        kw['one_hot_max_size'] = 16\n"
        "        kw['max_ctr_complexity'] = 1 if cfg.get('hi_card_cat') else 2\n"
        "        kw['border_count'] = 128 if cfg.get('tuned_cpu') else 64\n"
        "        if not cfg.get('tuned_cpu'):\n"
        "            kw['iterations'] = min(int(kw['iterations']), 1200)\n"
        "        if cfg.get('hi_card_cat') or cfg.get('tuned_cpu'):\n"
        "            kw['boosting_type'] = 'Plain'\n"
        "    fit_kw = {'eval_set': pes} if pes is not None else {}\n"
        "    if cfg['kind'] == 'regression':\n"
        "        m = CatBoostRegressor(loss_function='RMSE', **kw); m.fit(pf, **fit_kw)\n"
        "        if cfg.get('save_cbm'): m.save_model(str(d/'model.cbm'))\n"
        "        return np.asarray(m.predict(pv_p), dtype=np.float64), np.asarray(m.predict(pt_p), dtype=np.float64)\n"
        "    loss = 'Logloss' if cfg['kind'] == 'binary' else 'MultiClass'\n"
        "    extra = {'classes_count': cfg['n_cls']} if cfg['kind'] == 'multiclass' else {}\n"
        "    m = CatBoostClassifier(loss_function=loss, eval_metric=loss, **extra, **kw); m.fit(pf, **fit_kw)\n"
        "    if cfg.get('save_cbm'): m.save_model(str(d/'model.cbm'))\n"
        "    return np.asarray(m.predict_proba(pv_p), dtype=np.float64), np.asarray(m.predict_proba(pt_p), dtype=np.float64)\n"
        "try:\n"
        "    pv, pt = run(cfg['task_type'])\n"
        "except Exception as exc:\n"
        "    if cfg['task_type'] == 'CPU': raise\n"
        "    (d/'gpu_fallback.txt').write_text(str(exc)[:500], encoding='utf-8')\n"
        "    pv, pt = run('CPU')\n"
        "np.save(d/'pv.npy', pv); np.save(d/'pt.npy', pt)\n"
    )
    with tempfile.TemporaryDirectory(prefix="omni_cb_") as td:
        d = Path(td)
        if es_split is not None:
            tr_i, es_i = es_split
            Xf_c.iloc[tr_i].reset_index(drop=True).to_pickle(d / "Xf.pkl")
            np.save(d / "yf.npy", yf[tr_i])
            Xf_c.iloc[es_i].reset_index(drop=True).to_pickle(d / "Xes.pkl")
            np.save(d / "yes.npy", yf[es_i])
        else:
            Xf_c.to_pickle(d / "Xf.pkl")
            np.save(d / "yf.npy", yf)
        Xv_c.to_pickle(d / "Xv.pkl")
        Xt_c.to_pickle(d / "Xt.pkl")
        # Tuned CPU is 4x-48x faster and equal/better accuracy on small/medium & numeric tables;
        # keep GPU for large categorical tables where GPU CTR hashing beats CPU.
        use_tuned_cpu = bool(
            (len(Xf_c) <= 10_000 and ((not hi_card_cat) or len(Xf_c) <= 3_000))
            or ((not cats) and len(Xf_c) <= 25_000)
        )
        cb_task_type = "CPU" if (plan.device != "cuda" or use_tuned_cpu) else "GPU"
        (d / "cfg.json").write_text(json.dumps({
            "kind": kind, "n_cls": int(n_cls), "cats": cats, "seed": int(seed),
            "depth": 7 if (cb_task_type == "GPU" and len(Xf_c) >= 8_000) else 6,
            "task_type": cb_task_type,
            "tuned_cpu": bool(use_tuned_cpu),
            "gpu_limits": _catboost_gpu_limits(plan, *Xf_c.shape),
            "threads": int(plan.cpu_threads),
            "hi_card_cat": bool(hi_card_cat),
            "save_cbm": bool(artifact_out is not None),
            "has_es": bool(es_split is not None),
        }), encoding="utf-8")
        res = subprocess.run(
            [sys.executable, "-I", "-B", "-c", worker, str(d)],
            capture_output=True, text=True, timeout=600,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0:
            raise RuntimeError(f"CatBoost worker failed: {res.stderr[-400:]}")
        if (d / "gpu_fallback.txt").exists():
            reason = (d / "gpu_fallback.txt").read_text(encoding="utf-8")
            warnings.warn(f"CatBoost fell back to CPU: {reason}", RuntimeWarning, stacklevel=2)
        pv = np.load(d / "pv.npy")
        pt = np.load(d / "pt.npy")
        if artifact_out is not None and (d / "model.cbm").is_file():
            artifact_out.clear()
            artifact_out.update({
                "family": "catboost",
                "cbm_bytes": (d / "model.cbm").read_bytes(),
                "cats": cats,
                "cols": list(Xf_c.columns),
            })
    if kind == "regression":
        return safe_reg(pv), safe_reg(pt)
    return safe_probs(pv, n_cls), safe_probs(pt, n_cls)


def _prep_nn_cats(
    Xf: pd.DataFrame, Xv: pd.DataFrame, Xt: pd.DataFrame, cat_c: list[str],
    *, maps_out: list[tuple[str, dict[str, int], int]] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, list[int]]:
    if not cat_c:
        return None, None, None, []
    cf_l, cv_l, ct_l, cat_cards = [], [], [], []
    if maps_out is not None:
        maps_out.clear()
    for c in cat_c[:64]:
        sf = Xf[c].astype("string").fillna("__MISS__").astype(str)
        sv = Xv[c].astype("string").fillna("__MISS__").astype(str)
        st = Xt[c].astype("string").fillna("__MISS__").astype(str)
        top_cats = list(sf.value_counts().head(256).index)
        cmap = {k: i for i, k in enumerate(top_cats)}
        unk = len(top_cats)
        cf_l.append(sf.map(cmap).fillna(unk).to_numpy(dtype=np.int64))
        cv_l.append(sv.map(cmap).fillna(unk).to_numpy(dtype=np.int64))
        ct_l.append(st.map(cmap).fillna(unk).to_numpy(dtype=np.int64))
        cat_cards.append(unk + 1)
        if maps_out is not None:
            maps_out.append((c, cmap, unk))
    if not cf_l:
        return None, None, None, []
    return np.column_stack(cf_l), np.column_stack(cv_l), np.column_stack(ct_l), cat_cards


def _prep_nn_numeric(
    Xf: pd.DataFrame,
    Xv: pd.DataFrame,
    Xt: pd.DataFrame,
    yf: np.ndarray,
    kind: str,
    *,
    max_cols: int = 256,
) -> tuple[list[str], list[str], np.ndarray | None, dict[str, float], np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Extract numeric/categorical split, median imputation, and constant-column filtering for NN learners."""
    num_c = [
        c for c in Xf.columns
        if pd.api.types.is_numeric_dtype(Xf[c]) and not pd.api.types.is_bool_dtype(Xf[c])
    ]
    cat_c = [c for c in Xf.columns if c not in num_c]
    if not num_c:
        return cat_c, [], None, {}, None, None, None
    df_nf = Xf[num_c].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    df_nv = Xv[num_c].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    df_nt = Xt[num_c].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if len(num_c) > max_cols:
        df_nf, df_nv, df_nt = select_top_cols(df_nf, yf, df_nv, df_nt, max_cols, kind)
    sel_num_cols = list(df_nf.columns)
    med = df_nf.median()
    med_dict = {str(k): (float(v) if np.isfinite(v) else 0.0) for k, v in med.to_dict().items()}
    rf = df_nf.fillna(med).fillna(0.0).to_numpy(dtype=np.float32)
    rv = df_nv.fillna(med).fillna(0.0).to_numpy(dtype=np.float32)
    rt = df_nt.fillna(med).fillna(0.0).to_numpy(dtype=np.float32)
    keep_mask = np.std(rf, axis=0) > 1e-12
    if not np.any(keep_mask):
        return cat_c, sel_num_cols, None, med_dict, None, None, None
    return cat_c, sel_num_cols, keep_mask, med_dict, rf[:, keep_mask], rv[:, keep_mask], rt[:, keep_mask]


def _apply_nn_inputs(
    X_q: pd.DataFrame,
    artifact: dict[str, Any],
    scale_mode: str,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Build serving-time numeric & categorical matrices for serialized TabM-PLE, RealMLP-PLR, and ModernNCA."""
    sel_num = list(artifact.get("sel_num_cols") or [])
    keep_mask = artifact.get("keep_mask")
    med_d = artifact.get("med_dict") or {}
    An_q = None
    if sel_num and keep_mask is not None and np.any(keep_mask):
        df_n = pd.DataFrame({c: X_q[c] if c in X_q.columns else np.nan for c in sel_num}, index=X_q.index)
        df_n = df_n.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        for c in sel_num:
            df_n[c] = df_n[c].fillna(med_d.get(c, 0.0)).fillna(0.0)
        arr_n = df_n.to_numpy(dtype=np.float32)[:, keep_mask]
        if scale_mode == "qt" and artifact.get("qt") is not None:
            An_q = np.clip(artifact["qt"].transform(arr_n), -8.0, 8.0).astype(np.float32)
        elif scale_mode == "robust_sclip" and artifact.get("scaler") is not None:
            z = np.clip(artifact["scaler"].transform(arr_n), -1e4, 1e4).astype(np.float32)
            An_q = (z / np.sqrt(1.0 + (z / 3.0) ** 2)).astype(np.float32)

    cat_maps = artifact.get("cat_maps") or []
    Ac_q = None
    if cat_maps:
        cq_l = []
        for c, cmap, unk in cat_maps:
            s = X_q[c].astype("string").fillna("__MISS__").astype(str) if c in X_q.columns else pd.Series(["__MISS__"] * len(X_q), index=X_q.index)
            cq_l.append(s.map(cmap).fillna(unk).to_numpy(dtype=np.int64))
        Ac_q = np.column_stack(cq_l)
    return An_q, Ac_q


def _nn_val_loss(vp: np.ndarray, y_es_np: np.ndarray, kind: str, n_cls: int) -> float:
    if kind == "regression":
        return float(np.sqrt(np.mean((vp - y_es_np) ** 2)))
    if kind == "binary":
        return float(-np.mean(y_es_np * np.log(np.clip(vp[:, 1], 1e-7, 1.0)) + (1 - y_es_np) * np.log(np.clip(vp[:, 0], 1e-7, 1.0))))
    yi_v = np.clip(y_es_np, 0, n_cls - 1)
    return float(-np.mean(np.log(np.clip(vp[np.arange(len(yi_v)), yi_v], 1e-7, 1.0))))


def fit_predict_tabm_ple(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, n_cls: int, plan: RunPlan,
    *, n_bags: int = 1, artifact_out: dict[str, Any] | None = None,
    groups: np.ndarray | None = None, time_order: np.ndarray | None = None, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """ICLR 2025 TabM + Target-Aware Decision-Tree PLE (Apache-2.0/MIT, commercial-safe, <=0.8 GiB VRAM)."""
    import torch
    import torch.nn.functional as F
    from sklearn.preprocessing import QuantileTransformer
    from . import rtdl_num_embeddings, tabm

    n_f = len(Xf)
    cat_c, sel_num_cols, keep_mask_n, med_n_dict, raw_f, raw_v, raw_t = _prep_nn_numeric(Xf, Xv, Xt, yf, kind, max_cols=256)
    An_f = An_v = An_t = None
    qt_fit = None
    if raw_f is not None:
        qt = QuantileTransformer(n_quantiles=max(2, min(1000, n_f)), output_distribution="normal", random_state=seed)
        An_f = np.clip(qt.fit_transform(raw_f), -8.0, 8.0).astype(np.float32)
        An_v = np.clip(qt.transform(raw_v), -8.0, 8.0).astype(np.float32)
        An_t = np.clip(qt.transform(raw_t), -8.0, 8.0).astype(np.float32)
        qt_fit = qt

    cat_maps_list: list[tuple[str, dict[str, int], int]] = []
    Ac_f, Ac_v, Ac_t, cat_cards = _prep_nn_cats(Xf, Xv, Xt, cat_c, maps_out=cat_maps_list)

    d_num = int(An_f.shape[1]) if An_f is not None else 0
    if d_num == 0 and not cat_cards:
        raise ValueError("TabM-PLE has no usable numeric or categorical inputs.")

    y_mu, y_sd = 0.0, 1.0
    if kind == "regression":
        y_mu = float(np.mean(yf))
        y_sd = float(np.std(yf))
        if y_sd < 1e-12:
            return np.full(len(Xv), y_mu, dtype=np.float64), np.full(len(Xt), y_mu, dtype=np.float64)
        yf_t = torch.tensor((yf - y_mu) / y_sd, dtype=torch.float32)
    elif kind == "binary":
        yf_t = torch.tensor(yf.astype(np.float32), dtype=torch.float32)
    else:
        yf_t = torch.tensor(yf.astype(np.int64), dtype=torch.long)

    d_emb = 16 if d_num <= 100 else 8

    def _fit_ple_bins(idx_src: np.ndarray, b_sd: int) -> list[torch.Tensor] | None:
        if d_num <= 0 or An_f is None or len(idx_src) < 16:
            return None
        n_s = len(idx_src)
        idx_b = idx_src if n_s <= 50_000 else idx_src[np.random.default_rng(b_sd).choice(n_s, 50_000, replace=False)]
        sub_an = An_f[idx_b]
        # Isolate columns with >=2 distinct values on idx_b so a single subset-constant column never disables PLE
        active_cols = [j for j in range(d_num) if float(np.max(sub_an[:, j]) - np.min(sub_an[:, j])) > 1e-12]
        if not active_cols:
            return None
        sub_act = torch.from_numpy(np.ascontiguousarray(sub_an[:, active_cols]))
        n_bins = 48 if d_num <= 100 else 24
        act_bins: list[torch.Tensor] | None = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            try:
                if len(idx_b) >= 120:
                    y_b = (
                        torch.from_numpy((yf[idx_b] - y_mu) / y_sd).float()
                        if kind == "regression"
                        else torch.from_numpy(yf[idx_b].astype(np.int64))
                    )
                    act_bins = [
                        b.cpu().clone() for b in rtdl_num_embeddings.compute_bins(
                            sub_act, n_bins=n_bins,
                            tree_kwargs={"min_samples_leaf": max(16, len(idx_b) // 300), "random_state": b_sd},
                            y=y_b, regression=(kind == "regression"),
                        )
                    ]
                else:
                    act_bins = [
                        b.cpu().clone() for b in rtdl_num_embeddings.compute_bins(
                            sub_act, n_bins=min(16, max(4, len(idx_b) // 8)),
                        )
                    ]
            except Exception:
                try:
                    act_bins = [
                        b.cpu().clone() for b in rtdl_num_embeddings.compute_bins(
                            sub_act, n_bins=min(32, max(4, len(idx_b) // 8)),
                        )
                    ]
                except Exception:
                    return None
        if act_bins is None or len(act_bins) != len(active_cols):
            return None
        if len(active_cols) == d_num:
            return act_bins
        act_map = {col_j: b_t for col_j, b_t in zip(active_cols, act_bins)}
        full_bins: list[torch.Tensor] = []
        for j in range(d_num):
            if j in act_map:
                full_bins.append(act_map[j])
            else:
                v0 = float(sub_an[0, j]) if len(sub_an) > 0 else 0.0
                full_bins.append(torch.tensor([v0 - 1.0, v0 + 1.0], dtype=torch.float32))
        return full_bins

    use_gpu = (plan.device == "cuda") and torch.cuda.is_available()
    dev = torch.device("cuda" if use_gpu else "cpu")
    use_bf16 = bool(use_gpu and plan.spec.bf16)
    tot_in = d_num + sum(cat_cards)
    k_ens = 16 if (n_f > 100_000 or tot_in > 500 or not use_gpu) else 32
    d_block = 384 if (tot_in > 400 or not use_gpu) else 512
    n_blocks = 3 if use_gpu else 2
    d_out = 1 if kind in ("regression", "binary") else n_cls
    if tot_in > 500:
        base_bs = 32 if n_f < 1_000 else (64 if n_f < 3_000 else 128)
    elif n_f >= 60_000:
        base_bs = 1024
    elif n_f >= 8_000:
        base_bs = 512
    elif n_f >= 3_000:
        base_bs = 128
    elif n_f >= 1_000:
        base_bs = 64
    else:
        base_bs = 32
    max_epochs = (35 if n_f >= 60_000 else (72 if n_f < 3_000 else 48)) if use_gpu else (24 if n_f < 3_000 else 14)
    patience = (10 if n_f < 3_000 else 8) if use_gpu else 4

    def _eval_split(mdl, xn, xc, bs_ev=2048):
        if (xn is not None and len(xn) == 0) or (xn is None and xc is not None and len(xc) == 0):
            return np.empty(0, dtype=np.float64) if kind == "regression" else np.empty((0, n_cls), dtype=np.float64)
        n_ev = len(xn) if xn is not None else len(xc)
        mdl.eval()
        outs = []
        with torch.inference_mode():
            for st in range(0, n_ev, bs_ev):
                en = min(n_ev, st + bs_ev)
                bn = torch.from_numpy(xn[st:en]).to(dev) if xn is not None else None
                bc = torch.from_numpy(xc[st:en]).to(dev) if xc is not None else None
                o = mdl(bn, bc).float()
                if kind == "regression":
                    outs.append((o.squeeze(-1).mean(dim=-1) * y_sd + y_mu).cpu().numpy())
                elif kind == "binary":
                    p1 = torch.sigmoid(o.squeeze(-1)).mean(dim=-1).cpu().numpy()
                    outs.append(np.column_stack([1.0 - p1, p1]))
                else:
                    outs.append(torch.softmax(o, dim=-1).mean(dim=1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    eff_bags = max(1, int(n_bags)) if use_gpu else 1
    if use_gpu and int(n_bags) == 1 and n_f <= 5_000:
        eff_bags = 2
    pv_list, pt_list = [], []
    saved_sds: list[dict[str, Any]] = []
    saved_bins: list[list[np.ndarray] | None] = []
    cur_bs = base_bs

    for b in range(eff_bags):
        b_seed = seed + 101 * b
        es_split = _make_internal_es_split(yf, kind, n_cls, frac=0.14, seed=b_seed, groups=groups, time_order=time_order)
        if es_split is not None:
            tr_idx, es_idx = es_split
            An_es = An_f[es_idx] if An_f is not None else None
            Ac_es = Ac_f[es_idx] if Ac_f is not None else None
            y_es_np = np.asarray(yf[es_idx], dtype=np.float64 if kind == "regression" else np.int64)
            eff_epochs = max_epochs
        else:
            tr_idx = np.arange(n_f, dtype=np.int64)
            An_es = Ac_es = None
            y_es_np = None
            eff_epochs = min(max_epochs, 24)
        n_in_tr = len(tr_idx)
        bins_cpu = _fit_ple_bins(tr_idx, b_seed)
        last_err: Exception | None = None
        for attempt in range(3):
            torch.manual_seed(b_seed)
            if use_gpu:
                torch.cuda.manual_seed_all(b_seed)
            mdl = best_sd = An_dev = Ac_dev = yf_dev = tr_idx_dev = es_idx_dev = None
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    num_emb = (
                        rtdl_num_embeddings.PiecewiseLinearEmbeddings(
                            bins=[bi.to(dev) for bi in bins_cpu], d_embedding=d_emb, activation=False, version="B",
                        )
                        if (bins_cpu is not None and d_num > 0)
                        else None
                    )
                mdl = tabm.TabM.make(
                    n_num_features=d_num, cat_cardinalities=cat_cards, d_out=d_out,
                    k=k_ens, n_blocks=n_blocks, d_block=d_block, dropout=0.15, num_embeddings=num_emb,
                ).to(dev)
                opt = torch.optim.AdamW(mdl.parameters(), lr=2e-3, weight_decay=3e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_epochs))
                best_loss, best_sd, wait = float("inf"), None, 0

                # Pre-stage full fold tensors on GPU once when <=48 MiB (100% lossless math, avoids per-batch H2D copies)
                pre_gpu = bool(use_gpu and (n_f * max(1, d_num + len(cat_cards)) <= 12_000_000))
                An_dev = torch.from_numpy(An_f).to(dev) if (pre_gpu and An_f is not None) else None
                Ac_dev = torch.from_numpy(Ac_f).to(dev) if (pre_gpu and Ac_f is not None) else None
                yf_dev = yf_t.to(dev) if pre_gpu else None
                tr_idx_dev = torch.from_numpy(tr_idx).to(dev) if pre_gpu else None
                es_idx_dev = torch.from_numpy(es_idx).to(dev) if (pre_gpu and es_split is not None) else None

                def _eval_es_dev():
                    mdl.eval()
                    outs_e = []
                    n_e = int(len(es_idx_dev))
                    with torch.inference_mode():
                        for st_e in range(0, n_e, 2048):
                            ix_e = es_idx_dev[st_e: st_e + 2048]
                            bn_e = An_dev[ix_e] if An_dev is not None else None
                            bc_e = Ac_dev[ix_e] if Ac_dev is not None else None
                            o_e = mdl(bn_e, bc_e).float()
                            if kind == "regression":
                                outs_e.append((o_e.squeeze(-1).mean(dim=-1) * y_sd + y_mu).cpu().numpy())
                            elif kind == "binary":
                                p1_e = torch.sigmoid(o_e.squeeze(-1)).mean(dim=-1).cpu().numpy()
                                outs_e.append(np.column_stack([1.0 - p1_e, p1_e]))
                            else:
                                outs_e.append(torch.softmax(o_e, dim=-1).mean(dim=1).cpu().numpy())
                    return np.concatenate(outs_e, axis=0)

                for _ep in range(eff_epochs):
                    mdl.train()
                    if pre_gpu and tr_idx_dev is not None and yf_dev is not None:
                        perm_t = tr_idx_dev[torch.randperm(n_in_tr, device=dev)]
                        for st in range(0, n_in_tr, cur_bs):
                            idx_t = perm_t[st: st + cur_bs]
                            bn = An_dev[idx_t] if An_dev is not None else None
                            bc = Ac_dev[idx_t] if Ac_dev is not None else None
                            by = yf_dev[idx_t]
                            opt.zero_grad(set_to_none=True)
                            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                                out = mdl(bn, bc)
                                if kind == "regression":
                                    loss = F.mse_loss(out.squeeze(-1), by[:, None].expand(-1, k_ens))
                                elif kind == "binary":
                                    loss = F.binary_cross_entropy_with_logits(out.squeeze(-1), by[:, None].expand(-1, k_ens))
                                else:
                                    loss = F.cross_entropy(out.reshape(-1, n_cls), by[:, None].expand(-1, k_ens).reshape(-1))
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                            opt.step()
                    else:
                        perm_local = tr_idx[torch.randperm(n_in_tr).numpy()]
                        for st in range(0, n_in_tr, cur_bs):
                            idx_np = perm_local[st: st + cur_bs]
                            bn = torch.from_numpy(An_f[idx_np]).to(dev) if An_f is not None else None
                            bc = torch.from_numpy(Ac_f[idx_np]).to(dev) if Ac_f is not None else None
                            by = yf_t[torch.from_numpy(idx_np)].to(dev)
                            opt.zero_grad(set_to_none=True)
                            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                                out = mdl(bn, bc)
                                if kind == "regression":
                                    loss = F.mse_loss(out.squeeze(-1), by[:, None].expand(-1, k_ens))
                                elif kind == "binary":
                                    loss = F.binary_cross_entropy_with_logits(out.squeeze(-1), by[:, None].expand(-1, k_ens))
                                else:
                                    loss = F.cross_entropy(out.reshape(-1, n_cls), by[:, None].expand(-1, k_ens).reshape(-1))
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                            opt.step()
                    sched.step()
                    if y_es_np is None or len(y_es_np) == 0:
                        continue
                    vpred = _eval_es_dev() if es_idx_dev is not None else _eval_split(mdl, An_es, Ac_es)
                    vloss = _nn_val_loss(vpred, y_es_np, kind, n_cls)
                    if np.isfinite(vloss) and vloss < best_loss - 1e-5:
                        best_loss = vloss
                        best_sd = {k: v.detach().clone() for k, v in mdl.state_dict().items()}
                        wait = 0
                    else:
                        wait += 1
                        if wait >= patience:
                            break
                if best_sd is not None:
                    mdl.load_state_dict(best_sd)
                pv_list.append(_eval_split(mdl, An_v, Ac_v))
                pt_list.append(_eval_split(mdl, An_t, Ac_t))
                if artifact_out is not None:
                    sd_save = best_sd if best_sd is not None else mdl.state_dict()
                    saved_sds.append({
                        k: (v.detach().float().cpu().numpy() if v.is_floating_point() else v.detach().cpu().numpy()) for k, v in sd_save.items()
                    })
                    saved_bins.append([bi.numpy() for bi in bins_cpu] if bins_cpu is not None else None)
                last_err = None
                break
            except Exception as exc:
                if not _is_oom_error(exc):
                    raise
                last_err = exc
                cur_bs = max(16, cur_bs // 2)
                if attempt >= 1 or cur_bs == 16:
                    use_gpu, use_bf16 = False, False
                    dev = torch.device("cpu")
            finally:
                best_sd = An_dev = Ac_dev = yf_dev = tr_idx_dev = es_idx_dev = None
                if mdl is not None:
                    del mdl
                release_cuda()
        if last_err is not None:
            raise last_err

    if artifact_out is not None and saved_sds:
        artifact_out.clear()
        artifact_out.update({
            "family": "tabm_ple",
            "sel_num_cols": sel_num_cols,
            "keep_mask": keep_mask_n,
            "med_dict": med_n_dict,
            "qt": qt_fit,
            "cat_maps": cat_maps_list,
            "cat_cards": cat_cards,
            "bins_np": saved_bins[0] if saved_bins else None,
            "bins_np_list": saved_bins,
            "d_emb": d_emb,
            "d_num": d_num,
            "d_out": d_out,
            "k_ens": k_ens,
            "d_block": d_block,
            "n_blocks": n_blocks,
            "y_mu": y_mu,
            "y_sd": y_sd,
            "state_dicts": saved_sds,
        })

    if kind == "regression":
        return safe_reg(np.mean(pv_list, axis=0)), safe_reg(np.mean(pt_list, axis=0))
    return safe_probs(np.mean(pv_list, axis=0), n_cls), safe_probs(np.mean(pt_list, axis=0), n_cls)


def _build_realmlp_net(dn: int, cc: list[int], dout: int, dh: int, nl: int, dp: float, d_plr: int):
    import torch
    import torch.nn as nn
    from . import rtdl_num_embeddings

    class _RealMLPNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.plr = (
                rtdl_num_embeddings.PeriodicEmbeddings(
                    dn, d_embedding=d_plr, n_frequencies=24, frequency_init_scale=0.05, activation=True, lite=False,
                )
                if dn > 0
                else None
            )
            self.cat_embs = nn.ModuleList([nn.Embedding(c, min(16, max(4, (c + 1) // 2))) for c in cc])
            in_dim = (dn * (d_plr + 1) if dn > 0 else 0) + sum(e.embedding_dim for e in self.cat_embs)
            self.feat_scale = nn.Parameter(torch.ones(in_dim))
            layers: list[nn.Module] = []
            cur = in_dim
            for _ in range(nl):
                layers.extend([nn.Linear(cur, dh), nn.LayerNorm(dh), nn.Mish(), nn.Dropout(dp)])
                cur = dh
            self.backbone = nn.Sequential(*layers)
            self.head = nn.Linear(cur, dout)

        def forward(self, xn, xc):
            parts = []
            if xn is not None and self.plr is not None:
                parts.extend([xn, self.plr(xn).flatten(1)])
            if xc is not None and len(self.cat_embs) > 0:
                for j, emb in enumerate(self.cat_embs):
                    parts.append(emb(xc[:, j]))
            h = torch.cat(parts, dim=1) * self.feat_scale
            return self.head(self.backbone(h))

    return _RealMLPNet()


def fit_predict_realmlp_plr(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, n_cls: int, plan: RunPlan,
    *, n_bags: int = 1, artifact_out: dict[str, Any] | None = None,
    groups: np.ndarray | None = None, time_order: np.ndarray | None = None, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """NeurIPS 2024 RealMLP-PLR (Smooth RobustClip + PeriodicEmbeddings + Mish + FeatureScale, Apache-2.0/MIT)."""
    import torch
    import torch.nn.functional as F
    from sklearn.preprocessing import RobustScaler

    n_f = len(Xf)
    cat_c, sel_num_cols, keep_mask_n, med_n_dict, rf, rv, rt = _prep_nn_numeric(Xf, Xv, Xt, yf, kind, max_cols=256)
    An_f = An_v = An_t = None
    sc_fit = None
    if rf is not None:
        if len(rf) > 50_000:
            sub_idx = np.random.default_rng(seed).choice(len(rf), size=50_000, replace=False)
            sc = RobustScaler().fit(rf[sub_idx])
        else:
            sc = RobustScaler().fit(rf)
        sc_fit = sc
        def _sclip(arr: np.ndarray) -> np.ndarray:
            z = np.clip(sc.transform(arr), -1e4, 1e4).astype(np.float32)
            return (z / np.sqrt(1.0 + (z / 3.0) ** 2)).astype(np.float32)
        An_f, An_v, An_t = _sclip(rf), _sclip(rv), _sclip(rt)

    cat_maps_list: list[tuple[str, dict[str, int], int]] = []
    Ac_f, Ac_v, Ac_t, cat_cards = _prep_nn_cats(Xf, Xv, Xt, cat_c, maps_out=cat_maps_list)

    d_num = int(An_f.shape[1]) if An_f is not None else 0
    if d_num == 0 and not cat_cards:
        raise ValueError("RealMLP-PLR has no usable numeric or categorical inputs.")

    y_mu, y_sd = 0.0, 1.0
    if kind == "regression":
        y_mu = float(np.mean(yf))
        y_sd = float(np.std(yf))
        if y_sd < 1e-12:
            return np.full(len(Xv), y_mu, dtype=np.float64), np.full(len(Xt), y_mu, dtype=np.float64)
        yf_t = torch.tensor((yf - y_mu) / y_sd, dtype=torch.float32)
    elif kind == "binary":
        yf_t = torch.tensor(yf.astype(np.float32), dtype=torch.float32)
    else:
        yf_t = torch.tensor(yf.astype(np.int64), dtype=torch.long)

    use_gpu = (plan.device == "cuda") and torch.cuda.is_available()
    dev = torch.device("cuda" if use_gpu else "cpu")
    use_bf16 = bool(use_gpu and plan.spec.bf16)
    d_plr = 16 if d_num <= 100 else 8
    d_hidden = 384 if use_gpu else 256
    n_layers = 3 if use_gpu else 2
    d_out = 1 if kind in ("regression", "binary") else n_cls
    if n_f >= 60_000:
        base_bs = 1024
    elif n_f >= 8_000:
        base_bs = 512
    elif n_f >= 3_000:
        base_bs = 128
    elif n_f >= 1_000:
        base_bs = 64
    else:
        base_bs = 32
    max_epochs = (32 if n_f >= 60_000 else (64 if n_f < 3_000 else 42)) if use_gpu else (24 if n_f < 3_000 else 14)
    patience = (10 if n_f < 3_000 else 7) if use_gpu else 4

    def _eval_split(mdl, xn, xc, bs_ev=2048):
        if (xn is not None and len(xn) == 0) or (xn is None and xc is not None and len(xc) == 0):
            return np.empty(0, dtype=np.float64) if kind == "regression" else np.empty((0, n_cls), dtype=np.float64)
        n_ev = len(xn) if xn is not None else len(xc)
        mdl.eval()
        outs = []
        with torch.inference_mode():
            for st in range(0, n_ev, bs_ev):
                en = min(n_ev, st + bs_ev)
                bn = torch.from_numpy(xn[st:en]).to(dev) if xn is not None else None
                bc = torch.from_numpy(xc[st:en]).to(dev) if xc is not None else None
                o = mdl(bn, bc).float()
                if kind == "regression":
                    outs.append((o.squeeze(-1) * y_sd + y_mu).cpu().numpy())
                elif kind == "binary":
                    p1 = torch.sigmoid(o.squeeze(-1)).cpu().numpy()
                    outs.append(np.column_stack([1.0 - p1, p1]))
                else:
                    outs.append(torch.softmax(o, dim=-1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    eff_bags = max(1, int(n_bags)) if use_gpu else 1
    if use_gpu and int(n_bags) == 1 and n_f <= 5_000:
        eff_bags = 2
    pv_list, pt_list = [], []
    saved_sds: list[dict[str, Any]] = []
    cur_bs = base_bs

    for b in range(eff_bags):
        b_seed = seed + 101 * b
        es_split = _make_internal_es_split(yf, kind, n_cls, frac=0.14, seed=b_seed, groups=groups, time_order=time_order)
        if es_split is not None:
            tr_idx, es_idx = es_split
            An_es = An_f[es_idx] if An_f is not None else None
            Ac_es = Ac_f[es_idx] if Ac_f is not None else None
            y_es_np = np.asarray(yf[es_idx], dtype=np.float64 if kind == "regression" else np.int64)
            eff_epochs = max_epochs
        else:
            tr_idx = np.arange(n_f, dtype=np.int64)
            An_es = Ac_es = None
            y_es_np = None
            eff_epochs = min(max_epochs, 24)
        n_in_tr = len(tr_idx)
        last_err: Exception | None = None
        for attempt in range(3):
            torch.manual_seed(b_seed)
            if use_gpu:
                torch.cuda.manual_seed_all(b_seed)
            mdl = best_sd = An_dev = Ac_dev = yf_dev = tr_idx_dev = es_idx_dev = None
            try:
                mdl = _build_realmlp_net(d_num, cat_cards, d_out, d_hidden, n_layers, 0.20, d_plr).to(dev)
                opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=2e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_epochs))
                best_loss, best_sd, wait = float("inf"), None, 0

                # Pre-stage full fold tensors on GPU once when <=48 MiB (100% lossless math, avoids per-batch H2D copies)
                pre_gpu = bool(use_gpu and (n_f * max(1, d_num + len(cat_cards)) <= 12_000_000))
                An_dev = torch.from_numpy(An_f).to(dev) if (pre_gpu and An_f is not None) else None
                Ac_dev = torch.from_numpy(Ac_f).to(dev) if (pre_gpu and Ac_f is not None) else None
                yf_dev = yf_t.to(dev) if pre_gpu else None
                tr_idx_dev = torch.from_numpy(tr_idx).to(dev) if pre_gpu else None
                es_idx_dev = torch.from_numpy(es_idx).to(dev) if (pre_gpu and es_split is not None) else None

                def _eval_es_dev_mlp():
                    mdl.eval()
                    outs_e = []
                    n_e = int(len(es_idx_dev))
                    with torch.inference_mode():
                        for st_e in range(0, n_e, 2048):
                            ix_e = es_idx_dev[st_e: st_e + 2048]
                            bn_e = An_dev[ix_e] if An_dev is not None else None
                            bc_e = Ac_dev[ix_e] if Ac_dev is not None else None
                            o_e = mdl(bn_e, bc_e).float()
                            if kind == "regression":
                                outs_e.append((o_e.squeeze(-1) * y_sd + y_mu).cpu().numpy())
                            elif kind == "binary":
                                p1_e = torch.sigmoid(o_e.squeeze(-1)).cpu().numpy()
                                outs_e.append(np.column_stack([1.0 - p1_e, p1_e]))
                            else:
                                outs_e.append(torch.softmax(o_e, dim=-1).cpu().numpy())
                    return np.concatenate(outs_e, axis=0)

                for _ep in range(eff_epochs):
                    mdl.train()
                    if pre_gpu and tr_idx_dev is not None and yf_dev is not None:
                        perm_t = tr_idx_dev[torch.randperm(n_in_tr, device=dev)]
                        for st in range(0, n_in_tr, cur_bs):
                            idx_t = perm_t[st: st + cur_bs]
                            bn = An_dev[idx_t] if An_dev is not None else None
                            bc = Ac_dev[idx_t] if Ac_dev is not None else None
                            by = yf_dev[idx_t]
                            opt.zero_grad(set_to_none=True)
                            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                                out = mdl(bn, bc)
                                if kind == "regression":
                                    loss = F.mse_loss(out.squeeze(-1), by)
                                elif kind == "binary":
                                    loss = F.binary_cross_entropy_with_logits(out.squeeze(-1), by)
                                else:
                                    loss = F.cross_entropy(out, by)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                            opt.step()
                    else:
                        perm_local = tr_idx[torch.randperm(n_in_tr).numpy()]
                        for st in range(0, n_in_tr, cur_bs):
                            idx_np = perm_local[st: st + cur_bs]
                            bn = torch.from_numpy(An_f[idx_np]).to(dev) if An_f is not None else None
                            bc = torch.from_numpy(Ac_f[idx_np]).to(dev) if Ac_f is not None else None
                            by = yf_t[torch.from_numpy(idx_np)].to(dev)
                            opt.zero_grad(set_to_none=True)
                            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                                out = mdl(bn, bc)
                                if kind == "regression":
                                    loss = F.mse_loss(out.squeeze(-1), by)
                                elif kind == "binary":
                                    loss = F.binary_cross_entropy_with_logits(out.squeeze(-1), by)
                                else:
                                    loss = F.cross_entropy(out, by)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                            opt.step()
                    sched.step()
                    if y_es_np is None or len(y_es_np) == 0:
                        continue
                    vpred = _eval_es_dev_mlp() if es_idx_dev is not None else _eval_split(mdl, An_es, Ac_es)
                    vloss = _nn_val_loss(vpred, y_es_np, kind, n_cls)
                    if np.isfinite(vloss) and vloss < best_loss - 1e-5:
                        best_loss = vloss
                        best_sd = {k: v.detach().clone() for k, v in mdl.state_dict().items()}
                        wait = 0
                    else:
                        wait += 1
                        if wait >= patience:
                            break
                if best_sd is not None:
                    mdl.load_state_dict(best_sd)
                pv_list.append(_eval_split(mdl, An_v, Ac_v))
                pt_list.append(_eval_split(mdl, An_t, Ac_t))
                if artifact_out is not None:
                    sd_save = best_sd if best_sd is not None else mdl.state_dict()
                    saved_sds.append({
                        k: (v.detach().float().cpu().numpy() if v.is_floating_point() else v.detach().cpu().numpy()) for k, v in sd_save.items()
                    })
                last_err = None
                break
            except Exception as exc:
                if not _is_oom_error(exc):
                    raise
                last_err = exc
                cur_bs = max(16, cur_bs // 2)
                if attempt >= 1 or cur_bs == 16:
                    use_gpu, use_bf16 = False, False
                    dev = torch.device("cpu")
            finally:
                best_sd = An_dev = Ac_dev = yf_dev = tr_idx_dev = es_idx_dev = None
                if mdl is not None:
                    del mdl
                release_cuda()
        if last_err is not None:
            raise last_err

    if artifact_out is not None and saved_sds:
        artifact_out.clear()
        artifact_out.update({
            "family": "realmlp_plr",
            "sel_num_cols": sel_num_cols,
            "keep_mask": keep_mask_n,
            "med_dict": med_n_dict,
            "scaler": sc_fit,
            "cat_maps": cat_maps_list,
            "cat_cards": cat_cards,
            "d_plr": d_plr,
            "d_num": d_num,
            "d_out": d_out,
            "d_hidden": d_hidden,
            "n_layers": n_layers,
            "y_mu": y_mu,
            "y_sd": y_sd,
            "state_dicts": saved_sds,
        })

    if kind == "regression":
        return safe_reg(np.mean(pv_list, axis=0)), safe_reg(np.mean(pt_list, axis=0))
    return safe_probs(np.mean(pv_list, axis=0), n_cls), safe_probs(np.mean(pt_list, axis=0), n_cls)


def _prep_xrfm_matrix(
    Xf: pd.DataFrame,
    Xv: pd.DataFrame,
    Xt: pd.DataFrame,
    yf: np.ndarray,
    kind: str,
    *,
    state_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth-clipped numeric + compact one-hot/freq feature matrix for xRFM Laplace kernels."""
    from sklearn.preprocessing import StandardScaler

    num_c = [
        c for c in Xf.columns
        if pd.api.types.is_numeric_dtype(Xf[c]) and not pd.api.types.is_bool_dtype(Xf[c])
    ]
    cat_c = [c for c in Xf.columns if c not in num_c]
    parts_f, parts_v, parts_t = [], [], []
    sel_num: list[str] = []
    keep_mask = None
    med_dict: dict[str, float] = {}
    sc_num = None
    if num_c:
        df_nf = Xf[num_c].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        df_nv = Xv[num_c].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        df_nt = Xt[num_c].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        if len(num_c) > 128:
            df_nf, df_nv, df_nt = select_top_cols(df_nf, yf, df_nv, df_nt, 128, kind)
        sel_num = list(df_nf.columns)
        med = df_nf.median()
        med_dict = {str(k): (float(v) if np.isfinite(v) else 0.0) for k, v in med.to_dict().items()}
        rf = df_nf.fillna(med).fillna(0.0).to_numpy(dtype=np.float32)
        rv = df_nv.fillna(med).fillna(0.0).to_numpy(dtype=np.float32)
        rt = df_nt.fillna(med).fillna(0.0).to_numpy(dtype=np.float32)
        keep_mask = np.std(rf, axis=0) > 1e-12
        if np.any(keep_mask):
            sc_num = StandardScaler().fit(rf[:, keep_mask])
            def _sclip(a: np.ndarray) -> np.ndarray:
                z = np.clip(sc_num.transform(a), -1e4, 1e4).astype(np.float32)
                return (z / np.sqrt(1.0 + (z / 4.0) ** 2)).astype(np.float32)
            parts_f.append(_sclip(rf[:, keep_mask]))
            parts_v.append(_sclip(rv[:, keep_mask]))
            parts_t.append(_sclip(rt[:, keep_mask]))

    cur_dim = int(parts_f[0].shape[1]) if parts_f else 0
    oh_specs: list[tuple[str, list[str], float]] = []
    freq_specs: list[tuple[str, dict[str, float], float, float]] = []
    oh_f: list[np.ndarray] = []
    oh_v: list[np.ndarray] = []
    oh_t: list[np.ndarray] = []
    freq_f: list[np.ndarray] = []
    freq_v: list[np.ndarray] = []
    freq_t: list[np.ndarray] = []
    for c in cat_c[:32]:
        if cur_dim >= 192:
            break
        sf = Xf[c].astype("string").fillna("__MISS__").astype(str)
        sv = Xv[c].astype("string").fillna("__MISS__").astype(str)
        st = Xt[c].astype("string").fillna("__MISS__").astype(str)
        vc = sf.value_counts()
        if len(vc) <= 1:
            continue
        if len(vc) <= 16 and cur_dim + len(vc) <= 192:
            cats_u = [str(v) for v in vc.index.tolist()]
            scale = float(1.0 / np.sqrt(max(1.0, float(len(cats_u)))))
            oh_specs.append((c, cats_u, scale))
            oh_f.append(np.column_stack([(sf == v).to_numpy(dtype=np.float32) * scale for v in cats_u]))
            oh_v.append(np.column_stack([(sv == v).to_numpy(dtype=np.float32) * scale for v in cats_u]))
            oh_t.append(np.column_stack([(st == v).to_numpy(dtype=np.float32) * scale for v in cats_u]))
            cur_dim += len(cats_u)
        else:
            fmap = {str(k): float(v) for k, v in (vc / max(1, len(sf))).to_dict().items()}
            ff = sf.map(fmap).fillna(0.0).to_numpy(dtype=np.float32)
            mu_f, sd_f = float(np.mean(ff)), float(max(1e-6, np.std(ff)))
            freq_specs.append((c, fmap, mu_f, sd_f))
            freq_f.append(((ff - mu_f) / sd_f)[:, None].astype(np.float32))
            freq_v.append(((sv.map(fmap).fillna(0.0).to_numpy(dtype=np.float32) - mu_f) / sd_f)[:, None].astype(np.float32))
            freq_t.append(((st.map(fmap).fillna(0.0).to_numpy(dtype=np.float32) - mu_f) / sd_f)[:, None].astype(np.float32))
            cur_dim += 1

    # Always assemble in canonical [num | oh | freq] layout so serving matches training 100%
    parts_f.extend(oh_f)
    parts_f.extend(freq_f)
    parts_v.extend(oh_v)
    parts_v.extend(freq_v)
    parts_t.extend(oh_t)
    parts_t.extend(freq_t)

    if not parts_f:
        raise ValueError("xRFM has no usable numeric or categorical inputs.")
    if state_out is not None:
        state_out.clear()
        state_out.update({
            "sel_num_cols": sel_num,
            "keep_mask": keep_mask,
            "med_dict": med_dict,
            "scaler": sc_num,
            "oh_specs": oh_specs,
            "freq_specs": freq_specs,
        })
    return np.hstack(parts_f).astype(np.float32), np.hstack(parts_v).astype(np.float32), np.hstack(parts_t).astype(np.float32)


def _apply_xrfm_matrix(X_q: pd.DataFrame, state: dict[str, Any]) -> np.ndarray:
    parts: list[np.ndarray] = []
    sel_num = list(state.get("sel_num_cols") or [])
    keep_mask = state.get("keep_mask")
    sc_num = state.get("scaler")
    med_d = state.get("med_dict") or {}
    if sel_num and keep_mask is not None and np.any(keep_mask) and sc_num is not None:
        df_n = pd.DataFrame({c: X_q[c] if c in X_q.columns else np.nan for c in sel_num}, index=X_q.index)
        df_n = df_n.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        for c in sel_num:
            df_n[c] = df_n[c].fillna(med_d.get(c, 0.0)).fillna(0.0)
        arr_n = df_n.to_numpy(dtype=np.float32)[:, keep_mask]
        z = np.clip(sc_num.transform(arr_n), -1e4, 1e4).astype(np.float32)
        parts.append((z / np.sqrt(1.0 + (z / 4.0) ** 2)).astype(np.float32))
    for c, cats_u, scale in (state.get("oh_specs") or []):
        s = X_q[c].astype("string").fillna("__MISS__").astype(str) if c in X_q.columns else pd.Series(["__MISS__"] * len(X_q), index=X_q.index)
        parts.append(np.column_stack([(s == v).to_numpy(dtype=np.float32) * float(scale) for v in cats_u]))
    for c, fmap, mu_f, sd_f in (state.get("freq_specs") or []):
        s = X_q[c].astype("string").fillna("__MISS__").astype(str) if c in X_q.columns else pd.Series(["__MISS__"] * len(X_q), index=X_q.index)
        parts.append(((s.map(fmap).fillna(0.0).to_numpy(dtype=np.float32) - float(mu_f)) / float(sd_f))[:, None].astype(np.float32))
    return np.hstack(parts).astype(np.float32)


def fit_predict_xrfm(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, n_cls: int, plan: RunPlan,
    *, artifact_out: dict[str, Any] | None = None,
    groups: np.ndarray | None = None, time_order: np.ndarray | None = None, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """xRFM Recursive Feature Machine: Adaptive AGOP Laplace Kernel (pure PyTorch, Apache/MIT commercial-safe)."""
    import torch
    from sklearn.linear_model import LogisticRegression

    n_f = len(Xf)
    if n_f < 60 or n_f > 16_000 or (kind == "multiclass" and n_cls > 20):
        raise ValueError("xRFM runs on 60 <= n <= 16,000 and <= 20 classes.")

    prep_state: dict[str, Any] = {}
    Af, Av, At = _prep_xrfm_matrix(Xf, Xv, Xt, yf, kind, state_out=prep_state)
    d = Af.shape[1]

    y_mu, y_sd = 0.0, 1.0
    if kind == "regression":
        y_mu = float(np.mean(yf))
        y_sd = float(np.std(yf))
        if y_sd < 1e-12:
            return np.full(len(Xv), y_mu, dtype=np.float64), np.full(len(Xt), y_mu, dtype=np.float64)
        Y_np = ((np.asarray(yf, dtype=np.float32) - y_mu) / y_sd)[:, None]
    elif kind == "binary":
        yi_f = np.asarray(yf, dtype=np.int64)
        Y_np = (2.0 * yi_f.astype(np.float32) - 1.0)[:, None]
    else:
        yi_f = np.asarray(yf, dtype=np.int64)
        Y_np = np.full((n_f, n_cls), -1.0 / max(1, n_cls - 1), dtype=np.float32)
        Y_np[np.arange(n_f), np.clip(yi_f, 0, n_cls - 1)] = 1.0

    use_gpu = (plan.device == "cuda") and torch.cuda.is_available()
    dev = torch.device("cuda" if use_gpu else "cpu")
    exact_loocv = (groups is None) and (time_order is None) and (n_f <= 2_800)
    es_split = None if exact_loocv else _make_internal_es_split(
        yf, kind, n_cls, frac=0.14, seed=seed, groups=groups, time_order=time_order,
    )
    if (not exact_loocv) and es_split is None:
        if groups is None and time_order is None and n_f <= 2_800:
            exact_loocv = True
        else:
            raise ValueError("xRFM could not construct a safe internal validation split.")

    lam_grid = (1e-3, 1e-2, 1e-1, 1.0)
    n_iters = 3

    def _run_xrfm(target_dev: torch.device):
        rng = np.random.default_rng(seed)
        if exact_loocv:
            X_fit_t = torch.from_numpy(Af).to(target_dev)
            Y_fit_t = torch.from_numpy(Y_np).to(target_dev)
            X_es_t = Y_es_t = None
            an_idx = np.arange(n_f, dtype=np.int64)
            y_cal_true = yf
        else:
            tr_i, es_i = es_split
            X_fit_t = torch.from_numpy(Af[tr_i]).to(target_dev)
            Y_fit_t = torch.from_numpy(Y_np[tr_i]).to(target_dev)
            X_es_t = torch.from_numpy(Af[es_i]).to(target_dev)
            Y_es_t = torch.from_numpy(Y_np[es_i]).to(target_dev)
            m_cap = min(len(tr_i), 2_200)
            if len(tr_i) > m_cap:
                an_idx = np.sort(rng.choice(len(tr_i), size=m_cap, replace=False))
            else:
                an_idx = np.arange(len(tr_i), dtype=np.int64)
            y_cal_true = yf[es_i]

        X_an_t = X_fit_t[an_idx]
        n_fit_r = X_fit_t.shape[0]
        m_an = X_an_t.shape[0]
        is_exact_k = (m_an == n_fit_r)
        eye_d = torch.eye(d, dtype=torch.float32, device=target_dev)
        eye_m = torch.eye(m_an, dtype=torch.float32, device=target_dev)
        M = eye_d.clone()
        M_sqrt = eye_d.clone()

        best_err = float("inf")
        best_state: tuple[torch.Tensor, float, torch.Tensor, np.ndarray] | None = None

        sub_bw = torch.from_numpy(rng.choice(n_fit_r, size=min(n_fit_r, 512), replace=False)).to(target_dev)
        sub_g = torch.from_numpy(rng.choice(n_fit_r, size=min(n_fit_r, 1_024), replace=False)).to(target_dev)

        for it in range(n_iters):
            Z_fit = X_fit_t @ M_sqrt
            Z_an = Z_fit if is_exact_k else (X_an_t @ M_sqrt)
            Z_bw = Z_fit[sub_bw]
            bw_dists = torch.cdist(Z_bw, Z_bw)
            L_bw = max(1e-2, float(torch.median(bw_dists).item()))

            D_nm = torch.cdist(Z_fit, Z_an).clamp_min_(0.0)
            K_nm = torch.exp(-D_nm / L_bw)
            K_mm = K_nm if is_exact_k else torch.exp(-torch.cdist(Z_an, Z_an).clamp_min_(0.0) / L_bw)
            K_es = torch.exp(-torch.cdist(X_es_t @ M_sqrt, Z_an).clamp_min_(0.0) / L_bw) if X_es_t is not None else None
            if not is_exact_k:
                KtK = K_nm.T @ K_nm
                KtY = K_nm.T @ Y_fit_t

            it_best_err = float("inf")
            it_best_alpha = None
            it_best_oof = None
            for lam in lam_grid:
                try:
                    if is_exact_k:
                        A_mat = K_mm + float(lam) * eye_m
                        L_chol = torch.linalg.cholesky(A_mat)
                        alpha = torch.cholesky_solve(Y_fit_t, L_chol)
                        if exact_loocv:
                            c_diag = torch.cholesky_inverse(L_chol).diagonal().clamp_min_(1e-6)
                            oof_p = Y_fit_t - alpha / c_diag[:, None]
                            err_val = float(torch.mean((oof_p - Y_fit_t) ** 2).item())
                        else:
                            oof_p = K_es @ alpha
                            err_val = float(torch.mean((oof_p - Y_es_t) ** 2).item())
                    else:
                        A_mat = KtK + float(lam) * K_mm + max(1e-4, float(lam) * 1e-3) * eye_m
                        alpha = torch.linalg.solve(A_mat, KtY)
                        oof_p = K_es @ alpha
                        err_val = float(torch.mean((oof_p - Y_es_t) ** 2).item())
                    if np.isfinite(err_val) and err_val < it_best_err:
                        it_best_err = err_val
                        it_best_alpha = alpha
                        it_best_oof = oof_p.detach().cpu().numpy()
                except Exception:
                    continue

            if it_best_alpha is None or it_best_oof is None:
                break
            if it_best_err < best_err - 1e-6:
                best_err = it_best_err
                best_state = (M_sqrt.detach().clone(), float(L_bw), it_best_alpha.detach().clone(), it_best_oof.copy())

            if it + 1 < n_iters:
                # Exact analytic AGOP update: M_new = (1/n_g) sum_i J_f(x_i)^T J_f(x_i)
                # Zeroing D <= 1e-5 avoids float32 catastrophic cancellation on self-terms (x_i == x_j)
                X_g = X_fit_t[sub_g]
                D_g = D_nm[sub_g]
                W = torch.where(D_g > 1e-5, K_nm[sub_g] / (L_bw * D_g.clamp_min(1e-5)), torch.zeros_like(D_g))
                agop = torch.zeros((d, d), dtype=torch.float32, device=target_dev)
                n_g_f = float(X_g.shape[0])
                for o_i in range(it_best_alpha.shape[1]):
                    wa = W * it_best_alpha[:, o_i][None, :]
                    g_raw = wa.sum(dim=1, keepdim=True) * X_g - (wa @ X_an_t)
                    grad = -(g_raw @ M)
                    agop.add_(grad.T @ grad, alpha=1.0 / max(1.0, n_g_f))
                agop = 0.5 * (agop + agop.T)
                evals, evecs = torch.linalg.eigh(agop)
                evals = torch.sqrt(evals.clamp_min(0.0))
                tr_val = float(evals.sum().item())
                if np.isfinite(tr_val) and tr_val > 1e-8:
                    evals_n = evals * (float(d) / tr_val)
                    evals_d = 0.85 * evals_n + 0.15
                    M = (evecs * evals_d[None, :]) @ evecs.T
                    M_sqrt = (evecs * torch.sqrt(evals_d)[None, :]) @ evecs.T

        if best_state is None:
            raise RuntimeError("xRFM kernel solve failed to converge.")

        b_M_sqrt, b_L, b_alpha, b_oof_scores = best_state
        # Batched prediction on Xv and Xt (exact B=1 == B=N parity)
        def _pred_arr(arr_np: np.ndarray) -> np.ndarray:
            if len(arr_np) == 0:
                return np.empty((0, b_alpha.shape[1]), dtype=np.float64)
            Z_an_b = X_an_t @ b_M_sqrt
            outs = []
            for st in range(0, len(arr_np), 2048):
                zq = torch.from_numpy(arr_np[st: st + 2048]).to(target_dev) @ b_M_sqrt
                kq = torch.exp(-torch.cdist(zq, Z_an_b).clamp_min_(0.0) / b_L)
                outs.append((kq @ b_alpha).detach().cpu().numpy())
            return np.concatenate(outs, axis=0).astype(np.float64)

        raw_v = _pred_arr(Av)
        raw_t = _pred_arr(At)
        return (
            raw_v, raw_t, b_oof_scores, y_cal_true,
            X_an_t.detach().cpu().numpy().astype(np.float32),
            b_M_sqrt.detach().cpu().numpy().astype(np.float32),
            float(b_L),
            b_alpha.detach().cpu().numpy().astype(np.float32),
        )

    last_err: Exception | None = None
    res_x = None
    for try_dev in ([dev, torch.device("cpu")] if use_gpu else [torch.device("cpu")]):
        try:
            with torch.inference_mode():
                res_x = _run_xrfm(try_dev)
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            if not _is_oom_error(exc) or try_dev.type == "cpu":
                raise
        finally:
            if try_dev.type == "cuda":
                release_cuda()
    if last_err is not None or res_x is None:
        raise last_err or RuntimeError("xRFM failed.")

    raw_v, raw_t, oof_scores, y_cal_true, X_an_np, M_sqrt_np, b_L, alpha_np = res_x
    cal_model = None
    if kind == "regression":
        pv = safe_reg(raw_v[:, 0] * y_sd + y_mu)
        pt = safe_reg(raw_t[:, 0] * y_sd + y_mu)
    else:
        yi_cal = np.asarray(y_cal_true, dtype=np.int64)
        sc_cal = np.clip(np.asarray(oof_scores, dtype=np.float64), -10.0, 10.0)
        if len(np.unique(yi_cal)) >= (2 if kind == "binary" else n_cls):
            try:
                cal_model = LogisticRegression(C=2.0, max_iter=300, random_state=seed).fit(sc_cal, yi_cal)
                pv = safe_probs(cal_model.predict_proba(np.clip(raw_v, -10.0, 10.0)), n_cls)
                pt = safe_probs(cal_model.predict_proba(np.clip(raw_t, -10.0, 10.0)), n_cls)
            except Exception:
                cal_model = None
        if cal_model is None:
            if kind == "binary":
                p1v = expit(np.clip(raw_v[:, 0] * 2.5, -20.0, 20.0))
                p1t = expit(np.clip(raw_t[:, 0] * 2.5, -20.0, 20.0))
                pv = safe_probs(np.column_stack([1.0 - p1v, p1v]), 2)
                pt = safe_probs(np.column_stack([1.0 - p1t, p1t]), 2)
            else:
                from scipy.special import softmax as _sm
                pv = safe_probs(_sm(np.clip(raw_v * 2.5, -20.0, 20.0), axis=1), n_cls)
                pt = safe_probs(_sm(np.clip(raw_t * 2.5, -20.0, 20.0), axis=1), n_cls)

    if artifact_out is not None:
        artifact_out.clear()
        artifact_out.update({
            "family": "xrfm",
            "prep_state": prep_state,
            "X_an": X_an_np,
            "M_sqrt": M_sqrt_np,
            "L_bw": float(b_L),
            "alpha": alpha_np,
            "y_mu": float(y_mu),
            "y_sd": float(y_sd),
            "cal_model": cal_model,
        })
    return pv, pt


def _build_modern_nca_net(dn: int, cc: list[int], d_plr: int, d_hidden: int, d_embed: int, dp: float):
    import torch
    import torch.nn as nn
    from . import rtdl_num_embeddings

    class _ModernNCANet(nn.Module):
        def __init__(self):
            super().__init__()
            self.plr = (
                rtdl_num_embeddings.PeriodicEmbeddings(
                    dn, d_embedding=d_plr, n_frequencies=24, frequency_init_scale=0.05, activation=True, lite=False,
                )
                if dn > 0
                else None
            )
            self.cat_embs = nn.ModuleList([nn.Embedding(c, min(16, max(4, (c + 1) // 2))) for c in cc])
            in_dim = (dn * (d_plr + 1) if dn > 0 else 0) + sum(e.embedding_dim for e in self.cat_embs)
            self.in_proj = nn.Linear(in_dim, d_hidden)
            self.block1 = nn.Sequential(
                nn.LayerNorm(d_hidden), nn.SiLU(), nn.Dropout(dp), nn.Linear(d_hidden, d_hidden),
            )
            self.block2 = nn.Sequential(
                nn.LayerNorm(d_hidden), nn.SiLU(), nn.Dropout(dp), nn.Linear(d_hidden, d_hidden),
            )
            self.out_norm = nn.LayerNorm(d_hidden)
            self.out_proj = nn.Linear(d_hidden, d_embed)
            self.log_temp = nn.Parameter(torch.tensor(0.0))

        def encode(self, xn, xc) -> torch.Tensor:
            parts = []
            if xn is not None and self.plr is not None:
                parts.extend([xn, self.plr(xn).flatten(1)])
            if xc is not None and len(self.cat_embs) > 0:
                for j, emb in enumerate(self.cat_embs):
                    parts.append(emb(xc[:, j]))
            h = self.in_proj(torch.cat(parts, dim=1))
            h = h + self.block1(h)
            h = h + self.block2(h)
            return self.out_proj(self.out_norm(h))

    return _ModernNCANet()


def _modern_nca_retrieve(
    q_emb: Any,
    ref_emb: Any,
    ref_y: Any,
    log_temp: Any,
    *,
    mask_self_indices: tuple[Any, Any] | None = None,
) -> Any:
    import torch
    import torch.nn.functional as F

    d2 = torch.cdist(q_emb, ref_emb, p=2.0).pow(2)
    scale = torch.exp(torch.clamp(log_temp, -2.5, 2.5)) / max(1.0, float(q_emb.shape[1]) ** 0.5)
    logits = -d2 * scale
    if mask_self_indices is not None:
        ri, ci = mask_self_indices
        logits[ri, ci] = -1e9
    attn = F.softmax(logits, dim=1)
    return attn @ ref_y


def fit_predict_modern_nca(
    Xf: pd.DataFrame, yf: np.ndarray, Xv: pd.DataFrame, Xt: pd.DataFrame,
    kind: str, n_cls: int, plan: RunPlan,
    *, artifact_out: dict[str, Any] | None = None,
    groups: np.ndarray | None = None, time_order: np.ndarray | None = None, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """ICLR 2025 ModernNCA: Deep Differentiable Soft-kNN Retrieval Network (pure PyTorch, Apache/MIT commercial-safe)."""
    import torch
    import torch.nn.functional as F
    from sklearn.preprocessing import QuantileTransformer

    n_f = len(Xf)
    if n_f < 120 or n_f > 25_000 or (kind == "multiclass" and n_cls > 20):
        raise ValueError("ModernNCA runs on 120 <= n <= 25,000 and <= 20 classes.")

    cat_c, sel_num_cols, keep_mask_n, med_n_dict, rf, rv, rt = _prep_nn_numeric(Xf, Xv, Xt, yf, kind, max_cols=256)
    An_f = An_v = An_t = None
    qt_fit = None
    if rf is not None:
        qt = QuantileTransformer(n_quantiles=max(2, min(1000, n_f)), output_distribution="normal", random_state=seed)
        An_f = np.clip(qt.fit_transform(rf), -8.0, 8.0).astype(np.float32)
        An_v = np.clip(qt.transform(rv), -8.0, 8.0).astype(np.float32)
        An_t = np.clip(qt.transform(rt), -8.0, 8.0).astype(np.float32)
        qt_fit = qt

    cat_maps_list: list[tuple[str, dict[str, int], int]] = []
    Ac_f, Ac_v, Ac_t, cat_cards = _prep_nn_cats(Xf, Xv, Xt, cat_c, maps_out=cat_maps_list)
    d_num = int(An_f.shape[1]) if An_f is not None else 0
    if d_num == 0 and not cat_cards:
        raise ValueError("ModernNCA has no usable numeric or categorical inputs.")

    y_mu, y_sd = 0.0, 1.0
    if kind == "regression":
        y_mu = float(np.mean(yf))
        y_sd = float(np.std(yf))
        if y_sd < 1e-12:
            return np.full(len(Xv), y_mu, dtype=np.float64), np.full(len(Xt), y_mu, dtype=np.float64)
        Y_mat = ((np.asarray(yf, dtype=np.float32) - y_mu) / y_sd)[:, None]
    else:
        yi_f = np.clip(np.asarray(yf, dtype=np.int64), 0, n_cls - 1)
        Y_mat = np.zeros((n_f, n_cls), dtype=np.float32)
        Y_mat[np.arange(n_f), yi_f] = 1.0

    es_split = _make_internal_es_split(yf, kind, n_cls, frac=0.14, seed=seed, groups=groups, time_order=time_order)
    if es_split is not None:
        tr_idx, es_idx = es_split
        An_es = An_f[es_idx] if An_f is not None else None
        Ac_es = Ac_f[es_idx] if Ac_f is not None else None
        y_es_np = np.asarray(yf[es_idx], dtype=np.float64 if kind == "regression" else np.int64)
    else:
        tr_idx = np.arange(n_f, dtype=np.int64)
        An_es = Ac_es = None
        y_es_np = None

    use_gpu = (plan.device == "cuda") and torch.cuda.is_available()
    dev = torch.device("cuda" if use_gpu else "cpu")
    d_plr = 16 if d_num <= 100 else 8
    d_hidden = 256 if use_gpu else 192
    d_embed = 128
    n_in_tr = len(tr_idx)
    cur_bs = 64 if n_in_tr < 1_500 else (128 if n_in_tr < 6_000 else 256)
    cand_cap = min(n_in_tr, 1_536)
    max_epochs = (48 if n_in_tr < 4_000 else 30) if use_gpu else (20 if n_in_tr < 4_000 else 12)
    patience = 8 if use_gpu else 4

    rng_ref = np.random.default_rng(seed)
    ref_cap = min(n_in_tr, 4_096)
    if n_in_tr > ref_cap:
        if kind != "regression":
            ref_local = _cap_context(tr_idx, yf[tr_idx], ref_cap, kind=kind, seed=seed)[0]
        else:
            ref_local = np.sort(rng_ref.choice(tr_idx, size=ref_cap, replace=False))
    else:
        ref_local = tr_idx

    last_err: Exception | None = None
    pv_out = pt_out = None
    saved_art: dict[str, Any] | None = None
    for attempt in range(3):
        rng = np.random.default_rng(seed + 17)
        torch.manual_seed(seed)
        if use_gpu:
            torch.cuda.manual_seed_all(seed)
        mdl = best_sd = Y_t_all = An_dev = Ac_dev = yf_cls_dev = None
        try:
            mdl = _build_modern_nca_net(d_num, cat_cards, d_plr, d_hidden, d_embed, 0.20).to(dev)
            opt = torch.optim.AdamW(mdl.parameters(), lr=2.0e-3, weight_decay=1.5e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_epochs))
            Y_t_all = torch.from_numpy(Y_mat).to(dev)
            best_loss, best_sd, wait = float("inf"), None, 0

            def _encode_all(xn, xc, bs_e=2048):
                n_e = len(xn) if xn is not None else len(xc)
                if n_e == 0:
                    return torch.empty((0, d_embed), dtype=torch.float32, device=dev)
                embs = []
                for st in range(0, n_e, bs_e):
                    en = min(n_e, st + bs_e)
                    bn = torch.from_numpy(xn[st:en]).to(dev) if xn is not None else None
                    bc = torch.from_numpy(xc[st:en]).to(dev) if xc is not None else None
                    embs.append(mdl.encode(bn, bc))
                return torch.cat(embs, dim=0)

            def _predict_with_ref(E_ref, Y_ref, xn, xc, bs_q=1024):
                n_q = len(xn) if xn is not None else len(xc)
                if n_q == 0:
                    return np.empty(0, dtype=np.float64) if kind == "regression" else np.empty((0, n_cls), dtype=np.float64)
                outs = []
                for st in range(0, n_q, bs_q):
                    en = min(n_q, st + bs_q)
                    bn = torch.from_numpy(xn[st:en]).to(dev) if xn is not None else None
                    bc = torch.from_numpy(xc[st:en]).to(dev) if xc is not None else None
                    eq = mdl.encode(bn, bc)
                    pr = _modern_nca_retrieve(eq, E_ref, Y_ref, mdl.log_temp)
                    if kind == "regression":
                        outs.append((pr.squeeze(-1) * y_sd + y_mu).cpu().numpy())
                    else:
                        outs.append(pr.cpu().numpy())
                return np.concatenate(outs, axis=0)

            pre_gpu = bool(use_gpu and (n_f * max(1, d_num + len(cat_cards)) <= 12_000_000))
            An_dev = torch.from_numpy(An_f).to(dev) if (pre_gpu and An_f is not None) else None
            Ac_dev = torch.from_numpy(Ac_f).to(dev) if (pre_gpu and Ac_f is not None) else None
            yf_cls_dev = (
                torch.from_numpy(np.clip(yf.astype(np.int64), 0, max(1, n_cls) - 1)).to(dev)
                if (pre_gpu and kind != "regression") else None
            )
            tr_idx_sorted = np.sort(tr_idx)
            for _ep in range(max_epochs):
                mdl.train()
                perm = tr_idx_sorted[torch.randperm(n_in_tr).numpy()]
                for st in range(0, n_in_tr, cur_bs):
                    b_idx = perm[st: st + cur_bs]
                    if len(b_idx) < 4:
                        continue
                    if n_in_tr <= cand_cap:
                        c_idx = tr_idx_sorted
                    else:
                        extra = tr_idx_sorted[rng.integers(0, n_in_tr, size=max(1, cand_cap - len(b_idx)))]
                        c_idx = np.unique(np.concatenate([b_idx, extra]))
                    self_cols = torch.from_numpy(np.searchsorted(c_idx, b_idx)).to(dev, dtype=torch.long)
                    self_rows = torch.arange(len(b_idx), dtype=torch.long, device=dev)

                    if pre_gpu:
                        c_idx_t = torch.from_numpy(c_idx).to(dev, dtype=torch.long)
                        bn_c = An_dev[c_idx_t] if An_dev is not None else None
                        bc_c = Ac_dev[c_idx_t] if Ac_dev is not None else None
                        y_c_t = Y_t_all[c_idx_t]
                    else:
                        bn_c = torch.from_numpy(An_f[c_idx]).to(dev) if An_f is not None else None
                        bc_c = torch.from_numpy(Ac_f[c_idx]).to(dev) if Ac_f is not None else None
                        y_c_t = Y_t_all[c_idx]
                    opt.zero_grad(set_to_none=True)
                    e_c = mdl.encode(bn_c, bc_c)
                    e_b = e_c[self_cols]
                    pred_b = _modern_nca_retrieve(
                        e_b, e_c, y_c_t, mdl.log_temp,
                        mask_self_indices=(self_rows, self_cols),
                    )
                    if kind == "regression":
                        b_idx_t = torch.from_numpy(b_idx).to(dev, dtype=torch.long) if pre_gpu else b_idx
                        loss = F.mse_loss(pred_b.squeeze(-1), Y_t_all[b_idx_t, 0])
                    else:
                        if yf_cls_dev is not None:
                            tgt_b = yf_cls_dev[torch.from_numpy(b_idx).to(dev, dtype=torch.long)]
                        else:
                            tgt_b = torch.from_numpy(np.clip(yf[b_idx].astype(np.int64), 0, n_cls - 1)).to(dev)
                        loss = -torch.log(pred_b[self_rows, tgt_b] + 1e-7).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                    opt.step()
                sched.step()

                if y_es_np is not None and len(y_es_np) > 0:
                    mdl.eval()
                    with torch.inference_mode():
                        E_ref = _encode_all(
                            An_f[ref_local] if An_f is not None else None,
                            Ac_f[ref_local] if Ac_f is not None else None,
                        )
                        vp = _predict_with_ref(E_ref, Y_t_all[ref_local], An_es, Ac_es)
                    vloss = _nn_val_loss(vp, y_es_np, kind, n_cls)
                    if np.isfinite(vloss) and vloss < best_loss - 1e-5:
                        best_loss = vloss
                        best_sd = {k: v.detach().clone() for k, v in mdl.state_dict().items()}
                        wait = 0
                    else:
                        wait += 1
                        if wait >= patience:
                            break

            if best_sd is not None:
                mdl.load_state_dict(best_sd)
            mdl.eval()
            with torch.inference_mode():
                # Use full fold training reference bank (<= 4,096 stratified) for final eval/test retrieval
                if n_f > 4_096:
                    full_ref = (
                        _cap_context(np.arange(n_f), yf, 4_096, kind=kind, seed=seed + 7)[0]
                        if kind != "regression"
                        else np.sort(np.random.default_rng(seed + 7).choice(n_f, size=4_096, replace=False))
                    )
                else:
                    full_ref = np.arange(n_f, dtype=np.int64)
                E_ref_f = _encode_all(
                    An_f[full_ref] if An_f is not None else None,
                    Ac_f[full_ref] if Ac_f is not None else None,
                )
                Y_ref_f = Y_t_all[full_ref]
                pv_out = _predict_with_ref(E_ref_f, Y_ref_f, An_v, Ac_v)
                pt_out = _predict_with_ref(E_ref_f, Y_ref_f, An_t, Ac_t)
                if artifact_out is not None:
                    sd_save = {k: (v.cpu().float().numpy() if v.is_floating_point() else v.cpu().numpy()) for k, v in mdl.state_dict().items()}
                    saved_art = {
                        "family": "modern_nca",
                        "sel_num_cols": sel_num_cols,
                        "keep_mask": keep_mask_n,
                        "med_dict": med_n_dict,
                        "qt": qt_fit,
                        "cat_maps": cat_maps_list,
                        "cat_cards": cat_cards,
                        "d_plr": d_plr,
                        "d_num": d_num,
                        "d_hidden": d_hidden,
                        "d_embed": d_embed,
                        "y_mu": float(y_mu),
                        "y_sd": float(y_sd),
                        "E_ref": E_ref_f.cpu().float().numpy(),
                        "Y_ref": Y_ref_f.cpu().float().numpy(),
                        "state_dict": sd_save,
                    }
            last_err = None
            break
        except Exception as exc:
            if not _is_oom_error(exc):
                raise
            last_err = exc
            cur_bs = max(32, cur_bs // 2)
            if attempt >= 1 or cur_bs == 32:
                use_gpu = False
                dev = torch.device("cpu")
        finally:
            best_sd = Y_t_all = An_dev = Ac_dev = yf_cls_dev = None
            if mdl is not None:
                del mdl
            release_cuda()
    if last_err is not None or pv_out is None or pt_out is None:
        raise last_err or RuntimeError("ModernNCA failed.")

    if artifact_out is not None and saved_art is not None:
        artifact_out.clear()
        artifact_out.update(saved_art)
    if kind == "regression":
        return safe_reg(pv_out), safe_reg(pt_out)
    return safe_probs(pv_out, n_cls), safe_probs(pt_out, n_cls)


def predict_serialized_model(
    artifact: dict[str, Any],
    X_q: pd.DataFrame,
    kind: str,
    n_cls: int,
    plan: RunPlan,
) -> np.ndarray:
    """Zero-refit millisecond forward inference from a serialized GBDT, CatBoost, TabM-PLE, RealMLP-PLR, xRFM, or ModernNCA artifact."""
    if len(X_q) == 0:
        return np.empty(0, dtype=np.float64) if kind == "regression" else np.empty((0, n_cls), dtype=np.float64)
    fam = str(artifact.get("family") or "")
    if fam in ("lgbm", "xgb"):
        cols = list(artifact["cols"])
        sub = pd.DataFrame({c: X_q[c] if c in X_q.columns else np.nan for c in cols}, index=X_q.index)
        (Xq_s,) = sanitize_tree_frames(sub)
        models = artifact["models"]
        log1p = bool(artifact.get("log1p", False))
        use_yj = bool(artifact.get("yeo_johnson", False)) and (artifact.get("yj_pt") is not None)
        duans = artifact.get("duan") or [1.0] * len(models)
        yj_res_qs = artifact.get("yj_res_qs") or []
        yj_bounds = artifact.get("yj_bounds") or (-10.0, 10.0)
        preds = []
        for idx_m, m in enumerate(models):
            if kind == "regression":
                p = np.asarray(m.predict(Xq_s), dtype=np.float64)
                if use_yj:
                    rq = yj_res_qs[idx_m] if idx_m < len(yj_res_qs) else np.zeros(21)
                    yj_aff = tuple(artifact.get("yj_affine") or (0.0, 1.0))
                    p = _inverse_yeo_johnson_smeared(p, artifact["yj_pt"], rq, yj_bounds, y_affine=yj_aff)
                elif log1p:
                    d_f = float(duans[idx_m]) if idx_m < len(duans) else 1.0
                    if artifact.get("smear_before_inverse", False):
                        p = _inverse_log1p_mean(p, d_f)
                    else:
                        p = np.maximum(0.0, np.expm1(np.clip(p, -20.0, 40.0)) * d_f)
                preds.append(safe_reg(p))
            else:
                preds.append(safe_probs(m.predict_proba(Xq_s), n_cls))
        return safe_reg(np.mean(preds, axis=0)) if kind == "regression" else safe_probs(np.mean(preds, axis=0), n_cls)

    if fam == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor, Pool

        cols = list(artifact["cols"])
        cats = list(artifact.get("cats") or [])
        cat_set = set(cats)
        sub = pd.DataFrame({c: X_q[c] if c in X_q.columns else np.nan for c in cols}, index=X_q.index)
        for c in cols:
            if c in cat_set:
                sub[c] = sub[c].astype("string").fillna("__MISS__").astype(str)
            else:
                sub[c] = pd.to_numeric(sub[c], errors="coerce").astype(np.float32)
        with tempfile.TemporaryDirectory(prefix="omni_cb_pred_") as td:
            mp = Path(td) / "model.cbm"
            mp.write_bytes(artifact["cbm_bytes"])
            m = CatBoostRegressor() if kind == "regression" else CatBoostClassifier()
            m.load_model(str(mp))
            pq = Pool(sub, cat_features=cats or None)
            if kind == "regression":
                return safe_reg(m.predict(pq))
            return safe_probs(m.predict_proba(pq), n_cls)

    if fam in ("tabm_ple", "realmlp_plr"):
        import torch
        from . import rtdl_num_embeddings, tabm

        An_q, Ac_q = _apply_nn_inputs(X_q, artifact, "qt" if fam == "tabm_ple" else "robust_sclip")
        use_gpu = False
        dev = torch.device("cpu")
        y_mu, y_sd = float(artifact["y_mu"]), float(artifact["y_sd"])
        preds = []
        n_ev = len(X_q)
        bins_np_list = artifact.get("bins_np_list")
        for bi, sd_np in enumerate(artifact["state_dicts"]):
            mdl = None
            try:
                if fam == "tabm_ple":
                    if bins_np_list is not None and bi < len(bins_np_list):
                        bins_np = bins_np_list[bi]
                    else:
                        bins_np = artifact.get("bins_np")
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        num_emb = (
                            rtdl_num_embeddings.PiecewiseLinearEmbeddings(
                                bins=[torch.from_numpy(b).to(dev) for b in bins_np],
                                d_embedding=int(artifact["d_emb"]), activation=False, version="B",
                            )
                            if (bins_np is not None and int(artifact["d_num"]) > 0)
                            else None
                        )
                    mdl = tabm.TabM.make(
                        n_num_features=int(artifact["d_num"]), cat_cardinalities=list(artifact["cat_cards"]),
                        d_out=int(artifact["d_out"]), k=int(artifact["k_ens"]),
                        n_blocks=int(artifact["n_blocks"]), d_block=int(artifact["d_block"]),
                        dropout=0.15, num_embeddings=num_emb,
                    ).to(dev)
                else:
                    mdl = _build_realmlp_net(
                        int(artifact["d_num"]), list(artifact["cat_cards"]), int(artifact["d_out"]),
                        int(artifact["d_hidden"]), int(artifact["n_layers"]), 0.20, int(artifact["d_plr"]),
                    ).to(dev)
                sd_t = {
                    k: (torch.from_numpy(v).float().to(dev) if np.issubdtype(v.dtype, np.floating) else torch.from_numpy(v).to(dev))
                    for k, v in sd_np.items()
                }
                mdl.load_state_dict(sd_t, strict=True)
                mdl.eval()
                outs = []
                with torch.inference_mode():
                    for st in range(0, n_ev, 2048):
                        en = min(n_ev, st + 2048)
                        bn = torch.from_numpy(An_q[st:en]).to(dev) if An_q is not None else None
                        bc = torch.from_numpy(Ac_q[st:en]).to(dev) if Ac_q is not None else None
                        o = mdl(bn, bc).float()
                        if fam == "tabm_ple":
                            if kind == "regression":
                                outs.append((o.squeeze(-1).mean(dim=-1) * y_sd + y_mu).cpu().numpy())
                            elif kind == "binary":
                                p1 = torch.sigmoid(o.squeeze(-1)).mean(dim=-1).cpu().numpy()
                                outs.append(np.column_stack([1.0 - p1, p1]))
                            else:
                                outs.append(torch.softmax(o, dim=-1).mean(dim=1).cpu().numpy())
                        else:
                            if kind == "regression":
                                outs.append((o.squeeze(-1) * y_sd + y_mu).cpu().numpy())
                            elif kind == "binary":
                                p1 = torch.sigmoid(o.squeeze(-1)).cpu().numpy()
                                outs.append(np.column_stack([1.0 - p1, p1]))
                            else:
                                outs.append(torch.softmax(o, dim=-1).cpu().numpy())
                preds.append(np.concatenate(outs, axis=0))
            finally:
                if mdl is not None:
                    del mdl
                if use_gpu:
                    release_cuda()
        return safe_reg(np.mean(preds, axis=0)) if kind == "regression" else safe_probs(np.mean(preds, axis=0), n_cls)

    if fam == "xrfm":
        import torch

        Aq = _apply_xrfm_matrix(X_q, artifact["prep_state"])
        use_gpu = False
        dev = torch.device("cpu")
        try:
            with torch.inference_mode():
                M_sqrt = torch.from_numpy(artifact["M_sqrt"]).to(dev)
                Z_an = torch.from_numpy(artifact["X_an"]).to(dev) @ M_sqrt
                alpha = torch.from_numpy(artifact["alpha"]).to(dev)
                b_L = max(1e-6, float(artifact["L_bw"]))
                outs = []
                for st in range(0, len(Aq), 2048):
                    zq = torch.from_numpy(Aq[st: st + 2048]).to(dev) @ M_sqrt
                    kq = torch.exp(-torch.cdist(zq, Z_an).clamp_min_(0.0) / b_L)
                    outs.append((kq @ alpha).detach().cpu().numpy())
                raw_q = np.concatenate(outs, axis=0).astype(np.float64)
        finally:
            if use_gpu:
                release_cuda()
        if kind == "regression":
            return safe_reg(raw_q[:, 0] * float(artifact["y_sd"]) + float(artifact["y_mu"]))
        cal_m = artifact.get("cal_model")
        if cal_m is not None:
            return safe_probs(cal_m.predict_proba(np.clip(raw_q, -10.0, 10.0)), n_cls)
        if kind == "binary":
            p1 = expit(np.clip(raw_q[:, 0] * 2.5, -20.0, 20.0))
            return safe_probs(np.column_stack([1.0 - p1, p1]), 2)
        from scipy.special import softmax as _sm
        return safe_probs(_sm(np.clip(raw_q * 2.5, -20.0, 20.0), axis=1), n_cls)

    if fam == "modern_nca":
        import torch

        An_q, Ac_q = _apply_nn_inputs(X_q, artifact, "qt")
        use_gpu = False
        dev = torch.device("cpu")
        mdl = None
        try:
            mdl = _build_modern_nca_net(
                int(artifact["d_num"]), list(artifact["cat_cards"]), int(artifact["d_plr"]),
                int(artifact["d_hidden"]), int(artifact["d_embed"]), 0.20,
            ).to(dev)
            sd_t = {
                k: (torch.from_numpy(v).float().to(dev) if np.issubdtype(v.dtype, np.floating) else torch.from_numpy(v).to(dev))
                for k, v in artifact["state_dict"].items()
            }
            mdl.load_state_dict(sd_t, strict=True)
            mdl.eval()
            E_ref = torch.from_numpy(artifact["E_ref"]).to(dev)
            Y_ref = torch.from_numpy(artifact["Y_ref"]).to(dev)
            y_mu, y_sd = float(artifact["y_mu"]), float(artifact["y_sd"])
            outs = []
            with torch.inference_mode():
                for st in range(0, len(X_q), 1024):
                    en = min(len(X_q), st + 1024)
                    bn = torch.from_numpy(An_q[st:en]).to(dev) if An_q is not None else None
                    bc = torch.from_numpy(Ac_q[st:en]).to(dev) if Ac_q is not None else None
                    eq = mdl.encode(bn, bc)
                    pr = _modern_nca_retrieve(eq, E_ref, Y_ref, mdl.log_temp)
                    if kind == "regression":
                        outs.append((pr.squeeze(-1) * y_sd + y_mu).cpu().numpy())
                    else:
                        outs.append(pr.cpu().numpy())
            out_a = np.concatenate(outs, axis=0)
            return safe_reg(out_a) if kind == "regression" else safe_probs(out_a, n_cls)
        finally:
            if mdl is not None:
                del mdl
            if use_gpu:
                release_cuda()

    raise ValueError(f"Unsupported serialized model family: {fam!r}")


def tune_gbdt_hyperparams(
    Xf: pd.DataFrame,
    yf: np.ndarray,
    X_tune: pd.DataFrame,
    y_tune: np.ndarray,
    kind: str,
    n_cls: int,
    plan: RunPlan,
    *,
    n_trials: int = 6,
    seed: int = 42,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Deterministic budgeted HPO for LightGBM & XGBoost on large tables (>50k) or explicit --hpo-trials."""
    if n_trials <= 0 or len(Xf) < 120 or len(X_tune) < 20:
        return None, None
    import lightgbm as lgb
    import xgboost as xgb
    from sklearn.metrics import log_loss, root_mean_squared_error

    Xf_s, X_tune_s = sanitize_tree_frames(Xf, X_tune)
    rng = np.random.default_rng(seed)

    def _err(p: np.ndarray) -> float:
        if kind == "regression":
            return float(root_mean_squared_error(y_tune, safe_reg(p)))
        return float(log_loss(y_tune.astype(int), np.clip(safe_probs(p, n_cls), 1e-9, 1.0), labels=list(range(n_cls))))

    # LightGBM budgeted search
    best_lgb_p, best_lgb_e = None, float("inf")
    for t in range(int(n_trials)):
        cand = dict(
            n_estimators=2200,
            learning_rate=float(rng.choice([0.015, 0.025, 0.04, 0.06])),
            num_leaves=int(rng.choice([15, 31, 63, 127, 191])),
            min_child_samples=min(max(5, len(Xf) // 4), int(rng.choice([10, 20, 40, 80, 150]))),
            subsample=float(rng.choice([0.70, 0.80, 0.90])),
            subsample_freq=1,
            colsample_bytree=float(rng.choice([0.45, 0.60, 0.75, 0.90])),
            reg_alpha=float(rng.choice([0.0, 0.2, 1.0, 5.0])),
            reg_lambda=float(rng.choice([0.5, 2.0, 8.0, 20.0])),
            random_state=seed + t, n_jobs=plan.cpu_threads, verbose=-1,
        )
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")
                if kind == "regression":
                    m = lgb.LGBMRegressor(objective="regression", **cand)
                    m.fit(Xf_s, yf, eval_X=X_tune_s, eval_y=y_tune, callbacks=[lgb.early_stopping(50, verbose=False)])
                    e = _err(m.predict(X_tune_s))
                elif kind == "binary":
                    m = lgb.LGBMClassifier(objective="binary", **cand)
                    m.fit(Xf_s, yf, eval_X=X_tune_s, eval_y=y_tune, callbacks=[lgb.early_stopping(50, verbose=False)])
                    e = _err(m.predict_proba(X_tune_s))
                else:
                    m = lgb.LGBMClassifier(objective="multiclass", num_class=n_cls, **cand)
                    m.fit(Xf_s, yf, eval_X=X_tune_s, eval_y=y_tune, callbacks=[lgb.early_stopping(50, verbose=False)])
                    e = _err(m.predict_proba(X_tune_s))
            if np.isfinite(e) and e < best_lgb_e:
                best_lgb_e = e
                best_lgb_p = {k: v for k, v in cand.items() if k not in ("random_state", "n_jobs", "verbose")}
        except Exception:
            continue

    # XGBoost budgeted search (with CUDA OOM -> CPU fallback)
    best_xgb_p, best_xgb_e = None, float("inf")
    # CPU hist is 2.6x-4.7x faster and equal/better accuracy on small/medium tables (zero CUDA DMatrix overhead)
    xgb_dev = "cuda" if (plan.device == "cuda" and (len(Xf_s) > 25_000 or Xf_s.shape[1] > 128)) else "cpu"
    for t in range(int(n_trials)):
        cand = dict(
            n_estimators=2200,
            learning_rate=float(rng.choice([0.015, 0.025, 0.04, 0.06])),
            max_depth=int(rng.choice([4, 5, 6, 8, 10])),
            min_child_weight=float(rng.choice([1.0, 3.0, 8.0, 20.0])),
            subsample=float(rng.choice([0.70, 0.80, 0.90])),
            colsample_bytree=float(rng.choice([0.45, 0.60, 0.75, 0.90])),
            reg_alpha=float(rng.choice([0.0, 0.2, 1.0, 5.0])),
            reg_lambda=float(rng.choice([1.0, 3.0, 10.0, 25.0])),
            tree_method="hist", device=xgb_dev,
            enable_categorical=True, max_cat_to_onehot=4,
            early_stopping_rounds=50, random_state=seed + 100 + t, n_jobs=plan.cpu_threads,
        )
        for dev_try in ([xgb_dev, "cpu"] if xgb_dev == "cuda" else ["cpu"]):
            cand["device"] = dev_try
            try:
                if kind == "regression":
                    m = xgb.XGBRegressor(eval_metric="rmse", **cand)
                    m.fit(Xf_s, yf, eval_set=[(X_tune_s, y_tune)], verbose=False)
                    e = _err(m.predict(X_tune_s))
                elif kind == "binary":
                    m = xgb.XGBClassifier(eval_metric="logloss", **cand)
                    m.fit(Xf_s, yf, eval_set=[(X_tune_s, y_tune)], verbose=False)
                    e = _err(m.predict_proba(X_tune_s))
                else:
                    m = xgb.XGBClassifier(objective="multi:softprob", num_class=n_cls, eval_metric="mlogloss", **cand)
                    m.fit(Xf_s, yf, eval_set=[(X_tune_s, y_tune)], verbose=False)
                    e = _err(m.predict_proba(X_tune_s))
                if np.isfinite(e) and e < best_xgb_e:
                    best_xgb_e = e
                    best_xgb_p = {
                        k: v for k, v in cand.items()
                        if k not in ("random_state", "n_jobs", "device", "tree_method", "enable_categorical", "max_cat_to_onehot", "early_stopping_rounds")
                    }
                break
            except Exception as exc:
                if dev_try == "cuda" and _is_oom_error(exc):
                    release_cuda()
                    xgb_dev = "cpu"
                    continue
                break
            finally:
                if dev_try == "cuda":
                    release_cuda()
    return best_lgb_p, best_xgb_p


def compute_treeshap_attributions(
    model_obj: Any,
    X_q: pd.DataFrame,
    orig_cols: list[str],
    kind: str,
    *,
    top_k: int = 3,
    trend_state: dict[str, Any] | None = None,
    X_raw_q: pd.DataFrame | None = None,
) -> tuple[list[tuple[str, float]], list[str]]:
    """Exact native LightGBM/XGBoost C++ TreeSHAP (+ exact additive linear trend SHAP when detrended)."""
    if len(X_q) == 0 or not orig_cols:
        return [], []
    sub = pd.DataFrame({c: X_q[c] if c in X_q.columns else np.nan for c in orig_cols}, index=X_q.index)
    (Xq_s,) = sanitize_tree_frames(sub)
    feat_names = list(orig_cols)
    n_f = len(feat_names)
    contrib = None
    try:
        # LightGBM sklearn wrapper
        if hasattr(model_obj, "predict") and "lightgbm" in type(model_obj).__module__:
            raw = np.asarray(model_obj.predict(Xq_s, pred_contrib=True), dtype=np.float64)
            if raw.ndim == 2 and raw.shape[1] == n_f + 1:
                contrib = raw[:, :n_f]
            elif raw.ndim == 2 and raw.shape[1] > n_f + 1 and raw.shape[1] % (n_f + 1) == 0:
                n_c = raw.shape[1] // (n_f + 1)
                c3 = raw.reshape(len(Xq_s), n_c, n_f + 1)[:, :, :n_f]
                contrib = np.mean(np.abs(c3), axis=1)
        # XGBoost sklearn wrapper
        elif hasattr(model_obj, "get_booster"):
            import xgboost as xgb
            dm = xgb.DMatrix(Xq_s, enable_categorical=True)
            raw = np.asarray(model_obj.get_booster().predict(dm, pred_contribs=True), dtype=np.float64)
            if raw.ndim == 2 and raw.shape[1] == n_f + 1:
                contrib = raw[:, :n_f]
            elif raw.ndim == 3 and raw.shape[2] == n_f + 1:
                contrib = np.mean(np.abs(raw[:, :, :n_f]), axis=1)
    except Exception:
        return [], []
    if contrib is None or contrib.shape != (len(Xq_s), n_f):
        return [], []
    contrib = np.array(contrib, dtype=np.float64, copy=True)

    # Exact additive linear SHAP for regression trend-detrending: SHAP(f_trend + f_tree) = SHAP(f_trend) + SHAP(f_tree)
    if kind == "regression" and trend_state is not None:
        try:
            src_df = X_raw_q if (X_raw_q is not None and len(X_raw_q) == len(X_q)) else X_q
            t_cols = list(trend_state["num_cols"])
            sub_t = pd.DataFrame({c: src_df[c] if c in src_df.columns else np.nan for c in t_cols}, index=src_df.index)
            nf_t = sub_t.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            A_t = nf_t.fillna(trend_state["med"]).fillna(0.0).to_numpy(dtype=np.float64)
            S_t = np.clip(trend_state["scaler"].transform(A_t), -25.0, 25.0)
            s_mu = np.asarray(trend_state.get("s_mean", np.zeros(S_t.shape[1])), dtype=np.float64)
            coef = np.asarray(trend_state["model"].coef_, dtype=np.float64).reshape(-1)
            lin_shap = (S_t - s_mu[None, :]) * coef[None, :]
            col_to_j = {c: j for j, c in enumerate(feat_names)}
            extra_names: list[str] = []
            extra_cols: list[np.ndarray] = []
            for k_t, tc in enumerate(t_cols):
                if tc in col_to_j:
                    contrib[:, col_to_j[tc]] += lin_shap[:, k_t]
                else:
                    extra_names.append(tc)
                    extra_cols.append(lin_shap[:, k_t])
            if extra_cols:
                contrib = np.column_stack([contrib, *extra_cols])
                feat_names.extend(extra_names)
                n_f = len(feat_names)
        except Exception:
            pass

    mean_abs = np.mean(np.abs(contrib), axis=0)
    tot = float(np.sum(mean_abs))
    if tot > 0:
        norm = mean_abs / tot
    else:
        norm = mean_abs
    glob = sorted(
        [(feat_names[j], round(float(norm[j]), 6)) for j in range(n_f)],
        key=lambda kv: -kv[1],
    )
    row_drivers: list[str] = []
    k = min(int(top_k), n_f)
    for i in range(len(Xq_s)):
        row = contrib[i]
        idx = np.argsort(-np.abs(row))[:k]
        parts = [f"{feat_names[j]}({row[j]:+.3f})" for j in idx if abs(row[j]) > 1e-6]
        row_drivers.append(", ".join(parts))
    return glob, row_drivers
