"""Omni-Neon V6 - Clean Universal Estimator (5-Fold OOF + Shared Schema + Caruana + Residual LGBM).

Zero dataset hardcoding. Uses ONLY general structural properties (task, n_tr, n_val,
min_class_count, minority_rate, non-negative target). Supports both:
  - Commercial-Safe edition (100% Apache-2.0 / MIT / BSD-3 / OpenMDW-1.1 compatible core)
  - Research edition (+ isolated TabPFN-3.5 & Causilo 1.5 cls/reg when weights are present)
"""
from __future__ import annotations

import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import models as M
from .blender import (
    BLEND_BAGS,
    STACK_MIN_N,
    Level2StackState,
    ResidualBoostState,
    apply_level2_stacker,
    apply_residual_booster,
    apply_temperature,
    apply_temperature_bias,
    caruana_weights,
    combine_preds,
    compute_conformal_calibration,
    crossfit_temperature,
    fit_level2_stacker,
    fit_optimal_binary_threshold,
    fit_residual_booster,
    fit_vector_calibration_gated,
    metric_error,
)
from .features import (
    UniversalSchemaCleaner,
    add_dense_text_features,
    apply_autofe_gated,
    apply_autofe_state,
    apply_gm_state,
    apply_numeric_freq_state,
    apply_text_state,
    build_gm_features,
    detect_free_text_cols,
    encode_numeric_freq,
    normalize_frame_columns,
)
from .hardware import describe_plan, make_run_plan, release_cuda
from .integrity import (
    check_finite_matrix,
    is_model_allowed,
    make_cv_splits,
    offline_guard,
    safe_probs,
    safe_reg,
)

TFM_AUTOFE_MIN_GAIN_PCT = 8.0

_TFM_MODELS = frozenset({
    "kumo_medium", "kumo_large", "tabiclv2", "nori_1_5",
    "tabsil15", "tabsil15_rare_bal", "tabpfn35", "tabpfn35_rare_bal",
    "causilo15", "causilo15_cls",
})

_GBDT_REFIT_MODELS = frozenset({
    "lightgbm", "lgbm_gm_xt", "lgbm_deep", "lgbm_gm_log1p", "lgbm_gm_yj", "lgbm_tuned",
    "xgboost", "xgb_gm_te", "xgb_gm_log1p", "xgb_tuned",
})

_MODEL_COST_WEIGHT: dict[str, float] = {
    "lightgbm": 1.0, "lgbm_gm_xt": 1.0, "lgbm_deep": 1.3, "lgbm_gm_log1p": 1.0, "lgbm_gm_yj": 1.0, "lgbm_tuned": 1.2,
    "xgboost": 1.2, "xgb_gm_te": 1.4, "xgb_gm_log1p": 1.2, "xgb_tuned": 1.3,
    "catboost": 2.2, "tabm_ple": 3.5, "realmlp_plr": 2.4, "xrfm": 1.5, "modern_nca": 2.0,
    "tabiclv2": 4.5, "tabsil15": 5.5, "tabsil15_rare_bal": 5.5,
    "nori_1_5": 5.5, "kumo_medium": 6.5, "kumo_large": 7.0,
    "tabpfn35": 7.5, "tabpfn35_rare_bal": 7.5,
    "causilo15": 9.0, "causilo15_cls": 9.0,
}


_MODEL_TWIN: dict[str, str] = {
    "lgbm_gm_xt": "lightgbm",
    "lgbm_deep": "lightgbm",
    "lgbm_gm_log1p": "lightgbm",
    "lgbm_gm_yj": "lightgbm",
    "lgbm_tuned": "lightgbm",
    "xgb_gm_te": "xgboost",
    "xgb_gm_log1p": "xgboost",
    "xgb_tuned": "xgboost",
    "tabsil15_rare_bal": "tabsil15",
    "tabpfn35_rare_bal": "tabpfn35",
}


def _fmt_eta(seconds: float) -> str:
    sec = max(1, int(round(seconds)))
    if sec < 60:
        return f"~{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"~{mins:02d}:{rem:02d}"
    hrs, mins = divmod(mins, 60)
    return f"~{hrs}h {mins:02d}m"


class _ProgressETA:
    """Plan-aware, family-separated, twin-linked ETA & progress tracker."""

    def __init__(
        self,
        roster: list[str],
        n_folds: int,
        n_tr: int,
        n_feat: int,
        device: str,
        has_refit: bool,
        *,
        n_te: int = 0,
        plan: Any = None,
        predict_only: bool = False,
    ):
        self.roster = list(roster)
        self.n_folds = int(n_folds)
        self.predict_only = bool(predict_only)
        self.prep_w = 1.5
        self.tail_w = 6.0 if has_refit else (0.5 if predict_only else 1.5)
        self.weights = {m: self._plan_weight(m, n_tr, n_te, plan, predict_only=predict_only) for m in roster}
        self.total_w = self.n_folds * (self.prep_w + sum(self.weights.values())) + self.tail_w
        self.tfm_fold_w = max(1.0, sum(self.weights[m] for m in roster if m in _TFM_MODELS))
        self.done_w = 0.0
        self.done_w_gbdt = 0.0
        self.done_sec_gbdt = 0.0
        self.done_w_tfm = 0.0
        self.done_sec_tfm = 0.0
        self.model_secs: dict[str, list[float]] = {}
        self.prep_secs: list[float] = []
        self.skipped: set[str] = set()
        self.model_done_counts: dict[str, int] = {m: 0 for m in roster}
        self.prep_done_count: int = 0
        # Separate cold-start sec-per-weight priors (_plan_weight already encodes TFM dataset/query scale)
        gbdt_sz = max(0.35, min(5.0, ((n_tr / 4000.0) ** 0.55) * max(1.0, (n_feat / 25.0) ** 0.25)))
        self.prior_gbdt = (1.5 if device == "cuda" else 2.2) * gbdt_sz
        self.prior_tfm = 4.2 if device == "cuda" else 10.0

    @staticmethod
    def _plan_weight(mk: str, n_tr: int, n_te: int, plan: Any, *, predict_only: bool = False) -> float:
        base = _MODEL_COST_WEIGHT.get(mk, 3.0)
        if plan is None:
            return base
        q_rows = max(128, int(n_te) if predict_only else (int(n_tr / 5.0) + max(0, int(n_te))))
        q_scale = max(0.5, q_rows / 2500.0)
        if mk in ("tabsil15", "tabsil15_rare_bal"):
            ctx_r = min(max(512, n_tr), int(getattr(plan, "tabsil_max_rows", 2000)))
            bags = int(getattr(plan, "tabsil_bags", 1)) if (n_tr > ctx_r or mk.endswith("_rare_bal")) else 1
            ch = max(64, int(getattr(plan, "tabsil_chunk", 128)))
            return max(3.5, 2.2 * bags * ((ctx_r / 1200.0) ** 1.35) * q_scale * (128.0 / ch) ** 0.55)
        if mk in ("tabpfn35", "tabpfn35_rare_bal"):
            ctx_r = min(max(512, n_tr), int(getattr(plan, "tabpfn_max_rows", 3000)))
            est = int(getattr(plan, "tabpfn_est", 4))
            ms = 1.0 if getattr(plan, "tabpfn_mem_saving", True) else 0.65
            is_cu = getattr(plan, "device", "cpu") == "cuda"
            if predict_only and is_cu and (n_tr > ctx_r or mk.endswith("_rare_bal")):
                bags = 3
            elif is_cu and n_tr > 2 * ctx_r:
                bags = 2
            else:
                bags = 1
            return max(4.0, 2.0 * bags * ms * (est / 4.0) * ((ctx_r / 2500.0) ** 1.30) * (q_scale ** 0.75))
        if mk == "kumo_medium":
            bags = int(getattr(plan, "kumo_bags", 4))
            seeds_f = 2.5 if (predict_only and getattr(plan, "device", "cpu") == "cuda") else 1.0
            return max(3.0, 1.8 * bags * seeds_f * (q_scale ** 0.60))
        if mk == "kumo_large":
            est = int(getattr(plan, "kumo_large_est", 4))
            return max(3.5, 1.6 * est * (q_scale ** 0.55))
        if mk == "tabiclv2":
            est = int(getattr(plan, "tabicl_est", 4))
            return max(2.5, 1.2 * est * (q_scale ** 0.55))
        if mk == "tabm_ple":
            is_cu = getattr(plan, "device", "cpu") == "cuda"
            bags_f = 3.0 if (predict_only and is_cu) else 1.0
            return max(3.0, (2.2 if is_cu else 4.5) * bags_f * ((max(500, n_tr) / 10000.0) ** 0.55))
        if mk == "realmlp_plr":
            is_cu = getattr(plan, "device", "cpu") == "cuda"
            bags_f = 3.0 if (predict_only and is_cu) else 1.0
            return max(2.0, (1.5 if is_cu else 3.2) * bags_f * ((max(500, n_tr) / 10000.0) ** 0.55))
        if mk == "catboost":
            return max(3.5, 2.2 * max(1.0, (n_tr / 6000.0) ** 0.55))
        return base

    def _rate_for(self, mk: str) -> float:
        is_tfm = mk in _TFM_MODELS
        if is_tfm:
            if self.done_w_tfm <= 0.0:
                return self.prior_tfm
            obs = self.done_sec_tfm / max(1e-6, self.done_w_tfm)
            obs_c = max(0.55 * self.prior_tfm, min(2.2 * self.prior_tfm, obs))
            blend = min(0.75, self.done_w_tfm / max(30.0, 0.65 * self.tfm_fold_w))
            return (1.0 - blend) * self.prior_tfm + blend * obs_c
        if self.done_w_gbdt <= 0.0:
            return self.prior_gbdt
        obs = self.done_sec_gbdt / max(1e-6, self.done_w_gbdt)
        blend = min(0.90, self.done_w_gbdt / 6.0)
        return (1.0 - blend) * self.prior_gbdt + blend * obs

    def _est_model_sec(self, mk: str) -> float:
        if mk in self.skipped:
            return 0.0
        if mk in self.model_secs and self.model_secs[mk]:
            return float(np.mean(self.model_secs[mk]))
        twin = _MODEL_TWIN.get(mk)
        if twin and twin in self.model_secs and self.model_secs[twin]:
            return float(np.mean(self.model_secs[twin]))
        return self.weights[mk] * self._rate_for(mk)

    def _est_prep_sec(self) -> float:
        if self.prep_secs:
            return float(np.mean(self.prep_secs))
        return self.prep_w * self.prior_gbdt

    def record_prep(self, sec: float) -> None:
        s = max(0.05, float(sec))
        self.prep_secs.append(s)
        self.prep_done_count += 1
        self.done_w += self.prep_w

    def record_model(self, mk: str, sec: float, *, skipped: bool = False) -> None:
        if skipped:
            self.skipped.add(mk)
        else:
            s = max(0.05, float(sec))
            self.model_secs.setdefault(mk, []).append(s)
            if mk in _TFM_MODELS:
                self.done_w_tfm += self.weights[mk]
                self.done_sec_tfm += s
            else:
                self.done_w_gbdt += self.weights[mk]
                self.done_sec_gbdt += s
        self.model_done_counts[mk] = self.model_done_counts.get(mk, 0) + 1
        self.done_w += self.weights[mk]

    def eta_seconds(self, fold_idx: int) -> float:
        rem = 0.0
        if fold_idx < self.n_folds:
            rem_preps = max(0, self.n_folds - self.prep_done_count)
            rem += rem_preps * self._est_prep_sec()
            for mk in self.roster:
                rem_runs = max(0, self.n_folds - self.model_done_counts.get(mk, 0))
                if rem_runs > 0:
                    rem += rem_runs * self._est_model_sec(mk)
        rem += self.tail_w * self._rate_for("lightgbm")
        return max(1.0, rem)

    def pct(self) -> int:
        if self.total_w <= 0:
            return 0
        return max(0, min(99, int(round(100.0 * self.done_w / self.total_w))))

    def banner(self, fold_idx: int, label: str) -> str:
        rem = self.eta_seconds(fold_idx)
        verb = "Predicting model" if self.predict_only else "Training model"
        return f"{verb} ({self.pct()}% · ETA {_fmt_eta(rem)} · {label})"


def _release_foundation_gpu() -> None:
    """Lazily offload any cached SDM foundation checkpoint without importing torch on CPU-only paths."""
    from .runtime import release_foundation_gpu

    release_foundation_gpu()


def _default_weights_dir() -> Path:
    return Path(__file__).resolve().parent / "weights"


def _resolve_weights(weights_dir: Path | None, *, edition: str = "commercial") -> dict[str, Path]:
    base = weights_dir or _default_weights_dir()
    out: dict[str, Path] = {}
    candidates: dict[str, list[Path]] = {
        "nori_1_5": [base / "simple" / "nori_1_5.pt"],
        "kumo_large_cls": [base / "simple" / "large_classification.pt"],
        "kumo_large_reg": [base / "simple" / "large_regression.pt"],
        "tabsil15": [base / "simple" / "tabsil15"],
    }
    if str(edition or "commercial").lower() in ("research", "research_max", "best"):
        candidates.update({
            "tabpfn35": [
                base / "research_only" / "tabpfn35" / "tabpfn-v3.5-20260909.safetensors",
                base / "tabpfn35" / "tabpfn-v3.5-20260909.safetensors",
            ],
            "causilo15": [
                base / "research_only" / "causilo",
                base / "causilo",
            ],
            "causilo15_cls": [
                base / "research_only" / "causilo_cls",
                base / "causilo_cls",
            ],
        })
    for k, paths in candidates.items():
        for p in paths:
            if p.exists():
                out[k] = p
                break
    return out


def _choose_n_folds(n_tr: int, y: np.ndarray, kind: str, n_classes: int, requested: int, mode: str) -> int:
    if mode == "fast" or requested <= 1:
        return 1
    cap = 5 if n_tr <= 60_000 else 3
    if kind in ("binary", "multiclass"):
        cnts = np.bincount(y.astype(int), minlength=max(2, n_classes))
        pos = cnts[cnts > 0]
        min_c = int(pos.min()) if len(pos) >= 2 else 0
        if min_c < 2:
            return 1
        return max(1, min(requested, min_c, cap))
    return max(1, min(requested, cap))


def _prep_fold(
    Xf_raw: pd.DataFrame,
    yf: np.ndarray,
    Xv_raw: pd.DataFrame,
    X_te: pd.DataFrame,
    kind: str,
    n_classes: int,
    *,
    enable_text_embeddings: bool,
    enable_autofe: bool,
    weights_dir: Path | None,
    cpu_threads: int,
    seed: int,
    device: str = "cpu",
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    prep_state_out: dict[str, Any] | None = None,
    clean_out: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    cln = UniversalSchemaCleaner(expand_dates=True, add_missing_indicators=True, drop_constant=True)
    Xf_c = cln.fit_transform(Xf_raw)
    Xv_c = cln.transform(Xv_raw)
    Xt_c = cln.transform(X_te)
    text_state: dict[str, Any] = {}
    if enable_text_embeddings:
        tcols = detect_free_text_cols(Xf_c)
        if tcols:
            te_dir = (weights_dir or _default_weights_dir()) / "simple" / "text_encoder" / "all-MiniLM-L6-v2"
            Xf_c, Xv_c, Xt_c = add_dense_text_features(
                Xf_c, Xv_c, Xt_c, tcols, y_fit=yf, kind=kind, n_classes=n_classes, model_dir=te_dir,
                device=device, max_len=256, seed=seed, groups=groups, time_order=time_order,
                text_state_out=text_state if prep_state_out is not None else None,
            )
    Xf_clean, Xv_clean, Xt_clean = Xf_c, Xv_c, Xt_c
    kept_af: list[str] = []
    autofe_state: dict[str, Any] = {}
    if enable_autofe:
        Xf_c, Xv_c, Xt_c, kept_af = apply_autofe_gated(
            Xf_c, yf, Xv_c, Xt_c, kind, n_classes,
            min_gain_pct=2.00, top_keep=10, n_jobs=cpu_threads, seed=seed,
            groups=groups, time_order=time_order,
            autofe_state_out=autofe_state,
        )
    af_gain_pct = float(autofe_state.get("gain_pct", 0.0)) if kept_af else 0.0
    use_af_for_tfm = bool(kept_af and np.isfinite(af_gain_pct) and af_gain_pct >= TFM_AUTOFE_MIN_GAIN_PCT)
    if clean_out is not None:
        clean_out.clear()
        clean_out.update({
            "Xf": Xf_clean,
            "Xv": Xv_clean,
            "Xt": Xt_clean,
            "af_gain_pct": af_gain_pct,
            "use_af_for_tfm": use_af_for_tfm,
        })
    if prep_state_out is not None:
        prep_state_out.clear()
        prep_state_out.update({
            "cleaner": cln,
            "text_state": text_state if text_state.get("col_states") else None,
            "autofe_state": autofe_state if autofe_state.get("keep_cands") else None,
        })
    return Xf_c, Xv_c, Xt_c, kept_af


def _apply_serialized_prep(
    X_q: pd.DataFrame,
    prep_state: dict[str, Any],
    *,
    weights_dir: Path | None = None,
    device: str = "cpu",
) -> pd.DataFrame:
    Xq_c = prep_state["cleaner"].transform(X_q)
    if prep_state.get("text_state"):
        te_dir = (weights_dir or _default_weights_dir()) / "simple" / "text_encoder" / "all-MiniLM-L6-v2"
        Xq_c = apply_text_state(Xq_c, prep_state["text_state"], model_dir=te_dir, device=device)
    if prep_state.get("autofe_state"):
        Xq_c = apply_autofe_state(Xq_c, prep_state["autofe_state"])
    return Xq_c


def _run_fold_schedule(roster, errors, plan, rows, columns, dispatch, run_one, cancelled, log):
    """Overlap CPU LightGBM with isolated CatBoost subprocess on compact tables (<=5k rows)."""
    cpu_models = {"lightgbm", "lgbm_gm_xt", "lgbm_deep", "lgbm_gm_log1p", "lgbm_gm_yj"}
    active = set(roster).difference(errors)
    if (plan.device != "cuda" or "catboost" not in active or not active.intersection(cpu_models)
            or rows > 5_000 or columns > 128 or plan.cpu_threads < 4
            or plan.ram_budget_mib < 1_024 or plan.vram_budget_mib < 2_048):
        for i, name in enumerate(roster):
            run_one(i, name)
        return

    if cancelled():
        raise RuntimeError("Cancelled by user.")
    # Preserve roster order for OOF arrays, blending and ties. The worker must
    # finish even on cancellation or an error before any other CUDA dispatch.
    cpu = [name for name in roster if name in cpu_models]
    rest = [name for name in roster if name not in cpu_models and name != "catboost"]
    with ThreadPoolExecutor(max_workers=1) as pool:
        log("Starting isolated CUDA CatBoost alongside CPU LightGBM")
        try:
            pending = pool.submit(dispatch, "catboost")
        except RuntimeError:
            pending = None  # No thread available. Fit synchronously after LightGBM.
        for i, name in enumerate(cpu):
            run_one(i, name)
        run_one(len(cpu), "catboost", pending)
    for i, name in enumerate(rest, start=len(cpu)+1):
        run_one(i, name)


def _dispatch_model(
    mk: str, Xf_c: pd.DataFrame, yf: np.ndarray, Xv_c: pd.DataFrame, Xt_c: pd.DataFrame,
    kind: str, n_classes: int, plan: Any, wmap: dict[str, Path], weights_dir: Path | None, seed: int,
    *, Xf_r: pd.DataFrame | None = None, Xv_r: pd.DataFrame | None = None, Xt_r: pd.DataFrame | None = None,
    Xf_gm: pd.DataFrame | None = None, Xv_gm: pd.DataFrame | None = None, Xt_gm: pd.DataFrame | None = None,
    Xf_tfm: pd.DataFrame | None = None, Xv_tfm: pd.DataFrame | None = None, Xt_tfm: pd.DataFrame | None = None,
    n_bags: int | None = None, kumo_seeds: int = 1,
    lgb_tuned_params: dict[str, Any] | None = None, xgb_tuned_params: dict[str, Any] | None = None,
    artifact_out: dict[str, Any] | None = None,
    groups: np.ndarray | None = None, time_order: np.ndarray | None = None,
    refit_full_fold: bool = True, fixed_n_estimators: int | None = None,
    best_iters_out: list[int] | None = None, duans_out: list[float] | None = None,
    fixed_duan: float | None = None, yj_res_out: list[np.ndarray] | None = None,
    fixed_yj_res: np.ndarray | None = None, tabpfn_group_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    tree_kw = dict(
        refit_full_fold=refit_full_fold, fixed_n_estimators=fixed_n_estimators,
        best_iters_out=best_iters_out, duans_out=duans_out, fixed_duan=fixed_duan,
    )
    if mk == "lightgbm":
        return M.fit_predict_lgbm(Xf_r, yf, Xv_r, Xt_r, kind, n_classes, plan, n_bags=n_bags, artifact_out=artifact_out, groups=groups, time_order=time_order, seed=seed, **tree_kw)
    if mk == "lgbm_gm_xt":
        return M.fit_predict_lgbm(Xf_gm, yf, Xv_gm, Xt_gm, kind, n_classes, plan, extra_trees=True, n_bags=n_bags, artifact_out=artifact_out, groups=groups, time_order=time_order, seed=seed, **tree_kw)
    if mk == "lgbm_deep":
        return M.fit_predict_lgbm(Xf_gm, yf, Xv_gm, Xt_gm, kind, n_classes, plan, deep=True, n_bags=n_bags, artifact_out=artifact_out, groups=groups, time_order=time_order, seed=seed, **tree_kw)
    if mk == "lgbm_gm_log1p":
        return M.fit_predict_lgbm(Xf_gm, yf, Xv_gm, Xt_gm, kind, n_classes, plan, log1p=True, n_bags=n_bags, artifact_out=artifact_out, groups=groups, time_order=time_order, seed=seed, **tree_kw)
    if mk == "lgbm_gm_yj":
        return M.fit_predict_lgbm(Xf_gm, yf, Xv_gm, Xt_gm, kind, n_classes, plan, yeo_johnson=True, n_bags=n_bags, artifact_out=artifact_out, groups=groups, time_order=time_order, yj_res_out=yj_res_out, fixed_yj_res=fixed_yj_res, seed=seed, **tree_kw)
    if mk == "lgbm_tuned" and lgb_tuned_params:
        return M.fit_predict_lgbm(Xf_gm, yf, Xv_gm, Xt_gm, kind, n_classes, plan, n_bags=n_bags, params_override=lgb_tuned_params, artifact_out=artifact_out, groups=groups, time_order=time_order, seed=seed, **tree_kw)
    if mk == "xgboost":
        return M.fit_predict_xgb(Xf_r, yf, Xv_r, Xt_r, kind, n_classes, plan, n_bags=n_bags, artifact_out=artifact_out, groups=groups, time_order=time_order, seed=seed, **tree_kw)
    if mk == "xgb_gm_te":
        return M.fit_predict_xgb(Xf_gm, yf, Xv_gm, Xt_gm, kind, n_classes, plan, deep=True, n_bags=n_bags, artifact_out=artifact_out, groups=groups, time_order=time_order, seed=seed, **tree_kw)
    if mk == "xgb_gm_log1p":
        return M.fit_predict_xgb(Xf_gm, yf, Xv_gm, Xt_gm, kind, n_classes, plan, log1p=True, n_bags=n_bags, artifact_out=artifact_out, groups=groups, time_order=time_order, seed=seed, **tree_kw)
    if mk == "xgb_tuned" and xgb_tuned_params:
        return M.fit_predict_xgb(Xf_gm, yf, Xv_gm, Xt_gm, kind, n_classes, plan, n_bags=n_bags, params_override=xgb_tuned_params, artifact_out=artifact_out, groups=groups, time_order=time_order, seed=seed, **tree_kw)
    if mk == "catboost":
        return M.fit_predict_catboost(Xf_c, yf, Xv_c, Xt_c, kind, n_classes, plan, artifact_out=artifact_out, groups=groups, time_order=time_order, seed=seed)
    if mk == "tabm_ple":
        return M.fit_predict_tabm_ple(Xf_c, yf, Xv_c, Xt_c, kind, n_classes, plan, n_bags=n_bags or 1, artifact_out=artifact_out, groups=groups, time_order=time_order, seed=seed)
    if mk == "realmlp_plr":
        return M.fit_predict_realmlp_plr(Xf_c, yf, Xv_c, Xt_c, kind, n_classes, plan, n_bags=n_bags or 1, artifact_out=artifact_out, groups=groups, time_order=time_order, seed=seed)
    if mk == "xrfm":
        return M.fit_predict_xrfm(Xf_c, yf, Xv_c, Xt_c, kind, n_classes, plan, artifact_out=artifact_out, groups=groups, time_order=time_order, seed=seed)
    if mk == "modern_nca":
        return M.fit_predict_modern_nca(Xf_c, yf, Xv_c, Xt_c, kind, n_classes, plan, artifact_out=artifact_out, groups=groups, time_order=time_order, seed=seed)
    X_tf = Xf_tfm if Xf_tfm is not None else Xf_c
    X_tv = Xv_tfm if Xv_tfm is not None else Xv_c
    X_tt = Xt_tfm if Xt_tfm is not None else Xt_c
    if mk == "kumo_medium":
        return M.fit_predict_kumo_medium(X_tf, yf, X_tv, X_tt, kind, n_classes, plan, weights_dir=weights_dir, n_seeds=kumo_seeds, seed=seed)
    if mk == "kumo_large":
        return M.fit_predict_kumo_large(X_tf, yf, X_tv, X_tt, kind, n_classes, plan, weights_dir=weights_dir, seed=seed)
    if mk == "tabiclv2":
        return M.fit_predict_tabiclv2(X_tf, yf, X_tv, X_tt, kind, n_classes, plan, weights_dir=weights_dir, seed=seed)
    if mk == "nori_1_5":
        return M.fit_predict_nori(X_tf, yf, X_tv, X_tt, kind, plan, wmap["nori_1_5"], seed=seed)
    if mk == "tabsil15":
        return M.fit_predict_tabsil15_multibag(X_tf, yf, X_tv, X_tt, kind, n_classes, plan, wmap["tabsil15"], rare_bal=False, seed=seed)
    if mk == "tabsil15_rare_bal":
        return M.fit_predict_tabsil15_multibag(X_tf, yf, X_tv, X_tt, kind, n_classes, plan, wmap["tabsil15"], rare_bal=True, seed=seed)
    if mk == "tabpfn35":
        return M.fit_predict_tabpfn35(X_tf, yf, X_tv, X_tt, kind, n_classes, plan, wmap["tabpfn35"], rare_bal=False, n_bags=n_bags, group_col=tabpfn_group_col, seed=seed)
    if mk == "tabpfn35_rare_bal":
        return M.fit_predict_tabpfn35(X_tf, yf, X_tv, X_tt, kind, n_classes, plan, wmap["tabpfn35"], rare_bal=True, n_bags=n_bags, group_col=tabpfn_group_col, seed=seed)
    if mk == "causilo15":
        return M.fit_predict_causilo15(X_tf, yf, X_tv, X_tt, kind, plan, wmap["causilo15"], seed=seed)
    if mk == "causilo15_cls":
        return M.fit_predict_causilo15_cls(X_tf, yf, X_tv, X_tt, kind, n_classes, plan, wmap["causilo15_cls"], seed=seed)
    return None


def _tune_fold(
    X: pd.DataFrame, y: np.ndarray, kind: str, n_classes: int, plan: Any,
    n_trials: int, seed: int, groups: np.ndarray | None, time_order: np.ndarray | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Tune only on this fold's training partition, including feature preparation."""
    split = M._make_internal_es_split(
        y, kind, n_classes, frac=0.15, groups=groups, time_order=time_order, seed=seed + 77,
    )
    if split is None:
        return None, None
    fit, val = split
    if len(fit) < 120 or len(val) < 20:
        return None, None
    cleaner = UniversalSchemaCleaner()
    xf = cleaner.fit_transform(X.iloc[fit].reset_index(drop=True))
    xv = cleaner.transform(X.iloc[val].reset_index(drop=True))
    xf, xv, _, _ = build_gm_features(
        xf, y[fit], xv, xv.iloc[:1], kind, n_classes, seed=seed,
        groups=groups[fit] if groups is not None else None,
        time_order=time_order[fit] if time_order is not None else None,
    )
    return M.tune_gbdt_hyperparams(xf, y[fit], xv, y[val], kind, n_classes, plan, n_trials=n_trials, seed=seed)


def _fit_trend_detrend(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    y_work: np.ndarray,
    seed: int,
    log: Callable[[str], None],
    *,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    min_rows: int = 90,
    compute_oof: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any] | None]:
    """OOF-gated Ridge linear-trend detrending for monotonic regression extrapolation (group/time-safe)."""
    if len(X_tr) < int(min_rows) or time_order is not None:
        return None, None, None
    try:
        import lightgbm as lgb
        from sklearn.linear_model import Ridge
        from sklearn.metrics import root_mean_squared_error
        from sklearn.preprocessing import RobustScaler

        num_cols = [c for c in X_tr.columns if pd.api.types.is_numeric_dtype(X_tr[c]) and not pd.api.types.is_bool_dtype(X_tr[c])]
        if not (1 <= len(num_cols) <= 128 and len(X_tr) >= max(int(min_rows), 5 * len(num_cols))):
            return None, None, None
        nf_df = X_tr[num_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        X_te_r = X_te.reset_index(drop=True)
        nt_sub = pd.DataFrame({c: X_te_r[c] if c in X_te_r.columns else np.nan for c in num_cols}, index=range(len(X_te_r)))
        nt_df = nt_sub.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        raw_f = nf_df.to_numpy(dtype=np.float64)
        rng = np.random.default_rng(int(seed))
        if len(raw_f) > 10_000:
            sub_idx = np.sort(rng.choice(len(raw_f), size=10_000, replace=False))
        else:
            sub_idx = np.arange(len(raw_f), dtype=np.int64)
        raw_s, y_s = raw_f[sub_idx], y_work[sub_idx]
        grp_s = groups[sub_idx] if (groups is not None and len(groups) == len(raw_f)) else None
        sp3, _ = make_cv_splits(len(sub_idx), y_s, "regression", 0, 3, groups=grp_s, seed=seed)
        ev3 = np.sort(np.unique(np.concatenate([va for _, va in sp3])))
        oof_b = np.zeros(len(sub_idx), dtype=np.float64)
        oof_r = np.zeros(len(sub_idx), dtype=np.float64)
        for ti, vi in sp3:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m_f = np.nanmedian(raw_s[ti], axis=0)
            m_f = np.where(np.isfinite(m_f), m_f, 0.0)
            A_ti = np.where(np.isfinite(raw_s[ti]), raw_s[ti], m_f)
            A_vi = np.where(np.isfinite(raw_s[vi]), raw_s[vi], m_f)
            sc_i = RobustScaler().fit(A_ti)
            S_ti = np.clip(sc_i.transform(A_ti), -25.0, 25.0)
            S_vi = np.clip(sc_i.transform(A_vi), -25.0, 25.0)
            mb = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1, n_jobs=2)
            mb.fit(A_ti, y_s[ti])
            oof_b[vi] = mb.predict(A_vi)
            lr = Ridge(alpha=1.0).fit(S_ti, y_s[ti])
            mr = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1, n_jobs=2)
            mr.fit(A_ti, y_s[ti] - lr.predict(S_ti))
            oof_r[vi] = lr.predict(S_vi) + mr.predict(A_vi)
        eb = float(root_mean_squared_error(y_s[ev3], oof_b[ev3]))
        er = float(root_mean_squared_error(y_s[ev3], oof_r[ev3]))
        if eb > 0 and (eb - er) / eb >= 0.015:
            med_t = nf_df.median()
            Af = nf_df.fillna(med_t).fillna(0.0).to_numpy(dtype=np.float64)
            At = nt_df.fillna(med_t).fillna(0.0).to_numpy(dtype=np.float64)
            if not (np.all(np.isfinite(Af)) and np.all(np.isfinite(At))):
                return None, None, None
            sc_idx = rng.choice(len(Af), size=20_000, replace=False) if len(Af) > 20_000 else np.arange(len(Af))
            sc_t = RobustScaler().fit(Af[sc_idx])
            Sf = np.clip(sc_t.transform(Af), -25.0, 25.0)
            St = np.clip(sc_t.transform(At), -25.0, 25.0)
            t_oof = np.full(len(Sf), float(np.mean(y_work)), dtype=np.float64)
            if compute_oof:
                sp5, _ = make_cv_splits(len(Sf), y_work, "regression", 0, 5, groups=groups, seed=seed)
                ev5 = np.sort(np.unique(np.concatenate([va for _, va in sp5])))
                if len(ev5) < len(Sf):
                    return None, None, None
                for ti_r, vi_r in sp5:
                    t_oof[vi_r] = Ridge(alpha=1.0).fit(Sf[ti_r], y_work[ti_r]).predict(Sf[vi_r])
            lr_full = Ridge(alpha=1.0).fit(Sf, y_work)
            t_te = lr_full.predict(St)
            log(f"Extrapolation trend-detrending active (inner CV {(eb - er) / eb * 100:+.1f}%)")
            t_state = {
                "num_cols": num_cols, "med": med_t, "scaler": sc_t, "model": lr_full,
                "s_mean": np.mean(Sf, axis=0).astype(np.float64),
            }
            return t_oof, t_te, t_state
    except Exception:
        pass
    return None, None, None


def _apply_trend_state(X: pd.DataFrame, t_state: dict[str, Any]) -> np.ndarray:
    if len(X) == 0:
        return np.empty(0, dtype=np.float64)
    num_cols = t_state["num_cols"]
    sub = pd.DataFrame({c: X[c] if c in X.columns else np.nan for c in num_cols}, index=X.index)
    nf = sub.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    A = nf.fillna(t_state["med"]).fillna(0.0).to_numpy(dtype=np.float64)
    S = np.clip(t_state["scaler"].transform(A), -25.0, 25.0)
    return np.asarray(t_state["model"].predict(S), dtype=np.float64)


def run_v6_oof_pipeline(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_te: pd.DataFrame,
    kind: str,
    n_classes: int,
    *,
    edition: str = "commercial",
    mode: str = "balanced",
    device: str = "auto",
    vram_profile: str = "auto",
    n_folds: int = 5,
    enable_residual: bool = True,
    enable_text_embeddings: bool = True,
    enable_autofe: bool = True,
    weights_dir: Path | None = None,
    seed: int = 42,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    tabpfn_group_col: str | None = None,
    hpo_trials: int | None = None,
    explain: bool = False,
    progress_cb: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    deploy_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run leak-free K-fold OOF V6 training + inference with group/time CV, serialization, conformal intervals & TreeSHAP."""
    t0 = time.perf_counter()
    log = progress_cb or (lambda _msg: None)
    cancelled = cancel_check or (lambda: False)

    X_tr = normalize_frame_columns(X_tr).reset_index(drop=True)
    X_te = normalize_frame_columns(X_te).reset_index(drop=True)
    empty_te = len(X_te) == 0
    X_te_work = X_tr.iloc[:1].reset_index(drop=True) if empty_te else X_te
    y_raw = np.asarray(y_tr, dtype=np.float64 if kind == "regression" else np.int64)
    grp_arr = np.asarray(groups).astype(str) if (groups is not None and len(groups) == len(X_tr)) else None
    if time_order is not None and len(time_order) == len(X_tr):
        tm_raw = np.asarray(time_order, dtype=np.float64)
        tm_arr = np.where(np.isfinite(tm_raw), tm_raw, -np.inf)
    else:
        tm_arr = None

    # High-offset target centering in float64 for numerical precision on regression
    y_shift = float(np.mean(y_raw)) if kind == "regression" else 0.0
    y_std = float(np.std(y_raw)) if kind == "regression" else 1.0
    if kind == "regression" and abs(y_shift) > 10.0 * max(1.0, y_std) and y_std > 0:
        y_work = y_raw - y_shift
        use_shift = True
    else:
        y_work = y_raw.copy()
        y_shift = 0.0
        use_shift = False

    with offline_guard():
        # Full-training residuals are reserved for refit/deployment. A trend learned
        # here must never be subtracted from labels used to train an OOF model.
        y_centered = y_work
        trend_add_oof, trend_add_te, trend_state = (
            _fit_trend_detrend(X_tr, X_te_work, y_work, seed, log, groups=grp_arr, time_order=tm_arr, compute_oof=False)
            if kind == "regression" else (None, None, None)
        )
        use_trend = trend_add_te is not None and trend_state is not None
        if use_trend:
            y_work = y_centered - _apply_trend_state(X_tr, trend_state)

        nonneg_reg = (kind == "regression") and bool(np.all(y_raw >= 0.0)) and (not use_shift) and (not use_trend)
        min_rate = float(np.min(np.bincount(y_work.astype(int), minlength=2)) / max(1, len(y_work))) if kind == "binary" else 1.0
        # Trigger rare_bal only for genuinely rare events (<8%); at 10-16% undersampling hurts context density & wastes GPU time
        is_rare_bin = (kind == "binary") and (min_rate < 0.08)

        plan = make_run_plan(len(X_tr), X_tr.shape[1], device=device, vram_profile=vram_profile)
        wmap = _resolve_weights(weights_dir, edition=edition)
        folds = _choose_n_folds(len(X_tr), y_work, kind, n_classes, n_folds, mode)
        splits, split_strategy = make_cv_splits(
            len(X_tr), y_work, kind, n_classes, folds, groups=grp_arr, time_order=tm_arr, seed=seed,
        )
        log(f"V6 plan: {describe_plan(plan)} | folds={len(splits)} ({split_strategy}) | edition={edition}")

        # Hyperparameters are selected independently inside each training fold.
        eff_hpo = int(hpo_trials) if hpo_trials is not None else (6 if (mode != "fast" and len(X_tr) >= 50_000) else 0)
        lgb_tuned_params = xgb_tuned_params = None
        fold_lgb_params: list[tuple[np.ndarray, dict[str, Any]]] = []
        fold_xgb_params: list[tuple[np.ndarray, dict[str, Any]]] = []
        hpo_folds = 0

        roster: list[str] = ["lightgbm", "lgbm_gm_xt", "xgboost", "xgb_gm_te", "catboost"]
        if len(X_tr) >= 4_000 and mode != "fast":
            roster.insert(2, "lgbm_deep")
        if eff_hpo > 0:
            roster.extend(["lgbm_tuned", "xgb_tuned"])
        if nonneg_reg:
            roster.extend(["xgb_gm_log1p", "lgbm_gm_log1p"])
        if kind == "regression" and mode != "fast" and len(X_tr) >= 120:
            y_skew = float(pd.Series(y_raw).skew())
            if np.isfinite(y_skew) and abs(y_skew) > 1.2:
                roster.append("lgbm_gm_yj")
        if mode != "fast":
            min_fold_tr = min((len(tr) for tr, _ in splits), default=len(X_tr))
            if len(X_tr) >= 250 and min_fold_tr >= 80:
                roster.extend(["tabm_ple", "realmlp_plr"])
            if min_fold_tr >= 60 and len(X_tr) <= 16_000 and (kind == "regression" or n_classes <= 20):
                roster.append("xrfm")
            if min_fold_tr >= 120 and len(X_tr) <= 25_000 and (kind == "regression" or n_classes <= 20):
                roster.append("modern_nca")
            hi_ws = plan.vram_budget_mib >= 12_000 and plan.ram_budget_mib >= 4_096
            roster.append("kumo_medium")
            kl_key = "kumo_large_reg" if kind == "regression" else "kumo_large_cls"
            kl_max_n = 45_000 if hi_ws else 20_000
            kl_max_d = 128 if hi_ws else 100
            if kl_key in wmap and len(X_tr) <= kl_max_n and X_tr.shape[1] <= kl_max_d:
                roster.append("kumo_large")
            roster.append("tabiclv2")
            if "tabsil15" in wmap:
                roster.append("tabsil15")
                if is_rare_bin:
                    roster.append("tabsil15_rare_bal")
            if kind == "regression" and len(X_tr) <= 60_000 and "nori_1_5" in wmap:
                roster.append("nori_1_5")
            if "tabpfn35" in wmap and is_model_allowed("tabpfn35", edition):
                roster.append("tabpfn35")
                if is_rare_bin:
                    roster.append("tabpfn35_rare_bal")
            if kind == "regression" and len(X_tr) <= 45_000 and "causilo15" in wmap and is_model_allowed("causilo15", edition):
                roster.append("causilo15")
            c_cls_max_n = 45_000 if hi_ws else 30_000
            if (
                kind in ("binary", "multiclass")
                and n_classes <= 10
                and len(X_tr) <= c_cls_max_n
                and not (len(X_tr) > 20_000 and X_tr.shape[1] > 150)
                and "causilo15_cls" in wmap
                and is_model_allowed("causilo15_cls", edition)
            ):
                roster.append("causilo15_cls")
        roster = [m for m in roster if is_model_allowed(m, edition)]

        n_tr = len(X_tr)
        eval_idx_arr = np.sort(np.unique(np.concatenate([va for _, va in splits])))
        full_oof_coverage = (len(eval_idx_arr) == n_tr)
        eval_idx: np.ndarray | None = None if full_oof_coverage else eval_idx_arr
        idx_to_pos = None if full_oof_coverage else {int(orig): pos for pos, orig in enumerate(eval_idx_arr.tolist())}
        n_eval = len(eval_idx_arr)
        y_eval = y_centered if full_oof_coverage else y_centered[eval_idx_arr]
        ev_grp = grp_arr if (grp_arr is None or full_oof_coverage) else grp_arr[eval_idx_arr]
        ev_tm = tm_arr if (tm_arr is None or full_oof_coverage) else tm_arr[eval_idx_arr]

        def _empty(n: int) -> np.ndarray:
            return np.full(n, np.nan, dtype=np.float64) if kind == "regression" else np.full((n, n_classes), np.nan, dtype=np.float64)

        oof_store: dict[str, np.ndarray] = {m: _empty(n_eval) for m in roster}
        te_store: dict[str, list[np.ndarray]] = {m: [] for m in roster}
        errors: dict[str, str] = {}
        eta = _ProgressETA(
            roster, len(splits), n_tr, X_tr.shape[1], plan.device,
            has_refit=(len(splits) >= 2 and n_tr <= plan.refit_max_rows and mode != "fast"),
            n_te=len(X_te_work), plan=plan,
        )

        any_autofe_kept = False
        any_tfm_autofe = False
        autofe_folds = []
        trend_folds = []
        tree_best_iters: dict[str, list[int]] = {}
        tree_duans: dict[str, list[float]] = {}
        tree_yj_res: dict[str, list[np.ndarray]] = {}
        in_fold_tree_refit = (mode == "fast") or (len(splits) < 2)
        any_text_found = bool(enable_text_embeddings and detect_free_text_cols(X_tr))
        f0_explainer: dict[str, Any] = {}
        f0_Xt_exp: pd.DataFrame | None = None
        f0_Xv_exp: pd.DataFrame | None = None
        f0_Xv_raw: pd.DataFrame | None = None
        f0_trend_state: dict[str, Any] | None = None
        non_tfm_roster = [mk for mk in roster if mk not in _TFM_MODELS]
        tfm_roster = [mk for mk in roster if mk in _TFM_MODELS]
        # On small/medium tables (<=1.5M cells), defer TFMs to a model-major pass so each 850MB-1.05GB
        # checkpoint loads onto GPU ONCE across all K folds instead of K times (0 extra VRAM, bitwise identical).
        model_major_tfms = bool(
            len(splits) >= 2 and tfm_roster and plan.device == "cuda"
            and (n_tr * max(1, X_tr.shape[1]) <= 1_500_000)
        )
        tfm_fold_cache: list[dict[str, Any]] = []
        for fi, (f_idx, v_idx) in enumerate(splits):
            if cancelled():
                raise RuntimeError("Cancelled by user.")
            log(eta.banner(fi, f"Fold {fi + 1}/{len(splits)} · preparing features"))
            t_prep = time.perf_counter()
            Xf_raw, yf = X_tr.iloc[f_idx].reset_index(drop=True), y_raw[f_idx]
            Xv_raw = X_tr.iloc[v_idx].reset_index(drop=True)
            f_grp = grp_arr[f_idx] if grp_arr is not None else None
            f_tm = tm_arr[f_idx] if tm_arr is not None else None

            trend_v = trend_t = None
            fold_trend: dict[str, Any] | None = None
            if kind == "regression":
                # Restore each model to the same scale before fitting any meta-model.
                local_shift = float(np.mean(yf)) if use_shift else 0.0
                yf = yf - local_shift
                trend_f, trend_v, fold_trend = _fit_trend_detrend(
                    Xf_raw, Xv_raw, yf, seed + fi, log, groups=f_grp, time_order=f_tm,
                )
                if fold_trend is not None:
                    yf = yf - trend_f
                    trend_t = _apply_trend_state(X_te_work, fold_trend)
                    trend_folds.append(fi + 1)
                    # Log1p learners are only defined for nonnegative targets.
                    for name in ("lgbm_gm_log1p", "xgb_gm_log1p"):
                        if name in roster:
                            errors[name] = "Disabled on signed regression residuals"
            if fi == 0:
                f0_trend_state = fold_trend
            if eff_hpo > 0:
                log(f"Fold {fi + 1}: tuning GBDTs on an internal holdout ({eff_hpo} trials per family)")
                try:
                    lgb_tuned_params, xgb_tuned_params = _tune_fold(
                        Xf_raw, yf, kind, n_classes, plan, eff_hpo, seed + fi, f_grp, f_tm,
                    )
                    hpo_folds += int(bool(lgb_tuned_params or xgb_tuned_params))
                except Exception as exc:
                    log(f"[SKIP] tuning in fold {fi + 1}: {exc}")
                    lgb_tuned_params = xgb_tuned_params = None

            fold_clean: dict[str, Any] = {}
            Xf_c, Xv_c, Xt_c, kept_af = _prep_fold(
                Xf_raw, yf, Xv_raw, X_te_work, kind, n_classes,
                enable_text_embeddings=enable_text_embeddings, enable_autofe=enable_autofe,
                weights_dir=weights_dir, cpu_threads=plan.cpu_threads, seed=seed + fi,
                device=plan.device, groups=f_grp, time_order=f_tm,
                clean_out=fold_clean,
            )
            use_af_tfm = bool(fold_clean.get("use_af_for_tfm", False))
            autofe_folds.append({
                "fold": fi + 1, "kept": len(kept_af), "tfm": use_af_tfm,
                "gain_pct": float(fold_clean["af_gain_pct"]),
            })
            if kept_af:
                any_autofe_kept = True
                if use_af_tfm:
                    any_tfm_autofe = True
                if fi == 0:
                    af_g = float(fold_clean.get("af_gain_pct", 0.0))
                    log(f"AutoFE kept {len(kept_af)} feature(s) (nested CV +{af_g:.2f}%, TFM={'autofe' if use_af_tfm else 'clean'}): {kept_af[:4]}")
            Xf_tfm = Xf_c if use_af_tfm else fold_clean["Xf"]
            Xv_tfm = Xv_c if use_af_tfm else fold_clean["Xv"]
            Xt_tfm = Xt_c if use_af_tfm else fold_clean["Xt"]

            Xf_gm, Xv_gm, Xt_gm, _ = build_gm_features(
                Xf_c, yf, Xv_c, Xt_c, kind, n_classes, seed=seed + fi, groups=f_grp, time_order=f_tm,
            )
            raw_cols = [c for c in Xf_c.columns if c in Xf_gm.columns]
            Xf_r, Xv_r, Xt_r = Xf_gm[raw_cols], Xv_gm[raw_cols], Xt_gm[raw_cols]
            if fi == 0:
                f0_Xt_exp = Xt_r
                f0_Xv_exp = Xv_r
                f0_Xv_raw = Xv_raw
            eta.record_prep(time.perf_counter() - t_prep)

            v_pos = v_idx if idx_to_pos is None else np.array([idx_to_pos[int(i)] for i in v_idx], dtype=np.int64)
            if lgb_tuned_params:
                fold_lgb_params.append((v_pos, dict(lgb_tuned_params)))
            if xgb_tuned_params:
                fold_xgb_params.append((v_pos, dict(xgb_tuned_params)))

            dispatch_elapsed: dict[str, float] = {}

            def dispatch(mk):
                t_d = time.perf_counter()
                cap_art = f0_explainer if (fi == 0 and mk == "lightgbm" and not f0_explainer) else None
                b_out = tree_best_iters.setdefault(mk, []) if (not in_fold_tree_refit and mk in _GBDT_REFIT_MODELS) else None
                d_out = tree_duans.setdefault(mk, []) if (not in_fold_tree_refit and mk in _GBDT_REFIT_MODELS) else None
                yj_out = tree_yj_res.setdefault(mk, []) if (not in_fold_tree_refit and mk == "lgbm_gm_yj") else None
                try:
                    return _dispatch_model(
                        mk, Xf_c, yf, Xv_c, Xt_c, kind, n_classes, plan, wmap, weights_dir, seed + fi,
                        Xf_r=Xf_r, Xv_r=Xv_r, Xt_r=Xt_r, Xf_gm=Xf_gm, Xv_gm=Xv_gm, Xt_gm=Xt_gm,
                        Xf_tfm=Xf_tfm, Xv_tfm=Xv_tfm, Xt_tfm=Xt_tfm,
                        lgb_tuned_params=lgb_tuned_params, xgb_tuned_params=xgb_tuned_params,
                        artifact_out=cap_art, groups=f_grp, time_order=f_tm,
                        refit_full_fold=in_fold_tree_refit, best_iters_out=b_out, duans_out=d_out, yj_res_out=yj_out,
                        tabpfn_group_col=tabpfn_group_col,
                    )
                finally:
                    dispatch_elapsed[mk] = time.perf_counter() - t_d

            def run_one(_mi, mk, pending=None):
                if cancelled():
                    raise RuntimeError("Cancelled by user.")
                if mk in errors:
                    eta.record_model(mk, 0.0, skipped=True)
                    return
                log(eta.banner(fi, f"Fold {fi + 1}/{len(splits)} · {mk}"))
                t_m = time.perf_counter()
                try:
                    res_m = pending.result() if pending is not None else dispatch(mk)
                    if res_m is None:
                        raise ValueError("No usable model or tuning result in this fold")
                    pv, pt = res_m
                    if kind == "regression":
                        pv = pv + (local_shift - y_shift)
                        pt = pt + (local_shift - y_shift)
                        if trend_v is not None:
                            pv, pt = pv + trend_v, pt + trend_t
                    if not (check_finite_matrix(pv) and check_finite_matrix(pt)):
                        raise ValueError("Non-finite predictions")
                    oof_store[mk][v_pos] = pv
                    te_store[mk].append(pt)
                    elapsed_m = dispatch_elapsed.get(mk, time.perf_counter() - t_m)
                    eta.record_model(mk, elapsed_m)
                except Exception as exc:
                    errors[mk] = f"{type(exc).__name__}: {exc}"
                    eta.record_model(mk, dispatch_elapsed.get(mk, time.perf_counter() - t_m), skipped=True)
                    log(f"[SKIP] {mk}: {errors[mk]}")
                finally:
                    # release_cuda() already runs gc.collect(); skip CUDA sync/GC stalls after lightweight CPU trees
                    if mk not in _GBDT_REFIT_MODELS and mk != "catboost":
                        release_cuda()

            fold_roster = non_tfm_roster if model_major_tfms else roster
            _run_fold_schedule(fold_roster, errors, plan, len(Xf_c), Xf_c.shape[1],
                               dispatch, run_one, cancelled, log)
            if model_major_tfms:
                tfm_fold_cache.append({
                    "fi": fi, "v_pos": v_pos, "yf": yf,
                    "Xf_c": Xf_c, "Xv_c": Xv_c, "Xt_c": Xt_c,
                    "Xf_tfm": Xf_tfm, "Xv_tfm": Xv_tfm, "Xt_tfm": Xt_tfm,
                    "local_shift": local_shift if kind == "regression" else 0.0,
                    "trend_v": trend_v, "trend_t": trend_t,
                })

        if model_major_tfms and tfm_fold_cache:
            try:
                for mk in tfm_roster:
                    for fc in tfm_fold_cache:
                        if cancelled():
                            raise RuntimeError("Cancelled by user.")
                        fi_t = int(fc["fi"])
                        if mk in errors:
                            eta.record_model(mk, 0.0, skipped=True)
                            continue
                        log(eta.banner(fi_t, f"Fold {fi_t + 1}/{len(splits)} · {mk}"))
                        t_m = time.perf_counter()
                        try:
                            res_m = _dispatch_model(
                                mk, fc["Xf_c"], fc["yf"], fc["Xv_c"], fc["Xt_c"],
                                kind, n_classes, plan, wmap, weights_dir, seed + fi_t,
                                Xf_tfm=fc["Xf_tfm"], Xv_tfm=fc["Xv_tfm"], Xt_tfm=fc["Xt_tfm"],
                                tabpfn_group_col=tabpfn_group_col,
                            )
                            if res_m is None:
                                raise ValueError("No usable model result in this fold")
                            pv, pt = res_m
                            if kind == "regression":
                                pv = pv + (fc["local_shift"] - y_shift)
                                pt = pt + (fc["local_shift"] - y_shift)
                                if fc["trend_v"] is not None:
                                    pv, pt = pv + fc["trend_v"], pt + fc["trend_t"]
                            if not (check_finite_matrix(pv) and check_finite_matrix(pt)):
                                raise ValueError("Non-finite predictions")
                            oof_store[mk][fc["v_pos"]] = pv
                            te_store[mk].append(pt)
                            eta.record_model(mk, time.perf_counter() - t_m)
                            release_cuda()
                        except Exception as exc:
                            errors[mk] = f"{type(exc).__name__}: {exc}"
                            eta.record_model(mk, time.perf_counter() - t_m, skipped=True)
                            log(f"[SKIP] {mk}: {errors[mk]}")
                            M.release_tfm_lease()
                            _release_foundation_gpu()
                    # Release this single foundation model before loading the next model family
                    M.release_tfm_lease()
                    _release_foundation_gpu()
                    release_cuda()
            finally:
                M.release_tfm_lease()
                _release_foundation_gpu()
                tfm_fold_cache.clear()
                release_cuda()
        else:
            M.release_tfm_lease()
            _release_foundation_gpu()

        # Select best-OOF-fold HPO params for full-row refit & deployment (instead of blindly taking last fold)
        if fold_lgb_params and "lgbm_tuned" in oof_store and check_finite_matrix(oof_store["lgbm_tuned"]):
            best_f_e = float("inf")
            for vp_f, prm_f in fold_lgb_params:
                fe = metric_error(kind, y_eval[vp_f], oof_store["lgbm_tuned"][vp_f])
                if np.isfinite(fe) and fe < best_f_e:
                    best_f_e, lgb_tuned_params = fe, prm_f
        if fold_xgb_params and "xgb_tuned" in oof_store and check_finite_matrix(oof_store["xgb_tuned"]):
            best_f_e = float("inf")
            for vp_f, prm_f in fold_xgb_params:
                fe = metric_error(kind, y_eval[vp_f], oof_store["xgb_tuned"][vp_f])
                if np.isfinite(fe) and fe < best_f_e:
                    best_f_e, xgb_tuned_params = fe, prm_f

        valid_models: list[str] = []
        pvs, pts = [], []
        for mk in roster:
            if mk in errors or len(te_store[mk]) != len(splits):
                continue
            ov = oof_store[mk]
            if not check_finite_matrix(ov):
                continue
            pt_avg = np.mean(te_store[mk], axis=0)
            pt_avg = safe_reg(pt_avg) if kind == "regression" else safe_probs(pt_avg, n_classes)
            valid_models.append(mk)
            pvs.append(ov)
            pts.append(pt_avg)

        if not valid_models:
            raise RuntimeError(f"All V6 models failed: {errors}")

        log(eta.banner(len(splits), "blending & calibrating"))
        if kind != "regression":
            if len(y_eval) >= 2:
                t_splits = splits if full_oof_coverage else make_cv_splits(
                    len(y_eval), y_eval, kind, n_classes, min(5, max(2, len(splits))),
                    groups=ev_grp, time_order=ev_tm, seed=seed + 19,
                )[0]
                t_pairs = [crossfit_temperature(p, y_eval, kind, t_splits) for p in pvs]
                temps = [tp[0] for tp in t_pairs]
                pvs_c = [tp[1] for tp in t_pairs]
            else:
                t_splits = []
                temps = [1.0] * len(pvs)
                pvs_c = list(pvs)
        else:
            t_splits = []
            temps = [1.0] * len(pvs)
            pvs_c = list(pvs)
        w = caruana_weights(pvs_c, y_eval, kind, n_iter=30, n_bags=BLEND_BAGS, seed=seed)
        b_oof = combine_preds(pvs_c, w, kind)

        # Post-Caruana full-row refit (50% 5-fold CV avg + 50% 100%-row refit):
        #   - Active TFMs when n_tr <= refit_max_rows
        #   - Active GBDTs ONLY when Caruana weight >= 0.05 (Z3 proof_1797860584_9d5d35: >=70% refit speedup, zero OOF bias!)
        pts_final = list(pts)
        refit_tfms: list[str] = []
        refit_trees: list[str] = []
        sel_tfms = (
            [(i, mk) for i, (mk, wi) in enumerate(zip(valid_models, w)) if wi > 0.0 and mk in _TFM_MODELS]
            if (len(splits) >= 2 and n_tr <= plan.refit_max_rows and mode != "fast")
            else []
        )
        sel_trees = (
            [
                (i, mk) for i, (mk, wi) in enumerate(zip(valid_models, w))
                if wi >= 0.05 and mk in _GBDT_REFIT_MODELS and tree_best_iters.get(mk)
                and not (mk.endswith("_log1p") and (use_trend or use_shift or bool(np.any(y_work < 0.0))))
            ]
            if (len(splits) >= 2 and not in_fold_tree_refit and mode != "fast" and n_tr <= 100_000)
            else []
        )
        # Full-row prep cache reused by Post-Caruana refit and deploy serialization (zero redundant work)
        cached_full_prep: dict[str, Any] | None = None
        if sel_tfms or sel_trees:
            refit_clean: dict[str, Any] = {}
            refit_prep_state: dict[str, Any] = {}
            refit_en_af = bool(any_autofe_kept if (sel_trees or deploy_out is not None) else any_tfm_autofe)
            Xf_full, dummy_v, Xt_full, _ = _prep_fold(
                X_tr, y_work, X_tr.iloc[:1].reset_index(drop=True), X_te_work, kind, n_classes,
                enable_text_embeddings=bool(any_text_found),
                enable_autofe=refit_en_af,
                weights_dir=weights_dir, cpu_threads=plan.cpu_threads, seed=seed + 999,
                device=plan.device, groups=grp_arr, time_order=tm_arr,
                prep_state_out=refit_prep_state if deploy_out is not None else None,
                clean_out=refit_clean,
            )
            if deploy_out is not None and refit_en_af == bool(any_autofe_kept):
                cached_full_prep = {
                    "Xf": Xf_full,
                    "Xf_clean": refit_clean.get("Xf", Xf_full),
                    "use_af_for_tfm": bool(any_tfm_autofe and refit_clean.get("use_af_for_tfm", False)),
                    "prep_state": refit_prep_state,
                    "gm_state": None, "Xf_gm": None, "Xv_gm": None,
                }
            if sel_tfms:
                use_rf_af_tfm = bool(any_tfm_autofe and refit_clean.get("use_af_for_tfm", False))
                Xf_rf_tfm = Xf_full if use_rf_af_tfm else refit_clean["Xf"]
                Xv_rf_tfm = dummy_v if use_rf_af_tfm else refit_clean["Xv"]
                Xt_rf_tfm = Xt_full if use_rf_af_tfm else refit_clean["Xt"]
                for idx_m, mk in sel_tfms:
                    log(eta.banner(len(splits), f"final refit · {mk}"))
                    try:
                        res_f = _dispatch_model(
                            mk, Xf_full, y_work, dummy_v, Xt_full, kind, n_classes, plan, wmap, weights_dir, seed + 999,
                            Xf_tfm=Xf_rf_tfm, Xv_tfm=Xv_rf_tfm, Xt_tfm=Xt_rf_tfm,
                            tabpfn_group_col=tabpfn_group_col,
                        )
                        if res_f is not None and check_finite_matrix(res_f[1]):
                            refit_prediction = res_f[1] + trend_add_te if use_trend else res_f[1]
                            pts_final[idx_m] = combine_preds(
                                [pts[idx_m], refit_prediction], np.array([0.5, 0.5], dtype=np.float64), kind,
                            )
                            refit_tfms.append(mk)
                    except Exception as exc:
                        log(f"[SKIP] full-row refit {mk}: {exc}")
                    finally:
                        M.release_tfm_lease()
                        _release_foundation_gpu()
                        release_cuda()
                if refit_tfms:
                    log(f"Full-row TFM refit (50/50 with {len(splits)}-fold avg, {n_tr} rows): {refit_tfms}")
            if sel_trees:
                try:
                    refit_gm_state: dict[str, Any] = {}
                    Xf_fgm, Xv_fgm, Xt_fgm, _ = build_gm_features(
                        Xf_full, y_work, dummy_v, Xt_full, kind, n_classes,
                        seed=seed + 999, groups=grp_arr, time_order=tm_arr,
                        gm_state_out=refit_gm_state if cached_full_prep is not None else None,
                    )
                    if cached_full_prep is not None:
                        cached_full_prep["gm_state"] = refit_gm_state
                        cached_full_prep["Xf_gm"] = Xf_fgm
                        cached_full_prep["Xv_gm"] = Xv_fgm
                    raw_fcols = [c for c in Xf_full.columns if c in Xf_fgm.columns]
                    Xf_fr, Xv_fr, Xt_fr = Xf_fgm[raw_fcols], Xv_fgm[raw_fcols], Xt_fgm[raw_fcols]
                    for idx_m, mk in sel_trees:
                        log(eta.banner(len(splits), f"final refit · {mk}"))
                        try:
                            # Tuned arms may vary learning_rate across folds -> use internal ES + full-fold refit
                            if mk.endswith("_tuned"):
                                n_est_f = None
                                refit_in = True
                            else:
                                n_est_f = max(30, min(3000, int(round(float(np.median(tree_best_iters[mk])) * 1.12))))
                                refit_in = False
                            f_duan = float(np.median(tree_duans[mk])) if tree_duans.get(mk) else None
                            f_yj_r = np.median(np.vstack(tree_yj_res[mk]), axis=0) if tree_yj_res.get(mk) else None
                            t_bags = 2 if n_tr <= 20_000 else 1
                            res_ft = _dispatch_model(
                                mk, Xf_full, y_work, dummy_v, Xt_full, kind, n_classes, plan, wmap, weights_dir, seed + 999,
                                Xf_r=Xf_fr, Xv_r=Xv_fr, Xt_r=Xt_fr, Xf_gm=Xf_fgm, Xv_gm=Xv_fgm, Xt_gm=Xt_fgm,
                                n_bags=t_bags, lgb_tuned_params=lgb_tuned_params, xgb_tuned_params=xgb_tuned_params,
                                groups=grp_arr, time_order=tm_arr,
                                refit_full_fold=refit_in, fixed_n_estimators=n_est_f, fixed_duan=f_duan, fixed_yj_res=f_yj_r,
                            )
                            if res_ft is not None and check_finite_matrix(res_ft[1]):
                                refit_pred_t = res_ft[1] + trend_add_te if use_trend else res_ft[1]
                                pts_final[idx_m] = combine_preds(
                                    [pts[idx_m], refit_pred_t], np.array([0.5, 0.5], dtype=np.float64), kind,
                                )
                                refit_trees.append(mk)
                        except Exception as exc:
                            log(f"[SKIP] full-row tree refit {mk}: {exc}")
                        finally:
                            release_cuda()
                    if refit_trees:
                        log(f"Post-Caruana full-row tree refit (w>=0.05, 50/50 avg, {n_tr} rows): {refit_trees}")
                except Exception as exc:
                    log(f"[SKIP] full-row tree refit prep: {exc}")

        pts_c = [apply_temperature(p, t, kind) for p, t in zip(pts_final, temps)]
        b_te = combine_preds(pts_c, w, kind)

        # Post-blend L2-regularized Temperature + Prior-Bias / OOF-gated Multiclass Vector Scaling
        # b_oof receives strictly cross-fitted calibration (zero downstream leak); b_te receives full-fit calibration
        t_ens = 1.0
        b_ens: np.ndarray | None = None
        vec_ens: np.ndarray | None = None
        if kind != "regression":
            eff_l2_ens = max(0.005, 5.0 / max(1, len(y_eval)))
            oof_cal_box: dict[str, np.ndarray] = {}
            t_ens, b_ens, vec_ens = fit_vector_calibration_gated(
                b_oof, y_eval, kind, t_splits, l2_logt=eff_l2_ens, oof_cal_out=oof_cal_box,
            )
            if vec_ens is not None:
                log(f"Post-blend multiclass Vector Scaling active (OOF-gated, {len(vec_ens)} classes)")
            b_oof = oof_cal_box.get("oof", b_oof)
            b_te = apply_temperature_bias(b_te, t_ens, b_ens, kind, vec_scale=vec_ens)

        # Strictly OOF-gated scale-invariant Caruana + RidgeCV regression meta-stacker (full K-fold OOF only)
        used_ridge_stack = False
        ridge_state: dict[str, Any] | None = None
        if kind == "regression" and len(splits) >= 2 and len(y_eval) >= 300 and len(pvs_c) >= 2:
            try:
                from sklearn.linear_model import RidgeCV
                from sklearn.metrics import root_mean_squared_error

                # Include all Caruana-selected models + up to top-5 lowest OOF RMSE models (excludes divergent arms)
                ranked_reg = sorted(
                    [(metric_error("regression", y_eval, pv), i) for i, pv in enumerate(pvs_c)],
                    key=lambda t: t[0] if np.isfinite(t[0]) else 1e30,
                )
                r_set = {i for i, wi in enumerate(w) if wi > 0.0} | {i for _, i in ranked_reg[:5]}
                r_idx = sorted(r_set)
                if len(r_idx) >= 2:
                    r_keys = [valid_models[i] for i in r_idx]
                    Z_raw = np.column_stack([np.asarray(pvs_c[i], dtype=np.float64).reshape(-1) for i in r_idx])
                    Zt_raw = np.column_stack([np.asarray(pts_c[i], dtype=np.float64).reshape(-1) for i in r_idx])
                    if np.all(np.isfinite(Z_raw)) and np.all(np.isfinite(Zt_raw)):
                        r_splits, _ = make_cv_splits(
                            len(y_eval), y_eval, "regression", 0, min(5, len(splits)),
                            groups=ev_grp, time_order=ev_tm, seed=seed + 33,
                        )
                        pr_oof = np.full(len(y_eval), np.nan, dtype=np.float64)
                        for ti_r, vi_r in r_splits:
                            mu_f = float(np.mean(y_eval[ti_r]))
                            sd_f = float(max(1e-9, np.std(y_eval[ti_r])))
                            rc_f = RidgeCV(alphas=np.logspace(-1, 4, 13), fit_intercept=True).fit(
                                (Z_raw[ti_r] - mu_f) / sd_f, (y_eval[ti_r] - mu_f) / sd_f,
                            )
                            pr_oof[vi_r] = rc_f.predict((Z_raw[vi_r] - mu_f) / sd_f) * sd_f + mu_f
                        ev_r = np.where(np.isfinite(pr_oof))[0]
                        if len(ev_r) >= max(100, len(y_eval) // 2):
                            base_r_err = float(root_mean_squared_error(y_eval[ev_r], b_oof[ev_r]))
                            best_a_r, best_r_err = 0.0, base_r_err
                            for a_r in (0.15, 0.30, 0.50):
                                cand_r = (1.0 - a_r) * b_oof[ev_r] + a_r * pr_oof[ev_r]
                                e_r = float(root_mean_squared_error(y_eval[ev_r], cand_r))
                                if np.isfinite(e_r) and e_r < best_r_err:
                                    best_r_err, best_a_r = e_r, a_r
                            gain_r = 100.0 * (base_r_err - best_r_err) / max(1e-12, base_r_err)
                            if best_a_r > 0.0 and gain_r >= 0.15:
                                mu_y = float(np.mean(y_eval))
                                sd_y = float(max(1e-9, np.std(y_eval)))
                                rc = RidgeCV(alphas=np.logspace(-1, 4, 13), fit_intercept=True).fit(
                                    (Z_raw - mu_y) / sd_y, (np.asarray(y_eval, dtype=np.float64) - mu_y) / sd_y,
                                )
                                pr_te = rc.predict((Zt_raw - mu_y) / sd_y) * sd_y + mu_y
                                if check_finite_matrix(pr_te):
                                    b_oof = b_oof.copy()
                                    ok_o = np.isfinite(pr_oof[ev_r]) & (np.abs(pr_oof[ev_r] - b_oof[ev_r]) <= 10.0 * sd_y)
                                    b_oof[ev_r] = np.where(ok_o, (1.0 - best_a_r) * b_oof[ev_r] + best_a_r * pr_oof[ev_r], b_oof[ev_r])
                                    ok_t = np.isfinite(pr_te) & (np.abs(pr_te - b_te) <= 10.0 * sd_y)
                                    b_te = np.where(ok_t, (1.0 - best_a_r) * b_te + best_a_r * pr_te, b_te)
                                    used_ridge_stack = True
                                    ridge_state = {
                                        "model": rc, "mu_y": mu_y, "sd_y": sd_y,
                                        "alpha_mix": float(best_a_r), "used_keys": r_keys,
                                    }
                                    log(
                                        f"Regression RidgeCV stacker active (alpha={best_a_r:.2f}, "
                                        f"OOF RMSE gain +{gain_r:.2f}%, {len(r_keys)} models)"
                                    )
            except Exception:
                pass

        # Optional Stage-2: Universal OOF-Gated Level-2 Multi-Layer Stacker (group/time-safe, n >= 1500)
        l2_state = Level2StackState()
        l2_cleaner: UniversalSchemaCleaner | None = None
        l2_enc_maps: dict[str, Any] | None = None
        res_state = ResidualBoostState()
        res_cleaner: UniversalSchemaCleaner | None = None
        res_enc_maps: dict[str, Any] | None = None
        if enable_residual and len(y_eval) >= STACK_MIN_N:
            try:
                cln_all = UniversalSchemaCleaner(expand_dates=True, add_missing_indicators=True, drop_constant=True)
                X_ev_raw = X_tr.iloc[eval_idx].reset_index(drop=True) if eval_idx is not None else X_tr
                X_ev_c = cln_all.fit_transform(X_ev_raw)
                X_te_c = cln_all.transform(X_te_work)
                ev_maps: dict[str, tuple[dict[str, float], dict[str, float] | None]] = {}
                X_ev_n, _, X_te_n, _ = encode_numeric_freq(X_ev_c, X_ev_c.iloc[:1], X_te_c, add_freq=True, enc_maps_out=ev_maps)

                if len(splits) >= 2 and len(valid_models) >= 3:
                    sel_w = [valid_models[i] for i in np.argsort(-w, kind="stable") if w[i] > 0.0]
                    fast_ru = [
                        (metric_error(kind, y_eval, pv), mk)
                        for mk, pv, wi in zip(valid_models, pvs_c, w)
                        if wi <= 0.0 and mk not in _TFM_MODELS
                    ]
                    fast_ru.sort(key=lambda t: t[0] if np.isfinite(t[0]) else 1e30)
                    l2_keys = list(sel_w) + [mk for _, mk in fast_ru[:2] if mk not in sel_w]
                    if len(l2_keys) < 3:
                        for mk in valid_models:
                            if mk not in l2_keys:
                                l2_keys.append(mk)
                            if len(l2_keys) >= 3:
                                break
                    oof_map = {mk: pv for mk, pv in zip(valid_models, pvs_c)}
                    te_map = {mk: pt for mk, pt in zip(valid_models, pts_c)}
                    l2_state, b_oof_l2 = fit_level2_stacker(
                        oof_map, l2_keys, X_ev_n, y_eval, b_oof, kind, n_classes,
                        min_gain_pct=0.15, seed=seed, n_jobs=plan.cpu_threads,
                        groups=ev_grp, time_order=ev_tm,
                    )
                    if l2_state.alpha > 0.0:
                        l2_cleaner = cln_all
                        l2_enc_maps = ev_maps
                        b_oof = b_oof_l2
                        b_te = apply_level2_stacker(l2_state, te_map, X_te_n, b_te, kind)
                        log(
                            f"Level-2 Stacker active ({'+'.join(l2_state.active_learners)}): "
                            f"alpha={l2_state.alpha:.2f} (OOF gain +{l2_state.oof_gain_pct:.2f}%)"
                        )
                elif kind in ("binary", "regression"):
                    res_state = fit_residual_booster(
                        X_ev_n, y_eval, b_oof, kind, min_gain_pct=0.20, seed=seed, n_jobs=plan.cpu_threads,
                        groups=ev_grp, time_order=ev_tm,
                    )
                    if res_state.alpha > 0.0:
                        res_cleaner = cln_all
                        res_enc_maps = ev_maps
                        if res_state.oof_pred is not None:
                            b_oof = res_state.oof_pred
                        b_te = apply_residual_booster(res_state, X_te_n, b_te, kind)
                        log(f"Residual LGBM active: alpha={res_state.alpha:.2f} (OOF gain +{res_state.oof_gain_pct:.2f}%)")
            except Exception:
                l2_state = Level2StackState()
                l2_cleaner = None
                l2_enc_maps = None
                res_state = ResidualBoostState()
                res_cleaner = None
                res_enc_maps = None

    if use_shift:
        b_oof = b_oof + y_shift
        b_te = b_te + y_shift
    if empty_te:
        b_te = b_te[:0]

    # Conformal uncertainty calibration (0s extra cost, finite-sample coverage guarantee)
    ev_true = y_raw[eval_idx] if eval_idx is not None else y_raw
    conformal = compute_conformal_calibration(ev_true, b_oof, kind, n_classes)

    # Global & optional per-row native C++ TreeSHAP attributions (matched to exact fold-0 trend state)
    feat_importances: list[tuple[str, float]] = []
    row_explanations: list[str] = []
    if f0_explainer.get("models"):
        try:
            exp_cols = list(f0_explainer["cols"])
            exp_mdl = f0_explainer["models"][0]
            if explain and (not empty_te) and f0_Xt_exp is not None and len(f0_Xt_exp) > 0:
                feat_importances, row_explanations = M.compute_treeshap_attributions(
                    exp_mdl, f0_Xt_exp, exp_cols, kind,
                    top_k=3, trend_state=f0_trend_state, X_raw_q=X_te,
                )
            if (not feat_importances or len(X_te) < 32) and f0_Xv_exp is not None and len(f0_Xv_exp) > 0:
                cap_ev = min(len(f0_Xv_exp), 2_048)
                glob_v, _ = M.compute_treeshap_attributions(
                    exp_mdl, f0_Xv_exp.iloc[:cap_ev], exp_cols, kind,
                    top_k=3, trend_state=f0_trend_state,
                    X_raw_q=(f0_Xv_raw.iloc[:cap_ev] if f0_Xv_raw is not None else None),
                )
                if glob_v:
                    feat_importances = glob_v
        except Exception:
            pass

    # Pure-noise / zero-signal detector
    zero_signal = False
    oof_ens_err: float | None = None
    try:
        if kind == "regression":
            dummy_e = float(np.std(ev_true))
        elif kind == "binary":
            dummy_e = 0.5
        else:
            cnts = np.bincount(ev_true.astype(int), minlength=n_classes)
            pr = np.maximum(1e-9, cnts / max(1, len(ev_true)))
            dummy_e = float(-np.sum(pr * np.log(pr)))
        cur_e = metric_error(kind, ev_true, b_oof)
        if np.isfinite(cur_e):
            oof_ens_err = round(float(cur_e), 6)
        if dummy_e > 0 and np.isfinite(cur_e) and (dummy_e - cur_e) / dummy_e < 0.005:
            zero_signal = True
            log("Warning: Features appear to carry near-zero predictive signal (beats dummy prior by <0.5%). Check for random/noisy data.")
    except Exception:
        pass

    oof_err_map: dict[str, float | None] = {}
    for k, p in zip(valid_models, pvs_c):
        e = metric_error(kind, y_eval, p)
        oof_err_map[k] = round(e, 6) if np.isfinite(e) else None

    opt_thresh = fit_optimal_binary_threshold(y_eval, b_oof) if kind == "binary" else 0.50

    meta = {
        "edition": edition,
        "folds": len(splits),
        "split_strategy": split_strategy,
        "eval_idx": eval_idx.tolist() if eval_idx is not None else None,
        "plan": describe_plan(plan),
        "models_ok": valid_models,
        "models_skipped": errors,
        "weights": {k: round(float(wi), 4) for k, wi in zip(valid_models, w) if wi > 0},
        "temps": {k: round(float(ti), 3) for k, ti in zip(valid_models, temps)},
        "ensemble_temp": round(float(t_ens), 3),
        "ensemble_bias": [round(float(x), 4) for x in b_ens.tolist()] if b_ens is not None else None,
        "ensemble_vec_scale": [round(float(x), 4) for x in vec_ens.tolist()] if vec_ens is not None else None,
        "optimal_threshold": float(opt_thresh),
        "oof_ensemble_error": oof_ens_err,
        "oof_errors": oof_err_map,
        "refit_tfms": refit_tfms,
        "refit_trees": refit_trees,
        "trend_detrended": use_trend,
        "trend_folds": trend_folds,
        "ridge_stack_active": used_ridge_stack,
        "zero_signal_warning": zero_signal,
        "residual_alpha": res_state.alpha,
        "residual_oof_gain_pct": res_state.oof_gain_pct,
        "l2_stack_alpha": l2_state.alpha,
        "l2_stack_learners": l2_state.active_learners,
        "l2_stack_oof_gain_pct": l2_state.oof_gain_pct,
        "conformal": conformal,
        "feature_importances": feat_importances[:25],
        "row_explanations": row_explanations,
        "hpo_active": any(k.endswith("_tuned") for k in valid_models),
        "hpo_folds": hpo_folds,
        "autofe_folds": autofe_folds,
        "blend_bags": BLEND_BAGS if len(valid_models) > 1 else 0,
        "blend_objective": {"binary": "normalized_logloss_and_1_minus_auc",
                            "multiclass": "logloss", "regression": "rmse"}[kind],
        "oof_scope": "internal blend selection, not independent evaluation",
        "sec_total": round(time.perf_counter() - t0, 2),
    }
    if deploy_out is not None:
        active_models = [mk for mk, wi in zip(valid_models, w) if wi > 0.0]
        if used_ridge_stack and ridge_state is not None:
            for mk in (ridge_state.get("used_keys") or valid_models):
                if mk not in active_models:
                    active_models.append(mk)
        if l2_state.alpha > 0.0:
            for mk in l2_state.used_keys:
                if mk not in active_models:
                    active_models.append(mk)
        if not active_models:
            active_models = list(valid_models)
        active_set = set(active_models)

        # Serialize pre-fitted active non-TFM models on full X_tr (each model uses its own internal leak-free ES split)
        ser_prep: dict[str, Any] = {}
        ser_gm: dict[str, Any] = {}
        ser_models: dict[str, dict[str, Any]] = {}
        active_non_tfm = [mk for mk in active_models if mk not in _TFM_MODELS]
        if not active_non_tfm:
            # Always keep best OOF non-TFM model serialized so --fast-serve and >100k bundles never lack a fallback
            non_tfm_cands = [
                (oof_err_map.get(mk), mk) for mk in valid_models if mk not in _TFM_MODELS and oof_err_map.get(mk) is not None
            ]
            if non_tfm_cands:
                non_tfm_cands.sort(key=lambda t: float(t[0]))
                active_non_tfm = [non_tfm_cands[0][1]]
        Xf_dep = Xf_dep_tfm = Xf_dgm = None
        if active_non_tfm and not cancelled():
            try:
                with offline_guard():
                    log(f"Serializing {len(active_non_tfm)} pre-fitted model(s) for zero-refit serving: {active_non_tfm}")
                    if cached_full_prep is not None and cached_full_prep.get("prep_state"):
                        Xf_dep = cached_full_prep["Xf"]
                        Xf_dep_tfm = Xf_dep if cached_full_prep.get("use_af_for_tfm") else cached_full_prep.get("Xf_clean", Xf_dep)
                        ser_prep = cached_full_prep["prep_state"]
                    else:
                        dep_cln_box: dict[str, Any] = {}
                        Xf_dep, _, _, _ = _prep_fold(
                            X_tr, y_work, X_tr.iloc[:1].reset_index(drop=True), X_tr.iloc[:1].reset_index(drop=True),
                            kind, n_classes,
                            enable_text_embeddings=bool(any_text_found),
                            enable_autofe=bool(any_autofe_kept),
                            weights_dir=weights_dir, cpu_threads=plan.cpu_threads, seed=seed,
                            device=plan.device, groups=grp_arr, time_order=tm_arr,
                            prep_state_out=ser_prep, clean_out=dep_cln_box,
                        )
                        use_d_af = bool(any_tfm_autofe and dep_cln_box.get("use_af_for_tfm", False))
                        Xf_dep_tfm = Xf_dep if use_d_af else dep_cln_box.get("Xf", Xf_dep)
                    if cached_full_prep is not None and cached_full_prep.get("gm_state"):
                        Xf_dgm = cached_full_prep["Xf_gm"]
                        Xv_dgm = cached_full_prep["Xv_gm"]
                        ser_gm = cached_full_prep["gm_state"]
                    else:
                        Xf_dgm, Xv_dgm, _, _ = build_gm_features(
                            Xf_dep, y_work, Xf_dep.iloc[:1].reset_index(drop=True), Xf_dep.iloc[:1].reset_index(drop=True),
                            kind, n_classes, seed=seed, groups=grp_arr, time_order=tm_arr, gm_state_out=ser_gm,
                        )
                    raw_d = [c for c in Xf_dep.columns if c in Xf_dgm.columns]
                    Xf_dr, Xv_dr = Xf_dgm[raw_d], Xv_dgm[raw_d]
                    Xv_d1 = Xf_dep.iloc[:1].reset_index(drop=True)
                    for mk in active_non_tfm:
                        art_m: dict[str, Any] = {}
                        try:
                            if mk in ("tabm_ple", "realmlp_plr"):
                                g_bags = 2 if (plan.device == "cuda" and len(Xf_dep) <= 30_000) else 1
                            else:
                                g_bags = 3 if len(Xf_dep) <= plan.gbdt_bag_max_rows else 1
                            _dispatch_model(
                                mk, Xf_dep, y_work, Xv_d1, Xv_d1, kind, n_classes, plan, wmap, weights_dir, seed,
                                Xf_r=Xf_dr, Xv_r=Xv_dr, Xt_r=Xv_dr,
                                Xf_gm=Xf_dgm, Xv_gm=Xv_dgm, Xt_gm=Xv_dgm,
                                n_bags=g_bags, lgb_tuned_params=lgb_tuned_params, xgb_tuned_params=xgb_tuned_params,
                                artifact_out=art_m, groups=grp_arr, time_order=tm_arr,
                            )
                            if art_m:
                                ser_models[mk] = art_m
                        except Exception:
                            pass
                        finally:
                            release_cuda()
            except Exception:
                ser_prep, ser_gm, ser_models = {}, {}, {}
                Xf_dep = Xf_dep_tfm = Xf_dgm = None

        # GEAR 2-Stage Fast-Serve Distillation: capture TFM ensemble accuracy inside a <5ms CPU LightGBM student
        distilled_student: dict[str, Any] | None = None
        gear_info: dict[str, Any] = {"active": False, "gain_pct": 0.0, "reason": "not_applicable"}
        active_tfms_w = sorted(
            [(float(wi), mk) for mk, wi in zip(valid_models, w) if wi > 0.0 and mk in _TFM_MODELS],
            key=lambda kv: -kv[0],
        )
        non_tfm_errs = [
            float(oof_err_map[mk]) for mk in valid_models
            if mk not in _TFM_MODELS and oof_err_map.get(mk) is not None and np.isfinite(float(oof_err_map[mk]))
        ]
        best_raw_non_tfm = min(non_tfm_errs) if non_tfm_errs else float("inf")
        ens_beats_trees = (
            oof_ens_err is not None
            and np.isfinite(oof_ens_err)
            and oof_ens_err < best_raw_non_tfm * 0.998
        )
        if (
            active_tfms_w
            and ens_beats_trees
            and mode != "fast"
            and Xf_dep is not None
            and Xf_dep_tfm is not None
            and Xf_dgm is not None
            and ser_prep
            and ser_gm
            and 120 <= n_tr <= 30_000
            and (kind != "multiclass" or n_classes <= 20)
            and not cancelled()
        ):
            try:
                from .distill import fit_gear_distilled_student

                # Select top 1-2 active TFMs covering >=75% of active TFM weight
                tot_tw = sum(tw for tw, _ in active_tfms_w)
                sel_teachers: list[tuple[str, float]] = []
                acc_tw = 0.0
                for tw, tmk in active_tfms_w[:2]:
                    sel_teachers.append((tmk, tw))
                    acc_tw += tw
                    if acc_tw >= 0.75 * tot_tw:
                        break
                t_w_arr = np.array([tw for _, tw in sel_teachers], dtype=np.float64)
                t_w_arr /= max(1e-12, float(t_w_arr.sum()))
                t_names = [tmk for tmk, _ in sel_teachers]
                t_temps = {mk: float(ti) for mk, ti in zip(valid_models, temps)}

                def _gear_teacher_predict(X_fit_t: pd.DataFrame, y_fit_t: np.ndarray, X_syn_t: pd.DataFrame) -> np.ndarray:
                    dummy_v_t = X_fit_t.iloc[:1].reset_index(drop=True)
                    preds_t: list[np.ndarray] = []
                    used_w: list[float] = []
                    for tmk, w_t in zip(t_names, t_w_arr):
                        try:
                            res_t = _dispatch_model(
                                tmk, X_fit_t, y_fit_t, dummy_v_t, X_syn_t,
                                kind, n_classes, plan, wmap, weights_dir, seed + 503,
                                Xf_tfm=X_fit_t, Xv_tfm=dummy_v_t, Xt_tfm=X_syn_t,
                                tabpfn_group_col=tabpfn_group_col,
                            )
                            if res_t is not None and check_finite_matrix(res_t[1]):
                                pt_s = safe_reg(res_t[1]) if kind == "regression" else safe_probs(res_t[1], n_classes)
                                pt_s = apply_temperature(pt_s, t_temps.get(tmk, 1.0), kind)
                                preds_t.append(pt_s)
                                used_w.append(float(w_t))
                        finally:
                            M.release_tfm_lease()
                            _release_foundation_gpu()
                            release_cuda()
                    if not preds_t:
                        raise RuntimeError("GEAR teacher TFMs produced no predictions")
                    uw = np.asarray(used_w, dtype=np.float64)
                    uw /= float(uw.sum())
                    comb = combine_preds(preds_t, uw, kind)
                    if kind != "regression":
                        comb = apply_temperature_bias(comb, t_ens, b_ens, kind, vec_scale=vec_ens)
                    return comb

                # Put teacher OOF on y_work scale when full OOF coverage is available
                t_oof_work: np.ndarray | None = None
                if full_oof_coverage and len(b_oof) == n_tr:
                    if kind == "regression":
                        t_oof_work = b_oof - (y_shift if use_shift else 0.0)
                        if use_trend and trend_state is not None:
                            t_oof_work = t_oof_work - _apply_trend_state(X_tr, trend_state)
                    else:
                        t_oof_work = b_oof

                with offline_guard():
                    log(f"Running GEAR fast-serve distillation (teachers={t_names})...")
                    distilled_student, gear_info = fit_gear_distilled_student(
                        Xf_dep, y_work, Xf_dep_tfm, _gear_teacher_predict,
                        kind, n_classes, plan,
                        teacher_oof=t_oof_work,
                        autofe_state=ser_prep.get("autofe_state"),
                        groups=grp_arr, time_order=tm_arr,
                        n_synth_gate=min(3_000, max(1_000, 3 * n_tr)),
                        n_synth_final=min(6_000, max(1_500, 3 * n_tr)),
                        min_rel_gain=0.005,
                        seed=seed + 509,
                        ser_gm_full=ser_gm,
                        X_tr_gm_full=Xf_dgm,
                    )
                    gear_info["teacher_models"] = t_names
                    if distilled_student is not None and gear_info.get("active"):
                        distilled_student["teacher_models"] = t_names
                        log(f"GEAR fast-serve student active: holdout gain +{gear_info['gain_pct']:.2f}% over raw LightGBM (n_synth={gear_info.get('n_synth')})")
                    else:
                        log(f"GEAR fast-serve distillation skipped: {gear_info.get('reason')}")
            except Exception as exc:
                gear_info = {"active": False, "gain_pct": 0.0, "reason": f"error:{type(exc).__name__}"}
                distilled_student = None
            finally:
                M.release_tfm_lease()
                _release_foundation_gpu()
                release_cuda()
        meta["gear_distill"] = gear_info

        # Pick an explainer tree model for zero-refit per-row TreeSHAP during predict_only
        explainer_art = None
        for cand_e in ("lightgbm", "lgbm_gm_xt", "lgbm_deep", "lgbm_tuned", "xgboost", "xgb_gm_te", "xgb_tuned"):
            if cand_e in ser_models and ser_models[cand_e].get("models"):
                explainer_art = {
                    "key": cand_e,
                    "use_gm": cand_e not in ("lightgbm", "xgboost"),
                    "model": ser_models[cand_e]["models"][0],
                    "cols": list(ser_models[cand_e]["cols"]),
                }
                break
        if explainer_art is None and distilled_student is not None and distilled_student.get("models"):
            explainer_art = {
                "key": "gear_lgbm",
                "use_gm": True,
                "model": distilled_student["models"][0],
                "cols": list(distilled_student["cols"]),
            }

        deploy_out.update({
            "version": "6.0.0",
            "edition": edition,
            "mode": mode,
            "kind": kind,
            "n_classes": int(n_classes),
            "n_train_rows": int(len(X_tr)),
            "n_train_cols": int(X_tr.shape[1]),
            "active_models": active_models,
            "has_active_tfm": any(mk in _TFM_MODELS for mk in active_models),
            "weights": {mk: float(wi) for mk, wi in zip(valid_models, w) if mk in active_set},
            "temps": {mk: float(ti) for mk, ti in zip(valid_models, temps) if (mk in active_set or mk in ser_models)},
            "t_ens": float(t_ens),
            "b_ens": b_ens.tolist() if b_ens is not None else None,
            "vec_ens": vec_ens.tolist() if vec_ens is not None else None,
            "optimal_threshold": float(opt_thresh),
            "y_shift": float(y_shift),
            "use_shift": bool(use_shift),
            "trend_state": trend_state,
            "trend_before_blend": True,
            "ridge_state": ridge_state,
            "l2_state": l2_state if l2_state.alpha > 0.0 else None,
            "l2_cleaner": l2_cleaner if l2_state.alpha > 0.0 else None,
            "l2_enc_maps": l2_enc_maps if l2_state.alpha > 0.0 else None,
            "res_state": res_state if res_state.alpha > 0.0 else None,
            "res_cleaner": res_cleaner if res_state.alpha > 0.0 else None,
            "res_enc_maps": res_enc_maps if res_state.alpha > 0.0 else None,
            "serialized_prep": ser_prep if (ser_models or distilled_student) else None,
            "serialized_gm": ser_gm if (ser_models or distilled_student) else None,
            "serialized_models": ser_models if ser_models else None,
            "distilled_fast_student": distilled_student,
            "tabpfn_group_col": tabpfn_group_col,
            "explainer": explainer_art,
            "conformal": conformal,
            "feature_importances": feat_importances[:25],
            "lgb_tuned_params": lgb_tuned_params,
            "xgb_tuned_params": xgb_tuned_params,
            "enable_autofe": bool(any_autofe_kept),
            "enable_autofe_tfm": bool(any_tfm_autofe),
            "enable_text_embeddings": bool(any_text_found),
            "seed": int(seed),
        })
    return b_oof, b_te, meta


def predict_v6_deployed(
    X_tr: pd.DataFrame | None,
    y_tr: np.ndarray | None,
    X_q: pd.DataFrame,
    deploy: dict[str, Any],
    *,
    device: str = "auto",
    vram_profile: str = "auto",
    weights_dir: Path | None = None,
    explain: bool = False,
    fast_serve: bool = False,
    progress_cb: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Zero-refit millisecond serving for serialized GBDT/CatBoost/TabM/RealMLP + fast single-pass TFM context.

    When `serialized_models` are present and either no TFM is active, `X_tr is None` (e.g. >100k rows),
    or `fast_serve=True`, serves purely from saved weights with ZERO training in milliseconds!
    """
    t0 = time.perf_counter()
    log = progress_cb or (lambda _msg: None)
    cancelled = cancel_check or (lambda: False)

    X_q = normalize_frame_columns(X_q).reset_index(drop=True)
    kind = str(deploy["kind"])
    n_classes = int(deploy["n_classes"])
    edition = str(deploy.get("edition", "commercial"))
    seed = int(deploy.get("seed", 42))
    if len(X_q) == 0:
        empty = np.empty(0, dtype=np.float64) if kind == "regression" else np.empty((0, n_classes), dtype=np.float64)
        return empty, {"edition": edition, "deployed_fast_pass": True, "plan": {"device": "cpu"}, "models_ok": [], "sec_total": 0.0}

    use_shift = bool(deploy.get("use_shift", False))
    y_shift = float(deploy.get("y_shift", 0.0)) if use_shift else 0.0
    trend_state = deploy.get("trend_state")
    trend_q: np.ndarray | None = _apply_trend_state(X_q, trend_state) if (trend_state is not None and kind == "regression") else None

    ser_models: dict[str, dict[str, Any]] = deploy.get("serialized_models") or {}
    ser_prep: dict[str, Any] | None = deploy.get("serialized_prep")
    ser_gm: dict[str, Any] | None = deploy.get("serialized_gm")
    distilled_art: dict[str, Any] | None = deploy.get("distilled_fast_student")
    has_ctx = (X_tr is not None) and (y_tr is not None) and (not fast_serve)
    if has_ctx:
        X_tr = normalize_frame_columns(X_tr).reset_index(drop=True)
        y_raw = np.asarray(y_tr, dtype=np.float64 if kind == "regression" else np.int64)
        y_work = (y_raw - y_shift) if use_shift else y_raw.copy()
        if trend_state is not None and kind == "regression":
            y_work = y_work - _apply_trend_state(X_tr, trend_state)
    else:
        y_work = None

    with offline_guard():
        # GEAR Distilled Fast-Serve Path: when fast_serve (or no TFM context) and a holdout-validated
        # TFM->LightGBM distilled student is stored in the bundle, serve in <1-7 ms on CPU with exact parity!
        if (not has_ctx) and distilled_art is not None and ser_prep is not None:
            from .distill import predict_gear_student

            plan_fast = make_run_plan(max(1_000, len(X_q)), X_q.shape[1], device="cpu", vram_profile=vram_profile)
            log(f"V6 GEAR fast-serve [zero-refit, distilled]: {describe_plan(plan_fast)} | query={len(X_q)}")
            Xq_ser_c = _apply_serialized_prep(X_q, ser_prep, weights_dir=weights_dir, device="cpu")
            Xq_ser_r = Xq_ser_gm = None
            if ser_gm is not None:
                Xq_ser_r, Xq_ser_gm = apply_gm_state(Xq_ser_c, ser_gm)
            Xin_d = Xq_ser_gm if Xq_ser_gm is not None else Xq_ser_c
            b_te = predict_gear_student(distilled_art, Xin_d, kind, n_classes)
            if trend_q is not None:
                b_te = b_te + trend_q
            if use_shift:
                b_te = b_te + y_shift
            row_explanations: list[str] = []
            expl_art = deploy.get("explainer")
            if explain and Xq_ser_c is not None:
                try:
                    if expl_art is not None:
                        Xin_e = (Xq_ser_gm if expl_art.get("use_gm") else Xq_ser_r)
                        if Xin_e is None:
                            Xin_e = Xq_ser_c
                        _, row_explanations = M.compute_treeshap_attributions(
                            expl_art["model"], Xin_e, list(expl_art["cols"]), kind,
                            top_k=3, trend_state=trend_state, X_raw_q=X_q,
                        )
                    elif distilled_art.get("models"):
                        _, row_explanations = M.compute_treeshap_attributions(
                            distilled_art["models"][0], Xin_d, list(distilled_art["cols"]), kind,
                            top_k=3, trend_state=trend_state, X_raw_q=X_q,
                        )
                except Exception:
                    pass
            return b_te, {
                "edition": edition,
                "deployed_fast_pass": True,
                "zero_refit_served": True,
                "distilled_fast_served": True,
                "distilled_teachers": list(distilled_art.get("teacher_models") or []),
                "plan": describe_plan(plan_fast),
                "models_ok": ["gear_lgbm"],
                "models_skipped": {},
                "weights": {"gear_lgbm": 1.0},
                "conformal": deploy.get("conformal") or {},
                "feature_importances": deploy.get("feature_importances") or [],
                "row_explanations": row_explanations,
                "sec_total": round(time.perf_counter() - t0, 2),
            }

        n_plan = int(deploy.get("n_train_rows") or (len(X_tr) if (has_ctx and X_tr is not None) else 1_000))
        d_plan = int(deploy.get("n_train_cols") or (X_tr.shape[1] if (has_ctx and X_tr is not None) else X_q.shape[1]))
        plan = make_run_plan(n_plan, d_plan, device=device, vram_profile=vram_profile)
        wmap = _resolve_weights(weights_dir, edition=edition)
        raw_active = [str(m) for m in deploy.get("active_models", []) if is_model_allowed(str(m), edition)]
        active: list[str] = []
        for mk in raw_active:
            if mk in _TFM_MODELS and not has_ctx:
                continue
            if mk == "kumo_large" and ("kumo_large_reg" if kind == "regression" else "kumo_large_cls") not in wmap:
                continue
            if mk in ("nori_1_5", "causilo15", "causilo15_cls") and mk not in wmap:
                continue
            if mk in ("tabsil15", "tabsil15_rare_bal") and "tabsil15" not in wmap:
                continue
            if mk in ("tabpfn35", "tabpfn35_rare_bal") and "tabpfn35" not in wmap:
                continue
            if mk not in _TFM_MODELS and mk not in ser_models and not has_ctx:
                continue
            active.append(mk)
        if not active and ser_models:
            # Fallback to serialized best non-TFM model when all active models were TFMs under --fast-serve / >100k
            active = [mk for mk in ser_models.keys() if is_model_allowed(mk, edition)]
        if not active:
            raise RuntimeError("No deployable active models available in saved V6 artifact.")

        need_tfm = any(mk in _TFM_MODELS for mk in active)
        need_refit_non_tfm = any((mk not in _TFM_MODELS) and (mk not in ser_models) for mk in active)
        pure_serialized = (not need_tfm) and (not need_refit_non_tfm) and bool(ser_prep)
        tag_ser = " [zero-refit]" if pure_serialized else ""
        log(f"V6 fast-deploy plan:{tag_ser} {describe_plan(plan)} | active={active} | query={len(X_q)}")

        eta = _ProgressETA(
            active, 1, n_plan, X_q.shape[1], plan.device,
            has_refit=False, n_te=len(X_q), plan=plan, predict_only=True,
        )
        log(eta.banner(0, "Predict · preparing features"))
        t_prep = time.perf_counter()

        # Zero-refit serialized preprocessing path (milliseconds!)
        Xq_ser_c = Xq_ser_r = Xq_ser_gm = None
        if ser_prep is not None and ser_models:
            Xq_ser_c = _apply_serialized_prep(X_q, ser_prep, weights_dir=weights_dir, device=plan.device)
            if ser_gm is not None:
                Xq_ser_r, Xq_ser_gm = apply_gm_state(Xq_ser_c, ser_gm)

        # Context preprocessing ONLY if active TFMs or legacy unserialized non-TFM models require it
        Xf_c = dummy_v = Xt_c = None
        Xf_tfm = dummy_v_tfm = Xt_tfm = None
        Xf_g = Xv_g = Xf_r = Xv_r = Xt_r = Xf_gm = Xv_gm = Xt_gm = None
        yf_g = None
        if (need_tfm or need_refit_non_tfm) and has_ctx and X_tr is not None and y_work is not None:
            dep_af_tfm = bool(deploy.get("enable_autofe_tfm", False))
            dep_need_af = bool(deploy.get("enable_autofe", False)) and (need_refit_non_tfm or dep_af_tfm)
            dep_clean: dict[str, Any] = {}
            Xf_c, dummy_v, Xt_c, _ = _prep_fold(
                X_tr, y_work, X_tr.iloc[:1].reset_index(drop=True), X_q, kind, n_classes,
                enable_text_embeddings=bool(deploy.get("enable_text_embeddings", False)),
                enable_autofe=dep_need_af,
                weights_dir=weights_dir, cpu_threads=plan.cpu_threads, seed=seed, device=plan.device,
                clean_out=dep_clean,
            )
            use_dep_af_tfm = bool(dep_af_tfm and dep_clean.get("use_af_for_tfm", False))
            Xf_tfm = Xf_c if use_dep_af_tfm else dep_clean["Xf"]
            dummy_v_tfm = dummy_v if use_dep_af_tfm else dep_clean["Xv"]
            Xt_tfm = Xt_c if use_dep_af_tfm else dep_clean["Xt"]
            if need_refit_non_tfm:
                Xf_g, yf_g = Xf_c, y_work
                Xv_g = Xf_c.iloc[:1].reset_index(drop=True)
                Xf_gm, Xv_gm, Xt_gm, _ = build_gm_features(Xf_g, yf_g, Xv_g, Xt_c, kind, n_classes, seed=seed)
                raw_cols = [c for c in Xf_g.columns if c in Xf_gm.columns]
                Xf_r, Xv_r, Xt_r = Xf_gm[raw_cols], Xv_gm[raw_cols], Xt_gm[raw_cols]
        eta.record_prep(time.perf_counter() - t_prep)

        temps_map = deploy.get("temps") or {}
        weights_map = deploy.get("weights") or {}
        used_models: list[str] = []
        pts_c: list[np.ndarray] = []
        raw_w: list[float] = []
        errors: dict[str, str] = {}
        lgb_tp = deploy.get("lgb_tuned_params")
        xgb_tp = deploy.get("xgb_tuned_params")

        for mk in active:
            if cancelled():
                raise RuntimeError("Cancelled by user.")
            log(eta.banner(0, f"Predict · {mk}"))
            t_m = time.perf_counter()
            try:
                w_mk = float(weights_map.get(mk, 0.0))
                if mk not in _TFM_MODELS and mk in ser_models and Xq_ser_c is not None:
                    # Zero-refit millisecond forward pass from saved weights!
                    if mk in ("lightgbm", "xgboost"):
                        Xin_q = Xq_ser_r if Xq_ser_r is not None else Xq_ser_c
                    elif mk in ("catboost", "tabm_ple", "realmlp_plr", "xrfm", "modern_nca"):
                        Xin_q = Xq_ser_c
                    else:
                        Xin_q = Xq_ser_gm if Xq_ser_gm is not None else Xq_ser_c
                    pt_raw = M.predict_serialized_model(ser_models[mk], Xin_q, kind, n_classes, plan)
                elif mk in _TFM_MODELS:
                    k_seeds = 1
                    p_bags = None
                    if mk == "kumo_medium" and plan.device == "cuda":
                        X_k = Xf_tfm if Xf_tfm is not None else Xf_c
                        sharded = (len(X_k) > plan.kumo_max_rows) or (len(X_k) * max(1, X_k.shape[1]) > plan.kumo_max_cells)
                        k_seeds = 2 if sharded else (2 if (w_mk >= 0.20 and plan.kumo_bags < 8) else 1)
                    elif mk in ("tabpfn35", "tabpfn35_rare_bal") and plan.device == "cuda":
                        if len(Xf_c) > plan.tabpfn_max_rows or mk.endswith("_rare_bal"):
                            p_bags = 3
                    res_m = _dispatch_model(
                        mk, Xf_c, y_work, dummy_v, Xt_c, kind, n_classes, plan, wmap, weights_dir, seed,
                        Xf_tfm=Xf_tfm, Xv_tfm=dummy_v_tfm, Xt_tfm=Xt_tfm,
                        n_bags=p_bags, kumo_seeds=k_seeds,
                        tabpfn_group_col=deploy.get("tabpfn_group_col"),
                    )
                    if res_m is None:
                        raise ValueError("TFM returned None")
                    pt_raw = res_m[1]
                else:
                    if mk in ("tabm_ple", "realmlp_plr"):
                        g_bags = 2 if (plan.device == "cuda" and Xf_g is not None and len(Xf_g) <= 30_000) else 1
                    else:
                        g_bags = 3 if (Xf_g is not None and len(Xf_g) <= plan.gbdt_bag_max_rows) else 1
                    res_m = _dispatch_model(
                        mk, Xf_g, yf_g, Xv_g, Xt_c, kind, n_classes, plan, wmap, weights_dir, seed,
                        Xf_r=Xf_r, Xv_r=Xv_r, Xt_r=Xt_r, Xf_gm=Xf_gm, Xv_gm=Xv_gm, Xt_gm=Xt_gm,
                        n_bags=g_bags, lgb_tuned_params=lgb_tp, xgb_tuned_params=xgb_tp,
                    )
                    if res_m is None:
                        raise ValueError("Model returned None")
                    pt_raw = res_m[1]
                if not check_finite_matrix(pt_raw):
                    raise ValueError("Non-finite prediction")
                pt = safe_reg(pt_raw) if kind == "regression" else safe_probs(pt_raw, n_classes)
                if trend_q is not None and deploy.get("trend_before_blend"):
                    pt = pt + trend_q
                pt_cal = apply_temperature(pt, float(temps_map.get(mk, 1.0)), kind)
                used_models.append(mk)
                pts_c.append(pt_cal)
                raw_w.append(float(weights_map.get(mk, 0.0)))
                eta.record_model(mk, time.perf_counter() - t_m)
            except Exception as exc:
                errors[mk] = f"{type(exc).__name__}: {exc}"
                eta.record_model(mk, time.perf_counter() - t_m, skipped=True)
                log(f"[SKIP] {mk}: {errors[mk]}")
            finally:
                if mk in _TFM_MODELS:
                    M.release_tfm_lease()
                    _release_foundation_gpu()
                release_cuda()

        if not used_models:
            raise RuntimeError(f"All deployed V6 models failed: {errors}")

        w_arr = np.asarray(raw_w, dtype=np.float64)
        raw_w_sum = float(w_arr.sum())
        total_orig_w = float(sum(float(wi) for wi in weights_map.values() if float(wi) > 0.0))
        dropped_weight = max(0.0, total_orig_w - raw_w_sum) / max(1e-12, total_orig_w) if total_orig_w > 0.0 else 0.0
        if raw_w_sum <= 0.0:
            w_arr = np.full(len(used_models), 1.0 / len(used_models), dtype=np.float64)
        else:
            w_arr = w_arr / raw_w_sum

        b_te = combine_preds(pts_c, w_arr, kind)
        if kind != "regression" and raw_w_sum > 0.0 and dropped_weight <= 0.25:
            t_ens = float(deploy.get("t_ens", 1.0))
            b_ens_raw = deploy.get("b_ens")
            b_ens = np.asarray(b_ens_raw, dtype=np.float64) if b_ens_raw is not None else None
            vec_ens_raw = deploy.get("vec_ens")
            vec_ens = np.asarray(vec_ens_raw, dtype=np.float64) if vec_ens_raw is not None else None
            b_te = apply_temperature_bias(b_te, t_ens, b_ens, kind, vec_scale=vec_ens)

        ridge_state = deploy.get("ridge_state")
        if kind == "regression" and ridge_state is not None:
            try:
                preds_map_r = {mk: p for mk, p in zip(used_models, pts_c)}
                r_keys = list(ridge_state.get("used_keys") or raw_active)
                if all(k in preds_map_r for k in r_keys):
                    mu_y, sd_y = float(ridge_state["mu_y"]), float(ridge_state["sd_y"])
                    a_mix = float(ridge_state.get("alpha_mix", 0.5))
                    Zt = (np.column_stack([np.asarray(preds_map_r[k], dtype=np.float64).reshape(-1) for k in r_keys]) - mu_y) / sd_y
                    if np.all(np.isfinite(Zt)):
                        pr_te = ridge_state["model"].predict(Zt) * sd_y + mu_y
                        ok_r = np.isfinite(pr_te) & (np.abs(pr_te - b_te) <= 10.0 * max(1e-9, sd_y))
                        b_te = np.where(ok_r, (1.0 - a_mix) * b_te + a_mix * pr_te, b_te)
            except Exception:
                pass

        l2_state = deploy.get("l2_state")
        l2_cleaner = deploy.get("l2_cleaner")
        l2_enc_maps = deploy.get("l2_enc_maps")
        if l2_state is not None and l2_cleaner is not None and getattr(l2_state, "alpha", 0.0) > 0.0:
            try:
                X_q_lc = l2_cleaner.transform(X_q)
                if l2_enc_maps is not None:
                    X_q_ln = apply_numeric_freq_state(X_q_lc, l2_enc_maps)
                elif X_tr is not None:
                    X_tr_lc = l2_cleaner.transform(X_tr)
                    _, _, X_q_ln, _ = encode_numeric_freq(X_tr_lc, X_tr_lc.iloc[:1], X_q_lc, add_freq=True)
                else:
                    X_q_ln = None
                if X_q_ln is not None:
                    preds_map = {mk: p for mk, p in zip(used_models, pts_c)}
                    b_te = apply_level2_stacker(l2_state, preds_map, X_q_ln, b_te, kind)
            except Exception:
                pass

        res_state = deploy.get("res_state")
        res_cleaner = deploy.get("res_cleaner")
        res_enc_maps = deploy.get("res_enc_maps")
        if (
            res_state is not None
            and res_cleaner is not None
            and getattr(res_state, "alpha", 0.0) > 0.0
            and raw_w_sum > 0.0
            and dropped_weight <= 0.05
        ):
            try:
                X_q_rc = res_cleaner.transform(X_q)
                if res_enc_maps is not None:
                    X_q_rn = apply_numeric_freq_state(X_q_rc, res_enc_maps)
                elif X_tr is not None:
                    X_tr_rc = res_cleaner.transform(X_tr)
                    _, _, X_q_rn, _ = encode_numeric_freq(X_tr_rc, X_tr_rc.iloc[:1], X_q_rc, add_freq=True)
                else:
                    X_q_rn = None
                if X_q_rn is not None:
                    b_te = apply_residual_booster(res_state, X_q_rn, b_te, kind)
            except Exception:
                pass

        # Optional per-row TreeSHAP drivers on query rows (zero refit!)
        row_explanations: list[str] = []
        expl_art = deploy.get("explainer")
        if explain and expl_art is not None and Xq_ser_c is not None:
            try:
                Xin_e = (Xq_ser_gm if expl_art.get("use_gm") else Xq_ser_r)
                if Xin_e is None:
                    Xin_e = Xq_ser_c
                _, row_explanations = M.compute_treeshap_attributions(
                    expl_art["model"], Xin_e, list(expl_art["cols"]), kind,
                    top_k=3, trend_state=trend_state, X_raw_q=X_q,
                )
            except Exception:
                pass
        M.release_tfm_lease()
        _release_foundation_gpu()

    if trend_q is not None and not deploy.get("trend_before_blend"):
        b_te = b_te + trend_q
    if use_shift:
        b_te = b_te + y_shift

    meta_p = {
        "edition": edition,
        "deployed_fast_pass": True,
        "zero_refit_served": bool(pure_serialized),
        "plan": describe_plan(plan),
        "models_ok": used_models,
        "models_skipped": errors,
        "weights": {k: round(float(wi), 4) for k, wi in zip(used_models, w_arr) if wi > 0},
        "conformal": deploy.get("conformal") or {},
        "feature_importances": deploy.get("feature_importances") or [],
        "row_explanations": row_explanations,
        "sec_total": round(time.perf_counter() - t0, 2),
    }
    return b_te, meta_p
