"""Omni-Neon V6 - Unified Fold-Local Feature Engineering (Schema + Text Embeddings + Gated AutoFE).

Single module providing:
  1. Schema : UniversalSchemaCleaner (datetime expansion + cyclical sin/cos, __isna flags,
              sparse-only row stats, constant & UUID/ID drop), encode_numeric_freq,
              build_gm_features (OOF TE, multiclass OOF TE, OOF lin__oof), select_top_cols.
  2. Text   : Zero-dep pure-PyTorch all-MiniLM-L6-v2 + char (3,5) TF-IDF OOF-gated linear probe.
  3. AutoFE : Pairwise ratios/diffs/products + peer-group mean/diff + RobustScaler row stats,
              kept strictly when inner 3-fold LightGBM CV improves by >= min_gain_pct (2.00%).
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, root_mean_squared_error

from .integrity import _DATE_VAL_RE, make_cv_splits

_WORD_RE = re.compile(r"[^\W_]+|[^\w\s]", re.UNICODE)
_UNSAFE_TREE_COL_RE = re.compile(r"[\[\]{},:\"<]")
_UTC_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
_MODEL_CACHE: dict[str, tuple[Any, Any, str]] = {}


# ======================================================================
# 1. Fold-Local Schema Cleaner & Encoders
# ======================================================================

def _is_cat_series(s: pd.Series) -> bool:
    return (
        s.dtype == object
        or isinstance(s.dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(s)
        or pd.api.types.is_bool_dtype(s)
    )


def _to_float32_safe(s: pd.Series) -> np.ndarray:
    arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
    arr = np.where(np.isfinite(arr), np.clip(arr, -1e30, 1e30), np.nan)
    return arr.astype(np.float32)


def normalize_frame_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce column names to unique strings deterministically (handles int/duplicate DataFrame headers)."""
    cols = [str(c) for c in df.columns]
    if len(set(cols)) == len(cols) and all(isinstance(c, str) for c in df.columns):
        return df
    seen: dict[str, int] = {}
    out_cols: list[str] = []
    for c in cols:
        cnt = seen.get(c, 0) + 1
        seen[c] = cnt
        if cnt == 1:
            out_cols.append(c)
        else:
            cand = f"{c}__{cnt}"
            while cand in seen:
                cnt += 1
                cand = f"{c}__{cnt}"
            seen[cand] = 1
            out_cols.append(cand)
    cp = df.copy()
    cp.columns = out_cols
    return cp


def sanitize_tree_frames(*dfs: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    """Ensure DataFrame column names are unique and safe for LightGBM/XGBoost JSON/feature checks."""
    if not dfs:
        return ()
    cols = [str(c) for c in dfs[0].columns]
    needs_rename = len(set(cols)) != len(cols) or any(_UNSAFE_TREE_COL_RE.search(c) for c in cols)
    if not needs_rename:
        return dfs
    safe_cols = [f"f{i}" for i in range(len(cols))]
    out = []
    for df in dfs:
        cp = df.copy()
        cp.columns = safe_cols
        out.append(cp)
    return tuple(out)


_DERIVED_TARGET_META_RE = re.compile(r"__(?:isna|freq|te|txt_probe|txt_p\d+|mcte\d+)$")


def _is_target_or_meta_col(c: Any) -> bool:
    return bool(_DERIVED_TARGET_META_RE.search(str(c)))


def _norm_single_cat_val(v: Any) -> str:
    if v is None:
        return "__MISS__"
    if isinstance(v, (float, np.floating)):
        fv = float(v)
        if not np.isfinite(fv):
            return "__MISS__"
        if fv == np.floor(fv) and abs(fv) < 1e15:
            return str(int(fv))
        return str(fv)
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return str(int(v))
    try:
        if pd.isna(v):
            return "__MISS__"
    except Exception:
        pass
    return str(v)


def _cat_series_to_str(s: pd.Series) -> np.ndarray:
    """Convert a categorical column to string array with integral numeric normalization (B=1 == B=N)."""
    if pd.api.types.is_float_dtype(s):
        arr = s.to_numpy(dtype=np.float64, copy=False)
        out = [
            "__MISS__" if not np.isfinite(v) else (str(int(v)) if (v == np.floor(v) and abs(v) < 1e15) else str(v))
            for v in arr
        ]
        return np.asarray(out, dtype=object)
    if isinstance(s.dtype, pd.CategoricalDtype):
        cats = s.cat.categories
        if pd.api.types.is_float_dtype(cats) or cats.dtype == object:
            norm_cats = np.asarray([_norm_single_cat_val(v) for v in cats], dtype=object)
            codes = s.cat.codes.to_numpy(dtype=np.int64, copy=False)
            out = np.full(len(codes), "__MISS__", dtype=object)
            valid = codes >= 0
            if np.any(valid):
                out[valid] = norm_cats[codes[valid]]
            return out
        return s.astype("string").fillna("__MISS__").astype(str).to_numpy(dtype=object)
    if s.dtype == object:
        raw = s.to_numpy(copy=False)
        has_float = any(isinstance(v, (float, np.floating)) for v in raw[: min(len(raw), 128)])
        if has_float or any(isinstance(v, (float, np.floating)) for v in raw):
            return np.asarray([_norm_single_cat_val(v) for v in raw], dtype=object)
    return s.astype("string").fillna("__MISS__").astype(str).to_numpy(dtype=object)


def _cat_series_as_pd_str(s: pd.Series) -> pd.Series:
    return pd.Series(_cat_series_to_str(s), index=s.index, dtype="object")


def _parse_datetime_safe(s: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if pd.api.types.is_datetime64_any_dtype(s):
            return pd.to_datetime(s, errors="coerce", utc=True)
        ss = s.astype("string")
        try:
            return pd.to_datetime(ss, errors="coerce", utc=True, format="mixed")
        except TypeError:
            return pd.to_datetime(ss, errors="coerce", utc=True)


def _detect_datetime_cols(df: pd.DataFrame) -> list[str]:
    found: list[str] = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            found.append(c)
            continue
        if not (s.dtype == object or isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(s)):
            continue
        samp = s.dropna().astype(str).head(64)
        if len(samp) < 5:
            continue
        hits = sum(1 for v in samp if _DATE_VAL_RE.match(v))
        if hits >= max(3, int(0.75 * len(samp))):
            parsed = _parse_datetime_safe(samp)
            if int(parsed.notna().sum()) >= int(0.75 * len(samp)):
                found.append(c)
    return found


def _expand_datetime_series(s: pd.Series, col: str, epoch_ref: float | None = None) -> tuple[dict[str, np.ndarray], float]:
    dt = _parse_datetime_safe(s)
    # Resolution-safe (ns/us/ms/s) epoch seconds conversion, centered by training ref to preserve sub-second precision in float32
    epoch = (dt - _UTC_EPOCH).dt.total_seconds().to_numpy(dtype=np.float64, na_value=np.nan)
    epoch = np.where(dt.isna().to_numpy(), np.nan, epoch)
    if epoch_ref is None:
        fin_e = epoch[np.isfinite(epoch)]
        ref = float(np.median(fin_e)) if len(fin_e) else 0.0
    else:
        ref = float(epoch_ref)
    rel_epoch = np.where(np.isfinite(epoch), np.clip(epoch - ref, -1e30, 1e30), np.nan)
    return {
        f"{col}__epoch": rel_epoch.astype(np.float32),
        f"{col}__year": dt.dt.year.to_numpy(dtype=np.float32),
        f"{col}__month": dt.dt.month.to_numpy(dtype=np.float32),
        f"{col}__day": dt.dt.day.to_numpy(dtype=np.float32),
        f"{col}__dow": dt.dt.dayofweek.to_numpy(dtype=np.float32),
        f"{col}__hour": dt.dt.hour.to_numpy(dtype=np.float32),
    }, ref


@dataclass
class UniversalSchemaCleaner:
    """100% fold-local cleaner shared across every V6 model family."""
    expand_dates: bool = True
    add_missing_indicators: bool = True
    add_cyclical_and_rowstats: bool = True
    drop_constant: bool = True

    date_cols_: list[str] = field(default_factory=list)
    epoch_ref_: dict[str, float] = field(default_factory=dict)
    keep_cols_: list[str] = field(default_factory=list)
    miss_cols_: list[str] = field(default_factory=list)
    cat_cols_: list[str] = field(default_factory=list)
    raw_cat_cols_: list[str] = field(default_factory=list)
    raw_num_cols_: list[str] = field(default_factory=list)
    emit_row_na_: bool = False
    emit_row_zero_: bool = False
    fitted_: bool = False

    def fit(self, X: pd.DataFrame) -> "UniversalSchemaCleaner":
        df = normalize_frame_columns(X).copy()
        self.date_cols_ = _detect_datetime_cols(df) if self.expand_dates else []
        expanded = self._build_raw(df, fit_mode=True)
        if self.drop_constant:
            keep = []
            for c in expanded.columns:
                nun = expanded[c].nunique(dropna=True)
                if nun <= 1:
                    continue
                # Drop pure random-token string ID/UUID columns (preserves prose and numerics)
                if (
                    len(expanded) >= 200
                    and c in df.columns
                    and _is_cat_series(expanded[c])
                    and nun >= 100
                    and (nun / len(expanded)) >= 0.95
                ):
                    samp_s = expanded[c].astype("string").dropna().head(100)
                    avg_sp = float(samp_s.str.count(" ").mean()) if len(samp_s) else 0.0
                    avg_ln = float(samp_s.str.len().mean()) if len(samp_s) else 0.0
                    if avg_sp < 0.2 and avg_ln <= 48.0:
                        continue
                keep.append(c)
            self.keep_cols_ = keep if keep else list(expanded.columns[:1])
        else:
            self.keep_cols_ = list(expanded.columns)
        self.cat_cols_ = [c for c in self.keep_cols_ if _is_cat_series(expanded[c])]
        self.fitted_ = True
        return self

    def _build_raw(self, df: pd.DataFrame, fit_mode: bool) -> pd.DataFrame:
        out: dict[str, Any] = {}
        date_set = set(self.date_cols_)
        if fit_mode:
            self.miss_cols_ = []
            self.raw_cat_cols_ = []
            self.raw_num_cols_ = []
            self.epoch_ref_ = {}
        miss_set = set(self.miss_cols_)
        raw_cat_set = set(self.raw_cat_cols_)
        raw_num_set = set(self.raw_num_cols_)
        for c in df.columns:
            s = df[c]
            if c in date_set:
                exp, ref = _expand_datetime_series(s, c, epoch_ref=None if fit_mode else self.epoch_ref_.get(c, 0.0))
                if fit_mode:
                    self.epoch_ref_[c] = ref
                if self.add_missing_indicators:
                    dt_na = np.isnan(exp[f"{c}__epoch"])
                    if fit_mode:
                        frac = float(dt_na.mean()) if len(dt_na) else 0.0
                        if 0.005 <= frac <= 0.995:
                            self.miss_cols_.append(c)
                            miss_set.add(c)
                    if c in miss_set:
                        out[f"{c}__isna"] = dt_na.astype(np.float32)
                out.update(exp)
                if self.add_cyclical_and_rowstats:
                    for suf, per in (("__month", 12.0), ("__dow", 7.0), ("__hour", 24.0)):
                        k = f"{c}{suf}"
                        if k in exp:
                            v = exp[k].astype(np.float64)
                            out[f"{k}_sin"] = np.sin(2.0 * np.pi * v / per).astype(np.float32)
                            out[f"{k}_cos"] = np.cos(2.0 * np.pi * v / per).astype(np.float32)
            elif (fit_mode and _is_cat_series(s)) or ((not fit_mode) and c in raw_cat_set):
                if self.add_missing_indicators:
                    if fit_mode:
                        frac = float(s.isna().mean()) if len(s) else 0.0
                        if 0.005 <= frac <= 0.995:
                            self.miss_cols_.append(c)
                            miss_set.add(c)
                    if c in miss_set:
                        out[f"{c}__isna"] = s.isna().to_numpy(dtype=np.float32)
                out[c] = _cat_series_to_str(s)
                if fit_mode:
                    self.raw_cat_cols_.append(c)
            elif fit_mode or c in raw_num_set:
                num_arr = _to_float32_safe(s)
                if self.add_missing_indicators:
                    if fit_mode:
                        frac = float(np.isnan(num_arr).mean()) if len(num_arr) else 0.0
                        if 0.005 <= frac <= 0.995:
                            self.miss_cols_.append(c)
                            miss_set.add(c)
                    if c in miss_set:
                        out[f"{c}__isna"] = np.isnan(num_arr).astype(np.float32)
                out[c] = num_arr
                if fit_mode:
                    self.raw_num_cols_.append(c)
        if self.add_cyclical_and_rowstats and len(self.raw_num_cols_) >= 4 and (fit_mode or self.emit_row_na_ or self.emit_row_zero_):
            cols_mat = []
            for rc in self.raw_num_cols_:
                if rc in out:
                    cols_mat.append(np.asarray(out[rc], dtype=np.float64))
                elif rc in df.columns:
                    cols_mat.append(pd.to_numeric(df[rc], errors="coerce").to_numpy(dtype=np.float64))
                else:
                    cols_mat.append(np.full(len(df), np.nan, dtype=np.float64))
            mat = np.column_stack(cols_mat)
            if fit_mode:
                self.emit_row_na_ = int((np.isnan(mat).sum(axis=0) > 0).sum()) >= 2
                self.emit_row_zero_ = int(((mat == 0.0).sum(axis=0) > 0).sum()) >= 3
            if self.emit_row_na_:
                out["row__na_cnt"] = np.isnan(mat).sum(axis=1).astype(np.float32)
            if self.emit_row_zero_:
                out["row__zero_cnt"] = (mat == 0.0).sum(axis=1).astype(np.float32)
        return pd.DataFrame(out, index=range(len(df)))

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("UniversalSchemaCleaner must be fitted before transform().")
        raw = self._build_raw(normalize_frame_columns(X).reset_index(drop=True), fit_mode=False)
        cat_set = set(self.cat_cols_)
        cols = {}
        for c in self.keep_cols_:
            if c in raw.columns:
                cols[c] = raw[c]
            elif c in cat_set:
                cols[c] = "__MISS__"
            elif c.endswith("__isna"):
                cols[c] = np.float32(1.0)
            else:
                cols[c] = np.float32(np.nan)
        return pd.DataFrame(cols, index=range(len(X)))

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)


def encode_numeric_freq(
    Xf: pd.DataFrame,
    Xv: pd.DataFrame,
    Xt: pd.DataFrame,
    *,
    add_freq: bool = True,
    enc_maps_out: dict[str, tuple[dict[str, float], dict[str, float] | None]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Fold-local ordinal + optional frequency encoding for numeric-only learners (TFMs / survival / stackers)."""
    of, ov, ot = {}, {}, {}
    cat_cols: list[str] = []
    maps: dict[str, tuple[dict[str, float], dict[str, float] | None]] = {}
    for c in Xf.columns:
        if _is_cat_series(Xf[c]):
            cat_cols.append(c)
            sf = _cat_series_as_pd_str(Xf[c])
            sv = _cat_series_as_pd_str(Xv[c])
            st = _cat_series_as_pd_str(Xt[c])
            vc = sf.value_counts()
            cmap = {str(k): float(i) for i, k in enumerate(vc.index)}
            of[c] = sf.map(cmap).fillna(-1.0).to_numpy(dtype=np.float32)
            ov[c] = sv.map(cmap).fillna(-1.0).to_numpy(dtype=np.float32)
            ot[c] = st.map(cmap).fillna(-1.0).to_numpy(dtype=np.float32)
            fmap = None
            if add_freq and len(vc) >= 12 and f"{c}__freq" not in Xf.columns:
                fmap = {str(k): float(v) for k, v in (vc / max(1, len(sf))).to_dict().items()}
                of[f"{c}__freq"] = sf.map(fmap).fillna(0.0).to_numpy(dtype=np.float32)
                ov[f"{c}__freq"] = sv.map(fmap).fillna(0.0).to_numpy(dtype=np.float32)
                ot[f"{c}__freq"] = st.map(fmap).fillna(0.0).to_numpy(dtype=np.float32)
            maps[c] = (cmap, fmap)
        else:
            of[c] = _to_float32_safe(Xf[c])
            ov[c] = _to_float32_safe(Xv[c])
            ot[c] = _to_float32_safe(Xt[c])
    if enc_maps_out is not None:
        enc_maps_out.clear()
        enc_maps_out.update(maps)
    return pd.DataFrame(of), pd.DataFrame(ov), pd.DataFrame(ot), cat_cols


def apply_numeric_freq_state(
    X_c: pd.DataFrame,
    enc_maps: dict[str, tuple[dict[str, float], dict[str, float] | None]],
) -> pd.DataFrame:
    """Apply serialized ordinal + frequency maps to query rows."""
    out: dict[str, Any] = {}
    for c in X_c.columns:
        if c in enc_maps:
            cmap, fmap = enc_maps[c]
            st = _cat_series_as_pd_str(X_c[c])
            out[c] = st.map(cmap).fillna(-1.0).to_numpy(dtype=np.float32)
            if fmap is not None and f"{c}__freq" not in X_c.columns:
                out[f"{c}__freq"] = st.map(fmap).fillna(0.0).to_numpy(dtype=np.float32)
        else:
            out[c] = _to_float32_safe(X_c[c])
    return pd.DataFrame(out, index=range(len(X_c)))


def _causal_expanding_te(
    s: pd.Series,
    y_arr: np.ndarray,
    time_order: np.ndarray,
    prior: float,
    smooth: float,
) -> np.ndarray:
    """Strictly past-only expanding smoothed target encoding (zero future, zero tied-time, zero missing-time leakage)."""
    n = len(s)
    t_arr = np.asarray(time_order, dtype=np.float64)
    vals = s.to_numpy()
    te = np.full(n, prior, dtype=np.float32)
    fin_idx = np.where(np.isfinite(t_arr))[0]
    if len(fin_idx) == 0:
        return te
    order = fin_idx[np.argsort(t_arr[fin_idx], kind="mergesort")]
    m = len(order)
    past_sum = 0.0
    sum_map: dict[Any, float] = {}
    cnt_map: dict[Any, int] = {}
    pos = 0
    while pos < m:
        t_cur = t_arr[order[pos]]
        end = pos + 1
        while end < m and t_arr[order[end]] == t_cur:
            end += 1
        batch = order[pos:end]
        # The smoothing prior must also exclude the current timestamp and future.
        prior_t = past_sum / pos if pos else prior
        for idx in batch:
            k = vals[idx]
            c_prev = cnt_map.get(k, 0)
            s_prev = sum_map.get(k, 0.0)
            te[idx] = np.float32((s_prev + smooth * prior_t) / (c_prev + smooth))
        for idx in batch:
            k = vals[idx]
            cnt_map[k] = cnt_map.get(k, 0) + 1
            sum_map[k] = sum_map.get(k, 0.0) + float(y_arr[idx])
        past_sum += float(np.sum(y_arr[batch]))
        pos = end
    return te


def build_gm_features(
    Xf: pd.DataFrame,
    yf: np.ndarray,
    Xv: pd.DataFrame,
    Xt: pd.DataFrame,
    kind: str,
    n_cls: int,
    *,
    smooth: float = 15.0,
    seed: int = 42,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    gm_state_out: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Leak-free fold-local OOF Target Encoding + Frequency Encoding + lin__oof for GBDTs.

    Respects `groups` (StratifiedGroupKFold / GroupKFold) and `time_order` (causal past-only
    expanding TE + expanding-window CV) when supplied. Optionally populates `gm_state_out` for
    zero-refit millisecond serving in `apply_gm_state()`.
    """
    of, ov, ot = {}, {}, {}
    cat_cols: list[str] = []
    n_tr = len(Xf)
    n_splits = 5 if n_tr >= 200 else 3
    cat_levels: dict[str, list[str]] = {}
    freq_maps: dict[str, dict[str, float]] = {}
    te_maps: dict[str, tuple[dict[str, float], float]] = {}
    mcte_maps: dict[str, list[tuple[dict[str, float], float]]] = {}
    lin_state: dict[str, Any] | None = None

    use_causal_time = (time_order is not None) and (groups is None) and len(time_order) == n_tr
    te_splits: list[tuple[np.ndarray, np.ndarray]] | None = None
    if (not use_causal_time) and kind in ("binary", "regression") and n_tr >= 80:
        te_splits, _ = make_cv_splits(
            n_tr, yf, kind, max(2, n_cls), n_splits, groups=groups, time_order=time_order, seed=seed,
        )

    for c in Xf.columns:
        if _is_cat_series(Xf[c]):
            cat_cols.append(c)
            sf = _cat_series_as_pd_str(Xf[c])
            sv = _cat_series_as_pd_str(Xv[c])
            st = _cat_series_as_pd_str(Xt[c])
            vc = sf.value_counts()
            cats = pd.Index(vc.index)
            cat_levels[c] = [str(x) for x in vc.index.tolist()]
            of[c] = pd.Categorical(sf, categories=cats)
            ov[c] = pd.Categorical(sv, categories=cats)
            ot[c] = pd.Categorical(st, categories=cats)
            fmap = {str(k): float(v) for k, v in (vc / max(1, len(sf))).to_dict().items()}
            freq_maps[c] = fmap
            of[f"{c}__freq"] = sf.map(fmap).fillna(0.0).to_numpy(dtype=np.float32)
            ov[f"{c}__freq"] = sv.map(fmap).fillna(0.0).to_numpy(dtype=np.float32)
            ot[f"{c}__freq"] = st.map(fmap).fillna(0.0).to_numpy(dtype=np.float32)
            if len(vc) >= 4 and kind in ("binary", "regression") and n_tr >= 80:
                yf_arr = np.asarray(yf, dtype=np.float64)
                prior = float(np.mean(yf_arr))
                # NaN for uncovered cold-start rows avoids injecting a 0.0 cliff on expanding/holdout splits
                cold_prior = float("nan")
                if use_causal_time and time_order is not None:
                    te_f = _causal_expanding_te(sf, yf_arr, time_order, cold_prior, smooth)
                else:
                    te_f = np.full(n_tr, cold_prior, dtype=np.float32)
                    for tr_i, va_i in (te_splits or []):
                        sub = pd.DataFrame({"k": sf.iloc[tr_i].values, "y": yf_arr[tr_i]})
                        grp = sub.groupby("k")["y"].agg(["sum", "count"])
                        prior_f = float(np.mean(yf_arr[tr_i]))
                        enc = (grp["sum"] + smooth * prior_f) / (grp["count"] + smooth)
                        te_f[va_i] = sf.iloc[va_i].map(enc).fillna(prior_f).to_numpy(dtype=np.float32)
                grp_all = pd.DataFrame({"k": sf.values, "y": yf_arr}).groupby("k")["y"].agg(["sum", "count"])
                enc_all = (grp_all["sum"] + smooth * prior) / (grp_all["count"] + smooth)
                te_maps[c] = ({str(k): float(v) for k, v in enc_all.to_dict().items()}, prior)
                of[f"{c}__te"] = te_f
                ov[f"{c}__te"] = sv.map(enc_all).fillna(prior).to_numpy(dtype=np.float32)
                ot[f"{c}__te"] = st.map(enc_all).fillna(prior).to_numpy(dtype=np.float32)
        else:
            of[c] = _to_float32_safe(Xf[c])
            ov[c] = _to_float32_safe(Xv[c])
            ot[c] = _to_float32_safe(Xt[c])

    # Multiclass OOF smoothed Target Encoding P(y=k | cat) for GBDTs ONLY (top-10 cats, 3<=C<=10)
    if kind == "multiclass" and 3 <= n_cls <= 10 and n_tr >= 120 and cat_cols:
        try:
            yi = np.asarray(yf, dtype=np.int64)
            cnts_mc = np.bincount(yi, minlength=n_cls)
            if int(cnts_mc.min()) >= 5:
                mc_cats = sorted(
                    [(int(Xf[c].nunique(dropna=True)), c) for c in cat_cols if int(Xf[c].nunique(dropna=True)) >= 4],
                    reverse=True,
                )[:10]
                if mc_cats:
                    yoh = np.eye(n_cls, dtype=np.float64)[yi]
                    priors = yoh.mean(axis=0)
                    sp_mc = (
                        []
                        if use_causal_time
                        else make_cv_splits(n_tr, yi, "multiclass", n_cls, 5, groups=groups, time_order=time_order, seed=seed)[0]
                    )
                    col_nms = [f"__c{k}" for k in range(n_cls)]
                    for _, c in mc_cats:
                        sf = _cat_series_as_pd_str(Xf[c])
                        sv = _cat_series_as_pd_str(Xv[c])
                        st = _cat_series_as_pd_str(Xt[c])
                        oof_mc = np.full((n_tr, n_cls), np.nan, dtype=np.float32)
                        if use_causal_time and time_order is not None:
                            for k in range(n_cls):
                                oof_mc[:, k] = _causal_expanding_te(sf, yoh[:, k], time_order, float("nan"), smooth)
                        else:
                            for tr_i, va_i in sp_mc:
                                fold_priors = yoh[tr_i].mean(axis=0)
                                sub_mc = pd.DataFrame(yoh[tr_i], columns=col_nms)
                                sub_mc["k"] = sf.iloc[tr_i].values
                                grp_mc = sub_mc.groupby("k").agg(["sum", "count"])
                                for k in range(n_cls):
                                    enc_mc = (grp_mc[(col_nms[k], "sum")] + smooth * fold_priors[k]) / (grp_mc[(col_nms[k], "count")] + smooth)
                                    oof_mc[va_i, k] = sf.iloc[va_i].map(enc_mc).fillna(fold_priors[k]).to_numpy(dtype=np.float32)
                        full_mc = pd.DataFrame(yoh, columns=col_nms)
                        full_mc["k"] = sf.values
                        ga_mc = full_mc.groupby("k").agg(["sum", "count"])
                        mc_list: list[tuple[dict[str, float], float]] = []
                        for k in range(n_cls):
                            ea_mc = (ga_mc[(col_nms[k], "sum")] + smooth * priors[k]) / (ga_mc[(col_nms[k], "count")] + smooth)
                            mc_list.append(({str(key): float(val) for key, val in ea_mc.to_dict().items()}, float(priors[k])))
                            of[f"{c}__mcte{k}"] = oof_mc[:, k]
                            ov[f"{c}__mcte{k}"] = sv.map(ea_mc).fillna(priors[k]).to_numpy(dtype=np.float32)
                            ot[f"{c}__mcte{k}"] = st.map(ea_mc).fillna(priors[k]).to_numpy(dtype=np.float32)
                        mcte_maps[c] = mc_list
        except Exception:
            pass

    # Leak-free OOF global linear hyperplane feature (lin__oof) for GBDTs ONLY
    df_f, df_v, df_t = pd.DataFrame(of), pd.DataFrame(ov), pd.DataFrame(ot)
    num_lin = [
        c for c in Xf.columns
        if c in df_f.columns and not _is_cat_series(Xf[c]) and not _is_target_or_meta_col(c)
    ]
    if len(num_lin) >= 2 and n_tr >= 120 and kind in ("binary", "regression"):
        try:
            from sklearn.linear_model import LogisticRegression, Ridge
            from sklearn.preprocessing import RobustScaler
            Af = df_f[num_lin].to_numpy(dtype=np.float64)
            Av = df_v[num_lin].to_numpy(dtype=np.float64)
            At = df_t[num_lin].to_numpy(dtype=np.float64)
            med = np.nanmedian(Af, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            Af = np.where(np.isfinite(Af), Af, med)
            Av = np.where(np.isfinite(Av), Av, med)
            At = np.where(np.isfinite(At), At, med)
            if np.all(np.isfinite(Af)):
                fit_sub = Af[np.random.default_rng(seed).choice(len(Af), 15_000, replace=False)] if len(Af) > 15_000 else Af
                sc_l = RobustScaler().fit(fit_sub)
                Sf = np.clip(sc_l.transform(Af), -10.0, 10.0)
                Sv = np.clip(sc_l.transform(Av), -10.0, 10.0)
                St = np.clip(sc_l.transform(At), -10.0, 10.0)
                lin_sp, _ = make_cv_splits(
                    n_tr, yf, kind, max(2, n_cls), 3, groups=groups, time_order=time_order, seed=seed,
                )
                if kind == "regression":
                    oof_l = np.full(n_tr, np.nan, dtype=np.float32)
                    covered = np.zeros(n_tr, dtype=bool)
                    for ti, vi in lin_sp:
                        oof_l[vi] = Ridge(alpha=10.0).fit(Sf[ti], yf[ti]).predict(Sf[vi]).astype(np.float32)
                        covered[vi] = True
                    lr = Ridge(alpha=10.0).fit(Sf, yf)
                    lv, lt = lr.predict(Sv).astype(np.float32), lr.predict(St).astype(np.float32)
                    if covered.any() and np.all(np.isfinite(oof_l[covered])) and np.all(np.isfinite(lv)) and np.all(np.isfinite(lt)):
                        df_f["lin__oof"], df_v["lin__oof"], df_t["lin__oof"] = oof_l, lv, lt
                        lin_state = {"kind": "regression", "cols": list(num_lin), "med": med, "scaler": sc_l, "model": lr}
                elif int(np.bincount(yf.astype(int), minlength=2).min()) >= 3:
                    oof_l = np.full(n_tr, np.nan, dtype=np.float32)
                    covered = np.zeros(n_tr, dtype=bool)
                    for ti, vi in lin_sp:
                        if len(np.unique(yf[ti])) >= 2:
                            oof_l[vi] = LogisticRegression(C=0.5, max_iter=300).fit(Sf[ti], yf[ti]).decision_function(Sf[vi]).astype(np.float32)
                            covered[vi] = True
                    lr = LogisticRegression(C=0.5, max_iter=300).fit(Sf, yf)
                    lv, lt = lr.decision_function(Sv).astype(np.float32), lr.decision_function(St).astype(np.float32)
                    if covered.any() and np.all(np.isfinite(oof_l[covered])) and np.all(np.isfinite(lv)) and np.all(np.isfinite(lt)):
                        df_f["lin__oof"], df_v["lin__oof"], df_t["lin__oof"] = oof_l, lv, lt
                        lin_state = {"kind": "binary", "cols": list(num_lin), "med": med, "scaler": sc_l, "model": lr}
        except Exception:
            pass
    if gm_state_out is not None:
        gm_state_out.clear()
        gm_state_out.update({
            "cat_levels": cat_levels,
            "freq_maps": freq_maps,
            "te_maps": te_maps,
            "mcte_maps": mcte_maps,
            "lin_state": lin_state,
            "raw_cols": [c for c in Xf.columns if c in df_f.columns],
            "gm_cols": list(df_f.columns),
        })
    return df_f, df_v, df_t, cat_cols


def apply_gm_state(Xc: pd.DataFrame, gm_state: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply serialized `build_gm_features` state to query rows in milliseconds (zero refit)."""
    cat_levels: dict[str, list[str]] = gm_state.get("cat_levels") or {}
    freq_maps: dict[str, dict[str, float]] = gm_state.get("freq_maps") or {}
    te_maps: dict[str, tuple[dict[str, float], float]] = gm_state.get("te_maps") or {}
    mcte_maps: dict[str, list[tuple[dict[str, float], float]]] = gm_state.get("mcte_maps") or {}
    lin_state: dict[str, Any] | None = gm_state.get("lin_state")
    raw_cols: list[str] = list(gm_state.get("raw_cols") or [])
    gm_cols: list[str] = list(gm_state.get("gm_cols") or [])

    out: dict[str, Any] = {}
    if len(Xc) == 0:
        empty_gm = pd.DataFrame({
            c: (pd.Categorical([], categories=pd.Index(cat_levels[c])) if c in cat_levels else pd.Series([], dtype=np.float32))
            for c in gm_cols
        })
        empty_r = empty_gm[[c for c in raw_cols if c in empty_gm.columns]]
        return empty_r, empty_gm
    for c in raw_cols:
        s_in = Xc[c] if c in Xc.columns else pd.Series([np.nan] * len(Xc))
        if c in cat_levels:
            st = _cat_series_as_pd_str(s_in)
            out[c] = pd.Categorical(st, categories=pd.Index(cat_levels[c]))
            out[f"{c}__freq"] = st.map(freq_maps[c]).fillna(0.0).to_numpy(dtype=np.float32)
            if c in te_maps:
                tm, prior = te_maps[c]
                out[f"{c}__te"] = st.map(tm).fillna(prior).to_numpy(dtype=np.float32)
            if c in mcte_maps:
                for k, (tm_k, pr_k) in enumerate(mcte_maps[c]):
                    out[f"{c}__mcte{k}"] = st.map(tm_k).fillna(pr_k).to_numpy(dtype=np.float32)
        else:
            out[c] = _to_float32_safe(s_in)
    df_gm = pd.DataFrame(out)
    if lin_state is not None and "lin__oof" in gm_cols:
        lcols = lin_state["cols"]
        A = np.column_stack([
            pd.to_numeric(df_gm[c], errors="coerce").to_numpy(dtype=np.float64) if c in df_gm.columns else np.full(len(df_gm), np.nan)
            for c in lcols
        ])
        A = np.where(np.isfinite(A), A, lin_state["med"])
        S = np.clip(lin_state["scaler"].transform(A), -10.0, 10.0)
        mdl = lin_state["model"]
        pred_l = mdl.predict(S) if lin_state["kind"] == "regression" else mdl.decision_function(S)
        df_gm["lin__oof"] = np.asarray(pred_l, dtype=np.float32)
    for col in gm_cols:
        if col not in df_gm.columns:
            df_gm[col] = np.float32(0.0)
    df_gm = df_gm[gm_cols]
    df_r = df_gm[[c for c in raw_cols if c in df_gm.columns]]
    return df_r, df_gm


def select_top_cols(
    Xf: pd.DataFrame,
    yf: np.ndarray,
    Xv: pd.DataFrame,
    Xt: pd.DataFrame,
    max_cols: int,
    kind: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if Xf.shape[1] <= max_cols:
        return Xf, Xv, Xt
    scores: np.ndarray | None = None
    try:
        import lightgbm as lgb
        n = len(Xf)
        if n >= 40:
            sub_n = min(n, 15_000)
            if sub_n < n:
                idx = np.random.default_rng(42).choice(n, size=sub_n, replace=False)
                Xs = Xf.iloc[idx]
                ys = yf[idx]
            else:
                Xs, ys = Xf, yf
            A = Xs.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
            kw_s = dict(
                n_estimators=80, learning_rate=0.08, num_leaves=31,
                min_child_samples=max(5, min(25, len(A) // 40)),
                subsample=0.85, colsample_bytree=0.75, random_state=42, n_jobs=4, verbose=-1,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if kind == "regression":
                    m = lgb.LGBMRegressor(objective="regression", **kw_s).fit(A, ys)
                else:
                    yi = np.asarray(ys, dtype=np.int64)
                    uniq, yi_d = np.unique(yi, return_inverse=True)
                    if len(uniq) == 2:
                        m = lgb.LGBMClassifier(objective="binary", **kw_s).fit(A, yi_d)
                    elif len(uniq) > 2:
                        m = lgb.LGBMClassifier(objective="multiclass", num_class=len(uniq), **kw_s).fit(A, yi_d)
                    else:
                        m = None
            if m is not None:
                imps = np.asarray(m.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
                if imps.shape == (Xf.shape[1],) and float(np.sum(imps)) > 0.0:
                    scores = imps
    except Exception:
        scores = None

    if scores is None:
        from sklearn.feature_selection import f_classif, f_regression
        num_df = Xf.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        vals = num_df.fillna(num_df.median()).fillna(0.0).to_numpy(dtype=np.float32)
        fn = f_regression if kind == "regression" else f_classif
        scores, _ = fn(vals, yf)
    scores = np.where(np.isfinite(scores), scores, 0.0)
    top = sorted(np.argsort(-scores)[:max_cols].tolist())
    cols = [Xf.columns[i] for i in top]
    return Xf[cols], Xv[cols], Xt[cols]


# ======================================================================
# 2. Zero-Dependency Offline Dense Text Embeddings (all-MiniLM-L6-v2)
# ======================================================================

def detect_free_text_cols(df: pd.DataFrame, exclude: Iterable[str] = ()) -> list[str]:
    excl = set(exclude)
    out: list[str] = []
    for c in df.columns:
        if c in excl:
            continue
        s = df[c]
        if not (s.dtype == object or isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(s)):
            continue
        vals = s.dropna().astype(str)
        vals = vals[vals != "__MISS__"]
        if len(vals) < 20 or int(vals.nunique()) < 20:
            continue
        samp = vals.head(500)
        # Skip ISO date strings so raw-table checks never misclassify date columns as prose
        if sum(1 for v in samp.head(64) if _DATE_VAL_RE.match(v)) >= int(0.75 * min(64, len(samp))):
            continue
        if float(samp.str.len().median()) >= 11.0 or float(samp.str.split().str.len().mean()) >= 1.75:
            out.append(c)
    return out


class _WordPieceTokenizer:
    """Minimal lowercase accent-normalized BERT WordPiece tokenizer matching vocab.txt."""

    def __init__(self, vocab_path: Path, max_len: int = 256):
        vocab = {}
        with open(vocab_path, "r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                vocab[line.rstrip("\r\n")] = i
        self.vocab = vocab
        self.cls_id = vocab.get("[CLS]", 101)
        self.sep_id = vocab.get("[SEP]", 102)
        self.unk_id = vocab.get("[UNK]", 100)
        self.pad_id = vocab.get("[PAD]", 0)
        self.max_len = max_len

    @staticmethod
    def _clean_lower(txt: str) -> str:
        norm = unicodedata.normalize("NFD", str(txt).lower())
        return "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")

    def encode_batch(self, texts: list[str], max_len: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        lim = int(max_len) if max_len is not None else int(self.max_len)
        n = len(texts)
        ids = np.full((n, lim), self.pad_id, dtype=np.int64)
        mask = np.zeros((n, lim), dtype=np.int64)
        char_cap = max(512, lim * 8)
        max_used = 2
        for i, txt in enumerate(texts):
            toks = [self.cls_id]
            for word in _WORD_RE.findall(self._clean_lower(txt)[:char_cap]):
                if len(toks) >= lim - 1:
                    break
                if word in self.vocab:
                    toks.append(self.vocab[word])
                    continue
                start = 0
                w_toks: list[int] = []
                bad = False
                wl = len(word)
                while start < wl:
                    end = wl
                    cur = None
                    while start < end:
                        sub = word[start:end] if start == 0 else "##" + word[start:end]
                        tid = self.vocab.get(sub)
                        if tid is not None:
                            cur = tid
                            break
                        end -= 1
                    if cur is None:
                        bad = True
                        break
                    w_toks.append(cur)
                    start = end
                toks.extend([self.unk_id] if bad else w_toks)
            toks = toks[: lim - 1] + [self.sep_id]
            L = len(toks)
            if L > max_used:
                max_used = L
            ids[i, :L] = toks
            mask[i, :L] = 1
        return ids[:, :max_used], mask[:, :max_used]


def _load_minilm(model_dir: Path, device: str = "cpu") -> tuple[_WordPieceTokenizer, Any, str]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load_file

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    max_pos = int(cfg.get("max_position_embeddings", 512))
    key = f"{model_dir.resolve()}::{device}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    tok = _WordPieceTokenizer(model_dir / "vocab.txt", max_len=min(512, max_pos))
    sd = load_file(str(model_dir / "model.safetensors"))

    class _MiniLM(nn.Module):
        def __init__(self, c: dict):
            super().__init__()
            h = c["hidden_size"]
            self.n_heads = c["num_attention_heads"]
            self.hd = h // self.n_heads
            self.n_layers = c["num_hidden_layers"]
            self.word_emb = nn.Embedding(c["vocab_size"], h)
            self.pos_emb = nn.Embedding(c["max_position_embeddings"], h)
            self.type_emb = nn.Embedding(c["type_vocab_size"], h)
            self.emb_ln = nn.LayerNorm(h, eps=c["layer_norm_eps"])
            self.layers = nn.ModuleList([
                nn.ModuleDict({
                    "q": nn.Linear(h, h), "k": nn.Linear(h, h), "v": nn.Linear(h, h),
                    "ao": nn.Linear(h, h), "aln": nn.LayerNorm(h, eps=c["layer_norm_eps"]),
                    "fi": nn.Linear(h, c["intermediate_size"]), "fo": nn.Linear(c["intermediate_size"], h),
                    "fln": nn.LayerNorm(h, eps=c["layer_norm_eps"]),
                }) for _ in range(self.n_layers)
            ])

        def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            B, L = ids.shape
            pos = torch.arange(L, device=ids.device).unsqueeze(0).expand(B, L)
            x = self.emb_ln(self.word_emb(ids) + self.pos_emb(pos) + self.type_emb(torch.zeros_like(ids)))
            amask = (1.0 - mask[:, None, None, :].float()) * -1e4
            for ly in self.layers:
                q = ly["q"](x).view(B, L, self.n_heads, self.hd).transpose(1, 2)
                k = ly["k"](x).view(B, L, self.n_heads, self.hd).transpose(1, 2)
                v = ly["v"](x).view(B, L, self.n_heads, self.hd).transpose(1, 2)
                att = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hd) + amask, dim=-1)
                ctx = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, L, -1)
                x = ly["aln"](x + ly["ao"](ctx))
                x = ly["fln"](x + ly["fo"](F.gelu(ly["fi"](x))))
            m = mask.unsqueeze(-1).float()
            pooled = (x * m).sum(dim=1) / torch.clamp(m.sum(dim=1), min=1e-6)
            return F.normalize(pooled, p=2, dim=-1)

    m = _MiniLM(cfg)
    own = {
        "word_emb.weight": sd["embeddings.word_embeddings.weight"],
        "pos_emb.weight": sd["embeddings.position_embeddings.weight"],
        "type_emb.weight": sd["embeddings.token_type_embeddings.weight"],
        "emb_ln.weight": sd["embeddings.LayerNorm.weight"],
        "emb_ln.bias": sd["embeddings.LayerNorm.bias"],
    }
    for i in range(cfg["num_hidden_layers"]):
        p, q = f"encoder.layer.{i}", f"layers.{i}"
        for dst, src in (
            ("q", "attention.self.query"), ("k", "attention.self.key"), ("v", "attention.self.value"),
            ("ao", "attention.output.dense"), ("aln", "attention.output.LayerNorm"),
            ("fi", "intermediate.dense"), ("fo", "output.dense"), ("fln", "output.LayerNorm"),
        ):
            own[f"{q}.{dst}.weight"] = sd[f"{p}.{src}.weight"]
            own[f"{q}.{dst}.bias"] = sd[f"{p}.{src}.bias"]
    m.load_state_dict(own, strict=True)
    m.eval().to(device)
    _MODEL_CACHE[key] = (tok, m, device)
    return _MODEL_CACHE[key]


def encode_unique_minilm(
    texts: list[str],
    model_dir: Path,
    *,
    device: str = "cpu",
    batch_size: int = 128,
    max_len: int = 256,
) -> np.ndarray:
    import torch

    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    eff_len = max(32, min(int(max_len), 512))
    tok, model, dev = _load_minilm(model_dir, device=device)
    eff_len = min(eff_len, int(tok.max_len))
    eff_bs = min(batch_size, 64 if eff_len >= 256 and dev == "cpu" else batch_size)
    outs = []
    with torch.no_grad():
        for st in range(0, len(texts), eff_bs):
            ids_np, mask_np = tok.encode_batch(texts[st: st + eff_bs], max_len=eff_len)
            emb = model(torch.from_numpy(ids_np).to(dev), torch.from_numpy(mask_np).to(dev)).float().cpu().numpy()
            outs.append(emb)
    return np.vstack(outs) if outs else np.zeros((0, 384), dtype=np.float32)


def add_dense_text_features(
    Xf: pd.DataFrame,
    Xv: pd.DataFrame,
    Xt: pd.DataFrame,
    text_cols: list[str],
    *,
    y_fit: np.ndarray | None = None,
    kind: str = "regression",
    n_classes: int | None = None,
    model_dir: Path | None = None,
    n_dense_dims: int = 12,
    device: str = "cpu",
    max_unique: int = 20_000,
    min_probe_gain: float = 0.005,
    max_len: int = 256,
    seed: int = 42,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    text_state_out: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Append leak-free dense MiniLM-L6-v2 (up to 256 tokens) + char TF-IDF features gated by group/time-safe probe."""
    if not text_cols:
        return Xf, Xv, Xt

    from scipy.sparse import csr_matrix, hstack as sp_hstack
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression, Ridge

    default_dir = Path(__file__).resolve().parent / "weights" / "simple" / "text_encoder" / "all-MiniLM-L6-v2"
    mdir = model_dir or default_dir
    use_minilm = mdir.is_dir() and (mdir / "model.safetensors").exists() and (mdir / "vocab.txt").exists()

    add_f, add_v, add_t = {}, {}, {}
    col_states: list[dict[str, Any]] = []
    for c in text_cols:
        if c not in Xf.columns:
            continue
        sf = Xf[c].astype("string").fillna("").astype(str)
        sv = Xv[c].astype("string").fillna("").astype(str)
        st = Xt[c].astype("string").fillna("").astype(str)

        mats_f, mats_v, mats_t = [], [], []
        vec_fit = None
        try:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=6000, sublinear_tf=True)
            Mf = vec.fit_transform(sf.tolist())
            Mv = vec.transform(sv.tolist())
            Mt = vec.transform(st.tolist())
            if Mf.shape[1] >= 4:
                vec_fit = vec
                mats_f.append(Mf); mats_v.append(Mv); mats_t.append(Mt)
        except Exception:
            pass

        Ef = Ev = Et = None
        used_minilm_col = False
        # Choose column token cap deterministically from TRAINING texts only (guarantees B=1 == B=N parity)
        tr_lens = sf.iloc[: min(len(sf), 1000)].str.len().to_numpy(dtype=np.float64)
        p90_tr = float(np.percentile(tr_lens, 90)) if len(tr_lens) else 0.0
        col_max_len = min(int(max_len), 256) if (device == "cuda" or p90_tr >= 180.0) else min(int(max_len), 128)
        if use_minilm:
            try:
                uniq_fit = list(dict.fromkeys(sf.tolist()))
                if len(uniq_fit) <= max_unique:
                    uniq_all = list(dict.fromkeys(sf.tolist() + sv.tolist() + st.tolist()))
                    emb_all = encode_unique_minilm(uniq_all, mdir, device=device, batch_size=128, max_len=col_max_len)
                    idx_map = {u: i for i, u in enumerate(uniq_all)}
                    Ef = emb_all[[idx_map[x] for x in sf.tolist()]]
                    Ev = emb_all[[idx_map[x] for x in sv.tolist()]]
                    Et = emb_all[[idx_map[x] for x in st.tolist()]]
                    mats_f.append(csr_matrix(Ef)); mats_v.append(csr_matrix(Ev)); mats_t.append(csr_matrix(Et))
                    used_minilm_col = True
            except Exception:
                pass

        if not mats_f:
            continue

        if y_fit is not None and len(y_fit) >= 80:
            probe_ran = False
            try:
                Xf_sp = sp_hstack(mats_f, format="csr")
                Xv_sp = sp_hstack(mats_v, format="csr")
                Xt_sp = sp_hstack(mats_t, format="csr")
                n_splits = 5 if len(y_fit) >= 200 else 3
                if kind == "regression":
                    yf_a = np.asarray(y_fit, dtype=np.float64)
                    sp_txt, _ = make_cv_splits(
                        len(yf_a), yf_a, "regression", 0, n_splits, groups=groups, time_order=time_order, seed=seed,
                    )
                    oof_p = np.full(len(yf_a), np.nan, dtype=np.float32)
                    oof_dummy = np.full(len(yf_a), np.nan, dtype=np.float64)
                    covered = np.zeros(len(yf_a), dtype=bool)
                    vp = np.zeros(len(Xv), dtype=np.float32)
                    tp = np.zeros(len(Xt), dtype=np.float32)
                    probes = []
                    for tr_i, va_i in sp_txt:
                        prb = Ridge(alpha=5.0).fit(Xf_sp[tr_i], yf_a[tr_i])
                        oof_p[va_i] = prb.predict(Xf_sp[va_i])
                        oof_dummy[va_i] = float(np.mean(yf_a[tr_i]))
                        covered[va_i] = True
                        vp += prb.predict(Xv_sp) / len(sp_txt)
                        tp += prb.predict(Xt_sp) / len(sp_txt)
                        probes.append(prb)
                    if covered.any():
                        probe_ran = True
                        base_e = float(root_mean_squared_error(yf_a[covered], oof_dummy[covered]))
                        probe_e = float(root_mean_squared_error(yf_a[covered], oof_p[covered]))
                        if (base_e - probe_e) / max(1e-12, base_e) >= min_probe_gain:
                            if time_order is not None:
                                prb_full = Ridge(alpha=5.0).fit(Xf_sp, yf_a)
                                vp = prb_full.predict(Xv_sp).astype(np.float32)
                                tp = prb_full.predict(Xt_sp).astype(np.float32)
                                probes = [prb_full]
                            add_f[f"{c}__txt_probe"], add_v[f"{c}__txt_probe"], add_t[f"{c}__txt_probe"] = oof_p, vp, tp
                            col_states.append({
                                "col": c, "mode": "probe_reg", "vec": vec_fit, "use_minilm": used_minilm_col,
                                "max_len": col_max_len, "probes": probes,
                            })
                else:
                    yi = np.asarray(y_fit, dtype=np.int64)
                    n_cls = (
                        int(n_classes)
                        if (n_classes is not None and int(n_classes) >= 2)
                        else (int(yi.max()) + 1 if (len(yi) and int(yi.min()) >= 0) else 0)
                    )
                    cnts = np.bincount(yi, minlength=max(2, n_cls)) if n_cls >= 2 else np.zeros(2, dtype=np.int64)
                    pos_cnts = cnts[cnts > 0]
                    if n_cls >= 2 and len(pos_cnts) >= 2 and int(pos_cnts.min()) >= min(3, n_splits):
                        sp_txt, _ = make_cv_splits(
                            len(yi), yi, "binary" if n_cls == 2 else "multiclass", n_cls, n_splits,
                            groups=groups, time_order=time_order, seed=seed,
                        )
                        oof_p = np.full((len(yi), n_cls), np.nan, dtype=np.float32)
                        oof_dummy = np.full((len(yi), n_cls), 1.0 / n_cls, dtype=np.float64)
                        covered = np.zeros(len(yi), dtype=bool)
                        vp = np.zeros((len(Xv), n_cls), dtype=np.float32)
                        tp = np.zeros((len(Xt), n_cls), dtype=np.float32)
                        probes = []
                        for tr_i, va_i in sp_txt:
                            if len(np.unique(yi[tr_i])) < 2:
                                continue
                            prb = LogisticRegression(C=0.5, max_iter=300).fit(Xf_sp[tr_i], yi[tr_i])
                            cls_i = np.asarray(prb.classes_, dtype=np.int64)
                            pv_f = np.zeros((len(va_i), n_cls), dtype=np.float32)
                            pv_f[:, cls_i] = prb.predict_proba(Xf_sp[va_i])
                            vv_f = np.zeros((len(Xv), n_cls), dtype=np.float32)
                            vv_f[:, cls_i] = prb.predict_proba(Xv_sp)
                            tv_f = np.zeros((len(Xt), n_cls), dtype=np.float32)
                            tv_f[:, cls_i] = prb.predict_proba(Xt_sp)
                            oof_p[va_i] = pv_f
                            cnt_tr = np.bincount(yi[tr_i], minlength=n_cls).astype(np.float64)
                            oof_dummy[va_i] = cnt_tr / max(1.0, float(cnt_tr.sum()))
                            covered[va_i] = True
                            vp += vv_f
                            tp += tv_f
                            probes.append(prb)
                        if probes and covered.any():
                            probe_ran = True
                            vp /= len(probes); tp /= len(probes)
                            base_e = float(log_loss(yi[covered], np.clip(oof_dummy[covered], 1e-9, 1.0), labels=list(range(n_cls))))
                            probe_e = float(log_loss(yi[covered], np.clip(oof_p[covered], 1e-9, 1.0), labels=list(range(n_cls))))
                            if (base_e - probe_e) / max(1e-12, base_e) >= min_probe_gain:
                                if time_order is not None and len(np.unique(yi)) >= 2:
                                    prb_full = LogisticRegression(C=0.5, max_iter=300).fit(Xf_sp, yi)
                                    cls_f = np.asarray(prb_full.classes_, dtype=np.int64)
                                    vp = np.zeros((len(Xv), n_cls), dtype=np.float32)
                                    vp[:, cls_f] = prb_full.predict_proba(Xv_sp)
                                    tp = np.zeros((len(Xt), n_cls), dtype=np.float32)
                                    tp[:, cls_f] = prb_full.predict_proba(Xt_sp)
                                    probes = [prb_full]
                                out_js = [1] if n_cls == 2 else list(range(n_cls))
                                for j in out_js:
                                    add_f[f"{c}__txt_p{j}"], add_v[f"{c}__txt_p{j}"], add_t[f"{c}__txt_p{j}"] = oof_p[:, j], vp[:, j], tp[:, j]
                                col_states.append({
                                    "col": c, "mode": "probe_cls", "vec": vec_fit, "use_minilm": used_minilm_col,
                                    "max_len": col_max_len, "probes": probes, "out_js": out_js, "n_cls": n_cls,
                                })
                if probe_ran:
                    continue
            except Exception:
                pass

        add_f[f"{c}__len"] = sf.str.len().to_numpy(dtype=np.float32)
        add_v[f"{c}__len"] = sv.str.len().to_numpy(dtype=np.float32)
        add_t[f"{c}__len"] = st.str.len().to_numpy(dtype=np.float32)
        svd_fit = None
        if Ef is not None:
            k_dn = min(n_dense_dims, Ef.shape[0] - 1, Ef.shape[1] - 1)
            if k_dn >= 2:
                svd_dn = TruncatedSVD(n_components=k_dn, random_state=seed)
                Df = svd_dn.fit_transform(Ef).astype(np.float32)
                Dv = svd_dn.transform(Ev).astype(np.float32)
                Dt = svd_dn.transform(Et).astype(np.float32)
                svd_fit = svd_dn
                for j in range(k_dn):
                    add_f[f"{c}__emb{j}"], add_v[f"{c}__emb{j}"], add_t[f"{c}__emb{j}"] = Df[:, j], Dv[:, j], Dt[:, j]
        col_states.append({
            "col": c, "mode": "svd", "use_minilm": used_minilm_col and (svd_fit is not None),
            "max_len": col_max_len, "svd": svd_fit,
        })

    if text_state_out is not None:
        text_state_out.clear()
        text_state_out["col_states"] = col_states

    if not add_f:
        return Xf, Xv, Xt
    return (
        pd.concat([Xf.reset_index(drop=True), pd.DataFrame(add_f)], axis=1),
        pd.concat([Xv.reset_index(drop=True), pd.DataFrame(add_v)], axis=1),
        pd.concat([Xt.reset_index(drop=True), pd.DataFrame(add_t)], axis=1),
    )


def apply_text_state(
    Xt: pd.DataFrame,
    text_state: dict[str, Any] | None,
    *,
    model_dir: Path | None = None,
    device: str = "cpu",
) -> pd.DataFrame:
    """Apply serialized dense text probes / SVD to query rows without refitting."""
    if not text_state or not text_state.get("col_states"):
        return Xt
    if len(Xt) == 0:
        empty_cols: dict[str, np.ndarray] = {}
        for st_c in text_state["col_states"]:
            c, mode = st_c["col"], st_c["mode"]
            if mode == "probe_reg":
                empty_cols[f"{c}__txt_probe"] = np.empty(0, dtype=np.float32)
            elif mode == "probe_cls":
                for j in st_c.get("out_js", []):
                    empty_cols[f"{c}__txt_p{j}"] = np.empty(0, dtype=np.float32)
            else:
                empty_cols[f"{c}__len"] = np.empty(0, dtype=np.float32)
                svd = st_c.get("svd")
                if svd is not None:
                    for j in range(int(getattr(svd, "n_components", 0))):
                        empty_cols[f"{c}__emb{j}"] = np.empty(0, dtype=np.float32)
        return pd.concat([Xt.reset_index(drop=True), pd.DataFrame(empty_cols)], axis=1) if empty_cols else Xt
    from scipy.sparse import csr_matrix, hstack as sp_hstack

    default_dir = Path(__file__).resolve().parent / "weights" / "simple" / "text_encoder" / "all-MiniLM-L6-v2"
    mdir = model_dir or default_dir
    has_mdir = mdir.is_dir() and (mdir / "model.safetensors").exists() and (mdir / "vocab.txt").exists()
    add_t: dict[str, np.ndarray] = {}
    for st_c in text_state["col_states"]:
        c = st_c["col"]
        s = Xt[c].astype("string").fillna("").astype(str) if c in Xt.columns else pd.Series([""] * len(Xt), dtype=str)
        mode = st_c["mode"]
        if mode in ("probe_reg", "probe_cls"):
            mats = []
            if st_c.get("vec") is not None:
                mats.append(st_c["vec"].transform(s.tolist()))
            if st_c.get("use_minilm"):
                if has_mdir:
                    uniq = list(dict.fromkeys(s.tolist()))
                    emb = encode_unique_minilm(uniq, mdir, device=device, batch_size=128, max_len=int(st_c.get("max_len", 256)))
                    imap = {u: i for i, u in enumerate(uniq)}
                    mats.append(csr_matrix(emb[[imap[x] for x in s.tolist()]]))
                else:
                    warnings.warn(f"MiniLM weights missing at {mdir}; zero-padding text embeddings.", RuntimeWarning, stacklevel=2)
                    mats.append(csr_matrix(np.zeros((len(Xt), 384), dtype=np.float32)))
            if not mats:
                continue
            X_sp = sp_hstack(mats, format="csr")
            probes = st_c["probes"]
            if mode == "probe_reg":
                add_t[f"{c}__txt_probe"] = np.mean([p.predict(X_sp) for p in probes], axis=0).astype(np.float32)
            else:
                n_cls_s = int(st_c.get("n_cls") or (max(st_c["out_js"]) + 1))
                acc_p = np.zeros((len(Xt), n_cls_s), dtype=np.float64)
                for p in probes:
                    cls_p = np.asarray(p.classes_, dtype=np.int64)
                    acc_p[:, cls_p] += p.predict_proba(X_sp)
                pr = (acc_p / max(1, len(probes))).astype(np.float32)
                for j in st_c["out_js"]:
                    add_t[f"{c}__txt_p{j}"] = pr[:, j]
        else:
            add_t[f"{c}__len"] = s.str.len().to_numpy(dtype=np.float32)
            svd = st_c.get("svd")
            if svd is not None and st_c.get("use_minilm"):
                if has_mdir:
                    uniq = list(dict.fromkeys(s.tolist()))
                    emb = encode_unique_minilm(uniq, mdir, device=device, batch_size=128, max_len=int(st_c.get("max_len", 256)))
                    imap = {u: i for i, u in enumerate(uniq)}
                    Dt = svd.transform(emb[[imap[x] for x in s.tolist()]]).astype(np.float32)
                else:
                    Dt = np.zeros((len(Xt), int(getattr(svd, "n_components", 0))), dtype=np.float32)
                for j in range(Dt.shape[1]):
                    add_t[f"{c}__emb{j}"] = Dt[:, j]
    if not add_t:
        return Xt
    return pd.concat([Xt.reset_index(drop=True), pd.DataFrame(add_t)], axis=1)


# ======================================================================
# 3. Universal OOF-Gated AutoFE (Ratios, Diffs, Products, Group & Row Stats)
# ======================================================================


def _rank_num_cols(Xf: pd.DataFrame, yf: np.ndarray, kind: str, top_k: int = 6) -> list[str]:
    num_cols = [c for c in Xf.columns if not _is_cat_series(Xf[c]) and not str(c).endswith(("__isna", "__freq", "__te"))]
    if len(num_cols) < 2:
        return []
    yv = np.asarray(yf, dtype=np.float64)
    if np.std(yv) <= 0:
        return []
    scored = []
    for c in num_cols:
        v = pd.to_numeric(Xf[c], errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(v)
        if ok.sum() < 20 or np.std(v[ok]) <= 1e-12:
            continue
        if kind == "multiclass":
            vals, yy = v[ok], yv[ok].astype(int)
            mu = float(np.mean(vals))
            ssb = sum(float((yy == cl).sum()) * (float(np.mean(vals[yy == cl])) - mu) ** 2 for cl in np.unique(yy))
            sc = ssb / (float(np.sum((vals - mu) ** 2)) + 1e-12)
        else:
            sc = abs(float(np.corrcoef(v[ok], yv[ok])[0, 1]))
            if not np.isfinite(sc):
                sc = 0.0
        scored.append((sc, c))
    scored.sort(reverse=True)
    return [c for _, c in scored[:top_k]]


def _build_candidates(
    Xf: pd.DataFrame,
    Xv: pd.DataFrame,
    Xt: pd.DataFrame,
    top_num: list[str],
    cat_cols: list[str],
    *,
    max_pairs: int = 5,
    state_out: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    cf: dict[str, np.ndarray] = {}
    cv: dict[str, np.ndarray] = {}
    ct: dict[str, np.ndarray] = {}
    pair_specs: dict[str, tuple[str, str, str, float]] = {}
    grp_specs: dict[str, tuple[str, str, dict[str, float], float]] = {}
    row_state: dict[str, Any] | None = None

    # Sort lexicographically so pair names are rank-invariant across folds & full-fit
    use = sorted(top_num[:max_pairs])
    for i in range(len(use)):
        a = use[i]
        af = pd.to_numeric(Xf[a], errors="coerce").to_numpy(dtype=np.float64)
        av = pd.to_numeric(Xv[a], errors="coerce").to_numpy(dtype=np.float64)
        at = pd.to_numeric(Xt[a], errors="coerce").to_numpy(dtype=np.float64)
        for j in range(i + 1, len(use)):
            b = use[j]
            bf = pd.to_numeric(Xf[b], errors="coerce").to_numpy(dtype=np.float64)
            bv = pd.to_numeric(Xv[b], errors="coerce").to_numpy(dtype=np.float64)
            bt = pd.to_numeric(Xt[b], errors="coerce").to_numpy(dtype=np.float64)
            med_b = float(np.nanmedian(np.abs(bf))) if np.any(np.isfinite(bf)) else 0.0
            eps = max(1e-6, med_b * 1e-3)
            denom_f = np.where(np.abs(bf) < eps, np.sign(bf) * eps + (bf == 0) * eps, bf)
            denom_v = np.where(np.abs(bv) < eps, np.sign(bv) * eps + (bv == 0) * eps, bv)
            denom_t = np.where(np.abs(bt) < eps, np.sign(bt) * eps + (bt == 0) * eps, bt)
            cf[f"af__{a}_div_{b}"] = np.clip(af / denom_f, -1e6, 1e6).astype(np.float32)
            cv[f"af__{a}_div_{b}"] = np.clip(av / denom_v, -1e6, 1e6).astype(np.float32)
            ct[f"af__{a}_div_{b}"] = np.clip(at / denom_t, -1e6, 1e6).astype(np.float32)
            pair_specs[f"af__{a}_div_{b}"] = ("div", a, b, eps)
            cf[f"af__{a}_sub_{b}"] = np.clip(af - bf, -1e30, 1e30).astype(np.float32)
            cv[f"af__{a}_sub_{b}"] = np.clip(av - bv, -1e30, 1e30).astype(np.float32)
            ct[f"af__{a}_sub_{b}"] = np.clip(at - bt, -1e30, 1e30).astype(np.float32)
            pair_specs[f"af__{a}_sub_{b}"] = ("sub", a, b, 0.0)
            cf[f"af__{a}_mul_{b}"] = np.clip(af * bf, -1e12, 1e12).astype(np.float32)
            cv[f"af__{a}_mul_{b}"] = np.clip(av * bv, -1e12, 1e12).astype(np.float32)
            ct[f"af__{a}_mul_{b}"] = np.clip(at * bt, -1e12, 1e12).astype(np.float32)
            pair_specs[f"af__{a}_mul_{b}"] = ("mul", a, b, 0.0)

    good_cats = sorted(
        [(int(Xf[c].nunique(dropna=True)), c) for c in cat_cols if 4 <= int(Xf[c].nunique(dropna=True)) <= 250],
        reverse=True,
    )
    for _, gc in good_cats[:2]:
        sf = _cat_series_as_pd_str(Xf[gc])
        sv = _cat_series_as_pd_str(Xv[gc])
        st = _cat_series_as_pd_str(Xt[gc])
        for nc in top_num[:3]:
            vf = pd.to_numeric(Xf[nc], errors="coerce").to_numpy(dtype=np.float64)
            vv = pd.to_numeric(Xv[nc], errors="coerce").to_numpy(dtype=np.float64)
            vt = pd.to_numeric(Xt[nc], errors="coerce").to_numpy(dtype=np.float64)
            gmean = float(np.nanmean(vf)) if np.any(np.isfinite(vf)) else 0.0
            m_map = {str(k): float(v) for k, v in pd.DataFrame({"k": sf.values, "v": vf}).groupby("k")["v"].mean().to_dict().items() if np.isfinite(v)}
            mf = sf.map(m_map).fillna(gmean).to_numpy(dtype=np.float64)
            mv = sv.map(m_map).fillna(gmean).to_numpy(dtype=np.float64)
            mt = st.map(m_map).fillna(gmean).to_numpy(dtype=np.float64)
            cf[f"af__{nc}_gmean_{gc}"], cv[f"af__{nc}_gmean_{gc}"], ct[f"af__{nc}_gmean_{gc}"] = mf.astype(np.float32), mv.astype(np.float32), mt.astype(np.float32)
            cf[f"af__{nc}_gdiff_{gc}"] = np.clip(vf - mf, -1e30, 1e30).astype(np.float32)
            cv[f"af__{nc}_gdiff_{gc}"] = np.clip(vv - mv, -1e30, 1e30).astype(np.float32)
            ct[f"af__{nc}_gdiff_{gc}"] = np.clip(vt - mt, -1e30, 1e30).astype(np.float32)
            grp_specs[f"af__{nc}_gmean_{gc}"] = ("gmean", nc, gc, m_map, gmean)
            grp_specs[f"af__{nc}_gdiff_{gc}"] = ("gdiff", nc, gc, m_map, gmean)

    raw_nums = [c for c in Xf.columns if not _is_cat_series(Xf[c]) and not _is_target_or_meta_col(c)]
    if len(raw_nums) >= 12:
        try:
            from sklearn.preprocessing import RobustScaler
            use_rnums = raw_nums[:256]
            mf_n = Xf[use_rnums].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            mv_n = Xv[use_rnums].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            mt_n = Xt[use_rnums].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            med_n = mf_n.median()
            af_n = mf_n.fillna(med_n).fillna(0.0).to_numpy(dtype=np.float32)
            av_n = mv_n.fillna(med_n).fillna(0.0).to_numpy(dtype=np.float32)
            at_n = mt_n.fillna(med_n).fillna(0.0).to_numpy(dtype=np.float32)
            sc_src = af_n[np.random.default_rng(42).choice(len(af_n), 20_000, replace=False)] if len(af_n) > 20_000 else af_n
            sc = RobustScaler().fit(sc_src)
            sf_n = np.clip(sc.transform(af_n), -10.0, 10.0)
            sv_n = np.clip(sc.transform(av_n), -10.0, 10.0)
            st_n = np.clip(sc.transform(at_n), -10.0, 10.0)
            for tag, fn in (
                ("rmean", lambda M: M.mean(axis=1)),
                ("rstd", lambda M: M.std(axis=1)),
                ("rmin", lambda M: M.min(axis=1)),
                ("rmax", lambda M: M.max(axis=1)),
                ("rq25", lambda M: np.quantile(M, 0.25, axis=1)),
                ("rq75", lambda M: np.quantile(M, 0.75, axis=1)),
            ):
                cf[f"af__row_{tag}"] = fn(sf_n).astype(np.float32)
                cv[f"af__row_{tag}"] = fn(sv_n).astype(np.float32)
                ct[f"af__row_{tag}"] = fn(st_n).astype(np.float32)
            row_state = {"use_rnums": list(use_rnums), "med": med_n.to_dict(), "scaler": sc}
        except Exception:
            pass

    if state_out is not None:
        state_out.clear()
        state_out.update({"pair_specs": pair_specs, "grp_specs": grp_specs, "row_state": row_state})
    return cf, cv, ct


def apply_autofe_state(Xt: pd.DataFrame, autofe_state: dict[str, Any] | None) -> pd.DataFrame:
    """Apply serialized kept AutoFE formulas to query rows in <1ms without re-gating."""
    if not autofe_state or not autofe_state.get("keep_cands"):
        return Xt
    keep = list(autofe_state["keep_cands"])
    Xt_r = Xt.reset_index(drop=True)
    if len(Xt_r) == 0:
        return pd.concat([Xt_r, pd.DataFrame({k: np.empty(0, dtype=np.float32) for k in keep})], axis=1)
    pair_specs = autofe_state.get("pair_specs") or {}
    grp_specs = autofe_state.get("grp_specs") or {}
    row_state = autofe_state.get("row_state")
    add_t: dict[str, np.ndarray] = {}

    st_n = None
    if row_state is not None and any(k.startswith("af__row_") for k in keep):
        use_rnums = row_state["use_rnums"]
        med_d = row_state["med"]
        sub = pd.DataFrame({c: Xt_r[c] if c in Xt_r.columns else np.nan for c in use_rnums}, index=range(len(Xt_r)))
        mt_n = sub.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        for c in use_rnums:
            mt_n[c] = mt_n[c].fillna(med_d.get(c, 0.0)).fillna(0.0)
        st_n = np.clip(row_state["scaler"].transform(mt_n.to_numpy(dtype=np.float32)), -10.0, 10.0)

    row_fns = {
        "af__row_rmean": lambda M: M.mean(axis=1),
        "af__row_rstd": lambda M: M.std(axis=1),
        "af__row_rmin": lambda M: M.min(axis=1),
        "af__row_rmax": lambda M: M.max(axis=1),
        "af__row_rq25": lambda M: np.quantile(M, 0.25, axis=1),
        "af__row_rq75": lambda M: np.quantile(M, 0.75, axis=1),
    }
    for k in keep:
        if k in pair_specs:
            op, a, b, eps = pair_specs[k]
            at = pd.to_numeric(Xt_r[a], errors="coerce").to_numpy(dtype=np.float64) if a in Xt_r.columns else np.full(len(Xt_r), np.nan)
            bt = pd.to_numeric(Xt_r[b], errors="coerce").to_numpy(dtype=np.float64) if b in Xt_r.columns else np.full(len(Xt_r), np.nan)
            if op == "div":
                denom = np.where(np.abs(bt) < eps, np.sign(bt) * eps + (bt == 0) * eps, bt)
                add_t[k] = np.clip(at / denom, -1e6, 1e6).astype(np.float32)
            elif op == "sub":
                add_t[k] = np.clip(at - bt, -1e30, 1e30).astype(np.float32)
            else:
                add_t[k] = np.clip(at * bt, -1e12, 1e12).astype(np.float32)
        elif k in grp_specs:
            op, nc, gc, m_map, gmean = grp_specs[k]
            st = _cat_series_as_pd_str(Xt_r[gc]) if gc in Xt_r.columns else pd.Series(["__MISS__"] * len(Xt_r), dtype="object")
            mt = st.map(m_map).fillna(gmean).to_numpy(dtype=np.float64)
            if op == "gmean":
                add_t[k] = mt.astype(np.float32)
            else:
                vt = pd.to_numeric(Xt_r[nc], errors="coerce").to_numpy(dtype=np.float64) if nc in Xt_r.columns else np.full(len(Xt_r), np.nan)
                add_t[k] = np.clip(vt - mt, -1e30, 1e30).astype(np.float32)
        elif k in row_fns and st_n is not None:
            add_t[k] = row_fns[k](st_n).astype(np.float32)
    if not add_t:
        return Xt_r
    return pd.concat([Xt_r, pd.DataFrame(add_t)], axis=1)


def apply_autofe_gated(
    Xf: pd.DataFrame,
    yf: np.ndarray,
    Xv: pd.DataFrame,
    Xt: pd.DataFrame,
    kind: str,
    n_cls: int,
    *,
    min_gain_pct: float = 2.00,
    top_keep: int = 10,
    max_rows_gate: int = 20_000,
    n_jobs: int = 4,
    seed: int = 42,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    autofe_state_out: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Generate ratio/diff/product/group-agg/row-dist features and keep ONLY if strictly nested CV improves."""
    if len(Xf) < 250 or Xf.shape[1] > 2000:
        return Xf, Xv, Xt, []

    cat_cols = [c for c in Xf.columns if _is_cat_series(Xf[c])]
    if len(_rank_num_cols(Xf, yf, kind, top_k=6)) < 2:
        return Xf, Xv, Xt, []

    sub_n = min(len(Xf), max_rows_gate)
    if sub_n < len(Xf):
        if time_order is not None and len(time_order) == len(Xf):
            sel = np.sort(np.argsort(np.asarray(time_order, dtype=np.float64), kind="mergesort")[-sub_n:])
        elif kind != "regression":
            yi_all = np.asarray(yf, dtype=np.int64)
            cnts = np.bincount(yi_all, minlength=n_cls)
            if int(cnts.min()) >= 2 and sub_n >= n_cls:
                from sklearn.model_selection import StratifiedShuffleSplit
                sel, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=sub_n, random_state=seed).split(np.zeros(len(Xf)), yi_all))
                sel = np.sort(sel)
            else:
                sel = np.sort(np.random.default_rng(seed).choice(len(Xf), size=sub_n, replace=False))
        else:
            sel = np.sort(np.random.default_rng(seed).choice(len(Xf), size=sub_n, replace=False))
        Xg_raw = Xf.iloc[sel].reset_index(drop=True)
        yg = yf[sel]
        grp_g = groups[sel] if (groups is not None and len(groups) == len(Xf)) else None
        tm_g = time_order[sel] if (time_order is not None and len(time_order) == len(Xf)) else None
    else:
        Xg_raw, yg = Xf.reset_index(drop=True), yf
        grp_g = groups if (groups is not None and len(groups) == len(Xf)) else None
        tm_g = time_order if (time_order is not None and len(time_order) == len(Xf)) else None

    if kind != "regression":
        yi_g = np.asarray(yg, dtype=np.int64)
        if int(np.bincount(yi_g, minlength=n_cls).min()) < 2:
            return Xf, Xv, Xt, []

    import lightgbm as lgb

    splits, _ = make_cv_splits(
        len(yg), yg, kind, max(2, n_cls), 3, groups=grp_g, time_order=tm_g, seed=seed,
    )
    ev_idx = np.sort(np.unique(np.concatenate([va for _, va in splits])))
    if len(ev_idx) < 30:
        return Xf, Xv, Xt, []

    if kind == "regression":
        oof_base = np.zeros(len(yg), dtype=np.float64)
        oof_aug = np.zeros(len(yg), dtype=np.float64)
    else:
        oof_base = np.full((len(yg), n_cls), 1.0 / n_cls, dtype=np.float64)
        oof_aug = np.full((len(yg), n_cls), 1.0 / n_cls, dtype=np.float64)

    def _make_lgb(n_est: int, lr: float, n_rows: int, sd: int):
        kw_m = dict(
            n_estimators=n_est, learning_rate=lr, num_leaves=15 if n_rows < 1500 else 31,
            min_child_samples=max(12, min(30, n_rows // 30)),
            subsample=0.85, colsample_bytree=0.80, reg_lambda=5.0,
            random_state=sd, n_jobs=n_jobs, verbose=-1,
        )
        if kind == "regression":
            return lgb.LGBMRegressor(objective="regression", **kw_m)
        if kind == "binary":
            return lgb.LGBMClassifier(objective="binary", **kw_m)
        return lgb.LGBMClassifier(objective="multiclass", num_class=n_cls, **kw_m)

    # Strictly nested fold-local AutoFE candidate building, importance selection & OOF gating (zero selection bias!)
    cand_score_acc: dict[str, float] = {}
    cand_fold_cnt: dict[str, int] = {}
    cand_spec_meta: dict[str, tuple[str, str, str, str]] = {}
    fold_gains: list[float] = []
    if kind == "regression":
        oof_dummy = np.zeros(len(yg), dtype=np.float64)
    else:
        oof_dummy = np.full((len(yg), n_cls), 1.0 / n_cls, dtype=np.float64)
    for fi, (tr_i, va_i) in enumerate(splits):
        y_tr_f = yg[tr_i]
        if kind == "regression":
            oof_dummy[va_i] = float(np.mean(y_tr_f))
        else:
            yi_tr = np.asarray(y_tr_f, dtype=np.int64)
            if len(np.unique(yi_tr)) < n_cls:
                return Xf, Xv, Xt, []
            cnts_tr = np.bincount(yi_tr, minlength=n_cls).astype(np.float64)
            oof_dummy[va_i] = cnts_tr / max(1.0, float(cnts_tr.sum()))
        Xr_tr = Xg_raw.iloc[tr_i].reset_index(drop=True)
        Xr_va = Xg_raw.iloc[va_i].reset_index(drop=True)

        # Fit categorical vocab strictly on tr_i
        b_tr_d: dict[str, Any] = {}
        b_va_d: dict[str, Any] = {}
        for c in Xr_tr.columns:
            if _is_cat_series(Xr_tr[c]):
                sf = Xr_tr[c].astype("string").fillna("__MISS__").astype(str)
                sv = Xr_va[c].astype("string").fillna("__MISS__").astype(str)
                cats_i = pd.Index(sf.value_counts().index)
                b_tr_d[c] = pd.Categorical(sf, categories=cats_i)
                b_va_d[c] = pd.Categorical(sv, categories=cats_i)
            else:
                b_tr_d[c] = _to_float32_safe(Xr_tr[c])
                b_va_d[c] = _to_float32_safe(Xr_va[c])
        Xb_tr = pd.DataFrame(b_tr_d)
        Xb_va = pd.DataFrame(b_va_d)

        Xb_tr_s, Xb_va_s = sanitize_tree_frames(Xb_tr, Xb_va)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mb = _make_lgb(140, 0.05, len(Xb_tr_s), seed + fi)
            mb.fit(Xb_tr_s, y_tr_f)
            pb_v = mb.predict(Xb_va_s) if kind == "regression" else mb.predict_proba(Xb_va_s)
        oof_base[va_i] = pb_v

        # Rank parent numerics via baseline LightGBM gain (captures nonlinear interactions missed by Pearson), falling back to linear corr
        num_set_f = {c for c in Xr_tr.columns if not _is_cat_series(Xr_tr[c]) and not _is_target_or_meta_col(c)}
        b_cols = list(Xb_tr.columns)
        mb_imps = np.asarray(mb.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
        gain_ranked = sorted(
            [(float(mb_imps[i]), b_cols[i]) for i in range(len(b_cols)) if b_cols[i] in num_set_f and mb_imps[i] > 0],
            reverse=True,
        )
        top_num_f = [c for _, c in gain_ranked[:6]]
        if len(top_num_f) < 2:
            top_num_f = _rank_num_cols(Xr_tr, y_tr_f, kind, top_k=6)
        if len(top_num_f) < 2:
            oof_aug[va_i] = pb_v
            fold_gains.append(0.0)
            continue
        f_cand_state: dict[str, Any] = {}
        cf_tr, cf_va, _ = _build_candidates(Xr_tr, Xr_va, Xr_va.iloc[:1], top_num_f, cat_cols, max_pairs=5, state_out=f_cand_state)
        if not cf_tr:
            oof_aug[va_i] = pb_v
            fold_gains.append(0.0)
            continue

        X_all_tr = pd.concat([Xb_tr, pd.DataFrame(cf_tr)], axis=1)
        orig_names_f = list(X_all_tr.columns)
        (X_all_tr_s,) = sanitize_tree_frames(X_all_tr)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            imp_m = _make_lgb(100, 0.06, len(X_all_tr_s), seed + 100 + fi)
            imp_m.fit(X_all_tr_s, y_tr_f)
        imps = imp_m.booster_.feature_importance(importance_type="gain")
        tot_imp = float(np.sum(imps)) + 1e-12
        cand_set_f = set(cf_tr.keys())
        ranked_f = sorted(
            [(float(imps[i]), orig_names_f[i]) for i in range(len(orig_names_f)) if orig_names_f[i] in cand_set_f and imps[i] > 0],
            reverse=True,
        )
        fold_keep = [nm for _, nm in ranked_f[:top_keep]]
        if not fold_keep:
            oof_aug[va_i] = pb_v
            fold_gains.append(0.0)
            continue
        for val_i, nm in ranked_f[:top_keep]:
            cand_score_acc[nm] = cand_score_acc.get(nm, 0.0) + (val_i / tot_imp)
            cand_fold_cnt[nm] = cand_fold_cnt.get(nm, 0) + 1
            if nm in f_cand_state.get("pair_specs", {}):
                op_f, a_f, b_f, _ = f_cand_state["pair_specs"][nm]
                cand_spec_meta[nm] = ("pair", op_f, a_f, b_f)
            elif nm in f_cand_state.get("grp_specs", {}):
                op_f, nc_f, gc_f, _, _ = f_cand_state["grp_specs"][nm]
                cand_spec_meta[nm] = ("grp", op_f, nc_f, gc_f)
            elif nm.startswith("af__row_"):
                cand_spec_meta[nm] = ("row", nm, "", "")

        Xa_tr = pd.concat([Xb_tr, pd.DataFrame({k: cf_tr[k] for k in fold_keep})], axis=1)
        Xa_va = pd.concat([Xb_va, pd.DataFrame({k: cf_va[k] for k in fold_keep})], axis=1)
        Xa_tr_s, Xa_va_s = sanitize_tree_frames(Xa_tr, Xa_va)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ma = _make_lgb(140, 0.05, len(Xa_tr_s), seed + fi)
            ma.fit(Xa_tr_s, y_tr_f)
            pa_v = ma.predict(Xa_va_s) if kind == "regression" else ma.predict_proba(Xa_va_s)
        oof_aug[va_i] = pa_v
        if kind == "regression":
            fb = float(root_mean_squared_error(yg[va_i], pb_v))
            fa = float(root_mean_squared_error(yg[va_i], pa_v))
        else:
            yiv = np.asarray(yg[va_i], dtype=np.int64)
            fb = float(log_loss(yiv, np.clip(pb_v, 1e-9, 1.0), labels=list(range(n_cls))))
            fa = float(log_loss(yiv, np.clip(pa_v, 1e-9, 1.0), labels=list(range(n_cls))))
        fold_gains.append(100.0 * (fb - fa) / max(1e-12, fb))

    if kind == "regression":
        dummy_e = float(root_mean_squared_error(yg[ev_idx], oof_dummy[ev_idx]))
        base_e = float(root_mean_squared_error(yg[ev_idx], oof_base[ev_idx]))
        aug_e = float(root_mean_squared_error(yg[ev_idx], oof_aug[ev_idx]))
    else:
        yi_ev = np.asarray(yg[ev_idx], dtype=np.int64)
        dummy_e = float(log_loss(yi_ev, np.clip(oof_dummy[ev_idx], 1e-9, 1.0), labels=list(range(n_cls))))
        base_e = float(log_loss(yi_ev, np.clip(oof_base[ev_idx], 1e-9, 1.0), labels=list(range(n_cls))))
        aug_e = float(log_loss(yi_ev, np.clip(oof_aug[ev_idx], 1e-9, 1.0), labels=list(range(n_cls))))

    gain_pct = 100.0 * (base_e - aug_e) / max(1e-12, base_e)
    n_pos_folds = sum(1 for g in fold_gains if np.isfinite(g) and g > 0.0)
    req_pos_folds = max(2, len(splits) - 1) if len(splits) >= 2 else 1
    if (
        not np.isfinite(gain_pct)
        or gain_pct < min_gain_pct
        or not cand_score_acc
        or n_pos_folds < req_pos_folds
        or (np.isfinite(dummy_e) and aug_e >= dummy_e * 0.995)
    ):
        return Xf, Xv, Xt, []

    # Strictly nested gate passed: build exact consensus-winning specs on full fold-train (Xf, yf)
    # (no string splitting on column names, no top_num[:3] truncation, no good_cats cardinality drop!)
    ranked_keep = [
        nm for nm, _ in sorted(
            [(k, (cand_fold_cnt.get(k, 0), cand_score_acc.get(k, 0.0))) for k in cand_score_acc if k in cand_spec_meta],
            key=lambda kv: kv[1],
            reverse=True,
        )[:top_keep]
    ]
    if not ranked_keep:
        return Xf, Xv, Xt, []

    Xf_r, Xv_r, Xt_r = Xf.reset_index(drop=True), Xv.reset_index(drop=True), Xt.reset_index(drop=True)
    cf: dict[str, np.ndarray] = {}
    cv: dict[str, np.ndarray] = {}
    ct: dict[str, np.ndarray] = {}
    pair_specs_full: dict[str, tuple[str, str, str, float]] = {}
    grp_specs_full: dict[str, tuple[str, str, str, dict[str, float], float]] = {}
    row_state_full: dict[str, Any] | None = None

    need_row = any(cand_spec_meta[k][0] == "row" for k in ranked_keep)
    sf_n = sv_n = st_n = None
    if need_row:
        raw_nums = [c for c in Xf_r.columns if not _is_cat_series(Xf_r[c]) and not _is_target_or_meta_col(c)]
        if len(raw_nums) >= 12:
            try:
                from sklearn.preprocessing import RobustScaler
                use_rnums = raw_nums[:256]
                mf_n = Xf_r[use_rnums].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
                mv_n = Xv_r[use_rnums].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
                mt_n = Xt_r[use_rnums].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
                med_n = mf_n.median()
                af_n = mf_n.fillna(med_n).fillna(0.0).to_numpy(dtype=np.float32)
                av_n = mv_n.fillna(med_n).fillna(0.0).to_numpy(dtype=np.float32)
                at_n = mt_n.fillna(med_n).fillna(0.0).to_numpy(dtype=np.float32)
                sc_src = af_n[np.random.default_rng(42).choice(len(af_n), 20_000, replace=False)] if len(af_n) > 20_000 else af_n
                sc_r = RobustScaler().fit(sc_src)
                sf_n = np.clip(sc_r.transform(af_n), -10.0, 10.0)
                sv_n = np.clip(sc_r.transform(av_n), -10.0, 10.0)
                st_n = np.clip(sc_r.transform(at_n), -10.0, 10.0)
                row_state_full = {"use_rnums": list(use_rnums), "med": med_n.to_dict(), "scaler": sc_r}
            except Exception:
                row_state_full = None

    row_fns_full = {
        "af__row_rmean": lambda M: M.mean(axis=1),
        "af__row_rstd": lambda M: M.std(axis=1),
        "af__row_rmin": lambda M: M.min(axis=1),
        "af__row_rmax": lambda M: M.max(axis=1),
        "af__row_rq25": lambda M: np.quantile(M, 0.25, axis=1),
        "af__row_rq75": lambda M: np.quantile(M, 0.75, axis=1),
    }
    keep_cands: list[str] = []
    for nm in ranked_keep:
        kind_s, op_s, col_a, col_b = cand_spec_meta[nm]
        if kind_s == "pair" and col_a in Xf_r.columns and col_b in Xf_r.columns:
            af = pd.to_numeric(Xf_r[col_a], errors="coerce").to_numpy(dtype=np.float64)
            av = pd.to_numeric(Xv_r[col_a], errors="coerce").to_numpy(dtype=np.float64)
            at = pd.to_numeric(Xt_r[col_a], errors="coerce").to_numpy(dtype=np.float64)
            bf = pd.to_numeric(Xf_r[col_b], errors="coerce").to_numpy(dtype=np.float64)
            bv = pd.to_numeric(Xv_r[col_b], errors="coerce").to_numpy(dtype=np.float64)
            bt = pd.to_numeric(Xt_r[col_b], errors="coerce").to_numpy(dtype=np.float64)
            if op_s == "div":
                med_b = float(np.nanmedian(np.abs(bf))) if np.any(np.isfinite(bf)) else 0.0
                eps = max(1e-6, med_b * 1e-3)
                df_d = np.where(np.abs(bf) < eps, np.sign(bf) * eps + (bf == 0) * eps, bf)
                dv_d = np.where(np.abs(bv) < eps, np.sign(bv) * eps + (bv == 0) * eps, bv)
                dt_d = np.where(np.abs(bt) < eps, np.sign(bt) * eps + (bt == 0) * eps, bt)
                cf[nm] = np.clip(af / df_d, -1e6, 1e6).astype(np.float32)
                cv[nm] = np.clip(av / dv_d, -1e6, 1e6).astype(np.float32)
                ct[nm] = np.clip(at / dt_d, -1e6, 1e6).astype(np.float32)
                pair_specs_full[nm] = ("div", col_a, col_b, eps)
            elif op_s == "sub":
                cf[nm] = np.clip(af - bf, -1e30, 1e30).astype(np.float32)
                cv[nm] = np.clip(av - bv, -1e30, 1e30).astype(np.float32)
                ct[nm] = np.clip(at - bt, -1e30, 1e30).astype(np.float32)
                pair_specs_full[nm] = ("sub", col_a, col_b, 0.0)
            else:
                cf[nm] = np.clip(af * bf, -1e12, 1e12).astype(np.float32)
                cv[nm] = np.clip(av * bv, -1e12, 1e12).astype(np.float32)
                ct[nm] = np.clip(at * bt, -1e12, 1e12).astype(np.float32)
                pair_specs_full[nm] = ("mul", col_a, col_b, 0.0)
            keep_cands.append(nm)
        elif kind_s == "grp" and col_a in Xf_r.columns and col_b in Xf_r.columns:
            sf_g = _cat_series_as_pd_str(Xf_r[col_b])
            sv_g = _cat_series_as_pd_str(Xv_r[col_b])
            st_g = _cat_series_as_pd_str(Xt_r[col_b])
            vf_g = pd.to_numeric(Xf_r[col_a], errors="coerce").to_numpy(dtype=np.float64)
            vv_g = pd.to_numeric(Xv_r[col_a], errors="coerce").to_numpy(dtype=np.float64)
            vt_g = pd.to_numeric(Xt_r[col_a], errors="coerce").to_numpy(dtype=np.float64)
            gmean = float(np.nanmean(vf_g)) if np.any(np.isfinite(vf_g)) else 0.0
            m_map = {str(k): float(v) for k, v in pd.DataFrame({"k": sf_g.values, "v": vf_g}).groupby("k")["v"].mean().to_dict().items() if np.isfinite(v)}
            mf_g = sf_g.map(m_map).fillna(gmean).to_numpy(dtype=np.float64)
            mv_g = sv_g.map(m_map).fillna(gmean).to_numpy(dtype=np.float64)
            mt_g = st_g.map(m_map).fillna(gmean).to_numpy(dtype=np.float64)
            if op_s == "gmean":
                cf[nm], cv[nm], ct[nm] = mf_g.astype(np.float32), mv_g.astype(np.float32), mt_g.astype(np.float32)
            else:
                cf[nm] = np.clip(vf_g - mf_g, -1e30, 1e30).astype(np.float32)
                cv[nm] = np.clip(vv_g - mv_g, -1e30, 1e30).astype(np.float32)
                ct[nm] = np.clip(vt_g - mt_g, -1e30, 1e30).astype(np.float32)
            grp_specs_full[nm] = (op_s, col_a, col_b, m_map, gmean)
            keep_cands.append(nm)
        elif kind_s == "row" and nm in row_fns_full and sf_n is not None and sv_n is not None and st_n is not None:
            cf[nm] = row_fns_full[nm](sf_n).astype(np.float32)
            cv[nm] = row_fns_full[nm](sv_n).astype(np.float32)
            ct[nm] = row_fns_full[nm](st_n).astype(np.float32)
            keep_cands.append(nm)

    if not keep_cands:
        return Xf, Xv, Xt, []

    if autofe_state_out is not None:
        autofe_state_out.clear()
        autofe_state_out.update({
            "keep_cands": list(keep_cands),
            "gain_pct": float(gain_pct),
            "pair_specs": pair_specs_full,
            "grp_specs": grp_specs_full,
            "row_state": row_state_full if any(k.startswith("af__row_") for k in keep_cands) else None,
        })

    return (
        pd.concat([Xf_r, pd.DataFrame({k: cf[k] for k in keep_cands})], axis=1),
        pd.concat([Xv_r, pd.DataFrame({k: cv[k] for k in keep_cands})], axis=1),
        pd.concat([Xt_r, pd.DataFrame({k: ct[k] for k in keep_cands})], axis=1),
        keep_cands,
    )
