"""Omni-Neon 6.0.0 - Consolidated Offline Runtime (SDM Foundation + Nori-1.5 + Float64 Target Precision).

Clean, minimal offline runtime covering:
  1. Target precision & quantile decoding (Units / encode, log_quantiles_to_orig, summarize_quantiles).
  2. Commercial-safe SDM foundation runner (Kumo-Medium, Kumo-Large, TabICLv2) with single-GPU lease
     and OOM backoff.
  3. Strictly inductive Nori-1.5 regressor wrapper with Voronoi context routing.
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import sys
import types
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import KFold, StratifiedKFold

from .hardware import release_cuda
from .integrity import safe_probs

_UTC_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
_MISSING_CAT_TOKEN = "__MISSING__"
_DEFAULT_SIMPLE_WEIGHTS = Path(__file__).resolve().parent / "weights" / "simple"
_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}
_ACTIVE_CUDA_KEY: tuple[str, str, str] | None = None


# ======================================================================
# 1. Target Precision & Quantile Decoding
# ======================================================================

def log_quantiles_to_orig(
    q_log: np.ndarray,
    v_log: np.ndarray,
    *,
    is_log1p: bool = False,
) -> np.ndarray:
    """Compute original-scale conditional mean from sorted (N, Q) quantiles in log/log1p space."""
    q = np.sort(np.asarray(q_log, dtype=np.float64), axis=1)
    q_trim = q[:, 5:-5] if q.shape[1] > 20 else q
    sd_v = float(np.std(v_log)) if len(v_log) > 1 else 1.0
    hi = float(np.max(v_log) + 1.5 * (sd_v + 0.25))
    lo = 0.0 if is_log1p else float(np.min(v_log) - 2.0 * (sd_v + 0.25))
    q_c = np.clip(q_trim, lo, hi)
    mu = np.mean(q_c, axis=1)
    var = np.minimum(np.var(q_c, axis=1), 2.5)
    z = np.clip(mu + 0.5 * var, lo, hi)
    return np.maximum(0.0, np.expm1(z)) if is_log1p else np.exp(z)


def summarize_quantiles(quantiles: np.ndarray) -> np.ndarray:
    """Summarize an N x Q sorted quantile grid (row-local, exact B=1 == B=N invariance)."""
    q = np.asarray(quantiles, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] == 0:
        raise ValueError(f"Expected 2D non-empty quantile matrix, got {q.shape}")
    q = np.sort(q, axis=1)
    n_q = q.shape[1]
    if n_q >= 999:
        step_lo = np.maximum(0.0, q[:, 1] - q[:, 0])
        step_hi = np.maximum(0.0, q[:, -1] - q[:, -2])
        cap_lo = np.maximum(0.0, q[:, 5] - q[:, 1])
        cap_hi = np.maximum(0.0, q[:, -2] - q[:, -6])
        y0_end = q[:, 0] - np.minimum(step_lo, cap_lo)
        y1_end = q[:, -1] + np.minimum(step_hi, cap_hi)
        return (0.5 * (y0_end + y1_end) + np.sum(q, axis=1)) / float(n_q + 1)
    return np.mean(q, axis=1)


@dataclass(frozen=True)
class Units:
    center: float = 0.0
    scale: float = 1.0
    mode: str = "identity"

    def decode(self, p: np.ndarray) -> np.ndarray:
        arr = np.asarray(p, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise FloatingPointError("nonfinite estimate")
        if self.mode == "identity":
            return arr
        with np.errstate(over="raise", invalid="raise"):
            if self.scale <= np.finfo(float).max / 8:
                return arr * self.scale + self.center
            return (arr + self.center / self.scale) * self.scale


def encode(y: np.ndarray) -> tuple[np.ndarray, Units]:
    """Losslessly center/scale float64 targets before float32 foundation-model ingestion."""
    a = np.asarray(y, dtype=np.float64)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError("finite nonempty vector required")
    lo, hi = float(a.min()), float(a.max())
    if hi == lo:
        return np.zeros_like(a), Units(lo, 0.0, "constant")
    m = lo * 0.5 + hi * 0.5
    s = max(m - lo, hi - m)
    with np.errstate(over="ignore", under="ignore"):
        b = a.astype(np.float32)
    count = np.unique(a).size
    identity_ok = bool(
        np.isfinite(b).all()
        and s >= 1e-6
        and max(abs(hi), abs(lo)) <= 1e16
        and abs(m) <= 4096 * s
        and not ((b == 0) & (a != 0)).any()
    )
    if identity_ok and np.unique(b).size == count:
        return a, Units()
    z = (a - m) / s
    if np.isfinite(z).all():
        zb = z.astype(np.float32)
        if np.isfinite(zb).all() and np.unique(zb).size == count:
            return z, Units(m, s, "affine")
    best_count = np.unique(b).size if identity_ok else 0
    best: tuple[np.ndarray, Units] | None = (a, Units()) if identity_ok else None
    for origin in (m, lo, hi, 0.0):
        scale = max(hi - origin, origin - lo)
        if not np.isfinite(scale) or scale == 0:
            continue
        trial = (a - origin) / scale
        if not np.isfinite(trial).all():
            continue
        tb = trial.astype(np.float32)
        if not np.isfinite(tb).all():
            continue
        levels = np.unique(tb).size
        if levels == count:
            return trial, Units(origin, scale, "affine")
        if best is None or levels > best_count:
            best_count, best = levels, (trial, Units(origin, scale, "partial"))
    if best is None or best_count < 2:
        raise FloatingPointError("No nonconstant finite target representation")
    return best


def _utc_epoch_seconds(s: pd.Series) -> np.ndarray:
    dt_utc = s.dt.tz_convert("UTC") if getattr(s.dt, "tz", None) is not None else s.dt.tz_localize("UTC", nonexistent="NaT", ambiguous="NaT")
    sec = (dt_utc - _UTC_EPOCH).dt.total_seconds().to_numpy(dtype=np.float64, na_value=np.nan)
    return np.where(dt_utc.isna().to_numpy(), np.nan, sec)


# ======================================================================
# 2. Commercial-Safe SDM Foundation Runtime (Kumo-Medium, Kumo-Large, TabICLv2)
# ======================================================================

def release_foundation_gpu() -> None:
    """Offload all cached foundation models from CUDA to CPU and clear cache."""
    global _ACTIVE_CUDA_KEY
    for m in _MODEL_CACHE.values():
        try:
            t_streams = getattr(m, "_transfer_streams", None)
            if isinstance(t_streams, dict):
                for st in t_streams.values():
                    if hasattr(st, "synchronize"):
                        st.synchronize()
        except Exception:
            pass
        try:
            if hasattr(m, "clear"):
                m.clear()
            m.to("cpu")
        except Exception:
            pass
    _ACTIVE_CUDA_KEY = None
    release_cuda()


def _ensure_sdm_commercial_base():
    """Import core `sdm` primitives without executing `sdm/models/__init__.py` eager TabFM import."""
    if "sdm" in sys.modules:
        import sdm
        return sdm

    spec_sdm = importlib.util.find_spec("sdm")
    if spec_sdm is None or spec_sdm.origin is None:
        import sdm
        return sdm

    sdm_dir = Path(spec_sdm.origin).parent
    p_sdm = types.ModuleType("sdm")
    p_sdm.__path__ = [str(sdm_dir)]
    p_sdm.__file__ = spec_sdm.origin
    sys.modules["sdm"] = p_sdm

    p_mod = types.ModuleType("sdm.models")
    p_mod.__path__ = [str(sdm_dir / "models")]
    sys.modules["sdm.models"] = p_mod

    try:
        from sdm._constants import NaT
        p_sdm.NaT = NaT
        from sdm.stype import Stype, StypeLike, infer_stypes
        p_sdm.Stype, p_sdm.StypeLike, p_sdm.infer_stypes = Stype, StypeLike, infer_stypes
        from sdm.task import Task, TaskLike
        p_sdm.Task, p_sdm.TaskLike = Task, TaskLike
        from sdm.tensor import (
            CategoricalTensor, ColumnarTensor, NullableTensor, StringTensor, TableTensor, VarLenTensor,
        )
        for k, v in dict(
            VarLenTensor=VarLenTensor, StringTensor=StringTensor, NullableTensor=NullableTensor,
            CategoricalTensor=CategoricalTensor, ColumnarTensor=ColumnarTensor, TableTensor=TableTensor,
        ).items():
            setattr(p_sdm, k, v)
        from sdm.ensemble import EnsembleData, EnsembleTable, EnsembleTensor, TableLike
        for k, v in dict(
            EnsembleData=EnsembleData, EnsembleTensor=EnsembleTensor, EnsembleTable=EnsembleTable, TableLike=TableLike,
        ).items():
            setattr(p_sdm, k, v)
        from sdm.relational import RelatedTables, RelationalData, Relationship, TaskLink
        for k, v in dict(
            Relationship=Relationship, RelationalData=RelationalData, TaskLink=TaskLink, RelatedTables=RelatedTables,
        ).items():
            setattr(p_sdm, k, v)
        from sdm.processing import Recipe
        p_sdm.Recipe = Recipe
        from sdm.models.base import Callback, ECOC, ICLModel, Model
        for k, v in dict(Callback=Callback, Model=Model, ICLModel=ICLModel, ECOC=ECOC).items():
            setattr(p_mod, k, v)
        p_sdm.models = p_mod
    except Exception:
        sys.modules.pop("sdm.models", None)
        sys.modules.pop("sdm", None)
        raise
    return p_sdm


def get_foundation_model(
    kind: str,
    task: str,
    use_gpu: bool = True,
    weights_dir: Path | None = None,
) -> Any:
    """Load or retrieve cached foundation model under strict single-GPU lease."""
    global _ACTIVE_CUDA_KEY
    sdm = _ensure_sdm_commercial_base()
    if kind == "tabiclv2":
        from sdm.models.tabiclv2 import TabICLv2
    else:
        from sdm.models.kumo.tabular import KumoTabular

    task_key = "regression" if task == "regression" else "classification"
    sdm_task = sdm.Task.regression if task_key == "regression" else sdm.Task.classification
    w_base = (weights_dir / "simple") if (weights_dir is not None and (weights_dir / "simple").is_dir()) else (weights_dir or _DEFAULT_SIMPLE_WEIGHTS)
    cache_key = (kind, task_key, str(w_base.resolve()))

    target_dev = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
    if target_dev == "cuda":
        # Release any external single-slot TFM lease (TabPFN/TabSil/Causilo) before putting SDM on GPU
        try:
            from .models import release_tfm_lease
            release_tfm_lease()
        except Exception:
            pass
        if _ACTIVE_CUDA_KEY != cache_key:
            release_foundation_gpu()

    if cache_key not in _MODEL_CACHE:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        if kind in {"kumo_large", "kumo_medium"}:
            size = kind.split("_")[1]
            checkpoint = w_base / f"{size}_{task_key}.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Offline checkpoint missing: {checkpoint}")
            model = KumoTabular(task=sdm_task, size=size, pretrained=False, device="meta")
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.models[sdm_task].load_state_dict(state, assign=True, strict=True)
        elif kind == "tabiclv2":
            from sdm.models.tabiclv2.ckpt import remap_ckpt
            checkpoint = w_base / f"tabicl_{task_key}.ckpt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing local TabICL checkpoint: {checkpoint}")
            model = TabICLv2(task=sdm_task, pretrained=False, device="meta")
            raw = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
            state = remap_ckpt(raw, is_classifier=(task_key == "classification"))
            model.models[sdm_task].load_state_dict(state, assign=True, strict=True)
        else:
            raise ValueError(f"Unsupported commercial-safe foundation kind: {kind!r}")
        model.eval()
        _MODEL_CACHE[cache_key] = model

    model = _MODEL_CACHE[cache_key]
    try:
        cur_dev = next(model.parameters()).device.type
    except StopIteration:
        cur_dev = "cpu"
    if target_dev == "cuda":
        if cur_dev != "cuda":
            model.to("cuda")
        _ACTIVE_CUDA_KEY = cache_key
    elif cur_dev != "cpu":
        model.to("cpu")
        if _ACTIVE_CUDA_KEY == cache_key:
            _ACTIVE_CUDA_KEY = None
        release_cuda()
    return model


def _prep_sdm_pair(
    U_df: pd.DataFrame,
    Q_df: pd.DataFrame,
    sdm: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean & align a train/query pair for SDM TableTensor (drops shard-constant cols, no duplicates)."""
    u_cols: dict[str, Any] = {}
    q_cols: dict[str, Any] = {}
    stypes: dict[str, Any] = {}
    n_q = len(Q_df)

    for c in U_df.columns:
        su = U_df[c]
        has_q = c in Q_df.columns
        if pd.api.types.is_datetime64_any_dtype(su):
            sec_u = _utc_epoch_seconds(su)
            fin = sec_u[np.isfinite(sec_u)]
            if fin.size == 0 or float(np.nanstd(fin)) == 0.0:
                continue
            ref = float(np.nanmedian(fin))
            u_cols[c] = ((sec_u - ref) / 86400.0).astype(np.float32)
            if has_q and pd.api.types.is_datetime64_any_dtype(Q_df[c]):
                q_cols[c] = ((_utc_epoch_seconds(Q_df[c]) - ref) / 86400.0).astype(np.float32)
            else:
                q_cols[c] = np.full(n_q, np.nan, dtype=np.float32)
            stypes[c] = sdm.Stype.numerical
        elif pd.api.types.is_bool_dtype(su) or pd.api.types.is_numeric_dtype(su):
            au = pd.to_numeric(su, errors="coerce").to_numpy(dtype=np.float64)
            au = np.where(np.isfinite(au), np.clip(au, -1e30, 1e30), np.nan)
            fin = au[np.isfinite(au)]
            if fin.size == 0 or ((not np.isnan(au).any()) and float(fin.min()) == float(fin.max())):
                continue
            u_cols[c] = au.astype(np.float32)
            if has_q:
                aq = pd.to_numeric(Q_df[c], errors="coerce").to_numpy(dtype=np.float64)
                aq = np.where(np.isfinite(aq), np.clip(aq, -1e30, 1e30), np.nan)
                q_cols[c] = aq.astype(np.float32)
            else:
                q_cols[c] = np.full(n_q, np.nan, dtype=np.float32)
            stypes[c] = sdm.Stype.numerical
        else:
            cu = su.astype("string").fillna(_MISSING_CAT_TOKEN).str.strip()
            cu = cu.replace({"": _MISSING_CAT_TOKEN, "nan": _MISSING_CAT_TOKEN, "None": _MISSING_CAT_TOKEN, "<NA>": _MISSING_CAT_TOKEN})
            if int(cu.nunique()) <= 1:
                continue
            u_cols[c] = cu.astype(str).to_numpy(dtype=object)
            if has_q:
                cq = Q_df[c].astype("string").fillna(_MISSING_CAT_TOKEN).str.strip()
                cq = cq.replace({"": _MISSING_CAT_TOKEN, "nan": _MISSING_CAT_TOKEN, "None": _MISSING_CAT_TOKEN, "<NA>": _MISSING_CAT_TOKEN})
                q_cols[c] = cq.astype(str).to_numpy(dtype=object)
            else:
                q_cols[c] = np.full(n_q, _MISSING_CAT_TOKEN, dtype=object)
            stypes[c] = sdm.Stype.categorical

    if not u_cols:
        u_cols["__zero__"] = np.zeros(len(U_df), dtype=np.float32)
        q_cols["__zero__"] = np.zeros(n_q, dtype=np.float32)
        stypes["__zero__"] = sdm.Stype.numerical

    return pd.DataFrame(u_cols), pd.DataFrame(q_cols), stypes


def _stratified_sample_idx(y: np.ndarray, kind: str, k: int, seed: int) -> np.ndarray:
    n = len(y)
    if n <= k:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    if kind != "regression":
        classes, cnts = np.unique(y, return_counts=True)
        alloc = np.maximum(1, np.floor(cnts / float(n) * k).astype(int))
        while int(alloc.sum()) > k:
            alloc[int(np.argmax(alloc))] -= 1
        while int(alloc.sum()) < k:
            alloc[int(np.argmax(cnts - alloc))] += 1
        out = [rng.choice(np.where(y == c)[0], size=min(int(a), int((y == c).sum())), replace=False) for c, a in zip(classes, alloc)]
        return np.sort(np.concatenate(out)).astype(np.int64)
    order = np.argsort(y)
    n_bins = min(32, max(4, k // 20))
    bins = np.array_split(order, n_bins)
    per, rem = divmod(k, n_bins)
    out = [rng.choice(b, size=min(len(b), per + (1 if i < rem else 0)), replace=False) for i, b in enumerate(bins)]
    return np.sort(np.concatenate(out)).astype(np.int64)


def _make_sdm_y_tensor(sdm: Any, task: str, v: np.ndarray, y_idx_all: np.ndarray | None, sh_arr: np.ndarray, dev: str):
    if task == "regression":
        values, units = encode(v[sh_arr])
        y_t = sdm.TableTensor.from_pandas(
            pd.DataFrame({"__target__": np.asarray(values, dtype=np.float32)}),
            stypes={"__target__": sdm.Stype.numerical},
            device=dev,
        )
        return y_t, units
    if y_idx_all is None:
        raise RuntimeError("Classification target index array y_idx_all is missing")
    y_t = sdm.TableTensor.from_pandas(
        pd.DataFrame({"__target__": pd.Series([f"c_{int(i):04d}" for i in y_idx_all[sh_arr]])}),
        stypes={"__target__": sdm.Stype.categorical},
        device=dev,
    )
    return y_t, None


def _decode_sdm_out(out_df: pd.DataFrame, ordered_cols: list[str] | None, units: Any) -> np.ndarray:
    if ordered_cols is not None:
        arr = out_df.reindex(columns=ordered_cols, fill_value=1e-9).to_numpy(dtype=np.float64)
        return safe_probs(arr, len(ordered_cols))
    return units.decode(summarize_quantiles(out_df.to_numpy(dtype=np.float64)))


def plan_stream_sdm_shards(
    v: np.ndarray,
    kind: str,
    *,
    d_eff: int,
    n_est: int = 8,
    max_rows_per_est: int = 15_000,
    max_cells_per_est: int = 320_000,
    shard_across_est: bool = True,
    random_state: int = 42,
) -> list[np.ndarray]:
    """Deterministically plan per-estimator training row index arrays."""
    n_tr = int(len(v))
    eff_cap = min(int(max_rows_per_est), max(256, int(max_cells_per_est) // max(1, int(d_eff))))

    if n_tr <= eff_cap:
        full_idx = np.arange(n_tr, dtype=np.int64)
        return [full_idx.copy() for _ in range(int(n_est))]
    if shard_across_est and int(n_est) >= 2:
        rng = np.random.default_rng(int(random_state))
        if kind != "regression":
            classes_u = np.unique(v)
            per_sh: list[list[np.ndarray]] = [[] for _ in range(int(n_est))]
            for cl in classes_u:
                ci = rng.permutation(np.where(v == cl)[0]).astype(np.int64)
                for si, sc in enumerate(np.array_split(ci, int(n_est))):
                    per_sh[si].append(sc if len(sc) > 0 else ci[:1])
            raw_sh = [np.sort(np.concatenate(lst)).astype(np.int64) for lst in per_sh]
        else:
            raw_sh = [np.sort(s).astype(np.int64) for s in np.array_split(rng.permutation(n_tr), int(n_est))]
        all_ids = np.arange(n_tr, dtype=np.int64)
        est_indices: list[np.ndarray] = []
        for si, sh in enumerate(raw_sh):
            if len(sh) > eff_cap:
                sh = np.sort(sh[_stratified_sample_idx(v[sh], kind, eff_cap, seed=int(random_state) + si)]).astype(np.int64)
            elif len(sh) < eff_cap:
                pool = np.setdiff1d(all_ids, sh, assume_unique=True)
                pad_n = min(len(pool), eff_cap - len(sh))
                if pad_n > 0:
                    sh = np.sort(np.concatenate([sh, rng.choice(pool, size=pad_n, replace=False)])).astype(np.int64)
            est_indices.append(sh)
        return est_indices
    sub_idx = _stratified_sample_idx(v, kind, eff_cap, seed=int(random_state))
    return [sub_idx.copy() for _ in range(int(n_est))]


def _rotated_sdm_recipe(model: Any, est_idx: int, *, strip_tabicl_softmax: bool = False) -> tuple[Any, bool]:
    """Rotate round-robin Choice options by est_idx so num_estimators=1 streaming preserves full SDM diversity.

    When `strip_tabicl_softmax=True`, strips final Softmax(T=0.9) from TabICLv2 so multi-estimator
    streaming averages raw logits before softmax (matching native multi-estimator TabICLv2).
    """
    if not hasattr(model, "default_recipe"):
        return None, False
    try:
        from sdm import processing as sp

        rec = model.default_recipe()
        for branch in (getattr(rec, "features", None), getattr(rec, "target", None)):
            if branch is None or not hasattr(branch, "modules"):
                continue
            for mod in branch.modules():
                if isinstance(mod, sp.Choice) and getattr(mod, "method", None) == "round_robin" and len(mod.options) > 1:
                    shift = int(est_idx) % len(mod.options)
                    if shift:
                        opts = list(mod.options)
                        mod.options = torch.nn.ModuleList(opts[shift:] + opts[:shift])
        raw_logits = False
        if strip_tabicl_softmax and hasattr(rec, "output"):
            rec.output = sp.Sequential(
                sp.TaskDispatch(regression=sp.SortQuantiles()),
                sp.AverageEstimators(),
            )
            raw_logits = True
        return rec, raw_logits
    except Exception:
        return None, False


def _stream_sdm_core(
    kind_model: str,
    U: pd.DataFrame,
    v: np.ndarray,
    Q: pd.DataFrame,
    kind: str,
    plan_shards_fn: Any,
    *,
    device: str = "cuda",
    max_rows_per_est: int = 3_500,
    max_cells_per_est: int = 65_000,
    query_chunk: int = 256,
    shard_local_prep: bool = False,
    weights_dir: Path | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """Stream 1 estimator at a time (`num_estimators=1`, rotated recipe, `model.clear()` per estimator) for bounded VRAM."""
    sdm = _ensure_sdm_commercial_base()
    U_use = U.reset_index(drop=True)
    Q_use = Q.reset_index(drop=True)
    use_gpu = (device == "cuda") and torch.cuda.is_available()
    dev = "cuda" if use_gpu else "cpu"
    task = "regression" if kind == "regression" else "classification"

    ordered_cols = None
    y_idx_all = None
    if task == "classification":
        classes, y_idx_all = np.unique(v, return_inverse=True)
        ordered_cols = [f"c_{i:04d}" for i in range(len(classes))]
    if len(Q_use) == 0:
        return np.empty(0, dtype=np.float64) if kind == "regression" else np.empty((0, len(ordered_cols or [])), dtype=np.float64)

    x_tr_all = x_te_all = stypes_all = None
    if not shard_local_prep:
        x_tr_all, x_te_all, stypes_all = _prep_sdm_pair(U_use, Q_use, sdm)
        d_probe = max(1, x_tr_all.shape[1])
    else:
        d_probe = max(1, U_use.shape[1])

    # TabICLv2 uses exact FP32 (28M params); Kumo uses native hardware BF16 autocast (never emulated on sm_<80)
    try:
        _bf16_hw = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        _bf16_hw = bool(torch.cuda.is_bf16_supported())
    use_bf16 = bool(use_gpu and kind_model != "tabiclv2" and _bf16_hw)
    cur_rows = int(max_rows_per_est)
    cur_cells = int(max_cells_per_est)
    cur_chunk = max(32, int(query_chunk))
    last_err: Exception | None = None

    for _ in range(4):
        try:
            est_indices = plan_shards_fn(d_probe, cur_rows, cur_cells)
            if use_gpu:
                release_foundation_gpu()
                try:
                    from .models import release_tfm_lease
                    release_tfm_lease()
                except Exception:
                    pass
                release_cuda()
            model = get_foundation_model(kind_model, task, use_gpu=use_gpu, weights_dir=weights_dir)
            est_preds = []
            raw_logit_flags: list[bool] = []
            all_same = (len(est_indices) >= 2) and all(
                np.array_equal(est_indices[0], s) for s in est_indices[1:]
            )
            cached_tr_t = cached_y_t = cached_units = None
            cached_q_f = cached_stypes = None
            cached_te_chunks: list[Any] | None = None
            try:
                if all_same:
                    sh0 = np.asarray(est_indices[0], dtype=np.int64).reshape(-1)
                    if shard_local_prep:
                        x_tr0, cached_q_f, cached_stypes = _prep_sdm_pair(U_use.iloc[sh0].reset_index(drop=True), Q_use, sdm)
                    else:
                        x_tr0 = x_tr_all.iloc[sh0].reset_index(drop=True)
                        cached_q_f, cached_stypes = x_te_all, stypes_all
                    cached_tr_t = sdm.TableTensor.from_pandas(x_tr0, stypes=cached_stypes, device=dev)
                    cached_y_t, cached_units = _make_sdm_y_tensor(sdm, task, v, y_idx_all, sh0, dev)
                    if len(cached_q_f) * max(1, cached_q_f.shape[1]) <= 800_000:
                        cached_te_chunks = [
                            sdm.TableTensor.from_pandas(
                                cached_q_f.iloc[st: min(len(cached_q_f), st + cur_chunk)].reset_index(drop=True),
                                stypes=cached_stypes, device=dev,
                            )
                            for st in range(0, len(cached_q_f), cur_chunk)
                        ]
                elif (not shard_local_prep) and x_te_all is not None and (len(x_te_all) * max(1, x_te_all.shape[1]) <= 800_000):
                    cached_te_chunks = [
                        sdm.TableTensor.from_pandas(
                            x_te_all.iloc[st: min(len(x_te_all), st + cur_chunk)].reset_index(drop=True),
                            stypes=stypes_all, device=dev,
                        )
                        for st in range(0, len(x_te_all), cur_chunk)
                    ]

                for ei, sh_idx in enumerate(est_indices):
                    if all_same and cached_tr_t is not None:
                        x_tr_t, y_tr_t, units = cached_tr_t, cached_y_t, cached_units
                        x_q_f, stypes = cached_q_f, cached_stypes
                        te_chunks = cached_te_chunks
                    else:
                        sh_arr = np.asarray(sh_idx, dtype=np.int64).reshape(-1)
                        if shard_local_prep:
                            x_tr_f, x_q_f, stypes = _prep_sdm_pair(U_use.iloc[sh_arr].reset_index(drop=True), Q_use, sdm)
                            te_chunks = None
                        else:
                            x_tr_f = x_tr_all.iloc[sh_arr].reset_index(drop=True)
                            x_q_f, stypes = x_te_all, stypes_all
                            te_chunks = cached_te_chunks
                        x_tr_t = sdm.TableTensor.from_pandas(x_tr_f, stypes=stypes, device=dev)
                        y_tr_t, units = _make_sdm_y_tensor(sdm, task, v, y_idx_all, sh_arr, dev)
                    gen = torch.Generator(device=dev).manual_seed(int(random_state) + 1009 * ei)
                    want_raw_logits = bool(kind_model == "tabiclv2" and task == "classification")
                    rec, is_raw_logits = _rotated_sdm_recipe(model, ei, strip_tabicl_softmax=want_raw_logits)
                    fit_kw: dict[str, Any] = dict(num_estimators=1, estimator_batch_size=1, generator=gen)
                    if rec is not None:
                        fit_kw["recipe"] = rec
                    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        with torch.inference_mode(), ctx:
                            model.fit(x_tr_t, y_tr_t, **fit_kw)
                            ch_preds = []
                            if te_chunks is not None:
                                for x_te_t in te_chunks:
                                    out_df = model.predict(x_te_t).to_pandas()
                                    if is_raw_logits and ordered_cols is not None:
                                        ch_preds.append(out_df.reindex(columns=ordered_cols, fill_value=-1e4).to_numpy(dtype=np.float64))
                                    else:
                                        ch_preds.append(_decode_sdm_out(out_df, ordered_cols, units))
                            else:
                                for st in range(0, len(x_q_f), cur_chunk):
                                    en = min(len(x_q_f), st + cur_chunk)
                                    x_te_t = sdm.TableTensor.from_pandas(x_q_f.iloc[st:en].reset_index(drop=True), stypes=stypes, device=dev)
                                    out_df = model.predict(x_te_t).to_pandas()
                                    del x_te_t
                                    if is_raw_logits and ordered_cols is not None:
                                        ch_preds.append(out_df.reindex(columns=ordered_cols, fill_value=-1e4).to_numpy(dtype=np.float64))
                                    else:
                                        ch_preds.append(_decode_sdm_out(out_df, ordered_cols, units))
                            est_preds.append(np.concatenate(ch_preds, axis=0))
                            raw_logit_flags.append(is_raw_logits)
                    if hasattr(model, "clear"):
                        model.clear()
                    if not all_same:
                        del x_tr_t, y_tr_t
            finally:
                cached_tr_t = cached_y_t = cached_te_chunks = None
                if hasattr(model, "clear"):
                    model.clear()
                # Keep active SDM model hot on GPU across consecutive folds of the SAME model
                # (get_foundation_model() automatically offloads it before any different model loads,
                # and release_foundation_gpu() frees it on OOM or phase switch).

            if kind == "regression" and kind_model.startswith("kumo") and len(est_preds) >= 5:
                # Restore Kumo native AverageEstimators(trim_fraction=0.2) outlier rejection at zero VRAM cost
                arr_e = np.sort(np.asarray(est_preds, dtype=np.float64), axis=0)
                cut = max(1, int(math.floor(0.2 * len(est_preds))))
                out = np.mean(arr_e[cut:-cut], axis=0).astype(np.float64)
            elif raw_logit_flags and all(raw_logit_flags) and ordered_cols is not None:
                from scipy.special import softmax as _sm
                z_mean = np.mean(est_preds, axis=0).astype(np.float64)
                z_mean = np.nan_to_num(z_mean, nan=0.0, posinf=30.0, neginf=-30.0)
                out = _sm(z_mean / 0.9, axis=1)
            else:
                out = np.mean(est_preds, axis=0).astype(np.float64)
            return out if kind == "regression" else safe_probs(out, len(ordered_cols or []))
        except (torch.OutOfMemoryError, RuntimeError, MemoryError) as exc:
            msg = str(exc).lower()
            is_oom = isinstance(exc, (torch.OutOfMemoryError, MemoryError)) or ("out of memory" in msg) or ("cuda error" in msg)
            if not is_oom:
                raise
            last_err = exc
            if use_gpu:
                release_foundation_gpu()
            cur_rows = max(512, int(cur_rows * 0.60))
            cur_cells = max(24_000, int(cur_cells * 0.60))
            cur_chunk = max(32, cur_chunk // 2)
    raise MemoryError(f"{kind_model} OOM backoff exhausted: {last_err}")


def _stream_sdm_predict(
    kind_model: str,
    U: pd.DataFrame,
    v: np.ndarray,
    Q: pd.DataFrame,
    kind: str,
    *,
    device: str = "cuda",
    n_est: int = 8,
    max_rows_per_est: int = 3_500,
    max_cells_per_est: int = 65_000,
    query_chunk: int = 256,
    shard_across_est: bool = True,
    weights_dir: Path | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """Stream 1 estimator at a time (`num_estimators=1`, `model.clear()` per estimator) for bounded VRAM."""
    return _stream_sdm_core(
        kind_model, U, v, Q, kind,
        lambda d_eff, rows, cells: plan_stream_sdm_shards(
            v, kind, d_eff=d_eff, n_est=n_est,
            max_rows_per_est=rows, max_cells_per_est=cells,
            shard_across_est=shard_across_est, random_state=random_state,
        ),
        device=device,
        max_rows_per_est=max_rows_per_est,
        max_cells_per_est=max_cells_per_est,
        query_chunk=query_chunk,
        shard_local_prep=False,
        weights_dir=weights_dir,
        random_state=random_state,
    )


def run_kumo_hardcapped(
    U: pd.DataFrame,
    v: np.ndarray,
    Q: pd.DataFrame,
    kind: str,
    *,
    device: str = "cuda",
    n_est: int = 8,
    max_rows: int = 3_500,
    max_cells: int = 65_000,
    query_chunk: int = 256,
    shard_across_est: bool = True,
    weights_dir: Path | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """VRAM-safe 1-estimator-streaming Kumo Large (scales with RunPlan + OOM backoff)."""
    return _stream_sdm_predict(
        "kumo_large", U, v, Q, kind,
        device=device, n_est=n_est,
        max_rows_per_est=max(512, int(max_rows)),
        max_cells_per_est=max(24_000, int(max_cells)),
        query_chunk=max(32, int(query_chunk)),
        shard_across_est=shard_across_est,
        weights_dir=weights_dir,
        random_state=random_state,
    )


def plan_kumo_medium_shards(
    v: np.ndarray,
    kind: str,
    *,
    d_eff: int,
    max_rows_per_shard: int = 12_000,
    max_cells_per_shard: int = 780_000,
    min_bags: int = 6,
    max_bags: int = 10,
    random_state: int = 42,
) -> list[np.ndarray]:
    """Plan overlapping Stratified/KFold Kumo Medium contexts (100% coverage when <= max_bags, else bounded)."""
    n_tr = int(len(v))
    eff_cap = min(int(max_rows_per_shard), max(256, int(max_cells_per_shard) // max(1, int(d_eff))))
    n_min = max(1, int(min_bags))
    n_max = max(n_min, int(max_bags))

    if n_tr <= eff_cap:
        full_idx = np.arange(n_tr, dtype=np.int64)
        return [full_idx.copy() for _ in range(n_min)]

    need_bags = max(n_min, int(math.ceil(n_tr / float(eff_cap))))
    if need_bags > n_max:
        # Gracefully cap to n_max stratified/random shards of size eff_cap (safe on CPU, wide tables & OOM backoff)
        return [_stratified_sample_idx(v, kind, eff_cap, seed=int(random_state) + 101 * bi) for bi in range(n_max)]

    rng = np.random.default_rng(int(random_state))
    if kind != "regression":
        uniq_c, cnts = np.unique(v, return_counts=True)
        if len(uniq_c) >= 2 and int(cnts.min()) >= need_bags:
            raw_splits = [ix for _, ix in StratifiedKFold(need_bags, shuffle=True, random_state=int(random_state)).split(np.zeros(n_tr), v)]
        else:
            raw_splits = [ix for _, ix in KFold(need_bags, shuffle=True, random_state=int(random_state)).split(np.zeros(n_tr))]
    else:
        raw_splits = [ix for _, ix in KFold(need_bags, shuffle=True, random_state=int(random_state)).split(np.zeros(n_tr))]

    shards = []
    all_ids = np.arange(n_tr, dtype=np.int64)
    uniq_cls_sh = np.unique(v) if kind != "regression" else None
    cls_first_idx = {cl: int(np.where(v == cl)[0][0]) for cl in uniq_cls_sh} if uniq_cls_sh is not None else {}
    for ix in raw_splits:
        ix_arr = np.asarray(ix, dtype=np.int64)
        if len(ix_arr) > eff_cap:
            ix_arr = ix_arr[_stratified_sample_idx(v[ix_arr], kind, eff_cap, seed=int(random_state))]
        elif len(ix_arr) < eff_cap:
            pool = np.setdiff1d(all_ids, ix_arr, assume_unique=True)
            pad_n = min(len(pool), eff_cap - len(ix_arr))
            if pad_n > 0:
                ix_arr = np.concatenate([ix_arr, rng.choice(pool, size=pad_n, replace=False)])
        if uniq_cls_sh is not None and len(uniq_cls_sh) >= 2:
            present = set(np.unique(v[ix_arr]).tolist())
            missing_ids = [cls_first_idx[cl] for cl in uniq_cls_sh if cl not in present]
            if missing_ids:
                ix_arr = np.unique(np.concatenate([ix_arr, np.asarray(missing_ids, dtype=np.int64)]))
        shards.append(np.sort(ix_arr).astype(np.int64))
    return shards


def run_kumo_medium_ctx(
    U: pd.DataFrame,
    v: np.ndarray,
    Q: pd.DataFrame,
    kind: str,
    *,
    device: str = "cuda",
    max_rows_per_shard: int = 12_000,
    max_cells_per_shard: int = 780_000,
    min_bags: int = 6,
    max_bags: int = 10,
    query_chunk: int = 256,
    weights_dir: Path | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """Hardware-adaptive Kumo Medium with shard-local cleaning & OOM backoff."""
    return _stream_sdm_core(
        "kumo_medium", U, v, Q, kind,
        lambda d_eff, rows, cells: plan_kumo_medium_shards(
            v, kind, d_eff=d_eff,
            max_rows_per_shard=rows, max_cells_per_shard=cells,
            min_bags=min_bags, max_bags=max_bags, random_state=random_state,
        ),
        device=device,
        max_rows_per_est=max_rows_per_shard,
        max_cells_per_est=max_cells_per_shard,
        query_chunk=query_chunk,
        shard_local_prep=True,
        weights_dir=weights_dir,
        random_state=random_state,
    )


def run_tabiclv2_predict(
    U: pd.DataFrame,
    v: np.ndarray,
    Q: pd.DataFrame,
    kind: str,
    *,
    device: str = "cuda",
    n_est: int = 8,
    max_rows_per_shard: int = 15_000,
    max_cells_per_shard: int = 350_000,
    query_chunk: int = 256,
    shard_across_est: bool = True,
    weights_dir: Path | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """Local Apache-2.0 1-estimator-streaming TabICLv2 (bounded VRAM)."""
    return _stream_sdm_predict(
        "tabiclv2", U, v, Q, kind,
        device=device, n_est=n_est,
        max_rows_per_est=max_rows_per_shard,
        max_cells_per_est=max_cells_per_shard,
        query_chunk=query_chunk,
        shard_across_est=shard_across_est,
        weights_dir=weights_dir,
        random_state=random_state,
    )


# ======================================================================
# 3. Nori-1.5 Strictly-Inductive Regressor Runtime
# ======================================================================

def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return str(device)


class _StrictTabularPreprocessor:
    """Convert arbitrary DataFrame/ndarray into deterministic float32 matrix (row-independent B=1 == B=N)."""

    def __init__(self, max_features: int | None = None):
        self.max_features = max_features
        self.input_is_df_: bool = False
        self.in_cols_: list[Any] = []
        self.kept_specs_: list[dict[str, Any]] = []
        self.medians_: np.ndarray = np.zeros(1, dtype=np.float32)
        self.stds_: np.ndarray = np.ones(1, dtype=np.float32)
        self.selected_idx_: np.ndarray | None = None

    @staticmethod
    def _to_df(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.reset_index(drop=True)
        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr[:, None]
        return pd.DataFrame(arr, columns=[f"f{i}" for i in range(arr.shape[1])])

    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray | None = None) -> "_StrictTabularPreprocessor":
        self.input_is_df_ = isinstance(X, pd.DataFrame)
        df = self._to_df(X)
        self.in_cols_ = list(df.columns)
        self.kept_specs_ = []

        cols_out: list[np.ndarray] = []
        for col in self.in_cols_:
            s = df[col]
            if pd.api.types.is_datetime64_any_dtype(s):
                raw_s = _utc_epoch_seconds(s)
                finite_dt = raw_s[np.isfinite(raw_s)]
                ref_ts = float(np.nanmedian(finite_dt)) if finite_dt.size > 0 else 0.0
                vals, kind, mapping = (raw_s - ref_ts) / 86400.0, "datetime", ref_ts
            elif pd.api.types.is_bool_dtype(s):
                vals, kind, mapping = s.astype("Float64").to_numpy(dtype=np.float64, na_value=np.nan), "bool", None
            elif pd.api.types.is_numeric_dtype(s):
                vals, kind, mapping = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan), "numeric", None
            else:
                non_na = s.dropna()
                if len(non_na) > 0 and s.dtype == object:
                    parsed = pd.to_numeric(s, errors="coerce")
                    if int(parsed.notna().sum()) >= int(0.98 * len(non_na)):
                        vals, kind, mapping = parsed.to_numpy(dtype=np.float64), "numeric", None
                    else:
                        kind = "cat"
                else:
                    kind = "cat"
                if kind == "cat":
                    str_s = s.astype("string")
                    mapping = {k: float(i) for i, k in enumerate(sorted(str_s.dropna().unique().tolist()))}
                    vals = str_s.map(mapping).to_numpy(dtype=np.float64, na_value=np.nan)

            vals = np.where(np.isfinite(vals), np.clip(vals, -1e30, 1e30), np.nan)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0 or float(np.nanstd(finite)) == 0.0:
                continue
            self.kept_specs_.append({"col": col, "kind": kind, "mapping": mapping})
            cols_out.append(vals.astype(np.float32))

        if not cols_out:
            self.kept_specs_ = [{"col": None, "kind": "zero", "mapping": None}]
            mat = np.zeros((len(df), 1), dtype=np.float32)
        else:
            mat = np.column_stack(cols_out).astype(np.float32, copy=False)

        self.selected_idx_ = None
        if self.max_features is not None and mat.shape[1] > self.max_features:
            med = np.nanmedian(mat, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            filled = np.where(np.isfinite(mat), mat, med[None, :])
            if y is not None and np.issubdtype(np.asarray(y).dtype, np.number):
                yf = np.asarray(y, dtype=np.float64).reshape(-1)
                yc = yf - np.mean(yf)
                yn = float(np.linalg.norm(yc)) + 1e-12
                fc = filled.astype(np.float64) - np.mean(filled, axis=0, keepdims=True)
                fn = np.linalg.norm(fc, axis=0) + 1e-12
                scores = np.abs((fc.T @ yc) / (fn * yn))
            else:
                scores = np.var(filled.astype(np.float64), axis=0)
            scores = np.where(np.isfinite(scores), scores, -1.0)
            self.selected_idx_ = np.sort(np.argsort(-scores, kind="mergesort")[: self.max_features])
            mat = mat[:, self.selected_idx_]

        med = np.nanmedian(mat, axis=0)
        med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
        filled = np.where(np.isfinite(mat), mat, med[None, :])
        sd = np.std(filled, axis=0).astype(np.float32)
        self.medians_ = med
        self.stds_ = np.where(sd > 1e-6, sd, 1.0).astype(np.float32)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        df = self._to_df(X)
        if self.input_is_df_:
            df = df.reindex(columns=self.in_cols_)

        cols_out: list[np.ndarray] = []
        for sp in self.kept_specs_:
            kind = sp["kind"]
            if kind == "zero":
                cols_out.append(np.zeros(len(df), dtype=np.float32))
                continue
            s = df[sp["col"]]
            if kind == "datetime":
                if pd.api.types.is_datetime64_any_dtype(s):
                    vals = (_utc_epoch_seconds(s) - float(sp["mapping"])) / 86400.0
                elif s.isna().all():
                    vals = np.full(len(df), np.nan, dtype=np.float64)
                else:
                    try:
                        parsed_dt = pd.to_datetime(s, errors="coerce", format="mixed")
                    except TypeError:
                        parsed_dt = pd.to_datetime(s, errors="coerce")
                    vals = (_utc_epoch_seconds(parsed_dt) - float(sp["mapping"])) / 86400.0
            elif kind == "bool":
                if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
                    vals = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
                else:
                    bs = s.astype("string").str.strip().str.lower().map({"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "yes": 1.0, "no": 0.0})
                    vals = bs.to_numpy(dtype=np.float64, na_value=np.nan)
            elif kind == "numeric":
                vals = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            else:
                vals = s.astype("string").map(sp["mapping"]).to_numpy(dtype=np.float64, na_value=np.nan)
            vals = np.where(np.isfinite(vals), np.clip(vals, -1e30, 1e30), np.nan)
            cols_out.append(vals.astype(np.float32))

        mat = np.column_stack(cols_out).astype(np.float32, copy=False)
        if self.selected_idx_ is not None:
            mat = mat[:, self.selected_idx_]
        return np.ascontiguousarray(mat, dtype=np.float32)

    def standardize_imputed(self, X_mat: np.ndarray) -> np.ndarray:
        filled = np.where(np.isfinite(X_mat), X_mat, self.medians_[None, :])
        return np.clip((filled - self.medians_[None, :]) / self.stds_[None, :], -10.0, 10.0).astype(np.float32, copy=False)


class _VoronoiContextRouter:
    """Partition 100% of training rows into local <= max_context_rows Voronoi cells (strictly B=1 invariant)."""

    def __init__(self, max_context_rows: int = 2800, min_cell_rows: int = 384, random_state: int = 42):
        self.max_context_rows = int(max_context_rows)
        self.min_cell_rows = int(min_cell_rows)
        self.random_state = int(random_state)
        self.centroids_: np.ndarray | None = None
        self.cell_indices_: list[np.ndarray] = []

    def fit(self, Z_train: np.ndarray) -> "_VoronoiContextRouter":
        n = len(Z_train)
        target_cell = max(512, int(0.75 * self.max_context_rows))
        n_clusters = min(max(2, int(math.ceil(n / float(target_cell)))), max(2, n // max(64, self.min_cell_rows)))
        km = MiniBatchKMeans(
            n_clusters=n_clusters, random_state=self.random_state,
            batch_size=min(4096, n), n_init=3, max_iter=100,
        )
        labels = km.fit_predict(Z_train)
        self.centroids_ = np.asarray(km.cluster_centers_, dtype=np.float32)
        rng = np.random.default_rng(self.random_state)
        self.cell_indices_ = []
        for cid in range(len(self.centroids_)):
            idx = np.where(labels == cid)[0]
            if len(idx) < min(self.min_cell_rows, n):
                dists = np.sum((Z_train - self.centroids_[cid][None, :]) ** 2, axis=1)
                idx = np.argsort(dists, kind="mergesort")[: min(max(self.min_cell_rows, target_cell // 2), n)]
            elif len(idx) > self.max_context_rows:
                idx = rng.choice(idx, size=self.max_context_rows, replace=False)
            self.cell_indices_.append(np.sort(idx.astype(np.int64)))
        return self

    def route(self, Z_query: np.ndarray) -> np.ndarray:
        if self.centroids_ is None:
            raise RuntimeError("_VoronoiContextRouter must be fitted before route()")
        n_q = len(Z_query)
        out = np.empty(n_q, dtype=np.int64)
        c_norm = np.sum(self.centroids_ ** 2, axis=1)[None, :]
        for s in range(0, n_q, 8192):
            q = Z_query[s: s + 8192]
            out[s: s + 8192] = np.argmin(c_norm - 2.0 * (q @ self.centroids_.T), axis=1)
        return out


def _check_inductive_node(node: Any, path_str: str) -> None:
    """Recursively enforce fit_on_test is False and normalize_on_train_only is True (never uses assert)."""
    if node is None:
        return
    if isinstance(node, dict):
        if "fit_on_test" in node and node["fit_on_test"] is not False:
            raise RuntimeError(f"Nori inductive lock violation at {path_str}: fit_on_test={node['fit_on_test']!r}")
        if "normalize_on_train_only" in node and node["normalize_on_train_only"] is not True:
            raise RuntimeError(f"Nori inductive lock violation at {path_str}: normalize_on_train_only={node['normalize_on_train_only']!r}")
        for k, v in node.items():
            _check_inductive_node(v, f"{path_str}.{k}")
        return
    if isinstance(node, (list, tuple)):
        for i, item in enumerate(node):
            _check_inductive_node(item, f"{path_str}[{i}]")
        return
    if getattr(node, "fit_on_test", False) is not False:
        raise RuntimeError(f"Nori inductive lock violation at {path_str}: fit_on_test must be False")
    if getattr(node, "normalize_on_train_only", True) is not True:
        raise RuntimeError(f"Nori inductive lock violation at {path_str}: normalize_on_train_only must be True")
    pcfg = getattr(node, "preprocess_config_x", None)
    if isinstance(pcfg, dict) and pcfg.get("normalize_on_train_only", True) is not True:
        raise RuntimeError(f"Nori inductive lock violation at {path_str}.preprocess_config_x: normalize_on_train_only must be True")
    steps = getattr(node, "steps", None)
    if isinstance(steps, (list, tuple)):
        for i, st in enumerate(steps):
            _check_inductive_node(st[1] if (isinstance(st, tuple) and len(st) >= 2) else st, f"{path_str}.steps[{i}]")


def verify_nori_inductive_lock(
    nori_obj: Any = None,
    *,
    config_members: Any = None,
    source_label: str = "nori_runtime",
) -> None:
    """Verify strictly inductive Nori execution even under `python -O`."""
    if config_members is not None:
        if not isinstance(config_members, (list, tuple)):
            raise RuntimeError(f"Invalid Nori inference config in {source_label}: expected list")
        _check_inductive_node(config_members, source_label)
    if nori_obj is None:
        return
    _check_inductive_node(nori_obj, source_label)
    predictor = getattr(nori_obj, "_predictor", None)
    if predictor is not None:
        _check_inductive_node(predictor, f"{source_label}._predictor")
        inf_cfg = getattr(predictor, "inference_config", None)
        if inf_cfg is not None:
            _check_inductive_node(inf_cfg, f"{source_label}.inference_config")
        pipes = getattr(predictor, "preprocess_pipelines", None)
        if pipes is not None:
            _check_inductive_node(pipes, f"{source_label}.preprocess_pipelines")
        bare_fn = getattr(predictor, "_bare_model", None)
        for sub_name, sub_obj in (("model", getattr(predictor, "model", None)), ("bare_model", bare_fn() if callable(bare_fn) else None)):
            if sub_obj is not None:
                _check_inductive_node(sub_obj, f"{source_label}.{sub_name}")


class NoriRegWrapper:
    """Offline-locked, B=1-invariant, VRAM-capped wrapper for Synthefy Nori-1.5."""

    def __init__(
        self,
        *,
        variant: Literal["nori-1-5"] = "nori-1-5",
        checkpoint_path: str | Path | None = None,
        device: str = "auto",
        max_context_rows: int = 2400,
        max_features: int = 128,
        query_batch_size: int = 512,
        gpu_budget_gb: float = 0.85,
        context_row_chunk: int | None = 512,
        max_cell_tokens: int = 52_000,
        augmentations: tuple[str, ...] = ("yj",),
        yj_skew_threshold: float = 2.0,
        random_state: int = 42,
    ):
        if variant != "nori-1-5":
            raise ValueError(f"Unsupported Nori variant={variant!r}")
        self.variant = variant
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else (_DEFAULT_SIMPLE_WEIGHTS / "nori_1_5.pt")
        self.device = device
        self.max_context_rows = int(max_context_rows)
        self.max_features = int(max_features)
        self.query_batch_size = int(query_batch_size)
        self.gpu_budget_gb = float(gpu_budget_gb)
        self.context_row_chunk = int(context_row_chunk) if context_row_chunk is not None else None
        self.max_cell_tokens = int(max_cell_tokens)
        self.augmentations = tuple(augmentations) if augmentations else ()
        self.yj_skew_threshold = float(yj_skew_threshold)
        self.random_state = int(random_state)

        self.prep_: _StrictTabularPreprocessor | None = None
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.y_mean_: float = 0.0
        self.y_constant_: bool = False
        self.router_: _VoronoiContextRouter | None = None

    def _validate_checkpoint(self) -> Path:
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Synthefy-Nori offline checkpoint not found: {self.checkpoint_path}")
        return self.checkpoint_path

    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray) -> "NoriRegWrapper":
        self._validate_checkpoint()
        y_num = np.asarray(y, dtype=np.float64).reshape(-1)
        self.y_mean_ = float(np.mean(y_num))
        self.y_constant_ = bool(float(np.std(y_num)) < 1e-12)

        self.prep_ = _StrictTabularPreprocessor(max_features=self.max_features).fit(X, y_num)
        self.X_train_ = self.prep_.transform(X)
        self.y_train_ = y_num

        d_eff = max(1, int(self.X_train_.shape[1]))
        eff_max_ctx = min(self.max_context_rows, max(512, int(self.max_cell_tokens / max(1, 2 * d_eff))))
        self.router_ = None
        if len(self.X_train_) > eff_max_ctx:
            Z_tr = self.prep_.standardize_imputed(self.X_train_)
            self.router_ = _VoronoiContextRouter(
                max_context_rows=eff_max_ctx,
                min_cell_rows=min(384, eff_max_ctx // 2),
                random_state=self.random_state,
            ).fit(Z_tr)
        return self

    def _strict_inductive_config_path(self) -> str:
        repo_path = Path(__file__).resolve().parent / "nori_inductive_configs" / f"{self.variant}_inductive.json"
        if not repo_path.is_file():
            raise FileNotFoundError(f"Required frozen inductive Nori config missing: {repo_path}")
        verify_nori_inductive_lock(config_members=json.loads(repo_path.read_text(encoding="utf-8")), source_label=str(repo_path))
        return str(repo_path)

    def _make_nori(self, dev: str):
        from synthefy_nori import NoriRegressor

        ckpt = str(self._validate_checkpoint())
        inductive_cfg = self._strict_inductive_config_path()
        if dev.startswith("cuda") and torch.cuda.is_available():
            mem_policy: dict[str, Any] | None = {
                "gpu_budget_absolute_gb": self.gpu_budget_gb,
                "allow_quantization": False,
                "offload_to_host": True,
                "reuse_context_cache": True,
            }
            if self.context_row_chunk is not None:
                mem_policy["context_row_chunk"] = self.context_row_chunk
            dev_str = "cuda:0" if dev == "cuda" else dev
        else:
            mem_policy = None
            dev_str = "cpu"

        nori = NoriRegressor(
            model_path=ckpt, model=self.variant, device=dev_str,
            inference_config=inductive_cfg, augmentations=self.augmentations,
            yj_skew_threshold=self.yj_skew_threshold, memory_policy=mem_policy,
            large_context_policy=None,
        )
        verify_nori_inductive_lock(nori, source_label="NoriRegWrapper._make_nori")
        return nori

    def _predict_block(self, nori: Any, X_ctx: np.ndarray, y_ctx: np.ndarray, X_qry: np.ndarray, batch_size: int) -> np.ndarray:
        if len(X_qry) == 0:
            return np.empty(0, dtype=np.float64)
        if float(np.std(y_ctx)) < 1e-12:
            return np.full(len(X_qry), float(np.mean(y_ctx)), dtype=np.float64)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nori.fit(X_ctx, y_ctx)
            verify_nori_inductive_lock(nori, source_label="NoriRegWrapper._predict_block")
            preds = [
                np.asarray(nori.predict(X_qry[s: s + batch_size]), dtype=np.float64).reshape(-1)
                for s in range(0, len(X_qry), batch_size)
            ]
        out = np.concatenate(preds, axis=0)
        return np.where(np.isfinite(out), out, self.y_mean_)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.prep_ is None or self.X_train_ is None or self.y_train_ is None:
            raise RuntimeError("NoriRegWrapper must be fitted before predict().")

        X_q = self.prep_.transform(X)
        n_q = len(X_q)
        if n_q == 0:
            return np.empty(0, dtype=np.float64)
        if self.y_constant_:
            return np.full(n_q, self.y_mean_, dtype=np.float64)

        dev = _resolve_device(self.device)
        attempts = [(dev, self.query_batch_size), (dev, max(32, self.query_batch_size // 4))]
        if dev.startswith("cuda"):
            attempts.append(("cpu", min(256, self.query_batch_size)))

        last_err: Exception | None = None
        for cur_dev, cur_bs in attempts:
            use_gpu = cur_dev.startswith("cuda") and torch.cuda.is_available()
            if use_gpu:
                release_foundation_gpu()
                try:
                    from .models import release_tfm_lease
                    release_tfm_lease()
                except Exception:
                    pass
                release_cuda()
            nori = None
            try:
                nori = self._make_nori(cur_dev)
                if self.router_ is not None:
                    q_cells = self.router_.route(self.prep_.standardize_imputed(X_q))
                    out = np.empty(n_q, dtype=np.float64)
                    for cid in np.unique(q_cells):
                        q_mask = np.where(q_cells == cid)[0]
                        c_idx = self.router_.cell_indices_[int(cid)]
                        out[q_mask] = self._predict_block(nori, self.X_train_[c_idx], self.y_train_[c_idx], X_q[q_mask], cur_bs)
                else:
                    out = self._predict_block(nori, self.X_train_, self.y_train_, X_q, cur_bs)
                return out
            except (torch.OutOfMemoryError, RuntimeError, MemoryError) as exc:
                msg = str(exc).lower()
                if not (isinstance(exc, (torch.OutOfMemoryError, MemoryError)) or ("out of memory" in msg) or ("cuda error" in msg)):
                    raise
                last_err = exc
            finally:
                if nori is not None:
                    if getattr(nori, "_predictor", None) is not None:
                        del nori._predictor
                    del nori
                if use_gpu:
                    release_cuda()

        raise RuntimeError(f"NoriRegWrapper exhausted OOM retries: {last_err}")
