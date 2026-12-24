"""Omni-Neon V6 - Integrity, Offline Lock, License Isolation & Validation Guards."""
from __future__ import annotations

import os
import re
import socket
import threading
from contextlib import contextmanager
from typing import Any, Iterable, Iterator

import numpy as np

_OFFLINE_LOCK = threading.Lock()
_OFFLINE_REFCOUNT = 0
_OFFLINE_ORIG: tuple[Any, Any, Any, dict[str, str | None]] | None = None

COMMERCIAL_ALLOWED_MODELS = frozenset({
    "kumo_medium", "kumo_large", "tabiclv2", "nori_1_5",
    "tabsil15", "tabsil15_rare_bal", "tabm_ple", "realmlp_plr", "xrfm", "modern_nca",
    "lightgbm", "lgbm_gm_xt", "lgbm_deep", "lgbm_gm_log1p", "lgbm_gm_yj", "lgbm_tuned",
    "xgboost", "xgb_gm_te", "xgb_gm_log1p", "xgb_tuned",
    "catboost",
})

RESEARCH_ONLY_MODELS = frozenset({"tabpfn35", "tabpfn35_rare_bal", "causilo15", "causilo15_cls"})


def is_model_allowed(name: str, edition: str = "commercial") -> bool:
    ed = str(edition or "commercial").lower()
    if ed in ("research", "research_max", "best"):
        return name in COMMERCIAL_ALLOWED_MODELS or name in RESEARCH_ONLY_MODELS
    return name in COMMERCIAL_ALLOWED_MODELS


def safe_probs(p: np.ndarray, n_cls: int) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([1.0 - arr, arr])
    if n_cls <= 0 or arr.ndim != 2 or arr.shape[1] != n_cls:
        raise ValueError(f"Expected {n_cls} probability columns, got {arr.shape}")
    arr = np.where(np.isfinite(arr), arr, 1.0 / n_cls)
    arr = np.clip(arr, 1e-9, 1.0)
    return arr / np.maximum(1e-12, arr.sum(axis=1, keepdims=True))


def safe_reg(p: np.ndarray, fallback: float = 0.0) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64).reshape(-1)
    return np.where(np.isfinite(arr), arr, float(fallback))


def check_finite_matrix(arr: np.ndarray) -> bool:
    a = np.asarray(arr)
    return bool(a.size > 0 and np.all(np.isfinite(a)))


@contextmanager
def offline_guard() -> Iterator[None]:
    """Thread-safe, reentrant offline guard blocking outbound sockets and HF network probes."""
    global _OFFLINE_REFCOUNT, _OFFLINE_ORIG
    env_keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY")

    def _blocked(*_a, **_kw):
        raise RuntimeError("Offline mode violation: outbound network access blocked by Omni-Neon V6.")

    with _OFFLINE_LOCK:
        if _OFFLINE_REFCOUNT == 0:
            prev_env = {k: os.environ.get(k) for k in env_keys}
            _OFFLINE_ORIG = (
                socket.create_connection,
                socket.socket.connect,
                socket.socket.connect_ex,
                prev_env,
            )
            for k in env_keys:
                os.environ[k] = "1"
            socket.create_connection = _blocked  # type: ignore[assignment]
            socket.socket.connect = _blocked     # type: ignore[assignment]
            socket.socket.connect_ex = _blocked  # type: ignore[assignment]
        _OFFLINE_REFCOUNT += 1
    try:
        yield
    finally:
        with _OFFLINE_LOCK:
            _OFFLINE_REFCOUNT = max(0, _OFFLINE_REFCOUNT - 1)
            if _OFFLINE_REFCOUNT == 0 and _OFFLINE_ORIG is not None:
                orig_create, orig_connect, orig_connect_ex, prev_env = _OFFLINE_ORIG
                _OFFLINE_ORIG = None
                socket.create_connection = orig_create
                socket.socket.connect = orig_connect
                socket.socket.connect_ex = orig_connect_ex
                for k, prev in prev_env.items():
                    if prev is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = prev


def parse_time_order(series, *, min_valid: int = 2) -> np.ndarray | None:
    """Convert a datetime or numeric time series into a monotonic float64 sort key (NaNs -> -inf)."""
    import warnings
    import pandas as pd

    if series is None:
        return None
    s = pd.Series(series).reset_index(drop=True)
    need = max(1, int(min_valid))
    if len(s) < need:
        return None
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        vals = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
        if int(np.isfinite(vals).sum()) < need:
            return None
        return np.where(np.isfinite(vals), vals, -np.inf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        try:
            dt = pd.to_datetime(s, errors="coerce", utc=True, format="mixed")
        except TypeError:
            dt = pd.to_datetime(s, errors="coerce", utc=True)
    ok = dt.notna().to_numpy()
    if int(ok.sum()) < need:
        return None
    secs = np.full(len(s), -np.inf, dtype=np.float64)
    dt_ok = dt.iloc[np.where(ok)[0]]
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    secs[ok] = (dt_ok - epoch).dt.total_seconds().to_numpy(dtype=np.float64)
    return secs


_TIME_EXCLUDE_NAME_RE = re.compile(
    r"(?:^|[_\-\s])(birth|dob|born|age|expir\w*|due_date|tenure|duration|elapsed|surv(?:iv\w*)?|target|label|outcome)(?:$|[_\-\s])",
    re.I,
)
_TIME_HINT_NAME_RE = re.compile(
    r"(^|_|-)(date|dt|time|ts|timestamp|day|datetime|visit|admit|order|event|record|log|created|updated|sampled|observed|period|month|week|year)($|_|-|\d)",
    re.I,
)
_DATE_VAL_RE = re.compile(
    r"^\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}([ T]\d{1,2}:\d{2}(:\d{2})?(\.\d+)?(Z|[+-]\d{2}:?\d{2})?)?\s*$"
)
_GROUP_EXACT_NAMES = frozenset({
    "id", "uid", "pid", "gid", "cid", "mrn", "patient", "subject", "customer", "user",
    "client", "entity", "group", "account", "member", "household", "family", "clinic",
    "hospital", "store", "shop", "device", "sensor", "vehicle", "machine", "session",
    "donor", "person", "employee", "student", "worker", "company", "org", "merchant",
    "seller", "buyer", "driver", "rider", "case", "visit", "episode", "site", "center",
})
_GROUP_SUFFIX_RE = re.compile(
    r"(?:^|[_\-\s])(patient|subject|customer|user|client|entity|group|account|member|household|family|"
    r"clinic|hospital|store|device|sensor|vehicle|machine|session|donor|person|employee|student|"
    r"company|org|merchant|case|visit|site|center|mrn|uid|pid|gid)(?:[_\-\s]?(id|key|code|num|no|uuid|guid))?$"
    r"|(?:_|-)(id|mrn|uid|pid|gid|uuid|guid)$",
    re.I,
)
_GROUP_CAMEL_SUFFIX_RE = re.compile(
    r"[a-z](?:Id|ID|Mrn|MRN|Uid|UID|Pid|PID|Gid|GID|Uuid|UUID|Guid|GUID)$"
)


def detect_structure_columns(
    df,
    *,
    exclude_cols: Iterable[str] = (),
    allow_group: bool = True,
    allow_time: bool = True,
) -> dict[str, Any]:
    """Conservatively inspect a table to auto-detect repeated-entity group ID and chronological time columns.

    Returns dict with keys:
      - groups_col: str | None (detected repeated-entity ID, never 1:1 row keys or low-card categoricals)
      - time_col  : str | None (detected true datetime/timestamp column, excluding birthdates/durations)
      - split     : 'both' | 'group' | 'time' | 'iid'
      - panel_balanced: bool (True when groups + time share the same end timestamp -> prefers chronological 'time')
      - n_groups  : int
      - n_times   : int
    """
    import pandas as pd

    excl = set(exclude_cols or ())
    n = len(df)
    if n < 20:
        return {"groups_col": None, "time_col": None, "split": "iid", "panel_balanced": False, "n_groups": 0, "n_times": 0}

    # 1. Detect true datetime/timestamp column
    best_time: tuple[tuple[int, int, float], str, np.ndarray, int] | None = None
    if allow_time:
        for c in df.columns:
            if c in excl or str(c) in excl or _TIME_EXCLUDE_NAME_RE.search(str(c)):
                continue
            s = df[c]
            is_dt = bool(pd.api.types.is_datetime64_any_dtype(s))
            if not is_dt:
                if not (s.dtype == object or isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(s)):
                    continue
                samp = s.dropna().astype(str).head(128)
                if len(samp) < 10:
                    continue
                hits = sum(1 for v in samp if _DATE_VAL_RE.match(v))
                if hits < int(0.85 * len(samp)):
                    continue
            t_ord = parse_time_order(s)
            if t_ord is None:
                continue
            fin = t_ord[np.isfinite(t_ord)]
            if len(fin) < int(0.80 * n):
                continue
            n_uniq_t = int(len(np.unique(fin)))
            if n_uniq_t < 5:
                continue
            name_bonus = 1 if _TIME_HINT_NAME_RE.search(str(c)) else 0
            score = (name_bonus, n_uniq_t, float(len(fin) / n))
            if best_time is None or score > best_time[0]:
                best_time = (score, c, t_ord, n_uniq_t)

    time_col_key = best_time[1] if best_time is not None else None
    time_col = str(time_col_key) if time_col_key is not None else None
    t_ord_best = best_time[2] if best_time is not None else None
    n_times = best_time[3] if best_time is not None else 0

    # 2. Detect repeated-entity group/ID column (zero false positives on 1:1 row IDs or ordinary categoricals)
    best_grp: tuple[tuple[int, float, int], Any, int] | None = None
    if allow_group:
        min_groups = 3 if time_col is not None else max(5, min(10, n // 40))
        max_avg_per_g = 50_000.0 if time_col is not None else 2_000.0
        for c in df.columns:
            if c in excl or str(c) in excl or c == time_col_key:
                continue
            cname = str(c).strip()
            if _TIME_EXCLUDE_NAME_RE.search(cname):
                continue
            c_norm = re.sub(r"[^a-z0-9]+", "_", cname.lower()).strip("_")
            if not (c_norm in _GROUP_EXACT_NAMES or _GROUP_SUFFIX_RE.search(cname) or _GROUP_CAMEL_SUFFIX_RE.search(cname)):
                continue
            s = df[c]
            if pd.api.types.is_bool_dtype(s):
                continue
            if pd.api.types.is_float_dtype(s):
                vals = s.dropna().to_numpy(dtype=np.float64)
                if len(vals) == 0 or not bool(np.all(np.isfinite(vals) & (vals == np.floor(vals)))):
                    continue
            nonnull = s.dropna()
            if len(nonnull) < int(0.90 * n):
                continue
            n_uniq = int(nonnull.nunique())
            if n_uniq < min_groups:
                continue
            avg_per_g = float(len(nonnull) / max(1, n_uniq))
            if not (1.25 <= avg_per_g <= max_avg_per_g):
                continue
            explicit_id = 1 if (c_norm in _GROUP_EXACT_NAMES or c_norm.endswith("_id") or bool(_GROUP_CAMEL_SUFFIX_RE.search(cname))) else 0
            score = (explicit_id, -abs(avg_per_g - 5.0), n_uniq)
            if best_grp is None or score > best_grp[0]:
                best_grp = (score, c, n_uniq)

    groups_col_key = best_grp[1] if best_grp is not None else None
    groups_col = str(groups_col_key) if groups_col_key is not None else None
    n_groups = best_grp[2] if best_grp is not None else 0

    # 3. Decide optimal split strategy (distinguish cohort group+time from balanced calendar panels)
    panel_balanced = False
    if groups_col_key is not None and time_col is not None and t_ord_best is not None:
        g_s = df[groups_col_key].astype(str)
        g_max_t = pd.DataFrame({"g": g_s.values, "t": t_ord_best}).groupby("g")["t"].max()
        g_max_fin = g_max_t[np.isfinite(g_max_t)]
        if len(g_max_fin) >= 2:
            top_share = float(g_max_fin.value_counts().iloc[0] / len(g_max_fin))
            if int(g_max_fin.nunique()) >= 3 and top_share < 0.60:
                split = "both"
            else:
                split = "time"
                panel_balanced = True
        else:
            split = "time"
            panel_balanced = True
    elif groups_col:
        split = "group"
    elif time_col:
        split = "time"
    else:
        split = "iid"

    return {
        "groups_col": groups_col,
        "time_col": time_col,
        "split": split,
        "panel_balanced": panel_balanced,
        "n_groups": n_groups,
        "n_times": n_times,
    }


def _has_valid_classes(y: np.ndarray, tr_i: np.ndarray, kind: str, n_classes: int) -> bool:
    if kind == "regression":
        return len(tr_i) >= 2
    yi_all = np.asarray(y, dtype=np.int64)
    yi = yi_all[tr_i]
    if kind == "binary":
        return len(np.unique(yi)) >= 2
    need = min(max(2, int(n_classes)), len(np.unique(yi_all)))
    return len(np.unique(yi)) >= need


class SplitError(ValueError):
    """There is no defensible validation set under the requested constraints."""


def _validate_structure(n, groups, time_order):
    if groups is not None:
        g = np.asarray(groups)
        if g.shape != (n,) or len(np.unique(g.astype(str))) < 2:
            raise SplitError("Choose a group column with at least two different groups.")
    if time_order is not None:
        t = np.asarray(time_order, dtype=np.float64)
        if t.shape != (n,) or not np.all(np.isfinite(t)):
            raise SplitError("Check the date column. Each row needs a valid date or time.")
    return groups is not None, time_order is not None


def _completion_times(groups, times):
    """The earliest cutoff at which a whole group is available for training."""
    if groups is None:
        return times
    keys, inverse = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    finished = np.full(len(keys), -np.inf)
    np.maximum.at(finished, inverse, times)
    return finished[inverse]


def _chronological_split(y, kind, groups, times, test_size):
    # Rank cuts by size without constructing a full pair of row arrays per cut.
    finished = _completion_times(groups, times)
    cuts, counts = np.unique(finished, return_counts=True)
    cuts = cuts[:-1]
    train_n = np.cumsum(counts)[:-1]
    valid_n = len(times) - np.searchsorted(np.sort(times), cuts, side="right")
    eligible = (train_n >= 2) & (valid_n > 0)
    if kind in ("binary", "multiclass"):
        classes, labels = np.unique(y, return_inverse=True)
        first = np.full(len(classes), np.inf)
        np.minimum.at(first, labels, finished)
        eligible &= (len(classes) >= 2) & (cuts >= first.max())
    choices = np.flatnonzero(eligible)
    if not len(choices):
        raise SplitError(
            "No valid earlier training rows and later test rows could be separated. "
            "Check dates and groups. For categories, include every outcome in the earlier data."
        )
    target = max(1, round(len(times) * float(test_size)))
    order = np.lexsort((-train_n[choices], np.abs(valid_n[choices] - target)))
    cut = cuts[choices[order[0]]]
    # Leave out past records of groups still active after the cutoff.
    if groups is not None:
        return np.flatnonzero(finished <= cut), np.flatnonzero(times > cut)
    ranked = np.argsort(times, kind="mergesort")
    idx = int(train_n[choices[order[0]]])
    return ranked[:idx], ranked[idx:]


def make_single_val_split(
    n_samples: int,
    y: np.ndarray,
    kind: str,
    n_classes: int,
    *,
    test_size: float = 0.20,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Single train/val split strictly respecting groups and/or chronological time_order."""
    from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit, StratifiedShuffleSplit

    has_g, has_t = _validate_structure(n_samples, groups, time_order)
    if n_samples < 2:
        raise SplitError("Add more rows to separate training from testing.")
    if has_t:
        return _chronological_split(y, kind, groups, np.asarray(time_order, dtype=np.float64), test_size)

    if has_g:
        g_arr = np.asarray(groups).astype(str)
        for r_try in range(5):
            tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed + r_try).split(np.zeros(n_samples), y, groups=g_arr))
            if len(tr_i) >= 2 and len(va_i) >= 1 and _has_valid_classes(y, tr_i, kind, n_classes):
                return np.sort(tr_i), np.sort(va_i)
        # Keep groups containing the only examples of a class in training.
        keys, inverse = np.unique(g_arr, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        blocks = np.split(order, np.cumsum(np.bincount(inverse))[:-1])
        _, labels, remaining = np.unique(y, return_inverse=True, return_counts=True)
        held = np.zeros(n_samples, dtype=bool)
        target = max(1, round(n_samples * test_size))
        size = 0
        for group in np.random.default_rng(int(seed)).permutation(len(keys)):
            rows = blocks[group]
            if n_samples - size - len(rows) < 2:
                continue
            if kind != "regression":
                ids, cnt = np.unique(labels[rows], return_counts=True)
                if np.any(cnt >= remaining[ids]) or len(remaining) < 2:
                    continue
                remaining[ids] -= cnt
            held[rows] = True
            size += len(rows)
            if size >= target:
                break
        if size:
            return np.flatnonzero(~held), np.flatnonzero(held)
        raise SplitError("More groups are needed to keep each outcome in training and test on separate groups.")

    if kind in ("binary", "multiclass"):
        yi = np.asarray(y, dtype=np.int64)
        cnts = np.bincount(yi, minlength=max(2, n_classes))
        pos_cnts = cnts[cnts > 0]
        n_present = int(len(pos_cnts))
        if n_present >= 2 and int(pos_cnts.min()) >= 2 and n_samples >= 2 * n_present:
            n_val = max(n_present, int(round(n_samples * float(test_size))))
            if n_samples - n_val >= n_present:
                try:
                    tr_i, va_i = next(StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=seed).split(np.zeros(n_samples), yi))
                    return np.sort(tr_i), np.sort(va_i)
                except ValueError:
                    pass
        # Reserve one row per class. A singleton must never be the only example in the test set.
        order = np.random.default_rng(seed).permutation(n_samples)
        _, keep = np.unique(yi[order], return_index=True)
        pool = np.delete(order, keep)
        if not len(pool) or n_present < 2:
            raise SplitError("Add more examples of each outcome before testing predictions.")
        n_val = max(1, round(n_samples * test_size))
        va_i = np.sort(pool[:n_val])
        return np.setdiff1d(np.arange(n_samples), va_i), va_i
    tr_i, va_i = next(ShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(np.zeros(n_samples)))
    return np.sort(tr_i), np.sort(va_i)


def make_cv_splits(
    n_samples: int,
    y: np.ndarray,
    kind: str,
    n_classes: int,
    n_splits: int,
    *,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], str]:
    """Canonical leakage-free CV splitter: Group+Time, StratifiedGroupKFold, Expanding TimeSeriesSplit, or Stratified/KFold."""
    from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

    has_g, has_t = _validate_structure(n_samples, groups, time_order)

    if n_splits <= 1 or n_samples < 4:
        tr_i, va_i = make_single_val_split(
            n_samples, y, kind, n_classes, test_size=0.25, groups=groups, time_order=time_order, seed=seed,
        )
        label = "group_time" if has_g and has_t else "group" if has_g else "time" if has_t else ""
        return [(tr_i, va_i)], (label + "_holdout" if label else "holdout")

    if has_g and has_t:
        t_arr = np.asarray(time_order, dtype=np.float64)
        finished = _completion_times(groups, t_arr)
        dates = np.unique(finished)
        out = []
        k = min(int(n_splits), len(dates) - 1)
        for block in np.array_split(dates, k + 1)[1:]:
            tr_i = np.flatnonzero(finished < block[0])
            # Exclude historical rows of held-out groups at or before the training boundary.
            cutoff = t_arr[tr_i].max()
            va_i = np.flatnonzero((finished <= block[-1]) & (t_arr > cutoff))
            if len(tr_i) >= 4 and len(va_i) and _has_valid_classes(y, tr_i, kind, n_classes):
                out.append((tr_i, va_i))
        if not out:
            out = [make_single_val_split(
                n_samples, y, kind, n_classes, test_size=0.25, groups=groups, time_order=time_order, seed=seed,
            )]
        return out, "group_time_expanding" if len(out) > 1 else "group_time_holdout"

    # 2. Group-aware CV (StratifiedGroupKFold for classification, shuffled-group GroupKFold for regression)
    if has_g:
        g_arr = np.asarray(groups).astype(str)
        uniq_g = np.unique(g_arr)
        k = min(int(n_splits), len(uniq_g))
        if k >= 2:
            if kind in ("binary", "multiclass"):
                yi = np.asarray(y, dtype=np.int64)
                try:
                    raw_sp = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(n_samples), yi, groups=g_arr))
                    if all(_has_valid_classes(yi, tr_i, kind, n_classes) for tr_i, _ in raw_sp):
                        return [(np.sort(tr_i), np.sort(va_i)) for tr_i, va_i in raw_sp], "stratified_group_kfold"
                except Exception:
                    pass
            # Deterministic group-ID permutation so GroupKFold isn't biased by lexical ID order
            rng = np.random.default_rng(seed)
            perm_map = {g: int(i) for i, g in enumerate(rng.permutation(uniq_g))}
            g_perm = np.array([perm_map[g] for g in g_arr], dtype=np.int64)
            raw_sp = list(GroupKFold(n_splits=k).split(np.zeros(n_samples), y, groups=g_perm))
            if all(_has_valid_classes(y, tr_i, kind, n_classes) for tr_i, _ in raw_sp):
                return [(np.sort(tr_i), np.sort(va_i)) for tr_i, va_i in raw_sp], "group_kfold"
        # Preserve group isolation with a single group-disjoint split instead of leaking groups via i.i.d. KFold
        tr_i, va_i = make_single_val_split(
            n_samples, y, kind, n_classes, test_size=0.25, groups=groups, time_order=time_order if has_t else None, seed=seed,
        )
        return [(tr_i, va_i)], "group_holdout"

    # 3. Time-ordered expanding-window CV on unique timestamps (strictly past -> future, zero tied-timestamp leakage)
    if has_t:
        t_arr = np.asarray(time_order, dtype=np.float64)
        uniq_t, t_inv = np.unique(t_arr, return_inverse=True)
        k = min(int(n_splits), max(2, min(n_samples // 10, len(uniq_t) - 1)))
        if len(uniq_t) >= 3 and k >= 2:
            t_blocks = np.array_split(np.arange(len(uniq_t)), k + 1)
            out_t: list[tuple[np.ndarray, np.ndarray]] = []
            for b in range(1, len(t_blocks)):
                if len(t_blocks[b]) == 0:
                    continue
                cut_id = int(t_blocks[b][0])
                end_id = int(t_blocks[b][-1])
                tr_i = np.where(t_inv < cut_id)[0]
                va_i = np.where((t_inv >= cut_id) & (t_inv <= end_id))[0]
                if len(tr_i) >= 4 and len(va_i) >= 1 and _has_valid_classes(y, tr_i, kind, n_classes):
                    out_t.append((tr_i, va_i))
            if len(out_t) >= 2:
                return out_t, "time_expanding"
        # Fallback to single chronological holdout if early blocks lack classes
        tr_i, va_i = make_single_val_split(
            n_samples, y, kind, n_classes, test_size=0.25, time_order=time_order, seed=seed,
        )
        return [(tr_i, va_i)], "time_holdout"

    # 4. Standard i.i.d. CV
    if kind in ("binary", "multiclass"):
        yi = np.asarray(y, dtype=np.int64)
        cnts = np.bincount(yi, minlength=max(2, n_classes))
        pos_cnts = cnts[cnts > 0]
        min_c = int(pos_cnts.min()) if len(pos_cnts) >= 2 else 0
        k = min(int(n_splits), min_c)
        if k >= 2:
            return [
                (np.sort(tr_i), np.sort(va_i))
                for tr_i, va_i in StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(n_samples), yi)
            ], "stratified_kfold"
        tr_i, va_i = make_single_val_split(n_samples, yi, kind, n_classes, test_size=0.25, seed=seed)
        return [(tr_i, va_i)], "holdout"
    return [
        (np.sort(tr_i), np.sort(va_i))
        for tr_i, va_i in KFold(n_splits=min(int(n_splits), n_samples), shuffle=True, random_state=seed).split(np.zeros(n_samples))
    ], "kfold"
