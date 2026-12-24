"""Omni-Neon V6 - Universal Multi-Table Relational Joiner & Strictly Causal Time-Series Lags.

Commercial-safe, zero-leakage utilities extending Omni-Neon beyond flat i.i.d. tables:
  1. Multi-table relational aggregation (1-to-many secondary tables joined by foreign key).
  2. Strictly causal time-series lag & rolling-window generator (shift(1) per entity/global).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .integrity import parse_time_order
from .table_reader import read_frame


def _norm_key_series(s: pd.Series, *, na_token: str = "__OMNI_NA__") -> pd.Series:
    """Normalize join/group keys so integral float64 (`1.0` from CSV NaNs) matches int64 (`1`)."""
    if pd.api.types.is_integer_dtype(s):
        return s.astype("string").fillna(na_token).astype(str)
    if pd.api.types.is_float_dtype(s):
        arr = s.to_numpy(dtype=np.float64, copy=False)
        out: list[str] = []
        for v in arr:
            if not np.isfinite(v):
                out.append(na_token)
            elif v == np.floor(v) and abs(v) < 1e15:
                out.append(str(int(v)))
            else:
                out.append(str(v))
        return pd.Series(out, index=s.index, dtype="object")
    return s.astype("string").fillna(na_token).astype(str)


def parse_table_specs(raw_specs: list[str], default_key: str | None = None) -> list[dict[str, str | None]]:
    """Parse CLI specs of form `path[:key[:time_col]]` safely (preserving Windows drive letters `C:\\...`)."""
    out: list[dict[str, str | None]] = []
    for raw in raw_specs:
        s = str(raw).strip()
        if not s:
            continue
        # Protect Windows drive prefix like `C:\` or `D:/` before splitting on `:`
        prefix = ""
        rest = s
        if len(s) >= 3 and s[1] == ":" and s[0].isalpha() and s[2] in ("\\", "/"):
            prefix = s[:2]
            rest = s[2:]
        parts = rest.split(":")
        path_str = prefix + parts[0]
        key = parts[1].strip() if len(parts) >= 2 and parts[1].strip() else default_key
        tcol = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else None
        out.append({"path": path_str, "key": key, "time_col": tcol})
    return out


def _aggregate_child_table(
    child_df: pd.DataFrame,
    key: str,
    prefix: str,
    *,
    time_col: str | None = None,
    schema_in: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if key not in child_df.columns:
        raise ValueError(f"Join key '{key}' not found in secondary table '{prefix}'.")
    d = child_df.copy()
    d = d.loc[d[key].notna()].copy()
    d[key] = _norm_key_series(d[key], na_token="__OMNI_CHILD_NA__")
    has_t = bool(time_col and time_col in d.columns)
    if has_t:
        t_ord = parse_time_order(d[time_col], min_valid=1)
        if t_ord is not None:
            d["__omni_t_ord"] = t_ord
            d["__omni_t_miss"] = (~np.isfinite(t_ord)).astype(np.int8)
            d = d.sort_values([key, "__omni_t_miss", "__omni_t_ord"], kind="mergesort")
        else:
            has_t = False

    g = d.groupby(key, sort=False)
    out = pd.DataFrame(index=g.size().index)
    out.index.name = key
    row_cnt = g.size().astype(np.float32)
    out[f"{prefix}__row_cnt"] = row_cnt

    if schema_in is not None:
        num_cols = list(schema_in.get("num_cols") or [])
        cat_top: dict[str, list[str]] = dict(schema_in.get("cat_top") or {})
        cat_cols = list(schema_in.get("cat_cols") or [])
        dt_scales_in: dict[str, float] = dict(schema_in.get("dt_scales") or {})
        span_scale_in = schema_in.get("time_span_scale")
    else:
        num_cols = []
        cat_cols = []
        cat_top = {}
        dt_scales_in = {}
        span_scale_in = None
        for c in d.columns:
            if c in (key, time_col, "__omni_t_ord", "__omni_t_miss"):
                continue
            if pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]):
                if int(d[c].nunique(dropna=True)) >= 2:
                    num_cols.append(c)
            else:
                nu = int(d[c].astype("string").nunique(dropna=True))
                if nu >= 2:
                    cat_cols.append(c)
                    if nu <= 20:
                        vc = d[c].astype("string").dropna().astype(str).value_counts().head(5)
                        cat_top[c] = [str(v) for v in vc.index.tolist()]
        # Cap extreme wide child tables cleanly
        num_cols = num_cols[:40]
        cat_cols = cat_cols[:15]

    time_span_scale: float | None = None
    if has_t:
        t_fin = d.loc[np.isfinite(d["__omni_t_ord"].to_numpy(dtype=np.float64))]
        if len(t_fin) > 0:
            gt = t_fin.groupby(key, sort=False)["__omni_t_ord"]
            raw_span = (gt.max() - gt.min()).astype(np.float64)
            pos_sp = np.isfinite(raw_span) & (raw_span > 0.0)
            if span_scale_in is not None and np.isfinite(float(span_scale_in)) and float(span_scale_in) > 0.0:
                time_span_scale = float(span_scale_in)
            else:
                time_span_scale = max(1e-6, float(np.nanmedian(raw_span[pos_sp])) if np.any(pos_sp) else 1.0)
            norm_span = np.where(np.isfinite(raw_span), np.clip(raw_span / time_span_scale, 0.0, 1e9), 0.0)
            span_s = pd.Series(norm_span, index=raw_span.index, dtype=np.float32)
            out[f"{prefix}__time_span"] = span_s
            rc_aligned = row_cnt.reindex(span_s.index).fillna(0.0).to_numpy(dtype=np.float64)
            out[f"{prefix}__event_rate"] = pd.Series(
                (rc_aligned / (1.0 + norm_span)).astype(np.float32),
                index=span_s.index,
            )

    dt_scales: dict[str, float] = {}
    for c in num_cols:
        if c not in d.columns:
            continue
        vals = pd.to_numeric(d[c], errors="coerce")
        sub = pd.DataFrame({key: d[key].values, "v": vals.values})
        if has_t:
            sub["t"] = d["__omni_t_ord"].values
        sub = sub.dropna(subset=["v"])
        if len(sub) == 0:
            continue
        gs = sub.groupby(key, sort=False)
        if has_t:
            sub_t = sub.loc[np.isfinite(sub["t"].to_numpy(dtype=np.float64))]
            gs_t = sub_t.groupby(key, sort=False) if len(sub_t) > 0 else None
            fv = gs_t["v"].first().reindex(gs.size().index).fillna(gs["v"].first()) if gs_t is not None else gs["v"].first()
            lv = gs_t["v"].last().reindex(gs.size().index).fillna(gs["v"].last()) if gs_t is not None else gs["v"].last()
        else:
            sub_t = None
            gs_t = None
            fv, lv = gs["v"].first(), gs["v"].last()
        mv = gs["v"].mean()
        out[f"{prefix}__{c}_first"] = fv.astype(np.float32)
        out[f"{prefix}__{c}_last"] = lv.astype(np.float32)
        out[f"{prefix}__{c}_mean"] = mv.astype(np.float32)
        out[f"{prefix}__{c}_sum"] = gs["v"].sum().astype(np.float32)
        out[f"{prefix}__{c}_median"] = gs["v"].median().astype(np.float32)
        out[f"{prefix}__{c}_q25"] = gs["v"].quantile(0.25).astype(np.float32)
        out[f"{prefix}__{c}_q75"] = gs["v"].quantile(0.75).astype(np.float32)
        out[f"{prefix}__{c}_min"] = gs["v"].min().astype(np.float32)
        out[f"{prefix}__{c}_max"] = gs["v"].max().astype(np.float32)
        out[f"{prefix}__{c}_std"] = gs["v"].std().fillna(0.0).astype(np.float32)
        out[f"{prefix}__{c}_delta"] = (lv - fv).astype(np.float32)
        out[f"{prefix}__{c}_last_minus_mean"] = (lv - mv).astype(np.float32)
        if has_t:
            if gs_t is not None:
                dt_s = (gs_t["t"].last() - gs_t["t"].first()).reindex(lv.index).astype(np.float64)
            else:
                dt_s = pd.Series(np.nan, index=lv.index, dtype=np.float64)
            dt = dt_s.to_numpy(dtype=np.float64)
            fin_pos = np.isfinite(dt) & (dt > 0)
            # Reuse training dt_scale on query for exact B=1 == B=N slope scale parity
            if c in dt_scales_in:
                dt_scale = max(1e-6, float(dt_scales_in[c]))
            else:
                dt_scale = max(1e-6, float(np.nanmedian(dt[fin_pos])) if np.any(fin_pos) else 1.0)
            dt_scales[c] = dt_scale
            raw_slope = np.where(fin_pos, (lv.to_numpy(dtype=np.float64) - fv.to_numpy(dtype=np.float64)) / (dt / dt_scale), 0.0)
            slope = np.where(np.isfinite(raw_slope), np.clip(raw_slope, -1e12, 1e12), 0.0)
            out[f"{prefix}__{c}_slope"] = pd.Series(slope, index=lv.index, dtype=np.float32)

    for c in cat_cols:
        if c not in d.columns:
            continue
        s = _norm_key_series(d[c], na_token="__MISS__")
        sub = pd.DataFrame({key: d[key].values, "v": s.values})
        gs = sub.groupby(key, sort=False)["v"]
        out[f"{prefix}__{c}_nunique"] = gs.nunique().astype(np.float32)
        if has_t:
            fin_cat = d.loc[np.isfinite(d["__omni_t_ord"].to_numpy(dtype=np.float64))]
            if len(fin_cat) > 0:
                s_fin = _norm_key_series(fin_cat[c], na_token="__MISS__")
                last_fin = pd.DataFrame({key: fin_cat[key].values, "v": s_fin.values}).groupby(key, sort=False)["v"].last()
                out[f"{prefix}__{c}_last"] = last_fin.reindex(gs.size().index).fillna(gs.last()).astype("object")
            else:
                out[f"{prefix}__{c}_last"] = gs.last().astype("object")
        else:
            out[f"{prefix}__{c}_last"] = gs.last().astype("object")
        vc_pair = sub.groupby([key, "v"], sort=False).size().reset_index(name="_n")
        vc_pair = vc_pair.sort_values([key, "_n", "v"], ascending=[True, False, True], kind="mergesort")
        mode_s = vc_pair.drop_duplicates(subset=[key], keep="first").set_index(key)["v"]
        out[f"{prefix}__{c}_mode"] = mode_s.astype("object")
        if c in cat_top:
            for val in cat_top[c]:
                safe_v = "".join(ch if ch.isalnum() else "_" for ch in val)[:24]
                col_h = f"{prefix}__{c}_has_{safe_v}"
                if col_h not in out.columns:
                    out[col_h] = (sub["v"] == val).groupby(sub[key], sort=False).any().astype(np.float32)

    schema = {
        "prefix": prefix,
        "key": key,
        "time_col": time_col if has_t else None,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "cat_top": cat_top,
        "dt_scales": dt_scales,
        "time_span_scale": time_span_scale,
        "out_cols": list(out.columns),
    }
    return out.reset_index(), schema


def join_relational_tables(
    base_df: pd.DataFrame,
    specs: list[dict[str, str | None]],
    *,
    schemas_in: list[dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Join secondary 1-to-many tables onto `base_df` cleanly with consistent train/query schema."""
    if not specs:
        return base_df, []
    merged = base_df.copy()
    schemas_out: list[dict[str, Any]] = []
    used_prefixes: set[str] = set()
    for idx, sp in enumerate(specs):
        p = Path(str(sp["path"]))
        if not p.is_file():
            raise FileNotFoundError(f"Relational table not found: {p}")
        child = read_frame(pd, p, columns=None, notes=[], skip_bad=False, max_bad_frac=0.0)
        key = sp.get("key")
        if not key:
            shared = [c for c in child.columns if c in merged.columns]
            if not shared:
                raise ValueError(f"Could not auto-detect join key between base table and {p.name}; specify `path:key`.")
            key = shared[0]
        if key not in merged.columns:
            raise ValueError(f"Join key '{key}' not found in primary table.")
        sch_in = schemas_in[idx] if (schemas_in is not None and idx < len(schemas_in)) else None
        if sch_in is not None and sch_in.get("prefix"):
            prefix = str(sch_in["prefix"])
        else:
            base_pre = "".join(ch if ch.isalnum() else "_" for ch in p.stem).strip("_")[:20] or f"rel{idx}"
            prefix = base_pre if base_pre not in used_prefixes else f"{base_pre}_{idx}"
        used_prefixes.add(prefix)
        eff_tcol = sp.get("time_col") or (sch_in.get("time_col") if sch_in is not None else None)
        agg_df, sch = _aggregate_child_table(child, key, prefix, time_col=eff_tcol, schema_in=sch_in)
        if sch_in is not None:
            for col in sch_in.get("out_cols", []):
                if col not in agg_df.columns:
                    agg_df[col] = np.nan
            agg_df = agg_df[[key] + list(sch_in.get("out_cols", []))]
        merged["__omni_join_key"] = _norm_key_series(merged[key], na_token="__OMNI_BASE_NA__")
        agg_df = agg_df.rename(columns={key: "__omni_join_key"})
        merged = merged.merge(agg_df, on="__omni_join_key", how="left")
        merged = merged.drop(columns=["__omni_join_key"])
        # Fill count columns with 0 for unmatched entities
        cnt_col = f"{prefix}__row_cnt"
        if cnt_col in merged.columns:
            merged[cnt_col] = merged[cnt_col].fillna(0.0).astype(np.float32)
        schemas_out.append(sch)
    return merged, schemas_out


def add_causal_time_features(
    df: pd.DataFrame,
    time_col: str,
    *,
    target_col: str | None = None,
    groups_col: str | None = None,
    exclude_cols: Iterable[str] | None = None,
    lags: tuple[int, ...] = (1, 2, 3, 7),
    windows: tuple[int, ...] = (3, 7, 14),
    history_df: pd.DataFrame | None = None,
    lag_cols_in: list[str] | None = None,
    med_dt_in: float | None = None,
    max_num_cols: int = 4,
    freeze_history: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strictly causal (`shift(1)`) time-series lag & rolling-window generator (zero future leakage).

    Works on single tables (global time order) or panel tables (`groups_col` per entity).
    When `history_df` is supplied for test/query rows, causal lags seamlessly carry over from training tail
    (including 1-row future query CSVs!).
    """
    def _empty_ts_out() -> tuple[pd.DataFrame, dict[str, Any]]:
        if not lag_cols_in:
            return df, {}
        out_e = df.copy().reset_index(drop=True)
        added_e = ["ts__dt_norm"]
        out_e["ts__dt_norm"] = np.full(len(out_e), np.nan, dtype=np.float32)
        for c in lag_cols_in:
            for lg in lags:
                k = f"ts__{c}_lag{lg}"
                out_e[k] = np.full(len(out_e), np.nan, dtype=np.float32)
                added_e.append(k)
            for w in windows:
                for tag in ("rmean", "rstd"):
                    k = f"ts__{c}_{tag}{w}"
                    out_e[k] = np.full(len(out_e), np.nan, dtype=np.float32)
                    added_e.append(k)
        return out_e, {"time_col": time_col, "groups_col": groups_col, "lag_cols": list(lag_cols_in), "added_cols": added_e, "med_dt": float(med_dt_in or 1.0)}

    if not time_col or time_col not in df.columns or len(df) == 0:
        return _empty_ts_out()
    use_grp = bool(groups_col and groups_col in df.columns)
    has_hist = bool(
        history_df is not None
        and len(history_df) > 0
        and time_col in history_df.columns
        and ((not use_grp) or (groups_col in history_df.columns))
    )
    if len(df) < 2 and not has_hist:
        return _empty_ts_out()

    n_cur = len(df)
    if has_hist and history_df is not None:
        h = history_df.copy()
        h["__omni_is_q"] = 0
        q = df.copy()
        q["__omni_is_q"] = 1
        q["__omni_orig_pos"] = np.arange(n_cur, dtype=np.int64)
        h["__omni_orig_pos"] = -1
        work = pd.concat([h, q], axis=0, ignore_index=True)
    else:
        work = df.copy().reset_index(drop=True)
        work["__omni_is_q"] = 1
        work["__omni_orig_pos"] = np.arange(n_cur, dtype=np.int64)

    w_ord = parse_time_order(work[time_col], min_valid=1)
    if w_ord is None:
        return _empty_ts_out()
    work["__omni_t_ord"] = w_ord
    if use_grp:
        work["__omni_grp"] = _norm_key_series(work[groups_col], na_token="__OMNI_GRP_NA__")
    else:
        work["__omni_grp"] = "__OMNI_ALL__"

    # Identify numeric columns eligible for causal lags (include target_col ONLY via strict past timestamp shift!)
    excl_set = set(exclude_cols or ())
    if lag_cols_in is not None:
        lag_cols = [c for c in lag_cols_in if c not in excl_set]
    else:
        lag_cols = []
        if target_col and target_col in work.columns and target_col not in excl_set and pd.api.types.is_numeric_dtype(work[target_col]):
            lag_cols.append(target_col)
        skip = {time_col, target_col, groups_col, "__omni_is_q", "__omni_orig_pos", "__omni_t_ord", "__omni_grp"} | excl_set
        scored_exog: list[tuple[float, str]] = []
        # Sort finite timestamps by (group, time) so lag-1 autocorrelation reflects true within-entity temporal order
        fin_w = work.loc[np.isfinite(work["__omni_t_ord"].to_numpy(dtype=np.float64))].sort_values(
            ["__omni_grp", "__omni_t_ord"], kind="mergesort"
        )
        for c in work.columns:
            if c in skip:
                continue
            if pd.api.types.is_numeric_dtype(work[c]) and not pd.api.types.is_bool_dtype(work[c]):
                v = pd.to_numeric(fin_w[c], errors="coerce").to_numpy(dtype=np.float64)
                fin = v[np.isfinite(v)]
                if len(fin) < 5 or len(np.unique(fin)) < 5:
                    continue
                # Skip strict monotonic 1-step row indices (e.g. 0,1,2,3...)
                dv = np.diff(fin[: min(len(fin), 200)])
                if len(dv) >= 4 and np.all(dv == 1.0):
                    continue
                # Score by within-group lag-1 temporal autocorrelation
                ac = 0.0
                v_s = pd.Series(v, index=fin_w.index)
                v_prev = v_s.groupby(fin_w["__omni_grp"], sort=False).shift(1).to_numpy(dtype=np.float64)
                ok_p = np.isfinite(v) & np.isfinite(v_prev)
                if int(ok_p.sum()) >= 10 and np.std(v[ok_p]) > 1e-12 and np.std(v_prev[ok_p]) > 1e-12:
                    r1 = float(np.corrcoef(v_prev[ok_p], v[ok_p])[0, 1])
                    if np.isfinite(r1):
                        ac = abs(r1)
                scored_exog.append((ac, c))
        scored_exog.sort(key=lambda t: -t[0])
        lag_cols.extend([c for _, c in scored_exog[:max_num_cols]])

    # Collapse per (group, timestamp) strictly over FINITE timestamps (zero -np.inf leakage & zero tied-time leakage!)
    present_lags = [c for c in lag_cols if c in work.columns]
    added: list[str] = ["ts__dt_norm"]
    for c in lag_cols:
        for lg in lags:
            added.append(f"ts__{c}_lag{lg}")
        for w in windows:
            added.extend([f"ts__{c}_rmean{w}", f"ts__{c}_rstd{w}"])

    if freeze_history and has_hist:
        # Strict B=1 == B=N serving parity: query rows lookup strictly earlier frozen history via backward asof join
        h_only = work.loc[(work["__omni_is_q"] == 0) & np.isfinite(work["__omni_t_ord"].to_numpy(dtype=np.float64))]
        h_frame = pd.DataFrame({
            "__omni_grp": h_only["__omni_grp"].values,
            "__omni_t_ord": h_only["__omni_t_ord"].values,
        })
        for c in present_lags:
            h_frame[c] = pd.to_numeric(h_only[c], errors="coerce").to_numpy(dtype=np.float64)
        h_agg = (
            h_frame.groupby(["__omni_grp", "__omni_t_ord"], sort=True, as_index=False)[present_lags].mean()
            if present_lags
            else h_frame[["__omni_grp", "__omni_t_ord"]].drop_duplicates().sort_values(["__omni_grp", "__omni_t_ord"], kind="mergesort").reset_index(drop=True)
        )
        h_agg = h_agg.sort_values(["__omni_grp", "__omni_t_ord"], kind="mergesort").reset_index(drop=True)
        prev_ht = h_agg.groupby("__omni_grp", sort=False)["__omni_t_ord"].shift(1)
        dt_h = (h_agg["__omni_t_ord"] - prev_ht).to_numpy(dtype=np.float64)
        fin_dt_h = np.isfinite(dt_h) & (dt_h > 0)
        med_dt = float(med_dt_in) if (med_dt_in is not None and np.isfinite(med_dt_in) and med_dt_in > 0) else (float(np.nanmedian(dt_h[fin_dt_h])) if np.any(fin_dt_h) else 1.0)
        h_agg["__omni_h_t"] = h_agg["__omni_t_ord"].to_numpy(dtype=np.float64)
        for c in lag_cols:
            if c not in present_lags:
                for lg in lags:
                    h_agg[f"ts__{c}_lag{lg}"] = np.float32(np.nan)
                for w in windows:
                    h_agg[f"ts__{c}_rmean{w}"] = np.float32(np.nan)
                    h_agg[f"ts__{c}_rstd{w}"] = np.float32(np.nan)
                continue
            gb_h = h_agg.groupby("__omni_grp", sort=False)[c]
            for lg in lags:
                # At history row t_h < t_q, lag1 is value at t_h (shift(0)), lag2 is shift(1), etc.
                h_agg[f"ts__{c}_lag{lg}"] = gb_h.shift(max(0, int(lg) - 1)).to_numpy(dtype=np.float32)
            for w in windows:
                k_m, k_s = f"ts__{c}_rmean{w}", f"ts__{c}_rstd{w}"
                rm = h_agg[c].groupby(h_agg["__omni_grp"], sort=False).rolling(w, min_periods=1).mean().reset_index(level=0, drop=True).reindex(h_agg.index)
                rs = h_agg[c].groupby(h_agg["__omni_grp"], sort=False).rolling(w, min_periods=2).std().reset_index(level=0, drop=True).reindex(h_agg.index)
                rm_np = rm.to_numpy(dtype=np.float32)
                rs_np = rs.to_numpy(dtype=np.float32)
                h_agg[k_m] = rm_np
                h_agg[k_s] = np.where(np.isfinite(rm_np), np.where(np.isfinite(rs_np), rs_np, 0.0), np.nan).astype(np.float32)

        q_only = work.loc[work["__omni_is_q"] == 1, ["__omni_grp", "__omni_t_ord", "__omni_orig_pos"]].copy()
        q_fin_mask = np.isfinite(q_only["__omni_t_ord"].to_numpy(dtype=np.float64))
        out = df.copy().reset_index(drop=True)
        for k in added:
            out[k] = np.full(len(out), np.nan, dtype=np.float32)
        if np.any(q_fin_mask) and len(h_agg) > 0:
            q_fin = q_only.loc[q_fin_mask].sort_values("__omni_t_ord", kind="mergesort")
            h_sorted = h_agg.sort_values("__omni_t_ord", kind="mergesort")
            lag_only_cols = [k for k in added if k != "ts__dt_norm"]
            joined = pd.merge_asof(
                q_fin,
                h_sorted[["__omni_grp", "__omni_t_ord", "__omni_h_t"] + lag_only_cols],
                on="__omni_t_ord",
                by="__omni_grp",
                direction="backward",
                allow_exact_matches=False,
            )
            pos_arr = joined["__omni_orig_pos"].to_numpy(dtype=np.int64)
            dt_q = (joined["__omni_t_ord"].to_numpy(dtype=np.float64) - joined["__omni_h_t"].to_numpy(dtype=np.float64))
            dt_norm_q = np.where(np.isfinite(dt_q) & (dt_q > 0), dt_q / max(1e-6, med_dt), np.nan).astype(np.float32)
            out.iloc[pos_arr, out.columns.get_loc("ts__dt_norm")] = dt_norm_q
            for k in lag_only_cols:
                out.iloc[pos_arr, out.columns.get_loc(k)] = joined[k].to_numpy(dtype=np.float32)
        meta = {
            "time_col": time_col, "groups_col": groups_col if use_grp else None,
            "lag_cols": lag_cols, "added_cols": added, "med_dt": med_dt,
        }
        return out, meta

    fin_mask_w = np.isfinite(work["__omni_t_ord"].to_numpy(dtype=np.float64))
    w_fin = work.loc[fin_mask_w]
    if has_hist:
        # Never let query rows overwrite/average existing history timestamps
        h_keys = set(
            zip(
                w_fin.loc[w_fin["__omni_is_q"] == 0, "__omni_grp"].tolist(),
                w_fin.loc[w_fin["__omni_is_q"] == 0, "__omni_t_ord"].tolist(),
            )
        )
        if h_keys:
            keep_m = [
                (is_q == 0) or ((g, t) not in h_keys)
                for is_q, g, t in zip(w_fin["__omni_is_q"].tolist(), w_fin["__omni_grp"].tolist(), w_fin["__omni_t_ord"].tolist())
            ]
            w_fin = w_fin.loc[keep_m]
    t_frame = pd.DataFrame({
        "__omni_grp": w_fin["__omni_grp"].values,
        "__omni_t_ord": w_fin["__omni_t_ord"].values,
    })
    for c in present_lags:
        t_frame[c] = pd.to_numeric(w_fin[c], errors="coerce").to_numpy(dtype=np.float64)
    # Only finite timestamps contribute to history; preserve unique sorted (group, timestamp) table
    t_agg = (
        t_frame.groupby(["__omni_grp", "__omni_t_ord"], sort=True, as_index=False)[present_lags].mean()
        if present_lags
        else t_frame[["__omni_grp", "__omni_t_ord"]].drop_duplicates().sort_values(["__omni_grp", "__omni_t_ord"], kind="mergesort").reset_index(drop=True)
    )
    t_agg = t_agg.sort_values(["__omni_grp", "__omni_t_ord"], kind="mergesort").reset_index(drop=True)

    # Strictly causal time-delta since strictly-earlier timestamp
    prev_t = t_agg.groupby("__omni_grp", sort=False)["__omni_t_ord"].shift(1)
    dt = (t_agg["__omni_t_ord"] - prev_t).to_numpy(dtype=np.float64)
    fin_dt = np.isfinite(dt) & (dt > 0)
    if med_dt_in is not None and np.isfinite(med_dt_in) and med_dt_in > 0:
        med_dt = float(med_dt_in)
    else:
        med_dt = float(np.nanmedian(dt[fin_dt])) if np.any(fin_dt) else 1.0
    t_agg["ts__dt_norm"] = np.where(np.isfinite(dt), dt / max(1e-6, med_dt), np.nan).astype(np.float32)

    for c in lag_cols:
        if c not in present_lags:
            for lg in lags:
                t_agg[f"ts__{c}_lag{lg}"] = np.float32(np.nan)
            for w in windows:
                t_agg[f"ts__{c}_rmean{w}"] = np.float32(np.nan)
                t_agg[f"ts__{c}_rstd{w}"] = np.float32(np.nan)
            continue
        gb = t_agg.groupby("__omni_grp", sort=False)[c]
        shifted = gb.shift(1)
        for lg in lags:
            t_agg[f"ts__{c}_lag{lg}"] = gb.shift(lg).to_numpy(dtype=np.float32)
        for w in windows:
            k_m, k_s = f"ts__{c}_rmean{w}", f"ts__{c}_rstd{w}"
            rm = shifted.groupby(t_agg["__omni_grp"], sort=False).rolling(w, min_periods=1).mean().reset_index(level=0, drop=True).reindex(t_agg.index)
            rs = shifted.groupby(t_agg["__omni_grp"], sort=False).rolling(w, min_periods=2).std().reset_index(level=0, drop=True).reindex(t_agg.index)
            rm_np = rm.to_numpy(dtype=np.float32)
            rs_np = rs.to_numpy(dtype=np.float32)
            # Keep rstd=NaN when no prior rows exist (rmean is NaN); set 0.0 only when count==1
            t_agg[k_m] = rm_np
            t_agg[k_s] = np.where(np.isfinite(rm_np), np.where(np.isfinite(rs_np), rs_np, 0.0), np.nan).astype(np.float32)

    q_part = work.loc[work["__omni_is_q"] == 1, ["__omni_grp", "__omni_t_ord", "__omni_orig_pos"]].merge(
        t_agg[["__omni_grp", "__omni_t_ord"] + added], on=["__omni_grp", "__omni_t_ord"], how="left",
    ).sort_values("__omni_orig_pos", kind="mergesort")
    out = df.copy().reset_index(drop=True)
    for k in added:
        out[k] = q_part[k].to_numpy(dtype=np.float32)
    meta = {
        "time_col": time_col, "groups_col": groups_col if use_grp else None,
        "lag_cols": lag_cols, "added_cols": added, "med_dt": med_dt,
    }
    return out, meta


def select_auto_causal_ts_features(
    df_tr: pd.DataFrame,
    y_tr: np.ndarray,
    kind: str,
    n_classes: int,
    time_col: str,
    target_col: str,
    *,
    groups_col: str | None = None,
    split_groups: np.ndarray | None = None,
    exclude_cols: Iterable[str] | None = None,
    event_tr: np.ndarray | None = None,
    allow_target_lags: bool = False,
    n_folds: int = 3,
    min_gain_rel: float = 0.005,
    min_target_gain_rel: float = 0.010,
    max_rows: int = 12_000,
    n_jobs: int = 4,
) -> dict[str, Any]:
    """Chronological CV auto-gate deciding whether strictly causal lags improve accuracy.

    Evaluates strictly causal exogenous lags (`target_col=None`) inside expanding chronological
    (or group-time) folds against the baseline table (which already has calendar features from
    `UniversalSchemaCleaner`). Optionally evaluates 1-step-ahead target lags only when
    `allow_target_lags=True` (strictly 1-step query horizon, zero multi-step NaN shift).
    """
    res: dict[str, Any] = {
        "mode": "auto",
        "use_ts_lags": False,
        "use_target_lags": False,
        "groups_col": groups_col,
        "time_col": time_col,
        "exog_gain_rel": None,
        "target_gain_rel": None,
        "reason": "ineligible",
    }
    if not time_col or time_col not in df_tr.columns or len(df_tr) < 24:
        res["reason"] = "series too short (<24 rows)"
        return res

    t_ord = parse_time_order(df_tr[time_col])
    if t_ord is None:
        res["reason"] = "time column unparseable"
        return res
    fin_t = t_ord[np.isfinite(t_ord)]
    if len(fin_t) < 20 or len(np.unique(fin_t)) < 10:
        res["reason"] = "too few distinct timestamps (<10)"
        return res

    use_grp = bool(groups_col and groups_col in df_tr.columns)
    if use_grp:
        vc = _norm_key_series(df_tr[groups_col], na_token="__OMNI_NA__").value_counts()
        if len(vc) == 0 or (float(vc.median()) < 3.0 and not (float(vc.mean()) >= 3.0 and float((vc >= 3).mean()) >= 0.40)):
            res["reason"] = f"insufficient history depth per group (median={float(vc.median()) if len(vc) else 0.0:.1f} < 3)"
            return res

    # Subsample most recent rows on very large tables so the gate stays sub-second
    n_all = len(df_tr)
    if n_all > max_rows:
        ord_idx = np.argsort(t_ord, kind="mergesort")[-max_rows:]
        ord_idx = np.sort(ord_idx)
        df_sub = df_tr.iloc[ord_idx].reset_index(drop=True)
        y_sub = np.asarray(y_tr)[ord_idx]
        ev_sub = np.asarray(event_tr)[ord_idx] if event_tr is not None else None
        sg_sub = np.asarray(split_groups)[ord_idx] if split_groups is not None else None
        t_sub = t_ord[ord_idx]
    else:
        df_sub = df_tr.reset_index(drop=True)
        y_sub = np.asarray(y_tr)
        ev_sub = np.asarray(event_tr) if event_tr is not None else None
        sg_sub = np.asarray(split_groups) if split_groups is not None else None
        t_sub = t_ord

    excl_set = set(exclude_cols or ())
    feat_base = [c for c in df_sub.columns if c != target_col and c not in excl_set]
    if not feat_base:
        res["reason"] = "no base features"
        return res

    try:
        import lightgbm as lgb
        from sklearn.metrics import log_loss

        from .features import UniversalSchemaCleaner, encode_numeric_freq, sanitize_tree_frames
        from .integrity import make_cv_splits, safe_probs
        from .survival import harrell_c_index

        cv_kind = "binary" if kind == "survival" else kind
        cv_y = ev_sub if (kind == "survival" and ev_sub is not None) else y_sub
        cv_ncls = 2 if kind == "survival" else max(2, int(n_classes))
        splits, _ = make_cv_splits(
            len(df_sub), cv_y, cv_kind, cv_ncls, min(3, max(2, int(n_folds))),
            groups=sg_sub, time_order=t_sub, seed=42,
        )
        if not splits:
            res["reason"] = "no valid chronological folds"
            return res

        can_tgt = bool(
            allow_target_lags
            and kind != "survival"
            and target_col in df_sub.columns
            and pd.api.types.is_numeric_dtype(df_sub[target_col])
        )

        n_sub = len(df_sub)
        if kind in ("binary", "multiclass"):
            oof_base = np.zeros((n_sub, n_classes), dtype=np.float64)
            oof_exog = np.zeros((n_sub, n_classes), dtype=np.float64)
            oof_tgt = np.zeros((n_sub, n_classes), dtype=np.float64) if can_tgt else None
        else:
            oof_base = np.zeros(n_sub, dtype=np.float64)
            oof_exog = np.zeros(n_sub, dtype=np.float64)
            oof_tgt = np.zeros(n_sub, dtype=np.float64) if can_tgt else None
        ev_mask = np.zeros(n_sub, dtype=bool)
        any_exog_cols = False
        any_tgt_cols = False

        def _fit_pred_lgb(Xtr_f: pd.DataFrame, ytr_f: np.ndarray, Xva_f: pd.DataFrame, evtr_f: np.ndarray | None) -> np.ndarray:
            Xtr_s, Xva_s = sanitize_tree_frames(Xtr_f, Xva_f)
            mcs = max(5, min(20, len(Xtr_s) // 10))
            common = dict(
                n_estimators=80, learning_rate=0.07, num_leaves=31,
                min_child_samples=mcs, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
                random_state=42, verbosity=-1, n_jobs=max(1, int(n_jobs)),
            )
            if kind == "survival":
                from .survival import rmst_pseudo_risk
                ev_a = (np.asarray(evtr_f, dtype=np.int64) > 0).astype(np.int64) if evtr_f is not None else np.ones(len(ytr_f), dtype=np.int64)
                if int(ev_a.sum()) < 4:
                    return np.zeros(len(Xva_s), dtype=np.float64)
                t_pos = np.maximum(1e-6, np.asarray(ytr_f, dtype=np.float64))
                y_risk = rmst_pseudo_risk(t_pos, ev_a).astype(np.float64)
                m = lgb.LGBMRegressor(**common)
                m.fit(Xtr_s, y_risk)
                return np.asarray(m.predict(Xva_s), dtype=np.float64)
            if kind == "regression":
                m = lgb.LGBMRegressor(**common)
                m.fit(Xtr_s, ytr_f)
                return np.asarray(m.predict(Xva_s), dtype=np.float64)
            yi_f = ytr_f.astype(np.int64)
            uniq_c = np.unique(yi_f)
            if len(uniq_c) < 2:
                out_u = np.full((len(Xva_s), n_classes), 1e-6, dtype=np.float64)
                if len(uniq_c) == 1 and 0 <= int(uniq_c[0]) < n_classes:
                    out_u[:, int(uniq_c[0])] = 1.0
                return safe_probs(out_u, n_classes)
            obj = "binary" if len(uniq_c) == 2 else "multiclass"
            kw = dict(common, objective=obj)
            if obj == "multiclass":
                kw["num_class"] = int(len(uniq_c))
            m = lgb.LGBMClassifier(**kw)
            m.fit(Xtr_s, yi_f)
            raw_p = np.asarray(m.predict_proba(Xva_s), dtype=np.float64)
            full_p = np.zeros((len(Xva_s), n_classes), dtype=np.float64)
            cls_m = np.asarray(m.classes_, dtype=np.int64)
            full_p[:, cls_m] = raw_p
            return safe_probs(full_p, n_classes)

        for tr_i, va_i in splits:
            if len(tr_i) < 12 or len(va_i) < 2:
                continue
            df_f_tr = df_sub.iloc[tr_i]
            df_f_va = df_sub.iloc[va_i]
            y_f_tr = y_sub[tr_i]
            ev_f_tr = ev_sub[tr_i] if ev_sub is not None else None

            cln = UniversalSchemaCleaner().fit(df_f_tr[feat_base])
            Xb_tr_raw = cln.transform(df_f_tr[feat_base]).reset_index(drop=True)
            Xb_va_raw = cln.transform(df_f_va[feat_base]).reset_index(drop=True)
            if Xb_tr_raw.shape[1] == 0:
                continue
            Xb_tr, Xb_va, _, _ = encode_numeric_freq(Xb_tr_raw, Xb_va_raw, Xb_va_raw.iloc[:1])
            Xb_tr = Xb_tr.reset_index(drop=True)
            Xb_va = Xb_va.reset_index(drop=True)

            oof_base[va_i] = _fit_pred_lgb(Xb_tr, y_f_tr, Xb_va, ev_f_tr)

            # Candidate 1: strictly causal exogenous lags
            tr_ex, m_ex = add_causal_time_features(
                df_f_tr, time_col, target_col=None, groups_col=groups_col,
                exclude_cols=excl_set | {target_col},
            )
            add_ex = [c for c in (m_ex.get("added_cols") or []) if c in tr_ex.columns]
            if add_ex:
                any_exog_cols = True
                va_ex, _ = add_causal_time_features(
                    df_f_va.drop(columns=[target_col], errors="ignore"),
                    time_col, target_col=None, groups_col=groups_col,
                    exclude_cols=excl_set | {target_col},
                    history_df=df_f_tr,
                    lag_cols_in=m_ex.get("lag_cols"),
                    med_dt_in=m_ex.get("med_dt"),
                )
                Xe_tr = pd.concat([Xb_tr, tr_ex[add_ex].reset_index(drop=True)], axis=1)
                Xe_va = pd.concat([Xb_va, va_ex[add_ex].reset_index(drop=True)], axis=1)
                oof_exog[va_i] = _fit_pred_lgb(Xe_tr, y_f_tr, Xe_va, ev_f_tr)
            else:
                oof_exog[va_i] = oof_base[va_i]

            # Candidate 2: strictly causal 1-step target lags (only when 1-step horizon)
            if can_tgt and oof_tgt is not None:
                tr_tg, m_tg = add_causal_time_features(
                    df_f_tr, time_col, target_col=target_col, groups_col=groups_col,
                    exclude_cols=excl_set,
                )
                add_tg = [c for c in (m_tg.get("added_cols") or []) if c in tr_tg.columns]
                if add_tg:
                    any_tgt_cols = True
                    va_tg, _ = add_causal_time_features(
                        df_f_va, time_col, target_col=target_col, groups_col=groups_col,
                        exclude_cols=excl_set,
                        history_df=df_f_tr,
                        lag_cols_in=m_tg.get("lag_cols"),
                        med_dt_in=m_tg.get("med_dt"),
                    )
                    Xt_tr = pd.concat([Xb_tr, tr_tg[add_tg].reset_index(drop=True)], axis=1)
                    Xt_va = pd.concat([Xb_va, va_tg[add_tg].reset_index(drop=True)], axis=1)
                    oof_tgt[va_i] = _fit_pred_lgb(Xt_tr, y_f_tr, Xt_va, ev_f_tr)
                else:
                    oof_tgt[va_i] = oof_exog[va_i]

            ev_mask[va_i] = True

        if int(ev_mask.sum()) < 8:
            res["reason"] = "insufficient evaluated chronological rows"
            return res

        def _score(preds_arr: np.ndarray) -> float:
            if kind == "survival":
                # Event-weighted per-fold Harrell C-index prevents pooled cross-fold risk scale distortion
                fold_cs, fold_ws = [], []
                for _, va_f in splits:
                    if len(va_f) < 2 or not bool(np.all(ev_mask[va_f])):
                        continue
                    ev_f = ev_sub[va_f] if ev_sub is not None else np.ones(len(va_f), dtype=np.int64)
                    n_ev_f = int(np.sum(ev_f > 0))
                    if n_ev_f >= 1:
                        fold_cs.append(float(harrell_c_index(y_sub[va_f], preds_arr[va_f], ev_f)))
                        fold_ws.append(float(n_ev_f))
                if fold_cs:
                    return float(np.average(fold_cs, weights=fold_ws))
                ev_m = ev_sub[ev_mask] if ev_sub is not None else np.ones(int(ev_mask.sum()), dtype=bool)
                return float(harrell_c_index(y_sub[ev_mask], preds_arr[ev_mask], ev_m))
            if kind == "regression":
                diff = y_sub[ev_mask].astype(np.float64) - preds_arr[ev_mask].astype(np.float64)
                return float(np.sqrt(np.mean(diff * diff)))
            p_ev = np.clip(safe_probs(preds_arr[ev_mask], n_classes), 1e-12, 1.0)
            return float(log_loss(y_sub[ev_mask].astype(np.int64), p_ev, labels=list(range(n_classes))))

        base_s = _score(oof_base)
        exog_s = _score(oof_exog) if any_exog_cols else base_s
        if kind == "survival":
            exog_gain = exog_s - base_s
            use_exog = bool(any_exog_cols and exog_gain >= 0.003)
        else:
            exog_gain = (base_s - exog_s) / max(base_s, 1e-12)
            use_exog = bool(any_exog_cols and exog_gain >= min_gain_rel)

        use_tgt = False
        tgt_gain: float | None = None
        if can_tgt and any_tgt_cols and oof_tgt is not None:
            tgt_s = _score(oof_tgt)
            ref_s = min(base_s, exog_s) if use_exog else base_s
            tgt_gain = (ref_s - tgt_s) / max(ref_s, 1e-12)
            if tgt_gain >= min_target_gain_rel:
                use_tgt = True
                use_exog = True

        res["use_ts_lags"] = bool(use_exog or use_tgt)
        res["use_target_lags"] = bool(use_tgt)
        res["exog_gain_rel"] = round(float(exog_gain), 6)
        res["target_gain_rel"] = round(float(tgt_gain), 6) if tgt_gain is not None else None
        if use_tgt and tgt_gain is not None:
            res["reason"] = f"chronological CV gain +{tgt_gain * 100.0:.2f}% (1-step target + exog)"
        elif use_exog:
            if kind == "survival":
                res["reason"] = f"chronological CV C-index gain +{exog_gain:.4f}"
            else:
                res["reason"] = f"chronological CV gain +{exog_gain * 100.0:.2f}%"
        else:
            if kind == "survival":
                res["reason"] = f"CV C-index gain {exog_gain:+.4f} < +0.0030"
            else:
                res["reason"] = f"CV gain {exog_gain * 100.0:+.2f}% < +{min_gain_rel * 100.0:.2f}%"
        return res
    except Exception as exc:
        res["reason"] = f"auto-gate skipped ({type(exc).__name__})"
        return res
