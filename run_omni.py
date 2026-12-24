"""Omni-Neon 6.0.0 - Clean Universal Offline Runner (compatible with Omni.exe CLI contract).

Modes:
  - fast       : Fast GBDT + CatBoost + UniversalSchemaCleaner + OOF MiniLM text probe + gated AutoFE
  - simple     : Commercial-Safe 5-fold V6 (Kumo-M/L + TabICLv2 + TabSil-1.5 + Nori-1.5 + TabM Tree-PLE + RealMLP-PLR + Diverse GBDTs + OOF-gated Level-2 Stacker)
  - balanced   : Alias for simple (Commercial-Safe 5-fold V6)
  - commercial : Alias for simple (strictly excludes research_only/ weights)
  - best       : Research 5-fold V6 (+ TabPFN-3.5 + Causilo 1.5 cls/reg from weights/research_only/)
  - research   : Alias for best
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    explained_variance_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    max_error,
    mean_absolute_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit

from omni_v6.outputs import atomic_output, protect_inputs
from omni_v6.estimator import predict_v6_deployed, run_v6_oof_pipeline
from omni_v6.features import UniversalSchemaCleaner, _is_cat_series, _to_float32_safe, sanitize_tree_frames
from omni_v6.hardware import describe_plan, make_run_plan, probe_hardware
from omni_v6.integrity import detect_structure_columns, make_cv_splits, make_single_val_split, offline_guard, parse_time_order, safe_probs, safe_reg
from omni_v6.models import compute_treeshap_attributions
from omni_v6.relational import _norm_key_series, add_causal_time_features, join_relational_tables, parse_table_specs, select_auto_causal_ts_features
from omni_v6.survival import harrell_c_index, predict_v6_survival_deployed, run_v6_survival_pipeline
from omni_v6.table_reader import read_frame

PROVENANCE_TAG = "omni-neon-v6-bundle-v1"


def _is_headerless(role: str, path: str | Path, no_header_args: list[str]) -> bool:
    if not no_header_args:
        return False
    p = Path(path)
    p_norm = str(p.resolve()).lower()
    for raw in no_header_args:
        v = str(raw).strip()
        if not v:
            continue
        if v == role or v == str(path) or v == str(p) or v == p.name:
            return True
        try:
            if str(Path(v).resolve()).lower() == p_norm:
                return True
        except Exception:
            pass
    return False


def _read_table(
    path: str | Path,
    *,
    sheet: str | None = None,
    table_index: int | None = None,
    headerless: bool = False,
    skip_bad: bool = False,
    max_bad_frac: float = 0.05,
    str_cols: set[str] | None = None,
) -> pd.DataFrame:
    notes: list[str] = []
    df = read_frame(
        pd,
        Path(path),
        columns=None,
        notes=notes,
        headerless=headerless,
        sheet=sheet,
        skip_bad=skip_bad,
        max_bad_frac=max_bad_frac,
        report=None,
        table_index=table_index,
        str_cols=str_cols,
    )
    for note in notes:
        if "Skipped " in note and "malformed" in note:
            print(f"Warning: {note}", flush=True)
    return df


_EV_POS_TOKENS = frozenset({"1", "true", "t", "yes", "y", "event", "dead", "deceased", "failed", "failure", "progressed", "positive", "pos"})
_EV_NEG_TOKENS = frozenset({"0", "false", "f", "no", "n", "censored", "alive", "none", "no_event", "negative", "neg", "survived"})


def _parse_binary_event(series: pd.Series) -> np.ndarray:
    """Parse binary survival event column supporting numeric 0/1, booleans, and common clinical strings."""
    num = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    out = np.where((num == 1) | (num == 0), num, np.nan)
    # Some spreadsheets mix 1/0 and text in the same column.
    other = np.flatnonzero(np.isnan(num) & series.notna().to_numpy())
    if len(other):
        tokens = series.iloc[other].astype(str).str.strip().str.lower()
        out[other[tokens.isin(_EV_POS_TOKENS).to_numpy()]] = 1.0
        out[other[tokens.isin(_EV_NEG_TOKENS).to_numpy()]] = 0.0
    return out


def _detect_task(y: pd.Series, requested: str, event_col: str | None = None) -> str:
    req = str(requested or "auto").lower()
    if req in ("classification", "regression", "survival"):
        return req
    if event_col:
        return "survival"
    if pd.api.types.is_bool_dtype(y):
        return "classification"
    if y.dtype == object or isinstance(y.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(y):
        s_non = y.dropna().astype(str).str.strip()
        s_non = s_non[s_non != ""]
        if len(s_non) == 0:
            return "classification"
        parsed = pd.to_numeric(s_non, errors="coerce")
        if float(np.isfinite(parsed.to_numpy(dtype=np.float64, na_value=np.nan)).mean()) < 0.90:
            return "classification"
    num = pd.to_numeric(y, errors="coerce").dropna().to_numpy(dtype=np.float64)
    num = num[np.isfinite(num)]
    if len(num) == 0:
        return "regression"
    uniq = np.unique(num)
    nun = int(len(uniq))
    if nun <= 1:
        return "regression"
    is_int_like = bool(np.all(uniq == np.floor(uniq)))
    if nun == 2 and is_int_like:
        return "classification"
    if is_int_like and nun <= 15 and (float(nun / max(1, len(num))) <= 0.15 or (len(num) < 100 and nun <= 5)):
        return "classification"
    return "regression"


def _json_clean(obj: Any) -> Any:
    """Recursively replace non-finite floats and NumPy scalars so json.dumps(..., allow_nan=False) never fails."""
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if np.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def _build_col_stats(X_tr: pd.DataFrame, feat_cols: list[str]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Build Omni.exe-compatible ColStat metadata (kind, lo, hi, is_int, dec, choices) and text_cols list."""
    col_stats: dict[str, dict[str, Any]] = {}
    text_cols: list[str] = []
    for c in feat_cols:
        s_c = X_tr[c]
        if pd.api.types.is_numeric_dtype(s_c) and not pd.api.types.is_bool_dtype(s_c):
            sv = pd.to_numeric(s_c, errors="coerce").to_numpy(dtype=np.float64)
            sv = sv[np.isfinite(sv)]
            if len(sv):
                lo, hi = float(np.min(sv)), float(np.max(sv))
                is_int = bool(np.all(np.abs(sv - np.round(sv)) < 1e-9))
                dec = 0 if is_int else (2 if abs(hi - lo) >= 10.0 else 4)
                col_stats[c] = {
                    "kind": "num",
                    "lo": round(lo, 6),
                    "hi": round(hi, 6),
                    "is_int": is_int,
                    "dec": dec,
                }
        else:
            text_cols.append(c)
            vc = s_c.dropna().astype(str).str.strip()
            vc = vc[vc != ""]
            n_uniq = int(vc.nunique())
            choices = vc.value_counts().index.tolist()[:50]
            col_stats[c] = {
                "kind": "cat" if 1 <= n_uniq <= 50 else "text",
                "choices": [str(v) for v in choices],
            }
    return col_stats, text_cols


def _mode_to_edition(mode: str) -> tuple[str, str]:
    m = str(mode or "simple").lower()
    if m == "fast":
        return "fast", "commercial"
    if m in ("best", "research"):
        return "balanced", "research"
    return "balanced", "commercial"


def _bundle_digest(obj: dict[str, Any]) -> str:
    meta_bytes = json.dumps(
        {
            "tag": PROVENANCE_TAG,
            "version": obj["version"],
            "task": obj["task"],
            "target": obj["target"],
            "columns": obj["columns"],
            "classes": obj.get("classes"),
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(meta_bytes).hexdigest()


def _save_bundle(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload["provenance_sha256"] = _bundle_digest(payload)
    with atomic_output(path) as tmp:
        joblib.dump(payload, tmp, compress=3)


def _load_bundle(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Saved model not found: {path}")
    try:
        obj = joblib.load(path)
    except Exception as exc:
        raise ValueError("Could not open the saved model. Check that the file is complete and from a compatible Omni version.") from exc
    if not isinstance(obj, dict) or obj.get("tag") != PROVENANCE_TAG:
        raise ValueError("Refusing to load unrecognized or untrusted model bundle.")
    if obj.get("provenance_sha256") != _bundle_digest(obj):
        raise ValueError("Saved model provenance check failed - file may be corrupted or modified.")
    return obj


def _format_preds(
    preds: np.ndarray,
    kind: str,
    classes: list[str] | None,
    threshold: float = 0.5,
    *,
    conformal: dict[str, Any] | None = None,
    row_explanations: list[str] | None = None,
) -> pd.DataFrame:
    n = len(preds)
    out = pd.DataFrame({"row": np.arange(1, n + 1, dtype=np.int64)})
    if kind == "survival":
        p_surv = safe_reg(preds)
        out["prediction"] = p_surv
        _inv_s2 = 1.0 / math.sqrt(2.0)
        pct = np.clip(
            np.fromiter((0.5 * (1.0 + math.erf(float(v) * _inv_s2)) for v in p_surv), dtype=np.float64, count=n),
            0.0,
            1.0,
        ) * 100.0
        out["risk_percent"] = np.round(pct, 1)
        out["risk_level"] = [
            "Very high risk" if pv >= 85.0 else "High risk" if pv >= 70.0 else "Moderate risk" if pv >= 30.0 else "Low risk"
            for pv in pct
        ]
        if row_explanations and len(row_explanations) == n:
            out["top_drivers"] = row_explanations
        return out
    if kind == "regression":
        p_reg = safe_reg(preds)
        out["prediction"] = p_reg
        q90 = float((conformal or {}).get("q90", 0.0))
        if np.isfinite(q90) and q90 > 0.0:
            out["pred_lo_90"] = np.round(p_reg - q90, 6)
            out["pred_hi_90"] = np.round(p_reg + q90, 6)
        if row_explanations and len(row_explanations) == n:
            out["top_drivers"] = row_explanations
        return out
    arr = np.asarray(preds)
    n_cls = len(classes) if classes else (arr.shape[1] if arr.ndim == 2 else 2)
    probs = safe_probs(arr, n_cls)
    if kind == "binary" and n_cls == 2:
        idx = (probs[:, 1] >= float(threshold)).astype(int)
    else:
        idx = probs.argmax(axis=1)
    out["prediction"] = [classes[i] for i in idx] if classes else idx
    for j, cname in enumerate(classes or [str(i) for i in range(probs.shape[1])]):
        safe_c = str(cname).replace(" ", "_")
        out[f"prob_{j}_{safe_c}"] = [f"{float(pv) * 100.0:.1f}%" for pv in probs[:, j]]
    if row_explanations and len(row_explanations) == n:
        out["top_drivers"] = row_explanations
    return out


def _write_feature_importance_csv(output_csv: str | Path, importances: list[Any]) -> Path | None:
    if not importances:
        return None
    out_p = Path(output_csv)
    imp_p = out_p.with_name(f"{out_p.stem}_feature_importance.csv")
    imp_p.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"feature": str(item["feature"]), "importance": float(item["importance"])}
        if isinstance(item, dict)
        else {"feature": str(item[0]), "importance": float(item[1])}
        for item in importances
    ]
    with atomic_output(imp_p) as tmp:
        pd.DataFrame(rows, columns=["feature", "importance"]).to_csv(tmp, index=False)
    print(f"WROTE {len(rows)} feature importances -> {imp_p}", flush=True)
    return imp_p


def _fmt_num(val: Any, digits: int = 4) -> str:
    try:
        f = float(val)
        if not np.isfinite(f):
            return "N/A"
        if abs(f) >= 10000.0:
            return f"{f:,.2f}"
        if abs(f) >= 100.0:
            return f"{f:,.3f}"
        return f"{f:.{digits}f}"
    except Exception:
        return "N/A"


def _fmt_pct(val: Any, digits: int = 2) -> str:
    try:
        f = float(val)
        if not np.isfinite(f):
            return "N/A"
        return f"{f * 100.0:.{digits}f}%"
    except Exception:
        return "N/A"


def _build_score_report(
    kind: str,
    y_true: np.ndarray,
    preds: np.ndarray,
    *,
    classes: list[str] | None = None,
    threshold: float = 0.5,
    eval_source: str = "Holdout Test Set",
    conformal: dict[str, Any] | None = None,
    row_explanations: list[str] | None = None,
    event_true: np.ndarray | None = None,
    max_missed_rows: int = 250,
    row_numbers: np.ndarray | None = None,
) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """Compute exhaustive task-specific evaluation metrics, confusion/error visuals, and missed cases."""
    n = int(len(y_true))
    rows = np.arange(1, n + 1) if row_numbers is None else np.asarray(row_numbers)
    if rows.shape != (n,):
        raise ValueError("The evaluation row numbers do not match the predictions.")
    expl = row_explanations if (row_explanations and len(row_explanations) == n) else None

    if kind == "survival":
        yt = np.asarray(y_true, dtype=np.float64)
        ev = np.asarray(event_true if event_true is not None else np.ones(n), dtype=np.int64)
        risk = safe_reg(preds).astype(np.float64)
        ci = float(harrell_c_index(yt, risk, ev))
        n_ev = int((ev > 0).sum())
        n_cen = int(n - n_ev)
        ev_rate = n_ev / max(1, n)
        med_t = float(np.median(yt)) if n else 0.0
        mean_t = float(np.mean(yt)) if n else 0.0
        risk_ev = float(np.mean(risk[ev > 0])) if n_ev > 0 else float("nan")
        risk_cen = float(np.mean(risk[ev == 0])) if n_cen > 0 else float("nan")
        p10, p90 = (float(np.percentile(risk, 10)), float(np.percentile(risk, 90))) if n else (0.0, 0.0)

        # Identify discordant / highest-risk rows (events predicted low-risk or censored predicted high-risk)
        med_risk = float(np.median(risk)) if n else 0.0
        miss_mask = ((ev > 0) & (yt <= med_t) & (risk < med_risk)) | ((ev == 0) & (yt >= med_t) & (risk > med_risk))
        miss_idx = np.where(miss_mask)[0]
        if len(miss_idx) == 0:
            miss_idx = np.argsort(-risk)[: min(50, n)]
        else:
            # Sort by strongest risk-time discordance
            score_d = np.abs(risk[miss_idx] - med_risk)
            miss_idx = miss_idx[np.argsort(-score_d)]

        cols = ["Row", "Actual Time", "Event", "Predicted Risk", "Note"] + (["Top Drivers"] if expl else [])
        max_csv_rows = 50_000
        all_rows: list[list[str]] = []
        for idx in miss_idx[:max_csv_rows]:
            i = int(idx)
            note = "Early event, lower risk" if (ev[i] > 0 and risk[i] < med_risk) else ("Censored late, higher risk" if ev[i] == 0 else "High risk")
            r = [str(rows[i]), _fmt_num(yt[i], 3), "Event (1)" if ev[i] > 0 else "Censored (0)", _fmt_num(risk[i], 4), note]
            if expl:
                r.append(str(expl[i]))
            all_rows.append(r)

        m_rows = all_rows[:max_missed_rows]
        missed_df = pd.DataFrame(all_rows, columns=cols) if all_rows else None
        # Scatter points: Follow-up Time vs Predicted Risk (downsampled up to 250)
        step = max(1, n // 250)
        scatter_pts = [[round(float(yt[i]), 5), round(float(risk[i]), 5), int(ev[i] > 0)] for i in range(0, n, step) if np.isfinite(yt[i]) and np.isfinite(risk[i])]
        t_min_s = _fmt_num(np.min(yt), 3) if n else "N/A"
        t_max_s = _fmt_num(np.max(yt), 3) if n else "N/A"

        report = {
            "task": "survival",
            "task_label": "Survival Analysis",
            "eval_source": f"{eval_source} ({n:,} rows)",
            "headline": f"C-index: {ci:.4f}  ·  Events: {n_ev:,} / {n:,} ({ev_rate * 100.0:.1f}%)",
            "n_rows": n,
            "cards": [
                {"label": "Harrell's C-index", "value": _fmt_num(ci, 4), "sub": "1.0 = perfect risk ranking", "accent": "teal"},
                {"label": "Observed Events", "value": f"{n_ev:,}", "sub": f"{ev_rate * 100.0:.1f}% of {n:,} rows", "accent": "purple"},
                {"label": "Censored Cases", "value": f"{n_cen:,}", "sub": f"{(1.0 - ev_rate) * 100.0:.1f}% right-censored", "accent": "purple"},
                {"label": "Discordant Flagged", "value": f"{int(miss_mask.sum()):,}", "sub": f"Median time: {_fmt_num(med_t, 2)}", "accent": "danger"},
            ],
            "metrics": [
                {"name": "Harrell's C-index", "value": _fmt_num(ci, 6), "detail": "Concordance index on evaluated survival pairs (0.5 = random, 1.0 = perfect)"},
                {"name": "Evaluated Rows", "value": f"{n:,}", "detail": eval_source},
                {"name": "Observed Events (event=1)", "value": f"{n_ev:,} ({ev_rate * 100.0:.2f}%)", "detail": "Uncensored rows where the event occurred"},
                {"name": "Censored Rows (event=0)", "value": f"{n_cen:,} ({(1.0 - ev_rate) * 100.0:.2f}%)", "detail": "Right-censored observations"},
                {"name": "Follow-up Time (Median / Mean)", "value": f"{_fmt_num(med_t, 3)} / {_fmt_num(mean_t, 3)}", "detail": f"Range: [{t_min_s}, {t_max_s}]"},
                {"name": "Mean Predicted Risk (Events)", "value": _fmt_num(risk_ev, 4), "detail": "Average predicted risk score on event=1 rows"},
                {"name": "Mean Predicted Risk (Censored)", "value": _fmt_num(risk_cen, 4), "detail": "Average predicted risk score on event=0 rows"},
                {"name": "Risk Spread (P90 - P10)", "value": _fmt_num(p90 - p10, 4), "detail": f"P10={_fmt_num(p10, 4)}  |  Median={_fmt_num(med_risk, 4)}  |  P90={_fmt_num(p90, 4)}"},
            ],
            "chart": {"type": "scatter", "title": "Follow-up Time vs Predicted Risk", "x_label": "Actual Time", "y_label": "Predicted Risk", "points": scatter_pts},
            "missed_title": f"Discordant / High-Risk Survival Cases ({len(m_rows):,} shown of {len(miss_idx):,})",
            "missed_total": int(len(miss_idx)),
            "missed_columns": cols,
            "missed_rows": m_rows,
        }
        return report, missed_df

    if kind == "regression":
        yt = np.asarray(y_true, dtype=np.float64)
        yp = safe_reg(preds).astype(np.float64)
        err = yp - yt
        abs_err = np.abs(err)

        rmse = float(root_mean_squared_error(yt, yp))
        mae = float(mean_absolute_error(yt, yp))
        medae = float(median_absolute_error(yt, yp))
        max_e = float(max_error(yt, yp))
        try:
            r2 = float(r2_score(yt, yp))
        except Exception:
            r2 = float("nan")
        try:
            ev_score = float(explained_variance_score(yt, yp))
        except Exception:
            ev_score = float("nan")

        y_std = float(np.std(yt))
        y_rng = float(np.max(yt) - np.min(yt)) if n else 0.0
        nrmse_std = rmse / y_std if y_std > 1e-12 else float("nan")
        nrmse_rng = rmse / y_rng if y_rng > 1e-12 else float("nan")
        bias = float(np.mean(err))
        res_std = float(np.std(err))

        try:
            pearson_r = float(np.corrcoef(yt, yp)[0, 1]) if (np.std(yt) > 1e-12 and np.std(yp) > 1e-12) else float("nan")
        except Exception:
            pearson_r = float("nan")
        try:
            from scipy.stats import spearmanr
            sp_r = float(spearmanr(yt, yp).statistic)
        except Exception:
            sp_r = float("nan")

        nz = np.abs(yt) > 1e-8
        mape = float(np.mean(abs_err[nz] / np.abs(yt[nz]))) if int(nz.sum()) > 0 else float("nan")
        denom_s = (np.abs(yt) + np.abs(yp)) * 0.5
        smape_m = denom_s > 1e-8
        smape = float(np.mean(abs_err[smape_m] / denom_s[smape_m])) if int(smape_m.sum()) > 0 else float("nan")

        tol_denom = np.maximum(np.abs(yt), max(1e-8, 0.05 * y_std))
        within_10 = float(np.mean(abs_err <= 0.10 * tol_denom))
        within_10_cnt = int(np.sum(abs_err <= 0.10 * tol_denom))
        p90_err = float(np.percentile(abs_err, 90)) if n else 0.0
        p95_err = float(np.percentile(abs_err, 95)) if n else 0.0

        q90 = float((conformal or {}).get("q90", 0.0))
        has_band = bool(np.isfinite(q90) and q90 > 0.0)
        lo90 = yp - q90 if has_band else None
        hi90 = yp + q90 if has_band else None
        in_band = ((yt >= lo90) & (yt <= hi90)) if has_band else None
        cov90 = float(np.mean(in_band)) if has_band else float("nan")
        out_band_cnt = int(np.sum(~in_band)) if has_band else 0

        # Worst errors sorted by |Error| descending (with outside-90% flagged)
        order = np.argsort(-abs_err)
        cols = ["Row", "Actual", "Predicted", "Error (P-A)", "|Error|"]
        if has_band:
            cols.append("In 90% Band")
        if expl:
            cols.append("Top Drivers")

        all_rows = []
        for idx in order[:50_000]:
            i = int(idx)
            r = [str(rows[i]), _fmt_num(yt[i], 4), _fmt_num(yp[i], 4), f"{err[i]:+.4f}", _fmt_num(abs_err[i], 4)]
            if has_band:
                r.append("Yes" if bool(in_band[i]) else "MISSED")
            if expl:
                r.append(str(expl[i]))
            all_rows.append(r)
        m_rows = all_rows[:max_missed_rows]
        missed_df = pd.DataFrame(all_rows, columns=cols) if all_rows else None

        # Sample up to 300 points for Actual vs Predicted scatter chart
        step = max(1, n // 300)
        scatter_pts = [[round(float(yt[i]), 5), round(float(yp[i]), 5), 0 if (not has_band or bool(in_band[i])) else 1] for i in range(0, n, step) if np.isfinite(yt[i]) and np.isfinite(yp[i])]

        card4 = (
            {"label": "90% Interval Cov.", "value": _fmt_pct(cov90), "sub": f"{out_band_cnt:,} outside ±{_fmt_num(q90, 3)}", "accent": "teal" if cov90 >= 0.85 else "danger"}
            if has_band
            else {"label": "Max Abs Error", "value": _fmt_num(max_e, 4), "sub": f"P95 |Err|: {_fmt_num(p95_err, 4)}", "accent": "danger"}
        )

        metrics = [
            {"name": "RMSE (Root Mean Squared Error)", "value": _fmt_num(rmse, 6), "detail": "Penalizes large errors more strongly (target units; lower is better)"},
            {"name": "MAE (Mean Absolute Error)", "value": _fmt_num(mae, 6), "detail": "Average absolute prediction error (target units; lower is better)"},
            {"name": "R\u00B2 (Coefficient of Determination)", "value": _fmt_num(r2, 6), "detail": "Fraction of target variance explained (1.0 = perfect, 0.0 = mean baseline)"},
            {"name": "Explained Variance Score", "value": _fmt_num(ev_score, 6), "detail": "Variance explained ignoring constant bias shift"},
            {"name": "Pearson r (Linear Corr.)", "value": _fmt_num(pearson_r, 6), "detail": "Linear correlation between actual and predicted values"},
            {"name": "Spearman \u03C1 (Rank Corr.)", "value": _fmt_num(sp_r, 6), "detail": "Monotonic rank correlation between actual and predicted values"},
            {"name": "Median Absolute Error (MedAE)", "value": _fmt_num(medae, 6), "detail": "50th percentile |error| — robust to extreme outliers"},
            {"name": "P90 / P95 Absolute Error", "value": f"{_fmt_num(p90_err, 4)} / {_fmt_num(p95_err, 4)}", "detail": "90% and 95% of predictions have |error| at or below these values"},
            {"name": "Max Absolute Error", "value": _fmt_num(max_e, 6), "detail": "Single worst prediction error in the evaluated set"},
            {"name": "MAPE (Mean Abs. % Error)", "value": _fmt_pct(mape) if np.isfinite(mape) else "N/A", "detail": f"Computed on {int(nz.sum()):,} non-zero actual rows"},
            {"name": "sMAPE (Symmetric MAPE)", "value": _fmt_pct(smape) if np.isfinite(smape) else "N/A", "detail": "Symmetric percentage error safe near zero"},
            {"name": "Normalized RMSE (RMSE / Std)", "value": _fmt_num(nrmse_std, 4), "detail": f"RMSE / Range = {_fmt_num(nrmse_rng, 4)}  (target std = {_fmt_num(y_std, 4)})"},
            {"name": "Mean Bias Error (Pred - Actual)", "value": f"{bias:+.6f}", "detail": "Positive = over-predicting, negative = under-predicting (ideal = 0)"},
            {"name": "Residual Std Dev", "value": _fmt_num(res_std, 6), "detail": "Spread of prediction residuals (Pred - Actual)"},
            {"name": "Within \u00B110% Tolerance", "value": f"{within_10_cnt:,} / {n:,} ({within_10 * 100.0:.2f}%)", "detail": "Share of rows whose |error| is within 10% of actual magnitude"},
        ]
        if has_band:
            metrics.append({"name": "90% Conformal Coverage", "value": _fmt_pct(cov90), "detail": f"{n - out_band_cnt:,} / {n:,} inside band  |  {out_band_cnt:,} missed  |  Half-width q90 = \u00B1{_fmt_num(q90, 4)}"})

        if n > 0:
            metrics.append({"name": "Actual Distribution", "value": f"mean {_fmt_num(np.mean(yt), 3)}  ·  med {_fmt_num(np.median(yt), 3)}", "detail": f"min {_fmt_num(np.min(yt), 3)}  |  max {_fmt_num(np.max(yt), 3)}  |  std {_fmt_num(y_std, 3)}"})
            metrics.append({"name": "Predicted Distribution", "value": f"mean {_fmt_num(np.mean(yp), 3)}  ·  med {_fmt_num(np.median(yp), 3)}", "detail": f"min {_fmt_num(np.min(yp), 3)}  |  max {_fmt_num(np.max(yp), 3)}  |  std {_fmt_num(np.std(yp), 3)}"})

        report = {
            "task": "regression",
            "task_label": "Regression",
            "eval_source": f"{eval_source} ({n:,} rows)",
            "headline": f"RMSE: {_fmt_num(rmse, 4)}  ·  R\u00B2: {_fmt_num(r2, 4)}  ·  MAE: {_fmt_num(mae, 4)}",
            "n_rows": n,
            "cards": [
                {"label": "RMSE", "value": _fmt_num(rmse, 4), "sub": f"MAE: {_fmt_num(mae, 4)}", "accent": "teal"},
                {"label": "R\u00B2 Score", "value": _fmt_num(r2, 4), "sub": f"Pearson r: {_fmt_num(pearson_r, 4)}", "accent": "purple"},
                {"label": "Median AE", "value": _fmt_num(medae, 4), "sub": f"MAPE: {_fmt_pct(mape) if np.isfinite(mape) else 'N/A'}", "accent": "purple"},
                card4,
            ],
            "metrics": metrics,
            "chart": {"type": "scatter_diag", "title": "Actual vs Predicted (dashed = ideal y=x)", "x_label": "Actual", "y_label": "Predicted", "has_band": has_band, "points": scatter_pts},
            "missed_title": (
                f"Largest Prediction Errors ({out_band_cnt:,} outside 90% band; showing top {len(m_rows):,} by |Error|)"
                if has_band
                else f"Largest Prediction Errors (top {len(m_rows):,} rows sorted by |Error|)"
            ),
            "missed_total": int(len(order)),
            "missed_columns": cols,
            "missed_rows": m_rows,
        }
        return report, missed_df

    # Classification (binary or multiclass)
    y_int = np.asarray(y_true, dtype=np.int64)
    n_cls = len(classes) if classes else max(2, int(np.max(y_int)) + 1)
    labels_str = [str(c) for c in (classes or [str(i) for i in range(n_cls)])]
    probs = safe_probs(preds, n_cls)
    is_bin = (kind == "binary" and n_cls == 2)
    if is_bin:
        y_pred = (probs[:, 1] >= float(threshold)).astype(np.int64)
    else:
        y_pred = probs.argmax(axis=1).astype(np.int64)

    acc = float(accuracy_score(y_int, y_pred))
    bal_acc = float(balanced_accuracy_score(y_int, y_pred)) if len(np.unique(y_int)) >= 2 else acc
    n_correct = int(np.sum(y_int == y_pred))
    n_missed = int(n - n_correct)
    miss_rate = n_missed / max(1, n)
    try:
        ll = float(log_loss(y_int, np.clip(probs, 1e-12, 1.0), labels=list(range(n_cls))))
    except Exception:
        ll = float("nan")
    try:
        mcc = float(matthews_corrcoef(y_int, y_pred))
    except Exception:
        mcc = float("nan")
    try:
        kappa = float(cohen_kappa_score(y_int, y_pred))
    except Exception:
        kappa = float("nan")

    cm = confusion_matrix(y_int, y_pred, labels=list(range(n_cls)))
    per_class: list[dict[str, Any]] = []
    for c in range(n_cls):
        tp_c = int(cm[c, c])
        sup_c = int(cm[c, :].sum())
        pred_c = int(cm[:, c].sum())
        prec_c = tp_c / pred_c if pred_c > 0 else 0.0
        rec_c = tp_c / sup_c if sup_c > 0 else 0.0
        f1_c = (2.0 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0
        per_class.append({
            "class": labels_str[c],
            "precision": _fmt_num(prec_c, 4),
            "recall": _fmt_num(rec_c, 4),
            "f1": _fmt_num(f1_c, 4),
            "support": sup_c,
            "missed": int(sup_c - tp_c),
        })

    # Missed cases table sorted by highest wrong-prediction probability (most confident mistakes first!)
    missed_idx = np.where(y_int != y_pred)[0]
    if len(missed_idx) > 0:
        wrong_conf = probs[missed_idx, y_pred[missed_idx]]
        missed_idx = missed_idx[np.argsort(-wrong_conf)]

    if is_bin:
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        prec = float(precision_score(y_int, y_pred, zero_division=0))
        rec = float(recall_score(y_int, y_pred, zero_division=0))
        f1 = float(f1_score(y_int, y_pred, zero_division=0))
        spec = tn / max(1, tn + fp) if (tn + fp) > 0 else 0.0
        npv = tn / max(1, tn + fn) if (tn + fn) > 0 else 0.0
        fpr_v = fp / max(1, fp + tn) if (fp + tn) > 0 else 0.0
        fnr_v = fn / max(1, fn + tp) if (fn + tp) > 0 else 0.0
        try:
            auroc = float(roc_auc_score(y_int, probs[:, 1])) if len(np.unique(y_int)) >= 2 else float("nan")
        except Exception:
            auroc = float("nan")
        try:
            prauc = float(average_precision_score(y_int, probs[:, 1])) if len(np.unique(y_int)) >= 2 else float("nan")
        except Exception:
            prauc = float("nan")
        try:
            brier = float(brier_score_loss(y_int, probs[:, 1]))
        except Exception:
            brier = float("nan")

        roc_pts: list[list[float]] = []
        if len(np.unique(y_int)) >= 2:
            try:
                fpr_arr, tpr_arr, _ = roc_curve(y_int, probs[:, 1])
                if len(fpr_arr) > 40:
                    sel = np.linspace(0, len(fpr_arr) - 1, 40).astype(int)
                    fpr_arr, tpr_arr = fpr_arr[sel], tpr_arr[sel]
                roc_pts = [[round(float(x), 4), round(float(y), 4)] for x, y in zip(fpr_arr, tpr_arr)]
            except Exception:
                roc_pts = []

        cols = ["Row", "Actual", "Predicted", "Error Type", f"P({labels_str[1]})", "Pred Conf"] + (["Top Drivers"] if expl else [])
        all_rows = []
        for idx in missed_idx[:50_000]:
            i = int(idx)
            etype = "False Positive (FP)" if (y_int[i] == 0 and y_pred[i] == 1) else "False Negative (FN)"
            r = [
                str(rows[i]),
                labels_str[int(y_int[i])],
                labels_str[int(y_pred[i])],
                etype,
                _fmt_num(probs[i, 1], 4),
                _fmt_pct(probs[i, int(y_pred[i])], 1),
            ]
            if expl:
                r.append(str(expl[i]))
            all_rows.append(r)
        m_rows = all_rows[:max_missed_rows]
        missed_df = pd.DataFrame(all_rows, columns=cols) if all_rows else None

        report = {
            "task": "binary",
            "task_label": "Binary Classification",
            "eval_source": f"{eval_source} ({n:,} rows)",
            "headline": f"Accuracy: {acc * 100.0:.2f}%  ·  ROC-AUC: {_fmt_num(auroc, 4)}  ·  Missed: {n_missed:,} / {n:,} ({miss_rate * 100.0:.2f}%)",
            "n_rows": n,
            "cards": [
                {"label": "Accuracy", "value": _fmt_pct(acc), "sub": f"{n_correct:,} / {n:,} correct", "accent": "teal"},
                {"label": "ROC-AUC", "value": _fmt_num(auroc, 4), "sub": f"PR-AUC: {_fmt_num(prauc, 4)}", "accent": "purple"},
                {"label": "F1 Score", "value": _fmt_num(f1, 4), "sub": f"Prec {_fmt_num(prec, 3)}  ·  Rec {_fmt_num(rec, 3)}", "accent": "purple"},
                {"label": "Missed Cases", "value": f"{n_missed:,} ({miss_rate * 100.0:.1f}%)", "sub": f"FP: {fp:,}  ·  FN: {fn:,}", "accent": "danger" if n_missed > 0 else "teal"},
            ],
            "metrics": [
                {"name": "Accuracy", "value": _fmt_pct(acc), "detail": f"{n_correct:,} of {n:,} rows classified correctly"},
                {"name": "Balanced Accuracy", "value": _fmt_pct(bal_acc), "detail": "Average of Sensitivity (TPR) and Specificity (TNR)"},
                {"name": "ROC-AUC (AUROC)", "value": _fmt_num(auroc, 6), "detail": "Area under Receiver Operating Characteristic curve (0.5 = random, 1.0 = perfect)"},
                {"name": "PR-AUC (Average Precision)", "value": _fmt_num(prauc, 6), "detail": "Area under Precision-Recall curve (key metric for imbalanced classes)"},
                {"name": "F1 Score", "value": _fmt_num(f1, 6), "detail": f"Harmonic mean of Precision & Recall (positive class '{labels_str[1]}')"},
                {"name": "Precision (PPV)", "value": _fmt_num(prec, 6), "detail": f"TP / (TP + FP) = {tp:,} / {tp + fp:,}"},
                {"name": "Recall (Sensitivity / TPR)", "value": _fmt_num(rec, 6), "detail": f"TP / (TP + FN) = {tp:,} / {tp + fn:,}"},
                {"name": "Specificity (TNR)", "value": _fmt_num(spec, 6), "detail": f"TN / (TN + FP) = {tn:,} / {tn + fp:,}"},
                {"name": "Negative Predictive Value (NPV)", "value": _fmt_num(npv, 6), "detail": f"TN / (TN + FN) = {tn:,} / {tn + fn:,}"},
                {"name": "False Positive Rate (FPR)", "value": _fmt_pct(fpr_v), "detail": f"{fp:,} false alarms out of {fp + tn:,} actual '{labels_str[0]}'"},
                {"name": "False Negative Rate (FNR)", "value": _fmt_pct(fnr_v), "detail": f"{fn:,} missed positives out of {fn + tp:,} actual '{labels_str[1]}'"},
                {"name": "Log Loss (Cross-Entropy)", "value": _fmt_num(ll, 6), "detail": "Probability calibration loss (lower is better)"},
                {"name": "Brier Score", "value": _fmt_num(brier, 6), "detail": "Mean squared probability error (0.0 = perfect, lower is better)"},
                {"name": "Matthews Corr. Coef (MCC)", "value": _fmt_num(mcc, 6), "detail": "Balanced correlation across TP/TN/FP/FN (-1 to +1)"},
                {"name": "Cohen's Kappa", "value": _fmt_num(kappa, 6), "detail": "Inter-rater agreement beyond random chance (-1 to +1)"},
                {"name": "Decision Threshold", "value": _fmt_num(threshold, 3), "detail": f"Positive cutoff on P({labels_str[1]})"},
                {"name": "Missed Cases (Total Errors)", "value": f"{n_missed:,} / {n:,} ({miss_rate * 100.0:.2f}%)", "detail": f"FP = {fp:,}  |  FN = {fn:,}  |  TP = {tp:,}  |  TN = {tn:,}"},
            ],
            "confusion_matrix": {"labels": labels_str, "matrix": cm.tolist(), "per_class": per_class},
            "chart": {"type": "roc", "title": f"ROC Curve (AUROC = {_fmt_num(auroc, 4)})", "x_label": "False Positive Rate", "y_label": "True Positive Rate", "auc": round(auroc, 4) if np.isfinite(auroc) else None, "points": roc_pts},
            "missed_title": f"Missed Cases ({n_missed:,} total: {fp:,} FP, {fn:,} FN — sorted by highest wrong confidence)",
            "missed_total": int(n_missed),
            "missed_columns": cols,
            "missed_rows": m_rows,
        }
        return report, missed_df

    # Multiclass Classification
    f1_mac = float(f1_score(y_int, y_pred, average="macro", zero_division=0))
    f1_wt = float(f1_score(y_int, y_pred, average="weighted", zero_division=0))
    prec_mac = float(precision_score(y_int, y_pred, average="macro", zero_division=0))
    rec_mac = float(recall_score(y_int, y_pred, average="macro", zero_division=0))
    prec_wt = float(precision_score(y_int, y_pred, average="weighted", zero_division=0))
    rec_wt = float(recall_score(y_int, y_pred, average="weighted", zero_division=0))
    try:
        auroc_mac = float(roc_auc_score(y_int, probs, multi_class="ovr", average="macro", labels=list(range(n_cls))))
    except Exception:
        auroc_mac = float("nan")
    try:
        auroc_wt = float(roc_auc_score(y_int, probs, multi_class="ovr", average="weighted", labels=list(range(n_cls))))
    except Exception:
        auroc_wt = float("nan")
    y_oh = np.eye(n_cls, dtype=np.float64)[np.clip(y_int, 0, n_cls - 1)]
    brier_mc = float(np.mean(np.sum((y_oh - probs) ** 2, axis=1)))

    cols = ["Row", "Actual", "Predicted", "True Class Prob", "Pred Class Prob"] + (["Top Drivers"] if expl else [])
    all_rows = []
    for idx in missed_idx[:50_000]:
        i = int(idx)
        r = [
            str(rows[i]),
            labels_str[int(y_int[i])],
            labels_str[int(y_pred[i])],
            _fmt_pct(probs[i, int(y_int[i])], 1),
            _fmt_pct(probs[i, int(y_pred[i])], 1),
        ]
        if expl:
            r.append(str(expl[i]))
        all_rows.append(r)
    m_rows = all_rows[:max_missed_rows]
    missed_df = pd.DataFrame(all_rows, columns=cols) if all_rows else None

    report = {
        "task": "multiclass",
        "task_label": f"Multiclass Classification ({n_cls} classes)",
        "eval_source": f"{eval_source} ({n:,} rows)",
        "headline": f"Accuracy: {acc * 100.0:.2f}%  ·  Macro F1: {_fmt_num(f1_mac, 4)}  ·  Missed: {n_missed:,} / {n:,}",
        "n_rows": n,
        "cards": [
            {"label": "Accuracy", "value": _fmt_pct(acc), "sub": f"{n_correct:,} / {n:,} correct", "accent": "teal"},
            {"label": "Macro F1", "value": _fmt_num(f1_mac, 4), "sub": f"Weighted F1: {_fmt_num(f1_wt, 4)}", "accent": "purple"},
            {"label": "ROC-AUC (OvR)", "value": _fmt_num(auroc_mac, 4), "sub": f"Log Loss: {_fmt_num(ll, 4)}", "accent": "purple"},
            {"label": "Missed Cases", "value": f"{n_missed:,} ({miss_rate * 100.0:.1f}%)", "sub": f"Across {n_cls} classes", "accent": "danger" if n_missed > 0 else "teal"},
        ],
        "metrics": [
            {"name": "Accuracy", "value": _fmt_pct(acc), "detail": f"{n_correct:,} of {n:,} rows classified correctly"},
            {"name": "Balanced Accuracy", "value": _fmt_pct(bal_acc), "detail": "Macro-averaged recall across all classes"},
            {"name": "Macro F1 Score", "value": _fmt_num(f1_mac, 6), "detail": "Unweighted mean F1 across all classes"},
            {"name": "Weighted F1 Score", "value": _fmt_num(f1_wt, 6), "detail": "Support-weighted mean F1 across classes"},
            {"name": "Macro Precision / Recall", "value": f"{_fmt_num(prec_mac, 4)} / {_fmt_num(rec_mac, 4)}", "detail": "Unweighted class averages"},
            {"name": "Weighted Precision / Recall", "value": f"{_fmt_num(prec_wt, 4)} / {_fmt_num(rec_wt, 4)}", "detail": "Support-weighted class averages"},
            {"name": "ROC-AUC OvR (Macro / Weighted)", "value": f"{_fmt_num(auroc_mac, 4)} / {_fmt_num(auroc_wt, 4)}", "detail": "One-vs-Rest multiclass area under ROC curve"},
            {"name": "Log Loss (Cross-Entropy)", "value": _fmt_num(ll, 6), "detail": "Multiclass probability calibration loss (lower is better)"},
            {"name": "Multiclass Brier Score", "value": _fmt_num(brier_mc, 6), "detail": "Mean squared error across full class probability vectors (lower is better)"},
            {"name": "Matthews Corr. Coef (MCC)", "value": _fmt_num(mcc, 6), "detail": "Multiclass generalization of Matthews correlation (-1 to +1)"},
            {"name": "Cohen's Kappa", "value": _fmt_num(kappa, 6), "detail": "Agreement above random chance (-1 to +1)"},
            {"name": "Missed Cases (Total Errors)", "value": f"{n_missed:,} / {n:,} ({miss_rate * 100.0:.2f}%)", "detail": "See Confusion Matrix & Per-Class table for breakdown"},
        ],
        "confusion_matrix": {"labels": labels_str, "matrix": cm.tolist(), "per_class": per_class},
        "missed_title": f"Missed Cases ({n_missed:,} misclassified rows — sorted by highest wrong confidence)",
        "missed_total": int(n_missed),
        "missed_columns": cols,
        "missed_rows": m_rows,
    }
    return report, missed_df


def _query_report(frame, output, predictions, *, target, kind, classes=None, threshold=0.5,
                  conformal=None, explanations=None, event_col=None):
    """Show only outcomes actually observed in the query, retaining their original row numbers."""
    n = len(frame)
    if len(output) != n or len(predictions) != n:
        raise ValueError("The number of predictions does not match the new rows.")
    y = None
    event = None
    valid = np.zeros(n, dtype=bool)
    if target and target in frame:
        col = frame[target]
        if kind in ("regression", "survival"):
            y = pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            valid = np.isfinite(y)
            if kind == "survival":
                if event_col and event_col in frame:
                    event = _parse_binary_event(frame[event_col])
                    valid &= (y >= 0) & np.isfinite(event)
                else:
                    valid[:] = False
        elif classes:
            labels = {str(name): i for i, name in enumerate(classes)}
            normalized = _norm_key_series(col)
            # CSV columns with blanks can arrive as floats, turning a class of 1 into "1.0".
            direct = col.astype(str).map(labels)
            y = direct.fillna(normalized.map(labels)).fillna(-1).to_numpy(dtype=np.int64)
            valid = (y >= 0) & col.notna().to_numpy()
    rows = np.flatnonzero(valid)
    if len(rows) >= 2 and (event is None or event[rows].sum() >= 1):
        details = [explanations[i] for i in rows] if explanations is not None and len(explanations) == n else None
        report, misses = _build_score_report(
            kind, y[rows], np.asarray(predictions)[rows], classes=classes, threshold=threshold,
            conformal=conformal, row_explanations=details, row_numbers=rows + 1,
            event_true=event[rows].astype(np.int64) if event is not None else None,
            eval_source=f"Checked {len(rows):,} of {n:,} new rows with known outcomes",
        )
        report["query_rows"] = n
        report["unscored_rows"] = n - len(rows)
        return report, misses

    # A model's historical validation score cannot describe the new file.
    message = "Too few known outcomes to measure accuracy on these rows."
    cards = [{"label": "Predicted rows", "value": f"{n:,}", "sub": "New data", "accent": "teal"}]
    metrics = [{"name": "Predicted rows", "value": f"{n:,}", "detail": message}]
    if kind in ("regression", "survival"):
        values = pd.to_numeric(output["prediction"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if len(values):
            label = "Mean risk score" if kind == "survival" else "Mean prediction"
            average = _fmt_num(np.mean(values), 4)
            bounds = f"{_fmt_num(values.min(), 3)} to {_fmt_num(values.max(), 3)}"
            cards.append({"label": label, "value": average, "sub": "Average of new rows", "accent": "purple"})
            cards.append({"label": "Range", "value": bounds, "sub": "Lowest to highest", "accent": "purple"})
            metrics.append({"name": label, "value": average, "detail": bounds})
    else:
        counts = output["prediction"].astype(str).value_counts()
        if len(counts):
            cards.append({"label": "Most frequent prediction", "value": str(counts.index[0]),
                          "sub": f"{int(counts.iloc[0]):,} of {n:,} rows", "accent": "purple"})
        for label, count in counts.items():
            metrics.append({"name": f"Predicted {label}", "value": f"{count:,}",
                            "detail": f"{count / max(n, 1):.1%} of the new rows"})
    return {
        "task": kind, "task_label": "Prediction summary", "eval_source": message,
        "headline": f"Predictions for {n:,} new rows", "n_rows": n, "query_rows": n,
        "unscored_rows": n, "cards": cards, "metrics": metrics,
    }, None


def _write_query_report(path, *args, **kwargs):
    try:
        report, missed = _query_report(*args, **kwargs)
        _write_score_report(path, report, missed)
    except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
        print(f"Warning: could not write the report for these predictions. {exc}", flush=True)





def _write_score_report(base_path: str | Path, report: dict[str, Any], missed_df: pd.DataFrame | None = None) -> Path:
    bp = Path(base_path)
    bp.parent.mkdir(parents=True, exist_ok=True)
    if missed_df is not None and len(missed_df) > 0:
        miss_p = bp.with_name(f"{bp.stem}_missed_cases.csv")
        with atomic_output(miss_p) as tmp:
            missed_df.to_csv(tmp, index=False)
        report["missed_csv_path"] = str(miss_p)
    rep_p = bp.with_name(f"{bp.stem}_score_report.json")
    with atomic_output(rep_p) as tmp:
        tmp.write_text(json.dumps(_json_clean(report), indent=2, allow_nan=False), encoding="utf-8")
    print(f"WROTE score report -> {rep_p}", flush=True)
    return rep_p


def _fit_fast_refit(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    kind: str,
    n_cls: int,
    plan,
    seed: int = 42,
    *,
    groups: np.ndarray | None = None,
    time_order: np.ndarray | None = None,
):
    """Deterministic serializable refit model + group/time-safe OOF TE lookup maps for fast predict_only."""
    import lightgbm as lgb

    cln = UniversalSchemaCleaner(expand_dates=True, add_missing_indicators=True, drop_constant=True)
    Xc = cln.fit_transform(X_tr)
    cat_maps: dict[str, list[str]] = {}
    freq_maps: dict[str, dict[str, float]] = {}
    te_maps: dict[str, tuple[dict[str, float], float]] = {}
    enc: dict[str, Any] = {}
    n_tr = len(Xc)
    n_splits = 5 if n_tr >= 200 else 3
    prior = float(np.mean(np.asarray(y_tr, dtype=np.float64))) if kind in ("binary", "regression") else 0.0
    smooth = 15.0
    te_splits: list[tuple[np.ndarray, np.ndarray]] | None = None
    if kind in ("binary", "regression") and n_tr >= 80:
        te_splits, _ = make_cv_splits(n_tr, y_tr, kind, n_cls, n_splits, groups=groups, time_order=time_order, seed=seed)

    for c in Xc.columns:
        if _is_cat_series(Xc[c]):
            s = Xc[c].astype("string").fillna("__MISS__").astype(str)
            vc = s.value_counts()
            cats = list(vc.index)
            cat_maps[c] = cats
            fmap = (vc / max(1, len(s))).to_dict()
            freq_maps[c] = {str(k): float(v) for k, v in fmap.items()}
            enc[c] = pd.Categorical(s, categories=cats)
            enc[f"{c}__freq"] = s.map(fmap).fillna(0.0).to_numpy(dtype=np.float32)
            if len(vc) >= 4 and te_splits is not None:
                y_arr = np.asarray(y_tr, dtype=np.float64)
                te_oof = np.full(n_tr, np.nan, dtype=np.float32)
                for tr_i, va_i in te_splits:
                    fold_prior = float(np.mean(y_arr[tr_i]))
                    grp_f = pd.DataFrame({"k": s.iloc[tr_i].values, "y": y_arr[tr_i]}).groupby("k")["y"].agg(["sum", "count"])
                    enc_f = (grp_f["sum"] + smooth * fold_prior) / (grp_f["count"] + smooth)
                    te_oof[va_i] = s.iloc[va_i].map(enc_f).fillna(fold_prior).to_numpy(dtype=np.float32)
                grp = pd.DataFrame({"k": s.values, "y": y_arr}).groupby("k")["y"].agg(["sum", "count"])
                tm = ((grp["sum"] + smooth * prior) / (grp["count"] + smooth)).to_dict()
                te_maps[c] = ({str(k): float(v) for k, v in tm.items()}, prior)
                enc[f"{c}__te"] = te_oof
        else:
            enc[c] = _to_float32_safe(Xc[c])

    X_gm = pd.DataFrame(enc)
    fcols = list(X_gm.columns)
    (X_gm_safe,) = sanitize_tree_frames(X_gm)
    kw = dict(
        n_estimators=600, learning_rate=0.04, num_leaves=31,
        min_child_samples=max(5, min(30, n_tr // 40)),
        subsample=0.85, subsample_freq=1, colsample_bytree=0.80,
        random_state=seed, n_jobs=plan.cpu_threads, verbose=-1,
    )
    if kind == "regression":
        m = lgb.LGBMRegressor(objective="regression", **kw)
    elif kind == "binary":
        m = lgb.LGBMClassifier(objective="binary", **kw)
    else:
        m = lgb.LGBMClassifier(objective="multiclass", num_class=n_cls, **kw)
    m.fit(X_gm_safe, y_tr)
    return cln, fcols, {"cat_maps": cat_maps, "freq_maps": freq_maps, "te_maps": te_maps}, m


def _apply_refit_maps(Xc: pd.DataFrame, maps: dict[str, Any], fcols: list[str]) -> pd.DataFrame:
    out: dict[str, Any] = {}
    for c in Xc.columns:
        if c in maps["cat_maps"]:
            s = Xc[c].astype("string").fillna("__MISS__").astype(str)
            out[c] = pd.Categorical(s, categories=maps["cat_maps"][c])
            out[f"{c}__freq"] = s.map(maps["freq_maps"][c]).fillna(0.0).to_numpy(dtype=np.float32)
            if c in maps["te_maps"]:
                tm, prior = maps["te_maps"][c]
                out[f"{c}__te"] = s.map(tm).fillna(prior).to_numpy(dtype=np.float32)
        else:
            out[c] = _to_float32_safe(Xc[c])
    df = pd.DataFrame(out)
    for col in fcols:
        if col not in df.columns:
            df[col] = np.float32(0.0)
    (df_safe,) = sanitize_tree_frames(df[fcols])
    return df_safe


def _align_inputs(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        names = ", ".join(map(str, missing[:5]))
        if len(missing) == len(columns):
            raise SystemExit(f"No matching input columns. Check the header row. Expected columns include {names}.")
        print(f"Warning: {len(missing)} missing input columns, including {names}. Treating them as blank.", flush=True)
    return frame.reindex(columns=columns)


def _holdout_split(
    df_tr: pd.DataFrame,
    X_all: pd.DataFrame,
    y_all: np.ndarray,
    kind: str,
    n_cls: int,
    *,
    req_split: str,
    groups_col: str | None,
    time_col: str | None,
    test_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    if not (0.0 < float(test_size) < 1.0):
        raise SystemExit(f"--test-size must be strictly between 0 and 1 (got {test_size}).")
    has_grp = bool(groups_col and groups_col in df_tr.columns)
    has_tm = bool(time_col and time_col in df_tr.columns)
    if req_split in ("group", "both") and not has_grp:
        raise SystemExit(f"--split {req_split} requires a valid --groups-col column.")
    if req_split in ("time", "both") and not has_tm:
        raise SystemExit(f"--split {req_split} requires a valid --time-col column.")
    if has_grp and req_split in ("group", "both") and int(df_tr[groups_col].astype(str).nunique()) < 2:
        raise SystemExit(f"Group column '{groups_col}' has fewer than 2 unique groups.")

    if req_split in ("auto", "both") and has_grp and has_tm:
        t_ord = parse_time_order(df_tr[time_col])
        if t_ord is None or int(np.isfinite(t_ord).sum()) < 2:
            raise SystemExit(f"Time column '{time_col}' has fewer than 2 parseable timestamps.")
        return make_single_val_split(
            len(df_tr), y_all, "regression" if kind == "survival" else kind, max(2, n_cls),
            test_size=test_size, groups=df_tr[groups_col].astype(str).values, time_order=t_ord, seed=42,
        )

    if (req_split in ("group", "both") or (req_split == "auto" and has_grp)) and has_grp:
        return make_single_val_split(
            len(df_tr), y_all, "regression" if kind == "survival" else kind, max(2, n_cls),
            test_size=test_size, groups=df_tr[groups_col].astype(str).values, seed=42,
        )

    if (req_split == "time" or (req_split == "auto" and has_tm)) and has_tm:
        t_ord = parse_time_order(df_tr[time_col])
        if t_ord is None or int(np.isfinite(t_ord).sum()) < 2:
            raise SystemExit(f"Time column '{time_col}' has fewer than 2 parseable timestamps.")
        return make_single_val_split(
            len(df_tr), y_all, "regression" if kind == "survival" else kind, max(2, n_cls),
            test_size=test_size, time_order=t_ord, seed=42,
        )

    if kind in ("binary", "multiclass"):
        eff_nc = max(2, n_cls)
        n_te_est = int(np.ceil(len(y_all) * float(test_size)))
        n_tr_est = len(y_all) - n_te_est
        if (
            int(np.bincount(y_all.astype(int), minlength=eff_nc).min()) >= 2
            and n_te_est >= eff_nc
            and n_tr_est >= eff_nc
        ):
            return next(StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=42).split(X_all, y_all))
        return make_single_val_split(len(y_all), y_all, kind, n_cls, test_size=test_size, seed=42)
    return next(ShuffleSplit(n_splits=1, test_size=test_size, random_state=42).split(X_all))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Omni-Neon 6.0.0 Offline Tabular Engine")
    p.add_argument("--action", choices=["train_and_predict", "train_only", "predict_only"], default="train_and_predict")
    p.add_argument("--train-csv", "--train")
    p.add_argument("--predict-csv", "--query")
    p.add_argument("--output-csv", "--output", default="predictions.csv")
    p.add_argument("--model-path", "--bundle", "--save-model", "--load-model", default=None)
    p.add_argument("--target", default="target")
    p.add_argument("--task", choices=["auto", "classification", "regression", "survival"], default="auto")
    p.add_argument("--event-col", default=None, help="Binary event indicator column (1=event, 0=censored) for --task survival.")
    p.add_argument("--mode", choices=["fast", "balanced", "simple", "commercial", "best", "research"], default="simple")
    p.add_argument("--edition", choices=["auto", "commercial", "research"], default="auto", help="Override model license edition (default: derived from --mode).")
    p.add_argument("--weights-dir", default=None, help="Optional path to offline model weights directory.")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--vram-profile", choices=["auto", "safe_4300", "high_vram"], default="auto")
    p.add_argument("--drop-cols", nargs="+", default=[])
    p.add_argument("--groups-col", "--group")
    p.add_argument("--time-col", "--time")
    p.add_argument("--split", choices=["auto", "iid", "group", "time", "both"], default="auto")
    p.add_argument("--no-auto-structure", action="store_true", help="Disable automatic detection of Group and Time columns.")
    p.add_argument("--no-auto-group", action="store_true", help="Disable automatic Group column detection (still honors --groups-col).")
    p.add_argument("--no-auto-time", action="store_true", help="Disable automatic Time column detection (still honors --time-col).")
    p.add_argument("--test-size", type=float, default=0.20)
    p.add_argument("--threshold", type=float, default=None, help="Binary decision threshold (default: auto OOF-optimal on imbalanced binary, 0.50 on balanced).")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--join-tables", nargs="+", default=[], help="Secondary relational tables: path[:key[:time_col]].")
    p.add_argument("--predict-join-tables", nargs="+", default=[], help="Secondary relational tables for query/predict rows.")
    p.add_argument("--join-key", default=None, help="Default foreign key column for --join-tables.")
    p.add_argument("--ts-lags", action="store_true", help="Force strictly causal shift(1) exogenous lag & rolling features along --time-col (by default, auto-gated on chronological CV whenever Time is active).")
    p.add_argument("--no-ts-lags", action="store_true", help="Disable automatic causal time-series lag & rolling feature generation.")
    p.add_argument("--ts-target-lags", action="store_true", help="Force causal shift(1) target lags (by default, auto-gated only for 1-step-ahead queries).")
    p.add_argument("--no-ts-target-lags", action="store_true", help="Disable automatic 1-step causal target lag generation.")
    p.add_argument("--hpo-trials", type=int, default=None, help="Budgeted GBDT HPO trials (default: auto on >=50k rows; 0 disables).")
    p.add_argument("--explain", action="store_true", help="Output per-row top TreeSHAP drivers and <output>_feature_importance.csv.")
    p.add_argument("--fast-serve", action="store_true", help="On predict_only, serve purely from pre-fitted serialized weights (zero refit).")
    p.add_argument("--train-sheet")
    p.add_argument("--query-sheet")
    p.add_argument("--train-table", type=int)
    p.add_argument("--query-table", type=int)
    p.add_argument("--no-header", action="append", default=[])
    p.add_argument("--corrupt-threshold", type=float, default=0.05)
    p.add_argument("--no-text-embeddings", action="store_true")
    p.add_argument("--inspect-bundle")
    p.add_argument("--probe-hardware", action="store_true")
    # Omni.exe desktop launcher flags accepted for full UI compatibility
    p.add_argument("--policy", choices=["raw", "auto", "history"], default="raw")
    p.add_argument("--history-csv", "--history")
    p.add_argument("--history-sheet")
    p.add_argument("--history-table", type=int)
    args = p.parse_args(argv)

    if args.threshold is not None and not 0.0 <= args.threshold <= 1.0:
        raise SystemExit("Choose a threshold between 0 and 1.")
    if args.n_folds < 1:
        raise SystemExit("Choose at least one validation split.")

    if args.probe_hardware:
        sp = probe_hardware()
        pl = make_run_plan(10_000, 20, device=args.device, vram_profile=args.vram_profile, spec=sp)
        print(json.dumps(describe_plan(pl), indent=2))
        return 0

    if args.inspect_bundle:
        b = _load_bundle(Path(args.inspect_bundle))
        feats = list(b.get("columns") or [])
        text_cols = set(b.get("text_cols") or [])
        srows = b.get("sample_rows") or []
        srow = srows[0] if srows else {}
        rcfg = b.get("run_cfg") or {}
        print(json.dumps({
            "version": b["version"],
            "task": b.get("task") or "",
            "target": b.get("target") or "",
            "mode": str(rcfg.get("run_mode") or "simple"),
            "n_columns": len(feats),
            "columns": feats,
            "features": feats,
            "types": ["text" if c in text_cols else "num" for c in feats],
            "sample": [str(srow.get(c, "")) for c in feats] if isinstance(srow, dict) else [],
            "sample_rows": [[str(r.get(c, "")) for c in feats] for r in srows if isinstance(r, dict)],
            "col_stats": b.get("col_stats") or {},
            "classes": b.get("classes") or [],
            "regime": str((b.get("meta") or {}).get("edition") or ""),
            "optional_cols": list(b.get("optional_cols") or []),
            "group_col": str(b.get("group_col") or ""),
            "time_col": str(b.get("time_col") or ""),
            "supports_zero_refit": bool(
                (b.get("kind") == "survival" and (b.get("v6_survival_deploy") or {}).get("folds"))
                or (b.get("v6_deploy") or {}).get("serialized_models")
                or (b.get("v6_deploy") or {}).get("distilled_fast_student")
            ),
            "meta": b.get("meta"),
        }))
        return 0

    if args.action == "train_only" and not args.model_path:
        args.model_path = "saved_models/omni_v6_model.joblib"
    model_in = args.action == "predict_only"
    sources = [args.train_csv, args.predict_csv, args.model_path if model_in else None]
    for specs in (args.join_tables, args.predict_join_tables):
        if specs:
            sources.extend(item["path"] for item in parse_table_specs(specs, default_key=args.join_key))
    results = [] if model_in else [args.model_path]
    if args.action != "train_only":
        results.append(args.output_csv)
    base = args.model_path if args.action == "train_only" else args.output_csv
    if base:
        prefix = Path(base)
        for extra in ("_missed_cases.csv", "_score_report.json", "_feature_importance.csv"):
            results.append(prefix.with_name(prefix.stem + extra))
    try:
        protect_inputs(sources, results)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    if args.action == "predict_only":
        if not args.model_path:
            raise SystemExit("--model-path is required for --action predict_only.")
        if not args.predict_csv:
            raise SystemExit("--predict-csv is required for --action predict_only.")
        with offline_guard():
            b = _load_bundle(Path(args.model_path))
            wdir_p = Path(args.weights_dir) if args.weights_dir else (ROOT / "omni_v6" / "weights")
            Q = _read_table(
                args.predict_csv,
                sheet=args.query_sheet,
                table_index=args.query_table,
                headerless=_is_headerless("query", args.predict_csv, args.no_header),
                skip_bad=False,
                max_bad_frac=0.0,
                str_cols=set(b.get("text_cols") or []),
            )
            p_joins = args.predict_join_tables or args.join_tables
            if p_joins:
                Q, _ = join_relational_tables(
                    Q,
                    parse_table_specs(p_joins, default_key=args.join_key or b.get("join_key")),
                    schemas_in=b.get("join_schemas"),
                )
            ts_cfg = b.get("ts_cfg")
            Q_feat = Q
            if ts_cfg and ts_cfg.get("time_col") in Q.columns:
                drop_ts = [c for c in (b.get("target"), b.get("event_col")) if c]
                Q_ts = Q.drop(columns=drop_ts, errors="ignore")
                Q_ts, _ = add_causal_time_features(
                    Q_ts,
                    str(ts_cfg["time_col"]),
                    target_col=(b.get("target") if ts_cfg.get("include_target_lags") else None),
                    groups_col=ts_cfg.get("groups_col"),
                    history_df=b.get("ts_history_tail"),
                    lag_cols_in=ts_cfg.get("lag_cols"),
                    med_dt_in=ts_cfg.get("med_dt"),
                    freeze_history=True,
                )
                Q_feat = Q_ts
            X_q = _align_inputs(Q_feat, b["columns"])
            print(f"Predicting {len(X_q)} rows...", flush=True)
            cfg = b.get("run_cfg", {})
            conformal_q: dict[str, Any] = (b.get("meta") or {}).get("conformal") or {}
            row_expl_q: list[str] = []
            feat_imps_q: list[dict[str, Any]] = (b.get("meta") or {}).get("feature_importances") or []

            deploy: dict[str, Any] | None = None
            if b.get("kind") == "survival":
                surv_dep = b.get("v6_survival_deploy")
                if not surv_dep:
                    raise SystemExit("Saved survival bundle is missing 'v6_survival_deploy' artifacts.")
                eff_fast_s = bool(args.fast_serve or args.mode == "fast")
                preds = predict_v6_survival_deployed(
                    X_q, surv_dep,
                    weights_dir=wdir_p,
                    device=args.device,
                    vram_profile=args.vram_profile,
                    fast_serve=eff_fast_s,
                )
                serve_dev = "cpu" if eff_fast_s else make_run_plan(
                    int(surv_dep.get("n_train_rows", 1_000)), int(surv_dep.get("n_features", max(1, X_q.shape[1]))),
                    device=args.device, vram_profile=args.vram_profile,
                ).device
                print(f"V6.1 survival [zero-refit] served on {serve_dev}.", flush=True)
                print(f"Fitted Omni-Neon 6.0.0 on {serve_dev}.", flush=True)
            else:
                deploy = b.get("v6_deploy")
                if deploy is None and "X_tr" in b and "y_tr" in b:
                    # Upgrade already-saved V6 bundles automatically to single-pass inference when safe
                    bm = b.get("meta") or {}
                    w_saved = bm.get("weights") or {}
                    if (
                        w_saved
                        and not bm.get("ridge_stack_active")
                        and not bm.get("trend_detrended")
                        and float(bm.get("residual_alpha") or 0.0) == 0.0
                        and float(bm.get("l2_stack_alpha") or 0.0) == 0.0
                    ):
                        y_arr_s = np.asarray(b["y_tr"], dtype=np.float64 if b["kind"] == "regression" else np.int64)
                        y_sh = float(np.mean(y_arr_s)) if b["kind"] == "regression" else 0.0
                        y_sd = float(np.std(y_arr_s)) if b["kind"] == "regression" else 1.0
                        use_sh = bool(b["kind"] == "regression" and abs(y_sh) > 10.0 * max(1.0, y_sd) and y_sd > 0)
                        deploy = {
                            "version": "6.0.0",
                            "edition": cfg.get("edition", bm.get("edition", "commercial")),
                            "mode": cfg.get("run_mode", "balanced"),
                            "kind": b["kind"],
                            "n_classes": int(b["n_classes"]),
                            "active_models": [k for k, wi in w_saved.items() if float(wi) > 0.0],
                            "weights": {k: float(wi) for k, wi in w_saved.items() if float(wi) > 0.0},
                            "temps": {k: float(t) for k, t in (bm.get("temps") or {}).items()},
                            "t_ens": float(bm.get("ensemble_temp", 1.0)),
                            "b_ens": bm.get("ensemble_bias"),
                            "vec_ens": bm.get("ensemble_vec_scale"),
                            "y_shift": y_sh if use_sh else 0.0,
                            "use_shift": use_sh,
                            "trend_state": None,
                            "ridge_state": None,
                            "res_state": None,
                            "res_cleaner": None,
                            "enable_autofe": False,
                            "enable_text_embeddings": bool(cfg.get("enable_text_embeddings", not args.no_text_embeddings)),
                            "seed": 42,
                        }
                has_ser = bool(deploy and (deploy.get("serialized_models") or deploy.get("distilled_fast_student")))
                has_ctx = ("X_tr" in b and "y_tr" in b)
                if (not has_ser and not has_ctx) or (args.mode == "fast" and not has_ser):
                    if args.mode != "fast" and cfg.get("run_mode") != "fast":
                        print("NOTE: Bundle lacks full training context and serialized models; using fast refit model.", flush=True)
                    cln: UniversalSchemaCleaner = b["cleaner"]
                    Xc = cln.transform(X_q)
                    Xq_gm = _apply_refit_maps(Xc, b["refit_maps"], b["feature_cols"])
                    m = b["refit_model"]
                    preds = m.predict(Xq_gm) if b["kind"] == "regression" else m.predict_proba(Xq_gm)
                    if args.explain:
                        fi_r, row_expl_q = compute_treeshap_attributions(m, Xq_gm, b["feature_cols"], b["kind"], top_k=3)
                        if fi_r and not feat_imps_q:
                            feat_imps_q = fi_r
                    print("Fitted Omni-Neon 6.0.0 on cpu.", flush=True)
                elif deploy is not None:
                    preds, meta_p = predict_v6_deployed(
                        b.get("X_tr"), b.get("y_tr"), X_q, deploy,
                        device=args.device, vram_profile=args.vram_profile,
                        weights_dir=wdir_p,
                        explain=args.explain,
                        fast_serve=(args.fast_serve or args.mode == "fast"),
                        progress_cb=lambda msg: print(msg, flush=True),
                    )
                    conformal_q = meta_p.get("conformal") or conformal_q
                    row_expl_q = meta_p.get("row_explanations") or []
                    feat_imps_q = meta_p.get("feature_importances") or feat_imps_q
                    if args.explain and not row_expl_q and b.get("refit_model") is not None and b.get("cleaner") is not None:
                        Xc_e = b["cleaner"].transform(X_q)
                        Xq_e = _apply_refit_maps(Xc_e, b["refit_maps"], b["feature_cols"])
                        fi_r, row_expl_q = compute_treeshap_attributions(b["refit_model"], Xq_e, b["feature_cols"], b["kind"], top_k=3)
                        if fi_r and not feat_imps_q:
                            feat_imps_q = fi_r
                    print(f"Fitted Omni-Neon 6.0.0 on {meta_p['plan']['device']}.", flush=True)
                else:
                    _, preds, meta_p = run_v6_oof_pipeline(
                        b["X_tr"], b["y_tr"], X_q, b["kind"], int(b["n_classes"]),
                        edition=cfg.get("edition", "commercial"),
                        mode=cfg.get("run_mode", "balanced"),
                        device=args.device, vram_profile=args.vram_profile,
                        n_folds=int(cfg.get("n_folds", args.n_folds)),
                        enable_text_embeddings=bool(cfg.get("enable_text_embeddings", not args.no_text_embeddings)),
                        weights_dir=ROOT / "omni_v6" / "weights",
                        explain=args.explain,
                        progress_cb=lambda msg: print(msg, flush=True),
                    )
                    conformal_q = meta_p.get("conformal") or conformal_q
                    row_expl_q = meta_p.get("row_explanations") or []
                    feat_imps_q = meta_p.get("feature_importances") or feat_imps_q
                    print(f"Fitted Omni-Neon 6.0.0 on {meta_p['plan']['device']}.", flush=True)
            eff_thresh_q = (
                float(args.threshold)
                if args.threshold is not None
                else float(
                    (deploy or {}).get(
                        "optimal_threshold",
                        (b.get("meta") or {}).get("optimal_threshold", 0.50),
                    )
                )
            )
            out_df = _format_preds(
                preds, b["kind"], b.get("classes"), eff_thresh_q,
                conformal=conformal_q,
                row_explanations=row_expl_q if args.explain else None,
            )
            Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
            with atomic_output(args.output_csv) as tmp:
                out_df.to_csv(tmp, index=False)
            print(f"WROTE {len(out_df)} predictions -> {args.output_csv}", flush=True)
            if args.explain and feat_imps_q:
                _write_feature_importance_csv(args.output_csv, feat_imps_q)
            _write_query_report(
                args.output_csv, Q, out_df, preds, target=b.get("target"), kind=b["kind"],
                classes=b.get("classes"), event_col=b.get("event_col"), threshold=eff_thresh_q,
                conformal=conformal_q, explanations=row_expl_q if args.explain else None,
            )
            return 0

    if not args.train_csv:
        raise SystemExit("--train-csv is required.")
    df_tr = _read_table(
        args.train_csv,
        sheet=args.train_sheet,
        table_index=args.train_table,
        headerless=_is_headerless("train", args.train_csv, args.no_header),
        skip_bad=(args.corrupt_threshold > 0.0),
        max_bad_frac=args.corrupt_threshold,
    )
    join_schemas: list[dict[str, Any]] = []
    if args.join_tables:
        df_tr, join_schemas = join_relational_tables(
            df_tr, parse_table_specs(args.join_tables, default_key=args.join_key),
        )
        print(f"Joined {len(join_schemas)} relational table(s) -> {df_tr.shape[1]} columns.", flush=True)
    if args.target not in df_tr.columns:
        raise SystemExit(f"Target column '{args.target}' not found. Available: {list(df_tr.columns)[:20]}")
    df_tr = df_tr.dropna(subset=[args.target]).reset_index(drop=True)
    drop_set = set(args.drop_cols or [])

    task = _detect_task(df_tr[args.target], args.task, event_col=args.event_col)
    classes: list[str] | None = None
    event_all: np.ndarray | None = None
    if task == "survival":
        if not args.event_col or args.event_col not in df_tr.columns:
            raise SystemExit("--task survival requires --event-col pointing to a binary event column (1=event, 0=censored).")
        if args.event_col == args.target:
            raise SystemExit("Choose different columns for time until the event and whether it happened.")
        drop_set.add(args.event_col)
        y_all = pd.to_numeric(df_tr[args.target], errors="coerce").to_numpy(dtype=np.float64)
        ev_raw = _parse_binary_event(df_tr[args.event_col])
        if np.any(~np.isfinite(ev_raw) & df_tr[args.event_col].notna().to_numpy()):
            raise SystemExit("Check the event column. Use 1 for an event and 0 for no observed event.")
        ok = np.isfinite(y_all) & (y_all >= 0.0) & np.isfinite(ev_raw)
        df_tr = df_tr.loc[ok].reset_index(drop=True)
        y_all = y_all[ok]
        event_all = (ev_raw[ok] > 0).astype(np.int64)
        if int(event_all.sum()) < 4:
            raise SystemExit(f"Survival task requires at least 4 observed events (got {int(event_all.sum())}).")
        n_cls, kind = 0, "survival"
    elif task == "classification":
        y_cls_s = _norm_key_series(df_tr[args.target])
        cls_arr, y_all = np.unique(y_cls_s.values, return_inverse=True)
        classes = [str(c) for c in cls_arr]
        n_cls = len(classes)
        if n_cls < 2:
            raise SystemExit(f"Classification target '{args.target}' has only {n_cls} unique class; at least 2 required.")
        kind = "binary" if n_cls == 2 else "multiclass"
    else:
        y_all = pd.to_numeric(df_tr[args.target], errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(y_all)
        df_tr = df_tr.loc[ok].reset_index(drop=True)
        y_all = y_all[ok]
        n_cls, kind = 0, "regression"

    if len(df_tr) < 4:
        raise SystemExit(f"Need at least 4 valid training rows after filtering missing targets (got {len(df_tr)}).")

    # Automatic conservative Group / Time structure detection (honors explicit flags & --split iid)
    req_split = str(args.split or "auto").lower()
    eff_split = req_split
    ts_panel_group: str | None = None
    auto_struct: dict[str, Any] = {
        "auto_checked": False,
        "groups_col": args.groups_col,
        "time_col": args.time_col,
        "panel_group_col": None,
        "panel_balanced": False,
        "split": req_split,
    }
    if req_split != "iid" and not args.no_auto_structure:
        allow_auto_g = (not args.groups_col) and (not args.no_auto_group) and req_split in ("auto", "group", "both")
        allow_auto_t = (not args.time_col) and (not args.no_auto_time) and req_split in ("auto", "time", "both")
        if allow_auto_g or allow_auto_t:
            excl_det = set(drop_set) | {args.target} | ({args.event_col} if args.event_col else set())
            det = detect_structure_columns(df_tr, exclude_cols=excl_det, allow_group=allow_auto_g, allow_time=allow_auto_t)
            auto_struct["auto_checked"] = True
            det_g = args.groups_col or (det["groups_col"] if allow_auto_g else None)
            det_t = args.time_col or (det["time_col"] if allow_auto_t else None)
            if det_g and det_t and (not args.groups_col) and req_split == "auto" and det["panel_balanced"]:
                # Balanced calendar panel (all entities end at same time): chronological time split, keep entity ID & use for causal lags
                ts_panel_group = det_g
                args.time_col = det_t
                eff_split = "time"
                auto_struct["panel_balanced"] = True
                auto_struct["panel_group_col"] = ts_panel_group
            else:
                if det_g and not args.groups_col:
                    args.groups_col = det_g
                if det_t and not args.time_col:
                    args.time_col = det_t
                if req_split == "auto":
                    if args.groups_col and args.time_col:
                        eff_split = "both"
                    elif args.groups_col:
                        eff_split = "group"
                    elif args.time_col:
                        eff_split = "time"
                    else:
                        eff_split = "iid"
            auto_struct["groups_col"] = args.groups_col
            auto_struct["time_col"] = args.time_col
            auto_struct["split"] = eff_split
            parts_s: list[str] = []
            if args.groups_col:
                parts_s.append(f"groups_col={args.groups_col} ({det['n_groups']} groups)")
            elif ts_panel_group:
                parts_s.append(f"panel_entity={ts_panel_group} ({det['n_groups']} entities, balanced panel)")
            if args.time_col:
                parts_s.append(f"time_col={args.time_col} ({det['n_times']} timestamps)")
            if parts_s:
                print(f"Auto-detected structure: {', '.join(parts_s)} -> split={eff_split}", flush=True)
            elif req_split == "auto":
                print("Auto-detected structure: none -> split=iid", flush=True)

    if eff_split == "auto":
        if args.groups_col and args.time_col:
            eff_split = "both"
        elif args.groups_col:
            eff_split = "group"
        elif args.time_col:
            eff_split = "time"
        else:
            eff_split = "iid"
        auto_struct["split"] = eff_split

    outcomes = {args.target, args.event_col} - {None}
    if ((eff_split in ("group", "both") and args.groups_col in outcomes)
            or (eff_split in ("time", "both") and args.time_col in outcomes)):
        raise SystemExit("Group and time columns must be different from the outcome you want to predict.")
    if eff_split in ("group", "both"):
        if not args.groups_col or args.groups_col not in df_tr.columns:
            raise SystemExit("Choose a group column from the training table.")
        if df_tr[args.groups_col].isna().any() or df_tr[args.groups_col].nunique() < 2:
            raise SystemExit("Fill in missing group IDs and use at least two different groups.")
        drop_set.add(args.groups_col)
    if eff_split in ("time", "both"):
        if not args.time_col or args.time_col not in df_tr.columns:
            raise SystemExit("Choose a date or time column from the training table.")
        dates = parse_time_order(df_tr[args.time_col])
        if dates is None or not np.isfinite(dates).all() or np.unique(dates).size < 2:
            raise SystemExit("Check the time column. Fill in missing dates and use at least two different times.")

    base_feat_cols = [c for c in df_tr.columns if c != args.target and c not in drop_set]
    if not base_feat_cols:
        raise SystemExit("No input feature columns remaining after removing target and --drop-cols.")

    y_te_eval = None
    event_tr = event_all
    event_te_eval = None
    if args.predict_csv and args.action == "train_and_predict":
        df_te_raw = _read_table(
            args.predict_csv,
            sheet=args.query_sheet,
            table_index=args.query_table,
            headerless=_is_headerless("query", args.predict_csv, args.no_header),
            skip_bad=False,
            max_bad_frac=0.0,
        )
        p_joins = args.predict_join_tables or args.join_tables
        if p_joins and join_schemas:
            df_te_raw, _ = join_relational_tables(
                df_te_raw,
                parse_table_specs(p_joins, default_key=args.join_key),
                schemas_in=join_schemas,
            )
        df_tr_sp, y_tr = df_tr.reset_index(drop=True), y_all
        df_te_sp = df_te_raw.drop(columns=[args.target], errors="ignore").reset_index(drop=True)
    elif args.action == "train_only":
        df_tr_sp, y_tr = df_tr.reset_index(drop=True), y_all
        df_te_sp = df_tr_sp.iloc[: min(10, len(df_tr_sp))].drop(columns=[args.target], errors="ignore").reset_index(drop=True)
    else:
        tr_i, te_i = _holdout_split(
            df_tr, df_tr[base_feat_cols], event_all if (kind == "survival" and event_all is not None) else y_all,
            "binary" if kind == "survival" else kind, 2 if kind == "survival" else n_cls,
            req_split=eff_split,
            groups_col=args.groups_col,
            time_col=args.time_col,
            test_size=args.test_size,
        )
        excluded = len(df_tr) - len(tr_i) - len(te_i)
        if excluded:
            print(f"Left out {excluded} earlier records of test groups to keep training and testing separate.", flush=True)
            auto_struct["excluded_holdout_rows"] = excluded
        df_tr_sp, y_tr = df_tr.iloc[tr_i].reset_index(drop=True), y_all[tr_i]
        df_te_sp = df_tr.iloc[te_i].drop(columns=[args.target], errors="ignore").reset_index(drop=True)
        y_te_eval = y_all[te_i]
        if event_all is not None:
            event_tr, event_te_eval = event_all[tr_i], event_all[te_i]

    # Thread group & time structure into inner CV, TE, AutoFE, auto TS gate, and L2 Stacker (zero leakage!)
    grp_tr: np.ndarray | None = None
    tm_tr: np.ndarray | None = None
    if eff_split != "iid":
        if args.groups_col and args.groups_col in df_tr_sp.columns and eff_split in ("auto", "group", "both"):
            grp_tr = df_tr_sp[args.groups_col].astype(str).to_numpy()
        if args.time_col and args.time_col in df_tr_sp.columns and eff_split in ("auto", "time", "both"):
            tm_tr = parse_time_order(df_tr_sp[args.time_col])

    # Strictly causal time-series lag/rolling features: explicit (--ts-lags / --ts-target-lags) OR auto CV-gated!
    ts_cfg: dict[str, Any] | None = None
    ts_history_tail: pd.DataFrame | None = None
    ts_grp_col = args.groups_col or ts_panel_group
    run_ts_lags = False
    use_tgt_lags = False
    auto_ts_info: dict[str, Any] = {
        "mode": "disabled",
        "enabled": False,
        "include_target_lags": False,
        "groups_col": ts_grp_col,
        "time_col": args.time_col,
    }
    if args.ts_lags or args.ts_target_lags:
        if not args.time_col or args.time_col not in df_tr_sp.columns:
            raise SystemExit("--ts-lags requires a valid --time-col present in the training table.")
        run_ts_lags = True
        use_tgt_lags = bool(args.ts_target_lags and kind != "survival")
        auto_ts_info = {
            "mode": "explicit",
            "enabled": True,
            "include_target_lags": use_tgt_lags,
            "groups_col": ts_grp_col,
            "time_col": args.time_col,
            "reason": "explicit CLI flag",
        }
    elif (not args.no_ts_lags) and eff_split != "iid" and args.time_col and args.time_col in df_tr_sp.columns:
        one_step_q = False
        if args.action == "train_and_predict" and args.predict_csv and len(df_te_sp) >= 1:
            if ts_grp_col and ts_grp_col in df_te_sp.columns:
                vc_q = df_te_sp[ts_grp_col].value_counts(dropna=True)
                one_step_q = bool(len(vc_q) > 0 and int(vc_q.max()) <= 1)
            else:
                one_step_q = bool(len(df_te_sp) == 1)
        allow_auto_tgt = bool(one_step_q and (not args.no_ts_target_lags) and kind != "survival")
        ts_sel = select_auto_causal_ts_features(
            df_tr_sp, y_tr, kind, n_cls, args.time_col, args.target,
            groups_col=ts_grp_col, split_groups=grp_tr,
            exclude_cols=drop_set, event_tr=event_tr,
            allow_target_lags=allow_auto_tgt,
            n_folds=min(3, max(2, int(args.n_folds))),
        )
        run_ts_lags = bool(ts_sel.get("use_ts_lags"))
        use_tgt_lags = bool(ts_sel.get("use_target_lags") and kind != "survival")
        auto_ts_info = {
            "mode": "auto",
            "enabled": run_ts_lags,
            "include_target_lags": use_tgt_lags,
            "groups_col": ts_grp_col,
            "time_col": args.time_col,
            "exog_gain_rel": ts_sel.get("exog_gain_rel"),
            "target_gain_rel": ts_sel.get("target_gain_rel"),
            "reason": ts_sel.get("reason"),
        }
        if run_ts_lags:
            kind_lbl = "exogenous + 1-step target" if use_tgt_lags else "exogenous"
            print(f"Auto-enabled causal time-series features ({kind_lbl}; {ts_sel['reason']}).", flush=True)
        else:
            print(f"Auto-checked causal time-series features: skipped ({ts_sel['reason']}).", flush=True)

    if run_ts_lags:
        # Avoid multi-step NaN target-lag shift by excluding target & dropped/event cols unless target lags are enabled
        ts_excl = set(drop_set) | (set() if use_tgt_lags else {args.target})
        df_tr_sp, ts_meta = add_causal_time_features(
            df_tr_sp,
            args.time_col,
            target_col=(args.target if use_tgt_lags else None),
            groups_col=ts_grp_col,
            exclude_cols=ts_excl,
        )
        if ts_meta:
            df_te_sp, _ = add_causal_time_features(
                df_te_sp,
                args.time_col,
                target_col=(args.target if use_tgt_lags else None),
                groups_col=ts_grp_col,
                exclude_cols=ts_excl,
                history_df=df_tr_sp,
                lag_cols_in=ts_meta["lag_cols"],
                med_dt_in=ts_meta.get("med_dt"),
            )
            ts_cfg = {
                "time_col": args.time_col,
                "groups_col": ts_meta.get("groups_col"),
                "lag_cols": list(ts_meta.get("lag_cols") or []),
                "include_target_lags": use_tgt_lags,
                "med_dt": ts_meta.get("med_dt"),
            }
            keep_h = list(dict.fromkeys(
                [args.time_col]
                + ([ts_meta["groups_col"]] if ts_meta.get("groups_col") else [])
                + list(ts_meta.get("lag_cols") or [])
            ))
            keep_h = [c for c in keep_h if c in df_tr_sp.columns]
            h_ord = parse_time_order(df_tr_sp[args.time_col])
            h_df = df_tr_sp[keep_h].copy()
            if h_ord is not None:
                h_df = h_df.iloc[np.argsort(h_ord, kind="mergesort")]
            if ts_meta.get("groups_col") and ts_meta["groups_col"] in h_df.columns:
                n_grps = max(1, int(h_df[ts_meta["groups_col"]].nunique(dropna=True)))
                tail_k = max(1, min(16, 50_000 // n_grps))
                ts_history_tail = h_df.groupby(ts_meta["groups_col"], sort=False).tail(tail_k).reset_index(drop=True)
            else:
                ts_history_tail = h_df.tail(64).reset_index(drop=True)
            auto_ts_info["added_cols"] = len(ts_meta["added_cols"])
            print(f"Added {len(ts_meta['added_cols'])} strictly causal time-series lag/rolling features.", flush=True)

    feat_cols = [c for c in df_tr_sp.columns if c != args.target and c not in drop_set]
    X_tr = df_tr_sp[feat_cols].reset_index(drop=True)
    X_te = _align_inputs(df_te_sp, feat_cols).reset_index(drop=True)

    run_mode, edition = _mode_to_edition(args.mode)
    if args.edition in ("commercial", "research"):
        edition = args.edition
    wdir = Path(args.weights_dir) if args.weights_dir else (ROOT / "omni_v6" / "weights")
    save_path = args.model_path

    if kind == "survival":
        surv_deploy: dict[str, Any] | None = {} if (args.action in ("train_only", "train_and_predict") and save_path) else None
        print(f"Fitting Omni-Neon 6.0.0 Survival ({edition}, {run_mode})...", flush=True)
        oof_preds, te_preds, meta = run_v6_survival_pipeline(
            X_tr, y_tr, event_tr, X_te,
            mode=run_mode, edition=edition, weights_dir=wdir,
            device=args.device, vram_profile=args.vram_profile,
            n_folds=args.n_folds, groups=grp_tr, time_order=tm_tr,
            progress_cb=lambda m: print(m, flush=True),
            deploy_out=surv_deploy,
        )
        meta["auto_structure"] = auto_struct
        meta["auto_ts_lags"] = auto_ts_info
        surv_eval_idx = meta.pop("eval_idx", None)
        print(f"Fitted Omni-Neon 6.0.0 on {meta['plan']['device']}.", flush=True)
        surv_rep: dict[str, Any] | None = None
        surv_miss: pd.DataFrame | None = None
        try:
            if y_te_eval is not None and event_te_eval is not None:
                surv_rep, surv_miss = _build_score_report(
                    "survival", y_te_eval, te_preds, event_true=event_te_eval, eval_source="Holdout Test Set"
                )
            elif oof_preds is not None and len(oof_preds) == len(y_tr):
                surv_rep, surv_miss = _build_score_report(
                    "survival", y_tr, oof_preds, event_true=event_tr, eval_source=f"{int(meta.get('folds', args.n_folds))}-Fold CV OOF"
                )
            elif oof_preds is not None and surv_eval_idx is not None and len(surv_eval_idx) == len(oof_preds) and len(oof_preds) >= 2:
                ev_i = np.asarray(surv_eval_idx, dtype=np.int64)
                surv_rep, surv_miss = _build_score_report(
                    "survival", y_tr[ev_i], oof_preds, event_true=event_tr[ev_i], row_numbers=ev_i + 1,
                    eval_source=f"Internal validation ({meta.get('folds', int(args.n_folds))} folds)",
                )
            if surv_rep is not None:
                meta["score_summary"] = {k: surv_rep[k] for k in ("task", "task_label", "eval_source", "headline", "n_rows", "cards", "metrics") if k in surv_rep}
        except Exception as exc:
            print(f"Warning: survival score report skipped: {exc}", flush=True)
        if args.action in ("train_only", "train_and_predict") and save_path:
            sample_rows = [
                {c: ("" if pd.isna(r[c]) else str(r[c])) for c in feat_cols}
                for _, r in X_tr.head(5).iterrows()
            ]
            col_stats_s, text_cols_s = _build_col_stats(X_tr, feat_cols)
            bundle = {
                "tag": PROVENANCE_TAG, "version": "6.0.0", "task": "survival", "kind": "survival",
                "target": args.target, "event_col": args.event_col, "columns": feat_cols,
                "classes": None, "n_classes": 0, "text_cols": text_cols_s, "sample_rows": sample_rows,
                "col_stats": col_stats_s, "optional_cols": [], "group_col": str(args.groups_col or ts_panel_group or ""),
                "time_col": str(args.time_col or ""), "join_schemas": join_schemas,
                "join_key": args.join_key, "ts_cfg": ts_cfg, "ts_history_tail": ts_history_tail,
                "run_cfg": {"run_mode": run_mode, "edition": edition, "n_folds": int(args.n_folds)},
                "v6_survival_deploy": surv_deploy, "meta": meta,
            }
            _save_bundle(Path(save_path), bundle)
            print(f"Saved model: {save_path} (full-v6-survival)", flush=True)
        if args.action == "train_and_predict":
            print(f"Predicting {len(X_te)} rows...", flush=True)
            out_df = _format_preds(te_preds, "survival", None, float(args.threshold) if args.threshold is not None else 0.50)
            if y_te_eval is not None and event_te_eval is not None:
                out_df.insert(1, "actual_time", y_te_eval)
                out_df.insert(2, "actual_event", event_te_eval)
                ci = harrell_c_index(y_te_eval, te_preds, event_te_eval)
                print(f"Holdout C-index: {ci:.6f}", flush=True)
            Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
            with atomic_output(args.output_csv) as tmp:
                out_df.to_csv(tmp, index=False)
            print(f"WROTE {len(out_df)} predictions -> {args.output_csv}", flush=True)
            if args.predict_csv:
                _write_query_report(args.output_csv, df_te_raw, out_df, te_preds, target=args.target,
                                    kind="survival", event_col=args.event_col)
            elif surv_rep is not None:
                _write_score_report(args.output_csv, surv_rep, surv_miss)
        elif surv_rep is not None and save_path:
            _write_score_report(save_path, surv_rep, surv_miss)
        print("META:", json.dumps(_json_clean(meta), allow_nan=False), flush=True)
        return 0

    deploy_state: dict[str, Any] | None = {} if (args.action in ("train_only", "train_and_predict") and save_path) else None
    tabpfn_grp = (
        ts_panel_group
        if (ts_panel_group and ts_panel_group in feat_cols)
        else (args.groups_col if (args.groups_col and args.groups_col in feat_cols) else None)
    )
    print(f"Fitting Omni-Neon 6.0.0 ({edition}, {run_mode})...", flush=True)
    oof_preds, te_preds, meta = run_v6_oof_pipeline(
        X_tr, y_tr, X_te, kind, n_cls,
        edition=edition, mode=run_mode, device=args.device, vram_profile=args.vram_profile,
        n_folds=args.n_folds, enable_text_embeddings=(not args.no_text_embeddings),
        weights_dir=wdir, groups=grp_tr, time_order=tm_tr,
        tabpfn_group_col=tabpfn_grp,
        hpo_trials=args.hpo_trials, explain=args.explain,
        progress_cb=lambda m: print(m, flush=True),
        deploy_out=deploy_state,
    )
    meta["auto_structure"] = auto_struct
    meta["auto_ts_lags"] = auto_ts_info
    eval_idx_oof = meta.pop("eval_idx", None)
    print(f"Fitted Omni-Neon 6.0.0 on {meta['plan']['device']}.", flush=True)

    row_expl_te: list[str] = list(meta.pop("row_explanations", None) or [])
    feat_imps_te: list[dict[str, Any]] = list(meta.get("feature_importances") or [])

    eff_thresh = float(args.threshold) if args.threshold is not None else float(meta.get("optimal_threshold", 0.50))
    if kind == "binary" and args.threshold is None and abs(eff_thresh - 0.50) > 1e-4:
        print(f"Auto OOF imbalanced decision threshold: {eff_thresh:.4f} (probabilities unchanged).", flush=True)

    score_rep: dict[str, Any] | None = None
    score_miss: pd.DataFrame | None = None
    try:
        if y_te_eval is not None:
            score_rep, score_miss = _build_score_report(
                kind, y_te_eval, te_preds,
                classes=classes, threshold=eff_thresh,
                eval_source="Holdout Test Set",
                conformal=meta.get("conformal"),
                row_explanations=(row_expl_te if args.explain else None),
            )
        elif oof_preds is not None and len(oof_preds) == len(y_tr):
            score_rep, score_miss = _build_score_report(
                kind, y_tr, oof_preds,
                classes=classes, threshold=eff_thresh,
                eval_source=f"Internal blend selection ({meta['folds']} folds)",
                conformal=meta.get("conformal"),
            )
        elif oof_preds is not None and eval_idx_oof is not None and len(eval_idx_oof) == len(oof_preds) and len(oof_preds) >= 2:
            ev_i = np.asarray(eval_idx_oof, dtype=np.int64)
            score_rep, score_miss = _build_score_report(
                kind, y_tr[ev_i], oof_preds, row_numbers=ev_i + 1,
                classes=classes, threshold=eff_thresh,
                eval_source=f"Internal validation ({meta['folds']} folds)",
                conformal=meta.get("conformal"),
            )
        if score_rep is not None:
            meta["score_summary"] = {k: score_rep[k] for k in ("task", "task_label", "eval_source", "headline", "n_rows", "cards", "metrics") if k in score_rep}
    except Exception as exc:
        print(f"Warning: score report generation skipped: {exc}", flush=True)

    if args.action in ("train_only", "train_and_predict") and save_path:
        plan = make_run_plan(len(X_tr), X_tr.shape[1], device=args.device, vram_profile=args.vram_profile)
        cln, fcols, rmaps, refit = _fit_fast_refit(X_tr, y_tr, kind, n_cls, plan, groups=grp_tr, time_order=tm_tr)
        sample_rows = [
            {c: ("" if pd.isna(r[c]) else str(r[c])) for c in feat_cols}
            for _, r in X_tr.head(5).iterrows()
        ]
        col_stats, text_cols = _build_col_stats(X_tr, feat_cols)
        bundle = {
            "tag": PROVENANCE_TAG, "version": "6.0.0", "task": task, "kind": kind,
            "target": args.target, "columns": feat_cols, "classes": classes, "n_classes": n_cls,
            "text_cols": text_cols, "sample_rows": sample_rows, "col_stats": col_stats,
            "optional_cols": [], "group_col": str(args.groups_col or ts_panel_group or ""), "time_col": str(args.time_col or ""),
            "join_schemas": join_schemas, "join_key": args.join_key,
            "ts_cfg": ts_cfg, "ts_history_tail": ts_history_tail,
            "cleaner": cln, "feature_cols": fcols, "refit_maps": rmaps, "refit_model": refit,
            "run_cfg": {
                "run_mode": run_mode, "edition": edition, "n_folds": int(args.n_folds),
                "enable_text_embeddings": bool(not args.no_text_embeddings),
            },
            "meta": meta,
        }
        if deploy_state:
            bundle["v6_deploy"] = deploy_state
        if len(X_tr) <= 100_000 and run_mode != "fast":
            bundle["X_tr"] = X_tr
            bundle["y_tr"] = y_tr
        _save_bundle(Path(save_path), bundle)
        b_tag = "full-v6" if ("v6_deploy" in bundle or "X_tr" in bundle) else "fast-refit"
        print(f"Saved model: {save_path} ({b_tag})", flush=True)

    if args.action == "train_and_predict":
        print(f"Predicting {len(X_te)} rows...", flush=True)
        out_df = _format_preds(
            te_preds, kind, classes, eff_thresh,
            conformal=meta.get("conformal"),
            row_explanations=row_expl_te if args.explain else None,
        )
        if y_te_eval is not None:
            out_df.insert(1, "actual", [classes[int(v)] for v in y_te_eval] if classes else y_te_eval)
            if kind == "regression":
                te_safe = safe_reg(te_preds)
                print(f"Holdout RMSE: {root_mean_squared_error(y_te_eval, te_safe):.6f}", flush=True)
                try:
                    print(f"Holdout R2: {r2_score(y_te_eval, te_safe):.6f}", flush=True)
                    print(f"Holdout MAE: {mean_absolute_error(y_te_eval, te_safe):.6f}", flush=True)
                except Exception:
                    pass
                if "pred_lo_90" in out_df.columns and "pred_hi_90" in out_df.columns:
                    cov = float(np.mean((y_te_eval >= out_df["pred_lo_90"].to_numpy()) & (y_te_eval <= out_df["pred_hi_90"].to_numpy())))
                    print(f"Holdout 90% Interval Coverage: {cov * 100.0:.2f}%", flush=True)
            else:
                probs_te = safe_probs(te_preds, n_cls)
                pred_cls = (probs_te[:, 1] >= float(eff_thresh)).astype(int) if kind == "binary" else probs_te.argmax(axis=1)
                acc = float(accuracy_score(y_te_eval, pred_cls))
                print(f"Holdout accuracy: {acc * 100.0:.2f}%", flush=True)
                if kind == "binary":
                    if len(np.unique(y_te_eval)) >= 2:
                        print(f"Holdout AUROC: {roc_auc_score(y_te_eval, probs_te[:, 1]):.6f}", flush=True)
                else:
                    print(f"Holdout LogLoss: {log_loss(y_te_eval, np.clip(probs_te, 1e-12, 1.0), labels=list(range(n_cls))):.6f}", flush=True)
                    print(f"Holdout Macro F1: {f1_score(y_te_eval, pred_cls, average='macro', zero_division=0):.6f}", flush=True)
        Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(args.output_csv) as tmp:
            out_df.to_csv(tmp, index=False)
        print(f"WROTE {len(out_df)} predictions -> {args.output_csv}", flush=True)
        if args.explain and feat_imps_te:
            _write_feature_importance_csv(args.output_csv, feat_imps_te)
        if args.predict_csv:
            _write_query_report(args.output_csv, df_te_raw, out_df, te_preds, target=args.target,
                                kind=kind, classes=classes, threshold=eff_thresh, conformal=meta.get("conformal"),
                                explanations=row_expl_te if args.explain else None)
        elif score_rep is not None:
            _write_score_report(args.output_csv, score_rep, score_miss)
    elif score_rep is not None and save_path:
        _write_score_report(save_path, score_rep, score_miss)
    print("META:", json.dumps(_json_clean(meta), allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PermissionError as exc:
        raise SystemExit("File is in use or access is denied. Close it or choose a writable location.") from exc
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None
