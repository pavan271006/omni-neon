"""Offline, nested evaluation. Dataset metadata belongs here, never in the learner."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

_TDIR = Path(__file__).resolve().parent
ROOT = _TDIR if (_TDIR / "omni_v6").is_dir() else (_TDIR.parent if (_TDIR.parent / "omni_v6").is_dir() else _TDIR.parent.parent)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold

from omni_v6 import run_v6_oof_pipeline

SEED = 42
TARGETS = {
    "vote": "Class", "monks-problems-2": "class", "breast-w": "Class",
    "diabetes": "class", "vehicle": "Class", "credit-g": "class",
    "titanic": "survived", "bank-marketing-10pct": "Class", "spambase": "class",
    "compas-two-years": "two_year_recid", "phoneme": "Class",
    "employee_salaries": "current_annual_salary", "california_housing": "MedHouseVal",
    "house_sales": "price", "default_credit": "y", "amazon_employee_access": "target",
    "electricity": "class", "bank-marketing-full": "Class", "adult": "class",
}
REGRESSION = {"house_sales", "california_housing", "employee_salaries"}
EXCLUDE = {
    "titanic": ["boat", "body"],
    "employee_salaries": ["full_name", "2016_gross_pay_received", "2016_overtime_pay"],
}
METRIC = {"binary": "roc_auc", "multiclass": "macro_f1", "regression": "rmse"}


def read_data(path, name):
    data = pd.read_csv(path, low_memory=False)
    target = data.pop(TARGETS[name])
    if target.isna().any():
        raise ValueError(f"{name} has missing targets")
    X = data.drop(columns=EXCLUDE.get(name, []), errors="ignore")
    if name in REGRESSION:
        return X, target.to_numpy(dtype=np.float64), "regression", 0
    labels, y = np.unique(target.astype(str), return_inverse=True)
    n = len(labels)
    if n < 2 or np.min(np.bincount(y)) < 5:
        raise ValueError(f"{name} cannot support five stratified folds")
    return X, y, "binary" if n == 2 else "multiclass", n


def outer_splits(y, kind):
    cv = KFold if kind == "regression" else StratifiedKFold
    return cv(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)


def score(y, pred, kind, scale=1.0):
    if kind == "regression":
        return float(root_mean_squared_error(y, pred) * scale)
    if kind == "binary":
        return float(roc_auc_score(y, pred[:, 1]))
    return float(f1_score(y, np.argmax(pred, axis=1), average="macro", zero_division=0))


def evaluate(X, y, tr, te, kind, n_cls, scale, config, run=run_v6_oof_pipeline):
    # The entire selector, feature engineering, calibration and refit run inside tr.
    start = time.perf_counter()
    _, pred, meta = run(
        X.iloc[tr].reset_index(drop=True), y[tr], X.iloc[te].reset_index(drop=True),
        kind, n_cls, seed=SEED, hpo_trials=0, **config,
    )
    if len(pred) != len(te) or not np.all(np.isfinite(pred)):
        raise ValueError("Incomplete or invalid held-out predictions")
    return {
        "score": score(y[te], pred, kind, scale),
        "log_loss": float(log_loss(y[te], pred, labels=np.arange(n_cls))) if n_cls else None,
        "n_train": len(tr), "n_test": len(te), "seconds": round(time.perf_counter() - start, 2),
        "test_rows": te.tolist(),
        **{k: meta.get(k) for k in ("plan", "folds", "weights", "models_ok", "models_skipped",
                                   "autofe_folds", "refit_tfms", "l2_stack_alpha", "blend_objective")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "benchmark_results")
    parser.add_argument("--datasets", nargs="+", choices=list(TARGETS), default=list(TARGETS))
    parser.add_argument("--mode", choices=["research", "simple", "fast"], default="research")
    parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda")
    parser.add_argument("--vram-profile", choices=["auto", "safe_4300", "high_vram"], default="auto")
    parser.add_argument("--inner-folds", type=int, choices=range(2, 6), default=5)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    config = dict(edition="research" if args.mode == "research" else "commercial",
                  mode="fast" if args.mode == "fast" else "balanced",
                  device=args.device, vram_profile=args.vram_profile,
                  n_folds=args.inner_folds)
    code = hashlib.sha256()
    for path in [Path(__file__), *sorted((ROOT / "omni_v6").glob("*.py"))]:
        code.update(path.read_bytes())
    code.update(json.dumps(config, sort_keys=True).encode())
    for name in args.datasets:
        path = args.data_dir / (name + ".csv")
        X, y, kind, n_cls = read_data(path, name)
        splits = list(outer_splits(y, kind))
        print(f"{name}  rows={len(y)}  features={X.shape[1]}  metric={METRIC[kind]}  "
              f"repeated feature rows={int(X.duplicated().sum())}", flush=True)
        if args.check_only:
            continue
        fingerprint = code.copy()
        fingerprint.update(path.read_bytes())
        dest = args.out / name / fingerprint.hexdigest()[:16]
        dest.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, (tr, te) in enumerate(splits, 1):
            file = dest / f"fold_{i}.json"
            if file.exists():
                result = json.loads(file.read_text(encoding="utf-8"))
                if result["test_rows"] != te.tolist():
                    raise RuntimeError(f"Cached split mismatch in {file}")
            else:
                print(f"Starting {name}  outer fold {i}/5", flush=True)
                result = evaluate(X, y, tr, te, kind, n_cls,
                                  100_000 if name == "california_housing" else 1, config)
                tmp = file.with_suffix(".tmp")
                tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
                tmp.replace(file)
            rows.append(result)
            print(f"  {i}/5  {result['score']:.6f}  {result['seconds']}s", flush=True)
        scores = [r["score"] for r in rows]
        summary = {"dataset": name, "metric": METRIC[kind], "seed": SEED,
                   "config": config, "excluded": EXCLUDE.get(name, []), "n": len(y),
                   "mean": float(np.mean(scores)), "fold_sd": float(np.std(scores, ddof=1)),
                   "scores": scores, "fingerprint": fingerprint.hexdigest()}
        sum_path = dest / "summary.json"
        sum_tmp = sum_path.with_suffix(".tmp")
        sum_tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        sum_tmp.replace(sum_path)
        print(f"{name}  mean={summary['mean']:.6f}  fold SD={summary['fold_sd']:.6f}  {dest}", flush=True)


if __name__ == "__main__":
    main()
