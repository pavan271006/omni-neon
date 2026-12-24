"""Omni-Neon 6.0.0 - Multi-CSV / Excel Auto-Combiner (GUI + CLI).

Add any number of CSV/TSV/XLSX files, automatically detect columns common to all
tables, and merge them either by common join key (1-to-1 / 1-to-many aggregation)
or by stacking rows on common columns. Saves to a single `.csv` or `.xlsx`.

Usage:
  - GUI: python_env\\Scripts\\python.exe -I -B combine_tables.py
  - CLI: python_env\\Scripts\\python.exe -I -B combine_tables.py a.csv b.xlsx c.csv -o combined.csv
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
ROOT = _HERE if (_HERE / "omni_v6").is_dir() else _HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from omni_v6.relational import _aggregate_child_table, _norm_key_series
from omni_v6.table_reader import read_frame
from omni_v6.outputs import atomic_output, protect_inputs

_ID_HINT_RE = re.compile(
    r"(?:^|[_\-\s])(id|key|code|mrn|uuid|ssn|account|patient|customer|user|order|entity)(?:$|[_\-\s])",
    re.IGNORECASE,
)


def _load_any_table(path: Path, *, headerless: bool = False) -> pd.DataFrame:
    notes: list[str] = []
    df = read_frame(
        pd,
        path,
        columns=None,
        notes=notes,
        headerless=headerless,
        sheet=None,
        skip_bad=True,
        max_bad_frac=0.05,
    )
    df.columns = [str(c) for c in df.columns]
    return df


def find_common_columns(frames: list[pd.DataFrame]) -> list[str]:
    """Return deduplicated columns present in ALL loaded tables, preserving first-table order."""
    if not frames:
        return []
    common = set(str(c) for c in frames[0].columns)
    for df in frames[1:]:
        common &= set(str(c) for c in df.columns)
    return list(dict.fromkeys(str(c) for c in frames[0].columns if str(c) in common))


def detect_best_join_key(frames: list[pd.DataFrame], common_cols: list[str]) -> str | None:
    """Rank common columns to find the strongest shared high-uniqueness join key across all tables."""
    if not common_cols or len(frames) < 2:
        return None
    best_col: str | None = None
    best_score = -1.0
    base_sets = {c: set(_norm_key_series(frames[0][c].dropna())) for c in common_cols}
    for c in common_cols:
        s0 = base_sets[c]
        if len(s0) < 3:
            continue
        overlaps: list[float] = []
        uniq_ratios: list[float] = []
        for df in frames:
            vals = _norm_key_series(df[c].dropna())
            uniq_ratios.append(len(set(vals)) / max(1, len(vals)))
            if df is not frames[0]:
                s_i = set(vals)
                overlaps.append(len(s0 & s_i) / max(1, min(len(s0), len(s_i))))
        min_ov = min(overlaps) if overlaps else 0.0
        max_uniq = max(uniq_ratios) if uniq_ratios else 0.0
        # Require real entity-key uniqueness on at least one table and actual key overlap
        if min_ov < 0.05 or max_uniq < 0.80:
            continue
        name_bonus = 2.0 if _ID_HINT_RE.search(c) else 0.0
        score = name_bonus + 3.0 * min_ov + max_uniq
        if score > best_score:
            best_score = score
            best_col = c
    return best_col


def combine_tables(
    paths: list[str | Path],
    *,
    mode: str = "auto",
    join_key: str | None = None,
    headerless: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and combine 2+ CSV/Excel tables cleanly."""
    if len(paths) < 2:
        raise ValueError("Select at least 2 CSV or Excel files to combine.")
    resolved = [Path(p) for p in paths]
    frames = [_load_any_table(p, headerless=headerless) for p in resolved]
    common_cols = find_common_columns(frames)
    if not common_cols:
        raise ValueError("No column names are common to all selected files.")

    chosen_mode = str(mode or "auto").lower()
    explicit_key = join_key.strip() if (join_key and join_key.strip()) else None
    if explicit_key and explicit_key not in common_cols:
        raise ValueError(f"Join key '{explicit_key}' is not present in all selected files. Common: {common_cols}")

    key = explicit_key
    if chosen_mode == "auto":
        all_cols = set().union(*(set(str(c) for c in df.columns) for df in frames))
        schema_jaccard = len(common_cols) / max(1, len(all_cols))
        has_extra_cols = any(len(set(str(c) for c in df.columns) - set(common_cols)) > 0 for df in frames)
        if key is None:
            key = detect_best_join_key(frames, common_cols)
        if key is None or (explicit_key is None and schema_jaccard >= 0.85 and not has_extra_cols):
            chosen_mode = "stack"
        else:
            chosen_mode = "join"
    elif chosen_mode == "join" and key is None:
        key = detect_best_join_key(frames, common_cols) or common_cols[0]

    if chosen_mode == "stack":
        stacked = pd.concat([df[common_cols].copy() for df in frames], axis=0, ignore_index=True)
        return stacked, {
            "mode": "stack",
            "files": [p.name for p in resolved],
            "common_cols": common_cols,
            "join_key": None,
            "rows": int(len(stacked)),
            "cols": int(stacked.shape[1]),
        }

    # Join mode: pick the table with the highest key uniqueness (tie-break by row count) as base
    def _base_rank(df_i: pd.DataFrame) -> tuple[int, float, int]:
        vals = _norm_key_series(df_i[key].dropna())
        if len(vals) == 0:
            return (0, 0.0, 0)
        return (1, float(vals.nunique() / len(vals)), int(len(vals)))

    base_idx = max(range(len(frames)), key=lambda i: _base_rank(frames[i]))
    merged = frames[base_idx].copy()
    orig_dtype = merged[key].dtype
    used_prefixes: set[str] = set()
    for i, df in enumerate(frames):
        if i == base_idx:
            continue
        vals = _norm_key_series(df[key].dropna())
        is_1to1 = len(vals) > 0 and vals.nunique() == len(vals)
        base_pre = "".join(ch if ch.isalnum() else "_" for ch in resolved[i].stem).strip("_")[:20] or f"t{i}"
        prefix = base_pre if base_pre not in used_prefixes else f"{base_pre}_{i}"
        used_prefixes.add(prefix)
        if is_1to1:
            right = df.loc[df[key].notna()].copy()
            rename_map = {c: f"{prefix}__{c}" for c in right.columns if c != key and c in merged.columns}
            right = right.rename(columns=rename_map)
            merged["__omni_ckey"] = _norm_key_series(merged[key], na_token="__OMNI_LEFT_NA__")
            right["__omni_ckey"] = _norm_key_series(right[key], na_token="__OMNI_RIGHT_NA__")
            right = right.drop(columns=[key])
            merged = merged.merge(right, on="__omni_ckey", how="left").drop(columns=["__omni_ckey"])
        else:
            agg_df, _ = _aggregate_child_table(df, key, prefix)
            merged["__omni_ckey"] = _norm_key_series(merged[key], na_token="__OMNI_LEFT_NA__")
            agg_df = agg_df.rename(columns={key: "__omni_ckey"})
            merged = merged.merge(agg_df, on="__omni_ckey", how="left").drop(columns=["__omni_ckey"])
            cnt_col = f"{prefix}__row_cnt"
            if cnt_col in merged.columns:
                merged[cnt_col] = merged[cnt_col].fillna(0.0).astype(np.float32)
    try:
        merged[key] = merged[key].astype(orig_dtype)
    except Exception:
        pass
    return merged, {
        "mode": "join",
        "files": [p.name for p in resolved],
        "common_cols": common_cols,
        "join_key": key,
        "rows": int(len(merged)),
        "cols": int(merged.shape[1]),
    }


def _save_output(df: pd.DataFrame, out_path: Path, sources=()) -> None:
    protect_inputs(sources, [out_path])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suf = out_path.suffix.lower()
    if suf == ".xls":
        raise ValueError("Legacy .xls output is not supported; save as .xlsx or .csv.")
    with atomic_output(out_path) as tmp:
        if suf == ".xlsx":
            df.to_excel(tmp, index=False)
        else:
            df.to_csv(tmp, index=False)


def _launch_gui() -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    win = tk.Tk()
    win.title("Omni-Neon 6.0.0 — Combine Multiple CSV / Excel Files")
    win.geometry("680x440")
    win.configure(bg="#111320")

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("TLabel", background="#111320", foreground="#e6e8f2", font=("Segoe UI", 10))
    style.configure("Hdr.TLabel", background="#111320", foreground="#ffffff", font=("Segoe UI", 13, "bold"))
    style.configure("TButton", font=("Segoe UI", 10), padding=6)
    style.configure("TRadiobutton", background="#111320", foreground="#e6e8f2", font=("Segoe UI", 10))

    paths: list[str] = []

    frm = tk.Frame(win, bg="#111320", padx=18, pady=14)
    frm.pack(fill="both", expand=True)

    ttk.Label(frm, text="Combine Multiple CSV / Excel Files", style="Hdr.TLabel").pack(anchor="w")
    ttk.Label(
        frm,
        text="Add any number of files. Omni finds the common column(s) across all files and combines them.",
    ).pack(anchor="w", pady=(2, 10))

    lst = tk.Listbox(frm, selectmode=tk.EXTENDED, height=9, bg="#1b1f33", fg="#e6e8f2", font=("Consolas", 9), relief="flat", highlightthickness=1, highlightbackground="#363c5e")
    lst.pack(fill="both", expand=True)

    status_var = tk.StringVar(value="No files added yet.")
    mode_var = tk.StringVar(value="auto")
    key_var = tk.StringVar(value="")
    key_cb = ttk.Combobox(frm, textvariable=key_var, state="readonly", width=32)

    def _refresh_common() -> None:
        if len(paths) < 2:
            key_cb["values"] = []
            key_var.set("")
            status_var.set(f"{len(paths)} file added. Add at least 2 files." if paths else "No files added yet.")
            return
        try:
            dfs = [_load_any_table(Path(p)) for p in paths]
            common = find_common_columns(dfs)
            if not common:
                key_cb["values"] = []
                key_var.set("")
                status_var.set("No common column found across all selected files.")
                return
            best_k = detect_best_join_key(dfs, common)
            key_cb["values"] = common
            if best_k:
                key_var.set(best_k)
            elif common:
                key_var.set(common[0])
            status_var.set(f"{len(paths)} files | Common columns ({len(common)}): {', '.join(common[:6])}{'...' if len(common) > 6 else ''}")
        except Exception as exc:
            status_var.set(f"Error reading files: {exc}")

    def _add_files() -> None:
        chosen = filedialog.askopenfilenames(
            title="Select CSV, Excel, or Parquet files",
            filetypes=[("Tabular files", "*.csv *.tsv *.txt *.dat *.xlsx *.xlsm *.xls *.parquet *.pq"), ("All files", "*.*")],
        )
        for p in chosen:
            if p not in paths:
                paths.append(p)
                lst.insert(tk.END, p)
        _refresh_common()

    def _remove_sel() -> None:
        for idx in reversed(lst.curselection()):
            lst.delete(idx)
            paths.pop(idx)
        _refresh_common()

    def _clear_all() -> None:
        lst.delete(0, tk.END)
        paths.clear()
        _refresh_common()

    def _combine_and_save() -> None:
        if len(paths) < 2:
            messagebox.showwarning("Need more files", "Add at least 2 CSV or Excel files first.")
            return
        out_str = filedialog.asksaveasfilename(
            title="Save combined table",
            defaultextension=".csv",
            filetypes=[("CSV file", "*.csv"), ("Excel workbook", "*.xlsx")],
        )
        if not out_str:
            return
        try:
            sel_mode = mode_var.get()
            sel_key = None if sel_mode == "auto" else (key_var.get() or None)
            df_out, info = combine_tables(paths, mode=sel_mode, join_key=sel_key)
            _save_output(df_out, Path(out_str), paths)
            msg = (
                f"Saved {info['rows']:,} rows x {info['cols']} columns to:\n{out_str}\n\n"
                f"Mode: {info['mode']}"
                + (f" (key: {info['join_key']})" if info["join_key"] else f" (common cols: {len(info['common_cols'])})")
            )
            status_var.set(f"Saved {info['rows']:,} rows x {info['cols']} cols ({info['mode']}).")
            messagebox.showinfo("Combined & Saved", msg)
        except Exception as exc:
            messagebox.showerror("Combine Failed", str(exc))

    btn_row = tk.Frame(frm, bg="#111320", pady=8)
    btn_row.pack(fill="x")
    ttk.Button(btn_row, text="+ Add CSV / Excel", command=_add_files).pack(side="left", padx=(0, 6))
    ttk.Button(btn_row, text="Remove Selected", command=_remove_sel).pack(side="left", padx=(0, 6))
    ttk.Button(btn_row, text="Clear", command=_clear_all).pack(side="left")

    opt_row = tk.Frame(frm, bg="#111320", pady=6)
    opt_row.pack(fill="x")
    ttk.Label(opt_row, text="Mode:").pack(side="left", padx=(0, 6))
    for val, lbl in (("auto", "Auto"), ("join", "Join on common key"), ("stack", "Stack common cols")):
        ttk.Radiobutton(opt_row, text=lbl, value=val, variable=mode_var).pack(side="left", padx=(0, 10))

    key_row = tk.Frame(frm, bg="#111320", pady=4)
    key_row.pack(fill="x")
    ttk.Label(key_row, text="Common key column:").pack(side="left", padx=(0, 8))
    key_cb.pack(side="left")

    ttk.Label(frm, textvariable=status_var).pack(anchor="w", pady=(6, 8))
    ttk.Button(frm, text="Combine & Save", command=_combine_and_save).pack(anchor="e")

    win.mainloop()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Omni-Neon 6.0.0 Multi-CSV/Excel Auto-Combiner")
    p.add_argument("files", nargs="*", help="Input CSV/TSV/XLSX files to combine (omit to launch GUI).")
    p.add_argument("-o", "--output", help="Output path (.csv or .xlsx).")
    p.add_argument("--mode", choices=["auto", "join", "stack"], default="auto")
    p.add_argument("--key", default=None, help="Common join key column (auto-detected if omitted).")
    p.add_argument("--no-header", action="store_true", help="Treat the first row of every input file as data.")
    args = p.parse_args(argv)

    if not args.files:
        return _launch_gui()
    if not args.output:
        raise SystemExit("--output (-o) is required in CLI mode.")
    df_out, info = combine_tables(args.files, mode=args.mode, join_key=args.key, headerless=bool(args.no_header))
    out_p = Path(args.output)
    _save_output(df_out, out_p, args.files)
    print(f"COMBINED {len(info['files'])} files ({info['mode']}, key={info['join_key']}) -> {info['rows']} rows x {info['cols']} cols -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
