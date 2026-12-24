"""Regression checks for the portable build, including its on-disk readers."""
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from omni_v6.integrity import make_single_val_split, make_cv_splits, SplitError
from omni_v6.models import _make_internal_es_split
from omni_v6.table_reader import read_frame
from run_omni import _align_inputs, _holdout_split
from app.combine_tables import combine_tables


class Boundaries(unittest.TestCase):
    def setUp(self):
        self.g = np.repeat(np.arange(20), 2)
        self.t = np.column_stack([np.arange(20), np.arange(20) + 10]).ravel()
        self.y = np.arange(40)

    def check_boundary(self, train, test):
        self.assertTrue(set(self.g[train]).isdisjoint(self.g[test]))
        self.assertLess(self.t[train].max(), self.t[test].min())

    def test_overlapping_groups(self):
        a, b = make_single_val_split(40, self.y, "regression", 0, groups=self.g, time_order=self.t)
        self.check_boundary(a, b)
        self.assertEqual(len(b), 8)
        self.assertEqual(len(a), 24)

    def test_expanding_groups(self):
        for folds in (1, 4, 12):
            splits, label = make_cv_splits(40, self.y, "regression", 0, folds, groups=self.g, time_order=self.t)
            self.assertTrue(label.startswith("group_time"))
            self.assertEqual(len(splits), folds)
            for a, b in splits:
                self.check_boundary(a, b)

    def test_common_end_date_no_silent_fallback(self):
        for k in (1, 4):
            with self.assertRaises(SplitError):
                make_cv_splits(40, self.y, "regression", 0, k, groups=self.g, time_order=np.tile([0, 1], 20))

    def test_rare_class_first_seen_in_future(self):
        for k in (1, 4):
            with self.assertRaises(SplitError):
                make_cv_splits(40, np.r_[np.zeros(39), 1], "binary", 2, k, time_order=self.y)

    def test_auto_with_group_and_time(self):
        df = pd.DataFrame({"entity": self.g, "date": self.t})
        a, b = _holdout_split(df, df, self.y, "regression", 0, req_split="auto",
                              groups_col="entity", time_col="date", test_size=0.2)
        self.check_boundary(a, b)

    def test_one_group_and_bad_shape(self):
        for group in (np.zeros(40), self.g[:-1]):
            with self.assertRaises(SplitError):
                make_cv_splits(40, self.y, "regression", 0, 3, groups=group)

    def test_rare_group_disjoint(self):
        y = np.r_[1, np.zeros(39)].astype(int)
        folds, _ = make_cv_splits(40, y, "binary", 2, 4, groups=self.g)
        for a, b in folds:
            self.assertTrue(set(self.g[a]).isdisjoint(self.g[b]))
            self.assertIn(0, a)

    def test_tiny_stratification(self):
        for seed in range(25):
            y = np.array([0, 0, 1, 2])
            train, test = make_single_val_split(4, y, "multiclass", 3, seed=seed)
            self.assertEqual(set(y[train]), {0, 1, 2})
            self.assertEqual(y[test].tolist(), [0])

    def test_missing_dates(self):
        t = np.arange(200, dtype=float)
        t[[7, 85]] = -np.inf
        y = np.arange(200) % 2
        with self.assertRaises(SplitError):
            make_single_val_split(200, y, "binary", 2, time_order=t)
        a, b = _make_internal_es_split(y, "binary", 2, time_order=t)
        self.assertTrue(np.isfinite(t[np.r_[a, b]]).all())
        self.assertLess(t[a].max(), t[b].min())

    def test_jumbled_tied_dates(self):
        rng = np.random.default_rng(77)
        t = rng.permutation(np.repeat(np.arange(12), 9))
        splits, _ = make_cv_splits(len(t), t, "regression", 0, 5, time_order=t)
        for a, b in splits:
            self.assertLess(t[a].max(), t[b].min())

    def test_random_group_windows(self):
        rng = np.random.default_rng(6)
        for _ in range(40):
            g = rng.integers(0, 30, 250)
            t = rng.integers(0, 400, 250)
            y = rng.integers(0, 3, 250)
            splits, _ = make_cv_splits(len(t), y, "multiclass", 3, 5, groups=g, time_order=t)
            for a, b in splits:
                self.assertTrue(set(g[a]).isdisjoint(g[b]))
                self.assertLess(t[a].max(), t[b].min())
                self.assertEqual(set(y[a]), {0, 1, 2})


class Portable(unittest.TestCase):
    def test_partial_input_alignment(self):
        df = _align_inputs(pd.DataFrame({"b": [1], "a": [2]}), ["a", "missing", "b"])
        self.assertEqual(df.columns.tolist(), ["a", "missing", "b"])
        self.assertTrue(df["missing"].isna().all())
        self.assertEqual(df.a[0], 2)

    def test_unrelated_table_rejected(self):
        with self.assertRaisesRegex(SystemExit, "header"):
            _align_inputs(pd.DataFrame({"unrelated": [123]}), ["a", "b"])

    def test_readers(self):
        with tempfile.TemporaryDirectory() as tmp:
            df = pd.DataFrame({"Item": ["Tea, green", "Tea", "Café"], "Qty": [1, 2, 3]})
            for suffix in ("csv", "tsv", "xlsx", "parquet", "csv.gz"):
                with self.subTest(format=suffix):
                    path = Path(tmp) / ("Sales sheet." + suffix)
                    if suffix == "parquet":
                        df.to_parquet(path, index=False)
                    elif suffix == "xlsx":
                        df.to_excel(path, index=False)
                    else:
                        df.to_csv(path, sep="\t" if suffix == "tsv" else ",", index=False)
                    got = read_frame(pd, path)
                    self.assertEqual(list(got.Item), list(df.Item))
                    self.assertEqual(got.Qty.astype(int).tolist(), [1, 2, 3])

    def test_headerless(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Two columns.csv"
            path.write_text("tea,9\ncoffee,2\n", encoding="utf-8")
            df = read_frame(pd, path, headerless=True)
            self.assertEqual(df.shape, (2, 2))
            self.assertEqual(df.iloc[0, 0], "tea")

    def test_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.csv", Path(tmp) / "b.csv"
            a.write_text("id,name\n1,tea\n2,coffee\n", encoding="utf-8")
            b.write_text("id,price\n2,8\n1,5\n", encoding="utf-8")
            joined, _ = combine_tables([a, b], join_key="id")
            self.assertEqual(len(joined), 2)
            self.assertEqual(int(joined.loc[joined.name == "tea", "price"].iloc[0]), 5)
            b.write_text("unrelated,price\n2,8\n1,5\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                combine_tables([a, b])

    def test_mixed_event_markers(self):
        from run_omni import _parse_binary_event
        series = pd.Series(["1", "no", "yes", 0, "Censored", "event", 3, None])
        y = _parse_binary_event(series)
        self.assertEqual(y[:6].tolist(), [1, 0, 1, 0, 0, 1])
        self.assertTrue(np.isnan(y[6:]).all())

    def test_failed_write_preserves_previous_result(self):
        from omni_v6.outputs import atomic_output
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "results.csv"
            dest.write_bytes(b"original")
            with self.assertRaises(OSError):
                with atomic_output(dest) as temp:
                    temp.write_bytes(b"incomplete")
                    raise OSError("interrupted")
            self.assertEqual(dest.read_bytes(), b"original")
            self.assertEqual(list(Path(tmp).iterdir()), [dest])
            with atomic_output(dest) as temp:
                temp.write_bytes(b"new")
            self.assertEqual(dest.read_bytes(), b"new")

    def test_protect_source_tables(self):
        from app.combine_tables import _save_output
        from omni_v6.outputs import protect_inputs
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "source.csv"
            dest.write_bytes(b"original")
            with self.assertRaises(ValueError):
                _save_output(pd.DataFrame({"x": [1]}), dest, [str(dest)])
            with self.assertRaises(ValueError):
                protect_inputs([], [dest, str(dest)])
            self.assertEqual(dest.read_bytes(), b"original")

    def test_preserve_partial_query_rows(self):
        from run_omni import _query_report
        data = pd.DataFrame({"outcome": [None, 1, None, 0, 0, 1, 3]})
        pred = np.array([[.15, .85], [.9, .1], [.05, .95], [.2, .8], [.85, .15], [.2, .8], [.5, .5]])
        report, missed = _query_report(data, data, pred, target="outcome", kind="binary",
                                       classes=["0", "1"], explanations=list("abcdefg"))
        self.assertEqual(report["n_rows"], 4)
        self.assertEqual(report["unscored_rows"], 3)
        self.assertEqual(set(missed.Row), {"2", "4"})
        self.assertEqual({r[0] for r in report["missed_rows"]}, {"2", "4"})
        self.assertEqual(set(missed["Top Drivers"]), {"b", "d"})

    def test_unlabelled_query_no_accuracy(self):
        from run_omni import _query_report
        pred = np.array([[.1, .9], [.9, .1]])
        report, missed = _query_report(pd.DataFrame({"X": [1, 3]}), pd.DataFrame({"prediction": [1, 0]}),
                                       pred, target="outcome", kind="binary", classes=["0", "1"])
        self.assertIsNone(missed)
        self.assertEqual(report["n_rows"], 2)
        self.assertEqual(report["unscored_rows"], 2)
        self.assertNotIn("Accuracy", str(report["cards"]))

    def test_unknown_outcomes_not_counted(self):
        from run_omni import _query_report
        data = pd.DataFrame({"outcome": ["a", "b", "c", "d", None]})
        pred = np.array([[.8, .1, .1], [.8, .1, .1], [.3, .1, .6], [.1, .4, .5], [.2, .5, .3]])
        report, missed = _query_report(data, data, pred, target="outcome", kind="multiclass",
                                       classes=["a", "b", "c"])
        self.assertEqual(report["n_rows"], 3)
        self.assertEqual(missed.Row.tolist(), ["2"])

    def test_regression_query_subset(self):
        from run_omni import _query_report
        data = pd.DataFrame({"outcome": [np.nan, 3, 4, 5, np.nan, 6]})
        report, missed = _query_report(data, data, np.array([0, 3, 4, 5, 1, 383.]), target="outcome", kind="regression")
        self.assertEqual(report["n_rows"], 4)
        self.assertIn("6", missed.Row.to_list())
        self.assertNotIn("1", missed.Row.to_list())

    def test_survival_query_subset(self):
        from run_omni import _query_report
        data = pd.DataFrame({"time": [4, 3, 1, 2, np.nan, 6], "event": [None, "yes", 1, 0, 1, "no"]})
        report, _ = _query_report(data, data, np.array([0., 1, 2, 3, 4, 5]), target="time", kind="survival", event_col="event")
        self.assertEqual(report["n_rows"], 4)
        self.assertEqual(report["unscored_rows"], 2)

    def test_guard_invalid_settings(self):
        from run_omni import main
        for args in (["--threshold", "nan"], ["--threshold", "1.4"], ["--n-folds", "0"]):
            with self.assertRaisesRegex(SystemExit, "threshold|validation split"):
                main(args)



    def test_templates(self):
        import pyparsing
        from huggingface_hub.repocard import TEMPLATE_MODELCARD_PATH, TEMPLATE_DATASETCARD_PATH
        from skrub._reporting import _html
        for path in (TEMPLATE_MODELCARD_PATH, TEMPLATE_DATASETCARD_PATH):
            self.assertTrue(path.is_file())
        buf = io.StringIO()
        pyparsing.show_best_practices(file=buf)
        self.assertGreater(len(buf.getvalue()), 5000)
        self.assertTrue((Path(_html.__file__).parent / "_data/templates/report.txt").is_file())


if __name__ == "__main__":
    unittest.main()

