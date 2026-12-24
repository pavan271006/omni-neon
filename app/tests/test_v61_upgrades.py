"""Test-first verification harness for V6.1 zero-MB upgrades:
  1. GEAR 2-stage TFM->LightGBM distillation for --fast-serve (strictly holdout-gated, B=1==B=N parity).
  2. Native TabPFN-3.5 group_col passthrough (NaN-safe, lease-key-safe, non-transductive parity).
  3. Enriched relational child-table aggregations (sum/median/quantiles/recency/cat-last/mode + legacy compat).
"""
from __future__ import annotations

import inspect
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_TDIR = Path(__file__).resolve().parent
_ROOT = _TDIR.parent if (_TDIR.parent / "omni_v6").is_dir() else _TDIR.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from omni_v6 import estimator as e, models as m, relational as rel
from omni_v6.hardware import HardwareSpec, make_run_plan


class GearDistillationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = make_run_plan(
            400, 6, device="cpu",
            spec=HardwareSpec(False, "cpu", 0, 0, 8192, 4096, 3, False),
        )

    def test_synthetic_query_generator_preserves_schema_flags_and_nans(self):
        from omni_v6.distill import generate_gear_synthetic_queries

        rng = np.random.default_rng(11)
        n = 180
        x1 = rng.normal(size=n)
        x2 = 0.7 * x1 + rng.normal(scale=0.5, size=n)
        x2[rng.random(n) < 0.12] = np.nan
        df = pd.DataFrame({
            "x1": x1.astype(np.float32),
            "x2": x2.astype(np.float32),
            "x2__isna": np.isnan(x2).astype(np.float32),
            "cat": pd.Categorical(rng.choice(["alpha", "beta", "gamma"], size=n)),
        })
        synth = generate_gear_synthetic_queries(df, n_synth=400, seed=42)
        self.assertEqual(list(synth.columns), list(df.columns))
        self.assertEqual(len(synth), 400)
        # Binary indicator flags must stay strictly in {0, 1}
        flag_vals = set(np.unique(synth["x2__isna"].dropna().to_numpy()))
        self.assertTrue(flag_vals.issubset({0.0, 1.0}))
        # Categories must stay within original support
        self.assertTrue(set(synth["cat"].astype(str).unique()).issubset({"alpha", "beta", "gamma"}))
        # Numeric correlation roughly preserved
        ok = np.isfinite(synth["x1"].to_numpy()) & np.isfinite(synth["x2"].to_numpy())
        corr = float(np.corrcoef(synth["x1"].to_numpy()[ok], synth["x2"].to_numpy()[ok])[0, 1])
        self.assertGreater(corr, 0.35)

    def test_gear_distill_gate_accepts_strong_teacher_and_rejects_noise_teacher(self):
        from omni_v6.distill import fit_gear_distilled_student, predict_gear_student

        rng = np.random.default_rng(99)
        n = 260
        X = pd.DataFrame({
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
            "x4": rng.normal(size=n),
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], size=n)),
        })
        # Smooth oblique boundary where few-sample trees struggle vs smooth teacher
        z_true = 1.6 * X["x1"].to_numpy() - 1.4 * X["x2"].to_numpy() + 1.1 * X["x3"].to_numpy() * X["x4"].to_numpy()
        p_true = 1.0 / (1.0 + np.exp(-z_true))
        y = (rng.random(n) < p_true).astype(np.int64)

        def oracle_teacher(_Xf, _yf, Xq):
            zq = 1.6 * Xq["x1"].to_numpy() - 1.4 * Xq["x2"].to_numpy() + 1.1 * Xq["x3"].to_numpy() * Xq["x4"].to_numpy()
            pq = 1.0 / (1.0 + np.exp(-zq))
            return np.column_stack([1.0 - pq, pq])

        def noise_teacher(_Xf, _yf, Xq):
            pq = np.full(len(Xq), 0.5, dtype=np.float64)
            return np.column_stack([1.0 - pq, pq])

        art_ok, info_ok = fit_gear_distilled_student(
            X, y, X, oracle_teacher, "binary", 2, self.plan,
            n_synth_gate=1200, n_synth_final=1800, min_rel_gain=0.005, seed=42,
        )
        self.assertIsNotNone(art_ok)
        self.assertTrue(info_ok["active"])
        self.assertGreater(info_ok["gain_pct"], 0.5)

        # Single-row parity (B=1 == B=N)
        X_test = X.iloc[:12].reset_index(drop=True)
        p_batch = predict_gear_student(art_ok, X_test, "binary", 2)
        p_single = np.vstack([predict_gear_student(art_ok, X_test.iloc[[i]], "binary", 2) for i in range(len(X_test))])
        np.testing.assert_allclose(p_batch, p_single, atol=1e-7)
        np.testing.assert_allclose(p_batch.sum(axis=1), 1.0, atol=1e-6)
        # Resilient to raw object strings, unseen categories, missing cols, and NaNs
        X_weird = pd.DataFrame({"x1": [np.nan, 1e6], "cat": ["UNSEEN_CAT", None], "extra": [1, 2]})
        p_weird = predict_gear_student(art_ok, X_weird, "binary", 2)
        self.assertEqual(p_weird.shape, (2, 2))
        self.assertTrue(np.isfinite(p_weird).all())
        np.testing.assert_allclose(p_weird.sum(axis=1), 1.0, atol=1e-6)

        # Constant & random noise teachers must both be cleanly rejected by the gate
        art_bad, info_bad = fit_gear_distilled_student(
            X, y, X, noise_teacher, "binary", 2, self.plan,
            n_synth_gate=800, n_synth_final=1000, min_rel_gain=0.005, seed=42,
        )
        self.assertIsNone(art_bad)
        self.assertFalse(info_bad["active"])

        def random_noise_teacher(_Xf, _yf, Xq):
            pq = np.random.default_rng(123).uniform(0.15, 0.85, size=len(Xq))
            return np.column_stack([1.0 - pq, pq])

        art_rnd, info_rnd = fit_gear_distilled_student(
            X, y, X, random_noise_teacher, "binary", 2, self.plan,
            n_synth_gate=800, n_synth_final=1000, min_rel_gain=0.005, seed=42,
        )
        self.assertIsNone(art_rnd)
        self.assertFalse(info_rnd["active"])

    def test_gear_distill_multiclass_and_regression_with_trend_and_fast_serve(self):
        from omni_v6.distill import fit_gear_distilled_student, predict_gear_student

        rng = np.random.default_rng(7)
        n = 240
        X = pd.DataFrame({
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.normal(size=n),
        })
        # Multiclass 3-class
        logits = np.column_stack([
            1.5 * X["a"] - 0.8 * X["b"],
            -1.2 * X["a"] + 1.4 * X["c"],
            0.9 * X["b"] - 1.1 * X["c"],
        ])
        e_l = np.exp(logits - logits.max(axis=1, keepdims=True))
        P = e_l / e_l.sum(axis=1, keepdims=True)
        y_mc = np.array([rng.choice(3, p=P[i]) for i in range(n)], dtype=np.int64)

        def mc_teacher(_Xf, _yf, Xq):
            lq = np.column_stack([
                1.5 * Xq["a"] - 0.8 * Xq["b"],
                -1.2 * Xq["a"] + 1.4 * Xq["c"],
                0.9 * Xq["b"] - 1.1 * Xq["c"],
            ])
            el = np.exp(lq - lq.max(axis=1, keepdims=True))
            return el / el.sum(axis=1, keepdims=True)

        art_mc, info_mc = fit_gear_distilled_student(
            X, y_mc, X, mc_teacher, "multiclass", 3, self.plan,
            n_synth_gate=1200, n_synth_final=1500, min_rel_gain=0.005, seed=42,
        )
        self.assertIsNotNone(art_mc)
        self.assertTrue(info_mc["active"])
        pm = predict_gear_student(art_mc, X.iloc[:10], "multiclass", 3)
        self.assertEqual(pm.shape, (10, 3))
        np.testing.assert_allclose(pm.sum(axis=1), 1.0, atol=1e-6)

        # Verify predict_v6_deployed(fast_serve=True) uses distilled_fast_student + restores trend/shift
        y_reg = 1e6 + 20.0 * X["a"].to_numpy() + 3.0 * np.sin(X["b"].to_numpy()) + rng.normal(scale=0.1, size=n)

        def reg_teacher(_Xf, _yf, Xq):
            return 3.0 * np.sin(Xq["b"].to_numpy())

        art_reg, _ = fit_gear_distilled_student(
            X, (y_reg - (1e6 + 20.0 * X["a"].to_numpy())), X, reg_teacher, "regression", 0, self.plan,
            n_synth_gate=800, n_synth_final=1200, min_rel_gain=-1.0, seed=42,
        )
        self.assertIsNotNone(art_reg)
        from omni_v6.features import UniversalSchemaCleaner, build_gm_features

        cln = UniversalSchemaCleaner()
        Xc = cln.fit_transform(X)
        gm_state = {}
        build_gm_features(Xc, y_reg, Xc.iloc[:1], Xc.iloc[:1], "regression", 0, gm_state_out=gm_state)
        _, _, t_state = e._fit_trend_detrend(X, X.iloc[:5], y_reg - 1e6, 42, lambda _s: None)
        deploy = {
            "version": "6.0.0",
            "edition": "commercial",
            "kind": "regression",
            "n_classes": 0,
            "active_models": ["kumo_medium"],
            "weights": {"kumo_medium": 1.0},
            "temps": {"kumo_medium": 1.0},
            "use_shift": True,
            "y_shift": 1e6,
            "trend_state": t_state,
            "trend_before_blend": True,
            "serialized_prep": {"cleaner": cln, "text_state": None, "autofe_state": None},
            "serialized_gm": gm_state,
            "serialized_models": {},
            "distilled_fast_student": art_reg,
            "seed": 42,
        }
        q = X.iloc[:8].reset_index(drop=True)
        preds, meta_p = e.predict_v6_deployed(None, None, q, deploy, device="cpu", fast_serve=True)
        self.assertTrue(meta_p.get("distilled_fast_served"))
        self.assertTrue(meta_p.get("zero_refit_served"))
        self.assertLess(float(np.mean(np.abs(preds - y_reg[:8]))), 3.0)
        # B=1 == B=N parity through full predict_v6_deployed
        p1 = np.array([e.predict_v6_deployed(None, None, q.iloc[[i]], deploy, device="cpu", fast_serve=True)[0][0] for i in range(4)])
        np.testing.assert_allclose(preds[:4], p1, atol=1e-6)


class TabPFNGroupColTests(unittest.TestCase):
    def test_fit_predict_tabpfn35_accepts_and_sanitizes_group_col(self):
        self.assertIn("group_col", inspect.signature(m.fit_predict_tabpfn35).parameters)
        self.assertIn("tabpfn_group_col", inspect.signature(e.run_v6_oof_pipeline).parameters)

        captured: list[dict] = []

        class FakeTabPFN:
            def __init__(self, **kw):
                captured.append(dict(kw))
                self.group_col = kw.get("group_col")
                self.random_state = kw.get("random_state")

            def fit(self, X, y):
                if self.group_col is not None:
                    if not isinstance(X, pd.DataFrame) or self.group_col not in X.columns:
                        raise AssertionError("group_col missing from fit DataFrame")
                    if X[self.group_col].isna().any():
                        raise ValueError("NaNs not allowed in group_col")
                return self

            def predict_proba(self, X):
                if self.group_col is not None and X[self.group_col].isna().any():
                    raise ValueError("NaNs not allowed in predict group_col")
                return np.column_stack([np.full(len(X), 0.3), np.full(len(X), 0.7)])

        plan = make_run_plan(
            120, 4, device="cpu",
            spec=HardwareSpec(False, "cpu", 0, 0, 8192, 4096, 2, False),
        )
        X = pd.DataFrame({
            "x1": np.linspace(0, 1, 60),
            "entity": [None if i == 0 else f"e{i % 10}" for i in range(60)],
        })
        y = (np.arange(60) % 2).astype(np.int64)
        fake_ckpt = Path("fake_tabpfn.safetensors")

        with patch("tabpfn.TabPFNClassifier", side_effect=FakeTabPFN):
            m.release_tfm_lease()
            pv, pt = m.fit_predict_tabpfn35(
                X.iloc[:40], y[:40], X.iloc[40:50], X.iloc[50:],
                "binary", 2, plan, fake_ckpt, group_col="entity", seed=42,
            )
            m.release_tfm_lease()
        self.assertEqual(pv.shape, (10, 2))
        self.assertEqual(pt.shape, (10, 2))
        self.assertTrue(any(c.get("group_col") == "entity" for c in captured))
        # Must NOT enable transductive presets="grouped" (protects B=1 == B=N parity)
        self.assertTrue(all(c.get("presets") != "grouped" for c in captured))


class RelationalEnrichmentTests(unittest.TestCase):
    def test_enriched_child_aggregations_and_legacy_schema_compat(self):
        base = pd.DataFrame({"uid": ["u1", "u2", "u3"], "age": [30.0, 45.0, 60.0]})
        child = pd.DataFrame({
            "uid": ["u1", "u1", "u1", "u2", "u2"],
            "t": [1, 3, 7, 2, 10],
            "amt": [10.0, 20.0, 50.0, 5.0, 15.0],
            "code": ["A", "A", "B", "C", "C"],
        })
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "events.csv"
            child.to_csv(cp, index=False)
            merged, schemas = rel.join_relational_tables(base, [{"path": str(cp), "key": "uid", "time_col": "t"}])
            cols = set(merged.columns)
            for expect in (
                "events__amt_sum",
                "events__amt_median",
                "events__amt_q25",
                "events__amt_q75",
                "events__amt_last_minus_mean",
                "events__time_span",
                "events__event_rate",
                "events__code_last",
                "events__code_mode",
            ):
                self.assertIn(expect, cols, f"Missing enriched relational feature {expect}")
            # Exact sum & last_minus_mean values for u1 (10, 20, 50 -> sum=80, mean=80/3, last=50)
            self.assertAlmostEqual(float(merged.loc[0, "events__amt_sum"]), 80.0, places=4)
            self.assertAlmostEqual(float(merged.loc[0, "events__amt_last_minus_mean"]), 50.0 - 80.0 / 3.0, places=4)
            self.assertEqual(str(merged.loc[0, "events__code_last"]), "B")
            self.assertEqual(str(merged.loc[0, "events__code_mode"]), "A")

            # B=1 == B=N parity on time_span & event_rate using saved schema
            m_batch, _ = rel.join_relational_tables(base, [{"path": str(cp), "key": "uid", "time_col": "t"}], schemas_in=schemas)
            m_one, _ = rel.join_relational_tables(base.iloc[[0]], [{"path": str(cp), "key": "uid", "time_col": "t"}], schemas_in=schemas)
            self.assertAlmostEqual(float(m_batch.loc[0, "events__time_span"]), float(m_one.loc[0, "events__time_span"]), places=6)
            self.assertAlmostEqual(float(m_batch.loc[0, "events__event_rate"]), float(m_one.loc[0, "events__event_rate"]), places=6)

            # Legacy schema compatibility (old bundle without new columns in out_cols)
            legacy_sch = [dict(schemas[0], out_cols=["events__row_cnt", "events__amt_mean"])]
            m_leg, _ = rel.join_relational_tables(base, [{"path": str(cp), "key": "uid", "time_col": "t"}], schemas_in=legacy_sch)
            self.assertNotIn("events__amt_sum", m_leg.columns)
            self.assertIn("events__amt_mean", m_leg.columns)


if __name__ == "__main__":
    unittest.main(verbosity=2)
