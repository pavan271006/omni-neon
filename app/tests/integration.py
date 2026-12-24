"""CPU smoke tests using real estimators, kept separate from fast unit tests."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_TDIR = Path(__file__).resolve().parent
_ROOT = _TDIR.parent if (_TDIR.parent / "omni_v6").is_dir() else _TDIR.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "2"

import numpy as np
import pandas as pd

from omni_v6 import blender as b, estimator as e, models as m
from omni_v6.hardware import HardwareSpec, make_run_plan


class TrainingAndServing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = make_run_plan(300, 4, device="cpu",
                                 spec=HardwareSpec(False, "cpu", 0, 0, 8192, 4096, 3, False))

    def test_saved_models_match_single_training_run(self):
        rng = np.random.default_rng(123)
        x = pd.DataFrame(rng.normal(size=(212, 3)), columns=list("abc"))
        y = (x.a + x.b * x.c > 0).to_numpy(dtype=int)
        fit, val, query = x[:160], x[160:180], x[180:]
        for fn in [m.fit_predict_lgbm, m.fit_predict_xgb, m.fit_predict_catboost,
                   m.fit_predict_tabm_ple, m.fit_predict_realmlp_plr]:
            with self.subTest(learner=fn.__name__):
                state = {}
                kwargs = {} if fn == m.fit_predict_catboost else {"n_bags": 1}
                pv, pt = fn(fit, y[:160], val, query, "binary", 2, self.plan,
                            artifact_out=state, **kwargs)
                self.assertEqual(pv.shape, (20, 2))
                self.assertTrue(np.isfinite(pt).all())
                np.testing.assert_allclose(pt.sum(axis=1), 1, atol=1e-6)
                served = m.predict_serialized_model(state, query, "binary", 2, self.plan)
                np.testing.assert_allclose(pt, served, atol=1e-5)

    def test_tree_refit_does_not_include_query_or_validation(self):
        rng = np.random.default_rng(34)
        x = pd.DataFrame(rng.normal(size=(215, 3)), columns=list("abc"))
        y = (x.a + 0.4 * x.b > 0).to_numpy(dtype=int)
        original = m._refit_stopped_tree
        observations = []

        def capture(estimator, family, frame, labels):
            self.assertEqual(len(frame), 160)
            np.testing.assert_array_equal(labels, y[:160])
            rounds = estimator.best_iteration_ if family == "lgbm" else estimator.best_iteration + 1
            refit = original(estimator, family, frame, labels)
            self.assertIsNot(refit, estimator)
            self.assertEqual(refit.n_estimators, rounds)
            self.assertIsNone(getattr(refit, "early_stopping_rounds", None))
            observations.append(family)
            return refit

        with patch.object(m, "_refit_stopped_tree", side_effect=capture):
            for fn in (m.fit_predict_lgbm, m.fit_predict_xgb):
                fn(x[:160], y[:160], x[160:180], x[180:], "binary", 2, self.plan, n_bags=1)
                # Small folds with no early stopping already use all available rows.
                fn(x[:40], y[:40], x[160:180], x[180:], "binary", 2, self.plan, n_bags=1)
        self.assertEqual(observations, ["lgbm", "xgb"])

    def test_log_target_refit_and_legacy_serving(self):
        rng = np.random.default_rng(101)
        x = pd.DataFrame(rng.normal(size=(260, 4)), columns=list("abcd"))
        y = np.exp(x.a.to_numpy() + rng.normal(size=260) * 0.75)
        for fn in (m.fit_predict_lgbm, m.fit_predict_xgb):
            state = {}
            _, pt = fn(x[:200], y[:200], x[200:220], x[220:], "regression", 0, self.plan,
                       artifact_out=state, n_bags=1, log1p=True)
            served = m.predict_serialized_model(state, x[220:], "regression", 0, self.plan)
            np.testing.assert_allclose(served, pt, atol=1e-5)
            state.pop("smear_before_inverse")
            old = m.predict_serialized_model(state, x[220:], "regression", 0, self.plan)
            raw = state["models"][0].predict(m.sanitize_tree_frames(x[220:])[0])
            np.testing.assert_allclose(old, np.maximum(0, np.expm1(raw) * state["duan"][0]), atol=1e-5)

    def test_regression_trend_and_large_offset(self):
        x = pd.DataFrame({"x": np.linspace(-3, 3, 300)})
        q = pd.DataFrame({"x": np.linspace(4, 5, 10)})
        y = 2e8 + 50 * x.x.to_numpy()
        expected = 2e8 + 50 * q.x.to_numpy()
        state = {}
        with patch.object(e, "make_run_plan", return_value=self.plan), \
             patch.object(e, "is_model_allowed", side_effect=lambda mk, ed: mk == "lightgbm"):
            ov, pt, meta = e.run_v6_oof_pipeline(x, y, q, "regression", 0, n_folds=3,
                                                  enable_autofe=False, deploy_out=state)
            served, _ = e.predict_v6_deployed(None, None, q, state, fast_serve=True)
        self.assertEqual(len(meta["trend_folds"]), 3)
        self.assertTrue(meta["trend_detrended"])
        self.assertLess(np.mean(abs(y - ov)), 3)
        np.testing.assert_allclose(pt, expected, atol=6, rtol=0)
        np.testing.assert_allclose(served, expected, atol=6, rtol=0)

    def test_real_gbdt_search(self):
        rng = np.random.default_rng(47)
        x = pd.DataFrame({"feature": rng.normal(size=220), "cat": rng.choice(list("abcdef"), 220)})
        y = (x.feature.to_numpy() > 0).astype(int)
        lgb, xgb = e._tune_fold(x, y, "binary", 2, self.plan, 1, 42, None, None)
        self.assertIn("num_leaves", lgb)
        self.assertIn("max_depth", xgb)

    def test_active_stack_obeys_cap_and_serves(self):
        rng = np.random.default_rng(777)
        x = pd.DataFrame({"x": rng.normal(size=1600)})
        y = (x.x.to_numpy() > 0).astype(int)
        noise = rng.uniform(0.4, 0.6, (3, len(y)))
        pred = {str(i): np.column_stack([1 - p, p]) for i, p in enumerate(noise)}
        base = np.mean(list(pred.values()), axis=0)
        state, fitted = b.fit_level2_stacker(pred, list(pred), x, y, base, "binary", 2, n_jobs=2)
        self.assertGreater(state.alpha, 0)
        self.assertLessEqual(state.alpha, 0.5)
        self.assertGreaterEqual(state.oof_gain_pct, 0.5)
        self.assertTrue(np.isfinite(fitted).all())
        served = b.apply_level2_stacker(state, pred, x, base, "binary")
        np.testing.assert_allclose(served.sum(axis=1), 1, atol=1e-6)
        self.assertGreater(np.mean(served.argmax(axis=1) == y), .9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
