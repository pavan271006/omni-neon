"""Run using the bundled interpreter with -I -B -m unittest discover -s app/tests -v."""
import inspect
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_TDIR = Path(__file__).resolve().parent
_ROOT = _TDIR.parent if (_TDIR.parent / "omni_v6").is_dir() else _TDIR.parent.parent
for _p in (str(_ROOT), str(_TDIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import benchmark_19 as benchmark
from omni_v6 import blender as b, estimator as e, features as f, models as m
from omni_v6 import hardware


def probs(p):
    return np.column_stack([1.0 - p, p])


class Isolation(unittest.TestCase):
    def test_fold_schedule_only_overlaps_cpu_lgbm(self):
        from threading import Event
        from types import SimpleNamespace
        plan = SimpleNamespace(device="cuda", ram_budget_mib=2048,
                               vram_budget_mib=4096, cpu_threads=4)
        roster = ["lightgbm", "xgboost", "catboost", "tabm_ple"]
        started, release, done = Event(), Event(), Event()
        calls = []

        def dispatch(name):
            if name == "catboost":
                started.set()
                self.assertTrue(release.wait(3))
                done.set()
            return name

        def run_one(i, name, pending=None):
            if name=="lightgbm":
                self.assertTrue(started.wait(3))
                release.set()
            if name in ("xgboost", "tabm_ple"):
                self.assertTrue(done.is_set())
            value = dispatch(name) if pending is None else pending.result()
            self.assertEqual(value, name)
            calls.append((i, name))

        e._run_fold_schedule(roster, {}, plan, 500, 8, dispatch, run_one, lambda:False, lambda s:None)
        self.assertEqual(calls, list(enumerate(["lightgbm", "catboost", "xgboost", "tabm_ple"])))
        for dev, rows, cols, errors in (("cpu", 500, 8, {}), ("cuda", 5500, 8, {}),
                                        ("cuda", 300, 129, {}), ("cuda", 300, 8, {"catboost":"failed"})):
            plan.device=dev
            calls.clear()
            e._run_fold_schedule(roster, errors, plan, rows, cols, self.fail,
                                 lambda i, name:calls.append((i,name)), lambda:False, lambda s:None)
            self.assertEqual(calls, list(enumerate(roster)))

    def test_small_binary_host_prediction_runs_after_cuda_refit(self):
        events = []
        class Booster:
            def __init__(self, device="cuda"):
                self.device = device

            def set_params(self, device):
                self.device = device
                events.append(("switch", device))
                return self

            def predict_proba(self, query):
                events.append(("predict", self.device))
                return probs(np.full(len(query), .7))

            def predict(self, query):
                events.append(("predict", self.device))
                return np.ones(len(query))

        def refit(stopped, family, xf, y):
            events.append(("refit", stopped.device))
            return Booster(stopped.device)

        with patch.object(m, "_refit_stopped_tree", side_effect=refit):
            for family, kind, n, device, expect in (
                    ("xgb", "binary", 300, "cuda", "cpu"),
                    ("xgb", "binary", 5001, "cuda", "cuda"),
                    ("xgb", "regression", 300, "cuda", "cuda"),
                    ("xgb", "binary", 300, "cpu", "cpu"),
                    ("lgbm", "binary", 300, "cpu", "cpu")):
                events.clear()
                stopped = Booster(device)
                frame = pd.DataFrame({"x": np.arange(n)})
                fitted, pv, pt, _ = m._tree_predictions(
                    stopped, family, frame, np.zeros(n), frame[:10], frame[:15],
                    kind, 2, (np.arange(n-20), np.arange(n-20,n)), False)
                self.assertEqual(events[0], ("refit", device))
                self.assertEqual(stopped.device, device)
                self.assertEqual(events[-2:], [("predict", expect)]*2)
                self.assertEqual(len(events), 3+int(device!=expect))
                self.assertEqual((len(pv), len(pt)), (10, 15))

    def test_smearing_factor_on_log1p_scale(self):
        z = np.log1p(np.array([0., 1., 20.]))
        np.testing.assert_allclose(m._inverse_log1p_mean(z, 1.5), [0.5, 2., 30.5])
        np.testing.assert_allclose(m._inverse_log1p_mean(z, 0.5), [0., 0., 9.5])

    def test_cpu_does_not_probe_gpu(self):
        with patch.object(hardware, "probe_hardware", side_effect=AssertionError("CUDA probe")):
            plan = hardware.make_run_plan(500, 10, device="cpu")
        self.assertEqual(plan.device, "cpu")
        self.assertEqual(m._catboost_gpu_limits(plan, 500, 10), {})

    def test_catboost_respects_device_budget(self):
        spec = hardware.HardwareSpec(True, "gpu", 8192, 7000, 16000, 4000, 8, True)
        plan = hardware.make_run_plan(500, 10, device="cuda", vram_profile="high_vram", spec=spec)
        kw = m._catboost_gpu_limits(plan, 500, 10)
        self.assertLessEqual(kw["gpu_ram_part"] * 8192, 2048)
        self.assertRegex(kw["pinned_memory_size"], r"^\d+mb$")
        self.assertLessEqual(int(kw["pinned_memory_size"][:-2]), plan.ram_budget_mib / 8)
        large = m._catboost_gpu_limits(plan, 30000, 10)
        self.assertLessEqual(large["gpu_ram_part"] * 8192, plan.vram_budget_mib)

    def test_outer_labels_not_accepted(self):
        for fn in (m.fit_predict_lgbm, m.fit_predict_xgb, m.fit_predict_catboost,
                   m.fit_predict_tabm_ple, m.fit_predict_realmlp_plr, e._dispatch_model):
            self.assertNotIn("yv", inspect.signature(fn).parameters)

    def test_internal_stopping(self):
        t = np.arange(400)
        g = t // 10
        for kind, y, nc in (("binary", t % 2, 2), ("multiclass", t % 3, 3),
                            ("regression", t / 100, 0)):
            train, val = m._make_internal_es_split(y, kind, nc)
            self.assertEqual(len(val), 56)
            self.assertFalse(set(train) & set(val))
            self.assertEqual(len(train) + len(val), len(y))
            for fn in (m._make_internal_es_split, b._inner_es_split):
                train, val = fn(y, kind, nc, seed=42, groups=g, time_order=t)
                self.assertFalse(set(g[train]) & set(g[val]))
                self.assertLess(max(t[train]), min(t[val]))
                self.assertIsNone(fn(y, kind, nc, seed=42, groups=np.zeros(len(y))))
                self.assertIsNone(fn(y, kind, nc, seed=42, time_order=np.ones(len(y))))
        self.assertIsNone(m._make_internal_es_split(t[:49] % 2, "binary", 2))
        self.assertIsNone(m._make_internal_es_split(np.r_[np.zeros(399), 1], "binary", 2))

    def test_target_encoding_excludes_heldout_prior(self):
        idx = np.arange(300)
        x = pd.DataFrame({"c": (idx % 6).astype(str)})
        y = idx.astype(float)
        _, val = e.make_cv_splits(len(y), y, "regression", 0, 5)[0][0]
        other = y.copy()
        other[val] += 100_000

        def encode(target, **kwargs):
            return f.build_gm_features(x, target, x[:1], x[:1], "regression", 0, **kwargs)[0]["c__te"]

        np.testing.assert_array_equal(encode(y)[val], encode(other)[val])
        other = y.copy()
        other[200:] += 1e6
        times = idx // 10
        np.testing.assert_array_equal(encode(y, time_order=times)[:210],
                                      encode(other, time_order=times)[:210])

    def test_hpo_in_every_training_fold(self):
        X = pd.DataFrame({"id": np.arange(360)})
        y = np.arange(len(X)) % 2
        seen = []

        def tune(xf, yf, xv, y_tune, *args, **kwargs):
            seen.append((set(xf.id), set(xv.id)))
            return {"num_leaves": 7}, {"max_depth": 2}

        def dispatch(mk, xf, yf, xv, xt, *args, **kwargs):
            train, tune_rows = seen[-1]
            self.assertFalse(train & tune_rows)
            self.assertEqual(train | tune_rows, set(xf.id))
            self.assertFalse((train | tune_rows) & set(xv.id))
            return probs(np.full(len(xv), 0.5)), probs(np.full(len(xt), 0.5))

        with patch.object(m, "tune_gbdt_hyperparams", side_effect=tune), \
             patch.object(e, "_dispatch_model", side_effect=dispatch), \
             patch.object(e, "is_model_allowed", side_effect=lambda mk, ed: mk == "lgbm_tuned"), \
             patch.object(e, "release_cuda"):
            _, _, meta = e.run_v6_oof_pipeline(X, y, X[:3], "binary", 2, n_folds=3,
                                               device="cpu", enable_autofe=False, hpo_trials=1)
        self.assertEqual(len(seen), 3)
        self.assertEqual(meta["hpo_folds"], 3)

    def test_autofe_route_in_folds_refit_and_serving(self):
        X = pd.DataFrame({"a": np.arange(100), "b": np.arange(100) ** 2})
        y = np.arange(len(X)) % 2
        for gain in (7.999, 8.0):
            calls = []

            def augment(xf, yf, xv, xt, *args, autofe_state_out, **kwargs):
                autofe_state_out.update(gain_pct=gain, keep_cands=["af__a_mul_b"])
                return (*[x.assign(af__a_mul_b=x.a * x.b) for x in (xf, xv, xt)], ["af__a_mul_b"])

            def capture(xf, yf, xv, xt, *args, **kwargs):
                for x in (xf, xv, xt):
                    self.assertEqual("af__a_mul_b" in x, gain >= 8)
                calls.append(len(xf))
                return probs(np.full(len(xv), 0.6)), probs(np.full(len(xt), 0.6))

            state = {}
            with patch.object(e, "apply_autofe_gated", side_effect=augment), \
                 patch.object(e, "is_model_allowed", side_effect=lambda mk, ed: mk == "kumo_medium"), \
                 patch.object(m, "fit_predict_kumo_medium", side_effect=capture), \
                 patch.object(e, "release_cuda"):
                _, _, meta = e.run_v6_oof_pipeline(X, y, X[:3], "binary", 2, n_folds=2,
                                                   device="cpu", deploy_out=state)
                e.predict_v6_deployed(X, y, X[:3], state, device="cpu")
            self.assertEqual(calls, [50, 50, 100, 100])
            self.assertTrue(all(row["tfm"] == (gain >= 8) for row in meta["autofe_folds"]))


class Blending(unittest.TestCase):
    def test_calibration_floor_including_crossfit(self):
        self.assertFalse(b.should_temp_scale(np.arange(499) % 2, "binary"))
        self.assertFalse(b.should_temp_scale(np.r_[np.zeros(451), np.ones(49)], "binary"))
        self.assertTrue(b.should_temp_scale(np.r_[np.zeros(450), np.ones(50)], "binary"))
        self.assertFalse(b.should_temp_scale(np.arange(600) % 2, "multiclass", 3))
        for n in (559, 800):
            y = np.arange(n) % 2
            p = probs(0.2 + y * 0.6)
            splits = list(StratifiedKFold(5).split(p, y))
            t, pc = b.crossfit_temperature(p, y, "binary", splits)
            if n == 559:
                self.assertEqual(t, 1.0)
                np.testing.assert_array_equal(p, pc)
            else:
                self.assertLess(t, 1.0)
                self.assertTrue(np.all(np.isfinite(pc)))
                np.testing.assert_allclose(pc.sum(axis=1), 1)

    def test_auc_ties(self):
        y = np.arange(300) % 2
        p = np.random.default_rng(3).integers(5, size=300)
        self.assertAlmostEqual(b._fast_binary_auc(y == 1, 150, 150, p), roc_auc_score(y, p))

    def test_diversity_and_determinism(self):
        y = np.arange(350) % 2
        p = probs(0.1 + 0.8 * y)
        candidates = [p.copy() for _ in range(5)] + [p[:, ::-1]]
        with patch.object(b, "_stratified_bootstrap_idx", wraps=b._stratified_bootstrap_idx) as draw:
            w = b.caruana_weights(candidates, y, "binary", n_iter=6)
        self.assertEqual(draw.call_count, 16)
        self.assertAlmostEqual(w.sum(), 1.0)
        self.assertTrue(np.all(w >= 0))
        self.assertEqual(w[-1], 0)
        self.assertGreater(np.count_nonzero(w), 1)
        np.testing.assert_array_equal(w, b.caruana_weights(candidates, y, "binary", n_iter=6))

    def test_small_n_stacker_thresholds(self):
        y = np.arange(1499) % 2
        x = pd.DataFrame({"x": y})
        p = probs(0.2 + y * 0.6)
        state, output = b.fit_level2_stacker({}, ["a", "b", "c"], x, y, p, "binary", 2)
        self.assertEqual(state.alpha, 0.0)
        self.assertIs(output, p)
        self.assertEqual(b.fit_residual_booster(x, y, p, "binary").alpha, 0.0)
        for n, gain, cap in [(1500, .5, .5), (2999, .5, .5), (3000, .5, 1),
                             (4999, .5, 1), (5000, .15, 1)]:
            g, alphas = b._stack_limits(n, .15)
            self.assertEqual(g, gain)
            self.assertEqual(max(alphas), cap)

    def test_benchmark_is_blind_and_uses_fold_scores(self):
        y = np.arange(503) % 2
        X = pd.DataFrame({"id": np.arange(len(y))})
        tested = []

        def run(xf, yf, xt, *args, **kwargs):
            self.assertFalse(set(xf.id) & set(xt.id))
            np.testing.assert_array_equal(yf, y[xf.id])
            tested.extend(xt.id)
            return probs(yf), probs(np.full(len(xt), .5)), {}

        for tr, te in benchmark.outer_splits(y, "binary"):
            r = benchmark.evaluate(X, y, tr, te, "binary", 2, 1, {}, run=run)
            self.assertEqual(r["score"], .5)
        self.assertEqual(sorted(tested), list(range(len(y))))
        self.assertEqual(benchmark.score(np.arange(3), np.eye(3), "multiclass"), 1.0)
        self.assertEqual(benchmark.score([0, 0], [1, 1], "regression", 100_000), 100_000)


if __name__ == "__main__":
    unittest.main()
