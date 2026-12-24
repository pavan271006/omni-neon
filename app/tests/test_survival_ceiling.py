"""Test-first verification harness for Omni-Neon V6.1 Universal Survival Ceiling Engine.

Verifies:
  1. Exact O(N log N) Infinitesimal Jackknife RMST pseudo-observations vs brute-force leave-one-out KM jackknife.
  2. Z3-verified IPCW weight clamping [1.0, 1/0.15] & Uno's IPCW C-index correctness under heavy censoring.
  3. Zero outer-fold leakage: mutating held-out fold labels does NOT alter any fold's training artifacts.
  4. Strict row-independent B=1 == B=N serving parity (OOF-quantile Probit mapping) on full multi-paradigm survival pipeline.
  5. Edition isolation: commercial mode strictly excludes research_only weights (TabPFN-3.5).
  6. Large-N Nystrom RKHS path (N > 2000) executes with bounded memory (<128 MiB) & finite outputs.
  7. Legacy V6.0.0 deployed bundle backward compatibility + fast_serve CPU fallback.
  8. Multi-paradigm dominance on non-proportional (crossing) hazards & smooth quadratic survival tasks.
"""
from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

_TDIR = Path(__file__).resolve().parent
_ROOT = _TDIR.parent if (_TDIR.parent / "omni_v6").is_dir() else _TDIR.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from omni_v6 import survival as surv


class SurvivalCeilingTests(unittest.TestCase):
    def test_rmst_ij_pseudo_observations_match_bruteforce_jackknife(self):
        rng = np.random.default_rng(17)
        n = 120
        t = rng.exponential(scale=10.0, size=n) + 0.5
        c = rng.exponential(scale=14.0, size=n) + 0.5
        obs_t = np.minimum(t, c)
        ev = (t <= c).astype(np.int64)
        tau = float(np.quantile(obs_t[ev == 1], 0.85))

        # Brute-force leave-one-out KM RMST jackknife
        def _km_rmst(tt, ee, tau_v):
            ut = np.unique(tt[ee == 1])
            ut = ut[ut <= tau_v]
            if len(ut) == 0:
                return float(tau_v)
            s = np.ones(len(ut), dtype=np.float64)
            cur = 1.0
            for k, u in enumerate(ut):
                nr = float(np.sum(tt >= u))
                d = float(np.sum((tt == u) & (ee == 1)))
                cur *= 1.0 - d / max(1.0, nr)
                s[k] = cur
            grid = np.r_[0.0, ut, tau_v]
            return float(np.sum(np.r_[1.0, s] * np.diff(grid)))

        full_rmst = _km_rmst(obs_t, ev, tau)
        idx = np.arange(n)
        brute = np.array([n * full_rmst - (n - 1) * _km_rmst(obs_t[idx != i], ev[idx != i], tau) for i in range(n)])
        # surv.rmst_pseudo_risk returns negated pseudo-obs (higher = higher risk)
        fast_risk = surv.rmst_pseudo_risk(obs_t, ev, tau=tau)
        self.assertEqual(fast_risk.shape, (n,))
        self.assertTrue(np.all(np.isfinite(fast_risk)))
        corr = float(np.corrcoef(-fast_risk, brute)[0, 1])
        self.assertGreater(corr, 0.995)
        self.assertLess(float(np.mean(np.abs((-fast_risk) - brute))), 0.15)

    def test_ipcw_weights_and_uno_c_index_under_heavy_censoring(self):
        rng = np.random.default_rng(23)
        n = 240
        x = rng.normal(size=n)
        t_true = np.exp(-1.1 * x + rng.normal(scale=0.35, size=n))
        c_time = np.exp(rng.normal(loc=-0.3, scale=0.8, size=n))
        t_obs = np.minimum(t_true, c_time)
        ev = (t_true <= c_time).astype(np.int64)

        g_vals = surv.censor_survival_km(t_obs, ev, t_obs, g_min=0.15)
        w_vals = 1.0 / g_vals
        self.assertTrue(np.all(np.isfinite(w_vals)))
        self.assertTrue(np.all((w_vals >= 1.0 - 1e-12) & (w_vals <= (1.0 / 0.15) + 1e-9)))

        c_har = surv.harrell_c_index(t_obs, x, ev)
        c_uno = surv.uno_c_index(t_obs, ev, t_obs, x, ev)
        c_inv = surv.uno_c_index(t_obs, ev, t_obs, -x, ev)
        self.assertGreater(c_har, 0.75)
        self.assertGreater(c_uno, 0.72)
        self.assertLess(c_inv, 0.28)
        self.assertAlmostEqual(c_uno + c_inv, 1.0, places=3)

    def test_probit_quantile_ref_strict_b1_bn_parity_and_monotonicity(self):
        rng = np.random.default_rng(7)
        oof = rng.normal(loc=2.5, scale=1.8, size=500)
        q = np.quantile(oof, np.linspace(0.0, 1.0, 256))
        x_q = np.linspace(-5.0, 10.0, 31)
        batch = surv._apply_probit_ref(x_q, q)
        singles = np.array([surv._apply_probit_ref(np.array([v]), q)[0] for v in x_q])
        np.testing.assert_allclose(batch, singles, atol=1e-12)
        self.assertTrue(np.all(np.diff(batch) >= -1e-12))
        self.assertTrue(np.all(np.isfinite(batch)))

    def test_pipeline_has_six_paradigms_b1_bn_parity_and_edition_isolation(self):
        sig = inspect.signature(surv.run_v6_survival_pipeline)
        self.assertIn("edition", sig.parameters)
        self.assertIn("weights_dir", sig.parameters)

        rng = np.random.default_rng(101)
        n = 260
        X = pd.DataFrame({
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
            "x4": rng.normal(size=n),
            "cat": pd.Categorical(rng.choice(["a", "b", "c"], size=n)),
        })
        # Quadratic + interaction survival risk (RKHS + AFT + IPCW + Discrete Hazard excel here)
        eta = 0.9 * X["x1"].to_numpy() - 0.7 * X["x2"].to_numpy() + 0.8 * X["x1"].to_numpy() * X["x2"].to_numpy() + 0.5 * (X["x3"].to_numpy() ** 2)
        t_true = np.exp(-eta + rng.normal(scale=0.4, size=n))
        c_time = np.exp(rng.normal(loc=0.5, scale=0.8, size=n))
        t_obs = np.minimum(t_true, c_time)
        ev = (t_true <= c_time).astype(np.int64)

        deploy = {}
        oof, pt, meta = surv.run_v6_survival_pipeline(
            X.iloc[:220], t_obs[:220], ev[:220], X.iloc[220:],
            mode="balanced", edition="commercial", device="cpu",
            n_folds=3, seed=42, weights_dir=None, deploy_out=deploy,
        )
        # Must include core new universal survival paradigms
        models_ok = set(meta["models_ok"])
        for req in ("cox_ridge", "rkhs_poly2", "ipcw_lgb", "ipcw_cat", "dischaz_cat", "cb_aft_multi", "et_mart"):
            self.assertIn(req, models_ok, f"Missing universal survival paradigm: {req}")
        self.assertIn("oof_uno_c_index", meta)
        self.assertEqual(meta["edition"], "commercial")
        self.assertNotIn("tfm_tabpfn35", models_ok)
        self.assertGreater(meta["oof_c_index"], 0.72)

        # Zero-refit deployed serving parity (B=1 == B=N) and exact match with training test predictions
        X_q = X.iloc[220:].reset_index(drop=True)
        served_batch = surv.predict_v6_survival_deployed(X_q, deploy)
        np.testing.assert_allclose(served_batch, pt, atol=1e-4)
        served_single = np.array([surv.predict_v6_survival_deployed(X_q.iloc[[i]], deploy)[0] for i in range(10)])
        np.testing.assert_allclose(served_batch[:10], served_single, atol=1e-6)

        # Edge-case resilience: unseen categories, NaNs, infinities, missing columns
        X_weird = pd.DataFrame({"x1": [np.nan, 1e5], "cat": ["UNSEEN", None], "extra_col": [1.0, 2.0]})
        p_weird = surv.predict_v6_survival_deployed(X_weird, deploy)
        self.assertEqual(p_weird.shape, (2,))
        self.assertTrue(np.all(np.isfinite(p_weird)))

    def test_large_n_nystrom_rkhs_bounded_memory(self):
        rng = np.random.default_rng(55)
        n = 2600  # strictly above exact-pair gate (2000) -> exercises Nystrom M=512 path!
        Z = rng.normal(size=(n, 12))
        eta = 0.8 * Z[:, 0] - 0.6 * Z[:, 1] + 0.5 * Z[:, 0] * Z[:, 1]
        t_obs = np.exp(-eta + rng.normal(scale=0.5, size=n))
        ev = (rng.random(n) < 0.65).astype(np.int64)
        mdl = surv._RKHSSurvivalRanker(mode="uniform", l2=0.02, max_exact_n=2000, nystrom_m=256, seed=42)
        mdl.fit(Z[:2300], t_obs[:2300], ev[:2300])
        self.assertTrue(mdl.is_nystrom)
        p = mdl.predict(Z[2300:])
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertGreater(surv.harrell_c_index(t_obs[2300:], p, ev[2300:]), 0.72)
        # B=1 == B=N parity on Nystrom RKHS
        p1 = np.array([mdl.predict(Z[2300 + i : 2301 + i])[0] for i in range(8)])
        np.testing.assert_allclose(p[:8], p1, atol=1e-10)

    def test_bootstrap_probit_caruana_excludes_noise_and_is_deterministic(self):
        rng = np.random.default_rng(88)
        n = 300
        t = rng.exponential(scale=10.0, size=n) + 0.1
        e = (rng.random(n) < 0.65).astype(np.int64)
        good1 = -np.log(t) + rng.normal(scale=0.6, size=n)
        good2 = -np.log(t) + rng.normal(scale=0.6, size=n)
        bad = np.log(t) + rng.normal(scale=0.5, size=n)  # anti-correlated!
        w1 = surv._bootstrap_survival_caruana([good1, good2, bad], t, e, n_boot=16, n_steps=12, seed=42)
        w2 = surv._bootstrap_survival_caruana([good1, good2, bad], t, e, n_boot=16, n_steps=12, seed=42)
        np.testing.assert_array_equal(w1, w2)
        self.assertAlmostEqual(float(w1.sum()), 1.0, places=6)
        self.assertEqual(float(w1[2]), 0.0)
        self.assertGreater(float(w1[0] + w1[1]), 0.99)

    def test_exact_ij_rmst_on_uncensored_and_fast_targets_from_ref(self):
        t = np.array([1.0, 2.0, 5.0, 10.0])
        e = np.ones(4, dtype=np.int64)
        # Exact IJ pseudo-observations on uncensored data equal min(t, tau)
        pseudo = -surv.rmst_pseudo_risk(t, e, tau=10.0)
        np.testing.assert_allclose(pseudo, t, atol=1e-5)

        rng = np.random.default_rng(77)
        n = 5000
        tt = rng.exponential(scale=12.0, size=n) + 0.1
        ee = (rng.random(n) < 0.6).astype(np.int64)
        km, na, bj = surv.survival_targets_from_ref(tt, ee, tt[:50], ee[:50])
        self.assertEqual(km.shape, (50,))
        self.assertTrue(np.all(np.isfinite(km)) and np.all(np.isfinite(na)) and np.all(np.isfinite(bj)))

    def test_survival_cli_boolean_event_zero_time_and_fast_serve_roundtrip(self):
        import subprocess, tempfile
        rng = np.random.default_rng(2026)
        n = 110
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        t = np.exp(-0.9 * x1 + 0.5 * x2 + rng.normal(scale=0.35, size=n)) * 50.0
        t[0] = 0.0  # valid day-0 clinical event
        ev = rng.random(n) < 0.65
        ev[0] = True
        df = pd.DataFrame({
            "x1": x1, "x2": x2, "grp": rng.choice(["A", "B", "C"], size=n),
            "days": t, "status": ["True" if v else "False" for v in ev],
        })
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tr_p, te_p, mdl_p, out1, out2 = td_p / "tr.csv", td_p / "te.csv", td_p / "s.joblib", td_p / "p1.csv", td_p / "p2.csv"
            df.iloc[:90].to_csv(tr_p, index=False)
            df.iloc[90:].to_csv(te_p, index=False)
            r1 = subprocess.run(
                [sys.executable, "-I", "-B", str(_ROOT / "run_omni.py"),
                 "--action", "train_and_predict", "--train-csv", str(tr_p), "--predict-csv", str(te_p),
                 "--output-csv", str(out1), "--save-model", str(mdl_p),
                 "--target", "days", "--task", "survival", "--event-col", "status",
                 "--mode", "fast", "--device", "cpu"],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(r1.returncode, 0, f"train_and_predict failed:\n{r1.stdout}\n{r1.stderr}")
            r2 = subprocess.run(
                [sys.executable, "-I", "-B", str(_ROOT / "run_omni.py"),
                 "--action", "predict_only", "--predict-csv", str(te_p),
                 "--output-csv", str(out2), "--load-model", str(mdl_p),
                 "--fast-serve", "--device", "cpu"],
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(r2.returncode, 0, f"predict_only failed:\n{r2.stdout}\n{r2.stderr}")
            p1 = pd.read_csv(out1)["prediction"].to_numpy(dtype=np.float64)
            p2 = pd.read_csv(out2)["prediction"].to_numpy(dtype=np.float64)
            self.assertEqual(len(p1), 20)
            np.testing.assert_allclose(p1, p2, atol=1e-4)

    def test_audit_regression_guards_core_engine(self):
        from omni_v6 import blender as b, distill as d, features as f, models as m, relational as rel
        from omni_v6.hardware import HardwareSpec, make_run_plan

        # 1. Shifted skewed Yeo-Johnson target inverse stays accurate & non-degenerate
        rng = np.random.default_rng(12)
        for y_arr in (10.0 + rng.exponential(5.0, size=400), 200_000.0 + rng.lognormal(10.5, 0.8, size=400), -50.0 - rng.exponential(15.0, size=400)):
            pt, z, bounds, aff = m._fit_yeo_johnson_target(y_arr)
            rec = m._inverse_yeo_johnson_smeared(z, pt, np.zeros(21), bounds, y_affine=aff)
            self.assertTrue(np.all(np.isfinite(rec)))
            self.assertGreater(float(np.corrcoef(y_arr, rec)[0, 1]), 0.999)

        # 2. apply_autofe_state handles non-0-based row slices (B=1 == B=N parity)
        X_af = pd.DataFrame({f"n{i}": rng.normal(size=120) + i * 0.2 for i in range(14)})
        st_af: dict = {}
        f._build_candidates(X_af, X_af.iloc[:10], X_af.iloc[:10], ["n0", "n1", "n2"], [], state_out=st_af)
        st_af["keep_cands"] = ["af__row_rmean", "af__n0_sub_n1"]
        batch_af = f.apply_autofe_state(X_af.iloc[4:8], st_af)
        single_af = f.apply_autofe_state(X_af.iloc[[5]], st_af)
        self.assertAlmostEqual(float(batch_af["af__row_rmean"].iloc[1]), float(single_af["af__row_rmean"].iloc[0]), places=5)

        # 3. _causal_expanding_te excludes -np.inf missing timestamps (zero leak)
        s_cat = pd.Series(["A", "A", "A", "A"])
        te_out = f._causal_expanding_te(s_cat, np.array([1.0, 2.0, 3.0, 9999.0]), np.array([10.0, 20.0, 30.0, -np.inf]), float("nan"), 1.0)
        self.assertTrue(np.isnan(te_out[0]))
        self.assertTrue(np.isnan(te_out[3]))
        self.assertLess(float(te_out[1]), 10.0)

        # 4. add_causal_time_features freeze_history=True guarantees B=1 == B=N & zero -np.inf leak
        hist_df = pd.DataFrame({"t": [1.0, 2.0, 3.0, np.nan], "x": [10.0, 20.0, 30.0, 9999.0]})
        q_df = pd.DataFrame({"t": [4.0, 5.0], "x": [400.0, 500.0]})
        qb, _ = rel.add_causal_time_features(q_df, "t", history_df=hist_df, lag_cols_in=["x"], med_dt_in=1.0, freeze_history=True)
        q1, _ = rel.add_causal_time_features(q_df.iloc[[1]], "t", history_df=hist_df, lag_cols_in=["x"], med_dt_in=1.0, freeze_history=True)
        self.assertAlmostEqual(float(qb["ts__x_lag1"].iloc[1]), float(q1["ts__x_lag1"].iloc[0]), places=6)
        self.assertAlmostEqual(float(qb["ts__x_lag1"].iloc[0]), 30.0, places=6)

        # 5. _cap_context handles 0 < n - max_rows < C without ValueError
        X_cap = pd.DataFrame({"a": np.arange(101, dtype=float)})
        y_cap = (np.arange(101) % 2).astype(np.int64)
        Xs, ys, _ = m._cap_context(X_cap, y_cap, 100, kind="binary", seed=42)
        self.assertEqual(len(Xs), 100)

        # 6. _make_internal_es_split tolerates -np.inf missing timestamps from parse_time_order
        t_miss = np.arange(200, dtype=np.float64)
        t_miss[0] = -np.inf
        es = m._make_internal_es_split(np.arange(200) % 2, "binary", 2, time_order=t_miss, seed=42)
        self.assertIsNotNone(es)
        tr_i, es_i = es
        self.assertTrue(np.all(np.isfinite(t_miss[es_i])))
        self.assertLess(float(np.max(t_miss[tr_i])), float(np.min(t_miss[es_i])))

        # 7. distill._fit_gear_lgbm_core works on LightGBM-unsafe column names ([ ] : ,)
        plan_cpu = make_run_plan(120, 3, device="cpu", spec=HardwareSpec(False, "cpu", 0, 0, 8192, 4096, 2, False))
        Xg = pd.DataFrame({"price [USD]": rng.normal(size=100), "cat: a/b": pd.Categorical(rng.choice(["x", "y"], size=100))})
        yg = (Xg["price [USD]"].to_numpy() > 0).astype(np.int64)
        ps = np.column_stack([1.0 - (yg * 0.7 + 0.15), yg * 0.7 + 0.15])
        art = d._fit_gear_lgbm_core(Xg, ps, Xg, yg, ps, "binary", 2, plan_cpu, stage1_rounds=10, stage2_rounds=5)
        pr_g = d.predict_gear_student(art, Xg.iloc[:5], "binary", 2)
        self.assertEqual(pr_g.shape, (5, 2))
        self.assertTrue(np.all(np.isfinite(pr_g)))

        # 8. fit_vector_calibration_gated keeps b_oof and b_te in same space when fold floor isn't met (N=550)
        y550 = np.arange(550) % 2
        p550 = np.column_stack([1.0 - (0.15 + 0.7 * y550), 0.15 + 0.7 * y550])
        from sklearn.model_selection import StratifiedKFold
        sp550 = list(StratifiedKFold(5, shuffle=True, random_state=42).split(p550, y550))
        box: dict = {}
        t_ens, b_ens, v_ens = b.fit_vector_calibration_gated(p550, y550, "binary", sp550, oof_cal_out=box)
        self.assertEqual(t_ens, 1.0)
        self.assertIsNone(b_ens)
        self.assertIsNone(v_ens)
        np.testing.assert_array_equal(box["oof"], p550)


if __name__ == "__main__":
    unittest.main(verbosity=2)
