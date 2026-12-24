# Omni Neon — Final 19-Dataset AIMultiple Benchmark Report

- **Completed:** 19 / 19 datasets (95 / 95 outer folds, 5 outer × 5 inner CV)
- **Settings:** `--mode research --device cuda --vram-profile high_vram --inner-folds 5`
- **Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), 15.19 GB RAM
- **Note:** `employee_salaries` evaluated with OpenML `42125` features (keeping `2016_gross_pay_received` & `2016_overtime_pay`, excluding only `full_name`) to match published peers.

| # | Dataset | Bucket | Metric | Omni Neon (5-fold) | Fold SD | Best Peer | Delta vs #1 | Rank (Strict / Pub) | Time (s) | Models | Skipped |
|---:|---|---|---|---:|---:|---|---:|---|---:|---:|---|
| 3 | `bank-marketing-10pct` | medium | roc_auc | **0.9389** | 0.0019 | LimiX-2 (0.937) | +0.0019 | **#1/14** (pub #1) | 1551s | 15 | none |
| 6 | `california_housing` | large | rmse | **36,436** | 885 | LimiX-2 (36,862) | +426 | **#1/14** (pub #1) | 6020s | 18 | none |
| 7 | `compas-two-years` | medium | roc_auc | **0.7390** | 0.0170 | TabICLv2 (0.737) | +0.0020 | **#1/14** (pub #1) | 1441s | 16 | none |
| 9 | `default_credit` | large | roc_auc | **0.7933** | 0.0077 | TabFM (0.793) | +0.0003 | **#1/14** (pub #1) | 8830s | 14 | none |
| 14 | `monks-problems-2` | small | roc_auc | **1.0000** | 0.0000 | TabPFN 3 (1.000) | +0.0000 | **#1/14** (pub #1) | 720s | 15 | none |
| 16 | `spambase` | medium | roc_auc | **0.9931** | 0.0021 | TabFM (0.993) | +0.0001 | **#1/14** (pub #1) | 3645s | 15 | none |
| 17 | `titanic` | medium | roc_auc | **0.8927** | 0.0215 | TabFM (0.891) | +0.0017 | **#1/14** (pub #1) | 3368s | 15 | none |
| 12 | `employee_salaries` | medium | rmse | **2,955** | 364 | LimiX-2 (2,743) | -212 | **#2/14** (pub #2) | 5567s | 17 | none |
| 18 | `vehicle` | small | macro_f1 | **0.9143** | 0.0170 | LimiX-2 (0.920) | -0.0057 | **#2/14** (pub #2) | 735s | 15 | none |
| 1 | `adult` | large | roc_auc | **0.9333** | 0.0020 | Kumo-Tabular (0.934) | -0.0007 | **#3/14** (pub #3) | 15200s | 12 | none |
| 13 | `house_sales` | large | rmse | **96,389** | 7,629 | LimiX-2 (94,930) | -1,459 | **#3/14** (pub #3) | 8722s | 17 | lgbm_gm_log1p,xgb_gm_log1p |
| 15 | `phoneme` | medium | roc_auc | **0.9816** | 0.0029 | TabFM (0.982) | -0.0004 | **#3/14** (pub #1) | 1528s | 16 | none |
| 2 | `amazon_employee_access` | large | roc_auc | **0.8786** | 0.0112 | LimiX-2 (0.898) | -0.0194 | **#4/14** (pub #4) | 7750s | 15 | none |
| 8 | `credit-g` | small | roc_auc | **0.8078** | 0.0304 | Kumo-Tabular (0.810) | -0.0022 | **#4/14** (pub #3) | 728s | 15 | none |
| 11 | `electricity` | large | roc_auc | **0.9954** | 0.0003 | LimiX-2 (0.996) | -0.0006 | **#4/14** (pub #4) | 10376s | 12 | none |
| 4 | `bank-marketing-full` | large | roc_auc | **0.9460** | 0.0030 | TabFM (0.947) | -0.0010 | **#5/14** (pub #5) | 10894s | 12 | none |
| 5 | `breast-w` | small | roc_auc | **0.9949** | 0.0032 | LimiX-2 (0.995) | -0.0001 | **#5/14** (pub #1) | 552s | 15 | none |
| 19 | `vote` | small | roc_auc | **0.9951** | 0.0059 | TabFM (0.997) | -0.0019 | **#6/14** (pub #6) | 612s | 15 | none |
| 10 | `diabetes` | small | roc_auc | **0.8396** | 0.0228 | LimiX-2 (0.879) | -0.0394 | **#7/14** (pub #6) | 590s | 15 | none |

## Overall 14-Model Leaderboard (All 19 Datasets)

| Standing | Model | Datasets | Mean Rank (Strict) | Mean Rank (Pub 3dp) | #1 Finishes (Strict / Pub) | Elo (BT) | Omni Neon W-T-L |
|---:|---|---:|---:|---:|---:|---:|---:|
| #1 | LimiX-2 | 19 | **2.84** | 2.84 | 10 / 12 | 1991.6 | 8-1-10 |
| #2 | **Omni Neon** | 19 | **3.11** | 3.18 | 7 / 9 | 1961.1 | — |
| #3 | Kumo-Tabular | 19 | **3.34** | 3.32 | 6 / 8 | 1934.6 | 9-1-9 |
| #4 | TabPFN-3.5 | 19 | **3.58** | 3.55 | 5 / 7 | 1909.0 | 11-1-7 |
| #5 | TabFM | 19 | **4.42** | 4.37 | 3 / 5 | 1821.4 | 14-0-5 |
| #6 | Causilo | 19 | **5.68** | 5.71 | 2 / 2 | 1692.6 | 16-1-2 |
| #7 | TabICLv2 | 19 | **7.66** | 7.66 | 1 / 1 | 1486.2 | 16-1-2 |
| #8 | Mitra-v2 | 19 | **7.87** | 7.89 | 1 / 1 | 1463.6 | 17-1-1 |
| #9 | TabPFN 3 | 19 | **8.13** | 8.13 | 1 / 1 | 1435.2 | 18-1-0 |
| #10 | Mitra | 12 | **10.29** | 10.25 | 1 / 1 | 1214.9 | 11-1-0 |
| #11 | CAT | 19 | **11.13** | 11.13 | 0 / 0 | 1094.2 | 19-0-0 |
| #12 | LGBM | 19 | **11.13** | 11.13 | 0 / 0 | 1094.2 | 19-0-0 |
| #13 | LR | 19 | **12.13** | 12.13 | 0 / 0 | 964.2 | 19-0-0 |
| #14 | XGB | 19 | **12.32** | 12.32 | 0 / 0 | 937.3 | 19-0-0 |

## Omni Neon Regime Breakdown (Mean Strict Rank)
- **Small** (n=6): **4.83**
- **Medium** (n=6): **1.50**
- **Large** (n=7): **3.00**
- **Binary** (n=15): **3.40**
- **Multiclass** (n=1): **2.00**
- **Regression** (n=3): **2.00**

- **Total Measured Compute Time (95 outer folds):** 24.67 hours
