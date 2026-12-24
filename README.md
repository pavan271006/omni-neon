# Omni-Neon

Offline Windows desktop application and CLI engine for accurate predictions on tabular data (CSV, Excel, Parquet).

- **Full Guide (PDF):** [docs/Omni-Neon-Guide.pdf](docs/Omni-Neon-Guide.pdf)
- **Measured 19-Dataset Benchmark Report:** [docs/FINAL_19_DATASET_REPORT.md](docs/FINAL_19_DATASET_REPORT.md)

## Key Highlights

- **4 Tasks (Auto-Detected):** Binary Classification, Multiclass Classification, Regression, and Right-Censored Survival Analysis.
- **3 Diverse Model Families:** Pre-trained Tabular Foundation Models (`Kumo-M/L`, `TabICLv2`, `TabSil-1.5`, `Nori-1.5`, plus isolated research-only `TabPFN-3.5` and `Causilo 1.5`), Gradient Boosted Decision Trees (`LightGBM`, `XGBoost`, `CatBoost`), and Smooth Neural/Kernel Models (`TabM-PLE`, `RealMLP-PLR`, `xRFM`, `ModernNCA`).
- **Leak-Free by Default:** Automatic group/time structure detection, strictly causal past-only time-series lags, fold-local cleaning, offline text embeddings (`all-MiniLM-L6-v2`), OOF-gated AutoFE (`>= 2%` gain), OOF-pruned Caruana blending, and Stage-2 error correction.
- **Clear Outputs & Serving:** Real percentage probabilities, 90% conformal regression bounds, plain-English Survival risk levels, optional TreeSHAP top-3 drivers, zero-refit saved bundles, and GEAR `<1 ms` CPU fast-serve distillation.
- **100% Offline:** Outbound sockets are blocked during execution via `offline_guard()`.

## AIMultiple 19-Dataset Benchmark (Measured 5×5 Nested CV)

All **19 / 19 datasets (95 / 95 outer folds, 24.67 compute hours)** completed on an RTX 4060 Laptop GPU (8 GB VRAM, 16 GB RAM) in `--mode research`:

| Standing | Model | Mean Rank (Strict) | Elo | #1 Finishes (Strict / Pub) | Omni-Neon W–T–L |
|---:|---|---:|---:|---:|---:|
| #1 | LimiX-2 *(400M NC, >8 GB GPU)* | 2.84 | 1991.6 | 10 / 12 | 8–1–10 |
| **#2** | **Omni-Neon** | **3.11** | **1961.1** | **7 / 9** | — |
| #3 | Kumo-Tabular | 3.34 | 1934.6 | 6 / 8 | 9–1–9 |
| #4 | TabPFN-3.5 | 3.58 | 1909.0 | 5 / 7 | 11–1–7 |
| #5 | TabFM | 4.42 | 1821.4 | 3 / 5 | 14–0–5 |
| #6 | Causilo 1.5 | 5.68 | 1692.6 | 2 / 2 | 16–1–2 |
| #7 | TabICLv2 | 7.66 | 1486.2 | 1 / 1 | 16–1–2 |
| #11–14 | CatBoost / LightGBM / LR / XGBoost | 11.13 – 12.32 | 1094.2 – 937.3 | 0 / 0 | **19–0–0** |

See [docs/FINAL_19_DATASET_REPORT.md](docs/FINAL_19_DATASET_REPORT.md) for per-dataset results and methodology notes.

## Quick Start (After Cloning)

```bash
git clone https://github.com/pavan271006/omni-neon.git
cd omni-neon
pip install -r requirements.txt huggingface_hub
python download_weights.py
```

- Works on **Windows, Linux, and macOS** via `run_omni.py` (the `Omni.exe` GUI is Windows-only).
- `download_weights.py` fetches the official **commercial-safe** weights (`Kumo-M/L`, `TabICLv2`, `TabSil-1.5`, `all-MiniLM-L6-v2`) directly from their upstream Hugging Face repos into `omni_v6/weights/simple/`.
- Run `python download_weights.py --research` for upstream instructions on obtaining non-commercial research weights (`TabPFN-3.5`, `Causilo 1.5`) directly from their authors.

## Modes

- **Fast:** Single-split GBDTs with cleaning and gated AutoFE/text.
- **Simple (Default):** All 3 model families using strictly commercial-safe weights (Apache-2.0, MIT, OpenMDW-1.1).
- **Research:** Adds isolated non-commercial research weights (`TabPFN-3.5`, `Causilo 1.5`).

## Repository Structure

```text
Omni.exe                  Windows x64 WPF desktop app
run_omni.py               CLI & desktop worker entrypoint
omni_v6/                  Core Python engine (cleaning, CV, models, blending, survival, GEAR)
app/                      Studio.dll, combine_tables.py, docs, examples, tests
docs/Omni-Neon-Guide.pdf  Full overview, benchmark & codebase walkthrough PDF
docs/FINAL_19_DATASET_REPORT.md
```

## Note on Offline Weights & Runtime

Pre-trained model weights (`omni_v6/weights/`, ~6.13 GiB) and the bundled offline Python runtime (`python_env/`) are excluded from this Git repository due to GitHub file size limits and upstream license terms (`tabpfn-v3.5` and `causilo` are non-commercial research-only). See [app/docs/LICENSE_AUDIT.txt](app/docs/LICENSE_AUDIT.txt) and [app/docs/THIRD_PARTY_NOTICES.txt](app/docs/THIRD_PARTY_NOTICES.txt) for details.
