# Beyond the Emergency Department: Adapting an LSTM–SARIMAX Framework to Forecast Daily Surgical Activity in a Chilean Public Hospital

[![License: MIT (Code)](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20%26%20Results-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.14.4](https://img.shields.io/badge/Python-3.14.4-3776AB.svg)](requirements.txt)
[![PyTorch 2.15.0+cu132](https://img.shields.io/badge/PyTorch-2.15.0%2Bcu132-EE4C2C.svg)](requirements.txt)

Official code and reproducibility repository for the manuscript:

> **Beyond the Emergency Department: Adapting an LSTM–SARIMAX Framework to Forecast Daily Surgical Activity in a Chilean Public Hospital**  
> Marcelo Becerra-Rozas<sup>1,2,\*</sup>, Hugo Palomino<sup>1</sup>, Franco Bernal<sup>1</sup>, Ariel Leiva<sup>1</sup>, Bady Gana<sup>1,2</sup>, Juan Zamora<sup>3</sup>, José J. Caro-Miranda<sup>4,5</sup>, Alberto Garcés-Jiménez<sup>6,7</sup>, José Manuel Gómez-Pulido<sup>6,7</sup>

<sup>1</sup> Escuela de Ingeniería Informática, Pontificia Universidad Católica de Valparaíso, Chile  
<sup>2</sup> Center for Interdisciplinary Research in Biomedicine, Biotechnology and Well-Being (CID3B), Pontificia Universidad Católica de Valparaíso, Chile  
<sup>3</sup> Instituto de Estadística, Pontificia Universidad Católica de Valparaíso, Chile  
<sup>4</sup> Escuela de Medicina, Universidad San Sebastián, Puerto Montt, Chile  
<sup>5</sup> Unidad de Epidemiología, Hospital Puerto Montt, Puerto Montt, Chile  
<sup>6</sup> Health Computing and Intelligent Systems Research Group (HCIS), Department of Computer Science, Universidad de Alcalá, Spain  
<sup>7</sup> Ramón y Cajal Health Research Institute (IRYCIS), Madrid, Spain  
<sup>\*</sup> Corresponding author: `marcelo.becerra@pucv.cl`

---

## Overview

This repository implements an adaptation of the emergency-department forecasting framework introduced by Garcés-Jiménez et al. (2026) to **total daily surgical activity (emergency and elective interventions)** in the central operating theatre of Hospital Puerto Montt (Los Lagos Region, southern Chile) over **1,461 consecutive days** (1 January 2021 – 31 December 2024).

Four forecasting approaches and two naive baselines are evaluated under a common leakage-free protocol:

- **Random Forest Regressor (`RFR`)**: short-term (`h ∈ {1, 7}` days, lags `t-1` and `t-7`, with `t-1` filled recursively at `h = 7`; 300 trees, max depth 23) and long-term (`h = 120` days, no lags, calendar variables and temperature only; 400 trees, max depth 28), fitted on the OLS-detrended Box–Cox ($\lambda = 0.5$) series.
- **`SARIMAX`**: seasonal ARIMA with the same exogenous variables, order `SARIMAX(0,0,0)(2,0,0)[7]` selected by a stepwise AIC search on the first 60% of the series, fitted on the OLS-detrended Box–Cox ($\lambda = 0.5$) series; during evaluation its state is updated with each observed block without re-estimating its parameters.
- **Encoder–Decoder `LSTM` with Luong Attention**: 2-layer LSTM encoder reading 30, 42 or 180 past days for `h = 1, 7, 120`, 1-layer LSTM decoder, multiplicative general attention (Luong et al., 2015), ELU dense head, Huber loss, cosine annealing with warm restarts, and Optuna hyperparameter search (40 TPE trials per split and horizon on the last 20% of each training set, 480 trials total), followed by retraining on the full training set.
- **`Ensemble`**: unweighted 50/50 average of `SARIMAX` and `LSTM` forecasts.
- **Naive baselines**: previous-day persistence and seasonal naive (repeating the last observed week).

### Experimental Protocol Summary

- **Expanding-window train/test splits**: `60%` (`876 / 585` days), `70%` (`1,022 / 439` days), `80%` (`1,168 / 293` days), and `90%` (`1,314 / 147` days).
- **Forecast horizons**: `h ∈ {1, 7, 120}` days evaluated over non-overlapping `h`-day blocks.
- **Contextual features**: day-of-week and month binary indicators, Chilean national holidays (`holidays`, excluding regional and local holidays), and the observed daily maximum temperature (`tmax`, El Tepual meteorological station `410005`, Dirección Meteorológica de Chile).
- **Metrics & statistical testing**: `MAE`, `RMSE`, `nRMSE`, weighted MAPE (`wMAPE`, primary metric), classical `MAPE` (for comparability), `R²`, and two-sided Diebold–Mariano tests with the Harvey–Leybourne–Newbold (`DM–HLN`) small-sample correction.

---

## Data Availability & Synthetic Dataset

- **Clinical confidentiality:** The raw hospital administrative records (`64,188` records across `89` fields; `61,967` performed interventions after excluding `2,221` suspended procedures) and the real daily intervention counts from Hospital Puerto Montt **cannot be shared publicly** due to patient/staff privacy and ethics restrictions.
- **Synthetic dataset provided:** `data/synthetic_data.csv` contains a **100% synthetic daily time series** (`1,461` rows, `25` columns matching the exact pipeline schema) created exclusively so reviewers and users can execute all notebooks end-to-end and verify code functionality. Running the notebooks on this synthetic file will **not** reproduce the numerical tables reported in the manuscript.
- **Official manuscript artifacts:** A summary of the official results, with the per-split accuracy metrics and the final model settings (including the selected SARIMAX order and the Optuna-tuned LSTM hyperparameters), is preserved as read-only reference files in `reference_results/` (no individual records or daily observed counts are included). Running the notebooks writes new outputs to `outputs/results/`, `outputs/models/`, and `outputs/figures/` without overwriting the manuscript artifacts.

---

## Software & Hardware Environment

All experiments reported in the manuscript were executed as Jupyter notebooks with `nbconvert` on a remote Ubuntu server accessed via SSH (Online Resource 1).

### Hardware & Operating System

| Component | Specification | Scope in Pipeline |
| --- | --- | --- |
| Operating System | `Ubuntu 26.04.1 LTS` (`7.0.0-30-generic x86_64`) | Full pipeline |
| CPU | `AMD Ryzen 9 5900X 12-Core Processor` (12 cores / 24 threads) | `01_rf`, `02_sarimax`, `04_ensemble`, `05_results` |
| System Memory (RAM) | `30 GiB` | Full pipeline |
| GPU | `NVIDIA GeForce RTX 3080` (`12,288 MiB` VRAM, driver `620.70.06`) | `03_lstm` (86.5 min total, 480 Optuna trials) |
| Python | `3.14.4` | Full pipeline |
| PyTorch / CUDA / cuDNN | `torch==2.15.0+cu132`, CUDA `13.2`, cuDNN `92600` (`9.26.0.51`) | `03_lstm` |

### Python Library Versions

Exact versions recorded from the experimental virtual environment (listed in [requirements.txt](requirements.txt)):

| Package | Version | Purpose |
| --- | --- | --- |
| `numpy` | `2.5.5` | Array operations and numerical computing |
| `pandas` | `3.1.2` | Time-series indexing and tabular aggregation |
| `scipy` | `1.18.1` | Box–Cox transform and Student-*t* `DM–HLN` p-values |
| `scikit-learn` | `1.9.1` | `RandomForestRegressor` and `MinMaxScaler` |
| `statsmodels` | `0.15.0` | `SARIMAX`, OLS detrending, ADF/KPSS, Ljung–Box |
| `pmdarima` | `2.1.1` | Stepwise AIC order selection (`auto_arima`) |
| `torch` | `2.15.0+cu132` | Encoder–Decoder LSTM with Luong attention |
| `optuna` | `5.1.0` | Hyperparameter search (`TPESampler`, `MedianPruner`) |
| `holidays` | `0.110` | Chilean national holiday calendar indicators |
| `matplotlib` | `3.11.2` | Vector PDF figure generation |
| `seaborn` | `0.13.2` | Statistical visualizations |
| `joblib` | `1.6.0` | Model serialization |
| `tqdm` | `4.70.1` | Training progress reporting |
| `ipykernel` | `7.4.0` | Jupyter kernel execution |
| `nbclient` | `0.11.0` | Headless notebook execution client |
| `nbconvert` | `7.17.2` | Batch notebook execution |

### Reproducibility & Determinism

Every modeling notebook fixes random seed `42` across Python (`PYTHONHASHSEED`, `random`), `numpy`, `torch` (CPU and CUDA), `DataLoader` (`worker_init_fn` + `torch.Generator`), `RandomForestRegressor(random_state=42)`, and Optuna (`TPESampler(seed=42)`), with deterministic cuDNN enabled (`torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`).

---

## Repository Structure

```text
surgcast-hpm/
├── .github/workflows/smoke-test.yml # CI: runs notebooks 01-05 on the synthetic data
├── .gitattributes
├── .gitignore
├── CITATION.cff                     # Citation metadata (all authors)
├── LICENSE                          # MIT License (source code)
├── README.md                        # Documentation and environment specification
├── requirements.txt                 # Exact package versions from the paper environment
├── data/
│   ├── README.md                    # 25-column schema, DMC weather source, and data policy
│   └── synthetic_data.csv           # Synthetic daily dataset (1,461 rows) for verification
├── src/
│   ├── evaluation.py                # Shared splits, block origins, metrics, and DM-HLN test
│   ├── plot_style.py                # Publication-ready Matplotlib/Latin Modern styling
│   ├── generate_synthetic_data.py   # Deterministic generator of data/synthetic_data.csv
│   └── smoke_notebooks.py           # Runs notebooks 01-05 with a reduced budget (CI smoke test)
├── notebooks/
│   ├── 01_rf.ipynb                  # Random Forest Regressor (short- and long-term)
│   ├── 02_sarimax.ipynb             # SARIMAX stepwise AIC selection & rolling evaluation
│   ├── 03_lstm.ipynb                # Encoder-Decoder LSTM + Luong attention + Optuna
│   ├── 04_ensemble.ipynb            # Simple 50/50 average of SARIMAX and LSTM
│   └── 05_results.ipynb             # Global tables, naive baselines, DM-HLN, and PDF figures
├── reference_results/               # Summary of the official results reported in the manuscript
│   ├── README.md                    # What each file contains and where it appears in the paper
│   ├── metrics_tabular.csv          # Accuracy metrics by model, horizon and training split
│   └── parameter_settings.json      # Final settings of the RFR, SARIMAX and LSTM
└── outputs/                         # Everything generated by running the notebooks on the synthetic data
    ├── results/                     # Metrics and tables from synthetic test runs
    ├── models/                      # Synthetic model artifacts
    └── figures/                     # PDF figures generated by code runs
```

### Mapping to Paper Sections, Tables & Figures

| File | Role in Paper |
| --- | --- |
| `src/evaluation.py` | Expanding splits, non-overlapping `h`-day origins, and evaluation metrics (`MAE`, `RMSE`, `nRMSE`, `wMAPE`, `MAPE`, `R²`, `DM–HLN`) |
| `src/plot_style.py` | Typography (Latin Modern), color palette, and vector PDF export helpers |
| `notebooks/01_rf.ipynb` | RFR baseline (`n_estimators` 300/400, `max_depth` 23/28) |
| `notebooks/02_sarimax.ipynb` | Stepwise AIC selection, residual diagnostics, and rolling state updates |
| `notebooks/03_lstm.ipynb` | Sequence-to-sequence LSTM with Luong attention and Optuna tuning |
| `notebooks/04_ensemble.ipynb` | Equal-weight ensemble (`0.5 * SARIMAX + 0.5 * LSTM`) |
| `notebooks/05_results.ipynb` | Results, Diebold–Mariano, naive-baseline and error-by-day-type tables, and result figures |

---

## Installation & Usage

### 1. Create the Python Environment

On Linux with an NVIDIA GPU (matching the paper environment):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel
pip install -r requirements.txt
```

On CPU-only machines (or Windows/macOS without CUDA 13.2), install `torch==2.15.0` from the standard PyPI index instead of `+cu132`, and then install the remaining packages in [requirements.txt](requirements.txt).

*(Optional)* Install Latin Modern fonts for Matplotlib so generated PDF figures match the LaTeX document typography:

```bash
python src/plot_style.py --install-fonts
python src/plot_style.py --check
```

### 2. Run the Notebooks

All notebooks use relative paths from `notebooks/`. Open and run them in order using JupyterLab, VS Code, or `nbconvert`:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 01_rf.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_sarimax.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 03_lstm.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 04_ensemble.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 05_results.ipynb
```

### 3. Expected Results on the Synthetic Data

- The notebooks run end-to-end on `data/synthetic_data.csv`, but the metrics, tables and figures they write to `outputs/` **do not reproduce** the values reported in the manuscript, because the synthetic series does not contain the real daily counts. The official results are summarized in [`reference_results/`](reference_results/).
- The `Run summary` cell of `03_lstm.ipynb` compares the R² of the LSTM with thresholds set for the real hospital series. On the synthetic data it prints `WARN`; the tag is informational and does not stop the pipeline.

### 4. Runtime and Quick Run

On the reference RTX 3080 GPU, `03_lstm.ipynb` runs 480 Optuna trials (40 trials × 4 splits × 3 horizons) in ~86.5 minutes. On a CPU-only machine the same search takes roughly 3–4 hours on a 4-core CPU (estimated from a partial run; the exact time depends on the processor).

For a quick functional check, run the reduced version used by the CI workflow from the repository root:

```bash
python src/smoke_notebooks.py
```

It executes notebooks `01`–`05` in order with `N_TRIALS = 2`, `N_EPOCHS = 2` and `PATIENCE = 1` (set `SMOKE_N_TRIALS`, `SMOKE_N_EPOCHS` and `SMOKE_PATIENCE` to change them) and takes about 5 minutes on a 4-core CPU. The executed notebooks, with their outputs and the reduced budget, are saved over the files in `notebooks/`; restore them afterwards with `git checkout -- notebooks/`.

---

## License

- **Source code** (`src/`, `notebooks/`): licensed under the **MIT License** — see [LICENSE](LICENSE).
- **Synthetic dataset and official manuscript artifacts** (`data/`, `reference_results/`): licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.

---

## Citation

If you use this code or the adapted forecasting protocol, please cite our work (see also [CITATION.cff](CITATION.cff)):

```bibtex
@article{becerrarozas2026surgical,
  title   = {Beyond the Emergency Department: Adapting an {LSTM}--{SARIMAX} Framework to Forecast Daily Surgical Activity in a Chilean Public Hospital},
  author  = {Becerra-Rozas, Marcelo and Palomino, Hugo and Bernal, Franco and Leiva, Ariel and Gana, Bady and Zamora, Juan and Caro-Miranda, Jos{\'e} J. and Garc{\'e}s-Jim{\'e}nez, Alberto and G{\'o}mez-Pulido, Jos{\'e} Manuel},
  year    = {2026},
  note    = {Manuscript under review}
}
```
