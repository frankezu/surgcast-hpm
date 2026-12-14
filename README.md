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

- **Random Forest Regressor (`RFR`)**: short-term (`h ∈ {1, 7}` days, recursive `t-1` and observed `t-7` lags, 300 trees, max depth 23) and long-term (`h = 120` days, direct calendar + temperature model, 400 trees, max depth 28), fitted on OLS-detrended Box–Cox ($\lambda = 0.5$) residuals.
- **`SARIMAX`**: seasonal ARIMA with exogenous regressors selected via stepwise AIC on the first 60% training split (`SARIMAX(0,0,0)(2,0,0)[7]`), fitted on OLS-detrended Box–Cox ($\lambda = 0.5$) series.
- **Encoder–Decoder `LSTM` with Luong Attention**: 2-layer LSTM encoder, 1-layer LSTM decoder, multiplicative general attention (Luong et al., 2015), ELU dense head, Huber loss, cosine annealing with warm restarts, and Optuna hyperparameter search (40 TPE trials per split and horizon, 480 trials total).
- **`Ensemble`**: unweighted 50/50 average of `SARIMAX` and `LSTM` forecasts.
- **Naive baselines**: previous-day persistence and seasonal naive (repeating the last observed week).

### Experimental Protocol Summary

- **Expanding-window train/test splits**: `60%` (`876 / 585` days), `70%` (`1,022 / 439` days), `80%` (`1,168 / 293` days), and `90%` (`1,314 / 147` days).
- **Forecast horizons**: `h ∈ {1, 7, 120}` days evaluated over non-overlapping `h`-day blocks.
- **Contextual features**: day-of-week and month binary indicators, Chilean national holidays (`holidays`), and daily maximum temperature (`tmax`, El Tepual meteorological station `410005`, Dirección Meteorológica de Chile).
- **Metrics & statistical testing**: `MAE`, `RMSE`, `nRMSE`, weighted MAPE (`wMAPE`, primary metric), classical `MAPE` (for comparability), `R²`, and two-sided Diebold–Mariano tests with the Harvey–Leybourne–Newbold (`DM–HLN`) small-sample correction.

---

## Data Availability & Synthetic Dataset

- **Clinical confidentiality:** The raw hospital administrative records (`64,188` records across `86` fields; `61,967` performed interventions after excluding `2,221` suspended procedures) and the real daily intervention counts from Hospital Puerto Montt **cannot be shared publicly** due to patient/staff privacy and ethics restrictions.
- **Synthetic dataset provided:** `data/synthetic_data.csv` contains a **100% synthetic daily time series** (`1,461` rows, `25` columns matching the exact pipeline schema) created exclusively so reviewers and users can execute all notebooks end-to-end and verify code functionality. Running the notebooks on this synthetic file will **not** reproduce the numerical tables reported in the manuscript.
- **Official manuscript artifacts:** The aggregate metrics, selected SARIMAX specifications, Optuna-tuned LSTM hyperparameters, Diebold–Mariano test results, and baseline summaries reported in the paper are preserved as read-only reference files in `paper_results/` (no individual records or daily observed counts are included), alongside the original publication figures in `paper_results/figures/`. Running the notebooks writes new outputs to `results/`, `models/`, and `figures/` without overwriting the manuscript artifacts.

---

## Software & Hardware Environment

All experiments reported in the manuscript were executed on a remote headless Ubuntu server via `nbconvert`.

### Hardware & Operating System

| Component | Specification | Scope in Pipeline |
| --- | --- | --- |
| Operating System | `Ubuntu 26.04.1 LTS` (`7.0.0-30-generic x86_64`) | Full pipeline |
| CPU | `AMD Ryzen 9 5900X 12-Core Processor` (12 cores / 24 threads) | `02_rf`, `03_sarimax`, `05_ensemble`, `09_results` |
| System Memory (RAM) | `30 GiB` | Full pipeline |
| GPU | `NVIDIA GeForce RTX 3080` (`12,288 MiB` VRAM, driver `620.70.06`) | `04_lstm` (86.5 min total, 480 Optuna trials) |
| Python | `3.14.4` | Full pipeline |
| PyTorch / CUDA / cuDNN | `torch==2.15.0+cu132`, CUDA `13.2`, cuDNN `92600` (`9.26.0.51`) | `04_lstm` |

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
├── .gitattributes
├── .gitignore
├── CITATION.cff                     # Citation metadata (all authors)
├── LICENSE                          # MIT License (source code)
├── README.md                        # Documentation and environment specification
├── requirements.txt                 # Exact package versions from the paper environment
├── data/
│   ├── README.md                    # 25-column schema, DMC weather source, and data policy
│   └── synthetic_data.csv           # Synthetic daily dataset (1,461 rows) for verification
├── scripts/
│   ├── evaluation.py                # Shared splits, block origins, metrics, and DM-HLN test
│   └── plot_style.py                # Publication-ready Matplotlib/Latin Modern styling
├── notebooks/
│   ├── 02_rf.ipynb                  # Random Forest Regressor (short- and long-term)
│   ├── 03_sarimax.ipynb             # SARIMAX stepwise AIC selection & rolling evaluation
│   ├── 04_lstm.ipynb                # Encoder-Decoder LSTM + Luong attention + Optuna
│   ├── 05_ensemble.ipynb            # Simple 50/50 average of SARIMAX and LSTM
│   └── 09_results.ipynb             # Global tables, naive baselines, DM-HLN, and PDF figures
├── paper_results/                   # Official aggregate metrics, hyperparameters & PDF figures from main.tex
│   └── figures/                     # Original vector PDF figures published in main.tex
├── results/                         # Output directory for synthetic test runs
├── models/                          # Output directory for synthetic model artifacts
└── figures/                         # Output directory for PDF figures generated by code runs
```

### Mapping to Paper Sections, Tables & Figures

| File | Role in Paper |
| --- | --- |
| `scripts/evaluation.py` | Expanding splits, non-overlapping `h`-day origins, and evaluation metrics (`MAE`, `RMSE`, `nRMSE`, `wMAPE`, `MAPE`, `R²`, `DM–HLN`) |
| `scripts/plot_style.py` | Typography (Latin Modern), color palette, and vector PDF export helpers |
| `notebooks/02_rf.ipynb` | RFR baseline (`n_estimators` 300/400, `max_depth` 23/28) |
| `notebooks/03_sarimax.ipynb` | Stepwise AIC selection, residual diagnostics, and rolling state updates |
| `notebooks/04_lstm.ipynb` | Sequence-to-sequence LSTM with Luong attention and Optuna tuning |
| `notebooks/05_ensemble.ipynb` | Equal-weight ensemble (`0.5 * SARIMAX + 0.5 * LSTM`) |
| `notebooks/09_results.ipynb` | Results, Diebold–Mariano, naive-baseline and error-by-day-type tables, and result figures |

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
python scripts/plot_style.py --install-fonts
python scripts/plot_style.py --check
```

### 2. Run the Notebooks

All notebooks use relative paths from `notebooks/`. Open and run them in order using JupyterLab, VS Code, or `nbconvert`:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_rf.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 03_sarimax.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 04_lstm.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 05_ensemble.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 09_results.ipynb
```

> **Note:** On the reference RTX 3080 GPU, `04_lstm.ipynb` runs 480 Optuna trials (40 trials × 4 splits × 3 horizons) in ~86.5 minutes. For quick functional checks on CPU, reduce `N_TRIALS` and `N_EPOCHS` inside `notebooks/04_lstm.ipynb`.

---

## License

- **Source code** (`scripts/`, `notebooks/`): licensed under the **MIT License** — see [LICENSE](LICENSE).
- **Synthetic dataset and official manuscript artifacts** (`data/`, `paper_results/`): licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.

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
