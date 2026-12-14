# Dataset Documentation & Data Availability

## Data Availability Statement

The raw administrative surgical records from the central operating theatre of **Hospital Puerto Montt** (`64,188` records across `86` clinical and operational fields between 1 January 2021 and 31 December 2024; `61,967` performed interventions after excluding `2,221` suspended procedures) and the resulting real daily surgical counts **are not publicly available** due to patient and clinical-staff confidentiality and institutional ethics restrictions.

To allow full functional verification of the forecasting pipeline without exposing protected health information, this repository uses a **100% synthetic daily dataset** stored at `data/synthetic_data.csv` matching the exact 25-column schema described below. Because the series is synthetic, running the notebooks on it verifies code execution and pipeline integrity rather than reproducing the exact numerical tables reported in the manuscript.

## Public Weather Source

Daily maximum ambient temperature (`tmax`, °C) in the original study comes from the public historical records of the **Dirección Meteorológica de Chile (DMC)**, **El Tepual** station (Puerto Montt, station code `410005`), spanning `2021-01-01` to `2024-12-31` with zero missing values.

## Expected Schema (`data/synthetic_data.csv`)

`1,461` consecutive daily rows from `2021-01-01` to `2024-12-31`, `25` columns:

| Column | Type | Description |
| --- | --- | --- |
| `Fecha` | `string` (`YYYY-MM-DD`) | Calendar date (index in modeling notebooks) |
| `n_intervenciones` | `int` | Total daily surgical interventions performed (emergency + elective; strictly positive) |
| `dia_Lunes` … `dia_Domingo` | `int` (`0`/`1`) | Seven binary day-of-week indicators (Monday–Sunday) |
| `mes_Ene` … `mes_Dic` | `int` (`0`/`1`) | Twelve binary month indicators (January–December) |
| `festivo_chile` | `int` (`0`/`1`) | Chilean national holiday indicator (`holidays` library; excludes regional/local holidays) |
| `año` | `int` | Calendar year (`2021`–`2024`, not used as a model predictor) |
| `prop_urgencia` | `float` | Daily share of emergency interventions in `[0, 1]` (descriptive metadata, not used as a predictor) |
| `tmax` | `float` | Daily maximum temperature (°C) |

## License

The synthetic dataset and documentation in `data/` are licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
