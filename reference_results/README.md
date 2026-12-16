# Reference Results

This folder holds a summary of the official results reported in the manuscript, computed on the real (confidential) hospital series. The files are read-only references: running the notebooks on `data/synthetic_data.csv` writes new outputs to `outputs/results/` with the same file names, so a synthetic run can be compared one to one with the official values here.

No file in this folder contains daily observations or individual records; all values are aggregated over test sets.

| File | Content | Manuscript |
| --- | --- | --- |
| `metrics_tabular.csv` | MAE, RMSE, nRMSE, wMAPE, MAPE and R² for every model, horizon and training split | Table "Forecast accuracy by model and horizon" (means and standard deviations over the splits) and the appendix table "Forecast accuracy for every horizon, training split and model" |
| `parameter_settings.json` | Seeds and determinism flags, final RFR settings, selected SARIMAX order with its AIC and Ljung–Box p-values, and LSTM settings with the Optuna-selected hyperparameters for each split and horizon | Table "Final settings, inputs and target transformations of the forecasting models", the appendix table "LSTM settings selected for each training split and horizon", and Online Resource 1 |
| `calibration_bias.csv` | Mean error (forecast minus observed), in interventions per day and as a percentage of the test mean, its standard deviation over the splits, and the slope of the regression of observed on forecast values, for every model and horizon (means over the four splits) | Appendix table "Calibration of the forecasts by model and horizon"; recomputed by `src/calibration_bias.py` from the stored predictions |
| `figures/Fig1.pdf`–`figures/Fig9.pdf` | The nine figures of the manuscript, as submitted | Figures 1–9 |

The remaining tables of the manuscript (Diebold–Mariano tests, naive baselines and errors by type of day) are produced by `notebooks/05_results.ipynb`.

## License

The files in this folder are licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
