"""Calibration of the point forecasts (appendix table "Calibration of the forecasts").

For each model and horizon, over the test days common to the four models (the
same days as the accuracy table), computes the mean error (forecast minus
observed), that error as a percentage of the test mean, and the slope of the
regression of observed on forecast values, averaged over the 60/70/80/90 %
splits. Reads outputs/models/<model>/pred_h{h}d_split{s}.npz, written by the
notebooks.

Usage (from the repository root): python src/calibration_bias.py
Writes outputs/results/calibration_bias.csv. On the synthetic data the values
differ from the manuscript; the official ones are in
reference_results/calibration_bias.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["rf", "sarimax", "lstm", "ensemble"]
rows = []
for h in (1, 7, 120):
    for split in (60, 70, 80, 90):
        preds = {m: np.load(ROOT / "outputs" / "models" / m / f"pred_h{h}d_split{split}.npz") for m in MODELS}
        common = set(preds[MODELS[0]]["indices"])
        for p in preds.values():
            common &= set(p["indices"])
        common = np.array(sorted(common))
        for m, p in preds.items():
            sel = np.isin(p["indices"], common)
            y, f = p["y_real"][sel], p["y_pred"][sel]
            err = f - y
            rows.append({"model": m, "horizon": h, "split": split, "n": int(sel.sum()),
                         "mae": np.abs(err).mean(), "mean_error": err.mean(),
                         "mean_error_pct": 100 * err.mean() / y.mean(),
                         "slope": np.polyfit(f, y, 1)[0]})
df = pd.DataFrame(rows)
summary = (df.groupby(["horizon", "model"], sort=False)
             .agg(mae=("mae", "mean"), mean_error=("mean_error", "mean"),
                  mean_error_sd=("mean_error", "std"), mean_error_pct=("mean_error_pct", "mean"),
                  slope=("slope", "mean"))
             .reset_index())
out = ROOT / "outputs" / "results" / "calibration_bias.csv"
out.parent.mkdir(parents=True, exist_ok=True)
summary.to_csv(out, index=False, float_format="%.4f")
print(summary.round(2).to_string(index=False))
print(f"\nSaved to {out.relative_to(ROOT).as_posix()}")
