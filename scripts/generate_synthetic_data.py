#!/usr/bin/env python3
"""Generate a fully synthetic daily surgical-activity dataset.

This script builds a 100% synthetic daily time series from scratch, using only
parameters defined in this file. It does not read, import, or copy any real
data or external files. The dataset lets reviewers and users run the
forecasting pipeline end to end without exposing clinical records.

Generative model
----------------
The daily number of interventions is modelled as a product of simple,
interpretable factors::

    mean(t) = BASE_MEAN
              * (1 + ANNUAL_TREND) ** years_elapsed       # smooth growth
              * WEEKLY_FACTORS[weekday]                    # weekday pattern
              * holiday factor                             # national holidays
              * seasonal factor                            # austral summer dip
              * (1 + TMAX_COEF * (tmax - TMAX_MEAN))       # very weak effect

Counts are then drawn from a negative-binomial distribution to introduce
overdispersion, floored at ``MIN_INTERVENTIONS``, and converted to integers.

The daily maximum temperature follows an austral seasonal cycle (warmest in
late January, coldest in July) with Gaussian noise. The emergency-proportion
feature is drawn from a Beta distribution whose mean is higher on weekends and
national holidays.

All model parameters are named constants at the top of the file and were
chosen by design as plausible values, not fitted to any real data.

Usage
-----
    python scripts/generate_synthetic_data.py [--seed 42] [--output data/synthetic_data.csv]
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Calendar span
# ---------------------------------------------------------------------------
START_DATE = date(2021, 1, 1)
END_DATE = date(2024, 12, 31)
N_DAYS = 1461  # inclusive number of daily rows from START_DATE to END_DATE
DAYS_PER_YEAR = 365.25

# ---------------------------------------------------------------------------
# Intervention-count model
# ---------------------------------------------------------------------------
BASE_MEAN = 40.0            # baseline expected interventions on a regular weekday
ANNUAL_TREND = 0.03         # ~3% compound annual growth
WEEKLY_FACTORS = np.array(  # Monday .. Sunday
    [1.00, 1.02, 1.04, 1.03, 1.01, 0.35, 0.25],
    dtype=float,
)
HOLIDAY_FACTOR = 0.30       # multiplier applied on national holidays
SEASONAL_AMPLITUDE = 0.08   # mild annual cycle
SEASONAL_MIN_DOY = 15       # day-of-year of minimum activity (mid-January)
TMAX_COEF = 0.002           # very weak linear effect of temperature
DISPERSION_R = 12.0         # negative-binomial dispersion (smaller -> more spread)
MIN_INTERVENTIONS = 5       # hard floor applied to every daily count

# ---------------------------------------------------------------------------
# Maximum-temperature model
# ---------------------------------------------------------------------------
TMAX_MEAN = 15.0            # annual mean daily maximum temperature (deg C)
TMAX_AMPLITUDE = 6.0        # half of the annual peak-to-trough range
TMAX_PEAK_DOY = 25          # day-of-year of the warmest period (late January)
TMAX_NOISE = 2.5            # Gaussian noise standard deviation (deg C)
TMAX_FLOOR = 3.0            # plausible lower bound after clipping
TMAX_CEILING = 30.0         # plausible upper bound after clipping

# ---------------------------------------------------------------------------
# Emergency-proportion model
# ---------------------------------------------------------------------------
PROP_URG_WEEKDAY_MEAN = 0.30
PROP_URG_WEEKEND_MEAN = 0.75
PROP_CONCENTRATION = 12.0   # Beta concentration (larger -> less spread)

# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------
DAY_COLUMNS = [
    "dia_Lunes",
    "dia_Martes",
    "dia_Miércoles",
    "dia_Jueves",
    "dia_Viernes",
    "dia_Sábado",
    "dia_Domingo",
]
MONTH_COLUMNS = [
    "mes_Ene",
    "mes_Feb",
    "mes_Mar",
    "mes_Abr",
    "mes_May",
    "mes_Jun",
    "mes_Jul",
    "mes_Ago",
    "mes_Sep",
    "mes_Oct",
    "mes_Nov",
    "mes_Dic",
]
COLUMNS = (
    ["Fecha", "n_intervenciones"]
    + DAY_COLUMNS
    + MONTH_COLUMNS
    + ["festivo_chile", "año", "prop_urgencia", "tmax"]
)


def _national_holidays() -> holidays.HolidayBase:
    """Return Chilean national holidays for the covered years (no subdivision)."""
    return holidays.country_holidays(
        "CL", years=range(START_DATE.year, END_DATE.year + 1)
    )


def _build_tmax(rng: np.random.Generator, day_of_year: np.ndarray, n: int) -> np.ndarray:
    """Draw daily maximum temperatures following an austral seasonal cycle."""
    cycle = np.cos(2.0 * np.pi * (day_of_year - TMAX_PEAK_DOY) / DAYS_PER_YEAR)
    values = TMAX_MEAN + TMAX_AMPLITUDE * cycle + rng.normal(0.0, TMAX_NOISE, size=n)
    values = np.clip(values, TMAX_FLOOR, TMAX_CEILING)
    return np.round(values, 1)


def _build_counts(
    rng: np.random.Generator,
    n: int,
    day_of_year: np.ndarray,
    weekday: np.ndarray,
    festivo: np.ndarray,
    tmax: np.ndarray,
) -> np.ndarray:
    """Draw overdispersed daily intervention counts from the generative model."""
    years_elapsed = np.arange(n, dtype=float) / DAYS_PER_YEAR
    trend = np.power(1.0 + ANNUAL_TREND, years_elapsed)
    weekly = WEEKLY_FACTORS[weekday]
    holiday_mult = np.where(festivo == 1, HOLIDAY_FACTOR, 1.0)
    seasonal = 1.0 - SEASONAL_AMPLITUDE * np.cos(
        2.0 * np.pi * (day_of_year - SEASONAL_MIN_DOY) / DAYS_PER_YEAR
    )
    temperature_mult = 1.0 + TMAX_COEF * (tmax - TMAX_MEAN)

    mu = BASE_MEAN * trend * weekly * holiday_mult * seasonal * temperature_mult
    mu = np.maximum(mu, 1.0)
    p = DISPERSION_R / (DISPERSION_R + mu)
    counts = rng.negative_binomial(DISPERSION_R, p)
    return np.maximum(counts, MIN_INTERVENTIONS).astype(int)


def _build_prop_urgencia(
    rng: np.random.Generator, weekday: np.ndarray, festivo: np.ndarray
) -> np.ndarray:
    """Draw the emergency proportion from a row-specific Beta distribution."""
    is_weekend = np.isin(weekday, (5, 6))
    high = is_weekend | (festivo == 1)
    mean = np.where(high, PROP_URG_WEEKEND_MEAN, PROP_URG_WEEKDAY_MEAN)
    alpha = mean * PROP_CONCENTRATION
    beta = (1.0 - mean) * PROP_CONCENTRATION
    values = rng.beta(alpha, beta)
    values = np.clip(values, 0.0, 1.0)
    return np.round(values, 4)


def build_dataset(seed: int = 42) -> pd.DataFrame:
    """Build the synthetic dataset and return it as a DataFrame."""
    rng = np.random.default_rng(seed)

    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    n = len(dates)
    day_of_year = dates.day_of_year.to_numpy().astype(float)
    weekday = dates.day_of_week.to_numpy().astype(int)
    month = dates.month.to_numpy().astype(int)
    year = dates.year.to_numpy().astype(int)

    holiday_calendar = _national_holidays()
    festivo = np.array(
        [1 if d in holiday_calendar else 0 for d in dates.date],
        dtype=int,
    )

    tmax = _build_tmax(rng, day_of_year, n)
    counts = _build_counts(rng, n, day_of_year, weekday, festivo, tmax)
    prop_urgencia = _build_prop_urgencia(rng, weekday, festivo)

    data = {
        "Fecha": dates.strftime("%Y-%m-%d"),
        "n_intervenciones": counts,
    }
    for idx, name in enumerate(DAY_COLUMNS):
        data[name] = (weekday == idx).astype(int)
    for idx, name in enumerate(MONTH_COLUMNS):
        data[name] = (month == idx + 1).astype(int)
    data["festivo_chile"] = festivo
    data["año"] = year
    data["prop_urgencia"] = prop_urgencia
    data["tmax"] = tmax

    return pd.DataFrame(data, columns=COLUMNS)


def validate(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` if the synthetic dataset violates the contract."""
    if len(df) != N_DAYS:
        raise ValueError(f"expected {N_DAYS} rows, got {len(df)}")
    if list(df.columns) != COLUMNS:
        raise ValueError("column names or order do not match the expected schema")

    fecha = pd.to_datetime(df["Fecha"], format="%Y-%m-%d")
    expected = pd.date_range(START_DATE, END_DATE, freq="D")
    if not np.array_equal(fecha.to_numpy(), expected.to_numpy()):
        raise ValueError("dates are not consecutive from START_DATE to END_DATE")

    if not (df[DAY_COLUMNS].sum(axis=1) == 1).all():
        raise ValueError("day-of-week one-hot columns must sum to 1 per row")
    if not (df[MONTH_COLUMNS].sum(axis=1) == 1).all():
        raise ValueError("month one-hot columns must sum to 1 per row")

    if not pd.api.types.is_integer_dtype(df["n_intervenciones"]):
        raise ValueError("n_intervenciones must be an integer column")
    if not (df["n_intervenciones"] >= MIN_INTERVENTIONS).all():
        raise ValueError(f"n_intervenciones must be >= {MIN_INTERVENTIONS}")

    if not df["prop_urgencia"].between(0.0, 1.0).all():
        raise ValueError("prop_urgencia must lie in [0, 1]")
    if not np.isfinite(df["tmax"].to_numpy()).all():
        raise ValueError("tmax must be finite")
    if not np.array_equal(df["año"].to_numpy(), fecha.dt.year.to_numpy()):
        raise ValueError("año must match the calendar year of Fecha")

    holiday_calendar = _national_holidays()
    expected_festivo = np.array(
        [1 if d in holiday_calendar else 0 for d in fecha.dt.date],
        dtype=int,
    )
    if not np.array_equal(df["festivo_chile"].to_numpy(), expected_festivo):
        raise ValueError("festivo_chile must match the national holiday calendar")


def _summarize(df: pd.DataFrame, output_path: Path) -> None:
    counts = df["n_intervenciones"]
    print(f"Rows: {len(df)}")
    print(f"Date range: {df['Fecha'].iloc[0]} to {df['Fecha'].iloc[-1]}")
    print(f"n_intervenciones: mean={counts.mean():.2f}, min={int(counts.min())}")
    print(f"Output: {output_path}")


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, build the dataset, validate it, and write the CSV."""
    parser = argparse.ArgumentParser(
        description="Generate a fully synthetic daily surgical-activity dataset."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="random seed (default: 42)"
    )
    parser.add_argument(
        "--output",
        default="data/synthetic_data.csv",
        help=(
            "output CSV path, relative to the repository root "
            "(default: data/synthetic_data.csv)"
        ),
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = repo_root / output_path

    df = build_dataset(seed=args.seed)
    validate(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8", lineterminator="\n")
    _summarize(df, output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
