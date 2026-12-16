"""Shared evaluation protocol and metrics for the forecasting notebooks.

This module is an importable library used by the notebooks. Importing it has
no side effects: it does not read data, print, or write files.

It reproduces the evaluation code of the manuscript run: splits, block
origins, metric formulas and the DM-HLN test give the same numbers, and
predictions/metrics are stored in the same format.

It provides:

* Data loading for the synthetic daily dataset (``data/synthetic_data.csv``),
  resolved relative to the repository root so it works from any working
  directory.
* Expanding-window train/test splits without information leakage, plus the
  fixed-fraction splits (60/70/80/90 %), the validation block (last 20 % of
  each training set) and the non-overlapping ``h``-day block origins described
  in the manuscript.
* Point-forecast metrics (MAE, RMSE, nRMSE, wMAPE, MAPE, R^2), all with the
  signature ``f(y_true, y_pred)`` and vectorized with NumPy.
* The Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample
  correction (DM-HLN) for comparing two forecasts of the same series.
* Storage of test/validation predictions (``outputs/models/<model>/*.npz``) and
  of the per-split metrics (``{horizon: {metric: [one value per split]}}``).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator, Sequence, Sized
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

__all__ = [
    "REPO_ROOT",
    "DEFAULT_DATA_PATH",
    "MODELS_DIR",
    "RESULTS_DIR",
    "DATE_COLUMN",
    "TARGET_COLUMN",
    "PAPER_TRAIN_FRACTIONS",
    "PAPER_SPLITS",
    "PAPER_HORIZONS",
    "HORIZONS",
    "SPLITS",
    "METRICS",
    "VALIDATION_FRACTION",
    "load_data",
    "expanding_window_splits",
    "fraction_split",
    "split_point",
    "validation_start",
    "block_origins",
    "mae",
    "rmse",
    "nrmse",
    "wmape",
    "mape",
    "r2",
    "compute_all_metrics",
    "forecast_metrics",
    "DMResult",
    "diebold_mariano_hln",
    "new_metrics_store",
    "append_metrics",
    "format_metrics",
    "prediction_path",
    "date_positions",
    "save_predictions",
    "load_predictions",
    "metrics_from_predictions",
]

# ===========================================================================
# PATHS AND DATASET SCHEMA
# ===========================================================================
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH: Path = REPO_ROOT / "data" / "synthetic_data.csv"
MODELS_DIR: Path = REPO_ROOT / "outputs" / "models"
RESULTS_DIR: Path = REPO_ROOT / "outputs" / "results"
DATE_COLUMN: str = "Fecha"
TARGET_COLUMN: str = "n_intervenciones"

# ===========================================================================
# PROTOCOL CONSTANTS REPORTED IN THE MANUSCRIPT
# ===========================================================================
PAPER_TRAIN_FRACTIONS: tuple[float, ...] = (0.6, 0.7, 0.8, 0.9)
PAPER_SPLITS: tuple[int, ...] = (60, 70, 80, 90)  # same splits, in percent
PAPER_HORIZONS: tuple[int, ...] = (1, 7, 120)

# Names used by the notebooks.
HORIZONS: tuple[int, ...] = PAPER_HORIZONS
SPLITS: tuple[int, ...] = PAPER_SPLITS

#: Keys of the per-split metrics store (lowercase, as in ``outputs/results/*.json``).
#: nRMSE, wMAPE and MAPE are stored as fractions, not percentages.
METRICS: tuple[str, ...] = ("mae", "rmse", "r2", "mape", "nrmse", "wmape")

#: Fraction of each training set (its most recent part) held out as the
#: validation block: hyperparameter search and ensemble weights.
VALIDATION_FRACTION: float = 0.20

ArrayLike = npt.ArrayLike
IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]


# ===========================================================================
# DATA LOADING
# ===========================================================================
def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the daily dataset, parse dates and sort it chronologically.

    Parameters
    ----------
    path:
        CSV file to read. Defaults to ``data/synthetic_data.csv`` resolved
        relative to the repository root. Relative paths are interpreted
        relative to the repository root as well.

    Returns
    -------
    pandas.DataFrame
        The dataset with ``DATE_COLUMN`` parsed as ``datetime64``, rows sorted
        by date and a fresh ``RangeIndex`` (the date is kept as a column).

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the date or target column is missing, or dates are duplicated.
    """
    csv_path = DEFAULT_DATA_PATH if path is None else Path(path)
    if not csv_path.is_absolute():
        csv_path = REPO_ROOT / csv_path
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    for column in (DATE_COLUMN, TARGET_COLUMN):
        if column not in df.columns:
            raise ValueError(f"Required column {column!r} is missing from {csv_path.name}.")

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN])
    if df[DATE_COLUMN].duplicated().any():
        raise ValueError(f"Duplicated dates found in column {DATE_COLUMN!r}.")
    return df.sort_values(DATE_COLUMN, kind="mergesort").reset_index(drop=True)


# ===========================================================================
# SPLITS
# ===========================================================================
def _as_length(data: int | Sized) -> int:
    """Return the number of samples given either an integer or a sized object."""
    if isinstance(data, (int, np.integer)) and not isinstance(data, bool):
        n = int(data)
    elif isinstance(data, Sized):
        n = len(data)
    else:
        raise TypeError(
            "Expected an integer number of samples or a sized object "
            "(array, Series, DataFrame)."
        )
    if n <= 0:
        raise ValueError(f"The series must contain at least one observation, got {n}.")
    return n


def _check_positive_int(value: object, name: str) -> int:
    """Validate that ``value`` is a strictly positive integer and return it."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}.")
    return int(value)


def expanding_window_splits(
    data: int | Sized,
    min_train_size: int | None = None,
    horizon: int = 7,
    step: int | None = None,
    n_splits: int | None = None,
) -> Iterator[tuple[IntArray, IntArray]]:
    """Generate expanding-window (anchored) train/test index splits.

    Split ``k`` (0-based) uses the forecast origin
    ``origin_k = min_train_size + k * step``::

        train = [0, origin_k)
        test  = [origin_k, origin_k + horizon)

    The training window always starts at index 0 and grows by ``step`` at each
    split, and every training index is strictly smaller than every test index
    (no look-ahead leakage). Because ``step >= horizon`` is enforced, the test
    blocks of different splits never overlap. Only complete test blocks of
    length ``horizon`` are produced.

    Parameters
    ----------
    data:
        Number of observations, or any sized object (array, Series, DataFrame)
        whose length is used.
    min_train_size:
        Size of the first training window. Defaults to ``floor(0.6 * n)``,
        matching the first training split of the manuscript.
    horizon:
        Length of each test block (forecast horizon, in days). Default 7.
    step:
        Distance between consecutive forecast origins. Defaults to ``horizon``
        (contiguous, non-overlapping test blocks). Must be ``>= horizon``.
    n_splits:
        Number of splits to produce, counted from the first origin. Defaults
        to ``None``, which yields every complete split that fits in the series.

    Yields
    ------
    tuple of numpy.ndarray
        ``(train_idx, test_idx)`` integer position arrays.

    Raises
    ------
    TypeError, ValueError
        If parameters are not positive integers, if ``step < horizon``, if the
        series is too short for one split, or if ``n_splits`` exceeds the
        number of splits that fit.
    """
    n = _as_length(data)
    if min_train_size is None:
        min_train_size = int(math.floor(0.6 * n))
    min_train_size = _check_positive_int(min_train_size, "min_train_size")
    horizon = _check_positive_int(horizon, "horizon")
    step = horizon if step is None else _check_positive_int(step, "step")
    if step < horizon:
        raise ValueError(
            f"step ({step}) must be >= horizon ({horizon}) so that test blocks do not overlap."
        )
    if min_train_size + horizon > n:
        raise ValueError(
            f"Series too short: {n} observations cannot hold a training window of "
            f"{min_train_size} plus a test block of {horizon}."
        )

    max_splits = (n - min_train_size - horizon) // step + 1
    if n_splits is None:
        n_splits = max_splits
    else:
        n_splits = _check_positive_int(n_splits, "n_splits")
        if n_splits > max_splits:
            raise ValueError(
                f"Requested n_splits={n_splits}, but only {max_splits} complete split(s) "
                f"fit in {n} observations with min_train_size={min_train_size}, "
                f"horizon={horizon}, step={step}."
            )

    for k in range(n_splits):
        origin = min_train_size + k * step
        train_idx = np.arange(0, origin, dtype=np.int64)
        test_idx = np.arange(origin, origin + horizon, dtype=np.int64)
        yield train_idx, test_idx


def fraction_split(data: int | Sized, train_fraction: float) -> tuple[IntArray, IntArray]:
    """Split a series chronologically into a training and a test segment.

    The training segment holds the first ``floor(train_fraction * n)``
    observations and the test segment holds the rest. With the 1,461-day
    series, the manuscript fractions in ``PAPER_TRAIN_FRACTIONS`` give
    876/585, 1,022/439, 1,168/293 and 1,314/147 days.

    Parameters
    ----------
    data:
        Number of observations, or any sized object whose length is used.
    train_fraction:
        Fraction of observations used for training, strictly between 0 and 1.

    Returns
    -------
    tuple of numpy.ndarray
        ``(train_idx, test_idx)`` integer position arrays.

    Raises
    ------
    ValueError
        If the fraction is outside ``(0, 1)`` or leaves an empty segment.
    """
    n = _as_length(data)
    if not 0.0 < float(train_fraction) < 1.0:
        raise ValueError(f"train_fraction must be strictly between 0 and 1, got {train_fraction}.")
    n_train = int(math.floor(float(train_fraction) * n))
    if n_train == 0 or n_train == n:
        raise ValueError(
            f"train_fraction={train_fraction} leaves an empty training or test segment for n={n}."
        )
    return np.arange(0, n_train, dtype=np.int64), np.arange(n_train, n, dtype=np.int64)


def split_point(n: int, pct: int) -> int:
    """First test position of the ``pct`` % training split.

    Integer version of :func:`fraction_split` used by the notebooks:
    ``split_point(1461, 60) == 876``. Training is ``[0, cut)`` and testing is
    ``[cut, n)``.
    """
    n = _check_positive_int(n, "n")
    pct = _check_positive_int(pct, "pct")
    if pct >= 100:
        raise ValueError(f"pct must be between 1 and 99, got {pct}.")
    return n * pct // 100


def validation_start(cut: int) -> int:
    """First position of the validation block: the last 20 % of ``[0, cut)``.

    Any choice made before testing (hyperparameters, model orders, ensemble
    weights) must use only ``[validation_start(cut), cut)`` as hold-out data.
    """
    cut = _check_positive_int(cut, "cut")
    return cut - int(round(VALIDATION_FRACTION * cut))


def block_origins(
    n_train: int,
    n_samples: int,
    horizon: int,
    include_partial: bool = False,
) -> IntArray:
    """Return the forecast origins of non-overlapping ``horizon``-day test blocks.

    Origins are ``n_train, n_train + horizon, n_train + 2 * horizon, ...``;
    the block starting at origin ``o`` covers ``[o, o + horizon)``. Each block
    is forecast using only observations before its origin.

    Parameters
    ----------
    n_train:
        Number of training observations (index of the first test day).
    n_samples:
        Total number of observations in the series.
    horizon:
        Block length in days.
    include_partial:
        If ``True``, also return the origin of a final, shorter block when the
        test segment length is not a multiple of ``horizon``. Default ``False``
        (complete blocks only).

    Returns
    -------
    numpy.ndarray
        Non-empty integer array of block origins.

    Raises
    ------
    ValueError
        If the inputs are not positive, if ``n_train >= n_samples``, or if no
        complete block fits and ``include_partial`` is ``False``.
    """
    n_train = _check_positive_int(n_train, "n_train")
    n_samples = _check_positive_int(n_samples, "n_samples")
    horizon = _check_positive_int(horizon, "horizon")
    if n_train >= n_samples:
        raise ValueError(f"n_train ({n_train}) must be smaller than n_samples ({n_samples}).")

    n_test = n_samples - n_train
    n_full = n_test // horizon
    if n_full == 0 and not include_partial:
        raise ValueError(
            f"The test segment ({n_test} observations) is shorter than horizon={horizon}; "
            "no complete block fits."
        )
    n_blocks = n_full + (1 if include_partial and n_test % horizon else 0)
    return n_train + horizon * np.arange(n_blocks, dtype=np.int64)


# ===========================================================================
# METRICS
# ===========================================================================
def _validate_pair(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Convert inputs to 1-D float arrays and check shape and finiteness."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(
            f"y_true and y_pred must have the same length, got {yt.size} and {yp.size}."
        )
    if yt.size == 0:
        raise ValueError("y_true and y_pred must not be empty.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("y_true and y_pred must contain only finite values (no NaN or inf).")
    return yt, yp


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error: ``mean(|y_true - y_pred|)``."""
    yt, yp = _validate_pair(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error: ``sqrt(mean((y_true - y_pred) ** 2))``."""
    yt, yp = _validate_pair(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def nrmse(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    normalization: Literal["mean", "range", "std"] = "mean",
) -> float:
    """Normalized root mean squared error.

    ``nRMSE = RMSE / scale``, where ``scale`` is computed from ``y_true``:

    * ``"mean"`` (default): ``mean(y_true)``, i.e. the coefficient of
      variation of the RMSE. Returned as a fraction (multiply by 100 for %).
    * ``"range"``: ``max(y_true) - min(y_true)``.
    * ``"std"``: population standard deviation of ``y_true`` (``ddof=0``).

    If the scale is zero, a ``RuntimeWarning`` is issued and ``nan`` is
    returned.
    """
    yt, yp = _validate_pair(y_true, y_pred)
    if normalization == "mean":
        scale = float(np.mean(yt))
    elif normalization == "range":
        scale = float(np.max(yt) - np.min(yt))
    elif normalization == "std":
        scale = float(np.std(yt))
    else:
        raise ValueError(
            f"Unknown normalization {normalization!r}; expected 'mean', 'range' or 'std'."
        )
    if scale == 0.0:
        warnings.warn(
            f"nRMSE undefined: the {normalization!r} of y_true is zero; returning nan.",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("nan")
    return float(np.sqrt(np.mean((yt - yp) ** 2)) / scale)


def wmape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Weighted mean absolute percentage error.

    ``wMAPE = sum(|y_true - y_pred|) / sum(|y_true|)``, returned as a fraction
    (multiply by 100 for %). If ``sum(|y_true|)`` is zero, a
    ``RuntimeWarning`` is issued and ``nan`` is returned.
    """
    yt, yp = _validate_pair(y_true, y_pred)
    denominator = float(np.sum(np.abs(yt)))
    if denominator == 0.0:
        warnings.warn(
            "wMAPE undefined: sum(|y_true|) is zero; returning nan.",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("nan")
    return float(np.sum(np.abs(yt - yp)) / denominator)


def mape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute percentage error with explicit handling of zero targets.

    ``MAPE = mean(|y_true - y_pred| / |y_true|)`` over the observations where
    ``y_true != 0``, returned as a fraction (multiply by 100 for %).

    Zero handling: observations with ``y_true == 0`` are excluded from the
    average (their percentage error is undefined) and a ``RuntimeWarning``
    reports how many were dropped. If every ``y_true`` is zero, a warning is
    issued and ``nan`` is returned.
    """
    yt, yp = _validate_pair(y_true, y_pred)
    nonzero = yt != 0.0
    n_zero = int(yt.size - np.count_nonzero(nonzero))
    if n_zero == yt.size:
        warnings.warn(
            "MAPE undefined: every y_true value is zero; returning nan.",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("nan")
    if n_zero:
        warnings.warn(
            f"MAPE: excluded {n_zero} of {yt.size} observation(s) with y_true == 0.",
            RuntimeWarning,
            stacklevel=2,
        )
    return float(np.mean(np.abs(yt[nonzero] - yp[nonzero]) / np.abs(yt[nonzero])))


def r2(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Coefficient of determination: ``1 - SS_res / SS_tot``.

    ``SS_res = sum((y_true - y_pred) ** 2)`` and
    ``SS_tot = sum((y_true - mean(y_true)) ** 2)``. It can be negative when
    the forecast is worse than the mean of ``y_true``. If ``y_true`` is
    constant (``SS_tot == 0``), a ``RuntimeWarning`` is issued and ``nan`` is
    returned.
    """
    yt, yp = _validate_pair(y_true, y_pred)
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot == 0.0:
        warnings.warn(
            "R^2 undefined: y_true is constant; returning nan.",
            RuntimeWarning,
            stacklevel=2,
        )
        return float("nan")
    ss_res = float(np.sum((yt - yp) ** 2))
    return 1.0 - ss_res / ss_tot


def compute_all_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Compute every point-forecast metric of the evaluation protocol.

    Returns
    -------
    dict
        Keys, in this order: ``"MAE"``, ``"RMSE"``, ``"nRMSE"``, ``"wMAPE"``,
        ``"MAPE"``, ``"R2"``. nRMSE uses the default ``"mean"`` normalization;
        nRMSE, wMAPE and MAPE are fractions, not percentages.
    """
    _validate_pair(y_true, y_pred)
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "nRMSE": nrmse(y_true, y_pred),
        "wMAPE": wmape(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "R2": r2(y_true, y_pred),
    }


def forecast_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Same metrics as :func:`compute_all_metrics`, keyed as in :data:`METRICS`.

    Lowercase keys (``"mae"``, ``"rmse"``, ``"r2"``, ``"mape"``, ``"nrmse"``,
    ``"wmape"``) match the notebooks and the ``outputs/results/*.json``
    files. nRMSE, wMAPE and MAPE are fractions.
    """
    row = compute_all_metrics(y_true, y_pred)
    return {
        "mae": row["MAE"],
        "rmse": row["RMSE"],
        "r2": row["R2"],
        "mape": row["MAPE"],
        "nrmse": row["nRMSE"],
        "wmape": row["wMAPE"],
    }


# ===========================================================================
# DIEBOLD-MARIANO TEST WITH THE HARVEY-LEYBOURNE-NEWBOLD CORRECTION
# ===========================================================================
class DMResult(NamedTuple):
    """Result of :func:`diebold_mariano_hln`.

    Attributes
    ----------
    statistic:
        HLN-corrected DM statistic. Positive values mean model 1 has the larger
        average loss (model 2 is more accurate); negative values favor model 1.
    p_value:
        Two-sided p-value from a Student t distribution with ``n - 1`` degrees
        of freedom.
    """

    statistic: float
    p_value: float


def diebold_mariano_hln(
    y_true: ArrayLike,
    y_pred_1: ArrayLike,
    y_pred_2: ArrayLike,
    h: int = 1,
    loss: Literal["squared", "absolute"] = "squared",
) -> DMResult:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold correction.

    Tests the null hypothesis of equal expected loss of two forecasts of the
    same series (Diebold and Mariano, 1995; Harvey, Leybourne and Newbold,
    1997).

    Procedure:

    1. Errors ``e_i = y_true - y_pred_i`` and loss differential
       ``d_t = L(e_1t) - L(e_2t)``, with ``L(e) = e^2`` (``"squared"``) or
       ``L(e) = |e|`` (``"absolute"``).
    2. Long-run variance of the mean differential:
       ``V = (gamma_0 + 2 * sum_{k=1}^{h-1} gamma_k) / n``, where
       ``gamma_k = (1/n) * sum_{t=k+1}^{n} (d_t - d_bar)(d_{t-k} - d_bar)``.
       If that estimate is not positive, Bartlett weights ``1 - k/h`` are
       applied to ``gamma_k`` instead (as ``forecast::dm.test`` in R and the
       manuscript run).
    3. ``DM = d_bar / sqrt(V)``.
    4. HLN correction:
       ``DM_HLN = DM * sqrt((n + 1 - 2h + h(h - 1)/n) / n)``.
    5. Two-sided p-value against a Student t with ``n - 1`` degrees of
       freedom.

    Parameters
    ----------
    y_true:
        Observed values.
    y_pred_1, y_pred_2:
        Forecasts of models 1 and 2, aligned with ``y_true``.
    h:
        Forecast horizon; autocovariances up to lag ``h - 1`` are included.
        Default 1.
    loss:
        ``"squared"`` (default) or ``"absolute"``.

    Returns
    -------
    DMResult
        ``(statistic, p_value)``. When the test is undefined, a
        ``RuntimeWarning`` is issued and ``DMResult(nan, nan)`` is returned
        instead of raising, so it can run inside a loop over every split and
        horizon: fewer than two observations, ``h >= n`` (e.g. a single
        120-day block), non-positive HLN factor, identical losses, or a
        long-run variance that stays non-positive after the Bartlett fallback.

    Raises
    ------
    ValueError
        On mismatched lengths, non-finite values or unknown ``loss``.
    """
    yt, yp1 = _validate_pair(y_true, y_pred_1)
    _, yp2 = _validate_pair(y_true, y_pred_2)
    h = _check_positive_int(h, "h")
    if loss not in ("squared", "absolute"):
        raise ValueError(f"Unknown loss {loss!r}; expected 'squared' or 'absolute'.")
    n = yt.size

    nan_result = DMResult(float("nan"), float("nan"))
    if n < 2 or h >= n:
        warnings.warn(
            f"DM-HLN undefined for n={n} observation(s) and h={h} (needs n >= 2 and h < n); "
            "returning nan.",
            RuntimeWarning,
            stacklevel=2,
        )
        return nan_result

    e1 = yt - yp1
    e2 = yt - yp2
    d = e1**2 - e2**2 if loss == "squared" else np.abs(e1) - np.abs(e2)

    if np.all(d == 0.0):
        warnings.warn(
            "DM-HLN undefined: the two forecasts have identical losses; returning nan.",
            RuntimeWarning,
            stacklevel=2,
        )
        return nan_result

    d_bar = float(np.mean(d))
    dc = d - d_bar
    gamma = np.array([np.dot(dc[k:], dc[: n - k]) / n for k in range(h)])
    long_run_var = (gamma[0] + 2.0 * np.sum(gamma[1:])) / n
    if long_run_var <= 0.0:
        bartlett = 1.0 - np.arange(1, h) / h
        long_run_var = (gamma[0] + 2.0 * np.sum(bartlett * gamma[1:])) / n
    if not np.isfinite(long_run_var) or long_run_var <= 0.0:
        warnings.warn(
            f"DM-HLN undefined: non-positive long-run variance ({long_run_var:.3g}); "
            "returning nan.",
            RuntimeWarning,
            stacklevel=2,
        )
        return nan_result

    hln_factor = (n + 1 - 2 * h + h * (h - 1) / n) / n
    if hln_factor <= 0.0:
        warnings.warn(
            f"DM-HLN undefined: non-positive HLN correction factor for n={n}, h={h}; "
            "returning nan.",
            RuntimeWarning,
            stacklevel=2,
        )
        return nan_result

    statistic = d_bar / math.sqrt(long_run_var) * math.sqrt(hln_factor)
    p_value = 2.0 * float(stats.t.sf(abs(statistic), df=n - 1))
    return DMResult(float(statistic), p_value)


# ===========================================================================
# PER-SPLIT METRICS STORE  ({horizon: {metric: [one value per split]}})
# ===========================================================================
def new_metrics_store(
    horizons: Sequence[int] = PAPER_HORIZONS,
) -> dict[int, dict[str, list[float]]]:
    """Empty ``{horizon: {metric: []}}`` store, as in ``outputs/results/<model>_metrics.json``."""
    return {int(h): {m: [] for m in METRICS} for h in horizons}


def append_metrics(
    store: dict, horizon: int, y_true: ArrayLike, y_pred: ArrayLike
) -> dict[str, float]:
    """Score a forecast, append it to ``store[horizon]`` (one value per split) and return it."""
    row = forecast_metrics(y_true, y_pred)
    for name, value in row.items():
        store[horizon][name].append(value)
    return row


def format_metrics(row: dict[str, float]) -> str:
    """One-line summary of a :func:`forecast_metrics` row, for training logs."""
    return (
        f"RMSE: {row['rmse']:.3f} | MAE: {row['mae']:.3f} | R2: {row['r2']:.3f} | "
        f"wMAPE: {100 * row['wmape']:.2f}% | MAPE: {100 * row['mape']:.2f}%"
    )


# ===========================================================================
# STORED PREDICTIONS  (outputs/models/<model>/{pred,val}_h{h}d_split{s}.npz)
# ===========================================================================
def prediction_path(
    model: str,
    horizon: int,
    split: int,
    directory: str | Path = MODELS_DIR,
    *,
    kind: Literal["pred", "val"] = "pred",
) -> Path:
    """Path of the stored predictions of ``model`` (file key, e.g. ``"lstm"``).

    ``kind="pred"`` is the test segment; ``kind="val"`` the validation block
    (last 20 % of the training set), used e.g. for the ensemble weights.
    """
    if kind not in ("pred", "val"):
        raise ValueError(f"kind must be 'pred' or 'val', not {kind!r}.")
    return Path(directory) / model / f"{kind}_h{horizon}d_split{split}.npz"


def date_positions(dates: ArrayLike, data_path: str | Path | None = None) -> IntArray:
    """Positional indices of ``dates`` in the daily series (0 = first day).

    The first date is read from ``data_path`` (default: the synthetic dataset).
    The series is daily and gap-free, so position = days since that date.
    """
    start = load_data(data_path)[DATE_COLUMN].iloc[0]
    return (pd.DatetimeIndex(dates) - start).days.to_numpy(dtype=np.int64)


def save_predictions(
    model: str,
    horizon: int,
    split: int,
    y_real: ArrayLike,
    y_pred: ArrayLike,
    indices: ArrayLike,
    *,
    kind: Literal["pred", "val"] = "pred",
    directory: str | Path = MODELS_DIR,
    verbose: bool = True,
    **extra: object,
) -> Path:
    """Persist predictions in the format every notebook reads.

    Stores arrays ``y_real``, ``y_pred`` and ``indices`` (positions in the
    daily series) plus ``split_pct``, ``horizonte`` and any ``extra`` values
    (e.g. ensemble weights). ``*.npz`` files are git-ignored.
    """
    y_real_arr, y_pred_arr = _validate_pair(y_real, y_pred)
    idx = np.asarray(indices, dtype=np.int64).ravel()
    if idx.size != y_real_arr.size:
        raise ValueError(f"indices has {idx.size} values but y_real has {y_real_arr.size}.")

    path = prediction_path(model, horizon, split, directory, kind=kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        y_real=y_real_arr,
        y_pred=y_pred_arr,
        indices=idx,
        split_pct=np.array(split),
        horizonte=np.array(horizon),
        **{key: np.asarray(value) for key, value in extra.items()},
    )
    if verbose:
        try:
            shown = path.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            shown = str(path)
        print(f"  [SAVE] Predictions: {shown}")
    return path


def load_predictions(
    model: str,
    horizon: int,
    split: int,
    directory: str | Path = MODELS_DIR,
    *,
    kind: Literal["pred", "val"] = "pred",
) -> dict[str, np.ndarray] | None:
    """``{"y_real", "y_pred", "indices"}`` from a stored ``.npz`` (``None`` if missing)."""
    path = prediction_path(model, horizon, split, directory, kind=kind)
    if not path.exists():
        return None
    with np.load(path) as data:
        return {name: np.asarray(data[name]) for name in ("y_real", "y_pred", "indices")}


def metrics_from_predictions(
    model: str,
    *,
    horizons: Sequence[int] = PAPER_HORIZONS,
    splits: Sequence[int] = PAPER_SPLITS,
    directory: str | Path = MODELS_DIR,
) -> dict[int, dict[str, list[float]]] | None:
    """Recompute the metrics store of ``model`` from its stored test predictions.

    Returns ``None`` if any ``(horizon, split)`` file is missing.
    """
    store = new_metrics_store(horizons)
    for h in horizons:
        for s in splits:
            pred = load_predictions(model, h, s, directory)
            if pred is None:
                return None
            append_metrics(store, h, pred["y_real"], pred["y_pred"])
    return store


# ===========================================================================
# MINIMAL EXAMPLE ON THE SYNTHETIC DATA
# ===========================================================================
if __name__ == "__main__":
    df = load_data()
    y = df[TARGET_COLUMN].to_numpy(dtype=float)
    n = len(y)

    # 1) Expanding-window splits, seasonal naive (value one week earlier).
    lag = 7
    y_true_all, y_pred_all = [], []
    for _, test_idx in expanding_window_splits(y, horizon=7):
        y_true_all.append(y[test_idx])
        y_pred_all.append(y[test_idx - lag])
    metrics = compute_all_metrics(np.concatenate(y_true_all), np.concatenate(y_pred_all))
    print(f"Seasonal naive (lag {lag}) over {len(y_true_all)} expanding 7-day blocks:")
    for name, value in metrics.items():
        print(f"  {name:>5}: {value:.4f}")

    # 2) Paper protocol: fixed splits, non-overlapping h-day blocks,
    #    persistence vs. seasonal naive compared with DM-HLN.
    print("\nPaper protocol (persistence vs. seasonal naive, DM-HLN on squared error):")
    for pct in PAPER_SPLITS:
        cut = split_point(n, pct)
        for h in PAPER_HORIZONS:
            starts = block_origins(cut, n, h)
            idx = np.concatenate([np.arange(o, o + h) for o in starts])
            origin = np.repeat(starts, h)
            persistence = y[origin - 1]
            seasonal = y[origin - 7 + (idx - origin) % 7]
            row_p = forecast_metrics(y[idx], persistence)
            row_s = forecast_metrics(y[idx], seasonal)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                dm = diebold_mariano_hln(y[idx], persistence, seasonal, h=h)
            print(
                f"  split {pct}% h={h:>3} n={idx.size:>3} | wMAPE persist "
                f"{100 * row_p['wmape']:5.2f}% seasonal {100 * row_s['wmape']:5.2f}% | "
                f"DM {dm.statistic:7.3f} p={dm.p_value:.4f}"
            )
