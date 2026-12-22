"""
plot_style.py — Project-wide visual style for all figures in surgcast-hpm
========================================================================

This module is the **single source of truth** for every visual decision in the
project: typography, figure sizes, color palette, axes, export conventions,
the Latin Modern font installation and the plotting helpers shared by the
notebooks.  Notebooks should not hard-code colors, sizes, file paths or
repeated plotting loops: they call the helpers defined here.

Import it once at the top of every notebook that generates figures::

    import sys
    from pathlib import Path

    for candidate in (Path.cwd() / "src", Path.cwd().parent / "src"):
        if (candidate / "plot_style.py").exists():
            sys.path.insert(0, str(candidate))
            break

    import plot_style
    plot_style.apply_style()

Typical calls from a model notebook::

    rf = plot_style.load_metrics("rf")
    plot_style.plot_split_metrics({"LSTM": lstm_metrics}, section="lstm",
                                  prefix="proposed_model")
    plot_style.plot_split_metrics({"RF (Baseline)": rf, "LSTM": lstm_metrics},
                                  section="lstm", prefix="final_comparison",
                                  start_index=4)

To inspect the full set of conventions at runtime::

    plot_style.print_conventions()

Design principles
-----------------
* Figures are drawn at the **final printed size** of the LaTeX paper
  (``\\linewidth`` = 13.07 cm, sn-jnl template of Journal of Medical Systems).
  Include them with ``\\includegraphics[width=\\linewidth]{...}``: no scaling
  happens, so the font sizes below are the sizes the reader sees.
* Typography matches the paper (Latin Modern, Computer Modern math).
* Style of Q1/Q2 journals (Elsevier, IEEE, Springer): clean, no chart-junk,
  open-frame axes (left + bottom spines only), light horizontal grid.
* One color per model (and per model *type* in type-level comparisons), so a
  color means the same thing in every figure of the project.
* Paper format: figures carry no figure-level title, because the LaTeX
  caption already names them.  Panel identifiers such as "1-day" are kept.
  All text inside a figure is in English.
* The RFR baseline is a muted dashed line drawn behind the bars plus a hollow
  diamond on the RFR bar, with one legend entry ("RFR baseline"), so it stays
  readable without crossing the compared bars.
* Visual weight follows each model's role in the paper.  *Secondary* models
  (``SECONDARY_MODELS``: the Ensemble, reported as an ablation) keep their
  color but are drawn with hatched bars and dashed lines with hollow
  markers, so they never look like the proposed model.  See
  :func:`model_bar_style` and :func:`model_line_style`.
* The best model of each panel is marked with one gold star (inside the bar
  in bar charts), drawn by :func:`draw_best_marker` in every comparison figure.
* Export: vector PDF only, ``outputs/figures/<section>/NN_<english_descriptor>.pdf``.

Font installation
-----------------
Latin Modern fonts are **not** bundled with Matplotlib.  Install them once::

    python src/plot_style.py --install-fonts

They are stored in the per-user Matplotlib config directory (no admin rights
needed, survives Matplotlib upgrades) and registered by ``apply_style()``, so
no kernel restart is required.  Check the resolved font at any time::

    python src/plot_style.py --check

If Latin Modern is not installed, Matplotlib falls back to DejaVu Serif.
"""

from __future__ import annotations

import argparse
import io
import math
import os
import re
import shutil
import sys
import urllib.request
import warnings
import zipfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

_MPL_VERSION: tuple[int, int] = tuple(int(p) for p in mpl.__version__.split(".")[:2])


# ===========================================================================
# 0. PROJECT PATHS
# ===========================================================================
# Resolved from this file's location, so helpers work from any working
# directory (repository root or notebooks/).

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
FIGURES_ROOT: Path = PROJECT_ROOT / "outputs" / "figures"
RESULTS_DIR:  Path = PROJECT_ROOT / "outputs" / "results"
MODELS_DIR:   Path = PROJECT_ROOT / "outputs" / "models"
CLEAN_DATA:   Path = PROJECT_ROOT / "data" / "synthetic_data.csv"   # public synthetic series


# ===========================================================================
# 1. TYPOGRAPHY
# ===========================================================================
# The LaTeX paper uses \usepackage{lmodern}.  Matplotlib approximates it with
# the Latin Modern OTF files installed by install_lm_fonts().
#
# Font stack (tried in order):
#   1. Latin Modern Roman  — exact match with the paper (requires install)
#   2. LM Roman 10         — alternative name used by some installers
#   3. DejaVu Serif        — Matplotlib's built-in serif fallback
#   4. Times New Roman     — system serif fallback (Windows)

FONT_FAMILY: str = "serif"
FONT_SERIF_STACK: list[str] = [
    "Latin Modern Roman",
    "LM Roman 10",
    "DejaVu Serif",
    "Times New Roman",
]
MATHTEXT_FONTSET: str = "cm"   # Computer Modern math (no install needed)


# ===========================================================================
# 2. FONT SIZES  (pt, at final printed size)
# ===========================================================================
# Figures are not rescaled in LaTeX (see section 3), so these are the sizes
# the reader sees.  Figure text sits slightly below the 11-pt body text, as
# recommended by most journals (8–9 pt), and never below 7 pt.

FONTSIZE_DEFAULT:   int = 9    # general default
FONTSIZE_AX_TITLE:  int = 9    # panel title ("1-day", "7-day", ...), bold
FONTSIZE_AX_LABEL:  int = 9    # x/y axis labels
FONTSIZE_TICK:      int = 8    # tick labels (x and y)
FONTSIZE_LEGEND:    int = 8    # legend text
FONTSIZE_SUPTITLE:  int = 10   # figure-level title (hidden in paper format)
FONTSIZE_ANNOT:     int = 8    # value annotations on bars


# ===========================================================================
# 3. FIGURE DIMENSIONS  (inches)
# ===========================================================================
# Text width of the manuscript: \linewidth = 16 cm = 6.30 in.
# Every figure is created at this width so that \includegraphics[width=
# \linewidth] keeps it at 100 % (fonts are not shrunk).  If the paper moves
# to a two-column journal, change TEXT_WIDTH_IN and every figure follows.

TEXT_WIDTH_IN: float = 372.0 / 72.27   # \linewidth of main.tex (sn-jnl, Journal of Medical Systems: 13.07 cm)

FIG_WIDTH_FULL:    float = TEXT_WIDTH_IN        # full text width
FIG_WIDTH_COL:     float = TEXT_WIDTH_IN / 2    # half width (side-by-side)
FIG_HEIGHT_MULTI:  float = 2.3   # 1×N panel rows
FIG_HEIGHT_SINGLE: float = 2.4   # single-panel figures
FIG_HEIGHT_ROW:    float = 1.75  # per row in vertically stacked panels

FIG_SCREEN_DPI: int = 150   # DPI inside Jupyter
FIG_SAVE_DPI:   int = 300   # only used if a raster format is requested


# ===========================================================================
# 4. COLOR PALETTE
# ===========================================================================
# One color per *model type* for type-level comparisons, and one color per
# *model* for line charts and model-level comparisons.  Colors derive from
# the Matplotlib/Tableau cycle, which is perceptually distinct and prints
# acceptably in grayscale.

TYPE_COLORS: dict[str, str] = {
    "ML":             "#2CA02C",   # green  — RFR
    "Time series": "#1F77B4",   # blue   — SARIMAX
    "DL":             "#9467BD",   # purple — LSTM
    "Ensemble":       "#D62728",   # red    — Ensemble (secondary style, see below)
}

# English display names for type labels (used in figure legends)
TYPE_LABELS: dict[str, str] = {
    "ML":             "Machine learning",
    "Time series": "Time series",
    "DL":             "Deep learning",
    "Ensemble":       "Ensemble",
}

MODEL_COLORS: dict[str, str] = {
    "RF (Baseline)": TYPE_COLORS["ML"],
    "SARIMAX":       TYPE_COLORS["Time series"],
    "LSTM":          "#6A3D9A",   # dark purple
    "ENSEMBLE":      TYPE_COLORS["Ensemble"],
}

# Redundant encodings: every model also has its own marker, line style and
# bar hatch, so the figures stay readable without color (color-blind
# readers, greyscale print).
MODEL_MARKERS: dict[str, str] = {
    "RF (Baseline)": "s", "LGBM": "v", "SARIMAX": "^", "LSTM": "o",
    "TIMESFN": "P", "PATCHTST": "X", "ENSEMBLE": "D",
}
MODEL_LINESTYLES: dict[str, object] = {
    "RF (Baseline)": ":", "LGBM": ":", "SARIMAX": "-.", "LSTM": "-",
    "TIMESFN": "-", "PATCHTST": "-", "ENSEMBLE": "--",
}
MODEL_HATCHES: dict[str, str | None] = {
    "RF (Baseline)": "xxxx", "LGBM": "xxxx", "SARIMAX": "....", "LSTM": None,
    "TIMESFN": None, "PATCHTST": None, "ENSEMBLE": "////",
}
FORECAST_MARK_EVERY: int = 6   # one marker every N days on daily forecast lines

# Panel letters: (a), (b), ... before every panel title.
PANEL_LETTERS: bool = True


def panel_label(index: int, text: str = "") -> str:
    """'(a) text' for panel *index* (0-based), or *text* if letters are off."""
    if not PANEL_LETTERS:
        return text
    letter = f"({chr(ord('a') + index)})"
    return f"{letter} {text}".strip()


# Reference lines and neutral elements
COLOR_BASELINE_LINE: str = "#555555"   # dashed RFR reference line
COLOR_OBSERVED:      str = "#4D4D4D"   # observed series in forecast plots
COLOR_ANNOT:         str = "#000000"   # value labels on bars
COLOR_HIGHLIGHT:     str = "#FFD700"   # "best" marker (gold star)

# RFR baseline: a muted dashed line drawn *behind* the bars.
# ``BASELINE_LABEL`` is reused by legends and captions.
BASELINE_MODEL:             str   = "RF (Baseline)"
BASELINE_LABEL:             str   = "RFR baseline"
BASELINE_MARKER:            str   = "D"      # hollow diamond on the RFR bar
BASELINE_MARKER_SIZE:       float = 5.0      # marker size in points (bar and legend)
BASELINE_MARKER_EDGE_WIDTH: float = 0.8
BASELINE_LINE_WIDTH:        float = 0.7
BASELINE_LINE_ALPHA:        float = 0.7
BASELINE_ZORDER:            int   = 2        # bars are drawn at zorder=3

# Best-model marker: one gold star per panel, drawn by draw_best_marker()
# (inside the bar in bar charts, on the point in line charts).
BEST_MARKER:             str   = "*"
BEST_MARKER_SIZE:        float = 7.0    # marker size in points (scatter s = size²)
BEST_MARKER_BAR_GAP:     float = 2.5    # points between the star and the error bar
BEST_MARKER_LEGEND_SIZE: float = 8.0    # marker size in the legend proxy
BEST_MARKER_COLOR:       str   = COLOR_HIGHLIGHT   # gold
BEST_MARKER_EDGE_WIDTH:  float = 0.5
BEST_MARKER_ZORDER:      int   = 6      # above bars, lines and error bars

# Secondary-model style (see SECONDARY_MODELS in section 5).
SECONDARY_HATCH:     str   = "////"   # hatched bars
SECONDARY_LINESTYLE: str   = "--"     # dashed lines
SECONDARY_ZORDER:    float = 1.9      # lines drawn just below the main models (2)

# Semantic aliases for generic EDA / analysis figures (not model comparisons).
COLOR_MAIN:   str = TYPE_COLORS["Time series"]   # blue
COLOR_ACCENT: str = "#D62728"                       # red (Tableau C3)
COLOR_GREEN:  str = TYPE_COLORS["ML"]               # green
COLOR_PURPLE: str = TYPE_COLORS["DL"]               # purple
COLOR_ORANGE: str = "#FF7F0E"                       # C1 orange
COLOR_BROWN:  str = "#8C564B"                       # C5 brown
COLOR_MUTED:  str = "#7F7F7F"                       # gray

# Default cycle for plots that do not pass a color explicitly
COLOR_CYCLE: list[str] = [
    COLOR_MAIN, COLOR_ACCENT, COLOR_GREEN, COLOR_ORANGE,
    COLOR_PURPLE, COLOR_BROWN, COLOR_MUTED,
]

# Sequential colormap for heatmaps / ranked bars
CMAP_SEQUENTIAL: str = "Blues"


# ===========================================================================
# 5. MODELS  (keys, display names, types)
# ===========================================================================
# Canonical model names are the keys of MODEL_COLORS.  MODEL_KEYS maps the
# short keys used for files (outputs/results/<key>_metrics.json and
# outputs/models/<key>/) to the canonical names; every helper accepts either form.

MODEL_KEYS: dict[str, str] = {
    "rf":       "RF (Baseline)",
    "sarimax":  "SARIMAX",
    "lstm":     "LSTM",
    "ensemble": "ENSEMBLE",
}

MODEL_LABELS: dict[str, str] = {
    "RF (Baseline)": "RFR",
    "SARIMAX":       "SARIMAX",
    "LSTM":          "LSTM",
    "ENSEMBLE":      "Ensemble",
}

MODEL_TYPES: dict[str, str] = {
    "RF (Baseline)": "ML",
    "SARIMAX":       "Time series",
    "LSTM":          "DL",
    "ENSEMBLE":      "Ensemble",
}

# Plotting order: grouped by type (ML -> time series -> DL -> ensemble)
MODEL_ORDER: list[str] = list(MODEL_COLORS)

# Models (and model types) reported as ablations rather than proposed models.
# They keep their own color but are drawn hatched and dashed (section 4).
SECONDARY_MODELS: frozenset[str] = frozenset({"ENSEMBLE"})
SECONDARY_TYPES:  frozenset[str] = frozenset({"Ensemble"})   # type-level legends


# ===========================================================================
# 6. EXPERIMENT CONVENTIONS  (horizons, splits, metrics, axis labels)
# ===========================================================================

HORIZONS: tuple[int, ...] = (1, 7, 120)
HORIZON_LABELS: dict[int, str] = {1: "1-day", 7: "7-day", 120: "120-day"}

SPLITS: tuple[int, ...] = (60, 70, 80, 90)
SPLIT_LABELS: tuple[str, ...] = tuple(f"{s}%" for s in SPLITS)

# Metrics drawn by default in the per-model figures (paper order)
PAPER_METRICS: tuple[str, ...] = ("mae", "rmse", "r2")

METRIC_LABELS: dict[str, str] = {
    "mae": "MAE", "rmse": "RMSE", "r2": r"$R^2$", "mape": "MAPE", "wmape": "wMAPE",
}
METRIC_AXIS_LABELS: dict[str, str] = {
    "mae":   "MAE",
    "rmse":  "RMSE",
    "r2":    r"$R^2$",
    "mape":  "MAPE (%)",
    "wmape": "wMAPE (%)",
}
# Units are declared once in the figure caption, not on every axis label.
METRIC_UNITS: dict[str, str] = {
    "mae":   "interventions per day",
    "rmse":  "interventions per day",
    "r2":    "",
    "mape":  "percent",
    "wmape": "percent",
}
METRIC_FORMATS: dict[str, str] = {
    "mae": "{:.1f}", "rmse": "{:.1f}", "r2": "{:.2f}", "mape": "{:.1f}", "wmape": "{:.1f}",
}
# 'lower' = lower is better
METRIC_DIRECTION: dict[str, str] = {
    "mae": "lower", "rmse": "lower", "r2": "higher", "mape": "lower", "wmape": "lower",
}

LABEL_SPLIT:         str = "Training split"
LABEL_HORIZON:       str = "Forecast horizon"
LABEL_DATE:          str = "Date"
LABEL_INTERVENTIONS: str = "Interventions per day"
LABEL_OBSERVED:      str = "Observed"


# ===========================================================================
# 7. BAR / LINE CONVENTIONS
# ===========================================================================

BAR_WIDTH:       float = 0.55   # single-series bar width (fraction of slot)
BAR_GROUP_WIDTH: float = 0.80   # total width of a group of bars
BAR_LINEWIDTH:   float = 0.4    # bar edge line width (pt)
BAR_EDGE_COLOR:  str   = "#000000"
BAR_HEADROOM:    float = 0.20   # extra y-range for horizontal value labels
BAR_HEADROOM_ROTATED: float = 0.30   # ... for vertical (grouped) labels

ERRORBAR_CAPSIZE:   float = 2.0
ERRORBAR_LINEWIDTH: float = 0.7
ERRORBAR_COLOR:     str   = "#000000"

XTICK_ROTATION: int = 40   # rotated model names under bars

MARKER_SIZE:     float = 3.5
LINE_WIDTH_AXES: float = 0.6
LINE_WIDTH_GRID: float = 0.4
LINE_WIDTH_DATA: float = 1.0
LINE_WIDTH_THIN: float = 0.6   # dense daily series

GRID_COLOR:     str = "#E5E5E5"
GRID_LINESTYLE: str = "-"

SPINE_TOP:   bool = False
SPINE_RIGHT: bool = False


# ===========================================================================
# 8. EXPORT CONVENTIONS
# ===========================================================================
# Vector PDF only, outputs/figures/<section>/NN_<descriptor>.pdf, with an
# English, lowercase, underscore-separated descriptor.

FIGURE_FORMATS: tuple[str, ...] = ("pdf",)
FILENAME_PATTERN = re.compile(r"^\d{2}_[a-z0-9]+(?:_[a-z0-9]+)*$")

# Backwards-compatible default output directory (results section)
FIGURES_DIR: str = str(FIGURES_ROOT / "results")

# Paper format: figure-level titles hidden; panel identifiers kept.
# Both switches are enforced by apply_style(); no notebook needs editing.
SHOW_FIGURE_TITLES: bool = False
SHOW_PANEL_TITLES:  bool = True


# ===========================================================================
# 9. LATIN MODERN FONT INSTALLATION
# ===========================================================================
# The official CTAN archive is downloaded once and the Roman faces are copied
# to a per-user directory, which apply_style() registers on every import.

CTAN_URL: str = "https://mirrors.ctan.org/fonts/lm.zip"

LM_FONT_FILES: tuple[str, ...] = (
    "lmroman10-regular.otf",
    "lmroman10-bold.otf",
    "lmroman10-italic.otf",
    "lmroman10-bolditalic.otf",
    "lmromanslant10-regular.otf",
)

# Override with the PLOT_STYLE_FONT_DIR environment variable if needed.
LM_FONT_DIR: Path = Path(
    os.environ.get(
        "PLOT_STYLE_FONT_DIR",
        Path(mpl.get_configdir()) / "fonts" / "lmodern",
    )
)

_LM_NAME_FRAGMENTS: tuple[str, ...] = ("Latin Modern", "LM Roman")


def _legacy_font_dir() -> Path:
    """Matplotlib's bundled font directory (used by older installs)."""
    return Path(mpl.get_data_path()) / "fonts" / "ttf"


def _is_lm_font(name: str) -> bool:
    return any(fragment in name for fragment in _LM_NAME_FRAGMENTS)


def _register_lm_fonts() -> int:
    """Register Latin Modern files found on disk with the font manager."""
    from matplotlib import font_manager as fm

    known = {Path(font.fname).name.lower() for font in fm.fontManager.ttflist}
    added = 0
    for folder in (LM_FONT_DIR, _legacy_font_dir()):
        for name in LM_FONT_FILES:
            path = folder / name
            if path.exists() and name not in known:
                fm.fontManager.addfont(str(path))
                known.add(name)
                added += 1
    if added:
        # Font lookups are memoized; forget previous fallbacks.
        cache_clear = getattr(fm.FontManager._findfont_cached, "cache_clear", None)
        if cache_clear is not None:
            cache_clear()
    return added


def lm_fonts_available() -> bool:
    """Return True when Matplotlib can see a Latin Modern face."""
    from matplotlib import font_manager as fm

    _register_lm_fonts()
    return any(_is_lm_font(font.name) for font in fm.fontManager.ttflist)


def install_lm_fonts(
    *,
    force: bool = False,
    url: str = CTAN_URL,
    quiet: bool = False,
) -> list[str]:
    """Download Latin Modern (lmodern) from CTAN into ``LM_FONT_DIR``.

    Returns the names of the files written (empty if already installed).
    """

    def log(message: str) -> None:
        if not quiet:
            print(message)

    LM_FONT_DIR.mkdir(parents=True, exist_ok=True)
    if not force and all((LM_FONT_DIR / name).exists() for name in LM_FONT_FILES):
        _register_lm_fonts()
        log(f"Latin Modern already installed in:\n  {LM_FONT_DIR}")
        return []

    log(f"Downloading Latin Modern fonts from CTAN...\n  {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    except Exception as exc:  # pragma: no cover - network-dependent
        raise RuntimeError(
            f"Could not download Latin Modern fonts from {url}: {exc}"
        ) from exc
    log(f"  Downloaded {len(data) / 1024:.0f} KB")

    installed: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for entry in archive.namelist():
            filename = os.path.basename(entry).lower()
            if filename not in LM_FONT_FILES:
                continue
            with archive.open(entry) as source, open(LM_FONT_DIR / filename, "wb") as target:
                shutil.copyfileobj(source, target)
            installed.append(filename)
            log(f"  Installed: {filename}")

    if not installed:
        log("WARNING: no matching OTF files found in the archive.")
        return []

    _register_lm_fonts()
    log(f"\n{len(installed)} font file(s) installed to:\n  {LM_FONT_DIR}")
    return installed


def ensure_fonts(*, auto_install: bool = False) -> bool:
    """Ensure Latin Modern is available (optionally downloading it)."""
    if lm_fonts_available():
        return True
    if auto_install:
        install_lm_fonts()
        return lm_fonts_available()
    print("Latin Modern NOT found — run:  python src/plot_style.py --install-fonts")
    return False


# ===========================================================================
# INTERNAL: rcParams dict (built from the constants above)
# ===========================================================================

_RCPARAMS: dict[str, object] = {
    # Typography
    "font.family":        FONT_FAMILY,
    "font.serif":         FONT_SERIF_STACK,
    "mathtext.fontset":   MATHTEXT_FONTSET,
    "axes.unicode_minus": True,
    # Font sizes
    "font.size":          FONTSIZE_DEFAULT,
    "axes.titlesize":     FONTSIZE_AX_TITLE,
    "axes.titleweight":   "bold",
    "axes.titlepad":      4.0,
    "axes.labelsize":     FONTSIZE_AX_LABEL,
    "xtick.labelsize":    FONTSIZE_TICK,
    "ytick.labelsize":    FONTSIZE_TICK,
    "legend.fontsize":    FONTSIZE_LEGEND,
    "legend.title_fontsize": FONTSIZE_LEGEND,
    "figure.titlesize":   FONTSIZE_SUPTITLE,
    "figure.titleweight": "bold",
    "figure.labelsize":   FONTSIZE_AX_LABEL,   # fig.supxlabel / supylabel
    # Line weights and markers
    "axes.linewidth":     LINE_WIDTH_AXES,
    "grid.linewidth":     LINE_WIDTH_GRID,
    "lines.linewidth":    LINE_WIDTH_DATA,
    "lines.markersize":   MARKER_SIZE,
    "xtick.major.width":  LINE_WIDTH_AXES,
    "ytick.major.width":  LINE_WIDTH_AXES,
    "xtick.major.size":   3.0,
    "ytick.major.size":   3.0,
    "patch.linewidth":    BAR_LINEWIDTH,
    "hatch.linewidth":    BAR_LINEWIDTH,   # thin hatching on secondary bars
    # Colors
    "axes.prop_cycle":    cycler(color=COLOR_CYCLE),
    "image.cmap":         CMAP_SEQUENTIAL,
    # Spines and grid (horizontal grid only; barh helpers switch to x)
    "axes.spines.top":    SPINE_TOP,
    "axes.spines.right":  SPINE_RIGHT,
    "axes.grid":          True,
    "axes.grid.axis":     "y",
    "grid.color":         GRID_COLOR,
    "grid.linestyle":     GRID_LINESTYLE,
    "axes.axisbelow":     True,
    # Legends: frameless, compact
    "legend.frameon":     False,
    "legend.handlelength": 1.6,
    "legend.borderaxespad": 0.3,
    "legend.columnspacing": 1.2,
    # Box plots (EDA): filled boxes, accent median, small fliers
    "boxplot.patchartist":           True,
    "boxplot.medianprops.color":     COLOR_ACCENT,
    "boxplot.medianprops.linewidth": 1.2,
    "boxplot.boxprops.linewidth":    0.6,
    "boxplot.whiskerprops.linewidth": 0.6,
    "boxplot.capprops.linewidth":    0.6,
    "boxplot.flierprops.marker":     "o",
    "boxplot.flierprops.markersize": 2.0,
    "boxplot.flierprops.markeredgewidth": 0.4,
    # Error bars
    "errorbar.capsize":   ERRORBAR_CAPSIZE,
    # Layout and output
    "figure.constrained_layout.use": True,
    "figure.dpi":         FIG_SCREEN_DPI,
    "savefig.dpi":        FIG_SAVE_DPI,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.02,
    "savefig.format":     "pdf",
}


# ===========================================================================
# PUBLIC API — style
# ===========================================================================

def _no_title(*_args, **_kwargs) -> None:
    """Swallow a title when the paper output policy disables it."""
    return None


def _apply_title_policy() -> None:
    # The originals are cached on the classes so importlib.reload is safe.
    if "_plot_style_set_title" not in vars(Axes):
        Axes._plot_style_set_title = Axes.set_title
        Figure._plot_style_suptitle = Figure.suptitle
    Axes.set_title = Axes._plot_style_set_title if SHOW_PANEL_TITLES else _no_title
    Figure.suptitle = Figure._plot_style_suptitle if SHOW_FIGURE_TITLES else _no_title


def apply_style() -> None:
    """Apply the project-wide Matplotlib style globally.

    Resets any previous style (including ``sns.set()``), registers the Latin
    Modern fonts and enforces the paper title policy.  Call it once per
    kernel, after importing pyplot (and after seaborn, if used).
    """
    plt.style.use("default")
    _register_lm_fonts()
    mpl.rcParams.update(_RCPARAMS)
    _apply_title_policy()


def verify_fonts(*, quiet: bool = False) -> bool:
    """Print which serif font Matplotlib resolves; True if Latin Modern."""
    from matplotlib import font_manager as fm
    from matplotlib.font_manager import FontProperties, findfont

    _register_lm_fonts()
    resolved = findfont(FontProperties(family=FONT_SERIF_STACK))
    latin_modern = sorted(
        {font.name for font in fm.fontManager.ttflist if _is_lm_font(font.name)}
    )
    if not quiet:
        print(f"Resolved serif font : {resolved}")
        if latin_modern:
            print(f"Latin Modern found  : {', '.join(latin_modern)}")
        else:
            print("Latin Modern NOT found — run:  "
                  "python src/plot_style.py --install-fonts")
    return bool(latin_modern)


def print_conventions() -> None:
    """Print a human-readable summary of all visual conventions."""
    sep = "─" * 60
    print(f"\n{sep}\n  surgcast-hpm · Figure Style Conventions\n{sep}")

    print("\n── Typography ──────────────────────────────────────────")
    print(f"  Serif stack   : {', '.join(FONT_SERIF_STACK)}")
    print(f"  Math fontset  : {MATHTEXT_FONTSET} (Computer Modern)")
    print(f"  Font dir      : {LM_FONT_DIR}")

    print("\n── Font sizes (pt, printed size) ───────────────────────")
    for name, value in (
        ("Default", FONTSIZE_DEFAULT), ("Panel title", FONTSIZE_AX_TITLE),
        ("Axis label", FONTSIZE_AX_LABEL), ("Tick labels", FONTSIZE_TICK),
        ("Legend", FONTSIZE_LEGEND), ("Bar annotation", FONTSIZE_ANNOT),
    ):
        print(f"  {name:<14}: {value}")

    print("\n── Figure dimensions (inches) ──────────────────────────")
    print(f"  Text width    : {TEXT_WIDTH_IN:.2f}  (main.tex \\linewidth)")
    print(f"  1×N panels    : {FIG_WIDTH_FULL:.2f} × {FIG_HEIGHT_MULTI}")
    print(f"  Single panel  : {FIG_WIDTH_FULL:.2f} × {FIG_HEIGHT_SINGLE}")
    print(f"  Stacked rows  : {FIG_HEIGHT_ROW} per row")

    print("\n── Colors ──────────────────────────────────────────────")
    for model, color in MODEL_COLORS.items():
        print(f"  {MODEL_LABELS[model]:<14}: {color}  ({TYPE_LABELS[MODEL_TYPES[model]]})")
    print(f"  Observed      : {COLOR_OBSERVED}")
    print(f"  Baseline RFR  : {COLOR_BASELINE_LINE}  (dashed line + hollow diamond, behind bars)")
    secondary = ", ".join(MODEL_LABELS.get(m, m) for m in sorted(SECONDARY_MODELS))
    print(f"  Secondary     : {secondary}  (own color, hatched bars, dashed lines)")
    print(f"  Best model    : gold star ({BEST_MARKER_COLOR}), inside the best bar")

    print("\n── Experiment ──────────────────────────────────────────")
    print(f"  Horizons      : {', '.join(HORIZON_LABELS[h] for h in HORIZONS)}")
    print(f"  Splits        : {', '.join(SPLIT_LABELS)}")
    print(f"  Paper metrics : {', '.join(PAPER_METRICS)}")

    print("\n── Titles (paper format) ───────────────────────────────")
    print(f"  Figure title  : {'shown' if SHOW_FIGURE_TITLES else 'hidden (caption in LaTeX)'}")
    print(f"  Panel title   : {'shown' if SHOW_PANEL_TITLES else 'hidden'}")

    print("\n── Export ──────────────────────────────────────────────")
    print(f"  Output root   : {FIGURES_ROOT}")
    print(f"  Formats       : {', '.join(FIGURE_FORMATS)} (vector)")
    print("  Naming        : <section>/NN_<english_descriptor>.pdf")
    print(f"{sep}\n")


# ===========================================================================
# 10. MODEL HELPERS
# ===========================================================================

def canonical_model(name: str) -> str:
    """Map a file key ('lstm') or canonical name ('LSTM') to the canonical name."""
    return MODEL_KEYS.get(name, name)


def model_key(name: str) -> str:
    """File key of a model ('LSTM' -> 'lstm'), as used in outputs/results/ and outputs/models/."""
    canonical = canonical_model(name)
    return next((k for k, v in MODEL_KEYS.items() if v == canonical), name)


def model_label(name: str) -> str:
    """English display name of a model (falls back to *name*)."""
    if not isinstance(name, str):
        return name
    return MODEL_LABELS.get(canonical_model(name), name)


def with_model_labels(df, columns: Sequence[str] = ("Modelo",)):
    """Copy of a DataFrame with internal model keys replaced by display names.

    Canonical keys such as ``"ENSEMBLE"`` or ``"RF (Baseline)"`` stay in the data (they
    drive filtering, files and joins); this only prepares the copy that is
    shown in tables, so it reads like the figure legends.
    """
    out = df.copy()
    for column in columns:
        if column in out.columns:
            out[column] = out[column].map(model_label)
    return out


def model_type(name: str) -> str:
    return MODEL_TYPES.get(canonical_model(name), "Other")


def model_color(name: str, *, by_type: bool = False) -> str:
    """Color of a model, or of its type when ``by_type=True``."""
    model = canonical_model(name)
    if by_type:
        return TYPE_COLORS.get(MODEL_TYPES.get(model, ""), COLOR_MUTED)
    return MODEL_COLORS.get(model, COLOR_MUTED)


def is_secondary(name: str, *, by_type: bool = False) -> bool:
    """True for models (or, with ``by_type=True``, types) drawn as secondary."""
    if by_type:
        return name in SECONDARY_TYPES
    return canonical_model(name) in SECONDARY_MODELS


def model_bar_style(name: str, *, by_type: bool = False) -> dict[str, object]:
    """``color`` and ``hatch`` of a model's (or type's) bars.

    Secondary models are hatched so they read as a reference, not as a
    competitor of the proposed model.
    """
    if by_type:
        color = TYPE_COLORS.get(name, COLOR_MUTED)
    else:
        color = model_color(name)
    secondary = is_secondary(name, by_type=by_type)
    if by_type:
        return {"color": color, "hatch": SECONDARY_HATCH if secondary else None}
    return {"color": color, "hatch": MODEL_HATCHES.get(canonical_model(name))}


def model_line_style(name: str, *, marker: str | None = "o") -> dict[str, object]:
    """Keyword arguments for ``ax.plot`` that draw *name* in project style.

    Secondary models get a dashed line, hollow markers and a lower z-order,
    so the main models are drawn on top of them.
    """
    style: dict[str, object] = {
        "color": model_color(name),
        "label": model_label(name),
        "linewidth": LINE_WIDTH_DATA,
    }
    canonical = canonical_model(name)
    if marker:
        style.update(marker=MODEL_MARKERS.get(canonical, marker), markersize=MARKER_SIZE)
    style.update(linestyle=MODEL_LINESTYLES.get(canonical, "-"))
    if is_secondary(name):
        style.update(zorder=SECONDARY_ZORDER)
        if marker:
            style.update(markerfacecolor="white")
    return style


def legend_handles(
    items: Mapping[str, str] | Iterable[str],
    *,
    kind: str = "patch",
    by_type: bool = False,
) -> list:
    """Legend proxies.

    *items* is either ``{label: color}`` or an iterable of model names /
    type keys (resolved with :func:`model_bar_style` / :func:`model_line_style`,
    so secondary models keep their hatch and dashed line in the legend).
    *kind* is ``'patch'`` (bars), ``'line'`` or ``'marker'`` (line + marker).
    """
    if isinstance(items, Mapping):
        entries = [(label, color, False) for label, color in items.items()]
    elif by_type:
        entries = [(TYPE_LABELS.get(t, t), TYPE_COLORS.get(t, COLOR_MUTED),
                    is_secondary(t, by_type=True)) for t in items]
    else:
        handles = []
        for m in items:
            if kind == "patch":
                bar = model_bar_style(m)
                handles.append(Patch(facecolor=bar["color"], edgecolor=BAR_EDGE_COLOR,
                                     linewidth=BAR_LINEWIDTH, label=model_label(m),
                                     hatch=bar["hatch"]))
            else:
                style = model_line_style(m, marker="o" if kind == "marker" else None)
                style.pop("zorder", None)
                handles.append(Line2D([], [], **style))
        return handles

    handles = []
    for label, color, secondary in entries:
        if kind == "patch":
            handles.append(Patch(facecolor=color, edgecolor=BAR_EDGE_COLOR,
                                 linewidth=BAR_LINEWIDTH, label=label,
                                 hatch=SECONDARY_HATCH if secondary else None))
            continue
        line_kw: dict[str, object] = {
            "color": color, "linewidth": LINE_WIDTH_DATA, "label": label,
            "marker": "o" if kind == "marker" else None, "markersize": MARKER_SIZE,
        }
        if secondary:
            line_kw["linestyle"] = SECONDARY_LINESTYLE
            if kind == "marker":
                line_kw["markerfacecolor"] = "white"
        handles.append(Line2D([], [], **line_kw))
    return handles


# ===========================================================================
# 11. FIGURE / AXES HELPERS
# ===========================================================================

def new_figure(
    nrows: int = 1,
    ncols: int = 1,
    *,
    width: float = FIG_WIDTH_FULL,
    height: float = FIG_HEIGHT_SINGLE,
    sharex: bool | str = False,
    sharey: bool | str = False,
    **kwargs,
):
    """``plt.subplots`` with the project dimensions (constrained layout)."""
    kwargs.setdefault("layout", "constrained")
    return plt.subplots(nrows, ncols, figsize=(width, height),
                        sharex=sharex, sharey=sharey, **kwargs)


def new_panel_figure(
    ncols: int = 3,
    *,
    width: float = FIG_WIDTH_FULL,
    height: float = FIG_HEIGHT_MULTI,
    sharey: bool | str = False,
    **kwargs,
):
    """Create a horizontal 1×*ncols* panel figure."""
    return new_figure(1, ncols, width=width, height=height, sharey=sharey, **kwargs)


def new_horizon_figure(
    horizons: Sequence[int] = HORIZONS,
    *,
    stacked: bool = False,
    width: float = FIG_WIDTH_FULL,
    height: float | None = None,
    sharex: bool | str = False,
    sharey: bool | str = False,
):
    """One panel per forecast horizon, already titled "1-day", "7-day", ...

    ``stacked=False`` lays the panels side by side; ``stacked=True`` stacks
    them vertically (long time axes).  Returns ``(fig, axes)``.
    """
    n = len(horizons)
    if stacked:
        fig, axes = new_figure(n, 1, width=width,
                               height=height or FIG_HEIGHT_ROW * n,
                               sharex=sharex, sharey=sharey, squeeze=False)
    else:
        fig, axes = new_figure(1, n, width=width, height=height or FIG_HEIGHT_MULTI,
                               sharex=sharex, sharey=sharey, squeeze=False)
    axes = axes.ravel()
    for i, (ax, h) in enumerate(zip(axes, horizons)):
        ax.set_title(panel_label(i, HORIZON_LABELS.get(h, f"{h}-day")))
    return fig, axes


def set_suptitle(fig, text: str) -> None:
    """Figure-level title; ignored while ``SHOW_FIGURE_TITLES`` is False."""
    fig.suptitle(text)


def set_split_axis(
    ax,
    labels: Sequence[str] = SPLIT_LABELS,
    *,
    xlabel: str | None = LABEL_SPLIT,
) -> np.ndarray:
    """Categorical x axis with one tick per training split; returns positions."""
    x = np.arange(len(labels))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    if xlabel:
        ax.set_xlabel(xlabel)
    return x


def format_date_axis(ax, *, fmt: str | None = None, rotation: int = 0) -> None:
    """Compact date ticks (ConciseDateFormatter) or a fixed *fmt*."""
    if fmt is None:
        locator = mdates.AutoDateLocator(minticks=4, maxticks=10)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    else:
        ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
    if rotation:
        ax.tick_params(axis="x", rotation=rotation)


def add_headroom(ax, fraction: float = BAR_HEADROOM) -> None:
    """Add vertical margin for annotations (above, and below negative bars)."""
    bottom, top = ax.get_ylim()
    span = top - bottom
    if span <= 0:
        return
    new_bottom = bottom - span * fraction if bottom < 0 else bottom
    ax.set_ylim(new_bottom, top + span * fraction)


def draw_bars(
    ax,
    x,
    heights,
    *,
    width: float = BAR_WIDTH,
    color: str | Sequence[str] = COLOR_MUTED,
    hatch: str | Sequence[str | None] | None = None,
    label: str | None = None,
    yerr=None,
    **kwargs,
):
    """``ax.bar`` with the project edge, z-order and error-bar style.

    *hatch* is one pattern for every bar or one per bar (``None`` = solid),
    usually taken from :func:`model_bar_style`.
    """
    if yerr is not None:
        kwargs.update(
            yerr=yerr,
            capsize=ERRORBAR_CAPSIZE,
            error_kw={"elinewidth": ERRORBAR_LINEWIDTH,
                      "capthick": ERRORBAR_LINEWIDTH,
                      "ecolor": ERRORBAR_COLOR},
        )
    bars = ax.bar(x, heights, width, color=color, label=label,
                  edgecolor=BAR_EDGE_COLOR, linewidth=BAR_LINEWIDTH,
                  zorder=3, **kwargs)
    if hatch is not None:
        patterns = [hatch] * len(bars) if isinstance(hatch, str) else list(hatch)
        for bar, pattern in zip(bars, patterns):
            bar.set_hatch(pattern)
    return bars


def draw_model_bars(ax, x, heights, models: Sequence[str], *,
                    by_type: bool = False, **kwargs):
    """:func:`draw_bars` with one bar per model in its project style
    (color, plus hatching for secondary models)."""
    styles = [model_bar_style(m, by_type=by_type) for m in models]
    return draw_bars(ax, x, heights,
                     color=[s["color"] for s in styles],
                     hatch=[s["hatch"] for s in styles], **kwargs)


# ---------------------------------------------------------------------------
# Best-model marker (gold star), shared by every comparison figure
# ---------------------------------------------------------------------------

def best_index(values, metric: str) -> int | None:
    """Position of the best finite value of *metric* (``None`` if none)."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return None
    lower = METRIC_DIRECTION.get(metric.lower(), "lower") == "lower"
    masked = np.where(finite, values, np.inf if lower else -np.inf)
    return int(masked.argmin() if lower else masked.argmax())


def draw_best_marker(ax, x: float, y: float, *, dy_points: float = 0.0,
                     clip_on: bool = False):
    """Gold star marking the best model at (*x*, *y*) in data coordinates.

    *dy_points* lifts the star by a fixed distance in points (independent of
    the axis scale), e.g. to clear a value label printed above a bar.
    """
    transform = ax.transData
    if dy_points:
        transform = mtransforms.offset_copy(transform, fig=ax.figure,
                                            y=dy_points, units="points")
    return ax.scatter(x, y, marker=BEST_MARKER, s=BEST_MARKER_SIZE ** 2,
                      color=BEST_MARKER_COLOR, edgecolors="black",
                      linewidths=BEST_MARKER_EDGE_WIDTH, transform=transform,
                      zorder=BEST_MARKER_ZORDER, clip_on=clip_on)


def draw_best_bar_marker(ax, bar, *, yerr: float = 0.0):
    """Gold star *inside* a bar, just below the lower whisker of its error bar.

    The value label stays above the bar untouched.  If the bar is too short
    to hold the star under the whisker, the star is centered in the bar.
    """
    x = bar.get_x() + bar.get_width() / 2
    base = bar.get_y()
    height = bar.get_height()
    sign = 1.0 if height >= 0 else -1.0
    whisker = base + height - sign * abs(yerr)        # inner end of the error bar

    to_points = 72.0 / ax.figure.dpi
    room = abs(ax.transData.transform((x, whisker))[1]
               - ax.transData.transform((x, base))[1]) * to_points
    half = 0.5 * BEST_MARKER_SIZE
    if room >= BEST_MARKER_SIZE + 2 * BEST_MARKER_BAR_GAP:
        return draw_best_marker(ax, x, whisker,
                                dy_points=-sign * (half + BEST_MARKER_BAR_GAP))
    return draw_best_marker(ax, x, base + height / 2)


def best_marker_handle(label: str = "Best model") -> Line2D:
    """Legend proxy matching :func:`draw_best_marker`."""
    return Line2D([], [], marker=BEST_MARKER, linestyle="",
                  markersize=BEST_MARKER_LEGEND_SIZE, color=BEST_MARKER_COLOR,
                  markeredgecolor="black", markeredgewidth=BEST_MARKER_EDGE_WIDTH,
                  label=label)


def annotate_bars(
    ax,
    bars,
    *,
    fmt: str = "{:.2f}",
    yerr=None,
    rotation: float = 0,
    dx: float = 0.0,
    fontsize: float = FONTSIZE_ANNOT,
    color: str = COLOR_ANNOT,
    offset_fraction: float = 0.015,
) -> None:
    """Write each bar value above positive bars and below negative ones.

    *yerr* (scalar or one value per bar) moves the label past the error bar;
    *rotation* = 90 is used for grouped bars; *dx* nudges labels sideways.
    """
    bottom, top = ax.get_ylim()
    offset = max(top - bottom, 1e-12) * offset_fraction
    errs = np.broadcast_to(np.nan_to_num(np.asarray(
        0.0 if yerr is None else yerr, dtype=float)), (len(bars),))
    for bar, err in zip(bars, errs):
        value = float(bar.get_height())
        if not math.isfinite(value):
            continue
        if value < 0:
            y, va = value - err - offset, "top"
        else:
            y, va = value + err + offset, "bottom"
        ax.text(bar.get_x() + bar.get_width() / 2 + dx, y, fmt.format(value),
                ha="center", va=va, rotation=rotation, fontsize=fontsize,
                color=color, clip_on=False)


def draw_baseline(ax, value: float, *, x: float | None = None) -> None:
    """RFR reference: muted dashed line behind the bars plus, when *x* (the
    RFR bar position) is given, a hollow diamond on top of the RFR bar.

    The line sits below the bars in z-order (zorder=2 vs bars at zorder=3),
    so it is read in the gaps and margins without crossing every bar.
    """
    val = float(value)
    if not math.isfinite(val):
        return
    ax.axhline(val, color=COLOR_BASELINE_LINE, linestyle="--",
               linewidth=BASELINE_LINE_WIDTH, alpha=BASELINE_LINE_ALPHA,
               zorder=BASELINE_ZORDER)
    if x is not None:
        ax.plot([x], [val], linestyle="", marker=BASELINE_MARKER,
                markersize=BASELINE_MARKER_SIZE, markerfacecolor="white",
                markeredgecolor=COLOR_BASELINE_LINE,
                markeredgewidth=BASELINE_MARKER_EDGE_WIDTH, zorder=5)


def baseline_legend_handle(label: str = BASELINE_LABEL) -> Line2D:
    """Legend proxy matching :func:`draw_baseline` (dashed line + diamond)."""
    return Line2D([], [], color=COLOR_BASELINE_LINE, linestyle="--",
                  linewidth=BASELINE_LINE_WIDTH, marker=BASELINE_MARKER,
                  markersize=BASELINE_MARKER_SIZE, markerfacecolor="white",
                  markeredgecolor=COLOR_BASELINE_LINE,
                  markeredgewidth=BASELINE_MARKER_EDGE_WIDTH, label=label)


def add_figure_legend(
    fig,
    *,
    handles=None,
    labels=None,
    ncol: int | None = None,
    title: str | None = None,
    y: float = -0.12,
):
    """Frameless legend centered below the panels.

    Uses ``loc='outside lower center'`` under constrained layout, so the
    layout reserves the space; *y* is only a fallback for other layouts.
    """
    if handles is None:
        handles, labels = [], []
        for ax in fig.axes:
            for handle, text in zip(*ax.get_legend_handles_labels()):
                if text not in labels and not text.startswith("_"):
                    handles.append(handle)
                    labels.append(text)
        if not handles:
            return None
    elif labels is None:
        labels = [h.get_label() for h in handles]
    ncol = ncol or len(labels)
    kwargs = {"ncol": ncol, "title": title, "frameon": False}
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        return fig.legend(handles, labels, loc="outside lower center", **kwargs)
    return fig.legend(handles, labels, loc="lower center",
                      bbox_to_anchor=(0.5, y), **kwargs)


def plot_barh(
    ax,
    values,
    *,
    color: str | Sequence[str] = COLOR_MAIN,
    xlabel: str | None = None,
    sort: bool = True,
) -> None:
    """Ranked horizontal bars (largest on top) for a pandas Series."""
    series = values.sort_values() if sort else values.iloc[::-1]
    ax.barh(series.index.astype(str), series.to_numpy(), color=color,
            edgecolor=BAR_EDGE_COLOR, linewidth=BAR_LINEWIDTH, zorder=3)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.margins(y=0.01)
    if xlabel:
        ax.set_xlabel(xlabel)


def styled_boxplot(
    ax,
    data: Sequence,
    *,
    labels: Sequence[str] | None = None,
    color: str = COLOR_MAIN,
    alpha: float = 0.55,
    vert: bool = True,
    **kwargs,
):
    """Box plot with filled boxes, accent median and small fliers.

    Extra keyword arguments go to ``ax.boxplot`` (e.g. ``showfliers=False``).
    """
    kwargs = {"patch_artist": True, "widths": 0.6, **kwargs}
    # Keyword names changed in Matplotlib 3.9 (tick_labels) and 3.10 (orientation)
    kwargs["tick_labels" if _MPL_VERSION >= (3, 9) else "labels"] = labels
    if _MPL_VERSION >= (3, 10):
        kwargs["orientation"] = "vertical" if vert else "horizontal"
    else:
        kwargs["vert"] = vert
    bp = ax.boxplot(data, **kwargs)
    for box in bp["boxes"]:
        box.set_facecolor(color)
        box.set_alpha(alpha)
    if not vert:
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
    return bp


def plot_correlogram(
    ax,
    series,
    *,
    kind: str = "acf",
    lags: int = 40,
    color: str = COLOR_MAIN,
    title: str | None = None,
    mark_lags: Sequence[int] = (),
    **kwargs,
) -> None:
    """ACF / PACF stems (statsmodels) in project style.

    The 95 % confidence band is drawn as a light band of *color*; *mark_lags*
    adds dashed accent lines (e.g. weekly lags 7, 14, 21, 28).
    """
    from matplotlib.collections import PolyCollection
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    if kind == "pacf":
        kwargs.setdefault("method", "ywm")
    (plot_acf if kind == "acf" else plot_pacf)(
        series, ax=ax, lags=lags, title=kind.upper() if title is None else title,
        color=color, markersize=2.5,
        vlines_kwargs={"colors": color, "linewidth": 0.8}, **kwargs,
    )
    for band in ax.collections:
        if isinstance(band, PolyCollection):
            band.set_facecolor(color)
            band.set_alpha(0.15)
    for lag in mark_lags:
        ax.axvline(lag, color=COLOR_ACCENT, linestyle="--", alpha=0.5,
                   linewidth=LINE_WIDTH_THIN, zorder=0)
    ax.set_xlabel("Lag (days)")


# ===========================================================================
# 12. DATA ACCESS FOR FIGURES
# ===========================================================================

def normalize_metrics(metrics: Mapping) -> dict[int, dict[str, list[float]]]:
    """``{horizon: {metric: [values per split]}}`` with integer horizons.

    Accepts the dictionaries built in the notebooks (int keys) and the ones
    read back from JSON (str keys).
    """
    return {
        int(h): {m: [float(v) for v in values] for m, values in data.items()}
        for h, data in metrics.items()
    }


def load_metrics(model: str, *, directory: str | Path = RESULTS_DIR) -> dict | None:
    """Read ``outputs/results/<model>_metrics.json`` (None if it does not exist)."""
    import json

    path = Path(directory) / f"{model_key(model)}_metrics.json"
    if not path.exists():
        print(f"WARNING: {path} not found.")
        return None
    with open(path, encoding="utf-8") as handle:
        return normalize_metrics(json.load(handle))


def load_all_metrics(
    models: Iterable[str] = tuple(MODEL_KEYS),
    *,
    directory: str | Path = RESULTS_DIR,
) -> tuple[dict[str, dict[int, dict[str, list[float]]]], list[str]]:
    """Load every available ``<model>_metrics.json`` under *directory*.

    Returns ``(loaded, missing)`` keyed by file key (e.g. ``'rf'``, ``'lstm'``).
    """
    import json

    loaded: dict[str, dict[int, dict[str, list[float]]]] = {}
    missing: list[str] = []
    base_dir = Path(directory)
    for model in models:
        key = model_key(model)
        path = base_dir / f"{key}_metrics.json"
        if path.exists():
            with open(path, encoding="utf-8") as handle:
                loaded[key] = normalize_metrics(json.load(handle))
        else:
            missing.append(key)
    return loaded, missing


def load_predictions(
    model: str,
    horizon: int,
    split: int,
    *,
    directory: str | Path = MODELS_DIR,
) -> dict[str, np.ndarray] | None:
    """Stored predictions ``outputs/models/<model>/pred_h{h}d_split{s}.npz``.

    Returns ``{'y_real', 'y_pred', 'indices'}`` (positional indices of the
    clean daily series) or None when the file is missing.
    """
    from evaluation import load_predictions as _load   # same file layout as the writers

    return _load(model_key(model), horizon, split, directory)


def load_dates(path: str | Path = CLEAN_DATA):
    """Dates of the clean daily series, positionally indexed (0..n-1)."""
    import pandas as pd

    return (pd.read_csv(path, usecols=["Fecha"], parse_dates=["Fecha"])["Fecha"]
              .sort_values().reset_index(drop=True))


def collapse_by_day(indices, values) -> tuple[np.ndarray, np.ndarray]:
    """Average forecasts issued from overlapping origins: one value per day."""
    uniq, inverse = np.unique(np.asarray(indices), return_inverse=True)
    sums = np.bincount(inverse, weights=np.asarray(values, dtype=float))
    return uniq, sums / np.bincount(inverse)


# ===========================================================================
# 13. EXPORT
# ===========================================================================

class SavedFigures(list):
    """List of written files that Jupyter does not echo as cell output.

    The plotting helpers are usually the last line of a cell; returning a plain
    list would print absolute paths under every figure.  The paths are still
    available programmatically, and ``save_figure`` already reports them.
    """

    def _ipython_display_(self) -> None:
        return None


def figure_dir(section: str | None = None) -> Path:
    """``outputs/figures/<section>`` inside the repository (created on demand)."""
    path = FIGURES_ROOT / section if section else FIGURES_ROOT
    path.mkdir(parents=True, exist_ok=True)
    return path


def latex_figure_snippet(
    filename: str,
    caption: str,
    label: str,
    *,
    width: str = r"\linewidth",
    section: str = "results",
    directory: str | None = None,
) -> str:
    """Return a ready-to-paste LaTeX ``figure`` environment."""
    folder = directory or f"figures/{section}"
    return (
        "\\begin{figure}[htbp]\n"
        "  \\centering\n"
        f"  \\includegraphics[width={width}]{{{folder}/{Path(filename).stem}.pdf}}\n"
        f"  \\caption{{{caption}}}\n"
        f"  \\label{{fig:{label}}}\n"
        "\\end{figure}"
    )


def save_figure(
    fig,
    filename: str,
    *,
    section: str | None = None,
    directory: str | Path | None = None,
    formats: Sequence[str] = FIGURE_FORMATS,
    dpi: int = FIG_SAVE_DPI,
    show: bool = True,
    close: bool = True,
    verbose: bool = True,
    caption: str | None = None,
    label: str | None = None,
) -> SavedFigures:
    """Save *fig* following the export conventions (vector PDF by default).

    The destination is ``outputs/figures/<section>/`` (or *directory*).  The file
    stem must follow ``NN_<english_descriptor>``; a warning is issued if it
    does not.  With *caption* and *label* a LaTeX snippet is printed.
    """
    stem = Path(filename).stem
    if not FILENAME_PATTERN.match(stem):
        warnings.warn(f"Figure name '{stem}' does not follow NN_<descriptor>.",
                      stacklevel=2)
    output_dir = Path(directory) if directory is not None else figure_dir(section)
    output_dir.mkdir(parents=True, exist_ok=True)

    written = SavedFigures()
    for fmt in formats:
        fmt = fmt.lower().lstrip(".")
        path = output_dir / f"{stem}.{fmt}"
        kwargs: dict[str, object] = {}
        if fmt in {"png", "jpg", "jpeg", "webp", "tif", "tiff"}:
            kwargs["dpi"] = dpi
        fig.savefig(path, **kwargs)
        written.append(path)
        if verbose:
            shown = path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
            print(f"Figure saved: {shown.as_posix()}")

    if caption and label:
        snippet_dir = None if directory is None else Path(directory).as_posix()
        print("\n--- LaTeX snippet ---")
        print(latex_figure_snippet(stem, caption, label,
                                   section=section or "", directory=snippet_dir))
        print("---------------------\n")

    if show:
        plt.show()
    if close:
        plt.close(fig)
    return written


def _finish(fig, filename, *, section, directory, show, caption=None, label=None):
    """Save when a filename is given, otherwise just display."""
    if filename:
        return save_figure(fig, filename, section=section, directory=directory,
                           show=show, caption=caption, label=label)
    if show:
        plt.show()
    return SavedFigures()


# ===========================================================================
# 14. HIGH-LEVEL FIGURES SHARED BY THE NOTEBOOKS
# ===========================================================================

def _empty_panel(ax, text: str) -> None:
    """Placeholder for a panel without data (no ticks, centered note)."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center",
            color=COLOR_MUTED)


def plot_split_bars(
    series: Mapping[str, Mapping],
    metric: str,
    *,
    colors: Mapping[str, str] | None = None,
    labels: Mapping[str, str] | None = None,
    horizons: Sequence[int] = HORIZONS,
    split_labels: Sequence[str] = SPLIT_LABELS,
    ylabel: str | None = None,
    annotate: bool = True,
    fmt: str | None = None,
    filename: str | None = None,
    section: str | None = None,
    directory: str | Path | None = None,
    show: bool = True,
    caption: str | None = None,
    label: str | None = None,
) -> SavedFigures:
    """Bars per training split, one panel per horizon, one bar per series.

    *series* maps a model name/key (or any label) to its metrics dictionary
    (``horizon -> {metric: values per split}``, int or str keys).  With one
    series this is the per-model figure; with two or more it is the grouped
    comparison (e.g. RFR baseline vs. proposed model).  Colors and legend
    labels come from the model palette unless *colors* / *labels* are given.
    """
    data = {name: normalize_metrics(metrics) for name, metrics in series.items()}
    if not any(metric in m.get(h, {}) for m in data.values() for h in horizons):
        print(f"Metric '{metric}' not found; figure skipped.")
        return SavedFigures()

    names = list(data)
    n = len(names)
    width = BAR_WIDTH if n == 1 else BAR_GROUP_WIDTH / n
    offsets = (np.arange(n) - (n - 1) / 2) * width
    colors = {name: (colors or {}).get(name, model_color(name)) for name in names}
    labels = {name: (labels or {}).get(name, model_label(name)) for name in names}
    rotation = 0 if n == 1 else 90
    fmt = fmt or METRIC_FORMATS.get(metric, "{:.2f}")

    def values_for(name: str, h: int) -> np.ndarray:
        values = list(data[name].get(h, {}).get(metric, []))
        values += [math.nan] * (len(split_labels) - len(values))
        return np.asarray(values[: len(split_labels)], dtype=float)

    fig, axes = new_horizon_figure(horizons, sharey=True)
    all_values = np.concatenate([values_for(nm, h) for nm in names for h in horizons])
    finite = all_values[np.isfinite(all_values)]
    vmin, vmax = min(0.0, finite.min()), max(0.0, finite.max())
    span = max(vmax - vmin, 1e-9)
    headroom = (BAR_HEADROOM if n == 1 else BAR_HEADROOM_ROTATED) if annotate else 0.05
    axes[0].set_ylim(vmin - (span * headroom if vmin < 0 else 0.0),
                     vmax + span * headroom)

    for ax, h in zip(axes, horizons):
        x = set_split_axis(ax, split_labels)
        for name, dx in zip(names, offsets):
            bars = draw_bars(ax, x + dx, values_for(name, h), width=width,
                             color=colors[name], label=labels[name],
                             hatch=model_bar_style(name)["hatch"])
            if annotate:
                annotate_bars(ax, bars, fmt=fmt, rotation=rotation)
        if vmin < 0:
            ax.axhline(0, color=BAR_EDGE_COLOR, linewidth=LINE_WIDTH_AXES, zorder=4)
    axes[0].set_ylabel(ylabel or METRIC_AXIS_LABELS.get(metric, metric.upper()))
    if n > 1:
        add_figure_legend(fig)
    return _finish(fig, filename, section=section, directory=directory,
                   show=show, caption=caption, label=label)


def plot_split_metrics(
    series: Mapping[str, Mapping],
    metrics: Sequence[str] = PAPER_METRICS,
    *,
    prefix: str = "proposed_model",
    start_index: int = 1,
    section: str | None = None,
    directory: str | Path | None = None,
    show: bool = True,
    **kwargs,
) -> SavedFigures:
    """One :func:`plot_split_bars` figure per metric.

    Files are named ``{start_index + i:02d}_{prefix}_{metric}.pdf``, e.g.
    ``01_proposed_model_mae.pdf``, ``02_proposed_model_rmse.pdf``, ...
    """
    written = SavedFigures()
    for offset, metric in enumerate(metrics):
        written += plot_split_bars(
            series, metric,
            filename=f"{start_index + offset:02d}_{prefix}_{metric}.pdf",
            section=section, directory=directory, show=show, **kwargs,
        )
    return written


def plot_forecast(
    ax,
    dates,
    observed: tuple[Sequence, Sequence] | None,
    forecasts: Mapping[str, tuple[Sequence, Sequence]],
    *,
    linewidth: float = LINE_WIDTH_DATA,
) -> None:
    """Observed series plus one line per model on a date axis.

    *observed* and each forecast are ``(indices, values)`` pairs of positional
    indices into *dates*; overlapping forecasts are averaged per day.  With
    ``dates=None`` the x axis is the positional index.
    """
    def to_x(idx):
        return np.asarray(idx) if dates is None else dates.iloc[np.asarray(idx)]

    if observed is not None:
        idx, val = collapse_by_day(*observed)
        ax.plot(to_x(idx), val, color=COLOR_OBSERVED, linewidth=linewidth * 1.6,
                label=LABEL_OBSERVED, zorder=4)
    for k, (model, (idx, val)) in enumerate(forecasts.items()):
        idx, val = collapse_by_day(idx, val)
        style = model_line_style(model, marker="o")
        style["linewidth"] = linewidth * 0.85
        style["zorder"] = 3
        style["markevery"] = (k % FORECAST_MARK_EVERY, FORECAST_MARK_EVERY)
        style["markersize"] = MARKER_SIZE * 0.9
        ax.plot(to_x(idx), val, **style, alpha=0.85)
    if dates is not None:
        format_date_axis(ax)


def plot_forecast_vs_observed(
    models: Sequence[str],
    *,
    split: int = 80,
    horizons: Sequence[int] = HORIZONS,
    window_days: int | None = 60,
    dates=None,
    filename: str | None = None,
    section: str | None = None,
    directory: str | Path | None = None,
    show: bool = True,
    caption: str | None = None,
    label: str | None = None,
) -> SavedFigures:
    """Observed vs. forecast series from the stored ``.npz`` predictions.

    One stacked panel per horizon.  Every model is restricted to the window
    forecast by *all* the requested models (e.g. the Ensemble evaluation
    block), so the panels compare like with like.
    """
    import pandas as pd

    dates = load_dates() if dates is None else dates
    preds = {
        h: {m: p for m in models if (p := load_predictions(m, h, split)) is not None}
        for h in horizons
    }
    if not any(preds.values()):
        print(f"No stored predictions for {models} (split {split}%); figure skipped.")
        return SavedFigures()

    fig, axes = new_horizon_figure(horizons, stacked=True, sharex=True)
    for ax, h in zip(axes, horizons):
        available = preds[h]
        if not available:
            _empty_panel(ax, "No predictions")
            continue
        window = None
        for p in available.values():
            window = p["indices"] if window is None else np.intersect1d(window, p["indices"])
        first = next(iter(available.values()))
        keep = np.isin(first["indices"], window)
        forecasts = {}
        for model, p in available.items():
            mask = np.isin(p["indices"], window)
            forecasts[model] = (p["indices"][mask], p["y_pred"][mask])
        plot_forecast(ax, dates, (first["indices"][keep], first["y_real"][keep]), forecasts)
        if dates is not None and window_days and window is not None and len(window):
            x_max = dates.iloc[int(np.max(window))]
            ax.set_xlim(x_max - pd.Timedelta(days=int(window_days)), x_max)
    format_date_axis(axes[-1], fmt="%d %b")
    fig.supylabel(LABEL_INTERVENTIONS)
    axes[-1].set_xlabel(LABEL_DATE)
    add_figure_legend(fig)
    return _finish(fig, filename, section=section, directory=directory,
                   show=show, caption=caption, label=label)


def plot_forecast_by_model(
    models: Sequence[str],
    *,
    split: int = 80,
    horizon: int = 1,
    window_days: int | None = 60,
    dates=None,
    filename: str | None = None,
    section: str | None = None,
    directory: str | Path | None = None,
    show: bool = True,
    caption: str | None = None,
    label: str | None = None,
) -> SavedFigures:
    """Observed vs. forecast, one stacked panel per model (single horizon).

    Each panel keeps the observed series (dark gray) and the forecast of one
    model, so the lines do not overlap and the daily structure is readable.
    """
    import pandas as pd

    dates = load_dates() if dates is None else dates
    preds = {m: load_predictions(m, horizon, split) for m in models}
    preds = {m: p for m, p in preds.items() if p is not None}
    if not preds:
        print(f"No stored predictions (split {split}%, h={horizon}); figure skipped.")
        return SavedFigures()

    window = None
    for p in preds.values():
        window = p["indices"] if window is None else np.intersect1d(window, p["indices"])
    first = next(iter(preds.values()))
    keep = np.isin(first["indices"], window)

    n = len(preds)
    fig, axes = new_figure(n, 1, height=FIG_HEIGHT_ROW * n,
                           sharex=True, squeeze=False)
    axes = axes.ravel()
    for ax, model in zip(axes, preds):
        p = preds[model]
        mask = np.isin(p["indices"], window)
        plot_forecast(ax, dates, (first["indices"][keep], first["y_real"][keep]),
                      {model: (p["indices"][mask], p["y_pred"][mask])})
        ax.set_title(model_label(model))
        if dates is not None and window_days and len(window):
            x_max = dates.iloc[int(np.max(window))]
            ax.set_xlim(x_max - pd.Timedelta(days=int(window_days)), x_max)
    fig.supylabel(LABEL_INTERVENTIONS)
    axes[-1].set_xlabel(LABEL_DATE)
    add_figure_legend(fig)
    return _finish(fig, filename, section=section, directory=directory,
                   show=show, caption=caption, label=label)


def plot_prediction_diagnostics(
    y_true,
    y_pred,
    *,
    model: str,
    filename: str | None = None,
    section: str | None = None,
    directory: str | Path | None = None,
    show: bool = True,
) -> SavedFigures:
    """(a) observed vs. forecast scatter with the identity line and
    (b) normal Q-Q plot of the residuals."""
    from scipy import stats

    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    color = model_color(model)

    fig, (ax_sc, ax_qq) = new_panel_figure(2, height=FIG_HEIGHT_SINGLE)
    ax_sc.scatter(y_true, y_pred, s=6, alpha=0.5, color=color, linewidths=0)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax_sc.plot(lims, lims, color=COLOR_BASELINE_LINE, linestyle="--",
               linewidth=LINE_WIDTH_THIN, label="Identity")
    ax_sc.set_xlabel("Observed interventions per day")
    ax_sc.set_ylabel(f"{model_label(model)} forecast")
    ax_sc.set_title("Observed vs. forecast")

    (osm, osr), (slope, intercept, _) = stats.probplot(y_true - y_pred, dist="norm")
    ax_qq.scatter(osm, osr, s=6, alpha=0.6, color=color, linewidths=0)
    ax_qq.plot(osm, slope * osm + intercept, color=COLOR_ACCENT,
               linewidth=LINE_WIDTH_DATA)
    ax_qq.set_xlabel("Theoretical normal quantiles")
    ax_qq.set_ylabel("Residual quantiles")
    ax_qq.set_title("Residual Q-Q plot")
    return _finish(fig, filename, section=section, directory=directory, show=show)


def plot_training_curves(
    curves: Mapping[int, Sequence[float] | Mapping[str, Sequence[float]]],
    *,
    horizons: Sequence[int] = HORIZONS,
    ylabel: str = "Huber loss",
    filename: str | None = None,
    section: str | None = None,
    directory: str | Path | None = None,
    show: bool = True,
) -> SavedFigures:
    """Loss per epoch, one panel per horizon.

    Each entry is a list (training loss) or ``{'train': [...], 'val': [...]}``.
    Horizons without a recorded curve show a note instead of an empty panel.
    """
    styles = {"train": (COLOR_MAIN, "Training"), "val": (COLOR_ACCENT, "Validation")}
    fig, axes = new_horizon_figure(horizons)
    for ax, h in zip(axes, horizons):
        curve = curves.get(h)
        if not curve:
            _empty_panel(ax, "Curve not recorded")
            continue
        if not isinstance(curve, Mapping):
            curve = {"train": curve}
        for key, values in curve.items():
            color, text = styles.get(key, (COLOR_MUTED, key))
            ax.plot(np.arange(1, len(values) + 1), values, color=color, label=text)
        ax.set_xlabel("Epoch")
    axes[0].set_ylabel(ylabel)
    add_figure_legend(fig)
    return _finish(fig, filename, section=section, directory=directory, show=show)


# ===========================================================================
# 15. GLOBAL RESULTS TABLES & COMPARISON FIGURES (05_results)
# ===========================================================================

RANK_METRICS: tuple[str, ...] = ("MAE", "RMSE", "R2", "MAPE")
WEEKDAY_LABELS: tuple[str, ...] = ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su")


def _filter_visible(df, visible: Mapping[str, bool] | Callable[[str], bool] | None):
    """Filter a DataFrame by *visible* model selector without mutating it."""
    if visible is None:
        return df.copy()
    if callable(visible):
        mask = df["Modelo"].map(visible)
    else:
        mask = df["Modelo"].map(lambda m: bool(visible.get(m, True)))
    return df[mask].reset_index(drop=True)


def build_results_tables(
    metrics_data: Mapping[str, Mapping],
    *,
    taxonomy: Mapping[str, tuple[str, str]] | None = None,
    visible: Mapping[str, bool] | Callable[[str], bool] | None = None,
    horizons: Sequence[int] = HORIZONS,
    metrics: Sequence[str] = tuple(METRIC_LABELS),
):
    """Structure raw per-split metrics and aggregated summaries into DataFrames.

    Returns ``(df_raw, df_results, df_visible)`` keyed by canonical model
    names (pass to :func:`with_model_labels` when displaying tables).  ``mape``
    values stored as fractions (0-1) are converted to percentages.
    """
    import pandas as pd

    tax = taxonomy or {}
    records_raw = []
    for model, raw_data in metrics_data.items():
        data = normalize_metrics(raw_data)
        model_name = canonical_model(model)
        tipo, subtipo = tax.get(model_name, (model_type(model_name), "-"))
        for h in horizons:
            h_int = int(h)
            h_data = data.get(h_int)
            if not h_data:
                continue
            num_folds = max((len(v) for v in h_data.values()), default=0)
            for i in range(num_folds):
                record: dict[str, object] = {
                    "Modelo": model_name,
                    "Tipo": tipo,
                    "Subtipo": subtipo,
                    "Horizonte": h_int,
                    "Fold": i,
                }
                for m in metrics:
                    m_low = m.lower()
                    if m_low in h_data and i < len(h_data[m_low]):
                        value = h_data[m_low][i]
                        # MAPE is stored as a fraction (0-1); convert to %.
                        record[m.upper()] = value * 100.0 if m_low == "mape" else value
                records_raw.append(record)

    df_raw = pd.DataFrame(records_raw)
    if df_raw.empty:
        empty = pd.DataFrame(columns=["Modelo", "Tipo", "Subtipo", "Horizonte"])
        return df_raw, empty.copy(), empty.copy()

    agg = {}
    for m in metrics:
        col = m.upper()
        if col in df_raw.columns:
            agg[f"{col}_mean"] = (col, "mean")
            agg[f"{col}_std"] = (col, "std")

    df_results = (
        df_raw.groupby(["Modelo", "Tipo", "Subtipo", "Horizonte"])
        .agg(**agg)
        .reset_index()
    )
    order_map = {m: i for i, m in enumerate(MODEL_ORDER)}
    df_results["_orden"] = df_results["Modelo"].map(order_map).fillna(len(MODEL_ORDER))
    df_results = (
        df_results.sort_values(["Horizonte", "_orden"])
        .drop(columns="_orden")
        .reset_index(drop=True)
    )
    df_visible = _filter_visible(df_results, visible)
    return df_raw, df_results, df_visible


def baseline_improvements(
    df_results,
    df_visible=None,
    *,
    baseline: str = BASELINE_MODEL,
    metrics: Sequence[str] = RANK_METRICS,
):
    """Percentage improvement of each visible model over *baseline*.

    Baseline values come from *df_results* (so the table keeps working when
    the baseline is hidden in ``SHOW_MODELS``), while evaluated rows come from
    *df_visible* (excluding *baseline*).
    """
    import pandas as pd

    target = df_results if df_visible is None else df_visible
    base_rows = df_results[df_results["Modelo"] == baseline]
    if base_rows.empty:
        return pd.DataFrame(columns=["Modelo", "Tipo", "Subtipo", "Horizonte"])
    baseline_df = base_rows.set_index("Horizonte")

    improvements = []
    for _, row in target[target["Modelo"] != baseline].iterrows():
        h = row["Horizonte"]
        imp: dict[str, object] = {
            "Modelo": row["Modelo"],
            "Tipo": row["Tipo"],
            "Subtipo": row["Subtipo"],
            "Horizonte": h,
        }
        for metric in metrics:
            col = f"{metric.upper()}_mean"
            if (
                col not in df_results.columns
                or pd.isna(row.get(col))
                or h not in baseline_df.index
                or pd.isna(baseline_df.loc[h, col])
            ):
                continue
            base = float(baseline_df.loc[h, col])
            if base == 0.0:
                continue
            lower = METRIC_DIRECTION[metric.lower()] == "lower"
            gain = (base - float(row[col])) if lower else (float(row[col]) - base)
            imp[f"Mejora {metric.upper()} (%)"] = gain / abs(base) * 100.0
        improvements.append(imp)

    return pd.DataFrame(improvements)


def _metric_units_sentence(metric_key: str) -> str:
    """Caption sentence with the metric units (kept off the axis label)."""
    units = METRIC_UNITS.get(metric_key, "")
    return f"Values are expressed in {units}. " if units else ""


def plot_metric_comparison(
    df_visible,
    metric: str,
    filename: str | None = None,
    *,
    baseline: str | None = BASELINE_MODEL,
    horizons: Sequence[int] = HORIZONS,
    section: str | None = None,
    directory: str | Path | None = None,
    show: bool = True,
    caption: str | None = None,
    label: str | None = None,
    highlight_best: bool = True,
) -> SavedFigures:
    """Comparative bars of *metric* across horizons (mean ± 1 SD over splits).

    Bars are sorted from best to worst in each panel and colored by model type
    (secondary types hatched, see :func:`model_bar_style`).
    When *baseline* is present in *df_visible*, :func:`draw_baseline` draws a
    muted dashed line behind the bars and adds a single ``RFR baseline`` entry
    to the bottom legend, plus a hollow diamond on the RFR bar.
    With ``highlight_best=True`` (default) :func:`draw_best_bar_marker` places
    a gold star inside the best-scoring bar in each panel.

    A custom *caption* may contain ``{baseline_note}`` and ``{best_note}``,
    replaced by the matching clauses (empty when the element is not drawn).
    """
    key = metric.lower()
    col, std_col = f"{metric.upper()}_mean", f"{metric.upper()}_std"
    if col not in df_visible.columns:
        print(f"No visible models with {metric}; figure skipped.")
        return SavedFigures()
    pool = df_visible.dropna(subset=[col])
    if pool.empty:
        print(f"No visible models with {metric}; figure skipped.")
        return SavedFigures()

    std_all = pool[std_col].fillna(0.0) if std_col in pool.columns else 0.0
    upper = float((pool[col] + std_all).max())
    lower = min(0.0, float((pool[col] - std_all).min()))
    span = max(upper - lower, 1e-9)

    fig, axes = new_horizon_figure(horizons, sharey=True)
    axes[0].set_ylim(lower - (0.12 * span if lower < 0 else 0.0), upper + 0.22 * span)
    lower_is_better = METRIC_DIRECTION[key] == "lower"
    for ax, h in zip(axes, horizons):
        df_h = (
            pool[pool["Horizonte"] == h]
            .sort_values(col, ascending=lower_is_better)
        )
        x = np.arange(len(df_h))
        std = df_h[std_col].fillna(0.0).to_numpy() if std_col in df_h.columns else None
        types = [model_type(m) for m in df_h["Modelo"]]
        bars = draw_model_bars(ax, x, df_h[col], types, by_type=True, yerr=std)
        annotate_bars(ax, bars, fmt=METRIC_FORMATS[key], yerr=std)
        if lower < 0:
            ax.axhline(0, color=BAR_EDGE_COLOR, linewidth=LINE_WIDTH_AXES, zorder=4)
        if baseline:
            rf = df_h.loc[df_h["Modelo"] == baseline, col]
            if not rf.empty:
                x_rf = x[(df_h["Modelo"] == baseline).to_numpy()]
                draw_baseline(ax, float(rf.iloc[0]), x=float(x_rf[0]))
        # Gold star inside the best bar
        best = best_index(df_h[col], key) if highlight_best else None
        if best is not None:
            draw_best_bar_marker(ax, bars[best],
                                 yerr=float(std[best]) if std is not None else 0.0)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [model_label(m) for m in df_h["Modelo"]],
            rotation=XTICK_ROTATION, ha="right", rotation_mode="anchor",
        )
    axes[0].set_ylabel(METRIC_AXIS_LABELS[key])

    handles = legend_handles([t for t in TYPE_COLORS if t in set(pool["Tipo"])], by_type=True)
    has_baseline = bool(baseline and baseline in set(pool["Modelo"]))
    if has_baseline:
        handles.append(baseline_legend_handle())
    if highlight_best:
        handles.append(best_marker_handle(f"Best {METRIC_LABELS[key]}"))
    add_figure_legend(fig, handles=handles)

    if caption is None:
        caption = (
            f"{METRIC_LABELS[key]} by model and forecast horizon. "
            f"{_metric_units_sentence(key)}"
        )
    else:
        caption = (caption
                   .replace("{baseline_note}", "")
                   .replace("{best_note}", ""))

    return _finish(fig, filename, section=section, directory=directory,
                   show=show, caption=caption, label=label)


def plot_metric_by_split(
    df_raw,
    metric: str,
    filename: str | None = None,
    *,
    visible: Mapping[str, bool] | Callable[[str], bool] | None = None,
    highlight_best: bool = True,
    horizons: Sequence[int] = HORIZONS,
    section: str | None = None,
    directory: str | Path | None = None,
    show: bool = True,
    caption: str | None = None,
    label: str | None = None,
) -> SavedFigures:
    """Plot *metric* across the training splits (60-90 %), one line per model.

    With ``highlight_best=True`` (default), :func:`draw_best_marker` marks the
    best value of each panel.
    """
    key, col = metric.lower(), metric.upper()
    if col not in df_raw.columns:
        print(f"No {metric} in the results; figure skipped.")
        return SavedFigures()
    data = _filter_visible(df_raw, visible).dropna(subset=[col])
    present = [m for m in MODEL_ORDER if m in set(data["Modelo"])]
    if not present:
        print(f"No visible models with {metric}; figure skipped.")
        return SavedFigures()
    fig, axes = new_horizon_figure(horizons, sharey=True)
    for ax, h in zip(axes, horizons):
        x = set_split_axis(ax)
        points_x, points_y = [], []
        for model in present:
            values = (
                data[(data["Modelo"] == model) & (data["Horizonte"] == h)]
                .sort_values("Fold")[col]
                .to_numpy(dtype=float)
            )
            if values.size == 0:
                continue
            ax.plot(x[: values.size], values, **model_line_style(model))
            points_x.extend(x[: values.size])
            points_y.extend(values)
        best = best_index(points_y, key) if highlight_best else None
        if best is not None:
            draw_best_marker(ax, points_x[best], points_y[best])
    axes[0].set_ylabel(METRIC_AXIS_LABELS[key])

    handles = legend_handles(present, kind="marker")
    if highlight_best:
        handles.append(best_marker_handle(f"Best {METRIC_LABELS[key]}"))
    add_figure_legend(fig, handles=handles)
    return _finish(fig, filename, section=section, directory=directory,
                   show=show, caption=caption, label=label)


def horizon_ranking(
    df_visible,
    *,
    metrics: Sequence[str] = RANK_METRICS,
    horizons: Sequence[int] = HORIZONS,
):
    """Rank visible models at each horizon and metric (1 = best)."""
    import pandas as pd

    rank_records = []
    for metric in metrics:
        col = f"{metric.upper()}_mean"
        if col not in df_visible.columns:
            continue
        pool = df_visible.dropna(subset=[col])
        ascending = METRIC_DIRECTION[metric.lower()] == "lower"
        for h in horizons:
            sub = pool[pool["Horizonte"] == h].sort_values(col, ascending=ascending)
            for rank, (_, row) in enumerate(sub.iterrows(), start=1):
                rank_records.append({
                    "Metrica": metric,
                    "Horizonte": h,
                    "Modelo": row["Modelo"],
                    "Ranking": rank,
                    "Valor": row[col],
                })
    return pd.DataFrame(rank_records)


def ranking_summary_tables(df_ranking, *, apply_labels: bool = True):
    """Build ``(rank_pivot, best_wide, inversions)`` from :func:`horizon_ranking`."""
    import pandas as pd

    if df_ranking.empty:
        empty = pd.DataFrame()
        return empty, empty.copy(), empty.copy()

    rank_pivot = (
        df_ranking.pivot_table(index=["Metrica", "Modelo"], columns="Horizonte", values="Ranking")
        .rename(columns={1: "1d", 7: "7d", 120: "120d"})
    )
    if "120d" in rank_pivot.columns and "1d" in rank_pivot.columns:
        rank_pivot["Delta(120d-1d)"] = rank_pivot["120d"] - rank_pivot["1d"]
    if apply_labels:
        rank_pivot = with_model_labels(rank_pivot.reset_index()).set_index(["Metrica", "Modelo"])
    rank_pivot = rank_pivot.sort_index()

    best_by_horizon = (
        df_ranking.sort_values(["Metrica", "Horizonte", "Ranking"])
        .groupby(["Metrica", "Horizonte"])
        .head(1)[["Metrica", "Horizonte", "Modelo"]]
    )
    best_wide = (
        best_by_horizon.pivot(index="Metrica", columns="Horizonte", values="Modelo")
        .rename(columns={1: "Mejor 1d", 7: "Mejor 7d", 120: "Mejor 120d"})
    )
    if apply_labels:
        best_wide = with_model_labels(best_wide, columns=best_wide.columns)
    inversions = best_wide[best_wide.nunique(axis=1) > 1]
    return rank_pivot, best_wide, inversions


def plot_ranking_by_horizon(
    df_ranking,
    *,
    metrics: Sequence[str] = RANK_METRICS,
    horizons: Sequence[int] = HORIZONS,
    filename: str | None = None,
    section: str | None = None,
    directory: str | Path | None = None,
    show: bool = True,
    caption: str | None = None,
    label: str | None = None,
    highlight_best: bool = False,
) -> SavedFigures:
    """2x2 panel showing model rank evolution across forecast horizons.

    Rank 1 is already the top row, so no best-model marker is drawn by default;
    ``highlight_best=True`` adds :func:`draw_best_marker` at every horizon.
    """
    if df_ranking.empty:
        print("No ranking data; figure skipped.")
        return SavedFigures()

    horizon_pos = {h: i for i, h in enumerate(horizons)}
    ncols = 2 if len(metrics) > 1 else 1
    nrows = math.ceil(len(metrics) / ncols)
    fig, axes = new_figure(nrows, ncols, height=2.0 * nrows, sharex=True, squeeze=False)
    for i_ax, (ax, metric) in enumerate(zip(axes.ravel(), metrics)):
        sub_metric = df_ranking[df_ranking["Metrica"] == metric]
        model_pool = [m for m in MODEL_ORDER if m in set(sub_metric["Modelo"])]
        for model in model_pool:
            sub_model = sub_metric[sub_metric["Modelo"] == model].sort_values("Horizonte")
            ax.plot(sub_model["Horizonte"].map(horizon_pos), sub_model["Ranking"],
                    **model_line_style(model))
        if highlight_best:
            for h in sub_metric.loc[sub_metric["Ranking"] == 1, "Horizonte"].unique():
                if h in horizon_pos:
                    draw_best_marker(ax, horizon_pos[h], 1)
        ax.set_title(panel_label(i_ax, METRIC_LABELS[metric.lower()]))
        ax.set_xticks(list(horizon_pos.values()))
        ax.set_xticklabels([HORIZON_LABELS.get(h, f"{h}-day") for h in horizons])
        ax.set_xlim(-0.2, len(horizons) - 0.8)
        n_models = max(len(model_pool), 1)
        ax.set_yticks(range(1, n_models + 1))
        ax.set_ylim(n_models + 0.5, 0.5)   # rank 1 at top
    for ax in axes.ravel()[len(metrics):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel(LABEL_HORIZON)
    for ax in axes[:, 0]:
        ax.set_ylabel("Rank (1 = best)")

    legend_models = [m for m in MODEL_ORDER if m in set(df_ranking["Modelo"])]
    handles = legend_handles(legend_models, kind="marker")
    if highlight_best:
        handles.append(best_marker_handle())
    add_figure_legend(fig, handles=handles)
    return _finish(fig, filename, section=section, directory=directory,
                   show=show, caption=caption, label=label)


def plot_error_by_weekday(
    models: Sequence[str] = MODEL_ORDER,
    *,
    horizons: Sequence[int] = HORIZONS,
    splits: Sequence[int] = SPLITS,
    dates=None,
    weekdays: Sequence[str] = WEEKDAY_LABELS,
    filename: str | None = None,
    section: str | None = None,
    directory: str | Path | None = None,
    show: bool = True,
    caption: str | None = None,
    label: str | None = None,
) -> SavedFigures:
    """Mean absolute error by weekday across all splits' stored predictions."""
    import pandas as pd

    dates_series = load_dates() if dates is None else dates
    ordered_models = [canonical_model(m) for m in models]
    errors: dict[tuple[str, int], pd.DataFrame] = {}
    for model in ordered_models:
        for h in horizons:
            frames = [
                pd.DataFrame({
                    "weekday": dates_series.iloc[p["indices"]].dt.dayofweek.to_numpy(),
                    "abs_error": np.abs(p["y_real"] - p["y_pred"]),
                })
                for split in splits
                if (p := load_predictions(model, h, split)) is not None
            ]
            if frames:
                errors[(model, h)] = pd.concat(frames, ignore_index=True)

    error_models = [m for m in ordered_models if any((m, h) in errors for h in horizons)]
    if not errors:
        print("No stored predictions: run notebooks 01_rf.ipynb to 04_ensemble.ipynb first.")
        return SavedFigures()

    fig, axes = new_horizon_figure(horizons, sharey=True)
    x = np.arange(len(weekdays))
    for ax, h in zip(axes, horizons):
        for model in error_models:
            frame = errors.get((model, h))
            if frame is None:
                continue
            means = (
                frame.groupby("weekday")["abs_error"].mean()
                .reindex(range(len(weekdays)))
                .to_numpy(dtype=float)
            )
            ax.plot(x, means, **model_line_style(model))
        ax.set_xticks(x)
        ax.set_xticklabels(weekdays)
        ax.set_xlabel("Day of the week")
    axes[0].set_ylabel(METRIC_AXIS_LABELS["mae"])
    add_figure_legend(fig)

    if caption is not None:
        shown = ", ".join(model_label(m) for m in error_models)
        caption = caption.replace("{models}", shown)
    return _finish(fig, filename, section=section, directory=directory,
                   show=show, caption=caption, label=label)


# ===========================================================================
# COMMAND LINE
# ===========================================================================

def _configure_stdout() -> None:
    """Force UTF-8 CLI output so separators render on Windows consoles."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # pragma: no cover
            pass


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (font installation / verification / summary)."""
    _configure_stdout()
    parser = argparse.ArgumentParser(
        prog="plot_style.py",
        description="Project-wide figure style and Latin Modern font installer "
                    "for surgcast-hpm.",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--install-fonts", action="store_true",
                        help="download Latin Modern from CTAN and register it")
    action.add_argument("--check", action="store_true",
                        help="report which serif font Matplotlib resolves")
    parser.add_argument("--force", action="store_true",
                        help="re-download fonts even if already installed")
    args = parser.parse_args(argv)

    if args.install_fonts:
        install_lm_fonts(force=args.force)
        print()
        return 0 if verify_fonts() else 1
    if args.check:
        return 0 if verify_fonts() else 1

    print_conventions()
    if not lm_fonts_available():
        print("Latin Modern is not installed.")
        print("Install it with:  python src/plot_style.py --install-fonts\n")
    else:
        verify_fonts()
    return 0


if __name__ == "__main__":
    sys.exit(main())
