"""Shared figure style and color palette, so every notebook's plots look the same.

The style is the one used in the volatility-forecasting project; only the palette's names differ.

Usage in a notebook setup cell:
    from src import plotting
    plotting.apply_style()
    C = plotting.COLORS
"""

import matplotlib.pyplot as plt

# One color per kind of series, reused across notebooks so a reader can recognise a series by color alone.
# Plain matplotlib defaults only
COLORS = {
    "target": "tab:blue",        # the realized move (the target) and anything measured on it
    "prediction": "tab:orange",  # model predictions
    "alt": "tab:green",          # a second model drawn on the same axes
    "cost": "tab:red",           # the bid-ask spread, the cost side of a comparison
    "neutral": "tab:gray",       # counts, reference lines, the zero forecast
}


def apply_style():
    """Set matplotlib defaults for the whole notebook (size, grid, spines, fonts, lines)."""
    plt.rcParams.update({
        "figure.figsize": (12, 5),
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.xmargin": 0,             # x-axis ends where the data end
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "lines.linewidth": 0.9,
        "legend.frameon": False,
        "legend.fontsize": 10,
    })
