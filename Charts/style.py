"""Shared plotting style for paper-quality charts.

Importing this module configures matplotlib globally (rcParams) and exposes
a few named color palettes the chart scripts consume.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

# Resolve the seaborn-whitegrid style across matplotlib versions.
for _candidate in ("seaborn-v0_8-whitegrid", "seaborn-whitegrid"):
    if _candidate in plt.style.available:
        plt.style.use(_candidate)
        break

mpl.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.0,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.labelweight": "semibold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#cccccc",
    "font.family": "DejaVu Sans",
})


# REGLAR gets a hero color; baselines a vibrant Set2-ish palette so every
# method is visually distinct on grouped bars.
REGLAR_COLOR = "#C2185B"   # magenta-rose — pops against the muted baseline tones

FAMILY_COLORS = {
    "BM25":        "#1F77B4",  # steel blue
    "BM25+Rerank": "#2CA02C",  # green
    "DenseRAG":    "#FF7F0E",  # orange
    "HybridRAG":   "#9467BD",  # purple
    "GraphRAG":    "#17BECF",  # teal
    "MultiHopRAG": "#8C564B",  # brown
    "REGLAR":      REGLAR_COLOR,
}

# Sequential progression for REGLAR's five approach variants.
APPROACH_COLORS = {
    "Vanilla RAG":           "#cccccc",
    "Labeled RAG":           "#FFC857",
    "Labeled-Graph RAG":     "#E9724C",
    "Recursive Labeled RAG": "#7B287D",
    "REGLAR":                REGLAR_COLOR,
}

DATASET_COLORS = {
    "2Wiki":   "#3F88C5",
    "Hotpot":  "#D7263D",
    "MuSiQue": "#2E8B57",
}

LLM_PALETTE = sns.color_palette("Set2", 8)


def annotate_bars(ax, fmt="{:.1f}", min_value=0.0, fontsize=8, color="#222"):
    """Write the height of each bar above it. Use after plotting."""
    for patch in ax.patches:
        h = patch.get_height()
        if h is None or (isinstance(h, float) and (h != h)):
            continue
        if h < min_value:
            continue
        x = patch.get_x() + patch.get_width() / 2
        ax.annotate(
            fmt.format(h),
            (x, h),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            color=color,
            xytext=(0, 1.5),
            textcoords="offset points",
        )


def figure(figsize=(9, 5)):
    """Create a figure + axes with consistent sizing."""
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax