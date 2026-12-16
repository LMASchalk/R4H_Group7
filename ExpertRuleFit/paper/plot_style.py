"""Colours, the matplotlib style and the violin shape shared by the paper figures."""
import matplotlib.pyplot as plt
import numpy as np

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
GRAYS = ["#f6f5f2", "#e1e0d9", "#c3c2b7", "#a3a29a", "#898781", "#6e6d68", "#52514e"]


def style():
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
        "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": False, "axes.spines.top": False,
        "axes.spines.right": False, "savefig.facecolor": SURFACE})


def resolution(v, steps=(10, 5, 1, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001), share=0.95):
    """Coarsest rounding step that at least 95% of the values sit on, 0 for continuous values."""
    s = v[:200000]
    for r in steps:
        if np.mean(np.isclose(np.round(s / r) * r, s, atol=1e-6)) >= share:
            return r
    return 0


def kde_shape(v, n=512):
    """Gaussian kernel density of all values (silverman bandwidth), drawn between the extreme tukey fences."""
    q1, q3 = np.percentile(v, [25, 75])
    lo_f, hi_f = q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)
    inside = v[(v >= lo_f) & (v <= hi_f)]
    a, b = inside.min(), inside.max()
    res = resolution(v)  # recorded rounding step, so rounded values do not ripple
    h = max(1.06 * min(v.std(), (q3 - q1) / 1.34) * len(v) ** -0.2, res, (b - a) / 1000 or 1e-6)
    edges = np.linspace(a - 3 * h, b + 3 * h, n + 1)
    counts, _ = np.histogram(v, edges)
    dx = edges[1] - edges[0]
    half_k = min(int(np.ceil(4 * h / dx)), n // 2)
    x = np.arange(-half_k, half_k + 1)
    dens = np.convolve(counts, np.exp(-0.5 * (x * dx / h) ** 2), mode="same")
    mids = (edges[:-1] + edges[1:]) / 2
    keep = (mids >= a) & (mids <= b)
    y = np.concatenate([[a], mids[keep], [b]])
    w = np.interp(y, mids, dens)
    return y, w / w.max()
