"""Summaries and identical manuscript styling for Figures 1, 2, and 3."""

from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ("GML m=5", "GML m=7", "GML m=9", "EM/MLE", "MoM")
STYLES = (
    ("#0072B2", "o", "-", 2.7, 3),
    ("#E69F00", "s", "-", 2.7, 3),
    ("#009E73", "D", "-", 2.7, 3),
    ("#30343B", "^", "--", 2.2, 2),
    ("#75675C", "v", ":", 2.2, 2),
)
FILENAMES = {1: "fig1.png", 2: "fig2.png", 3: "noise_scale.png"}
KEYS = ["figure", "panel", "x", "n", "method"]
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
RUNS = ROOT / "runs.csv.gz"
EXPECTED = ROOT / "expected.csv"


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def summarize(raw):
    if raw.duplicated([*KEYS, "rep"]).any():
        raise ValueError("Duplicate simulation records")
    rows = []
    for key, group in raw.groupby(KEYS, sort=True):
        is_runtime = key[0] == 2
        values = group["seconds" if is_runtime else "loss"].to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"Invalid observations: {key}")
        mean = float(values.mean())
        se = float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.
        statistic = mean if is_runtime else np.sqrt(mean)
        if not is_runtime:
            se = se/(2.*statistic) if statistic else 0.
        rows.append(dict(zip(KEYS, key)) | dict(value=statistic, se=se, count=len(values)))
    return pd.DataFrame(rows)


def configure():
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 13,
        "axes.labelsize": 15,
        "axes.titlesize": 16,
        "legend.fontsize": 14,
        "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5,
        "axes.linewidth": 1.0,
        "lines.markersize": 6.5,
        "savefig.dpi": 300,
    })


def curves(ax, rows, group, labels):
    for (key, label), (color, marker, linestyle, lw, zorder) in zip(labels, STYLES):
        part = rows[rows[group].eq(key)].sort_values("x")
        ax.errorbar(part.x, part.value, yerr=part.se, label=label, color=color,
                    marker=marker, linestyle=linestyle, linewidth=lw, markersize=6.5,
                    markeredgewidth=.9, markeredgecolor="white" if zorder == 3 else color,
                    capsize=2.6, elinewidth=1., zorder=zorder)
    ax.grid(True, which="major", color="#D9D9D9", linewidth=.65, alpha=.8)
    ax.grid(True, which="minor", color="#EEEEEE", linewidth=.45, alpha=.65)
    ax.tick_params(direction="out", length=3.5, width=.75)
    for spine in ax.spines.values():
        spine.set_color("#555555")


def draw(number, data, output):
    import matplotlib.pyplot as plt

    accuracy, scale = number == 1, number == 3
    fig, axes = plt.subplots(2 if accuracy else 1, 2, figsize=(12.8, 8.8 if accuracy else 4.9))
    panels = "abcd" if accuracy else "ab"
    size = "k=m=5" if scale else "k=5"
    titles = {
        "a": "(a) Gaussian noise ($" + size + "$)",
        "b": r"(b) $t_{5.5}$ noise ($" + size + "$)",
        "c": r"(c) Contamination proportion ($k=3$)",
        "d": r"(d) Contamination location ($k=3$)",
    }
    labels = ([(n, rf"$n=10^{power}$") for n, power in ((1000, 3), (10000, 4), (100000, 5))]
              if scale else [(method, method) for method in METHODS])
    for panel, ax in zip(panels, axes.flat):
        rows = data[data.panel.eq(panel)]
        curves(ax, rows, "n" if scale else "method", labels)
        ax.set_title(titles[panel], pad=10, fontweight="semibold")
        ax.set_ylabel("Average runtime (seconds)" if number == 2 else "RMSE")
        if scale:
            ax.set_xscale("log")
            ax.set_xlim(.185, 5.4)
            ax.set_ylim(0, .6)
            ax.set_xticks([.2, .5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
            ax.set_xlabel(r"Noise scale $\sigma$")
        elif panel in "ab":
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(r"Sample size $n$")
        elif panel == "c":
            ax.set_xlabel(r"Contamination proportion $\epsilon$")
            ax.set_xlim(-.003, .083)
        else:
            ax.set_xlabel(r"Cauchy center $a$")
            ax.set_xlim(-.15, 5.15)

    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(.5, .998 if accuracy else 1.01),
               ncol=len(labels), frameon=False, handlelength=2.6, columnspacing=1.25)
    if accuracy:
        fig.subplots_adjust(left=.085, right=.985, bottom=.085, top=.895, wspace=.27, hspace=.36)
    else:
        fig.subplots_adjust(left=.085, right=.985, bottom=.18, top=.79, wspace=.27)
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)
