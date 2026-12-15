"""Regenerate fig_swmm_validation for the timestamp+gauge-corrected SWMM
ensemble. Reads results/timecorrected_v2/swmm_raw_performance_gauge401fix.json
(sets 7/31/46 x three evaluation periods). Output filename is suffixed
_gauge401fix so the original figure is left untouched.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "results" / "timecorrected_v2" / "swmm_raw_performance_gauge401fix.json"
OUTPUT = ROOT / "paper" / "figures" / "fig_swmm_validation_gauge401fix.png"

SETS = ["7", "31", "46"]
SET_LABELS = {sid: f"Param. set {sid}" for sid in SETS}
PERIODS = [("val_modelsel", "2022\n(model-sel.)"), ("val_conformal", "2023\n(interval cal.)"), ("test_temporal", "2024\n(temporal eval.)")]
COLORS = {"7": "#D9A536", "31": "#C86B4A", "46": "#7FA8C4"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 14,
    "axes.labelsize": 16,
    "xtick.labelsize": 12,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
})


def style_axis(ax):
    ax.grid(axis="y", color="#E5E9EC", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))

    x = np.arange(len(PERIODS))
    width = 0.25

    ax = axes[0]
    for i, sid in enumerate(SETS):
        vals = [data[key][sid]["pooled_NSE"] for key, _ in PERIODS]
        ax.bar(x + (i - 1) * width, vals, width, label=SET_LABELS[sid], color=COLORS[sid],
               edgecolor="#33393E", linewidth=0.8, zorder=3)
    ax.axhline(0, color="#555555", linewidth=1.0, zorder=2)
    ax.set_xticks(x, [lbl for _, lbl in PERIODS])
    ax.set_ylabel("Pooled NSE")
    ax.set_title("(a) Pooled NSE", loc="left", fontsize=15)
    ax.legend(loc="lower left", frameon=True, fontsize=10.5)
    style_axis(ax)

    ax = axes[1]
    for i, sid in enumerate(SETS):
        vals = [data[key][sid]["pearson_r"]["mean"] for key, _ in PERIODS]
        ax.bar(x + (i - 1) * width, vals, width, label=SET_LABELS[sid], color=COLORS[sid],
               edgecolor="#33393E", linewidth=0.8, zorder=3)
    ax.set_xticks(x, [lbl for _, lbl in PERIODS])
    ax.set_ylabel("Mean Pearson $r$ across station-event pairs")
    ax.set_ylim(0, 1.0)
    ax.set_title("(b) Mean Pearson $r$", loc="left", fontsize=15)
    ax.legend(loc="upper right", frameon=True, fontsize=10.5)
    style_axis(ax)

    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=600, bbox_inches="tight", facecolor="white")
    print("Saved ->", OUTPUT)


if __name__ == "__main__":
    main()
