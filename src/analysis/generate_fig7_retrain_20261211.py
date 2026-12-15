"""Fig 7 (per-node PICR_90 vs depth) for a 2026-12-11 retrained ensemble.

Port of generate_fig7_pernode_coverage_gauge401fix.py; same panels and style. Reads the
per-node table written by scripts/pernode_coverage_retrain_20261211.py:
  --ensemble-dir <dir> --final  -> <dir>/pernode_coverage.csv (test_temporal 2024)
  --csv <path>                  -> any table, e.g. pernode_coverage_val_modelsel.csv
Panel (b) uses the CSV's depth_quartile column (exclusive evaluator rule).

  python src/analysis/generate_fig7_retrain_20261211.py --ensemble-dir <dir> --final
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
BAR_COLOR = "#3D6EA6"
BAR_HIGHLIGHT = "#8C4A52"
TARGET_COLOR = "#33393E"
TARGET = 0.90


def style_axis(ax):
    ax.grid(axis="y", color="#E5E9EC", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ensemble-dir", type=Path)
    src.add_argument("--csv", type=Path)
    ap.add_argument("--final", action="store_true", help="required with --ensemble-dir (2024 table)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dpi", type=int, default=600)
    args = ap.parse_args()
    if args.ensemble_dir is not None:
        if not args.final:
            ap.error("--ensemble-dir reads the 2024 table and requires --final; use --csv for other tables")
        csv_path = args.ensemble_dir / "pernode_coverage.csv"
    else:
        csv_path = args.csv
    out = args.out or (ROOT / "paper" / "figures" / f"fig7_pernode_coverage_retrain_{csv_path.stem}.png")

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 15,
                         "axes.labelsize": 18, "xtick.labelsize": 12.5, "ytick.labelsize": 13,
                         "legend.fontsize": 12})
    df = pd.read_csv(csv_path)
    depth_cm = df["mean_depth_m"].to_numpy() * 100.0
    picr = df["picr_90"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))

    # (a) six equal-count depth bins
    ax = axes[0]
    style_axis(ax)
    edges = np.unique(np.quantile(depth_cm, np.linspace(0, 1, 7)))
    n_bins = len(edges) - 1
    bin_idx = np.clip(np.digitize(depth_cm, edges[1:-1]), 0, n_bins - 1)
    means, labels, colors, bins_out = [], [], [], []
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() < 5:
            continue
        val = float(picr[mask].mean())
        means.append(val)
        labels.append(f"{edges[b]:.0f}–{edges[b + 1]:.0f}")
        # The depth-group palette identifies depth groups, not threshold status.
        colors.append(BAR_HIGHLIGHT if b >= n_bins - 2 else BAR_COLOR)
        bins_out.append({"lo_cm": float(edges[b]), "hi_cm": float(edges[b + 1]),
                         "n_nodes": int(mask.sum()), "mean_picr_90": val})
    pos = np.arange(1, len(means) + 1)
    ax.plot(pos, means, color="#000000", linewidth=1.1, zorder=2)
    ax.scatter(pos, means, s=130, color=colors, edgecolor="#33393E", linewidth=1.1, zorder=3)
    ax.axhline(TARGET, color=TARGET_COLOR, linestyle=(0, (4, 2)), linewidth=1.2, zorder=1)
    for i, (xv, val) in enumerate(zip(pos, means)):
        offset = 22 if abs(val - TARGET) < 0.10 else 10
        if i == len(pos) - 1:
            ax.annotate(f"{val:.3f}", xy=(xv, val), xytext=(8, offset), textcoords="offset points",
                        ha="left", va="bottom", fontsize=12.5)
        else:
            ax.annotate(f"{val:.3f}", xy=(xv, val), xytext=(0, offset), textcoords="offset points",
                        ha="center", va="bottom", fontsize=12.5)
    ax.set_xticks(pos, labels)
    ax.set_xlabel("Mean SWMM reference depth bin (cm)")
    ax.set_ylabel("Mean PICR$_{90}$")
    ax.set_ylim(0, 1.12)
    ax.legend(handles=[
        Line2D([0], [0], marker="o", linestyle="None", markersize=9, markerfacecolor=BAR_COLOR,
               markeredgecolor="#33393E", label="Lower depth bins"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=9, markerfacecolor=BAR_HIGHLIGHT,
               markeredgecolor="#33393E", label="Two deepest depth bins"),
        Line2D([0], [0], color=TARGET_COLOR, linestyle=(0, (4, 2)), linewidth=1.2, label="0.90 target"),
    ], loc="lower left", frameon=True, framealpha=0.95, fontsize=10.5)
    ax.set_title("(a)", loc="left", fontsize=17, fontweight="bold")

    # (b) depth quartiles from the table
    ax = axes[1]
    style_axis(ax)
    q = df["depth_quartile"].to_numpy()
    q_means = [float(picr[q == k].mean()) for k in range(1, 5)]
    bars = ax.bar(["Q1", "Q2", "Q3", "Q4"], q_means,
                  color=[BAR_COLOR] * 3 + [BAR_HIGHLIGHT],
                  edgecolor="#33393E", linewidth=0.9, width=0.55, zorder=3)
    ax.axhline(TARGET, color=TARGET_COLOR, linestyle=(0, (4, 2)), linewidth=1.2, zorder=1)
    for bar, v in zip(bars, q_means):
        ax.annotate(f"{v:.3f}", xy=(bar.get_x() + bar.get_width() / 2, v), xytext=(0, 6),
                    textcoords="offset points", ha="center", va="bottom", fontsize=13)
    ax.set_ylabel("Mean PICR$_{90}$")
    ax.set_ylim(0, 1.18)
    ax.set_xlabel("Depth quartile")
    ax.set_xlim(-0.6, 3.6)
    ax.legend(handles=[
        Patch(facecolor=BAR_COLOR, edgecolor="#33393E", label="Q1–Q3"),
        Patch(facecolor=BAR_HIGHLIGHT, edgecolor="#33393E", label="Q4 (deepest)"),
        Line2D([0], [0], color=TARGET_COLOR, linestyle=(0, (4, 2)), linewidth=1.2, label="0.90 target"),
    ], loc="upper right", frameon=True, framealpha=0.95, fontsize=10, handletextpad=0.6)
    ax.set_title("(b)", loc="left", fontsize=17, fontweight="bold")

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    meta = {"csv": str(csv_path), "figure": str(out), "depth_bins": bins_out,
            "quartile_mean_picr_90": dict(zip(["Q1", "Q2", "Q3", "Q4"], q_means))}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
