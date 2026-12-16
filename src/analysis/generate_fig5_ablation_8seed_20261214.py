"""Figure 5 from the verified saved-JSON aggregation; never runs inference.

Retains the approved draft's Times fonts, colours, edges, panel labels,
legend frames, dimensions, and spacing. All plotted values and annotations
come from nocont_8seed_summary.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.analysis.generate_fig5_violation_layout_20261214 import (
    configure_style, legend, panel_label, style_axis, EDGE_COLOR,
    WITH_COLOR, WITHOUT_COLOR,
)

ROOT = PROJECT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "results/final_aggregate_20261211/nocont_8seed_summary.json")
    parser.add_argument("--secondary", type=Path, default=ROOT / "results/continuity_secondary_20261214/summary_8seed.json")
    parser.add_argument("--out", type=Path, default=ROOT / "paper/figures/fig5_ablation")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    raw = args.summary.read_bytes()
    summary = json.loads(raw)
    assert summary["sanity_check"]["passed"]
    seeds = summary["seeds"]
    block = summary["splits"]["test_temporal"]
    sec_raw = args.secondary.read_bytes()
    sec = json.loads(sec_raw)
    assert sec["seeds"] == seeds
    sec_block = sec["splits"]["test_temporal"]
    configure_style()
    group_step, bar_width = 1.75, 0.52
    pair_offset = bar_width / 2 + 0.04
    x = np.arange(len(seeds), dtype=float) * group_step
    fig, axes = plt.subplots(1, 2, figsize=(18.8, 7.8), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.08, wspace=0.08)
    plotted = {"source": str(args.summary.relative_to(ROOT)),
               "source_sha256": hashlib.sha256(raw).hexdigest(),
               "split": "test_temporal", "year": block["year"], "seeds": seeds,
               "paired_difference_definition": "no continuity minus full model",
               "panel_b_source": str(args.secondary.relative_to(ROOT)),
               "panel_b_source_sha256": hashlib.sha256(sec_raw).hexdigest(),
               "panel_b_definition": "secondary scale-normalised diagnostic (dt=300 s, node-wise peak-flux scaling, tol=0.01), event means",
               "panels": {}}
    for ax, metric, ylabel, tag, title in (
        (axes[0], "pooled_nse", "Pooled NSE", "(a)", "Prediction accuracy"),
        (axes[1], "secondary_violation_pct", "Continuity violation rate (%)", "(b)", "Continuity violations"),
    ):
        style_axis(ax)
        values = {}
        for arm, offset, color in (("main", -pair_offset, WITH_COLOR),
                                   ("nocont", pair_offset, WITHOUT_COLOR)):
            series = (sec_block[arm]["values_by_seed"] if metric == "secondary_violation_pct"
                      else block["arms"][arm][metric]["values_by_seed"])
            y = np.array([series[str(s)] for s in seeds])
            values[arm] = y.tolist()
            ax.bar(x + offset, y, bar_width, color=color, edgecolor=EDGE_COLOR,
                   linewidth=0.9, zorder=3)
            if tag == "(b)":
                for xi, yi in zip(x + offset, y):
                    rate_label = f"{yi:.0f}%" if yi == 0 else f"{yi:.1f}%"
                    # 2026-12-15: with-continuity labels end at the bar's right edge so they
                    # do not run into the neighbouring no-continuity bar (user request).
                    if arm == "main":
                        ax.annotate(rate_label, (xi + bar_width / 2, yi),
                                    xytext=(0, 5), textcoords="offset points",
                                    ha="right", va="bottom", fontsize=14.5, zorder=5)
                    else:
                        ax.annotate(rate_label, (xi, yi),
                                    xytext=(0, 5), textcoords="offset points",
                                    ha="center", va="bottom", fontsize=14.5, zorder=5)
        ax.set_xticks(x, [str(s) for s in seeds])
        ax.set_xlabel("Ensemble seed")
        ax.set_xlim(x[0] - 1.0, x[-1] + 1.0)
        ax.set_ylabel(ylabel)
        panel_label(ax, tag)
        ax.text(0.0, 1.14, title, transform=ax.transAxes, ha="left", va="center",
                fontsize=24, fontweight="bold")
        legend(ax)
        lo = min(min(v) for v in values.values())
        hi = max(max(v) for v in values.values())
        if tag == "(a)":
            # 2026-12-14: tighter axis (user: too much empty space above the bars);
            # 0.01 ticks, headroom only for the annotation.
            ax.set_ylim(np.floor(lo * 100 - 1.0) / 100, np.ceil(hi * 100 + 0.3) / 100)
            ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.01))
            # Draft annotation uses with-minus-without; record that sign explicitly.
            delta = -block["paired_nocont_minus_main"]["8_seed"][metric]["mean"]
            label = ("$-$" if delta < 0 else "+") + f"{abs(delta):.3f}"
            # 2026-12-15: in-panel difference annotation removed (the value is in the
            # Results text; user asked why it was there).
            plotted["mean_paired_nse_with_minus_without"] = delta
        else:
            ax.set_ylim(0, 112)
            ax.set_yticks(np.arange(0, 101, 20))
            values["y_scale"] = "linear"
        plotted["panels"][tag] = {"metric": metric, **values}
    stem = args.out.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"Title": "Continuity component ablation", "Author": "",
                "Subject": "Internal depth--auxiliary-flux consistency"}
    for suffix in (".png", ".pdf"):
        kwargs = {"bbox_inches": "tight", "facecolor": "white", "metadata": metadata}
        if suffix == ".png":
            kwargs["dpi"] = args.dpi
        fig.savefig(stem.with_suffix(suffix), **kwargs)
    plt.close(fig)
    stem.with_suffix(".json").write_text(json.dumps(plotted, indent=2) + "\n", encoding="utf-8")
    print(stem)


if __name__ == "__main__":
    main()
