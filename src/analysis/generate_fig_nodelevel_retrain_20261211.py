"""Node-level dynamics figure, legacy vs aligned main (2026-12-11 retrain).

Reads, per ensemble dir, pertraj_<split>.npz and eval.json written by
scripts/eval_aligned_ensemble_20261211.py (arrays are (sample, node); a trajectory is
one node's depth series in one sample = event x parameter set). Definitions are the
evaluator's:
  trajectory NSE    1 - sse/sst, computable when std(y) = sqrt(sst/T) >= 0.01 m
  peak timing error (argmax pred - argmax true) * dt / 60  [min], wet trajectories
                    (true peak >= 0.05 m)
  depth quartile    node mean depth over the split (yb averaged over samples),
                    1 + searchsorted(percentile edges [25,50,75], side="right")
Panels
  (a) ECDF of trajectory NSE (x clipped to [-2, 1] for display; medians marked)
  (b) ECDF of |peak timing error| on wet trajectories (30-min line)
  (c) median trajectory NSE per event
  (d) median trajectory NSE per node-depth quartile
With several dirs per arm (seeds), (a)/(b) pool all trajectories and (c)/(d) show the
mean over seeds of the per-seed median with the seeds as dots.

  python src/analysis/generate_fig_nodelevel_retrain_20261211.py \
      --main <dir> [<dir> ...] --legacy <dir> [<dir> ...] [--split val_modelsel]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# Paired-arm palette from generate_fig4_ablation_confirmatory_gauge401fix.py:
# proposed/main uses WITH_COLOR; baseline/legacy uses WITHOUT_COLOR.
ARM_STYLE = {"legacy": {"color": "#B07A93", "label": "Summary-rainfall baseline"},
             "main": {"color": "#A3C4D9", "label": "Time-aligned model"}}
GRID = "#E5E9EC"
STD_MIN = 0.01
WET = 0.05


def load_dir(d: Path, split: str):
    z = np.load(d / f"pertraj_{split}.npz", allow_pickle=False)
    T = 100
    sst, sse = z["sst"].astype(np.float64), z["sse"].astype(np.float64)
    ok = np.sqrt(sst / T) >= STD_MIN
    nse = np.where(ok, 1 - sse / np.where(ok, sst, 1.0), np.nan)
    wet = z["mt"] >= WET
    dtmin = (z["tp"].astype(np.float64) - z["tt"]) * (z["dt"][:, None] / 60.0)
    node_mean = z["yb"].astype(np.float64).mean(0)
    edges = np.quantile(node_mean, [0, .25, .5, .75, 1])
    quart = 1 + np.searchsorted(edges[1:-1], node_mean, side="right")
    events = z["event_id"].astype(str)
    ev = json.loads((d / "eval.json").read_text(encoding="utf-8"))[split]
    per_event = {e: float(np.nanmedian(nse[events == e])) for e in sorted(set(events))}
    per_q = {f"Q{k}": float(np.nanmedian(nse[:, quart == k])) for k in range(1, 5)}
    check = {"traj_nse_median": (float(np.nanmedian(nse)), ev["traj_nse_median"]),
             "peak_timing_within_30min": (float((np.abs(dtmin[wet]) <= 30).mean()), ev["peak_timing_within_30min"])}
    return {"nse": nse[np.isfinite(nse)], "abs_timing": np.abs(dtmin[wet]), "per_event": per_event,
            "per_quartile": per_q, "check_vs_eval_json": check,
            "picr_by_depth_quartile": ev.get("PICR_by_depth_quartile")}


def ecdf(ax, values, color, label, clip=None):
    v = np.sort(values if clip is None else np.clip(values, *clip))
    ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=color, linewidth=2.0, label=label)


def style_axis(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def grouped(ax, keys, arms, data, ylabel, xlabel):
    width = 0.38
    x = np.arange(len(keys))
    for j, arm in enumerate(arms):
        per_seed = np.array([[r[k] for k in keys] for r in data[arm]])   # seeds x keys
        off = (j - (len(arms) - 1) / 2) * width
        ax.bar(x + off, per_seed.mean(0), width, color=ARM_STYLE[arm]["color"], edgecolor="#35414A",
               linewidth=0.9, label=ARM_STYLE[arm]["label"], zorder=3)
        if per_seed.shape[0] > 1:
            for row in per_seed:
                ax.scatter(x + off, row, s=14, color="#222222", zorder=4)
    ax.axhline(0, color="#65717C", linewidth=0.9)
    ax.set_xticks(x, keys)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", nargs="+", type=Path, required=True)
    ap.add_argument("--legacy", nargs="+", type=Path, required=True)
    ap.add_argument("--split", default="val_modelsel", choices=["val_modelsel", "test_temporal"])
    ap.add_argument("--final", action="store_true", help="required for --split test_temporal")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dpi", type=int, default=600)
    args = ap.parse_args()
    if args.split == "test_temporal" and not args.final:
        ap.error("test_temporal (2024) requires --final")
    out = args.out or ROOT / "paper" / "figures" / f"fig_nodelevel_retrain_{args.split}.png"
    # Typography and panel letters match the original per-node coverage figure.
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 15,
                         "axes.labelsize": 18, "xtick.labelsize": 12.5, "ytick.labelsize": 13,
                         "legend.fontsize": 12})

    arms = ["legacy", "main"]
    data = {arm: [load_dir(d, args.split) for d in getattr(args, arm)] for arm in arms}

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0))
    ax = axes[0, 0]
    for arm in arms:
        pooled = np.concatenate([r["nse"] for r in data[arm]])
        ecdf(ax, pooled, ARM_STYLE[arm]["color"], f"{ARM_STYLE[arm]['label']} (median {np.median(pooled):.2f})",
             clip=(-2, 1))
        ax.axvline(np.median(pooled), color=ARM_STYLE[arm]["color"], linestyle=":", linewidth=1.2)
    ax.set_xlim(-2, 1)
    ax.set_xlabel("Trajectory NSE (clipped at $-$2)")
    ax.set_ylabel("Cumulative fraction")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    ax = axes[0, 1]
    xmax = max(np.percentile(np.concatenate([r["abs_timing"] for r in data[a]]), 99) for a in arms)
    for arm in arms:
        pooled = np.concatenate([r["abs_timing"] for r in data[arm]])
        ecdf(ax, pooled, ARM_STYLE[arm]["color"],
             f"{ARM_STYLE[arm]['label']} ({(pooled <= 30).mean():.0%} within 30 min)")
    ax.axvline(30, color="#33393E", linestyle=(0, (4, 2)), linewidth=1.2)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("|Peak timing error| (min), wet trajectories")
    ax.set_ylabel("Cumulative fraction")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)

    events = sorted(data["main"][0]["per_event"])
    grouped(axes[1, 0], events, arms, {a: [r["per_event"] for r in data[a]] for a in arms},
            "Median trajectory NSE", "Event")
    grouped(axes[1, 1], ["Q1", "Q2", "Q3", "Q4"], arms, {a: [r["per_quartile"] for r in data[a]] for a in arms},
            "Median trajectory NSE", "Node depth quartile (Q1 shallowest)")
    axes[1, 1].legend(loc="upper left", frameon=True, framealpha=0.95)
    for ax, tag in zip(axes.flat, "abcd"):
        style_axis(ax)
        ax.set_title(f"({tag})", loc="left", fontsize=17, fontweight="bold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    meta = {"split": args.split, "figure": str(out),
            "dirs": {a: [str(d) for d in getattr(args, a)] for a in arms},
            "per_arm": {a: [{"per_event_median_nse": r["per_event"], "per_quartile_median_nse": r["per_quartile"],
                             "pooled_median_nse": float(np.median(r["nse"])),
                             "frac_within_30min": float((r["abs_timing"] <= 30).mean()),
                             "check_vs_eval_json(computed, eval.json)": r["check_vs_eval_json"],
                             "picr_by_depth_quartile(eval.json)": r["picr_by_depth_quartile"]}
                            for r in data[a]] for a in arms}}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
