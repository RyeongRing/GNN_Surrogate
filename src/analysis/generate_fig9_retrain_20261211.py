"""Figure 8 (Bellinge transfer, two panels) for a 2026-12-11 retrained ensemble (Codex C4).

Saved-cache renderer; no fine-tuning or fixed display metrics: everything comes from bellinge_retrain.npz written by
scripts/bellinge_retrain_20261211.py.
  (a) pooled NSE over the 5 held-out events: zero-shot vs adapted (node_head fine-tuned)
  (b) one held-out hydrograph: the node with peak reference depth >= 20 cm whose
      per-node adapted NSE is closest to the 75th percentile of that set; its sample
      with the largest reference peak (gauge401fix rule; --node/--sample override)
Time axis: minutes since event start (+ first_output_offset_s, 0 for all samples).
The Seocho in-domain NSE (eval.json val_modelsel, or test_temporal with --final) is
recorded in the metrics json only, as in the submitted figure.

  python src/analysis/generate_fig9_retrain_20261211.py <ensemble dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

COLORS = {"stage1": "#C86F52", "stage2": "#3F7A5E", "reference": "#2C2C2C", "grid": "#DEE5EA"}


def per_node_nse(true, pred):
    y = true.transpose(1, 0, 2).reshape(true.shape[1], -1)
    p = pred.transpose(1, 0, 2).reshape(pred.shape[1], -1)
    sst = ((y - y.mean(1, keepdims=True)) ** 2).sum(1)
    sse = ((y - p) ** 2).sum(1)
    return np.where(sst > 0, 1 - sse / np.where(sst > 0, sst, 1.0), np.nan)


def select_node(true, pred):
    nse = per_node_nse(true, pred)
    peak_cm = true.max(axis=(0, 2)) * 100.0
    qual = (peak_cm >= 20.0) & np.isfinite(nse)
    if not qual.any():
        qual = np.isfinite(nse)
    cand = np.where(qual)[0]
    target = np.percentile(nse[cand], 75)
    node = int(cand[np.argmin(np.abs(nse[cand] - target))])
    sample = int(np.argmax(true[:, node, :].max(axis=1)))
    return node, sample, nse


def select_series(true, pred, pct=75.0):
    """Series-level rule: among all (sample, node) series with reference peak >= 20 cm,
    the series whose fine-tuned NSE is closest to the given percentile of that set."""
    peak = true.max(axis=2) * 100.0
    sst = ((true - true.mean(2, keepdims=True)) ** 2).sum(2)
    sse = ((true - pred) ** 2).sum(2)
    nse = np.where(sst > 0, 1 - sse / np.where(sst > 0, sst, 1.0), np.nan)
    qual = (peak >= 20.0) & np.isfinite(nse)
    idx = np.argwhere(qual)
    target = float(np.percentile(nse[qual], pct))
    sample, node = (int(v) for v in idx[np.argmin(np.abs(nse[qual] - target))])
    return node, sample, target, int(qual.sum())


def style_axis(ax):
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.9, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#65717C")
    ax.spines["bottom"].set_color("#65717C")
    ax.tick_params(width=0.9, length=5, color="#65717C")


def main():
    from src.retrain_io_20261211 import scores

    ap = argparse.ArgumentParser()
    ap.add_argument("ensemble_dir", type=Path, help="dir with eval.json (and bellinge_retrain.npz)")
    ap.add_argument("--bellinge-npz", type=Path, default=None, help="default: <ensemble_dir>/bellinge_retrain.npz")
    ap.add_argument("--final", action="store_true", help="record the 2024 Seocho NSE instead of 2022")
    ap.add_argument("--node", type=int)
    ap.add_argument("--sample", type=int)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dpi", type=int, default=450)
    ap.add_argument("--m8-summary", type=Path, default=None,
                    help="panel (a) shows the eight-seed mean +/- SD from this bellinge_m8_summary.json")
    ap.add_argument("--series-pct", type=float, default=None,
                    help="series-level rule: series NSE closest to this percentile (peak >= 20 cm)")
    args = ap.parse_args()
    if (args.node is None) != (args.sample is None):
        ap.error("--node and --sample must be given together")
    npz = args.bellinge_npz or args.ensemble_dir / "bellinge_retrain.npz"
    out = args.out or (PROJECT / "paper" / "figures" / f"fig9_bellinge_retrain_{args.ensemble_dir.name}.png")

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 15,
                         "axes.labelsize": 19, "xtick.labelsize": 15, "ytick.labelsize": 15,
                         "legend.fontsize": 14, "mathtext.fontset": "stix"})
    z = np.load(npz, allow_pickle=False)
    pred_zs, pred_ft, true = z["pred_zero_shot"], z["pred_fine_tuned"], z["true_fine_tuned"]
    events = z["test_event_ids"].tolist()
    m0, m1 = scores(pred_zs, true), scores(pred_ft, true)

    if args.node is not None:
        node, sample = args.node, args.sample
        node_nse = per_node_nse(true, pred_ft)
        rule = f"forced (--node {node} --sample {sample})"
    elif args.series_pct is not None:
        node, sample, target, nq = select_series(true, pred_ft, args.series_pct)
        node_nse = per_node_nse(true, pred_ft)
        rule = (f"series closest to the {args.series_pct:g}th percentile ({target:.3f}) of fine-tuned "
                f"series NSE among {nq} node-event series with reference peak >= 20 cm")
    else:
        node, sample, node_nse = select_node(true, pred_ft)
        rule = "75th-percentile per-node adapted NSE among nodes with peak depth >= 20 cm; largest-peak sample"
    dt = float(z["dt_seconds_per_sample"][sample])
    offset_min = float(z["first_output_offset_s"][sample]) / 60.0
    t = offset_min + np.arange(true.shape[-1]) * dt / 60.0
    y, y0, y1 = true[sample, node] * 100, pred_zs[sample, node] * 100, pred_ft[sample, node] * 100
    series_nse = scores(pred_ft[sample, node], true[sample, node])["NSE"]

    fig, axes = plt.subplots(1, 2, figsize=(19.8, 8.6), gridspec_kw={"width_ratios": [1.0, 1.95], "wspace": 0.27})
    ax = axes[0]
    vals, labels, cols = [m0["NSE"], m1["NSE"]], ["Zero-shot", "Fine-tuned"], [COLORS["stage1"], COLORS["stage2"]]
    sds = [0.0, 0.0]
    m8 = None
    if args.m8_summary is not None:
        m8 = json.loads(args.m8_summary.read_text(encoding="utf-8"))["summary"]
        vals = [m8["zero_shot_NSE"]["mean"], m8["adapted_NSE"]["mean"]]
        sds = [m8["zero_shot_NSE"]["sd"], m8["adapted_NSE"]["sd"]]
    for xi, v, sd, lab, c in zip(range(2), vals, sds, labels, cols):
        kw = dict(yerr=sd, capsize=9, error_kw={"elinewidth": 1.4, "capthick": 1.4, "ecolor": "#2C2C2C"}) if m8 else {}
        bar = ax.bar(xi, v, width=0.48, color=c, edgecolor="#4C4C4C", linewidth=0.9, zorder=2, label=lab, **kw)[0]
        ax.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.03, f"{v:.3f}", ha="center",
                va="bottom", fontsize=17, fontweight="bold")
    ax.set_xticks(range(2), labels)
    # Preserve the submitted range; expand only to display negative NSEs.
    ax.set_ylim(min(vals) - 0.1 if min(vals) < 0 else 0.0, 1.04)
    ax.set_ylabel("NSE")
    ax.legend(loc="upper right", frameon=True, borderaxespad=0.8)
    style_axis(ax)

    ax = axes[1]
    ax.plot(t, y, color=COLORS["reference"], linewidth=2.4, label="SWMM", zorder=4)
    ax.plot(t, y0, color=COLORS["stage1"], linewidth=2.0, label="Zero-shot", zorder=3)
    ax.plot(t, y1, color=COLORS["stage2"], linewidth=2.0, label="Fine-tuned", zorder=3)
    ax.set_xlim(float(t[0]), float(t[-1]))
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Water depth (cm)")
    ax.legend(loc="upper right", frameon=True, borderaxespad=0.8)
    style_axis(ax)
    axes[0].text(-0.18, 1.03, "(a)", transform=axes[0].transAxes, fontsize=25, fontweight="bold")
    axes[1].text(-0.07, 1.03, "(b)", transform=axes[1].transAxes, fontsize=25, fontweight="bold")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    split = "test_temporal" if args.final else "val_modelsel"
    seocho = None
    ev = args.ensemble_dir / "eval.json"
    if ev.exists():
        e = json.loads(ev.read_text(encoding="utf-8"))
        if split in e:
            seocho = {"split": split, "NSE": e[split]["NSE"], "RMSE_cm": e[split]["RMSE_cm"]}
    meta = {"figure": str(out), "bellinge_npz": str(npz), "held_out_events": sorted(set(events)),
            "n_test_samples": int(true.shape[0]), "zero_shot": m0, "fine_tuned": m1,
            "panel_a": ({"source": str(args.m8_summary), "statistic": "eight-seed mean +/- sample SD",
                         "zero_shot_NSE": m8["zero_shot_NSE"], "adapted_NSE": m8["adapted_NSE"]}
                        if m8 else "displayed ensemble only"),
            "seocho_in_domain": seocho, "node_selection_rule": rule, "selected_node": int(node),
            "selected_sample_index": int(sample), "selected_event": events[sample],
            "time_axis_dt_seconds": dt, "first_output_offset_min": offset_min,
            "displayed_series_nse": float(series_nse), "selected_node_pooled_nse": float(node_nse[node])}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
