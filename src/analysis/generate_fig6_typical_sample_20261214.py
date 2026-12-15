"""Fig 6 (2026-12-14): shared y-limits, legend below panels; per panel, the plotted trajectory is the sample whose
trajectory NSE at the representative node is the median over all samples (typical-sample rule). Fig 6 (Q1/Q4 representative-node hydrographs with the 90 % PI band) for a
2026-12-11 retrained ensemble. Port of
generate_fig6_prediction_intervals_gauge401fix.py; same selection rule and style.

  - ensemble: src/retrain_io_20261211.load_ensemble (fp32), data: seocho_loader (memmap)
  - conformal: per-timestep q_t calibrated on val_conformal (2023), alpha 0.10
    (src/models/conformal_uq.py), applied to the evaluated split
  - evaluated split: test_temporal (2024) only with --final; otherwise val_modelsel
  - quartiles: node mean depth over the evaluated split, exclusive evaluator rule
    1 + searchsorted(percentile edges [25,50,75], side="right"); Q1 = 1, Q4 = 4
  - representative node: within the quartile, closest (z-score units) to the
    quartile mean of (mean depth, node PICR_90) (generate_uq_template_matched)
  - plotted trajectory: the first sample of the evaluated split (identity printed)
No headline-value checks against older models are made.

  python src/analysis/generate_fig6_retrain_20261211.py <ensemble dir> [--final]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

ALPHA = 0.10
INP_PATH = PROJECT / "inp_versions/seocho_imperv_landcover_strict.inp"
SWMM_COLOR = "#000000"
GNN_COLOR = "#33393E"
BAND_Q1 = "#B7CBE0"
BAND_Q4 = "#D2A9AF"
GRID = "#E5E9EC"


def representative_node(mask, depths, coverage):
    """Copy of src/analysis/generate_uq_template_matched.representative_node."""
    nodes = np.where(mask)[0]
    d, c = depths[nodes], coverage[nodes]
    ds, cs = max(float(np.std(d)), 1e-12), max(float(np.std(c)), 1e-12)
    dist = ((d - d.mean()) / ds) ** 2 + ((c - c.mean()) / cs) ** 2
    return int(nodes[np.argmin(dist)])


@torch.no_grad()
def collect_with_ids(model, loader, device):
    preds, trues, events, sets, dts = [], [], [], [], []
    for batch in loader:
        events.append(batch.event_id[0] if isinstance(batch.event_id, (list, tuple)) else str(batch.event_id))
        sets.append(int(batch.set_id.reshape(-1)[0]) if torch.is_tensor(batch.set_id) else int(batch.set_id[0]))
        dts.append(float(batch.dt_seconds.reshape(-1)[0]))
        batch = batch.to(device)
        preds.append(model(batch)["mean_depth"].double().cpu().numpy())
        trues.append(batch.y.double().cpu().numpy())
    return np.stack(preds), np.stack(trues), events, sets, dts


def style_axis(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    from src.models.conformal_uq import ConformalPredictor
    from src.retrain_io_20261211 import load_ensemble, seocho_loader, collect, pick_device
    from src.data.graph_builder import parse_network_from_inp

    ap = argparse.ArgumentParser()
    ap.add_argument("ensemble_dir", type=Path)
    ap.add_argument("--final", action="store_true", help="plot test_temporal (2024); otherwise val_modelsel")
    ap.add_argument("--n-members", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--sample", type=int, default=0, help="index of the plotted trajectory in the split")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--dpi", type=int, default=600)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    split = "test_temporal" if args.final else "val_modelsel"
    out = args.out or (PROJECT / "paper" / "figures" / f"fig6_prediction_intervals_retrain_{args.ensemble_dir.name}_{split}.png")

    model = load_ensemble(args.ensemble_dir, device, n_members=args.n_members)
    cp = ConformalPredictor(alpha=ALPHA)
    cal_pred, cal_true = collect(model, seocho_loader("val_conformal"), device)
    T = cal_pred.shape[-1]
    cp.calibrate(cal_pred.reshape(-1, T), cal_true.reshape(-1, T), regime_id="B")
    del cal_pred, cal_true
    pred, true, events, sets, dts = collect_with_ids(model, seocho_loader(split), device)
    q_hat = cp.q_hat_dict["B"]
    covered = (true >= pred - q_hat) & (true <= pred + q_hat)
    overall_picr = float(covered.mean())

    node_df, _, _, _ = parse_network_from_inp(INP_PATH)
    if len(node_df) != pred.shape[1]:
        raise ValueError(f"node_df has {len(node_df)} rows, graph has {pred.shape[1]} nodes")

    mean_depth = true.mean(axis=(0, 2))
    picr_node = covered.mean(axis=(0, 2))
    edges = np.percentile(mean_depth, [0, 25, 50, 75, 100])
    quartile = 1 + np.searchsorted(edges[1:-1], mean_depth, side="right")
    q1_node = representative_node(quartile == 1, mean_depth, picr_node)
    q4_node = representative_node(quartile == 4, mean_depth, picr_node)
    q_cm = q_hat * 100
    k = args.sample
    n_events = len(set(events))

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 12,
                         "axes.labelsize": 17, "xtick.labelsize": 13, "ytick.labelsize": 13,
                         "legend.fontsize": 12, "mathtext.fontset": "stix"})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    y_lo, y_hi = np.inf, -np.inf
    def traj_nse(node):
        yt_all, yp_all = true[:, node, :], pred[:, node, :]
        den = ((yt_all - yt_all.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        num = ((yt_all - yp_all) ** 2).sum(axis=1)
        return np.where(den > 0, 1 - num / np.where(den > 0, den, 1), np.nan)
    pick = {}
    for node in (q1_node, q4_node):
        v = traj_nse(node)
        med = np.nanmedian(v)
        pick[node] = int(np.nanargmin(np.abs(v - med)))
        print("node", node, "median traj NSE", float(med), "picked sample", pick[node], float(v[pick[node]]))
    for node in (q1_node, q4_node):
        k = pick[node]
        yp, yt = pred[k, node] * 100, true[k, node] * 100
        y_lo = min(y_lo, (yp - q_cm).min(), yt.min())
        y_hi = max(y_hi, (yp + q_cm).max(), yt.max())
    pad = 0.06 * (y_hi - y_lo)
    global Y_LO, Y_HI
    Y_LO = 10 * np.floor((y_lo - 1.0) / 10)
    Y_HI = 20 * np.ceil((y_hi + 0.22 * (y_hi - y_lo)) / 20)
    # Preserve the original physical-time axis and its missing-dt fallback.
    if np.isfinite(dts[k]) and dts[k] > 0:
        t = np.arange(T) * dts[k] / 60.0
        xlabel = "Time since event start (min)"
    else:
        t = np.arange(T) / (T - 1) * 100.0
        xlabel = "Normalised event time (%)"
    caption = []
    for ax, node, label, band in [(axes[0], q1_node, "Q1 (shallowest quartile)", BAND_Q1),
                                  (axes[1], q4_node, "Q4 (deepest quartile)", BAND_Q4)]:
        node_id = str(node_df.iloc[node]["node_id"])
        k = pick[node]
        if np.isfinite(dts[k]) and dts[k] > 0:
            t = np.arange(T) * dts[k] / 60.0
        picr_curve = float(covered[k, node].mean())
        yp, yt = pred[k, node] * 100, true[k, node] * 100
        style_axis(ax)
        ax.fill_between(t, yp - q_cm, yp + q_cm, color=band, alpha=0.35, label="90% PI", zorder=1)
        ax.plot(t, yt, color=SWMM_COLOR, linewidth=1.7, label="SWMM", zorder=3)
        ax.plot(t, yp, color=GNN_COLOR, linewidth=1.4, linestyle="--", label="GNN ensemble mean", zorder=2)
        ax.text(0.03, 0.95, f"this curve PICR$_{{90}}$={picr_curve:.2f}\n"
                            f"node PICR$_{{90}}$ ({n_events} events)={picr_node[node]:.2f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=10.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#B0B6BB", alpha=0.9))
        ax.set_title(label, loc="left", fontsize=15, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Water depth (cm)")
        ax.set_xlim(float(t[0]), float(t[-1]))
        # 2026-12-14: shared y-limits and 20-cm ticks in both panels; headroom keeps the
        # PICR box clear of the data, and the legend sits below the panels.
        ax.set_ylim(Y_LO, Y_HI)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(20))
        caption.append({"panel": label, "array_index": int(node), "node_id": node_id,
                        "mean_depth_cm": float(mean_depth[node] * 100),
                        "picr_this_curve": picr_curve, "picr_node_aggregate": float(picr_node[node]),
                        "sample_index": k, "event_id": events[k], "set_id": sets[k]})
    fig.text(0.005, 0.98, "(a)", fontsize=17, fontweight="bold", va="top")
    fig.text(0.505, 0.98, "(b)", fontsize=17, fontweight="bold", va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    import matplotlib.patches as mpatches
    handles[0] = mpatches.Patch(facecolor="#C9C9C9", alpha=0.6, label="90% PI")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=13,
               bbox_to_anchor=(0.5, 0.0))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    meta = {"ensemble_dir": str(args.ensemble_dir), "ensemble": model.meta, "split": split,
            "figure": str(out), "overall_picr_90": overall_picr,
            "mean_width_cm": float(2 * q_hat.mean() * 100),
            "sample_index": k, "event_id": events[k], "set_id": sets[k], "dt_seconds": dts[k],
            "panels": caption}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
