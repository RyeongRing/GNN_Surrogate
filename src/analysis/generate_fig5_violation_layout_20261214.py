"""Alternative layout helper for the continuity figure.
Paired bars show (a) pooled NSE and (b) primary continuity violation rate.

Port of generate_fig4_ablation_confirmatory_gauge401fix.py. Reads, per seed,
  <root>/main_<decoder>_s<seed>/eval.json             [<split>]["NSE"]
  <root>/main_<decoder>_s<seed>/eval.json             [<split>]["traj_nse_median"]
and the same for the nocont arm. Shared seeds default to 42,100,200 (the seeds both
arms have). No hard-coded numbers: the panel-(a) note is the mean paired difference
computed from the data (descriptive only; no significance test is drawn or implied).

  python src/analysis/generate_fig5_violation_layout_20261214.py --root results/checkpoints_aligned_20261211 --decoder gated
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
EDGE_COLOR = "#35414A"
GRID_COLOR = "#E5E9EC"
WITH_COLOR = "#A3C4D9"
WITHOUT_COLOR = "#B07A93"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 19,
        "axes.labelsize": 27, "xtick.labelsize": 21, "ytick.labelsize": 20,
        "legend.fontsize": 17, "axes.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def style_axis(ax) -> None:
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.9)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#68747D")
    ax.spines["bottom"].set_color("#68747D")
    ax.tick_params(axis="x", length=0, pad=9)


def legend(ax) -> None:
    leg = ax.legend(
        handles=[Patch(facecolor=WITH_COLOR, edgecolor=EDGE_COLOR, linewidth=0.9, label="With continuity"),
                 Patch(facecolor=WITHOUT_COLOR, edgecolor=EDGE_COLOR, linewidth=0.9, label="No continuity")],
        loc="upper right", bbox_to_anchor=(1.0, 1.205), frameon=True, fancybox=False,
        edgecolor="#333333", facecolor="white", framealpha=1.0, borderpad=0.45,
        handlelength=2.0, labelspacing=0.42)
    leg.get_frame().set_linewidth(0.9)


def panel_label(ax, label) -> None:
    ax.text(-0.095, 1.14, label, transform=ax.transAxes, ha="left", va="center",
            fontsize=28, fontweight="bold")


def read_value(root: Path, arm: str, decoder: str, seed: int, filename: str, *keys) -> float:
    path = root / f"{arm}_{decoder}_s{seed}" / filename
    obj = json.loads(path.read_text(encoding="utf-8"))
    for key in keys:
        obj = obj[key]
    return float(obj)


def make_figure(seeds, with_nse, without_nse, with_traj, without_traj, out_stem: Path, dpi: int):
    group_step, bar_width = 1.75, 0.52
    pair_offset = bar_width / 2 + 0.04
    x = np.arange(len(seeds), dtype=float) * group_step
    labels = [str(s) for s in seeds]
    fig, axes = plt.subplots(1, 2, figsize=(18.8, 7.8), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.08, wspace=0.08)

    for ax, w, wo, ylabel, tag in [
        (axes[0], with_nse, without_nse, "Pooled NSE", "(a)"),
        (axes[1], with_traj, without_traj, "Continuity Violation Rate (%)", "(b)"),
    ]:
        is_rate = tag == "(b)"
        style_axis(ax)
        ax.bar(x - pair_offset, w, bar_width, color=WITH_COLOR, edgecolor=EDGE_COLOR, linewidth=0.9, zorder=3)
        ax.bar(x + pair_offset, wo, bar_width, color=WITHOUT_COLOR, edgecolor=EDGE_COLOR, linewidth=0.9, zorder=3)
        ax.set_xticks(x, labels)
        ax.set_xlabel("Random seed")
        ax.set_xlim(x[0] - 1.0, x[-1] + 1.0)
        ax.set_ylabel(ylabel)
        panel_label(ax, tag)
        legend(ax)
        if is_rate:
            ax.set_ylim(0, 112)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            for xi, v in zip(x - pair_offset, w):
                ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=17)
            continue
        lo, hi = min(w.min(), wo.min()), max(w.max(), wo.max())
        span = max(hi - lo, 0.13)
        ax.set_ylim(lo - 0.10 * span, hi + 0.45 * span)
        mean_diff = float((w - wo).mean())
        diff_label = ("$-$" if mean_diff < 0 else "+") + f"{abs(mean_diff):.3f}"
        ax.text(0.03, 0.975, f"Mean paired difference {diff_label} (n = {len(seeds)} seeds)",
                transform=ax.transAxes, ha="left", va="top", fontsize=17)

    metadata = {
        "Title": f"Matched {len(seeds)}-seed grouped-bar ablation (2026-12-11 retrain)",
        "Author": "Hyeryeong Yun",
        "Subject": "Continuity-regularisation experiment, 2026-12-11 retrain",
    }
    for suffix in (".png", ".pdf"):
        kwargs = {"bbox_inches": "tight", "facecolor": "white", "metadata": metadata}
        if suffix == ".png":
            kwargs["dpi"] = dpi
        fig.savefig(out_stem.with_suffix(suffix), **kwargs)
        print(out_stem.with_suffix(suffix))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="dir holding <arm>_<decoder>_s<seed>/")
    ap.add_argument("--decoder", required=True, choices=["legacy", "bilinear", "gated", "gated_pnorm"])
    ap.add_argument("--seeds", default="42,100,200")
    ap.add_argument("--with-arm", default="main")
    ap.add_argument("--without-arm", default="nocont")
    ap.add_argument("--split", default="val_modelsel", choices=["val_modelsel", "test_temporal"])
    ap.add_argument("--final", action="store_true", help="required for --split test_temporal")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "paper" / "figures")
    ap.add_argument("--out", type=Path, help="optional output stem or PNG/PDF path; writes both formats and JSON")
    ap.add_argument("--dpi", type=int, default=600)
    args = ap.parse_args()
    if args.split == "test_temporal" and not args.final:
        ap.error("test_temporal (2024) requires --final")
    seeds = [int(s) for s in args.seeds.split(",")]
    configure_style()

    def series(arm, filename, *keys):
        return np.array([read_value(args.root, arm, args.decoder, s, filename, *keys) for s in seeds])

    with_nse = series(args.with_arm, "eval.json", args.split, "NSE")
    without_nse = series(args.without_arm, "eval.json", args.split, "NSE")
    with_traj = series(args.with_arm, "continuity_diag.json", "splits", args.split, "violation_pct_mean_over_events")
    without_traj = series(args.without_arm, "continuity_diag.json", "splits", args.split, "violation_pct_mean_over_events")

    stem = args.out or args.out_dir / f"fig4_ablation_retrain_{args.decoder}_{args.split}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    make_figure(seeds, with_nse, without_nse, with_traj, without_traj, stem, args.dpi)
    data = {"root": str(args.root), "decoder": args.decoder, "split": args.split, "seeds": seeds,
            "with_arm": args.with_arm, "without_arm": args.without_arm,
            "with_nse": with_nse.tolist(), "without_nse": without_nse.tolist(),
            "with_violation_pct": with_traj.tolist(), "without_violation_pct": without_traj.tolist(),
            "mean_paired_nse_difference": float((with_nse - without_nse).mean()),
            }
    stem.with_suffix(".json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
