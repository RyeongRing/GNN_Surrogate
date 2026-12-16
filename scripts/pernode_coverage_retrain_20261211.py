"""Per-node conformal coverage for a 2026-12-11 retrained ensemble.
Uses the shared current ensemble loader and conformal definition.

Conformal definition unchanged (src/models/conformal_uq.py, as evaluate.py and
scripts/eval_aligned_ensemble_20261211.py): split conformal, alpha = 0.10,
nonconformity |y - yhat| pooled over (graph, node) rows, ONE quantile per output
timestep q_t at level ceil((1-alpha)(n+1))/n, calibrated on val_conformal (2023).

Depth quartiles: node mean depth over the evaluated split, edges = np.percentile
[0,25,50,75,100]; exclusive bins with the evaluator's tie rule
    quartile = 1 + searchsorted(edges[1:-1], mean_depth, side="right")
so every node is in exactly one quartile (Q1 < e25 <= Q2 < e50 <= Q3 < e75 <= Q4).

Modes
  default : evaluate val_modelsel (2022) only -> pernode_coverage_val_modelsel.{json,csv}
            (testing / model selection; overall PICR must equal eval.json PICR_90)
  --final : evaluate test_temporal (2024)     -> pernode_coverage.{json,csv}
            (the one final evaluation; this is the file Fig. 7 reads)

  python scripts/pernode_coverage_retrain_20261211.py --ensemble-dir <dir> [--final]
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("pernode_retrain")

ALPHA = 0.10
INP_PATH = PROJECT / "inp_versions/seocho_imperv_landcover_strict.inp"   # config_gauge401_fix_v1 inp_path


def quartile_stats(per_node_picr, node_mask, n_nodes_total):
    n = int(node_mask.sum())
    if n == 0:
        return {"n_nodes": 0, "mean_picr_90": None}
    picr = float(per_node_picr[node_mask].mean())
    below_target = int((per_node_picr[node_mask] < (1 - ALPHA)).sum())
    return {
        "n_nodes": n,
        "frac_total": float(n / n_nodes_total),
        "mean_picr_90": picr,
        "nodes_below_target": below_target,
        "frac_nodes_below_target": float(below_target / n),
    }


def main():
    from src.models.conformal_uq import ConformalPredictor
    from src.retrain_io_20261211 import load_ensemble, seocho_loader, collect, pick_device

    p = argparse.ArgumentParser()
    p.add_argument("--ensemble-dir", required=True, type=Path)
    p.add_argument("--final", action="store_true",
                   help="evaluate test_temporal (2024); without it only val_modelsel (2022)")
    p.add_argument("--n-members", type=int, default=5)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=None,
                   help="write outputs here instead of into --ensemble-dir")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    eval_split = "test_temporal" if args.final else "val_modelsel"
    t0 = time.time()

    model = load_ensemble(args.ensemble_dir, device, n_members=args.n_members)

    # ── Conformal calibration on val_conformal (2023), as ConformalPredictor ──
    cp = ConformalPredictor(alpha=ALPHA)
    calib_pred, calib_true = collect(model, seocho_loader("val_conformal"), device)
    T_calib = calib_pred.shape[-1]
    cp.calibrate(calib_pred.reshape(-1, T_calib), calib_true.reshape(-1, T_calib), regime_id="B")
    del calib_pred, calib_true

    # ── Evaluated split ──
    eval_loader = seocho_loader(eval_split)
    test_pred, test_true = collect(model, eval_loader, device)
    n_graphs, N_nodes, T = test_pred.shape
    interval = cp.predict(test_pred.reshape(-1, T), regime_id="B")
    lower = interval["lower"].reshape(test_pred.shape)
    upper = interval["upper"].reshape(test_pred.shape)
    covered = (test_true >= lower) & (test_true <= upper)
    overall_picr = float(covered.mean())
    per_node_picr = covered.mean(axis=(0, 2))
    logger.info("%s overall PICR_90 %.4f; per-node mean %.4f min %.4f max %.4f", eval_split,
                overall_picr, per_node_picr.mean(), per_node_picr.min(), per_node_picr.max())

    # ── Depth quartiles (exclusive, evaluator tie rule) ──
    mean_depth_per_node = test_true.mean(axis=(0, 2))
    quartile_edges = np.percentile(mean_depth_per_node, [0, 25, 50, 75, 100])
    labels = ["Q1 (shallowest)", "Q2", "Q3", "Q4 (deepest)"]
    quartile_id_per_node = 1 + np.searchsorted(quartile_edges[1:-1], mean_depth_per_node, side="right")
    quartile_results = {}
    for qi, (lo, hi, lab) in enumerate(zip(quartile_edges[:-1], quartile_edges[1:], labels)):
        mask = quartile_id_per_node == qi + 1
        stats = quartile_stats(per_node_picr, mask, N_nodes)
        stats["depth_range_m"] = [float(lo), float(hi)]
        quartile_results[lab] = stats
        logger.info("%s: %s", lab, stats)
    assert sum(r["n_nodes"] for r in quartile_results.values()) == N_nodes

    # ── Node degree (vectorised; same count as compute_node_degree) ──
    edge_index_np = eval_loader.dataset.edge_index.numpy()
    degree = np.zeros(N_nodes, dtype=int)
    np.add.at(degree, edge_index_np[0], 1)
    np.add.at(degree, edge_index_np[1], 1)
    degree_results = {
        d_label: quartile_stats(per_node_picr, d_mask, N_nodes)
        for d_label, d_mask in [("degree_1 (inlets/outlets)", degree == 1),
                                ("degree_2 (intermediate)", degree == 2),
                                ("degree_3+ (junctions/trunks)", degree >= 3)]
    }

    # ── Node coordinates (same canonical order as the graph) ──
    from src.data.graph_builder import parse_network_from_inp
    node_df, _, _, coord_df = parse_network_from_inp(INP_PATH)
    node_ids = list(node_df["node_id"])
    if len(node_ids) != N_nodes:
        raise ValueError(f"node_df has {len(node_ids)} rows but the graph has {N_nodes} nodes")

    q_t = cp.q_hat_dict["B"]
    out = {
        "ensemble_dir": str(args.ensemble_dir),
        "ensemble": model.meta,
        "protocol": "retrain 2026-12-11, shared memmap (results/memmap_gauge401fix_20261211), fp32 inference",
        "alpha": ALPHA,
        "calibration_split": "val_conformal (2023)",
        "eval_split": eval_split,
        "final": bool(args.final),
        "n_eval_samples": int(n_graphs),
        "n_nodes": int(N_nodes),
        "T_out": int(T),
        "overall_picr_90": overall_picr,
        "mean_width_cm": float(2 * q_t.mean() * 100),
        "per_node_picr_mean": float(per_node_picr.mean()),
        "per_node_picr_std": float(per_node_picr.std()),
        "per_node_picr_min": float(per_node_picr.min()),
        "per_node_picr_max": float(per_node_picr.max()),
        "per_node_picr_median": float(np.median(per_node_picr)),
        "quartile_rule": "1 + searchsorted(percentile edges [25,50,75], side='right') (exclusive; evaluator)",
        "depth_quartile_results": quartile_results,
        "node_degree_results": degree_results,
        "q_t_m": q_t.tolist(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_dir = args.ensemble_dir if args.out_dir is None else args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "pernode_coverage" if args.final else "pernode_coverage_val_modelsel"
    out_path = out_dir / f"{stem}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info("Saved: %s", out_path)

    csv_path = out_dir / f"{stem}.csv"
    coord_map = {row["node_id"]: (row["x"], row["y"]) for _, row in coord_df.iterrows()}
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["node_id", "x", "y", "mean_depth_m", "degree", "depth_quartile", "picr_90"])
        for i, nid in enumerate(node_ids):
            xy = coord_map.get(nid, (None, None))
            writer.writerow([nid, xy[0], xy[1], float(mean_depth_per_node[i]), int(degree[i]),
                             int(quartile_id_per_node[i]), float(per_node_picr[i])])
    logger.info("Saved: %s", csv_path)


if __name__ == "__main__":
    main()
