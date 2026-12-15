"""Primary (training-consistent) continuity diagnostic for the 2026-12-11 retrained
ensembles. Port of scripts/recompute_primary_continuity_diag_final.py.

Residual formula unchanged: A_i = 1, event-specific dt_seconds, no per-node
renormalisation, tol = 0.01:
    r_i(t) = | (h_i(t+1) - h_i(t)) / dt - (sum_in Q - sum_out Q)(t) |
    violation % = 100 * mean(r > 0.01) per graph (sample = event x parameter set)
computed on the ensemble-mean depth and ensemble-mean flow (as the original).

Splits: val_modelsel (2022) by default; test_temporal (2024) is added only with
--final. Loading through src/retrain_io_20261211.py (shared memmap), no dataset
monkeypatch.

Output: <out-dir or ensemble dir>/continuity_diag.json
  splits.<split>.violation_pct_mean_over_events   mean over events of the per-event
                                                   mean over graphs
  splits.<split>.violation_pct_mean_over_graphs    original script's quantity
                                                   (mean over all graphs)
  splits.<split>.residual_abs_mean, per_event{...}

  python scripts/continuity_diag_retrain_20261211.py results/checkpoints_aligned_20261211/main_gated_s42
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch

TOL = 0.01


def unified_violation_pct(depth_pred, flow_pred, edge_index, dt_seconds, tol=TOL):
    """A_i=1, event-specific dt, no per-node renormalisation (unchanged)."""
    N, T = depth_pred.shape
    dS_dt = (depth_pred[:, 1:] - depth_pred[:, :-1]) / dt_seconds
    src, dst = edge_index[0], edge_index[1]
    Q_in = np.zeros((N, T - 1))
    Q_out = np.zeros((N, T - 1))
    np.add.at(Q_in, dst, flow_pred[:, :T - 1])
    np.add.at(Q_out, src, flow_pred[:, :T - 1])
    residual = np.abs(dS_dt - (Q_in - Q_out))
    return float((residual > tol).mean() * 100.0), residual


def eval_split(model, loader, device):
    per_event = {}
    with torch.no_grad():
        for batch in loader:
            event = batch.event_id[0] if isinstance(batch.event_id, (list, tuple)) else str(batch.event_id)
            batch = batch.to(device)
            out = model(batch)
            depth = out["mean_depth"].detach().cpu().numpy()
            flow = out["mean_flow"].detach().cpu().numpy()
            dt_seconds = float(batch.dt_seconds.cpu().numpy().reshape(-1)[0])
            edge_index = batch.edge_index.detach().cpu().numpy()
            pct, residual = unified_violation_pct(depth, flow, edge_index, dt_seconds)
            acc = per_event.setdefault(event, {"pcts": [], "rsum": 0.0, "rcount": 0})
            acc["pcts"].append(pct)
            acc["rsum"] += float(residual.sum(dtype=np.float64))
            acc["rcount"] += residual.size
    events = {
        ev: {"violation_pct_mean_over_events": float(np.mean(a["pcts"])),  # name kept from original
             "residual_abs_mean": a["rsum"] / a["rcount"],
             "n_graphs": len(a["pcts"])}
        for ev, a in sorted(per_event.items())
    }
    all_pcts = [p for a in per_event.values() for p in a["pcts"]]
    return {
        "per_event": events,
        "violation_pct_mean_over_events": float(np.mean(
            [r["violation_pct_mean_over_events"] for r in events.values()])),
        "violation_pct_mean_over_graphs": float(np.mean(all_pcts)),
        "residual_abs_mean": float(np.mean([r["residual_abs_mean"] for r in events.values()])),
        "residual_abs_mean_over_graphs": float(sum(a["rsum"] for a in per_event.values())
                                               / sum(a["rcount"] for a in per_event.values())),
        "n_events": len(events),
        "n_graphs": len(all_pcts),
    }


def main():
    from src.retrain_io_20261211 import load_ensemble, seocho_loader, pick_device

    ap = argparse.ArgumentParser()
    ap.add_argument("directories", nargs="+", type=Path)
    ap.add_argument("--final", action="store_true",
                    help="also evaluate test_temporal (2024); only for the one final evaluation")
    ap.add_argument("--n-members", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="write <out-dir>/<dir name>/continuity_diag.json instead of into the ensemble dir")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    splits = ["val_modelsel"] + (["test_temporal"] if args.final else [])

    for directory in args.directories:
        t0 = time.time()
        model = load_ensemble(directory, device, n_members=args.n_members)
        results = {
            "directory": str(directory),
            "ensemble": model.meta,
            "formula": "A_i=1, event-specific dt_seconds, no per-node renormalisation, tol=0.01; "
                       "ensemble-mean depth and flow (scripts/recompute_primary_continuity_diag_final.py)",
            "inference": "fp32",
            "device": str(device),
            "splits": {},
        }
        for split in splits:
            results["splits"][split] = eval_split(model, seocho_loader(split), device)
            print(f"{directory.name} {split}: violation % (events) "
                  f"{results['splits'][split]['violation_pct_mean_over_events']:.3f}, "
                  f"(graphs) {results['splits'][split]['violation_pct_mean_over_graphs']:.3f}, "
                  f"|r| mean {results['splits'][split]['residual_abs_mean']:.5f}", flush=True)
        results["elapsed_s"] = round(time.time() - t0, 1)
        out = directory if args.out_dir is None else args.out_dir / directory.name
        out.mkdir(parents=True, exist_ok=True)
        out_json = out / "continuity_diag.json"
        if not args.final and out_json.exists() and "test_temporal" in json.loads(out_json.read_text(encoding="utf-8"))["splits"]:
            out_json = out / "continuity_diag_nonfinal.json"  # keep the final result intact
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
