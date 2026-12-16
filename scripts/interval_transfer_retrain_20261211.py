"""Bellinge interval transfer for a 2026-12-11 retrained ensemble.
Applies source-calibrated timestep intervals to saved adapted predictions.

Empirical transfer diagnostic: the per-timestep Seocho conformal quantile q_t of the
SOURCE ensemble (split conformal, alpha 0.10, val_conformal 2023, pooled over
(graph, node) rows, level ceil(0.9(n+1))/n; src/models/conformal_uq.py) is applied
unchanged to the ADAPTED Bellinge predictions written by
scripts/bellinge_retrain_20261211.py (bellinge_retrain.npz, raw / uncalibrated).
This is not a calibrated Bellinge interval.

Output: <out-dir or ensemble dir>/bellinge_interval_transfer.json

  python scripts/interval_transfer_retrain_20261211.py results/checkpoints_aligned_20261211/main_gated_s42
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

ALPHA = 0.10


def coverage(pred, true, q_t):
    covered = (true >= pred - q_t[None, None, :]) & (true <= pred + q_t[None, None, :])
    return float(covered.mean())


def main():
    from src.retrain_io_20261211 import load_ensemble, seocho_loader, collect, pick_device

    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--n-members", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--bellinge-npz", type=Path, default=None,
                    help="default: <out-dir or directory>/bellinge_retrain.npz")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="write <out-dir>/bellinge_interval_transfer.json instead of into the ensemble dir")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    out_dir = args.directory if args.out_dir is None else args.out_dir
    npz_path = args.bellinge_npz or out_dir / "bellinge_retrain.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"{npz_path}: run scripts/bellinge_retrain_20261211.py first")
    t0 = time.time()

    model = load_ensemble(args.directory, device, n_members=args.n_members)
    pred_cal, true_cal = collect(model, seocho_loader("val_conformal"), device)
    residual = np.abs(true_cal - pred_cal).reshape(-1, pred_cal.shape[-1])
    del pred_cal, true_cal
    n = residual.shape[0]
    q_t = np.quantile(residual, min(1.0, np.ceil((1 - ALPHA) * (n + 1)) / n), axis=0)
    del residual

    z = np.load(npz_path, allow_pickle=False)
    from src.retrain_io_20261211 import ensemble_fingerprint
    fp = ensemble_fingerprint(args.directory, args.n_members)
    if "ensemble_fingerprint" not in z.files or str(z["ensemble_fingerprint"]) != fp:
        raise SystemExit(f"{npz_path}: Bellinge predictions were not produced by {args.directory} ({fp})")
    true_bellinge = z["true_fine_tuned"]
    pred_bellinge = z["pred_fine_tuned"]
    S, N, T = true_bellinge.shape
    assert T == q_t.shape[0], f"timestep mismatch: Bellinge T={T} vs Seocho q_t T={q_t.shape[0]}"

    lower = pred_bellinge - q_t[None, None, :]
    upper = pred_bellinge + q_t[None, None, :]
    covered = (true_bellinge >= lower) & (true_bellinge <= upper)
    picr90 = float(covered.mean())
    mean_width_cm = float(2.0 * q_t.mean() * 100.0)

    events = z["test_event_ids"]
    result = {
        "description": "Empirical transfer diagnostic: source-ensemble Seocho q_t (val_conformal "
                       "2023, alpha 0.10, per-timestep) applied to the adapted Bellinge predictions "
                       "(node_head fine-tuned, raw). Not a calibrated Bellinge interval.",
        "directory": str(args.directory),
        "ensemble": model.meta,
        "bellinge_npz": str(npz_path),
        "seocho_calibration_split": "val_conformal (2023, 7 events x 50 sets)",
        "seocho_n_calibration_rows": int(n),
        "seocho_q_t_mean_half_width_cm": float(q_t.mean() * 100.0),
        "seocho_q_t_min_cm": float(q_t.min() * 100.0),
        "seocho_q_t_max_cm": float(q_t.max() * 100.0),
        "seocho_q_t_cm": (q_t * 100).tolist(),
        "bellinge_n_samples": int(S),
        "bellinge_n_nodes": int(N),
        "bellinge_PICR_90": picr90,
        "bellinge_mean_width_cm": mean_width_cm,
        "bellinge_PICR_90_per_event": {ev: coverage(pred_bellinge[events == ev], true_bellinge[events == ev], q_t)
                                       for ev in sorted(set(events.tolist()))},
        "bellinge_PICR_90_other_arms": {k: coverage(z[f"pred_{k}"], true_bellinge, q_t)
                                        for k in ("zero_shot", "matched_pretrained", "matched_random")},
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bellinge_interval_transfer.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "seocho_q_t_cm"}, indent=2))
    print(f"saved -> {out_dir / 'bellinge_interval_transfer.json'}")


if __name__ == "__main__":
    main()
