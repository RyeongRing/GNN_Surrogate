"""Per-trajectory evaluation of the summary-rainfall model (summary-rainfall architecture).

Pooled NSE over nodes x time x samples can be inflated by
between-node mean-depth differences. This script runs the reference checkpoint
(config_gauge401_fix_v1.yaml, loop 300 by default) on val_modelsel (2022) and
test_temporal (2024) and stores per-(sample, node) trajectory statistics so
that per-trajectory NSE, cm errors, peak errors and false-wet rates can be
computed afterwards without re-running inference.

Run through the time-corrected adapter (same path as the manuscript runs):
    python scripts/run_timecorrected_entrypoint.py \
        scripts/pertraj_eval_final_20261211.py -- --loop_id 300

Gate: the pooled NSE recomputed here must match
results/timecorrected_v2/eval_gauge401fix_loop<id>_<split>.json to 1e-4.
Purely additive; writes only under results/trajectory_eval_20261211/.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
log = logging.getLogger("pertraj")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config_gauge401_fix_v1.yaml")
    ap.add_argument("--loop_id", type=int, default=300)
    ap.add_argument("--splits", default="val_modelsel,test_temporal")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out_dir", default="results/trajectory_eval_20261211")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    with open(PROJECT / args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    exp = config["experiment"]

    from src.train import build_dataloaders
    from src.evaluate import _load_ensemble_model

    _, val_loader, _, test_loader = build_dataloaders(config, "B")
    loaders = {"val_modelsel": val_loader, "test_temporal": test_loader}

    base_cfg = {
        "node_feat_dim": 14, "edge_feat_dim": 4,
        "hidden_dim": exp.get("hidden_dim", 128), "T_out": exp.get("T_out", 100),
        "n_heads": exp.get("n_heads", 4), "n_layers": exp.get("n_layers", 4),
        "dropout": exp.get("dropout", 0.0),
        "temporal_decoder": exp.get("temporal_decoder", False),
        "scalar_rain_decoder": exp.get("scalar_rain_decoder", False),
        "conv_type": exp.get("conv_type", "gat"),
    }
    device = torch.device("cpu")
    model = _load_ensemble_model(PROJECT / f"results/checkpoints/loop_{args.loop_id}",
                                 base_cfg, exp.get("ensemble_size", 5), device)

    out_dir = PROJECT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits.split(","):
        loader = loaders[split]
        subset = loader.dataset
        ds = subset.dataset
        keys = [ds._index[i] for i in subset.indices]
        n_s = len(keys)
        stats = {k: None for k in ("sse", "sst", "sum_true", "sum_pred", "sum_abs",
                                   "max_true", "max_pred", "tmax_true", "tmax_pred")}
        pooled = np.zeros(4)  # n, sum_y, sum_y2, sse  (for pooled NSE gate)
        t0 = time.time()
        with torch.no_grad():
            for i, batch in enumerate(loader):
                out = model(batch.to(device))
                p = out["mean_depth"].cpu().numpy().astype(np.float64)  # (N, T)
                y = batch.y.cpu().numpy().astype(np.float64)
                if stats["sse"] is None:
                    N = y.shape[0]
                    for k in stats:
                        dt = np.int16 if k.startswith("tmax") else np.float32
                        stats[k] = np.zeros((n_s, N), dtype=dt)
                e = p - y
                stats["sse"][i] = (e ** 2).sum(1)
                stats["sst"][i] = ((y - y.mean(1, keepdims=True)) ** 2).sum(1)
                stats["sum_true"][i] = y.sum(1)
                stats["sum_pred"][i] = p.sum(1)
                stats["sum_abs"][i] = np.abs(e).sum(1)
                stats["max_true"][i] = y.max(1)
                stats["max_pred"][i] = p.max(1)
                stats["tmax_true"][i] = y.argmax(1)
                stats["tmax_pred"][i] = p.argmax(1)
                pooled += [y.size, y.sum(), (y ** 2).sum(), (e ** 2).sum()]
                if (i + 1) % 25 == 0:
                    log.info(f"{split}: {i + 1}/{n_s} samples, {time.time() - t0:.0f}s")
        T = y.shape[1]
        n, sy, sy2, sse = pooled
        nse_pooled = 1.0 - sse / (sy2 - sy * sy / n)
        ref_path = PROJECT / f"results/timecorrected_v2/eval_gauge401fix_loop{args.loop_id}_{split}.json"
        ref = json.loads(ref_path.read_text())["NSE"] if ref_path.exists() else None
        gate_ok = ref is not None and abs(nse_pooled - ref) < 1e-4
        log.info(f"{split}: pooled NSE {nse_pooled:.5f} vs manuscript file {ref} -> gate {'OK' if gate_ok else 'FAIL'}")

        np.savez_compressed(
            out_dir / f"pertraj_loop{args.loop_id}_{split}.npz",
            event_id=np.array([k[0] for k in keys]), set_id=np.array([k[1] for k in keys]),
            T=T, **stats)
        meta = {"loop_id": args.loop_id, "split": split, "config": args.config,
                "n_samples": n_s, "n_nodes": int(stats["sse"].shape[1]), "T": int(T),
                "pooled_nse_recomputed": float(nse_pooled), "pooled_nse_reference": ref,
                "reference_file": str(ref_path.relative_to(PROJECT)), "gate_ok": bool(gate_ok),
                "units": "metres (depth above invert)", "runtime_s": round(time.time() - t0, 1)}
        (out_dir / f"pertraj_loop{args.loop_id}_{split}.meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
