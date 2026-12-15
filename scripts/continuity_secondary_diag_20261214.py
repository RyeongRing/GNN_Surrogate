"""Secondary (scale-normalised) continuity diagnostic for the 2026-12-11 retrained
ensembles, computed by inference only (no training, no checkpoint changes).

Secondary formula = src.evaluate.compute_continuity_violation, unchanged from the
earlier continuity diagnostic: fixed dt = 300 s, A_i = 1, per-node normalisation by
max_t|Q_in| + max_t|Q_out| (floor 1e-3), tol = 0.01, on ensemble-mean depth and flow.
The primary diagnostic (scripts/continuity_diag_retrain_20261211.py) is recomputed on
the same forward pass as a consistency check against the saved continuity_diag.json.

Aggregation: per-event mean over graphs, then mean over events (as the primary), and
the plain mean over all graphs (the earlier secondary script's quantity).
Every result is reported as computed, whatever its value (decided 2026-12-14
before any secondary value for these ensembles was seen).

Output: results/continuity_secondary_20261214/<dir name>/continuity_secondary.json

  python scripts/continuity_secondary_diag_20261214.py <ensemble dir> [...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))

import numpy as np
import torch

from src.evaluate import compute_continuity_violation
from continuity_diag_retrain_20261211 import unified_violation_pct

OUT_ROOT = PROJECT / "results" / "continuity_secondary_20261214"
SPLITS = ["val_modelsel", "test_temporal"]


def eval_split(model, loader, device):
    per_event = {}
    with torch.no_grad():
        for batch in loader:
            event = batch.event_id[0] if isinstance(batch.event_id, (list, tuple)) else str(batch.event_id)
            dt_seconds = float(batch.dt_seconds.reshape(-1)[0])
            batch = batch.to(device)
            out = model(batch)
            depth = out["mean_depth"].detach().cpu().numpy()
            flow = out["mean_flow"].detach().cpu().numpy()
            ei = batch.edge_index.detach().cpu().numpy()
            sec = compute_continuity_violation(depth, flow, ei)
            pri, _ = unified_violation_pct(depth, flow, ei, dt_seconds)
            acc = per_event.setdefault(event, {"secondary": [], "primary": []})
            acc["secondary"].append(sec)
            acc["primary"].append(pri)
    events = {ev: {"secondary_pct": float(np.mean(a["secondary"])),
                   "primary_pct": float(np.mean(a["primary"])),
                   "n_graphs": len(a["secondary"])}
              for ev, a in sorted(per_event.items())}
    all_sec = [p for a in per_event.values() for p in a["secondary"]]
    all_pri = [p for a in per_event.values() for p in a["primary"]]
    return {
        "per_event": events,
        "secondary_pct_mean_over_events": float(np.mean([e["secondary_pct"] for e in events.values()])),
        "secondary_pct_mean_over_graphs": float(np.mean(all_sec)),
        "primary_pct_mean_over_events": float(np.mean([e["primary_pct"] for e in events.values()])),
        "primary_pct_mean_over_graphs": float(np.mean(all_pri)),
        "n_events": len(events),
        "n_graphs": len(all_sec),
    }


def main():
    from src.retrain_io_20261211 import load_ensemble, seocho_loader, pick_device

    ap = argparse.ArgumentParser()
    ap.add_argument("directories", nargs="+", type=Path)
    ap.add_argument("--n-members", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = pick_device(args.device)

    for directory in args.directories:
        out_json = OUT_ROOT / directory.name / "continuity_secondary.json"
        if out_json.exists():
            print(f"skip (exists) {out_json}", flush=True)
            continue
        t0 = time.time()
        model = load_ensemble(directory, device, n_members=args.n_members)
        res = {"directory": str(directory), "ensemble": model.meta,
               "secondary_formula": "src.evaluate.compute_continuity_violation: dt=300 s, A_i=1, "
                                    "per-node max|Q_in|+max|Q_out| normalisation (floor 1e-3), tol=0.01",
               "primary_formula": "scripts/continuity_diag_retrain_20261211.unified_violation_pct",
               "inference": "fp32", "device": str(device), "splits": {}}
        for split in SPLITS:
            r = eval_split(model, seocho_loader(split), device)
            res["splits"][split] = r
            print(f"{directory.name} {split}: secondary {r['secondary_pct_mean_over_events']:.2f}% "
                  f"(graphs {r['secondary_pct_mean_over_graphs']:.2f}%), "
                  f"primary {r['primary_pct_mean_over_events']:.3f}%", flush=True)
        saved = directory / "continuity_diag.json"
        if saved.exists():
            s = json.loads(saved.read_text(encoding="utf-8"))["splits"]
            res["primary_check_vs_saved"] = {
                sp: {"saved": s[sp]["violation_pct_mean_over_events"],
                     "recomputed": res["splits"][sp]["primary_pct_mean_over_events"]}
                for sp in SPLITS if sp in s}
        res["elapsed_s"] = round(time.time() - t0, 1)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"saved -> {out_json} ({res['elapsed_s']} s)", flush=True)


if __name__ == "__main__":
    main()
