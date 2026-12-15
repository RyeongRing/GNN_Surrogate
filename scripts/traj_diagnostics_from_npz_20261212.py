"""CPU-only trajectory diagnostics from saved aligned-ensemble sufficient statistics.

No torch, model, dataset, or evaluation-script imports. Only dataset metadata is
read, for T (not saved in NPZ) and sample-order validation; no targets are loaded.
Float32 saved statistics are promoted to float64 before arithmetic. Agreement
with the original pre-serialization float64 eval is asserted at rtol=1e-6.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np

from aggregate_final_20261211 import ProjectedJSON, clean

PROJECT = Path(__file__).resolve().parents[1]
METADATA = PROJECT / "results/memmap_gauge401fix_20261211/meta.json"
ARRAYS = ("sse", "sst", "yb", "pb", "mt", "mp", "tt", "tp", "cov")
VERIFY = ("traj_nse_median", "dynamics_only_nse",
          "peak_abs_timing_err_min_median", "false_wet_gt5cm_on_dry")


def mean(values):
    return float(values.mean()) if values.size else None


def percentile(values, q):
    return float(np.percentile(values, q)) if values.size else None


def summarize(a, dt, T):
    """One subset, with all trajectories in dynamics/pooled denominators.

    NSE computability applies only to individual trajectory NSE, not dynamics
    NSE. Peak timing uses wet reference trajectories regardless of computability.
    Dry/false-wet thresholds deliberately differ from the peak wet threshold.
    """
    ok = np.sqrt(a["sst"] / T) >= 0.01
    nse = 1 - a["sse"][ok] / a["sst"][ok]
    wet = a["mt"] >= 0.05
    dry = a["mt"] < 0.01
    timing = np.abs((a["tp"] - a["tt"]) * (dt[:, None] / 60.0))[wet]
    sst = a["sst"].sum()
    pooled_sst = sst + T * ((a["yb"] - a["yb"].mean()) ** 2).sum() if ok.size else 0.0
    return {
        "n_traj": int(ok.size), "n_computable": int(ok.sum()),
        "n_wet": int(wet.sum()), "n_dry": int(dry.sum()),
        "traj_frac_computable": mean(ok),
        "traj_nse_median": percentile(nse, 50),
        "traj_nse_p25": percentile(nse, 25), "traj_nse_p75": percentile(nse, 75),
        "traj_frac_nse_gt0": mean(nse > 0),
        "NSE": float(1 - a["sse"].sum() / pooled_sst) if pooled_sst > 0 else None,
        "dynamics_only_nse": float(1 - (a["sse"] - T * (a["pb"] - a["yb"]) ** 2).sum() / sst) if sst > 0 else None,
        "peak_abs_timing_err_min_median": percentile(timing, 50),
        "peak_timing_within_30min": mean(timing <= 30),
        "false_wet_gt5cm_on_dry": mean(a["mp"][dry] > 0.05),
        "PICR_90": mean(a["cov"]),
    }


def verify(directory, split, overall, quartiles):
    path = directory / "eval.json"
    if not path.is_file():
        return {"status": "MISSING", "reason": "eval.json absent"}
    # Decode only the authorized split, including in files that also hold 2024.
    with path.open(encoding="utf-8-sig") as stream:
        reference = ProjectedJSON(stream).object({split: None}).get(split)
    if not reference:
        return {"status": "MISSING", "reason": split + " absent from eval.json"}
    checks = {}
    pairs = [(key, overall[key], reference[key]) for key in VERIFY]
    for q, block in quartiles.items():
        for field, value in (("picr", block["PICR_90"]), ("n_nodes", block["n_nodes"])):
            pairs.append(("PICR_by_depth_quartile." + q + "." + field,
                          value, reference["PICR_by_depth_quartile"][q][field]))
    for key, actual, expected in pairs:
        actual = np.nan if actual is None else actual
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6,
                                   equal_nan=True, err_msg=f"{directory.name}/{split}: {key}")
        checks[key] = {"recomputed": float(actual), "eval_json": expected,
                       "relative_error": float(abs(actual - expected) / abs(expected))
                       if np.isfinite(expected) and expected != 0 else None}
    return {"status": "OK", "rtol": 1e-5, "atol": 1e-6, "checks": checks}


def diagnose(directory, split, meta):
    path = directory / f"pertraj_{split}.npz"
    before = path.stat()
    T = int(meta["T"])
    keys = [meta["index"][i] for i in meta["splits"][split]]
    with np.load(path, allow_pickle=False) as z:
        events = z["event_id"]
        np.testing.assert_array_equal(events, [key[0] for key in keys])
        np.testing.assert_array_equal(z["set_id"], [key[1] for key in keys])
        a = {key: z[key].astype(np.float64) for key in ARRAYS}
        dt = z["dt"].astype(np.float64)
    shape = (len(keys), int(meta["N"]))
    if T <= 0 or any(v.shape != shape or not np.isfinite(v).all() for v in a.values()):
        raise ValueError(f"{path}: invalid shape or nonfinite sufficient statistics")
    if dt.shape != (shape[0],) or not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError(f"{path}: invalid dt")
    if any(np.any(a[k] < 0) for k in ("sse", "sst")):
        raise ValueError(f"{path}: negative SSE/SST")

    node_mean = a["yb"].mean(0)
    edges = np.quantile(node_mean, [0, .25, .5, .75, 1])
    qbin = np.clip(np.searchsorted(edges[1:-1], node_mean, side="right"), 0, 3)
    overall = summarize(a, dt, T)
    per_event = {}
    for event in sorted(set(events)):
        mask = events == event
        per_event[str(event)] = summarize({k: v[mask] for k, v in a.items()}, dt[mask], T)
    per_quartile = {}
    for k in range(4):
        mask = qbin == k
        block = summarize({key: v[:, mask] for key, v in a.items()}, dt, T)
        block.update(n_nodes=int(mask.sum()),
                     depth_range_cm=[float(node_mean[mask].min() * 100),
                                     float(node_mean[mask].max() * 100)] if mask.any() else None,
                     bin_edges_cm=(edges[k:k+2] * 100).tolist())
        per_quartile[f"Q{k+1}"] = block
    verification = verify(directory, split, overall, per_quartile)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"{path}: NPZ changed during diagnostics; rerun after evaluation finishes")
    result = {
        "schema_version": 1, "directory": directory.name, "split": split,
        "source_npz": {"name": path.name, "size_bytes": before.st_size, "mtime_ns": before.st_mtime_ns},
        "target_metadata": {"path": str(METADATA.relative_to(PROJECT)), "T": T,
                            "sha256": hashlib.sha256(METADATA.read_bytes()).hexdigest()},
        "definitions": {
            "trajectory": "one sample (event, parameter set) x node; T equally weighted timesteps",
            "computable": "sqrt(sst/T) >= 0.01 m; applies to trajectory NSE only",
            "wet": "mt >= 0.05 m for peak timing; no computability filter",
            "dry_false_wet": "mt < 0.01 m; fraction with mp > 0.05 m",
            "timing": "abs(tp-tt) * dt/60 minutes; within 30 uses <= 30",
            "dynamics_only_nse": "1 - sum(sse - T*(pb-yb)^2)/sum(sst); all subset trajectories",
            "pooled_nse": "1 - sum(sse)/(sum(sst) + T*sum((yb-mean(yb))^2))",
            "quartiles": "split-wide node_mean=yb.mean(0), np.quantile [0,.25,.5,.75,1], searchsorted(edges[1:-1], side=right), clipped 0..3; same bins for every sample/event",
            "depth_range_cm": "actual min/max of split-wide node_mean within each bin, in cm; bin_edges_cm are quantile boundaries",
            "precision": "NPZ float32 statistics promoted to float64; eval.json precedes float32 serialization",
            "empty_subsets": "undefined rates/medians/NSE are null; denominators supplied as counts",
        },
        "overall": overall, "per_event": per_event, "per_quartile": per_quartile,
        "unavailable": {"MAE_cm": "Absolute-error sums per trajectory are not saved in NPZ; SSE does not determine MAE or median trajectory MAE"},
        "verification": verification,
    }
    out = directory / f"traj_diag_{split}.json"
    out.write_text(json.dumps(clean(result), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"saved -> {out}; eval agreement={verification['status']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dirs", nargs="+", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("val_modelsel", "test_temporal"))
    parser.add_argument("--final", action="store_true", help="permit reading saved test_temporal NPZ only")
    args = parser.parse_args(argv)
    if args.split == "test_temporal" and not args.final:
        parser.error("test_temporal requires --final; no temporal NPZ has been opened")
    meta = json.loads(METADATA.read_text(encoding="utf-8"))
    for directory in args.dirs:
        diagnose(directory.resolve(), args.split, meta)


if __name__ == "__main__":
    main()
