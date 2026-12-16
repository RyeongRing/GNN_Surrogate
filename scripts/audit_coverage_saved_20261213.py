"""CPU-only post-hoc coverage sensitivity from saved trajectory summaries.

No model imports, checkpoint loading, inference, training, or SWMM execution.
The evaluation events are resampled while the saved 2023 quantiles stay fixed.
Degree is incident conduit count (in-degree + out-degree, parallel edges kept,
no added self-loops), from the exact saved graph tensor used by the corpus.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 100, 200, 300, 400, 500, 600, 700]
OUT = ROOT / "results/audit_saved_20261213"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    edge_path = ROOT / "results/memmap_gauge401fix_20261211/edge_index.npy"
    edges = np.load(edge_path, allow_pickle=False)
    assert edges.shape == (2, 9966)
    degree = np.bincount(edges.ravel(), minlength=8480)
    groups = {"0": degree == 0, "1": degree == 1,
              "2": degree == 2, ">=3": degree >= 3}
    rng = np.random.default_rng(20261213)
    draws = rng.integers(0, 5, size=(10000, 5))
    event_by_seed, degree_by_seed, widths = [], [], []
    inputs = {str(edge_path.relative_to(ROOT)): digest(edge_path)}
    event_order = None
    for seed in SEEDS:
        directory = ROOT / f"results/checkpoints_aligned_20261211/main_gated_pnorm_s{seed}"
        path = directory / "pertraj_test_temporal.npz"
        inputs[str(path.relative_to(ROOT))] = digest(path)
        with np.load(path, allow_pickle=False) as z:
            events = z["event_id"]
            coverage = z["cov"].astype(np.float64)
        assert coverage.shape == (250, 8480) and np.isfinite(coverage).all()
        assert np.all((coverage >= 0) & (coverage <= 1))
        order, counts = np.unique(events, return_counts=True)
        assert np.all(counts == 50)
        if event_order is None:
            event_order = order.tolist()
        assert event_order == order.tolist()
        ev = np.array([coverage[events == e].mean() for e in order])
        event_by_seed.append(ev)
        degree_by_seed.append({g: float(coverage[:, mask].mean()) for g, mask in groups.items()})
        saved = json.loads((directory / "eval.json").read_text(encoding="utf-8"))
        assert abs(coverage.mean() - saved["test_temporal"]["PICR_90"]) < 1e-7
        widths.append(saved["test_temporal"]["PICR_width_cm"])
    matrix = np.array(event_by_seed)  # seed x event
    event_mean = matrix.mean(axis=0)
    loo = np.array([np.delete(matrix, j, axis=1).mean(axis=1) for j in range(5)])
    bootstrap = matrix[:, draws].mean(axis=2).mean(axis=0)
    report = {
        "provenance": "Post-hoc CPU analysis; no inference or quantile recalibration",
        "seeds": SEEDS, "events": event_order, "inputs_sha256": inputs,
        "degree_definition": "in-degree + out-degree; incident conduits; parallel edges retained; no added self-loops",
        "overall_mean": float(matrix.mean()),
        "per_event_seed_mean": dict(zip(event_order, event_mean.tolist())),
        "per_seed_event_coverage": dict(zip(map(str, SEEDS), matrix.tolist())),
        "leave_one_2024_event_out": {
            "omitted_event_seed_mean": dict(zip(event_order, loo.mean(axis=1).tolist())),
            "median": float(np.median(loo.mean(axis=1))),
            "range": [float(loo.mean(axis=1).min()), float(loo.mean(axis=1).max())]},
        "event_bootstrap": {"rng_seed": 20261213, "draws": 10000,
            "unit": "whole 2024 event, same event draw across all seeds; five draws with replacement",
            "interpretation": "conditional evaluation-event composition sensitivity with fixed models and 2023 quantiles; not uncertainty across ensemble seeds or calibration events",
            "percentile95": np.quantile(bootstrap, [.025, .975]).tolist()},
        "degree": {g: {"n_nodes": int(mask.sum()),
            "mean": float(np.mean([v[g] for v in degree_by_seed])),
            "sample_sd": float(np.std([v[g] for v in degree_by_seed], ddof=1))}
            for g, mask in groups.items()},
        "width_cm": {"mean": float(np.mean(widths)), "sample_sd": float(np.std(widths, ddof=1)),
            "note": "unchanged in every evaluation sensitivity because intervals share timestep widths"},
        "calibration_sensitivity": "Not recomputed: final-arm saved eval files contain quantiles, not 2023 per-event absolute residuals",
        "secondary_continuity": "Final continuity_diag.json files contain only the event-specific primary diagnostic"
    }
    # Verify the diagnostic scope against each final shared-seed file.
    report["continuity_keys"] = {}
    for arm in ["main", "nocont"]:
        for seed in [42, 100, 200]:
            path = ROOT / f"results/checkpoints_aligned_20261211/{arm}_gated_pnorm_s{seed}/continuity_diag.json"
            d = json.loads(path.read_text(encoding="utf-8"))
            report["continuity_keys"][f"{arm}_{seed}"] = {"formula": d.get("formula"), "keys": list(d)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coverage_sensitivity.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ["inputs_sha256", "continuity_keys", "per_seed_event_coverage"]}, indent=2))


if __name__ == "__main__":
    main()
