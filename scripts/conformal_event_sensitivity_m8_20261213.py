"""Calibration-storm sensitivity for the frozen main M8 ensembles.

Examples (run from any working directory):
  python scripts/conformal_event_sensitivity_m8_20261213.py --device cuda
  python scripts/conformal_event_sensitivity_m8_20261213.py --only s42 --device cuda
  python scripts/conformal_event_sensitivity_m8_20261213.py DIR1 DIR2 --device cpu

This dedicated post-selection analysis reads test_temporal deliberately. It never
calls the evaluator's main(), trains, selects a model, or changes eval.json.
Only sensitivity JSON files are written. No residual/prediction arrays are saved.
"""
from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import logging
import math
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))
SEEDS = (42, 100, 200, 300, 400, 500, 600, 700)
DEFAULT_GLOB = "results/checkpoints_aligned_20261211/main_gated_pnorm_s*"
DEFAULT_OUT = PROJECT / "results/final_aggregate_20261211/conformal_event_sensitivity_m8.json"
RNG_SEED = 20261213
ALPHA = 0.10
LOG = logging.getLogger("conformal_event_sensitivity_m8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    LOG.info("Saved %s", path)


def fingerprint(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


class EventCDF:
    """Uniform fine bins plus an explicit overflow bin, stored as uint32 counts.

    Finite bin k represents [k*w, (k+1)*w). Counts become inclusive cumulative
    counts in place. Overflow residuals remain in the denominator; a quantile
    hitting overflow aborts instead of silently clipping or dropping scores.
    """

    def __init__(self, events, steps, width_m, finite_bins):
        self.events = list(events)
        self.event_index = {e: i for i, e in enumerate(events)}
        self.steps = steps
        self.width = width_m
        self.finite_bins = finite_bins
        self.cdf = np.zeros((len(events), steps, finite_bins + 1), dtype=np.uint32)
        self.samples = np.zeros(len(events), dtype=np.int64)
        self.zero = np.zeros((len(events), steps), dtype=np.uint32)
        self.max_residual_m = 0.0
        self.ready = False

    def add(self, event, residual):
        if self.ready or residual.ndim != 2 or residual.shape[1] != self.steps:
            raise RuntimeError("Invalid histogram state or residual shape")
        if not np.isfinite(residual).all() or (residual < 0).any():
            raise RuntimeError(f"{event}: nonfinite or negative absolute residual")
        ei = self.event_index[event]
        self.samples[ei] += residual.shape[0]
        if self.samples[ei] > np.iinfo(np.uint32).max:
            raise RuntimeError("Per-event CDF would overflow uint32")
        self.max_residual_m = max(self.max_residual_m, float(residual.max()))
        self.zero[ei] += (residual == 0).sum(axis=0).astype(np.uint32)
        # Clamp before integer conversion so extremely large finite values are safe.
        codes = np.minimum(np.floor(residual / self.width), self.finite_bins).astype(np.int32)
        for t in range(self.steps):
            counts = np.bincount(codes[:, t])
            self.cdf[ei, t, :len(counts)] += counts.astype(np.uint32)

    def finish(self):
        if self.ready or (self.samples == 0).any():
            raise RuntimeError("Missing events or histogram already finalized")
        np.cumsum(self.cdf, axis=2, dtype=np.uint32, out=self.cdf)
        if not np.array_equal(self.cdf[:, :, -1],
                              np.broadcast_to(self.samples[:, None], self.cdf.shape[:2])):
            raise RuntimeError("Histogram count conservation failed")
        self.ready = True

    def quantile(self, weights):
        """Reproduce NumPy's DEFAULT linear quantile after score quantization.

        n is graph*node count PER TIMESTEP, never multiplied by T. Repeated
        bootstrap events repeat all their scores and contribute repeatedly to n.
        Query only E*T CDF cells per binary-search step; no weighted CDF copy.
        """
        weights = np.asarray(weights, dtype=np.int64)
        if not self.ready or weights.shape != self.samples.shape or (weights < 0).any():
            raise RuntimeError("Invalid event weights or unfinished CDF")
        n = int(weights @ self.samples)
        if n < 1:
            raise RuntimeError("Empty calibration sample")
        level = min(1.0, np.ceil((1 - ALPHA) * (n + 1)) / n)
        rank = (n - 1) * level
        ranks = np.array([math.floor(rank), math.ceil(rank)], dtype=np.int64)
        lo = np.zeros((self.steps, 2), dtype=np.int64)
        hi = np.full_like(lo, self.finite_bins)
        tt = np.arange(self.steps)[:, None]
        while (lo < hi).any():
            mid = (lo + hi) // 2
            values = np.zeros_like(mid)
            for e, weight in enumerate(weights):
                if weight:
                    values += int(weight) * self.cdf[e, tt, mid].astype(np.int64)
            above = values > ranks[None, :]
            hi = np.where(above, mid, hi)
            lo = np.where(above, lo, mid + 1)
        if (lo >= self.finite_bins).any():
            raise RuntimeError("Calibration quantile reached histogram overflow. "
                               "Increase --hist-max-cm (and, if needed, --bin-width-cm), then rerun.")
        # Midpoints bound the exact order statistics to +/- half a bin.
        order_values = (lo + 0.5) * self.width
        fraction = rank - math.floor(rank)
        q = order_values[:, 0] + fraction * (order_values[:, 1] - order_values[:, 0])
        return q

    def coverage(self, q, quantile_error_m=0.0):
        """Interpolated coverage and rigorous bin-count bounds, including q error.

        Interpolation within a test bin is an approximation, not a distributional
        assumption used for the bounds. Exact-zero masses are handled explicitly.
        Bounds cover the unquantized calibration quantile when error=w/2.
        """
        q = np.asarray(q, dtype=np.float64)
        if not self.ready or q.shape != (self.steps,) or not np.isfinite(q).all():
            raise RuntimeError("Invalid coverage threshold")
        if (q < 0).any() or (q >= self.finite_bins * self.width).any():
            raise RuntimeError("Coverage threshold outside finite histogram range")
        tt = np.arange(self.steps)

        def lookup(indices):
            values = self.cdf[:, tt, np.clip(indices, 0, self.finite_bins)].astype(np.float64)
            return np.where(indices[None, :] < 0, 0.0, values)

        position = q / self.width
        index = np.floor(position).astype(np.int64)
        below = lookup(index - 1)
        through = lookup(index)
        # Bin zero has a point mass at zero, which is always covered for q>=0.
        below = np.where(index[None, :] == 0, self.zero, below)
        estimate = below + (position - index)[None, :] * (through - below)
        low_index = np.floor(np.maximum(0, q - quantile_error_m) / self.width).astype(np.int64)
        high_index = np.floor((q + quantile_error_m) / self.width).astype(np.int64)
        lower = lookup(low_index - 1)
        lower = np.where(low_index[None, :] == 0, self.zero, lower)
        upper = lookup(high_index)
        denominator = int(self.samples.sum()) * self.steps
        return {"estimate": float(estimate.sum() / denominator),
                "lower": float(lower.sum() / denominator),
                "upper": float(upper.sum() / denominator),
                "per_event": {e: float(estimate[i].sum() / (self.samples[i] * self.steps))
                              for i, e in enumerate(self.events)}}

    def metadata(self):
        overflow = self.cdf[:, :, -1].astype(np.int64) - self.cdf[:, :, -2]
        return {"events": self.events, "n_graph_nodes_per_t_by_event": dict(zip(self.events, self.samples.tolist())),
                "max_abs_residual_cm": self.max_residual_m * 100,
                "overflow_counts_by_event_t": overflow.tolist(),
                "allocated_bytes": self.cdf.nbytes + self.zero.nbytes + self.samples.nbytes}


def validate_keys(ds, split, catalog):
    expected_n, year = (7, "2023") if split == "val_conformal" else (5, "2024")
    events = sorted({e for e, _ in ds.keys})
    declared = sorted(e for e, row in catalog.items() if row.get("split") == split)
    if events != declared or len(events) != expected_n or len(ds.keys) != len(set(ds.keys)):
        raise RuntimeError(f"{split}: event catalog/memmap mismatch or duplicated keys")
    for event in events:
        sets = {s for e, s in ds.keys if e == event}
        if sets != set(range(50)) or not catalog[event]["start"].startswith(year):
            raise RuntimeError(f"{split}/{event}: expected year {year} and parameter sets 0..49")
    if (ds.meta["N"], ds.meta["T"]) != (8480, 100):
        raise RuntimeError("Expected 8,480 nodes and 100 timesteps")
    return events


def deepest_quartile(ds):
    """Exactly reproduce eval_aligned_ensemble_20261211.py's float64 yb path.

    Read only targets, without a second inference pass. Store S*N means (17 MB)
    so NumPy's axis=0 reduction order matches the evaluator, including ties.
    The saved pertraj NPZ yb is float32 and is deliberately not used.
    """
    means = np.empty((len(ds), ds.meta["N"]), dtype=np.float64)
    for i, source in enumerate(ds.idx):
        y = np.array(ds.y[source], dtype=np.float64)
        if not np.isfinite(y).all():
            raise RuntimeError("Nonfinite test targets")
        means[i] = y.mean(1)
    node_mean = means.mean(0)
    edges = np.quantile(node_mean, [0, .25, .5, .75, 1])
    qbin = np.clip(np.searchsorted(edges[1:-1], node_mean, side="right"), 0, 3)
    mask = qbin == 3
    if not mask.any():
        raise RuntimeError("Exact deepest-depth quartile is empty")
    return mask, {"status": "exact", "source": "scripts/eval_aligned_ensemble_20261211.py",
                  "definition": "yb[s,n]=mean_t(y float64); node_mean=yb.mean(0); "
                                "edges=np.quantile(node_mean,[0,.25,.5,.75,1]); "
                                "qbin=clip(searchsorted(edges[1:-1],node_mean,side='right'),0,3); Q4=qbin==3",
                  "scope": "all test_temporal events and all 50 parameter sets; fixed across variants",
                  "n_nodes": int(mask.sum()), "bin_edges_cm": (edges * 100).tolist(),
                  "node_indices": np.flatnonzero(mask).tolist(),
                  "actual_mean_depth_range_cm": [float(node_mean[mask].min() * 100),
                                                 float(node_mean[mask].max() * 100)]}


def validate_checkpoints(directory, seed):
    import torch

    paths = sorted(directory.glob("member_*.pt"))
    if len(paths) != 5 or any(not (directory / f"DONE_{i:02d}").is_file() for i in range(5)):
        raise RuntimeError(f"{directory}: need exactly 5 completed members and DONE_00..04")
    keys, members, records = set(), [], []
    # Inspect one checkpoint at a time; retaining 5 state_dicts wastes host RAM.
    for path in paths:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        keys.add((ck["arm"], ck["decoder"], ck["seed"],
                  json.dumps(ck["base_cfg"], sort_keys=True, default=str), bool(ck.get("amp", False))))
        member = ck["member"]
        if ck["seed"] != seed or ck["member_seed"] != seed * 100 + member or not np.isfinite(ck["val_loss"]):
            raise RuntimeError(f"{path}: invalid checkpoint metadata")
        members.append(member)
        records.append({"file": path.name, "size_bytes": path.stat().st_size,
                        "mtime_ns": path.stat().st_mtime_ns, "member": member,
                        "epoch": ck["epoch"], "val_loss": float(ck["val_loss"])})
        del ck
    if len(keys) != 1 or sorted(members) != list(range(5)):
        raise RuntimeError(f"{directory}: inconsistent ensemble metadata")
    return records


def collect(ms, ds, device, hist, predict, q4_mask=None, q4_hist=None, reference_q=None):
    reference_counts = np.zeros(2, dtype=np.int64)
    start = time.perf_counter()
    seen = 0
    for i, (p, y, _) in enumerate(predict(ms, ds, device)):
        if i >= len(ds) or p.shape != (8480, 100) or y.shape != p.shape:
            raise RuntimeError("Unexpected prediction count/shape")
        event = ds.keys[i][0]
        residual = np.abs(y - p)
        hist.add(event, residual)
        if q4_hist is not None:
            q4_hist.add(event, residual[q4_mask])
        if reference_q is not None:
            covered = residual <= reference_q[None, :]
            reference_counts[0] += covered.sum()
            reference_counts[1] += covered[q4_mask].sum()
        seen += 1
        if seen % 25 == 0 or seen == len(ds):
            LOG.info("%s: %d/%d graphs, %.1f s", hist.events, seen, len(ds), time.perf_counter() - start)
    if seen != len(ds):
        raise RuntimeError("Inference ended before all samples were summarized")
    hist.finish()
    if q4_hist is not None:
        q4_hist.finish()
    return reference_counts


def metrics(q, test, q4):
    cov = test.coverage(q, test.width / 2)
    deep = q4.coverage(q, test.width / 2)
    return {"PICR90": cov["estimate"], "MPIW_cm": float(200 * q.mean()),
            "q_mean_cm": float(100 * q.mean()), "Q4_PICR90": deep["estimate"],
            "PICR90_bounds": [cov["lower"], cov["upper"]],
            "Q4_PICR90_bounds": [deep["lower"], deep["upper"]],
            "per_test_event_PICR90": cov["per_event"],
            "per_test_event_Q4_PICR90": deep["per_event"], "q_t_cm": (q * 100).tolist()}


def sanity_gate(full, ref, q4_definition, reference_counts, n_test, bin_width_cm):
    block = ref["test_temporal"]
    reference_q = np.asarray(ref["conformal_q_t_cm"], dtype=np.float64)
    if reference_q.shape != (100,) or not np.isfinite(reference_q).all():
        raise RuntimeError("eval.json has invalid conformal_q_t_cm")
    q4_ref = block["PICR_by_depth_quartile"]["Q4"]
    recomputed = {"PICR90": full["PICR90"], "MPIW_cm": full["MPIW_cm"], "Q4_PICR90": full["Q4_PICR90"]}
    targets = {"PICR90": float(block["PICR_90"]), "MPIW_cm": float(block["PICR_width_cm"]),
               "Q4_PICR90": float(q4_ref["picr"])}
    errors = {k: abs(recomputed[k] - targets[k]) for k in targets}
    q_error = float(np.max(np.abs(np.asarray(full["q_t_cm"]) - reference_q)))
    exact_at_ref = {"PICR90": float(reference_counts[0] / (n_test * 8480 * 100)),
                    "Q4_PICR90": float(reference_counts[1] / (n_test * q4_definition["n_nodes"] * 100))}
    checks = {"PICR90_within_1e-3": errors["PICR90"] <= 1e-3,
              "MPIW_within_0.01_cm": errors["MPIW_cm"] <= 0.01,
              "Q4_PICR90_within_1e-3": errors["Q4_PICR90"] <= 1e-3,
              "Q4_node_count_matches": q4_ref["n_nodes"] == q4_definition["n_nodes"],
              "q_t_within_0.01_cm": q_error <= 0.01,
              "exact_reference_q_PICR_within_1e-3": abs(exact_at_ref["PICR90"] - targets["PICR90"]) <= 1e-3,
              "exact_reference_q_Q4_within_1e-3": abs(exact_at_ref["Q4_PICR90"] - targets["Q4_PICR90"]) <= 1e-3}
    gate = {"passed": all(checks.values()), "checks": checks, "reproduced": recomputed,
            "reference": targets, "absolute_errors": errors, "max_q_t_abs_error_cm": q_error,
            "q_error_within_histogram_bound_diagnostic": q_error <= bin_width_cm / 2 + 1e-10,
            "diagnostic_note": "Histogram error bound is relative to this run's inference. "
                               "CPU/CUDA or library changes may also affect agreement with eval.json.",
            "exact_inference_coverage_at_reference_q": exact_at_ref}
    if not gate["passed"]:
        raise RuntimeError("SANITY GATE FAILED; no sensitivity result written for this seed.\n" +
                           json.dumps(gate, indent=2) + "\nCheck frozen checkpoints/memmap, device numerics, "
                           "and histogram resolution. Do not report failed results.")
    LOG.info("Sanity gate passed: %s", errors)
    return gate


HEADLINE_METRICS = ("PICR90", "MPIW_cm", "q_mean_cm", "Q4_PICR90")


def variant_summary(rows, full):
    summary = {}
    for key in HEADLINE_METRICS:
        values = np.array([r[key] for r in rows.values()])
        delta = values - full[key]
        summary[key] = {"min": float(values.min()), "max": float(values.max()),
                        "range": float(np.ptp(values)), "mean": float(values.mean()),
                        "min_delta_vs_full": float(delta.min()), "max_delta_vs_full": float(delta.max()),
                        "max_abs_delta_vs_full": float(np.abs(delta).max())}
    return summary


def most_influential(rows, full, key):
    event = max(rows, key=lambda e: abs(rows[e][key] - full[key]))
    return {"removed_event_id": event, "metric": key, "full": full[key],
            "after_removal": rows[event][key], "signed_delta": rows[event][key] - full[key],
            "absolute_delta": abs(rows[event][key] - full[key])}


def analyze_seed(directory, args, catalog, device):
    import torch
    from eval_aligned_ensemble_20261211 import load_members, predict
    from src.data.memmap_dataset import MemmapGraphDataset

    start = time.perf_counter()
    seed = int(re.fullmatch(r"main_gated_pnorm_s(\d+)", directory.name)[1])
    reference_path = directory / "eval.json"
    ref = read_json(reference_path)
    if "test_temporal" not in ref or ref.get("n_members") != 5:
        raise RuntimeError(f"{reference_path}: require an existing final 5-member evaluation")
    reference_q = np.asarray(ref["conformal_q_t_cm"], dtype=np.float64) / 100
    if reference_q.shape != (100,) or not np.isfinite(reference_q).all() or (reference_q < 0).any():
        raise RuntimeError(f"{reference_path}: invalid reference q_t")
    member_records = validate_checkpoints(directory, seed)
    ms = load_members(directory, device)
    cal_ds = MemmapGraphDataset("val_conformal")
    cal_events = validate_keys(cal_ds, "val_conformal", catalog)
    cal = EventCDF(cal_events, 100, args.bin_width_cm / 100, args.finite_bins)
    collect(ms, cal_ds, device, cal, predict)
    del cal_ds
    gc.collect()

    test_ds = MemmapGraphDataset("test_temporal")
    test_events = validate_keys(test_ds, "test_temporal", catalog)
    q4_mask, q4_definition = deepest_quartile(test_ds)
    test = EventCDF(test_events, 100, cal.width, cal.finite_bins)
    q4 = EventCDF(test_events, 100, cal.width, cal.finite_bins)
    reference_counts = collect(ms, test_ds, device, test, predict, q4_mask, q4, reference_q)
    n_test = len(test_ds)
    del test_ds, ms
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    inference_seconds = time.perf_counter() - start

    ones = np.ones(len(cal_events), dtype=np.int64)
    full = metrics(cal.quantile(ones), test, q4)
    gate = sanity_gate(full, ref, q4_definition, reference_counts, n_test, args.bin_width_cm)
    singles, loeo = {}, {}
    for i, event in enumerate(cal_events):
        single_weights = np.zeros_like(ones)
        single_weights[i] = 1
        singles[event] = metrics(cal.quantile(single_weights), test, q4)
        loeo[event] = metrics(cal.quantile(ones - single_weights), test, q4)
        loeo[event]["delta_PICR90_vs_full"] = loeo[event]["PICR90"] - full["PICR90"]
        loeo[event]["delta_Q4_PICR90_vs_full"] = loeo[event]["Q4_PICR90"] - full["Q4_PICR90"]

    # Reset per seed: identical storm draws enable paired comparisons across seeds.
    rng = np.random.default_rng(RNG_SEED)
    draws = rng.integers(0, len(cal_events), size=(args.B, len(cal_events)))
    weights = np.array([np.bincount(row, minlength=len(cal_events)) for row in draws])
    unique, inverse = np.unique(weights, axis=0, return_inverse=True)
    cache = []
    for i, weight in enumerate(unique):
        cache.append(metrics(cal.quantile(weight), test, q4))
        if (i + 1) % 250 == 0:
            LOG.info("s%d bootstrap: %d/%d distinct event-weight vectors", seed, i + 1, len(unique))
    boot = {key: np.array([r[key] for r in cache])[inverse] for key in HEADLINE_METRICS}
    bootstrap = {"B": args.B, "rng_seed": RNG_SEED, "rng": "numpy.default_rng / PCG64",
                 "event_order": cal_events, "resampling_unit": "whole calibration event, with replacement",
                 "n_events_per_draw": len(cal_events), "n_unique_weight_vectors": len(unique),
                 "percentile_method": "numpy.percentile(method='linear')",
                 "percentiles": {key: dict(zip(("p2_5", "p50", "p97_5"),
                                              np.percentile(values, [2.5, 50, 97.5]).tolist()))
                                 for key, values in boot.items()},
                 "draw_metrics": {key: value.tolist() for key, value in boot.items()},
                 "event_multiplicities": weights.tolist()}
    # Report histogram uncertainty over every distinct analysis, not just baseline.
    all_rows = [full, *singles.values(), *loeo.values(), *cache]
    approximation = {"bin_width_cm": args.bin_width_cm,
                     "finite_upper_edge_cm": args.finite_bins * args.bin_width_cm,
                     "max_quantile_abs_error_cm": args.bin_width_cm / 2,
                     "max_MPIW_abs_error_cm": args.bin_width_cm,
                     "coverage_estimator": "linear interpolation within bins; exact zero mass",
                     "coverage_bounds": "conservative CDF bounds including half-bin calibration quantile error",
                     "max_PICR90_bound_span": max(r["PICR90_bounds"][1] - r["PICR90_bounds"][0] for r in all_rows),
                     "max_Q4_PICR90_bound_span": max(r["Q4_PICR90_bounds"][1] - r["Q4_PICR90_bounds"][0] for r in all_rows),
                     "bootstrap_PICR90_percentile_bounds": {}, "bootstrap_Q4_PICR90_percentile_bounds": {}}
    for key, target in (("PICR90_bounds", "bootstrap_PICR90_percentile_bounds"),
                        ("Q4_PICR90_bounds", "bootstrap_Q4_PICR90_percentile_bounds")):
        bounds = np.array([r[key] for r in cache])[inverse]
        approximation[target] = dict(zip(("p2_5", "p50", "p97_5"),
                                           np.percentile(bounds, [2.5, 50, 97.5], axis=0).tolist()))
    rainfall = [{"event_id": event, **{key: catalog[event][key]
                 for key in ("start", "end", "total_mm", "peak_mm_hr")}} for event in cal_events]
    result = {"schema_version": 1, "analysis": "main M8 calibration-event sensitivity",
              "seed": seed, "directory": str(directory), "device": str(device), "n_members": 5,
              "sources": {"eval": fingerprint(reference_path), "catalog": fingerprint(PROJECT / "data/event_catalog.json"),
                          "memmap_metadata": fingerprint(PROJECT / "results/memmap_gauge401fix_20261211/meta.json"),
                          "evaluator": fingerprint(PROJECT / "scripts/eval_aligned_ensemble_20261211.py"),
                          "script": fingerprint(Path(__file__).resolve()), "members": member_records},
              "software": {"numpy": np.__version__, "torch": torch.__version__,
                           "cuda_runtime": torch.version.cuda},
              "conformal": {"alpha": ALPHA, "level": "min(1, ceil(0.9*(n+1))/n)",
                            "quantile_method": "linear", "n": "sum(event multiplicity * graphs * nodes), per timestep",
                            "coverage": "mean(abs(y-p)<=q_t), pooled over test graphs, nodes, time",
                            "MPIW_cm": "2*mean_t(q_t)*100; no lower-bound clipping"},
              "interpretation": "Descriptive sensitivity conditional on seven observed calibration storms, "
                                "fixed fitted models and five fixed test storms. Bootstrap percentile ranges "
                                "are not a distribution-free event-level coverage guarantee.",
              "calibration_events": rainfall, "test_events": test_events,
              "deepest_quartile": q4_definition, "histogram_approximation": approximation,
              "residual_summaries": {"calibration": cal.metadata(), "test": test.metadata(), "test_Q4": q4.metadata()},
              "sanity_gate": gate, "full": full, "single_event": singles, "leave_one_event_out": loeo,
              "single_event_summary": variant_summary(singles, full),
              "loeo_summary": variant_summary(loeo, full),
              "most_influential_removal": most_influential(loeo, full, "PICR90"),
              "most_influential_removal_Q4": most_influential(loeo, full, "Q4_PICR90"),
              "bootstrap": bootstrap,
              "runtime_seconds": {"inference_and_target_scan": inference_seconds,
                                  "total": time.perf_counter() - start}}
    write_json(directory / "conformal_event_sensitivity.json", result)
    return result


def flatten_scalars(block, prefix=""):
    out = {}
    for key, value in block.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.update(flatten_scalars(value, name))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = float(value)
    return out


def aggregate(results, args):
    rows = {}
    for r in results:
        # Include per-event numbers and all percentile endpoints; do not pool
        # bootstrap draws or seed*variant values to estimate between-seed SD.
        blocks = {key: r[key] for key in ("full", "single_event", "leave_one_event_out",
                                         "single_event_summary", "loeo_summary",
                                         "most_influential_removal", "most_influential_removal_Q4")}
        blocks["bootstrap_percentiles"] = r["bootstrap"]["percentiles"]
        blocks["approximation"] = r["histogram_approximation"]
        rows[r["seed"]] = flatten_scalars(blocks)
    summaries = {}
    for key in sorted({key for row in rows.values() for key in row}):
        by_seed = {str(seed): row[key] for seed, row in rows.items() if key in row}
        values = list(by_seed.values())
        summaries[key] = {"n": len(values), "mean": statistics.mean(values),
                          "sd": statistics.stdev(values) if len(values) >= 2 else None,
                          "values_by_seed": by_seed}
    variants = [{"seed": r["seed"], "removed_event_id": event,
                 "PICR90": row["PICR90"], "Q4_PICR90": row["Q4_PICR90"]}
                for r in results for event, row in r["leave_one_event_out"].items()]
    ranges = {}
    for key in ("PICR90", "Q4_PICR90"):
        low, high = min(variants, key=lambda row: row[key]), max(variants, key=lambda row: row[key])
        ranges[key] = {"min": low[key], "max": high[key], "range": high[key] - low[key],
                       "min_variant": low, "max_variant": high, "n_seed_variants": len(variants)}
    seeds = sorted(rows)
    return {"schema_version": 1, "analysis": "main M8 calibration-event sensitivity",
            "included_seeds": seeds, "n_seeds": len(seeds), "expected_seeds": list(SEEDS),
            "missing_seeds": sorted(set(SEEDS) - set(seeds)), "complete_eight_seed_summary": seeds == list(SEEDS),
            "B": args.B, "bootstrap_rng_seed": RNG_SEED,
            "all_sanity_gates_passed": all(r["sanity_gate"]["passed"] for r in results),
            "aggregation": "Unweighted mean and sample SD (statistics.stdev, ddof=1), "
                           "as aggregate_final_20261211.py; n=1 SD=null. Bootstrap endpoints summarized "
                           "across seeds separately; no pooled bootstrap CI.",
            "headline_mean_sd": summaries, "loeo_range_all_seeds_and_variants": ranges,
            "most_influential_removal_counts": dict(Counter(r["most_influential_removal"]["removed_event_id"] for r in results)),
            "most_influential_removal_Q4_counts": dict(Counter(r["most_influential_removal_Q4"]["removed_event_id"] for r in results)),
            "per_seed_files": {str(r["seed"]): str(Path(r["directory"]) / "conformal_event_sensitivity.json") for r in results}}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("seed_dirs", nargs="*", type=Path, help="explicit list of seed directories (overrides glob)")
    parser.add_argument("--seeds-dir-glob", nargs="+", default=[DEFAULT_GLOB], help="one or more quoted glob patterns")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--B", type=int, default=2000)
    parser.add_argument("--only", help="one seed, e.g. s42 or 42")
    parser.add_argument("--out", type=Path, help="aggregate JSON path; partial runs default to a distinct filename")
    parser.add_argument("--bin-width-cm", type=float, default=0.001,
                        help="fixed histogram bin width in cm, at most 0.01 (default: 0.001)")
    parser.add_argument("--hist-max-cm", type=float, default=200.0,
                        help="finite histogram upper edge; larger scores go to overflow (default: 200)")
    args = parser.parse_args(argv)
    if args.B < 1 or not math.isfinite(args.bin_width_cm) or not 0 < args.bin_width_cm <= 0.01:
        parser.error("--B must be positive; --bin-width-cm must be finite and in (0,0.01]")
    if not math.isfinite(args.hist_max_cm) or args.hist_max_cm <= args.bin_width_cm:
        parser.error("--hist-max-cm must be finite and exceed the bin width")
    args.finite_bins = math.ceil(args.hist_max_cm / args.bin_width_cm)
    # 7 calibration + 5 test + 5 test-Q4 histograms, each with T=100.
    histogram_bytes = 17 * 100 * (args.finite_bins + 1) * 4
    if histogram_bytes > 2.0e9:
        parser.error(f"Histograms alone need {histogram_bytes / 1e9:.2f} GB; limit is 2 GB "
                     "to reserve RAM for torch, mapped targets and temporary arrays")
    if args.only is not None and not re.fullmatch(r"s?\d+", args.only):
        parser.error("--only must look like s42 or 42")
    return args


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    candidates = args.seed_dirs or [Path(p) for pattern in args.seeds_dir_glob
                                   for p in glob.glob(str(PROJECT / pattern))]
    directories = sorted({(PROJECT / p).resolve() for p in candidates})
    if args.only is not None:
        suffix = f"_s{int(args.only.lstrip('s'))}"
        directories = [d for d in directories if d.name.endswith(suffix)]
    if not directories:
        raise RuntimeError("No matching seed directories")
    for directory in directories:
        match = re.fullmatch(r"main_gated_pnorm_s(\d+)", directory.name)
        if not directory.is_dir() or match is None or int(match[1]) not in SEEDS:
            raise RuntimeError(f"Not a planned main M8 seed directory: {directory}")
    if len({d.name for d in directories}) != len(directories):
        raise RuntimeError("Duplicate seed identifiers in directory list")
    complete = {int(d.name.rsplit('_s', 1)[1]) for d in directories} == set(SEEDS)
    if not args.seed_dirs and args.seeds_dir_glob == [DEFAULT_GLOB] and args.only is None and not complete:
        raise RuntimeError("Default full run requires all eight planned seed directories. "
                           "Use --only or an explicit directory list for a partial run.")
    out = args.out
    if out is None:
        tag = "_".join(d.name.rsplit('_', 1)[1] for d in directories)
        out = DEFAULT_OUT if complete else DEFAULT_OUT.with_name(DEFAULT_OUT.stem + f"_{tag}.json")
    out = (PROJECT / out).resolve()
    # Prevent an --out typo from overwriting any other result or source file.
    if out.suffix.lower() != ".json":
        raise RuntimeError("--out must be an aggregate JSON filename")
    if out.exists() and read_json(out).get("analysis") != "main M8 calibration-event sensitivity":
        raise RuntimeError("Refusing to overwrite a file that is not a sensitivity result")
    for directory in directories:
        if not (directory / "eval.json").is_file():
            raise RuntimeError(f"Missing {directory / 'eval.json'}; no evaluation will be launched")
    catalog_rows = read_json(PROJECT / "data/event_catalog.json")
    catalog = {row["event_id"]: row for row in catalog_rows}
    if len(catalog) != len(catalog_rows):
        raise RuntimeError("Duplicated event IDs in event_catalog.json")
    # Lazy imports make --help/import checks independent of GPU/model loading.
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable; use --device cpu explicitly")
    torch.set_num_threads(4)
    device = torch.device(args.device)
    LOG.info("Dedicated frozen-model temporal sensitivity; no evaluator --final invocation")
    LOG.info("%d seed(s); dense histogram payload %.3f GB; aggregate %s", len(directories),
             17 * 100 * (args.finite_bins + 1) * 4 / 1e9, out)
    results = []
    for directory in directories:
        LOG.info("Starting %s", directory.name)
        results.append(analyze_seed(directory, args, catalog, device))
        gc.collect()
    write_json(out, aggregate(results, args))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
