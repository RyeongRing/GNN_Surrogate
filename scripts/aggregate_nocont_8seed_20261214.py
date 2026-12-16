"""Aggregate saved JSON only; no model imports, training, or inference.

Differences are no-continuity minus full model within the same ensemble seed.
All reductions precede display rounding; SD is the sample SD (ddof=1).
The original three-seed contrast must reproduce both archived unrounded
aggregates and the ten original manuscript cells before output is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/checkpoints_aligned_20261211"
OUT = ROOT / "results/final_aggregate_20261211/nocont_8seed_summary.json"
SEEDS = (42, 100, 200, 300, 400, 500, 600, 700)
ORIGINAL = SEEDS[:3]
METRICS = {
    "pooled_nse": ("NSE", 1, 3, "Pooled NSE"),
    "median_trajectory_nse": ("traj_nse_median", 1, 3, "Median trajectory NSE"),
    "dynamics_only_nse": ("dynamics_only_nse", 1, 3, "Dynamics-only NSE"),
    "peak_timing_min": ("peak_abs_timing_err_min_median", 1, 0, "Peak timing (min)"),
    "false_wet_pct": ("false_wet_gt5cm_on_dry", 100, 1, "False-wet rate (pp)"),
}
DIAGNOSTICS = {
    "primary_violation_pct": "violation_pct_mean_over_events",
    "mean_abs_primary_residual": "residual_abs_mean",
}


def describe(values):
    assert all(math.isfinite(v) for v in values.values()), values
    x = list(values.values())
    return {"n": len(x), "mean": statistics.mean(x),
            "sd": statistics.stdev(x), "min": min(x), "max": max(x),
            "values_by_seed": values}


def cell(summary, digits, signed=False):
    mean = summary["mean"] if summary["mean"] != 0 else 0.0
    return ("$" + format(mean, f"{'+' if signed else ''}.{digits}f")
            + r"\pm " + format(summary["sd"], f".{digits}f") + "$")


def compact(s):
    return re.sub(r"\s+", "", s)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", type=Path, required=True, help="private typeset manuscript for the cross-check")
    args = parser.parse_args()
    fingerprints, records, training = {}, {}, []
    for arm in ("main", "nocont"):
        records[arm] = {}
        for seed in SEEDS:
            directory = DATA / f"{arm}_gated_pnorm_s{seed}"
            saved = {}
            for name in ("eval.json", "continuity_diag.json"):
                p = directory / name
                raw = p.read_bytes()
                fingerprints[p.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
                saved[name] = json.loads(raw)
            assert saved["eval.json"]["n_members"] == 5
            assert saved["continuity_diag.json"]["ensemble"]["seed"] == seed
            records[arm][str(seed)] = saved
            if arm == "nocont":
                for member in saved["eval.json"]["members"]:
                    p = directory / f"history_{member['member']:02d}.json"
                    raw = p.read_bytes()
                    fingerprints[p.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
                    history = json.loads(raw)
                    training.append({"seed": seed, "member": member["member"],
                                     "stop_epoch": max(r["epoch"] for r in history),
                                     "best_epoch": member["best_epoch"],
                                     "done": (directory / f"DONE_{member['member']:02d}").is_file()})

    result = {
        "schema_version": 1, "seeds": SEEDS, "original_seeds": ORIGINAL,
        "definitions": {
            "paired_difference": "nocont minus main on the same ensemble seed",
            "summary": "arithmetic mean and sample SD (ddof=1), unrounded inputs",
            "false_wet": "eval false_wet_gt5cm_on_dry multiplied by 100; contrasts in pp",
            "peak_timing": "within-seed median absolute peak-timing error in minutes",
            "primary_violation_pct": "continuity_diag splits[split].violation_pct_mean_over_events",
            "mean_abs_primary_residual": "continuity_diag splits[split].residual_abs_mean",
            "scope": "internal depth--auxiliary-flux consistency only",
        }, "splits": {}, "sanity_check": {"passed": False, "comparisons": []},
        "source_sha256": fingerprints,
    }
    manuscript = args.manuscript.read_text(encoding="utf-8")
    for split, year, label in (("val_modelsel", 2022, "tab:ablation"),
                               ("test_temporal", 2024, "tab:ablation_2024")):
        archived_path = ROOT / f"results/final_aggregate_20261211/aggregate_{split}.json"
        archived = json.loads(archived_path.read_text(encoding="utf-8"))
        block = {"year": year, "arms": {}, "paired_nocont_minus_main": {}}
        table = manuscript.split(r"\label{" + label + "}", 1)[1].split(r"\end{table}", 1)[0]
        for arm in records:
            block["arms"][arm] = {}
            for metric, (key, scale, _, _) in METRICS.items():
                block["arms"][arm][metric] = describe({s: r["eval.json"][split][key] * scale
                                                          for s, r in records[arm].items()})
            for metric, key in DIAGNOSTICS.items():
                block["arms"][arm][metric] = describe({s: r["continuity_diag.json"]["splits"][split][key]
                                                          for s, r in records[arm].items()})
        for n, seeds in ((3, ORIGINAL), (8, SEEDS)):
            contrasts = {}
            for metric in (*METRICS, *DIAGNOSTICS):
                arms = block["arms"]
                contrasts[metric] = describe({str(s): arms["nocont"][metric]["values_by_seed"][str(s)]
                                             - arms["main"][metric]["values_by_seed"][str(s)] for s in seeds})
                if metric not in METRICS:
                    continue
                key, scale, digits, row = METRICS[metric]
                contrasts[metric] = describe({str(s): (records["nocont"][str(s)]["eval.json"][split][key]
                                                       - records["main"][str(s)]["eval.json"][split][key]) * scale
                                              for s in seeds})
                contrasts[metric]["latex_cell"] = cell(contrasts[metric], digits, signed=True)
                if n == 3:
                    old = archived["paired_differences"]["main_minus_nocont"]["metrics"][key]
                    assert math.isclose(contrasts[metric]["mean"], -old["mean"] * scale, abs_tol=1e-12)
                    assert math.isclose(contrasts[metric]["sd"], old["sd"] * scale, abs_tol=1e-12)
                    current = next(l for l in table.splitlines() if l.startswith(row + " &")).split("&")[3].strip()
                    # A subsequent run accepts the generated eight-seed cell too;
                    # the archived original remains the immutable sanity reference.
                    original_cell = cell({"mean": -old["mean"] * scale, "sd": old["sd"] * scale}, digits, True)
                    assert compact(contrasts[metric]["latex_cell"]) == compact(original_cell)
                    result["sanity_check"]["comparisons"].append({
                        "year": year, "metric": metric, "recomputed_3seed": contrasts[metric]["latex_cell"],
                        "original_cell": original_cell, "current_cell": current,
                        "unrounded_archive_match": True})
            block["paired_nocont_minus_main"][f"{n}_seed"] = contrasts
        for check in result["sanity_check"]["comparisons"]:
            if check["year"] == year:
                new = block["paired_nocont_minus_main"]["8_seed"][check["metric"]]["latex_cell"]
                assert compact(check["current_cell"]) in (compact(check["original_cell"]), compact(new)), check
                # Keep output identical before and after the authorized TeX update.
                del check["current_cell"]
                check["manuscript_cell_accepted"] = True
        signs, events = [], []
        for seed in SEEDS:
            a = records["main"][str(seed)]["eval.json"][split]
            b = records["nocont"][str(seed)]["eval.json"][split]
            signs.append(a["traj_nse_median"] - b["traj_nse_median"])
            assert a["per_event_traj_nse_median"].keys() == b["per_event_traj_nse_median"].keys()
            for event, v in a["per_event_traj_nse_median"].items():
                events.append({"seed": seed, "event": event,
                               "main_minus_nocont": v - b["per_event_traj_nse_median"][event]})
        block["trajectory_signs_main_minus_nocont"] = {
            "positive_seeds": sum(v > 0 for v in signs), "total_seeds": len(signs),
            "positive_event_seeds": sum(r["main_minus_nocont"] > 0 for r in events),
            "negative_event_seeds": sum(r["main_minus_nocont"] < 0 for r in events),
            "zero_event_seeds": sum(r["main_minus_nocont"] == 0 for r in events),
            "total_event_seeds": len(events), "per_event_seed": events}
        result["splits"][split] = block
    result["nocont_training"] = {"members": training,
        "missing_failed_members": sum(not r["done"] for r in training)}
    for key in ("stop_epoch", "best_epoch"):
        values = [r[key] for r in training]
        result["nocont_training"][key] = {"median": statistics.median(values), "min": min(values), "max": max(values)}
    result["sanity_check"]["passed"] = True
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("PASS: all ten original three-seed cells and archived unrounded summaries match; manuscript cells accepted.")
    for split, block in result["splits"].items():
        print(split)
        for metric, summary in block["paired_nocont_minus_main"]["8_seed"].items():
            print(metric, summary.get("latex_cell", (summary["mean"], summary["sd"])))
    print(OUT)


if __name__ == "__main__":
    main()
