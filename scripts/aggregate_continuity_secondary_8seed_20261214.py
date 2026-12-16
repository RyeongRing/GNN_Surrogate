"""Aggregate saved per-ensemble secondary continuity JSONs for Figure 5.

No model imports or inference. Event means are summarised across the locked
ensemble seeds; SD uses ddof=1. Paired differences are nocont minus main.
The source_dir field retains the archive's relative Windows path spelling,
including when --source-dir points to an external read-only input directory.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path, PureWindowsPath
import statistics

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = Path("results/continuity_secondary_20261214")
SEEDS = (42, 100, 200, 300, 400, 500, 600, 700)
SPLITS = ("val_modelsel", "test_temporal")
ARMS = ("main", "nocont")


def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Continuity inputs must contain finite numbers")
    return value


def aggregate(source_dir):
    records, deviations = {}, []
    for arm in ARMS:
        records[arm] = {}
        for seed in SEEDS:
            path = source_dir / f"{arm}_gated_pnorm_s{seed}" / "continuity_secondary.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["ensemble"]["seed"] != seed or record["ensemble"]["arm"] != arm:
                raise ValueError(f"Ensemble identity mismatch: {path}")
            records[arm][seed] = record
            for split in SPLITS:
                check = record["primary_check_vs_saved"][split]
                deviations.append(abs(finite_number(check["recomputed"]) - finite_number(check["saved"])))

    result = {"seeds": list(SEEDS), "source_dir": str(PureWindowsPath(SOURCE_DIR)), "splits": {}}
    for split in SPLITS:
        block = {}
        for arm in ARMS:
            values = {str(seed): finite_number(records[arm][seed]["splits"][split]["secondary_pct_mean_over_events"])
                      for seed in SEEDS}
            graph_means = [finite_number(records[arm][seed]["splits"][split]["secondary_pct_mean_over_graphs"])
                           for seed in SEEDS]
            block[arm] = {"values_by_seed": values,
                          "mean": statistics.mean(values.values()),
                          "sd": statistics.stdev(values.values()),
                          "mean_over_graphs_mean": statistics.mean(graph_means)}
        paired = [block["nocont"]["values_by_seed"][str(seed)] - block["main"]["values_by_seed"][str(seed)]
                  for seed in SEEDS]
        block["paired_nocont_minus_main"] = {"mean": statistics.mean(paired),
                                              "sd": statistics.stdev(paired), "min": min(paired)}
        result["splits"][split] = block
    result["primary_recompute_max_abs_dev_pct"] = max(deviations)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / SOURCE_DIR,
                        help="directory containing per-ensemble continuity_secondary.json files")
    parser.add_argument("--out", type=Path, default=ROOT / SOURCE_DIR / "summary_8seed.json")
    args = parser.parse_args()
    result = aggregate(args.source_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
