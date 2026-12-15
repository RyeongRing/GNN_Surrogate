"""Frozen independent evaluation; imports and executes the original metric code.

    python scripts/eval_independent2025_20261213.py --device cuda
    python scripts/eval_independent2025_20261213.py --device cpu --only s42

The original scripts put their metric/statistic code inside main(), rather
than exposing metric functions. The adapters below compile those unchanged
AST statement blocks from the imported functions. They remove only dataset
selection and file-writing statements; no metric formula is copied/replaced.
Structural checks fail closed if the upstream scripts change their layout.
Importing this script performs no inference and writes no files.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import inspect
import json
import os
import sys
import textwrap
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "scripts"))
ORIG = PROJECT / "results/memmap_gauge401fix_20261211"
NEW = PROJECT / "results/memmap_independent2025_20261213"
CHECKPOINTS = PROJECT / "results/checkpoints_aligned_20261211"
OUTPUT = PROJECT / "results/final_aggregate_20261211"
SPLIT = "test_independent2025"
SEEDS = (42, 100, 200, 300, 400, 500, 600, 700)
EVENTS = [f"E{i}" for i in range(201, 206)]
QUARTILE_NOTE = (
    "Nodes are ranked by mean reference depth over all samples and timesteps of the evaluated split. "
    "np.quantile at [0,.25,.5,.75,1], searchsorted on interior edges with side='right', clipped to 0..3. "
    "The 2025 boundaries are computed on all 250 2025 samples, not copied from 2024. "
    "Q4 coverage averages every sample/time at those nodes. Per-event tables recompute bins within each event."
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compile_adapter(original, name, signature, prefix, statements, suffix):
    """Wrap original AST nodes without editing their arithmetic or thresholds."""
    wrapper = ast.parse(f"def {name}({signature}):\n    pass\n").body[0]
    wrapper.body = ast.parse(prefix).body + copy.deepcopy(statements) + ast.parse(suffix).body
    module = ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[]))
    namespace = dict(original.__globals__)
    exec(compile(module, inspect.getsourcefile(original), "exec"), namespace)
    return namespace[name]


def original_adapters(aligned_main, pertraj_main):
    """Locate the exact original split metrics and per-trajectory accumulation."""
    aligned = ast.parse(textwrap.dedent(inspect.getsource(aligned_main))).body[0]
    loops = [n for n in aligned.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name)
             and n.target.id == "split"]
    require(len(loops) == 1, "Cannot locate the original aligned split loop")
    body = loops[0].body
    require(isinstance(body[0], ast.Assign) and ast.unparse(body[0].targets[0]) == "ds"
            and "MemmapGraphDataset" in ast.unparse(body[0].value), "Aligned dataset boundary changed")
    require(isinstance(body[-1], ast.Expr) and isinstance(body[-1].value, ast.Call)
            and ast.unparse(body[-1].value.func) == "np.savez_compressed", "Aligned output boundary changed")
    require(isinstance(body[-2], ast.Assign) and ast.unparse(body[-2].targets[0]) == "res[split]",
            "Aligned metric-result boundary changed")
    metrics = compile_adapter(aligned_main, "shared_metrics", "ms, ds, dev, q_t, predict",
                              "res = {}\nsplit = 'result'\n", body[1:-1],
                              "return res[split], acc, dts\n")
    pertraj = ast.parse(textwrap.dedent(inspect.getsource(pertraj_main))).body[0]
    outer = [n for n in pertraj.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name)
             and n.target.id == "split"]
    require(len(outer) == 1, "Cannot locate the original pertraj split loop")
    initial = [n for n in outer[0].body if isinstance(n, ast.Assign)
               and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("stats", "pooled")]
    require(len(initial) == 2, "Original pertraj initializer changed")
    initialize = compile_adapter(pertraj_main, "initialize", "", "", initial, "return stats, pooled\n")
    inner = [n for n in ast.walk(outer[0]) if isinstance(n, ast.For)
             and ast.unparse(n.target) == "(i, batch)"]
    require(len(inner) == 1, "Cannot locate original pertraj accumulation loop")
    collection = inner[0].body[3:-1]
    require(isinstance(collection[0], ast.If) and "stats" in ast.unparse(collection[0].test)
            and isinstance(collection[-1], ast.AugAssign)
            and ast.unparse(collection[-1].target) == "pooled", "Original pertraj accumulation boundaries changed")
    collect = compile_adapter(pertraj_main, "collect", "p, y, i, n_s, stats, pooled", "", collection,
                              "return stats, pooled\n")
    return metrics, initialize, collect


def validate_members(directory, seed, torch):
    paths = sorted(directory.glob("member_*.pt"))
    require(len(paths) == 5 and all((directory / f"DONE_{i:02d}").is_file() for i in range(5)),
            f"Need exactly five finished members: {directory}")
    metadata = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    require(sorted(m["member"] for m in metadata) == list(range(5)), "Member IDs mismatch")
    require(all(m["seed"] == seed and m["member_seed"] == seed * 100 + m["member"]
                and m["arm"] == "main" and m["decoder"] == "gated"
                and m["base_cfg"].get("param_norm") is True for m in metadata),
            f"Frozen main_gated_pnorm metadata mismatch: {directory}")
    keys = {(json.dumps(m["base_cfg"], sort_keys=True), bool(m.get("amp", False))) for m in metadata}
    require(len(keys) == 1, "Inconsistent ensemble member configurations")
    import numpy as np
    require(all(np.isfinite(m["val_loss"]) for m in metadata), "Nonfinite member validation loss")
    return paths


def validate_memmaps(np):
    for root in (ORIG, NEW):
        require((root / "DONE").is_file(), f"Incomplete memmap: {root}")
    om = json.loads((ORIG / "meta.json").read_text(encoding="utf-8"))
    nm = json.loads((NEW / "meta.json").read_text(encoding="utf-8"))
    require(nm["S"] == 250 and nm["splits"] == {SPLIT: list(range(250))}, "Unexpected independent split")
    require(nm["index"] == [[event, sid] for event in EVENTS for sid in range(50)], "Unexpected independent rows")
    require(all(nm[k] == om[k] for k in ("N", "T", "F")), "Memmap dimensions differ")
    require(nm.get("gates") and all(nm["gates"].values()), "Missing/failed memmap gates")
    from src.models.aligned_rain import AlignedRainGNN
    require(list(AlignedRainGNN.PARAM_LO) == nm["normalization"]["PARAM_LO"]
            and list(AlignedRainGNN.PARAM_HI) == nm["normalization"]["PARAM_HI"],
            "Frozen parameter scaling changed since memmap construction")
    for filename in ("edge_index.npy", "edge_attr.npy"):
        np.testing.assert_array_equal(np.load(NEW / filename), np.load(ORIG / filename))
    return nm


def enrich_width(block):
    """q_t depends only on time; its mean width is identical for every node subset."""
    block["MPIW_cm"] = block["PICR_width_cm"]
    block["deepest_depth_quartile_PICR90"] = block["PICR_by_depth_quartile"]["Q4"]["picr"]
    block["deepest_depth_quartile_MPIW_cm"] = block["PICR_width_cm"]
    return block


def evaluate_seed(seed, device, nm, np, torch, shared_metrics, initialize, collect, load_members, predict,
                  MemmapGraphDataset, clean):
    t0 = time.monotonic()
    directory = CHECKPOINTS / f"main_gated_pnorm_s{seed}"
    paths = validate_members(directory, seed, torch)
    reference_path = directory / "eval.json"
    reference_hash = sha256(reference_path)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    require(reference["n_members"] == 5, "Reference ensemble size mismatch")
    q_t = np.asarray(reference["conformal_q_t_cm"], dtype=np.float64) / 100.0
    require(q_t.shape == (nm["T"],) and np.isfinite(q_t).all() and (q_t >= 0).all(), "Invalid saved q_t")
    members = load_members(directory, device)
    # This is a fresh prediction on original 2024 targets, not a comparison of saved numbers.
    temporal = MemmapGraphDataset("test_temporal", root=ORIG)
    gate_result, _, _ = shared_metrics(members, temporal, device, q_t, predict)
    actual = gate_result["PICR_90"]
    expected = reference["test_temporal"]["PICR_90"]
    error = abs(actual - expected)
    require(np.isfinite(error) and error <= 1e-3, f"s{seed}: 2024 PICR90 gate failed ({actual} vs {expected})")
    # Stronger auxiliary consistency checks use the same original metric routine.
    for key in ("NSE", "RMSE_cm", "MAE_cm", "PICR_width_cm"):
        np.testing.assert_allclose(gate_result[key], reference["test_temporal"][key], rtol=1e-5, atol=1e-5,
                                   err_msg=f"s{seed}: 2024 {key} reproduction")
    print(f"s{seed}: 2024 PICR90 gate PASS (absolute error {error:.3g})", flush=True)
    ds = MemmapGraphDataset(SPLIT, root=NEW)
    stats, pooled = initialize()

    def checked_predict(ms, data, dev):
        nonlocal stats, pooled
        for i, (p, y, dt) in enumerate(predict(ms, data, dev)):
            require(np.isfinite(p).all() and np.isfinite(y).all(), f"Nonfinite prediction/target: s{seed}, row {i}")
            stats, pooled = collect(p, y, i, len(data), stats, pooled)
            yield p, y, dt
            if (i + 1) % 50 == 0:
                print(f"s{seed}: {i + 1}/250 independent samples", flush=True)

    result, acc, dts = shared_metrics(members, ds, device, q_t, checked_predict)
    # Both imported implementations must produce the same trajectory statistics.
    for original, aligned in (("sse", "sse"), ("sst", "sst"), ("max_true", "mt"), ("max_pred", "mp"),
                              ("tmax_true", "tt"), ("tmax_pred", "tp")):
        np.testing.assert_allclose(stats[original], acc[aligned], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(stats["sum_true"], acc["yb"] * nm["T"], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(stats["sum_pred"], acc["pb"] * nm["T"], rtol=1e-6, atol=1e-7)
    # Reuse the same metric block for event subsets. This performs 250 extra
    # predictions per seed, avoiding a multi-GB prediction cache or new formulas.
    class EventSubset(torch.utils.data.Subset):
        def __init__(self, event):
            indices = [i for i, key in enumerate(ds.keys) if key[0] == event]
            super().__init__(ds, indices)
            self.keys = [ds.keys[i] for i in indices]

    per_event = {}
    for event in EVENTS:
        subset = EventSubset(event)
        require(len(subset) == 50, f"Missing event samples: {event}")
        block, _, _ = shared_metrics(members, subset, device, q_t, predict)
        per_event[event] = enrich_width(block)
    require(sha256(reference_path) == reference_hash, "Original eval.json changed during evaluation")
    result = enrich_width(result)
    payload = {"seed": seed, "dir": str(directory), "n_members": 5, "split": SPLIT,
               "q_t_source": str(reference_path.relative_to(PROJECT)) + "::conformal_q_t_cm (2023 val_conformal)",
               "conformal_q_t_cm": reference["conformal_q_t_cm"], "q_t_unchanged": True,
               "gates": {"test_temporal_PICR90": {"pass": True, "recomputed": actual,
               "reference": expected, "absolute_error": error, "tolerance": 1e-3},
               "original_pertraj_statistics_agree": True}, SPLIT: result, "per_event": per_event,
               "quartile_definition": QUARTILE_NOTE, "runtime_seconds": time.monotonic() - t0,
               "provenance": {"original_eval_sha256": reference_hash,
               "new_memmap_meta_sha256": sha256(NEW / "meta.json"),
               "checkpoint_sha256": {path.name: sha256(path) for path in paths},
               "metric_source_sha256": {name: sha256(PROJECT / "scripts" / name) for name in (
                   "eval_aligned_ensemble_20261211.py", "pertraj_eval_final_20261211.py", "aggregate_final_20261211.py")}}}
    # Preserve the original pertraj diagnostic schema, including absolute-error sums.
    np.savez_compressed(directory / "pertraj_test_independent2025.npz", event_id=np.array([k[0] for k in ds.keys]),
                        set_id=np.array([k[1] for k in ds.keys]), T=nm["T"], dt=dts, cov=acc["cov"], **stats)
    (directory / "eval_independent2025.json").write_text(json.dumps(clean(payload), indent=2, allow_nan=False), encoding="utf-8")
    return payload


def write_summary(describe, scalars, clean, finite):
    baseline_path = OUTPUT / "aggregate_test_temporal.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    require(baseline["split"] == "test_temporal" and baseline["arms"]["main"]["included_seeds"] == list(SEEDS),
            "Existing 2024 aggregate does not contain the fixed eight seeds")
    rows, missing = {}, []
    for seed in SEEDS:
        path = CHECKPOINTS / f"main_gated_pnorm_s{seed}" / "eval_independent2025.json"
        if not path.is_file():
            missing.append(seed)
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        require(record["seed"] == seed and record["q_t_unchanged"] is True
                and record["gates"]["test_temporal_PICR90"]["pass"] is True, f"Invalid saved evaluation: {path}")
        require(record["provenance"]["new_memmap_meta_sha256"] == sha256(NEW / "meta.json"), "Stale independent evaluation")
        require(record["provenance"]["original_eval_sha256"] == sha256(path.parent / "eval.json"), "Stale q_t source")
        for name, digest in record["provenance"]["checkpoint_sha256"].items():
            require(sha256(path.parent / name) == digest, f"Checkpoint changed after evaluation: {path.parent / name}")
        for name, digest in record["provenance"]["metric_source_sha256"].items():
            require(sha256(PROJECT / "scripts" / name) == digest, f"Metric source changed after evaluation: {name}")
        rows[seed] = scalars(record[SPLIT])
    metric_names = sorted({key for row in rows.values() for key in row})
    # Aliases are mapped to existing aggregate fields; 2024 results are never refitted/recomputed here.
    aliases = {"MPIW_cm": "PICR_width_cm", "deepest_depth_quartile_PICR90": "PICR_by_depth_quartile.Q4.picr",
               "deepest_depth_quartile_MPIW_cm": "PICR_width_cm"}
    comparison = {}
    for name in metric_names:
        original_name = aliases.get(name, name)
        require(original_name in baseline["arms"]["main"]["metrics"], f"2024 aggregate lacks {original_name}")
        comparison[name] = {"2025_test_independent": describe({s: rows.get(s, {}).get(name) for s in SEEDS}),
                            "2024_test_temporal": baseline["arms"]["main"]["metrics"][original_name],
                            "2024_source_key": original_name}
    summary = {"complete_eight_seeds": not missing, "expected_seeds": list(SEEDS), "included_seeds": sorted(rows),
               "missing_seeds": missing, "sd_definition": "sample SD (ddof=1); null for fewer than two seeds",
               "quartile_definition": QUARTILE_NOTE, "baseline_source": str(baseline_path.relative_to(PROJECT)),
               "baseline_sha256": sha256(baseline_path), "metrics": comparison}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "independent2025_summary.json").write_text(json.dumps(clean(summary), indent=2, allow_nan=False), encoding="utf-8")
    def display(block):
        if not finite(block["mean"]):
            return "미산출"
        sd = f"{block['sd']:.4f}" if finite(block["sd"]) else "미산출"
        return f"{block['mean']:.4f} ± {sd} (n={block['n']})"
    lines = ["# 독립 2025 평가", "", f"완료 seed: {len(rows)}/8. " + ("8개 seed 집계 완료." if not missing else "부분 결과이며 8개 seed 최종 결과가 아님."), "",
             "| 지표 | 2025 독립 평가, 평균 ± 표본 SD | 2024 test_temporal, 평균 ± 표본 SD |", "|---|---:|---:|"]
    for label, key in (("Pooled NSE", "NSE"), ("RMSE (cm)", "RMSE_cm"), ("MAE (cm)", "MAE_cm"),
                       ("PICR90", "PICR_90"), ("MPIW (cm)", "MPIW_cm"),
                       ("가장 깊은 Q4 PICR90", "deepest_depth_quartile_PICR90"),
                       ("가장 깊은 Q4 MPIW (cm)", "deepest_depth_quartile_MPIW_cm"),
                       ("궤적별 NSE 중앙값", "traj_nse_median")):
        block = comparison[key]
        lines.append(f"| {label} | {display(block['2025_test_independent'])} | {display(block['2024_test_temporal'])} |")
    lines += ["", "2025의 Q4는 250개 표본·전체 시점의 노드별 평균 참수심으로 다시 구분했다. 경계 동률은 상위 구간에 포함한다.",
              "2023년에 보정해 저장한 q_t를 그대로 사용했다. 시간별 폭이 모든 노드에서 같으므로 Q4 MPIW와 전체 MPIW는 같다."]
    (OUTPUT / "independent2025_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:0; CPU is the explicit default")
    ap.add_argument("--only", choices=[f"s{s}" for s in SEEDS], help="evaluate one seed; aggregate available valid seed outputs")
    args = ap.parse_args()
    # aggregate_final has a historical CUDA_VISIBLE_DEVICES=-1 import side effect.
    # Restore the caller's environment before importing torch or model modules.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    from aggregate_final_20261211 import describe, scalars, clean, finite
    if visible is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible
    import numpy as np
    import torch
    from eval_aligned_ensemble_20261211 import main as aligned_main, load_members, predict
    from pertraj_eval_final_20261211 import main as pertraj_main
    from src.data.memmap_dataset import MemmapGraphDataset
    torch.set_num_threads(4)
    device = torch.device(args.device)
    require(device.type != "cuda" or torch.cuda.is_available(), f"Requested device is unavailable: {args.device}")
    nm = validate_memmaps(np)
    shared_metrics, initialize, collect = original_adapters(aligned_main, pertraj_main)
    selected = [int(args.only[1:])] if args.only else list(SEEDS)
    for seed in selected:
        evaluate_seed(seed, device, nm, np, torch, shared_metrics, initialize, collect, load_members, predict,
                      MemmapGraphDataset, clean)
    write_summary(describe, scalars, clean, finite)


if __name__ == "__main__":
    main()
