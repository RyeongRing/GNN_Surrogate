"""Opt-in timing only; importing this module performs no inference or SWMM runs.

Run from any directory with the project's torch/torch-geometric environment:
  python scripts/runtime_benchmark_20261213.py --device cuda
  python scripts/runtime_benchmark_20261213.py --device cpu --output results/runtime_benchmark_20261213_cpu.json
  python scripts/runtime_benchmark_20261213.py --device cuda --time-swmm 10 --swmm-exe C:/SWMM/swmm5.exe

The timed operation is exactly five sequential member forwards plus stack/mean,
as in eval_aligned_ensemble_20261211.predict, with batch_size=1 and float32.
Inputs are resident on the selected device. Loading, collation, transfers,
warm-ups, conformal calibration and accuracy metrics are outside the timer.
All 250 test_temporal samples are timed; n in the aggregate is sample count,
not the number of repeats. No training or skill evaluation is implemented.

SWMM metadata from the matching teacher archives is preferred. Zero elapsed_s
means missing, not instantaneous. Other parameter ensembles are never matched
by set number alone. --time-swmm N is OFF by default; when explicitly enabled,
it times N missing samples, spread across events, in separate hidden processes.
SWMM wall time includes process startup and native report/output writing, with
the original two-day initialization and six-hour tail; input construction and
Python extraction/compression are excluded. This window differs from the GNN's
trimmed/resampled target and is recorded in JSON. Speedup is median of matched
per-sample ratios, not ratio of unrelated medians.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = PROJECT / "results/checkpoints_aligned_20261211/main_gated_pnorm_s42"
TEACHER = PROJECT / "results/swmm_timecorrected_v2_gauge401_fix"


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def summary(values):
    import numpy as np
    if not values:
        return {"median": None, "q25": None, "q75": None, "iqr": None, "n": 0}
    q25, median, q75 = map(float, np.percentile(values, [25, 50, 75]))
    return {"median": median, "q25": q25, "q75": q75, "iqr": q75 - q25, "n": len(values)}


def archived_swmm(keys):
    """Read only metadata of the exact teacher NPZs; never load object arrays."""
    import numpy as np
    rows, audit = {}, {"positive": 0, "zero_or_absent": 0, "missing_archive": 0}
    for ev, sid in keys:
        path = TEACHER / ev / f"{sid:03d}.npz"
        if not path.exists():
            audit["missing_archive"] += 1
            continue
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"][0]))
        if (meta["event_id"], int(meta["set_id"])) != (ev, sid):
            raise ValueError(f"Archive identity mismatch: {path}")
        seconds = meta.get("elapsed_s")
        if isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds > 0:
            rows[(ev, sid)] = {"seconds": float(seconds), "source": str(path),
                               "method": "archived elapsed_s", "hardware": "not recorded",
                               "scope": "archive producer; see src/data/swmm_ensemble.py"}
            audit["positive"] += 1
        else:
            audit["zero_or_absent"] += 1
    return rows, audit


def time_swmm(keys, count, exe, rain_dir, timeout):
    """Build exact teacher scenarios without invoking runner/train/eval entrypoints."""
    import numpy as np
    import pandas as pd
    from src.data.swmm_ensemble import build_event_inp, latin_hypercube_sample, PARAM_RANGES
    from src.data.rainfall import load_hourly_rainfall

    manifest = json.loads((TEACHER / "run_manifest.json").read_text(encoding="utf-8"))
    inp = PROJECT / "inp_versions/seocho_imperv_landcover_strict.inp"
    if sha256(inp).lower() != manifest["inp_sha256"].lower():
        raise ValueError("Teacher INP hash differs from the archived run manifest")
    catalog_path = PROJECT / "data/event_catalog.json"
    # Catalog may have grown since the archive; require exact dates below and
    # record its present hash instead of silently assuming identical bytes.
    catalog = {e["event_id"]: e for e in json.loads(catalog_path.read_text(encoding="utf-8"))}
    if rain_dir is None:
        rain_dir = Path(manifest["rain_dir"])
        if not rain_dir.exists():
            rain_dir = PROJECT.parent / "paper_002/data/rainfall"
    if not rain_dir.exists():
        raise FileNotFoundError("Original hourly rain directory missing; supply --rain-dir (raw KMA timestamps)")
    rain = load_hourly_rainfall(rain_dir, timestamp_shift_minutes=int(manifest["rainfall_timestamp_shift_minutes"]))
    params = latin_hypercube_sample(PARAM_RANGES, int(manifest["n_sets"]), int(manifest["seed"]))
    # Round-robin events prevents a small N from selecting only the first event.
    groups = {ev: sorted([k for k in keys if k[0] == ev], key=lambda k: k[1]) for ev in sorted({k[0] for k in keys})}
    selected = [g[i] for i in range(max(map(len, groups.values()), default=0)) for g in groups.values() if i < len(g)][:count]
    exe = shutil.which(str(exe)) or str(Path(exe).resolve())
    if not Path(exe).is_file():
        raise FileNotFoundError(exe)
    rows = {}
    # Windows SWMM requires ASCII paths. TemporaryDirectory cleans only its own
    # unique directory, never the archived teacher inputs or outputs.
    with tempfile.TemporaryDirectory(prefix="swmm_runtime_") as tmp:
        if not str(tmp).isascii():
            raise ValueError("Set TEMP and TMP to an ASCII directory for SWMM")
        for ev, sid in selected:
            event = dict(catalog[ev])
            if pd.Timestamp(event["start"]) != pd.Timestamp(manifest["locked_evaluation_start_by_event"][ev]):
                raise ValueError(f"Changed event start: {ev}")
            ps = dict(params[sid])
            with np.load(TEACHER / ev / f"{sid:03d}.npz", allow_pickle=False) as z:
                saved = z["param_set"]
                periods = int(json.loads(str(z["meta"][0]))["timesteps"])
            if not np.array_equal(np.asarray(list(ps.values()), dtype=np.float32), saved):
                raise ValueError(f"Parameter values differ from teacher archive: {ev}/{sid}")
            ps.update(set_id=sid, regime_id="B")
            event["start"] = str(pd.Timestamp(event["start"]) - pd.Timedelta(hours=manifest["report_lead_hours"]))
            start = pd.Timestamp(event["start"])
            end = pd.Timestamp(event["end"]) + pd.Timedelta(hours=6)
            expected_periods = int((end - start).total_seconds() / (60 * manifest["report_interval_minutes"])) + 1
            if periods != expected_periods:
                raise ValueError(f"Event duration differs from teacher: {ev}, {periods} != {expected_periods}")
            if rain.index.min() > start - pd.Timedelta(days=2) or rain.index.max() < end:
                raise ValueError(f"Rainfall does not cover teacher window: {ev}")
            run_inp = Path(tmp) / f"{ev}_{sid:03d}.inp"
            build_event_inp(inp, ps, event, rain, run_inp)
            rpt, out = run_inp.with_suffix(".rpt"), run_inp.with_suffix(".out")
            began = time.perf_counter()
            completed = subprocess.run([exe, str(run_inp), str(rpt), str(out)], cwd=tmp,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                       timeout=timeout, check=False)
            elapsed = time.perf_counter() - began
            report = rpt.read_text(errors="replace") if rpt.exists() else ""
            if completed.returncode != 0 or not out.exists() or "ERROR " in report or "Analysis ended" not in report:
                raise RuntimeError(f"SWMM failed: {ev}/{sid}, rc={completed.returncode}: {report[-1500:]}")
            rows[(ev, sid)] = {"seconds": elapsed, "source": "explicit --time-swmm",
                               "method": "subprocess perf_counter", "exe": exe,
                               "input_sha256": sha256(run_inp), "parameters": ps,
                               "simulation_start": str(start - pd.Timedelta(days=2)),
                               "report_start": str(start), "simulation_end": str(end),
                               "rain_dir": str(rain_dir), "rain_station": 401,
                               "rainfall_timestamp_shift_minutes": manifest["rainfall_timestamp_shift_minutes"],
                               "teacher_inp_sha256": sha256(inp), "catalog_sha256": sha256(catalog_path)}
            print(f"SWMM {ev}/{sid:03d}: {elapsed:.3f} s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=3, help="excluded ensemble forwards per sample")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--output", type=Path, default=PROJECT / "results/runtime_benchmark_20261213.json")
    ap.add_argument("--time-swmm", type=int, default=0, metavar="N", help="explicitly time N missing matched samples; default OFF")
    ap.add_argument("--swmm-exe", type=Path, default=Path("swmm5"))
    ap.add_argument("--rain-dir", type=Path, help="original raw hourly KMA CSV directory; fixed -60 min shift is applied")
    ap.add_argument("--swmm-timeout", type=float, default=3600)
    args = ap.parse_args()
    if min(args.repeats, args.warmup, args.threads) < 1 or args.time_swmm < 0 or args.swmm_timeout <= 0:
        ap.error("repeats, warmup, threads, timeout must be positive; time-swmm must be nonnegative")

    sys.path.insert(0, str(PROJECT))
    sys.path.insert(0, str(PROJECT / "scripts"))
    import numpy as np
    import torch
    from torch_geometric.loader import DataLoader
    from src.data.memmap_dataset import MemmapGraphDataset
    from eval_aligned_ensemble_20261211 import load_members

    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu explicitly")
    files = sorted(DEFAULT_CKPT.glob("member_*.pt"))
    if len(files) != 5 or any(not (DEFAULT_CKPT / f"DONE_{i:02d}").exists() for i in range(5)):
        raise RuntimeError("Need exactly five completed members")
    meta = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    if sorted(m["member"] for m in meta) != list(range(5)) or any(m["seed"] != 42 or m["arm"] != "main" or m["decoder"] != "gated" or not m["base_cfg"].get("param_norm", False) or m["member_seed"] != 4200 + m["member"] for m in meta):
        raise RuntimeError("Unexpected checkpoint identity")
    if len({json.dumps(m["base_cfg"], sort_keys=True) for m in meta}) != 1 or not all(math.isfinite(m["val_loss"]) for m in meta):
        raise RuntimeError("Inconsistent member architecture")
    models = load_members(DEFAULT_CKPT, dev)
    ds = MemmapGraphDataset("test_temporal")
    keys = [(str(ev), int(sid)) for ev, sid in ds.keys]
    catalog = {e["event_id"]: e for e in json.loads((PROJECT / "data/event_catalog.json").read_text(encoding="utf-8"))}
    expected_keys = {(ev, sid) for ev in ("E024", "E025", "E028", "E029", "E030") for sid in range(50)}
    if len(keys) != 250 or set(keys) != expected_keys or any(not catalog[ev]["start"].startswith("2024-") for ev, _ in keys):
        raise RuntimeError("Expected the 250 unique 2024 test_temporal event/parameter samples")
    swmm, audit = archived_swmm(keys)
    hardware = {"platform": platform.platform(), "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER"),
                "logical_cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(),
                "python": platform.python_version(), "torch": torch.__version__, "device": str(dev),
                "cuda_build": torch.version.cuda, "gpu": None,
                "float32_matmul_precision": torch.get_float32_matmul_precision()}
    if dev.type == "cuda":
        prop = torch.cuda.get_device_properties(dev)
        hardware["gpu"] = {"name": prop.name, "memory_bytes": prop.total_memory, "compute_capability": [prop.major, prop.minor]}

    def synchronize():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def forward(batch):
        return torch.stack([m(batch)["depth_pred"] for m in models]).mean(0)

    samples = []
    with torch.inference_mode():
        for (ev, sid), batch in zip(keys, DataLoader(ds, batch_size=1, shuffle=False)):
            batch = batch.to(dev)
            for _ in range(args.warmup):
                prediction = forward(batch)
                del prediction
            synchronize()
            durations = []
            for _ in range(args.repeats):
                synchronize()
                began = time.perf_counter()
                prediction = forward(batch)
                synchronize()
                durations.append(time.perf_counter() - began)
                del prediction
            samples.append({"event_id": ev, "set_id": sid, "inference_s": summary(durations), "repeat_s": durations,
                            "nodes": int(batch.num_nodes), "output_steps": int(batch.y.shape[-1])})
            del batch
    if args.time_swmm:
        swmm.update(time_swmm([k for k in keys if k not in swmm], args.time_swmm, args.swmm_exe, args.rain_dir, args.swmm_timeout))
    ratios, swmm_values = [], []
    for row in samples:
        record = swmm.get((row["event_id"], row["set_id"]))
        row["swmm"] = record
        row["speedup"] = record["seconds"] / row["inference_s"]["median"] if record else None
        if record:
            ratios.append(row["speedup"])
            swmm_values.append(record["seconds"])
    result = {"created_utc": datetime.now(timezone.utc).isoformat(), "checkpoint_dir": str(DEFAULT_CKPT),
              "checkpoints": [{"file": p.name, "sha256": sha256(p)} for p in files],
              "split": "test_temporal", "year": 2024, "n_members": 5, "precision": "float32; autocast disabled",
              "hardware": hardware, "warmup_per_sample": args.warmup, "repeats_per_sample": args.repeats,
              "timing_scope": "device-resident batch_size=1; five forwards plus stack/mean; excludes IO/collation/transfers",
              "inference_seconds": summary([r["inference_s"]["median"] for r in samples]),
              "swmm_seconds": summary(swmm_values), "speedup": summary(ratios),
              "median_speedup": summary(ratios)["median"], "swmm_archive_audit": audit,
              "swmm_timing_enabled": bool(args.time_swmm), "swmm_samples_requested": args.time_swmm,
              "swmm_scope": "native solver plus process startup/report/OUT writing; two-day initialization and six-hour tail; GNN uses trimmed/resampled target",
              "swmm_missing_reason": None if len(swmm) == len(keys) else "Matched positive timings unavailable for some samples; archive elapsed_s=0 is missing. Aggregate 900-run wall time and newparams set IDs are not used.",
              "samples": samples}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("inference_seconds", "swmm_seconds", "speedup")}, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
