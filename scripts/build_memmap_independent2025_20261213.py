"""Decode all 250 completed runs with the original adapter and feature pipeline.

Run only after the independent SWMM writer has finished:
    python scripts/build_memmap_independent2025_20261213.py
No SWMM, fitting, or model inference is performed. Existing outputs are refused.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
ORIG = PROJECT / "results/memmap_gauge401fix_20261211"
ENSEMBLE = PROJECT / "results/swmm_independent2025_20261213"
REFERENCE = PROJECT / "results/swmm_timecorrected_v2_gauge401_fix"
RAIN = PROJECT / "data/rainfall_timecorrected_v2_plus2025"
CATALOG = PROJECT / "data/event_catalog_independent2025.json"
OUT = PROJECT / "results/memmap_independent2025_20261213"
SPLIT = "test_independent2025"
EVENTS = [f"E{i}" for i in range(201, 206)]
PARAM_KEYS = ["n_conduit", "n_imperv", "dstore_imperv", "dstore_perv", "inf_max", "inf_min", "inf_decay"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def preflight():
    """Read only archives and parameters; no decoding or output before all gates."""
    require((ORIG / "DONE").is_file(), "Original memmap is incomplete")
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    require([e["event_id"] for e in catalog] == EVENTS, "Unexpected event catalog/order")
    require(all(e["split"] == SPLIT for e in catalog), "Unexpected catalog split")
    manifest = json.loads((ENSEMBLE / "run_manifest.json").read_text(encoding="utf-8"))
    reference = json.loads((REFERENCE / "run_manifest.json").read_text(encoding="utf-8"))
    for key in ("inp_sha256", "rainfall_timestamp_shift_minutes", "report_lead_steps",
                "report_interval_minutes", "event_specific_lag_optimisation", "n_sets", "seed"):
        require(manifest.get(key) == reference[key], f"Teacher protocol mismatch: {key}")
    require(manifest.get("catalog_sha256", "").lower() == sha256(CATALOG), "SWMM catalog hash mismatch")
    from src.data.ensemble_io import list_completed
    expected = {(event, sid) for event in EVENTS for sid in range(50)}
    actual = {(event, sid) for event, sets in list_completed(ENSEMBLE).items() for sid in sets}
    require(actual == expected, f"Expected exactly 250 runs; missing={sorted(expected-actual)}, extra={sorted(actual-expected)}")
    original_params = []
    for sid in range(50):
        with np.load(REFERENCE / "E024" / f"{sid:03d}.npz", allow_pickle=False) as z:
            params = z["param_set"].astype(np.float64)
        require(params.shape == (7,) and np.isfinite(params).all(), f"Invalid reference parameters: {sid}")
        original_params.append(params)
    snapshots = {}
    for event, sid in sorted(expected):
        path = ENSEMBLE / event / f"{sid:03d}.npz"
        stat = path.stat()
        with np.load(path, allow_pickle=False) as z:
            params = z["param_set"].astype(np.float64)
            meta = json.loads(str(z["meta"][0]))
            require(params.shape == (7,) and np.isfinite(params).all(), f"Invalid parameters: {path}")
            require(np.allclose(params, original_params[sid], atol=1e-9, rtol=0), f"Parameter gate failed: {path}")
            require((meta["event_id"], int(meta["set_id"])) == (event, sid), f"Archive identity mismatch: {path}")
            require(z["node_depth"].shape[1] > 6 and z["link_flow"].shape[1] > 6, f"Incomplete output: {path}")
        snapshots[path] = (stat.st_size, stat.st_mtime_ns)
    # The new mirror must retain every original file, including its manifest.
    original_rain = PROJECT / "data/rainfall_timecorrected_v2"
    for path in original_rain.rglob("*"):
        if path.is_file():
            require(sha256(path) == sha256(RAIN / path.relative_to(original_rain)), f"Rain copy mismatch: {path}")
    require((RAIN / "AWS_401_2025_summer.csv").is_file(), "Build corrected 2025 rainfall first")
    return catalog, manifest, np.array(original_params), snapshots


def dataset(catalog):
    import yaml
    import src.data.swmm_dataset as legacy
    from src.data.swmm_dataset_timecorrected import TimeCorrectedSWMMGraphDataset
    legacy.SWMMGraphDataset = TimeCorrectedSWMMGraphDataset
    from src.models.aligned_rain import install_aligned_dataset
    install_aligned_dataset(legacy)
    from src.data.rainfall import load_hourly_rainfall
    cfg = yaml.safe_load((PROJECT / "configs/config_gauge401_fix_v1.yaml").read_text(encoding="utf-8"))
    d, e = cfg["data"], cfg["experiment"]
    require(d["rainfall_timestamp_shift_minutes"] == 0 and d["n_sets"] == 50, "Config protocol changed")
    reference = json.loads((REFERENCE / "run_manifest.json").read_text(encoding="utf-8"))
    require(sha256(PROJECT / d["inp_path"]) == reference["inp_sha256"].lower(), "Configured INP hash mismatch")
    rain = load_hourly_rainfall(RAIN, timestamp_shift_minutes=0)
    ds = legacy.SWMMGraphDataset(inp_path=str(PROJECT / d["inp_path"]), ensemble_dir=str(ENSEMBLE),
                                  catalog=catalog, rain_series=rain, T_out=e["T_out"],
                                  T_rain=e["T_rain"], n_sets=d["n_sets"])
    require(ds._timecorrected_report_lead_steps == 6, "TimeCorrected adapter must trim six steps")
    return ds


def main() -> None:
    t0 = time.monotonic()
    os.environ["PAPER002_TIMECORRECTED_DATASET"] = "1"
    catalog, manifest, params, snapshots = preflight()
    require(not OUT.exists(), f"Refusing to overwrite existing output: {OUT}")
    import torch
    torch.set_num_threads(1)
    ds = dataset(catalog)
    om = json.loads((ORIG / "meta.json").read_text(encoding="utf-8"))
    rows = [(event, sid) for event in EVENTS for sid in range(50)]
    require(ds._index == rows, "Dataset index differs from the locked 250 runs")
    ox = np.load(ORIG / "x.npy", mmap_mode="r")
    ora = np.load(ORIG / "rain_aligned.npy", mmap_mode="r")
    orn = np.load(ORIG / "rain72.npy", mmap_mode="r")
    oi = {tuple(key): i for i, key in enumerate(om["index"])}
    # Original memmaps contain raw physical values, not fitted z-scores.
    # Parameters are normalized only inside the frozen AlignedRainGNN.forward.
    from src.models.aligned_rain import AlignedRainGNN
    expected_lo = (0.007, 0.006, 1.0, 2.0, 30.0, 0.03, 0.10)
    expected_hi = (0.015, 0.024, 4.5, 8.0, 250.0, 1.0, 0.45)
    require(tuple(AlignedRainGNN.PARAM_LO) == expected_lo and tuple(AlignedRainGNN.PARAM_HI) == expected_hi,
            "Frozen parameter normalization constants changed")
    for sid in range(50):
        np.testing.assert_array_equal(ox[oi[("E024", sid)], :, 7:],
                                      np.broadcast_to(params[sid].astype(np.float32), (om["N"], 7)))
    d0 = ds.get(0)
    N, T, F = om["N"], om["T"], om["F"]
    require(tuple(d0.y.shape) == (N, T) and tuple(d0.x.shape) == (N, F), "Original memmap dimensions changed")
    for name in ("edge_index", "edge_attr"):
        np.testing.assert_array_equal(getattr(d0, name).numpy(), np.load(ORIG / f"{name}.npy"))
    OUT.mkdir(parents=True)
    shapes = {"y": (250, N, T), "x": (250, N, F), "rain_aligned": (250,) + ora.shape[1:],
              "rain72": (250,) + orn.shape[1:], "dt": (250,)}
    arrays = {k: np.lib.format.open_memmap(OUT / f"{k}.npy", mode="w+", dtype=np.float32, shape=shape)
              for k, shape in shapes.items()}
    for name in ("edge_index", "edge_attr"):
        np.save(OUT / f"{name}.npy", np.load(ORIG / f"{name}.npy"))
    for i, (event, sid) in enumerate(rows):
        d = ds.get(i)
        values = {"y": d.y.numpy(), "x": d.x.numpy(), "rain_aligned": d.rain_aligned.numpy(),
                  "rain72": d.rain.numpy()[:, 0], "dt": float(d.dt_seconds.reshape(-1)[0])}
        for name, value in values.items():
            require(np.isfinite(value).all(), f"Nonfinite {name}: {event}/{sid}")
            arrays[name][i] = value
        require(values["dt"] > 0, f"Invalid timestep: {event}/{sid}")
        np.testing.assert_array_equal(values["x"][:, :4], ox[0, :, :4])
        np.testing.assert_array_equal(values["x"][:, 7:],
                                      np.broadcast_to(params[sid].astype(np.float32), (N, 7)))
        ds._cache.pop(i, None)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/250 samples; {time.monotonic() - t0:.1f}s", flush=True)
    for array in arrays.values():
        array.flush()
    for path, before in snapshots.items():
        stat = path.stat()
        require((stat.st_size, stat.st_mtime_ns) == before, f"SWMM archive changed during build: {path}")
    meta = {"S": 250, "N": N, "T": T, "F": F, "index": rows, "splits": {SPLIT: list(range(250))},
            "config": "configs/config_gauge401_fix_v1.yaml", "ensemble_dir": str(ENSEMBLE),
            "rain_dir": str(RAIN), "catalog": str(CATALOG), "orig_memmap": str(ORIG),
            "param_keys": PARAM_KEYS, "gates": {"all_250_runs": True, "parameters_atol_1e_9_rtol_0": True,
            "original_raw_parameter_encoding": True, "original_graph_equal": True, "no_scaler_fit": True},
            "normalization": {"memmap": "raw x, rain72, and metre y; no fitted scaler",
            "parameters": "frozen AlignedRainGNN.forward PARAM_LO/PARAM_HI, enabled by checkpoint base_cfg.param_norm",
            "PARAM_LO": expected_lo, "PARAM_HI": expected_hi,
            "rain_aligned": "original aligned_rain_features constants: /10, /100, log(dt/600)",
            "source": "original build_memmap_20261211.py and src/models/aligned_rain.py"},
            "input_sha256": {str(path.relative_to(PROJECT)): sha256(path) for path in
                             (CATALOG, ENSEMBLE / "run_manifest.json", ORIG / "meta.json",
                              PROJECT / "configs/config_gauge401_fix_v1.yaml", RAIN / "AWS_401_2025_summer.csv")},
            "note": "Identical dataset path and raw array encoding to the original memmap; no fitting on 2025."}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (OUT / "DONE").write_text(f"250 samples in {time.monotonic() - t0:.1f}s", encoding="utf-8")


if __name__ == "__main__":
    main()
