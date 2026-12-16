"""Validate final input files without running SWMM, training or inference."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

from src.data.ensemble_io import list_completed
from src.data.protocol import validate_catalog, validate_completed_runs


def validate_current_checkpoint(directory):
    """Inspect five trusted checkpoints and their completion records; never build a model."""
    import math
    import torch

    directory = Path(directory)
    files = [directory / f"member_{i:02d}.pt" for i in range(5)]
    if set(directory.glob("member_*.pt")) != set(files):
        raise ValueError("Current ensembles require exactly five member checkpoints")
    states = [torch.load(path, map_location="cpu", weights_only=False) for path in files]
    first = states[0]
    for i, ck in enumerate(states):
        for key in ("arm", "decoder", "seed", "base_cfg"):
            if ck[key] != first[key]:
                raise ValueError(f"Inconsistent checkpoint {key}: member {i}")
        if ck.get("amp", False) != first.get("amp", False):
            raise ValueError("Inconsistent checkpoint precision")
        if ck["member"] != i or ck["member_seed"] != 100 * ck["seed"] + i:
            raise ValueError(f"Invalid member identity: member {i}")
        done = json.loads((directory / f"DONE_{i:02d}").read_text(encoding="utf-8"))
        history = json.loads((directory / f"history_{i:02d}.json").read_text(encoding="utf-8"))
        if (not math.isfinite(ck["val_loss"]) or not math.isclose(done["best_val"], ck["val_loss"], rel_tol=1e-6)
                or not 1 <= ck["epoch"] <= done["epochs"] or len(history) != done["epochs"]):
            raise ValueError(f"Invalid completion metadata: member {i}")
        if ([row["epoch"] for row in history] != list(range(1, len(history) + 1))
                or not math.isclose(history[ck["epoch"] - 1]["val"], ck["val_loss"], rel_tol=1e-6)
                or not math.isclose(min(row["val"] for row in history), ck["val_loss"], rel_tol=1e-6)):
            raise ValueError(f"Checkpoint/history mismatch: member {i}")
    return {key: first[key] for key in ("arm", "decoder", "seed", "base_cfg")}


def validate_current_memmap(directory, catalog, n_sets, config_path):
    """Check completion, array dimensions and exact catalog/set/split membership."""
    import numpy as np

    directory = Path(directory)
    if not (directory / "DONE").is_file():
        raise FileNotFoundError(directory / "DONE")
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    recorded_config = Path(meta["config"])
    if not recorded_config.is_absolute():
        recorded_config = ROOT / recorded_config
    if recorded_config.resolve() != Path(config_path).resolve():
        raise ValueError("Memmap/config path mismatch")
    expected = {(event["event_id"], sid) for event in catalog for sid in range(n_sets)}
    index = [tuple(key) for key in meta["index"]]
    if len(index) != len(expected) or set(index) != expected or meta["S"] != len(index):
        raise ValueError("Memmap index differs from locked catalog/set library")
    assigned = []
    for split in ("train", "val_modelsel", "val_conformal", "test_temporal"):
        indices = meta["splits"][split]
        if any(not isinstance(i, int) or not 0 <= i < len(index) for i in indices):
            raise ValueError(f"Invalid memmap indices: {split}")
        labels = {"calib", "train_noobs"} if split == "train" else {split}
        wanted = {(e["event_id"], sid) for e in catalog if e["split"] in labels for sid in range(n_sets)}
        if {index[i] for i in indices} != wanted:
            raise ValueError(f"Memmap split differs from locked catalog: {split}")
        assigned.extend(indices)
    if sorted(assigned) != list(range(len(index))):
        raise ValueError("Memmap splits overlap or omit samples")
    arrays = {name: np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
              for name in ("y", "x", "rain_aligned", "rain72", "dt", "edge_index", "edge_attr")}
    S, N, T, F = (meta[k] for k in ("S", "N", "T", "F"))
    shapes = {"y": (S, N, T), "x": (S, N, F), "rain_aligned": (S, T, 8),
              "rain72": (S, 72), "dt": (S,)}
    if any(arrays[k].shape != shape for k, shape in shapes.items()):
        raise ValueError("Memmap sample array shape mismatch")
    edges = arrays["edge_index"]
    if (edges.ndim != 2 or edges.shape[0] != 2 or not np.issubdtype(edges.dtype, np.integer)
            or arrays["edge_attr"].shape != (edges.shape[1], 4)
            or (edges.size and (edges.min() < 0 or edges.max() >= N))):
        raise ValueError("Memmap graph array mismatch")
    if not np.all(np.isfinite(arrays["dt"]) & (arrays["dt"] > 0)):
        raise ValueError("Memmap timesteps must be finite and positive")
    # The builder records a config path and sample index, but no content hashes.
    # This validates structural lineage, not the identity of historical input bytes.
    return {"samples": S, "lineage": "catalog/set/split membership and recorded config path"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config_gauge401_fix_v1.yaml")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--current", action="store_true", help="also validate current memmap and five-member DONE/history metadata")
    parser.add_argument("--memmap", type=Path, default=ROOT / "results/memmap_gauge401fix_20261211")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data = config["data"]

    def resolve(path):
        path = Path(path)
        return path if path.is_absolute() else ROOT / path

    for key in ("inp_path", "catalog_path", "ensemble_dir", "rain_dir"):
        path = resolve(data[key])
        if not path.exists():
            raise FileNotFoundError(f"Missing {key}: {path}. See docs/DATA_PROTOCOL.md")
    catalog = json.loads(resolve(data["catalog_path"]).read_text(encoding="utf-8"))
    counts = validate_catalog(catalog, data.get("expected_split_counts"))
    archive = resolve(data["ensemble_dir"])
    manifest = json.loads((archive / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("report_lead_steps") != data["report_lead_steps"]:
        raise ValueError("Archive/config report_lead_steps mismatch")
    if manifest.get("event_specific_lag_optimisation") is not False:
        raise ValueError("Archive must explicitly disable event-specific lag optimization")
    completed = list_completed(archive)
    index = [(e["event_id"], sid) for e in catalog
             for sid in completed.get(e["event_id"], []) if sid < data["n_sets"]]
    validate_completed_runs(index, catalog, data["n_sets"])
    rainfall_manifest = resolve(data["rain_dir"]) / "rainfall_transform_manifest.json"
    rain = json.loads(rainfall_manifest.read_text(encoding="utf-8"))
    if rain.get("timestamp_shift_minutes") != -60:
        raise ValueError("Expected a once-shifted (-60 min) rainfall mirror")
    if config["experiment"]["batch_size"] != 1:
        raise ValueError("The final protocol requires batch_size=1")
    current = None
    if args.current:
        current = validate_current_memmap(resolve(args.memmap), catalog, data["n_sets"], args.config)
        if args.checkpoint:
            current["checkpoint"] = validate_current_checkpoint(resolve(args.checkpoint))
    elif args.checkpoint:
        for member in range(config["experiment"]["ensemble_size"]):
            path = resolve(args.checkpoint) / f"member_{member:02d}.pt"
            if not path.is_file():
                raise FileNotFoundError(path)
    print(json.dumps({"event_counts": counts, "completed_runs": len(index),
                      "current": current,
                      "scope": "Seocho original catalog/archive/rainfall; optional current memmap/checkpoints only",
                      "status": "file-level preflight passed; no inference performed"}, indent=2))


if __name__ == "__main__":
    main()
