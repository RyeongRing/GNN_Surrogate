"""Decode the SWMM ensemble once into shared memmap arrays (for parallel retraining).

Uses exactly the dataset path of the reference runs (time-corrected adapter +
config_gauge401_fix_v1.yaml) plus the aligned-rain features, so every array equals
what Data objects carried in training. Output: results/memmap_gauge401fix_20261211/

Run via the adapter:
  python scripts/run_timecorrected_entrypoint.py scripts/build_memmap_20261211.py -- --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np

OUT = PROJECT / "results/memmap_gauge401fix_20261211"


def _dataset():
    import yaml
    import src.data.swmm_dataset as legacy
    from src.data.swmm_dataset_timecorrected import TimeCorrectedSWMMGraphDataset
    legacy.SWMMGraphDataset = TimeCorrectedSWMMGraphDataset
    from src.models.aligned_rain import install_aligned_dataset
    install_aligned_dataset(legacy)
    cfg = yaml.safe_load(open(PROJECT / "configs/config_gauge401_fix_v1.yaml", encoding="utf-8"))
    from src.train import build_dataloaders
    tr, va, ca, te = build_dataloaders(cfg, "B")
    ds = tr.dataset.dataset
    splits = {"train": list(tr.dataset.indices), "val_modelsel": list(va.dataset.indices),
              "val_conformal": list(ca.dataset.indices), "test_temporal": list(te.dataset.indices)}
    return ds, splits


def worker(args):
    lo, hi, shapes = args
    os.environ["PAPER002_TIMECORRECTED_DATASET"] = "1"
    import torch
    torch.set_num_threads(1)
    ds, _ = _dataset()
    S = shapes["S"]
    y = np.lib.format.open_memmap(OUT / "y.npy", mode="r+")
    x = np.lib.format.open_memmap(OUT / "x.npy", mode="r+")
    ra = np.lib.format.open_memmap(OUT / "rain_aligned.npy", mode="r+")
    rn = np.lib.format.open_memmap(OUT / "rain72.npy", mode="r+")
    dt = np.lib.format.open_memmap(OUT / "dt.npy", mode="r+")
    for i in range(lo, hi):
        d = ds.get(i)
        y[i] = d.y.numpy(); x[i] = d.x.numpy()
        ra[i] = d.rain_aligned.numpy(); rn[i] = d.rain.numpy()[:, 0]
        dt[i] = float(d.dt_seconds.reshape(-1)[0])
        ds._cache.pop(i, None)
    y.flush(); x.flush(); ra.flush(); rn.flush(); dt.flush()
    return hi - lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ds, splits = _dataset()
    d0 = ds.get(0)
    S, N, T = len(ds), d0.y.shape[0], d0.y.shape[1]
    F = d0.x.shape[1]
    np.lib.format.open_memmap(OUT / "y.npy", mode="w+", dtype=np.float32, shape=(S, N, T))
    np.lib.format.open_memmap(OUT / "x.npy", mode="w+", dtype=np.float32, shape=(S, N, F))
    np.lib.format.open_memmap(OUT / "rain_aligned.npy", mode="w+", dtype=np.float32,
                              shape=(S,) + tuple(d0.rain_aligned.shape))
    np.lib.format.open_memmap(OUT / "rain72.npy", mode="w+", dtype=np.float32, shape=(S, d0.rain.shape[0]))
    np.lib.format.open_memmap(OUT / "dt.npy", mode="w+", dtype=np.float32, shape=(S,))
    np.save(OUT / "edge_index.npy", d0.edge_index.numpy())
    np.save(OUT / "edge_attr.npy", d0.edge_attr.numpy())
    meta = {"S": S, "N": N, "T": T, "F": F, "index": [list(map(lambda v: v if isinstance(v, str) else int(v), k)) for k in ds._index],
            "splits": splits, "config": "configs/config_gauge401_fix_v1.yaml",
            "note": "y in metres; x = node_static|regime|7 params; rain72 = legacy 72-h input; rain_aligned = output-grid features"}
    (OUT / "meta.json").write_text(json.dumps(meta))
    del ds
    import multiprocessing as mp
    chunks = np.array_split(np.arange(S), a.workers * 4)
    jobs = [(int(c[0]), int(c[-1]) + 1, {"S": S}) for c in chunks if len(c)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        done = 0
        for n in pool.imap_unordered(worker, jobs):
            done += n
            print(f"{done}/{S} samples, {time.time() - t0:.0f}s", flush=True)
    (OUT / "DONE").write_text(f"{S} samples in {time.time() - t0:.0f}s")
    print("done", flush=True)


if __name__ == "__main__":
    main()
