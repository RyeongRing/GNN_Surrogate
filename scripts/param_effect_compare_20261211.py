"""Parameter-effect analysis (CPU only): parameter-effect metrics across pilot models and training length.

For each model (1 member) predicts orig_train6, new_train6, val_modelsel, new_val2022 and
measures whether the model reproduces the SWMM teacher's set-to-set variation:
per event, deviations from the across-set mean of node mean depth and node peak depth,
teacher vs model between-set sd, correlation of deviations, skill = 1 - SSE/SS.
Node masks: 'all' (teacher between-set sd > 2 mm), 'wet_all' (+ truth peak >= 5 cm in every
set of the event), 'wet_any' (+ truth peak >= 5 cm in at least one set).

Partially trained checkpoints are copied to a temp dir before loading (they are being overwritten).
Output: the private parameter-effect comparison JSON
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only: GPU is busy with training

import importlib.util
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch

NEW_MM = PROJECT / "results/memmap_newparams_20261211"
ORIG_MM = PROJECT / "results/memmap_gauge401fix_20261211"
OUT = PROJECT / "results/newparams_eval_20261211"
SPLITS = [("orig_train6", NEW_MM), ("new_train6", NEW_MM), ("val_modelsel", ORIG_MM), ("new_val2022", NEW_MM)]
P2 = PROJECT / "results/trajectory_eval_20261211/pilot2"
MODELS = [  # name, source (dir with member_00.pt, or a single checkpoint file to copy)
    ("pilot2_main_gated_s42", P2 / "main_gated_s42"),
    ("pilot2_main_legacy_s100", P2 / "main_legacy_s100"),
    ("pilot2_main_bilinear_s42", P2 / "main_bilinear_s42"),
    ("pilot2_main_bilinear_s100", P2 / "main_bilinear_s100"),
    ("retrain_partial_main_legacy_s42_m00", PROJECT / "results/checkpoints_aligned_20261211/main_legacy_s42/member_00.pt"),
    ("retrain_partial_main_legacy_s42_m01", PROJECT / "results/checkpoints_aligned_20261211/main_legacy_s42/member_01.pt"),
]


def _ev():
    spec = importlib.util.spec_from_file_location("eval_aligned", PROJECT / "scripts/eval_aligned_ensemble_20261211.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def predict_stats(ev, ms, ds):
    S = len(ds); acc = None; sums = np.zeros(4)
    for i, (p, y, _) in enumerate(ev.predict(ms, ds, torch.device("cpu"))):
        if acc is None:
            acc = {k: np.zeros((S, y.shape[0]), np.float32) for k in ("yb", "pb", "mt", "mp")}
        acc["yb"][i] = y.mean(1); acc["pb"][i] = p.mean(1); acc["mt"][i] = y.max(1); acc["mp"][i] = p.max(1)
        sums += [y.size, y.sum(), (y ** 2).sum(), ((p - y) ** 2).sum()]
    n, sy, sy2, sse = sums
    return acc, float(1 - sse / (sy2 - sy * sy / n))


def effect(acc, ev_arr) -> dict:
    out = {}
    for mask_name in ("all", "wet_all", "wet_any"):
        for name, a_k, b_k in (("node_mean", "yb", "pb"), ("node_peak", "mt", "mp")):
            rows = []
            for e in np.unique(ev_arr):
                m = ev_arr == e
                a = acc[a_k][m].astype(np.float64); b = acc[b_k][m].astype(np.float64)
                dy = a - a.mean(0); dp = b - b.mean(0)
                act = dy.std(0) > 0.002
                mt = acc["mt"][m]
                if mask_name == "wet_all":
                    act &= (mt >= 0.05).all(0)
                elif mask_name == "wet_any":
                    act &= (mt >= 0.05).any(0)
                if act.sum() < 2:
                    continue
                u, v = dy[:, act].ravel(), dp[:, act].ravel()
                rows.append({"event": str(e), "teacher_sd_cm": float(dy.std(0)[act].mean() * 100),
                             "model_sd_cm": float(dp.std(0)[act].mean() * 100),
                             "corr": float(np.corrcoef(u, v)[0, 1]),
                             "skill": float(1 - ((v - u) ** 2).sum() / (u ** 2).sum()),
                             "n_nodes": int(act.sum())})
            out[f"{mask_name}/{name}"] = {**{k: float(np.mean([r[k] for r in rows])) for k in
                                             ("teacher_sd_cm", "model_sd_cm", "corr", "skill")},
                                          "n_nodes_mean": float(np.mean([r["n_nodes"] for r in rows])),
                                          "per_event": rows}
    return out


def main() -> None:
    torch.set_num_threads(4)
    ev = _ev()
    from src.data.memmap_dataset import MemmapGraphDataset
    dsets = {s: MemmapGraphDataset(s, root=r) for s, r in SPLITS}
    res = {"device": "cpu", "threads": 4, "definition": __doc__, "models": {}}
    tmp_root = Path(tempfile.mkdtemp(prefix="pe_"))
    t0 = time.time()
    for name, src in MODELS:
        if src.is_file():
            d = tmp_root / name; d.mkdir()
            shutil.copy2(src, d / "member_00.pt")
            src_note = {"copied_from": str(src.relative_to(PROJECT)), "src_mtime": time.ctime(src.stat().st_mtime)}
        else:
            d = src; src_note = {"dir": str(src.relative_to(PROJECT))}
        ck = torch.load(d / "member_00.pt", map_location="cpu", weights_only=False)
        ms = ev.load_members(d, torch.device("cpu"))
        rec = {**src_note, "arm": ck["arm"], "decoder": ck["decoder"], "seed": ck["seed"], "member": ck["member"],
               "best_epoch": ck["epoch"], "val_mse": ck["val_loss"], "splits": {}}
        for s, _ in SPLITS:
            ds = dsets[s]
            acc, nse = predict_stats(ev, ms, ds)
            ev_arr = np.array([k[0] for k in ds.keys])
            rec["splits"][s] = {"pooled_nse": nse, "param_effect": effect(acc, ev_arr)}
            pe = rec["splits"][s]["param_effect"]
            print(f"{time.time() - t0:6.0f}s {name} ep{ck['epoch']} {s}: NSE {nse:.4f} | corr mean all "
                  f"{pe['all/node_mean']['corr']:.3f} wet {pe['wet_all/node_mean']['corr']:.3f} | skill mean all "
                  f"{pe['all/node_mean']['skill']:.3f} wet {pe['wet_all/node_mean']['skill']:.3f} | peak corr wet "
                  f"{pe['wet_all/node_peak']['corr']:.3f}", flush=True)
        res["models"][name] = rec
        (OUT / "param_effect_comparison.json").write_text(json.dumps(res, indent=1))
    shutil.rmtree(tmp_root, ignore_errors=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
