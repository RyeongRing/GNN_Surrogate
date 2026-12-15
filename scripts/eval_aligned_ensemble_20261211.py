"""Evaluate an aligned-rain ensemble directory (member_0*.pt) from the shared memmap.

Metrics follow src/evaluate.py (pooled NSE/RMSE/MAE; split-conformal per-timestep
quantile calibrated on val_conformal 2023, alpha=0.10) plus the per-trajectory set
(trajectory diagnostics). Output: <ckpt_dir>/eval.json

  python scripts/eval_aligned_ensemble_20261211.py results/checkpoints_aligned_20261211/main_bilinear_s42
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch


def load_members(d: Path, dev):
    from src.models.aligned_rain import AlignedRainGNN
    ms = []
    for f in sorted(d.glob("member_*.pt")):
        ck = torch.load(f, map_location=dev, weights_only=False)
        if ck["decoder"] == "legacy":
            from src.models.gnn_surrogate import PhysicsInformedGNN
            m = PhysicsInformedGNN(**{**ck["base_cfg"], "temporal_decoder": False, "scalar_rain_decoder": False}).to(dev)
        else:
            m = AlignedRainGNN(decoder_kind=ck["decoder"], **ck["base_cfg"]).to(dev)
        m.load_state_dict(ck["model_state"]); m.eval(); ms.append(m)
    return ms


def predict(ms, ds, dev):
    from torch_geometric.loader import DataLoader
    with torch.no_grad():
        for b in DataLoader(ds, batch_size=1):
            b = b.to(dev)
            p = torch.stack([m(b)["depth_pred"] for m in ms]).mean(0)
            yield p.double().cpu().numpy(), b.y.double().cpu().numpy(), float(b.dt_seconds.reshape(-1)[0])


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--expect", type=int, default=5, help="required number of finished members")
    ap.add_argument("--final", action="store_true", help="also evaluate 2024 (test_temporal); selection runs use 2022 only")
    a = ap.parse_args()
    d = Path(a.dir)
    cks = sorted(d.glob("member_*.pt"))
    if len(cks) != a.expect or any(not (d / f"DONE_{i:02d}").exists() for i in range(a.expect)):
        raise SystemExit(f"{d}: need {a.expect} finished members, found {len(cks)} ckpts")
    meta = [torch.load(f, map_location="cpu", weights_only=False) for f in cks]
    keyset = {(m["arm"], m["decoder"], m["seed"], json.dumps(m["base_cfg"], sort_keys=True, default=str), bool(m.get("amp", False))) for m in meta}
    if any(m["member_seed"] != m["seed"] * 100 + m["member"] for m in meta):
        raise SystemExit(f"{d}: member_seed mismatch")
    if len(keyset) != 1 or sorted(m["member"] for m in meta) != list(range(a.expect)) \
            or not all(np.isfinite(m["val_loss"]) for m in meta):
        raise SystemExit(f"{d}: inconsistent members {keyset}")
    torch.set_num_threads(4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from src.data.memmap_dataset import MemmapGraphDataset
    ms = load_members(d, dev)
    res = {"dir": str(d), "n_members": len(ms), "members": [{"member": m["member"], "best_epoch": m["epoch"], "val_mse": m["val_loss"]} for m in meta]}

    # conformal: per-timestep quantile of |resid| pooled over (graph, node), as ConformalPredictor
    cal = MemmapGraphDataset("val_conformal")
    res_cal = np.concatenate([np.abs(y - p) for p, y, _ in predict(ms, cal, dev)], axis=0)  # (S*N, T)
    n = res_cal.shape[0]
    q_t = np.quantile(res_cal, min(1.0, np.ceil(0.9 * (n + 1)) / n), axis=0)
    res["conformal_q_mean_cm"] = float(q_t.mean() * 100)
    res["conformal_q_t_cm"] = (q_t * 100).tolist()

    for split in (("val_modelsel", "test_temporal") if a.final else ("val_modelsel",)):
        ds = MemmapGraphDataset(split)
        S = len(ds); evs = [k[0] for k in ds.keys]
        acc = None; pooled = np.zeros(6); dts = np.zeros(S)
        for i, (p, y, dt) in enumerate(predict(ms, ds, dev)):
            if acc is None:
                N, T = y.shape
                acc = {k: np.zeros((S, N)) for k in ("sse", "sst", "yb", "pb", "mt", "mp", "tt", "tp", "cov")}
            e = p - y
            acc["sse"][i] = (e ** 2).sum(1); acc["sst"][i] = ((y - y.mean(1, keepdims=True)) ** 2).sum(1)
            acc["yb"][i] = y.mean(1); acc["pb"][i] = p.mean(1); acc["mt"][i] = y.max(1); acc["mp"][i] = p.max(1)
            acc["tt"][i] = y.argmax(1); acc["tp"][i] = p.argmax(1)
            acc["cov"][i] = (np.abs(e) <= q_t[None, :]).mean(1)
            dts[i] = dt
            pooled += [y.size, y.sum(), (y ** 2).sum(), (e ** 2).sum(), np.abs(e).sum(), 0]
        n_, sy, sy2, sse, sae, _ = pooled
        std = np.sqrt(acc["sst"] / T); ok = std >= 0.01
        nse_all = np.where(ok, 1 - acc["sse"] / np.where(ok, acc["sst"], 1.0), np.nan)
        wet = acc["mt"] >= 0.05; dry = acc["mt"] < 0.01
        dtmin = (acc["tp"] - acc["tt"]) * (dts[:, None] / 60.0)
        rel = (acc["mp"] - acc["mt"]) / np.maximum(acc["mt"], 1e-9)
        node_mean = acc["yb"].mean(0); edges = np.quantile(node_mean, [0, .25, .5, .75, 1])
        qbin = np.clip(np.searchsorted(edges[1:-1], node_mean, side="right"), 0, 3)
        qcov = {f"Q{k+1}": {"picr": float(acc["cov"][:, qbin == k].mean()), "n_nodes": int((qbin == k).sum())}
                for k in range(4)}
        ev_arr = np.array(evs)
        res[split] = {
            "NSE": float(1 - sse / (sy2 - sy * sy / n_)), "RMSE_cm": float(np.sqrt(sse / n_) * 100),
            "MAE_cm": float(sae / n_ * 100), "PICR_90": float(acc["cov"].mean()),
            "PICR_width_cm": float(2 * q_t.mean() * 100), "PICR_by_depth_quartile": qcov,
            "traj_nse_median": float(np.nanmedian(nse_all)),
            "traj_nse_p25": float(np.nanpercentile(nse_all, 25)), "traj_nse_p75": float(np.nanpercentile(nse_all, 75)),
            "traj_frac_nse_gt0": float((nse_all[ok] > 0).mean()), "traj_frac_computable": float(ok.mean()),
            "dynamics_only_nse": float(1 - (acc["sse"] - T * (acc["pb"] - acc["yb"]) ** 2).sum() / acc["sst"].sum()),
            "between_traj_share_sst": float((T * (acc["yb"] - acc["yb"].mean()) ** 2).sum()
                                            / ((T * (acc["yb"] - acc["yb"].mean()) ** 2).sum() + acc["sst"].sum())),
            "peak_rel_err_median": float(np.median(rel[wet])),
            "peak_abs_rel_err_median": float(np.median(np.abs(rel[wet]))),
            "peak_abs_timing_err_min_median": float(np.median(np.abs(dtmin[wet]))),
            "peak_timing_within_30min": float((np.abs(dtmin[wet]) <= 30).mean()),
            "false_wet_gt5cm_on_dry": float((acc["mp"][dry] > 0.05).mean()),
            "per_event_traj_nse_median": {e: float(np.nanmedian(nse_all[ev_arr == e])) for e in sorted(set(evs))},
        }
        np.savez_compressed(d / f"pertraj_{split}.npz", event_id=ev_arr, set_id=np.array([k[1] for k in ds.keys]), **{k: v.astype(np.float32) for k, v in acc.items()},
                            dt=dts)
    out_json = d / "eval.json"
    if not a.final and out_json.exists() and "test_temporal" in json.loads(out_json.read_text()):
        out_json = d / "eval_nonfinal.json"  # keep the single final (2024) result intact
    out_json.write_text(json.dumps(res, indent=2))
    print("saved ->", out_json)
    print(json.dumps(res.get("val_modelsel"), indent=1)[:3000])


if __name__ == "__main__":
    main()
