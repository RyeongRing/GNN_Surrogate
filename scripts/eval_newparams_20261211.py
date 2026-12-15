"""Parameter generalisation: evaluate an ensemble checkpoint dir on NEW parameter sets vs the ORIGINAL
sets for the same events (pre-registration: the private parameter-generalisation protocol).

Model loading, prediction and every metric are those of
scripts/eval_aligned_ensemble_20261211.py (pooled NSE/RMSE/MAE, PICR90 with the
per-timestep conformal quantile calibrated on val_conformal 2023 / original sets,
and the per-trajectory set). Extra: per-event and per-set pooled NSE, and per-set
performance vs nearest-training-set distance in normalised parameter space and
for edge sets.

Pairs (new  <->  original counterpart):
  new_train6   (memmap_newparams)  <->  orig_train6   (memmap_newparams)
  new_val2022  (memmap_newparams)  <->  val_modelsel  (memmap_gauge401fix)
  new_test2024 (memmap_newparams)  <->  test_temporal (memmap_gauge401fix)   ONLY with --final

  python scripts/eval_newparams_20261211.py results/checkpoints_aligned_20261211/main_gated_s42 --expect 1
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch

NEW_MM = PROJECT / "results/memmap_newparams_20261211"
ORIG_MM = PROJECT / "results/memmap_gauge401fix_20261211"
OUT_ROOT = PROJECT / "results/newparams_eval_20261211"
PAIRS = {"train6": (("new_train6", NEW_MM), ("orig_train6", NEW_MM)),
         "val2022": (("new_val2022", NEW_MM), ("val_modelsel", ORIG_MM)),
         "test2024": (("new_test2024", NEW_MM), ("test_temporal", ORIG_MM))}
FINAL_ONLY = {"test2024"}
EDGE_SETS = [3, 4, 7, 8, 13, 14, 15, 16, 17, 23]      # >=2 coords in outer 10 % (pre-registered)
INTERIOR_SETS = [9, 11, 18, 19, 24]                   # no coord in outer 10 % (pre-registered)
MARGINAL_EXTRAP_SETS = [3, 5]                         # a coord outside the original sets' marginal range


def _aligned_eval_module():
    spec = importlib.util.spec_from_file_location("eval_aligned", PROJECT / "scripts/eval_aligned_ensemble_20261211.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def run_split(ms, ds, dev, q_t, predict):
    """Accumulate exactly as eval_aligned_ensemble_20261211.main, plus per-sample pooled sums."""
    S = len(ds); evs = [k[0] for k in ds.keys]; sids = [int(k[1]) for k in ds.keys]
    acc = None; dts = np.zeros(S); ps = np.zeros((S, 5))  # n, sum y, sum y^2, sse, sae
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
        ps[i] = [y.size, y.sum(), (y ** 2).sum(), (e ** 2).sum(), np.abs(e).sum()]
    return acc, ps, dts, np.array(evs), np.array(sids)


def pooled_nse(ps_rows: np.ndarray) -> float:
    n, sy, sy2, sse, _ = ps_rows.sum(0)
    return float(1 - sse / (sy2 - sy * sy / n))


def metrics(acc, ps, dts, ev_arr, q_t) -> dict:
    """Same definitions as eval_aligned_ensemble_20261211.main."""
    T = int(round(ps[0, 0] / acc["sse"].shape[1]))  # y.size = N*T per sample
    n_, sy, sy2, sse, sae = ps.sum(0)
    std = np.sqrt(acc["sst"] / T); ok = std >= 0.01
    nse_all = np.where(ok, 1 - acc["sse"] / np.where(ok, acc["sst"], 1.0), np.nan)
    wet = acc["mt"] >= 0.05; dry = acc["mt"] < 0.01
    dtmin = (acc["tp"] - acc["tt"]) * (dts[:, None] / 60.0)
    rel = (acc["mp"] - acc["mt"]) / np.maximum(acc["mt"], 1e-9)
    node_mean = acc["yb"].mean(0); edges = np.quantile(node_mean, [0, .25, .5, .75, 1])
    qbin = np.clip(np.searchsorted(edges[1:-1], node_mean, side="right"), 0, 3)
    qcov = {f"Q{k+1}": {"picr": float(acc["cov"][:, qbin == k].mean()), "n_nodes": int((qbin == k).sum())}
            for k in range(4)}
    evs = list(ev_arr)
    return {
        "n_samples": int(len(ev_arr)),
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
        "per_event_pooled_nse": {e: pooled_nse(ps[ev_arr == e]) for e in sorted(set(evs))},
        "_nse_all": nse_all,
    }


def per_set(acc_nse_all, ps, ev_arr, sid_arr) -> dict:
    out = {}
    for s in sorted(set(sid_arr.tolist())):
        m = sid_arr == s
        out[int(s)] = {"pooled_nse": pooled_nse(ps[m]), "traj_nse_median": float(np.nanmedian(acc_nse_all[m])),
                       "rmse_cm": float(np.sqrt(ps[m, 3].sum() / ps[m, 0].sum()) * 100)}
    return out


def param_effect(acc, ev_arr) -> dict:
    """Addendum 2026-12-11 (post-pilot): does the model reproduce the teacher's set-to-set variation?
    Per event, deviations from the across-set mean of node mean depth (yb/pb) and node peak (mt/mp);
    nodes where the teacher's between-set sd > 2 mm. Reports teacher/model between-set sd, the
    correlation of deviations, and the skill 1 - SSE(dev)/SS(dev)."""
    out = {}
    for name, a_k, b_k in (("node_mean", "yb", "pb"), ("node_peak", "mt", "mp")):
        rows = []
        for e in np.unique(ev_arr):
            m = ev_arr == e
            dy = acc[a_k][m] - acc[a_k][m].mean(0); dp = acc[b_k][m] - acc[b_k][m].mean(0)
            act = dy.std(0) > 0.002
            if not act.any():
                continue
            u, v = dy[:, act].ravel(), dp[:, act].ravel()
            rows.append({"event": str(e), "teacher_sd_cm": float(dy.std(0)[act].mean() * 100),
                         "model_sd_cm": float(dp.std(0)[act].mean() * 100), "corr": float(np.corrcoef(u, v)[0, 1]),
                         "skill": float(1 - ((v - u) ** 2).sum() / (u ** 2).sum()), "frac_nodes": float(act.mean())})
        out[name] = {"per_event": rows, **{k: float(np.mean([r[k] for r in rows])) for k in
                                         ("teacher_sd_cm", "model_sd_cm", "corr", "skill", "frac_nodes")}}
    return out


def unit_params(meta_new) -> tuple[np.ndarray, np.ndarray]:
    from src.data.swmm_ensemble import PARAM_RANGES, latin_hypercube_sample
    K = meta_new["param_keys"]
    lo = np.array([PARAM_RANGES[k][0] for k in K]); hi = np.array([PARAM_RANGES[k][1] for k in K])
    orig = latin_hypercube_sample(PARAM_RANGES, 50, 42)
    O = np.array([[p[k] for k in K] for p in orig], dtype=np.float32).astype(np.float64)
    Nw = np.array(meta_new["new_param_sets"], dtype=np.float32).astype(np.float64)
    return (Nw - lo) / (hi - lo), (O - lo) / (hi - lo)


def distance_report(set_new: dict, set_orig: dict, Un: np.ndarray, Uo: np.ndarray) -> dict:
    from scipy.stats import spearmanr
    D = np.sqrt(((Un[:, None] - Uo[None]) ** 2).sum(-1)); nn_new = D.min(1)
    Do = np.sqrt(((Uo[:, None] - Uo[None]) ** 2).sum(-1)); np.fill_diagonal(Do, np.inf); nn_orig = Do.min(1)
    n_edge_new = ((Un < 0.1) | (Un > 0.9)).sum(1); n_edge_orig = ((Uo < 0.1) | (Uo > 0.9)).sum(1)

    def block(sets: dict, nn, nedge):
        ids = sorted(sets)
        pn = np.array([sets[s]["pooled_nse"] for s in ids]); tm = np.array([sets[s]["traj_nse_median"] for s in ids])
        d = nn[ids]; ne = nedge[ids]
        r = {"n_sets": len(ids),
             "spearman_pooled_nse_vs_nn_dist": [float(v) for v in spearmanr(d, pn)],
             "spearman_traj_median_vs_nn_dist": [float(v) for v in spearmanr(d, tm)],
             "spearman_pooled_nse_vs_n_edge_coords": [float(v) for v in spearmanr(ne, pn)],
             "per_set": {int(s): {"nn_dist": float(nn[s]), "n_edge_coords": int(nedge[s]), **sets[s]} for s in ids}}
        edge = ne >= 2; interior = ne == 0
        for name, m in (("edge_ge2", edge), ("non_edge", ~edge), ("interior_0", interior)):
            r[name] = {"n": int(m.sum()), "pooled_nse_mean": float(pn[m].mean()) if m.any() else None,
                       "pooled_nse_min": float(pn[m].min()) if m.any() else None,
                       "traj_median_mean": float(tm[m].mean()) if m.any() else None}
        return r

    rep = {"new_sets": block(set_new, nn_new, n_edge_new), "orig_sets_reference": block(set_orig, nn_orig, n_edge_orig),
           "nn_dist_definition": "Euclidean in u=(theta-low)/(high-low); new: to nearest of 50 original sets; orig: leave-one-out"}
    rep["new_sets"]["edge_sets_prereg"] = EDGE_SETS
    rep["new_sets"]["interior_sets_prereg"] = INTERIOR_SETS
    rep["new_sets"]["marginal_extrapolation_sets"] = {int(s): set_new[s] for s in MARGINAL_EXTRAP_SETS if s in set_new}
    # sanity: pre-registered edge list equals the computed one
    rep["new_sets"]["edge_list_matches_prereg"] = sorted(np.where(n_edge_new >= 2)[0].tolist()) == EDGE_SETS
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--expect", type=int, default=5, help="required number of finished members")
    ap.add_argument("--groups", default="train6,val2022", help="comma list from train6,val2022 (test2024 needs --final)")
    ap.add_argument("--final", action="store_true", help="also evaluate 2024 (new_test2024 + test_temporal); run ONCE on the final ensemble")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    groups = [g for g in a.groups.split(",") if g]
    if a.final and "test2024" not in groups:
        groups.append("test2024")
    if any(g in FINAL_ONLY for g in groups) and not a.final:
        raise SystemExit("2024 groups are reserved for the single final run: pass --final")
    unknown = set(groups) - set(PAIRS)
    if unknown:
        raise SystemExit(f"unknown groups {unknown}")

    ev = _aligned_eval_module()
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
    if not (NEW_MM / "DONE").exists():
        raise SystemExit(f"{NEW_MM} not built")
    out = Path(a.out) if a.out else OUT_ROOT / f"{d.parent.name}__{d.name}"
    out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from src.data.memmap_dataset import MemmapGraphDataset
    ms = ev.load_members(d, dev)
    res = {"dir": str(d), "n_members": len(ms), "final": a.final, "groups": groups,
           "members": [{"member": m["member"], "best_epoch": m["epoch"], "val_mse": m["val_loss"]} for m in meta],
           "prereg": "reports/param_generalization_prereg_20261211.md"}

    cal = MemmapGraphDataset("val_conformal", root=ORIG_MM)
    res_cal = np.concatenate([np.abs(y - p) for p, y, _ in ev.predict(ms, cal, dev)], axis=0)
    n = res_cal.shape[0]
    q_t = np.quantile(res_cal, min(1.0, np.ceil(0.9 * (n + 1)) / n), axis=0)
    del res_cal
    res["conformal_q_mean_cm"] = float(q_t.mean() * 100)

    mm_new_meta = json.loads((NEW_MM / "meta.json").read_text())
    Un, Uo = unit_params(mm_new_meta)
    for g in groups:
        (sn, rn), (so, ro) = PAIRS[g]
        block = {}
        sets = {}
        for role, split, root in (("new", sn, rn), ("orig", so, ro)):
            ds = MemmapGraphDataset(split, root=root)
            acc, ps, dts, ev_arr, sid_arr = run_split(ms, ds, dev, q_t, ev.predict)
            m = metrics(acc, ps, dts, ev_arr, q_t)
            sets[role] = per_set(m["_nse_all"], ps, ev_arr, sid_arr)
            m["param_effect"] = param_effect(acc, ev_arr)
            np.savez_compressed(out / f"pertraj_{split}.npz", event_id=ev_arr, set_id=sid_arr,
                                **{k: v.astype(np.float32) for k, v in acc.items()}, dt=dts, pooled_sums=ps)
            m.pop("_nse_all")
            block[role] = {"split": split, "memmap": str(root.relative_to(PROJECT)), **m}
        if set(block["new"]["per_event_pooled_nse"]) != set(block["orig"]["per_event_pooled_nse"]):
            raise SystemExit(f"{g}: event sets differ between new and orig")
        keys = ("NSE", "RMSE_cm", "MAE_cm", "PICR_90", "traj_nse_median", "traj_nse_p25", "traj_nse_p75",
                "traj_frac_nse_gt0", "dynamics_only_nse", "peak_abs_rel_err_median",
                "peak_abs_timing_err_min_median", "false_wet_gt5cm_on_dry")
        block["delta_new_minus_orig"] = {k: block["new"][k] - block["orig"][k] for k in keys}
        evs = sorted(block["new"]["per_event_pooled_nse"])
        block["paired_by_event"] = {e: {"pooled_nse_new": block["new"]["per_event_pooled_nse"][e],
                                        "pooled_nse_orig": block["orig"]["per_event_pooled_nse"][e],
                                        "traj_median_new": block["new"]["per_event_traj_nse_median"][e],
                                        "traj_median_orig": block["orig"]["per_event_traj_nse_median"][e]} for e in evs}
        dpe = np.array([v["pooled_nse_new"] - v["pooled_nse_orig"] for v in block["paired_by_event"].values()])
        block["paired_by_event_summary"] = {"n_events": len(evs), "mean_delta_pooled_nse": float(dpe.mean()),
                                            "median_delta_pooled_nse": float(np.median(dpe)),
                                            "n_events_new_lower": int((dpe < 0).sum())}
        block["adequate_prereg"] = bool(block["delta_new_minus_orig"]["NSE"] >= -0.05
                                        and block["delta_new_minus_orig"]["traj_nse_median"] >= -0.05)
        block["distance_edge_report"] = distance_report(sets["new"], sets["orig"], Un, Uo)
        res[g] = block
        print(f"[{g}] new {sn}: NSE {block['new']['NSE']:.4f} RMSE {block['new']['RMSE_cm']:.2f} cm "
              f"traj-med {block['new']['traj_nse_median']:.4f} | orig {so}: NSE {block['orig']['NSE']:.4f} "
              f"RMSE {block['orig']['RMSE_cm']:.2f} cm traj-med {block['orig']['traj_nse_median']:.4f} "
              f"| dNSE {block['delta_new_minus_orig']['NSE']:+.4f} adequate={block['adequate_prereg']} "
              f"| param-effect corr(mean) new {block['new']['param_effect']['node_mean']['corr']:.3f} "
              f"orig {block['orig']['param_effect']['node_mean']['corr']:.3f}", flush=True)
    name = "eval_newparams_final.json" if a.final else "eval_newparams.json"
    (out / name).write_text(json.dumps(res, indent=2))
    print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
