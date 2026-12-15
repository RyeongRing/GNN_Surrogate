"""Observed-water-level comparison: observed vs SWMM vs GNN water-level change at the monitoring stations.

Pre-registration: the private observation-comparison protocol (written before any result).

Rows (same 9 stations, same 10-min grid, same pre-event reference level, same nonresponse screening, same mask):
  obs           observed dH (10-min mean of raw samples; ref = median raw [start-2h, start-1h))
  swmm_k        teacher SWMM (landcover_strict, 8,480 nodes) at set k*, native 10-min report values
  swmm_k_t100   same teacher reduced to the GNN's T_out=100 grid (memmap y) and linearly mapped back
  gnn_k         GNN at set k*, T_out grid linearly interpolated to the 10-min grid
  gnn_k_ref0    sensitivity S1: GNN with reference level 0 m instead of the teacher's start-1h depth
  v8tucx_B      recalibrated v8tucx SWMM, DDS reference set B, existing .out files (no new runs)
  swmm_7/...    sensitivity S3: the manuscript's reporting set 7
k* = argmax over the 50 LHS sets of the within-pair-centred pooled NSE (teacher vs obs) on the 64
'calib' events of the GNN train split (2012-2021). 2022/2023/2024 are never used for k*.

2024 GNN rows are computed only with --final (one final evaluation). Without it, 2024 gets only the
SWMM-only rows (teacher, T100 teacher, v8tucx), which do not involve the GNN.

  python scripts/obs_comparison_20261211.py --ensemble-dir results/checkpoints_aligned_20261211/main_gated_s42
  python scripts/obs_comparison_20261211.py --ensemble-dir results/checkpoints_aligned_20261211/<final> --final

Run with ../paper_002/.venv/Scripts/python.exe. CPU by default (GPU is busy with training).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
os.chdir(PROJECT)  # swmm.toolkit cannot open .out files through an absolute path with Korean characters

from src.data.observation_loader import load_observation_window  # noqa: E402

OUT_ROOT = PROJECT / "results" / "obs_comparison_out_20261211"
CACHE = OUT_ROOT / "cache"
OBS_DIR = PROJECT.parent / "paper_002" / "서초구 하수관망"
CATALOG = PROJECT / "data" / "event_catalog.json"
ENS_DIR = PROJECT / "results" / "swmm_timecorrected_v2_gauge401_fix"
MEMMAP = PROJECT / "results" / "memmap_gauge401fix_20261211"
TEACHER_INP = PROJECT / "inp_versions" / "seocho_imperv_landcover_strict.inp"
TEACHER_MAP = PROJECT / "data" / "station_node_mapping.csv"
V8_MAP = PROJECT / "inp_versions" / "seocho_v8_gaugefix_station_node_mapping.csv"
V8_RUNS = {"2022": Path("inp_versions") / "v8tucx_eval" / "runs" / "val2022_b2_dds_B",   # relative on purpose
           "2024": Path("inp_versions") / "v8tucx_eval" / "runs" / "holdout_dds_B"}
QC_FIXED = [PROJECT / "results" / "obs_qc_flags_20261120.json",
            PROJECT / "results" / "obs_qc_flags_holdout_20261128.json"]

FIXED_LIST_EVENTS = {"E145", "E148", "E109", "E128", "E105", "E150", "E158", "E163", "E106", "E006",   # eval_final_acceptance
                     "E164", "E167", "E099", "E120", "E125",                                         # CALIB_EVENT_IDS
                     "E050", "E009", "E010", "E011", "E012", "E013",                                 # VAL2022_EVENT_IDS
                     "E015", "E016", "E064", "E017", "E018", "E065", "E021",                         # holdout 2023
                     "E024", "E025", "E028", "E029", "E030"}                                         # holdout 2024
STATIONS = ["22-0001", "22-0003", "22-0005", "22-0006", "22-0007",
            "22-0008", "22-0009", "22-0013", "22-0014"]
SPLIT_EVENTS = {"2022": ["E050", "E009", "E010", "E011", "E012", "E013"],
                "2024": ["E024", "E025", "E028", "E029", "E030"]}
MEMMAP_SPLIT = {"2022": "val_modelsel", "2024": "test_temporal"}
N_SETS, LEAD_STEPS, STEP = 50, 6, pd.Timedelta(minutes=10)
MIN_BASELINE, MIN_POINTS, PEAK_THR = 30, 6, 0.02
NONRESP_P95_MAX, NONRESP_OTHERS_MIN = 0.03, 0.15
REPORTING_SET = 7
N_BOOT, BOOT_SEED = 2000, 0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def catalog():
    return {e["event_id"]: e for e in json.loads(CATALOG.read_text(encoding="utf-8"))}


def window(e):
    start = pd.Timestamp(e["start"])
    return start, start - pd.Timedelta(hours=1), pd.Timestamp(e["end"]) + pd.Timedelta(hours=6)


# ── observations ────────────────────────────────────────────────────────────

_OBS_CACHE: dict = {}


def obs_event(e):
    """Raw observations for [start-2h, end+6h] (cached per event on disk)."""
    p = CACHE / "obs" / f"{e['event_id']}.pkl"
    if p.exists():
        return pd.read_pickle(p)
    start, _, end = window(e)
    df = load_observation_window(OBS_DIR, start - pd.Timedelta(hours=2), end, stations=STATIONS, cache=_OBS_CACHE)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(p)
    return df


def obs_dh_preevent(ser, e):
    """Pre-event reference level: ref = median raw [start-2h, start-1h) (>=30); dH = 10-min means over [start, end+6h]."""
    start, rs, end = window(e)
    b = ser.loc[(ser.index >= rs - pd.Timedelta(hours=1)) & (ser.index < rs)].dropna()
    if len(b) < MIN_BASELINE:
        return None
    ev = ser.loc[(ser.index >= start) & (ser.index <= end)].resample(STEP).mean()
    ev = ev[np.isfinite(ev.to_numpy(dtype=float))]
    if len(ev) < MIN_POINTS:
        return None
    return ev - float(np.median(b.to_numpy(dtype=float)))


def nonresponse_table(event_ids, cat):
    """Nonresponse screening exactly as obs_qc_nonresponse_20261120.response_table (old [start-1h, start) reference)."""
    rows = []
    for eid in event_ids:
        e = cat[eid]
        start, rs, end = window(e)
        obs = obs_event(e)
        for s in STATIONS:
            if obs.empty or s not in obs:
                continue
            ser = obs[s]
            b = ser.loc[(ser.index >= rs) & (ser.index < start)].dropna()
            if len(b) < MIN_BASELINE:
                continue
            ev = ser.loc[(ser.index >= start) & (ser.index <= end)].resample(STEP).mean().dropna()
            if len(ev) < MIN_POINTS:
                continue
            od = ev.to_numpy(dtype=float) - float(np.median(b.to_numpy(dtype=float)))
            rows.append({"event": eid, "station": s, "p95_m": float(np.percentile(od, 95))})
    df = pd.DataFrame(rows, columns=["event", "station", "p95_m"])
    df["others_median_p95_m"] = [df[(df.event == r.event) & (df.station != r.station)].p95_m.median()
                                 for r in df.itertuples()]
    df["excluded"] = (df.p95_m < NONRESP_P95_MAX) & (df.others_median_p95_m >= NONRESP_OTHERS_MIN)
    return df


def nonresponse_flags(event_ids, cat):
    """Nonresponse flags computed here, cross-checked with the recalibration's fixed lists (fixed list wins)."""
    df = nonresponse_table(event_ids, cat)
    mine = {(r.event, r.station) for r in df[df.excluded].itertuples()}
    fixed, covered = set(), set()
    for p in QC_FIXED:
        f = json.loads(p.read_text(encoding="utf-8"))
        fixed |= {(x["event"], x["station"]) for x in f["excluded"]}
    # events the fixed lists evaluated: calib 15 + 2022 (20261120) and 2023/2024 (holdout 20261128)
    covered = FIXED_LIST_EVENTS
    ev = set(event_ids)
    fixed_here = {k for k in fixed if k[0] in ev}
    mine_cov = {k for k in mine if k[0] in covered}
    check = {"events_checked_against_fixed": sorted(ev & covered),
             "fixed_list_pairs": sorted(map(list, fixed_here)),
             "recomputed_pairs_on_those_events": sorted(map(list, mine_cov)),
             "identical": mine_cov == fixed_here}
    final = (mine - {k for k in mine if k[0] in covered}) | fixed_here
    return final, df, check


# ── teacher SWMM (npz) ─────────────────────────────────────────────────────

def station_nodes(path, col):
    st = pd.read_csv(path, dtype=str)
    m = dict(zip(st["station_id"], st[col]))
    return [m[s] for s in STATIONS]


TEACHER_NODES = None


def teacher_event(eid):
    """(50, 9, T) station depths for all sets; times start at start-1h (6 lead steps), 10-min."""
    p = CACHE / "teacher" / f"{eid}.npz"
    if p.exists():
        return np.load(p)["depth"]
    arr = None
    for sid in range(N_SETS):
        with np.load(ENS_DIR / eid / f"{sid:03d}.npz", allow_pickle=True) as d:
            names = {str(n): i for i, n in enumerate(d["node_names"])}
            nd = d["node_depth"]
            T = int(json.loads(str(d["meta"][0]))["timesteps"])
            rows = nd[[names[n] for n in TEACHER_NODES], :min(T, nd.shape[1])]
        if arr is None:
            arr = np.full((N_SETS, len(STATIONS), rows.shape[1]), np.nan, dtype=np.float32)
        if rows.shape[1] != arr.shape[2]:
            raise ValueError(f"{eid}/{sid}: {rows.shape[1]} steps vs {arr.shape[2]}")
        arr[sid] = rows
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, depth=arr)
    return arr


def teacher_series(eid, e, sid, k):
    """Teacher depth series (station k) as a pd.Series on its 10-min times, plus the start-1h value."""
    d = teacher_event(eid)[sid, k].astype(float)
    times = pd.date_range(window(e)[1], periods=len(d), freq=STEP)
    return pd.Series(d, index=times), float(d[0])


# ── memmap (T100 teacher) and GNN ──────────────────────────────────────────

class GridSource:
    """Teacher on the GNN T_out grid (memmap y) and the GNN itself, both at chosen (event, set)."""

    def __init__(self):
        self.meta = json.loads((MEMMAP / "meta.json").read_text())
        self.index = {tuple(k): i for i, k in enumerate(self.meta["index"])}
        self.y = np.load(MEMMAP / "y.npy", mmap_mode="r")
        self.dt = np.load(MEMMAP / "dt.npy", mmap_mode="r")
        from src.data.graph_builder import parse_network_from_inp
        node_df = parse_network_from_inp(TEACHER_INP)[0]
        gidx = {n: i for i, n in enumerate(node_df["node_id"])}
        self.gnodes = np.array([gidx[n] for n in TEACHER_NODES])
        self.model = None

    def grid_times(self, eid, sid, e):
        i = self.index[(eid, sid)]
        return window(e)[0] + pd.to_timedelta(np.arange(self.meta["T"]) * float(self.dt[i]), unit="s"), i

    def t100(self, eid, sid, e):
        tau, i = self.grid_times(eid, sid, e)
        return tau, np.asarray(self.y[i][self.gnodes], dtype=float)          # (9, 100)

    def load_model(self, directory, device):
        import torch
        from src.retrain_io_20261211 import load_ensemble
        n = len(list(Path(directory).glob("member_*.pt")))
        torch.set_num_threads(4)
        self.model = load_ensemble(directory, device, n_members=n)
        self.device = device
        return self.model.meta

    def gnn(self, eid, sid, e, split):
        import torch
        from torch_geometric.data import Batch
        from src.data.memmap_dataset import MemmapGraphDataset
        ds = MemmapGraphDataset(MEMMAP_SPLIT[split])
        k = ds.keys.index((eid, sid))
        b = Batch.from_data_list([ds[k]]).to(self.device)
        with torch.no_grad():
            p = self.model(b)["mean_depth"].double().cpu().numpy()             # (N, 100)
        tau, _ = self.grid_times(eid, sid, e)
        return tau, p[self.gnodes]


def to_10min(tau, vals, times):
    """Linear interpolation in time from the uniform T_out grid onto 10-min instants (no extrapolation)."""
    x = (tau - tau[0]).total_seconds().to_numpy()
    t = (times - tau[0]).total_seconds().to_numpy()
    if t.min() < -1e-6 or t.max() > x[-1] + 1e-6:
        raise ValueError("10-min instants outside the GNN grid")
    return np.interp(t, x, vals)


# ── v8tucx (existing .out) ─────────────────────────────────────────────────

V8_NODES = None


def v8_event(eid, split, e):
    p = CACHE / "v8tucx_B" / f"{eid}.npz"
    if p.exists():
        d = np.load(p)["depth"]
    else:
        from swmm.toolkit import output, shared_enum
        h = output.init()
        output.open(h, str(V8_RUNS[split] / f"{eid}.out"))
        n = output.get_times(h, shared_enum.Time.NUM_PERIODS)
        nn = output.get_proj_size(h)[1]
        idx = {output.get_elem_name(h, shared_enum.ElementType.NODE, i): i for i in range(nn)}
        d = np.array([output.get_node_series(h, idx[nd], shared_enum.NodeAttribute.INVERT_DEPTH, 0, n - 1)
                      for nd in V8_NODES], dtype=np.float32)
        output.close(h)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, depth=d)
    times = pd.date_range(window(e)[1], periods=d.shape[1], freq=STEP)
    return times, d.astype(float)


# ── metrics ────────────────────────────────────────────────────────────────

def kge(o, s):
    if len(o) < 2 or np.std(o) < 1e-12 or abs(np.mean(o)) < 1e-12:
        return np.nan
    r = np.corrcoef(o, s)[0, 1] if np.std(s) > 1e-12 else 0.0
    return float(1 - np.sqrt((r - 1) ** 2 + (np.std(s) / np.std(o) - 1) ** 2 + (np.mean(s) / np.mean(o) - 1) ** 2))


def pair_metrics(times, o, s):
    res = s - o
    sse = float(np.sum(res ** 2)); sst = float(np.sum((o - o.mean()) ** 2))
    op, sp = max(0.0, float(o.max())), max(0.0, float(s.max()))
    timing = np.nan
    if op >= PEAK_THR:
        timing = (times[int(np.argmax(s))] - times[int(np.argmax(o))]).total_seconds() / 60.0
    return {"n": len(o), "sse": sse, "sst": sst, "nse": 1 - sse / sst if sst > 1e-12 else np.nan,
            "rmse_cm": 100 * float(np.sqrt(np.mean(res ** 2))),
            "pbias_pct": 100 * float(res.sum() / o.sum()) if abs(o.sum()) > 1e-9 else np.nan,
            "r": float(np.corrcoef(o, s)[0, 1]) if np.std(o) > 1e-9 and np.std(s) > 1e-9 else np.nan,
            "kge": kge(o, s), "peak_err_cm": 100 * (sp - op), "peak_timing_min": timing}


def group_summary(pairs, row):
    """pairs: list of dicts with 'times', 'obs' and row arrays; metrics of `row` vs obs."""
    ms = [pair_metrics(p["times"], p["obs"], p[row]) for p in pairs]
    if not ms:
        return {}
    sse = sum(m["sse"] for m in ms); sst = sum(m["sst"] for m in ms); n = sum(m["n"] for m in ms)
    o = np.concatenate([p["obs"] for p in pairs]); s = np.concatenate([p[row] for p in pairs])
    tm = [abs(m["peak_timing_min"]) for m in ms if np.isfinite(m["peak_timing_min"])]
    return {"n_pairs": len(ms), "n_points": n, "nse_pooled": 1 - sse / sst,
            "nse_median": float(np.nanmedian([m["nse"] for m in ms])),
            "kge_concat": kge(o, s), "kge_median": float(np.nanmedian([m["kge"] for m in ms])),
            "rmse_cm": 100 * float(np.sqrt(sse / n)),
            "pbias_pooled_pct": 100 * float((s - o).sum() / o.sum()),
            "peak_err_cm_median": float(np.median([m["peak_err_cm"] for m in ms])),
            "peak_abs_err_cm_median": float(np.median([abs(m["peak_err_cm"]) for m in ms])),
            "peak_timing_abs_min_median": float(np.median(tm)) if tm else np.nan,
            "n_timing_pairs": len(tm)}


def approx_nse(pairs, row, ref):
    """NSE of `row` against `ref` (a model row), within-pair-centred, pooled; RMSE in cm."""
    sse = sum(float(np.sum((p[row] - p[ref]) ** 2)) for p in pairs)
    sst = sum(float(np.sum((p[ref] - p[ref].mean()) ** 2)) for p in pairs)
    n = sum(len(p["obs"]) for p in pairs)
    return {"nse": 1 - sse / sst if sst > 1e-12 else np.nan, "rmse_cm": 100 * float(np.sqrt(sse / n))}


def boot_delta(pairs, a, b, rng):
    """Paired bootstrap over (station, event) pairs: CI of NSE_pool(a,obs) - NSE_pool(b,obs)."""
    sse_a = np.array([np.sum((p[a] - p["obs"]) ** 2) for p in pairs])
    sse_b = np.array([np.sum((p[b] - p["obs"]) ** 2) for p in pairs])
    sst = np.array([np.sum((p["obs"] - p["obs"].mean()) ** 2) for p in pairs])
    idx = rng.integers(0, len(pairs), size=(N_BOOT, len(pairs)))
    d = (1 - sse_a[idx].sum(1) / sst[idx].sum(1)) - (1 - sse_b[idx].sum(1) / sst[idx].sum(1))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


# ── k* selection (calibration period only) ─────────────────────────────────

def select_k_star(cat):
    meta = json.loads((MEMMAP / "meta.json").read_text())
    train_events = {meta["index"][i][0] for i in meta["splits"]["train"]}
    ids = [eid for eid, e in cat.items() if eid in train_events and e.get("split") == "calib"]
    for split_ids in SPLIT_EVENTS.values():
        assert not set(split_ids) & set(ids)
    log(f"k* selection: {len(ids)} calib events of the GNN train split")
    drop, _, check = nonresponse_flags(ids, cat)
    sse = np.zeros(N_SETS); sst = np.zeros(N_SETS); rsum = np.zeros(N_SETS); rn = np.zeros(N_SETS)
    n_pairs, used_events = 0, set()
    for j, eid in enumerate(ids):
        e = cat[eid]
        obs = obs_event(e)
        if obs.empty:
            continue
        T = teacher_event(eid)
        times = pd.date_range(window(e)[1], periods=T.shape[2], freq=STEP)
        for k, s in enumerate(STATIONS):
            if (eid, s) in drop or s not in obs:
                continue
            od = obs_dh_preevent(obs[s], e)
            if od is None:
                continue
            common = od.index.intersection(times)
            if len(common) < MIN_POINTS:
                continue
            o = od.loc[common].to_numpy(dtype=float)
            ti = times.get_indexer(common)
            sim = T[:, k, ti].astype(float) - T[:, k, :1].astype(float)        # (50, n) pre-event reference
            sse += ((sim - o) ** 2).sum(1); sst += float(((o - o.mean()) ** 2).sum())
            if np.std(o) > 1e-9:
                ok = sim.std(1) > 1e-9
                rsum[ok] += [np.corrcoef(o, x)[0, 1] for x in sim[ok]]; rn[ok] += 1
            n_pairs += 1; used_events.add(eid)
        if (j + 1) % 10 == 0:
            log(f"  {j + 1}/{len(ids)} events")
    nse = 1 - sse / sst
    rmean = rsum / np.maximum(rn, 1)
    tab = pd.DataFrame({"set": np.arange(N_SETS), "pooled_nse": nse, "mean_pair_r": rmean})
    tab = tab.sort_values(["pooled_nse", "mean_pair_r"], ascending=False, key=lambda c: c.round(6) if c.name == "pooled_nse" else c)
    tab["rank"] = np.arange(1, N_SETS + 1)
    k_star = int(tab.iloc[0]["set"])
    rec = {"k_star": k_star, "score": "within-pair-centred pooled NSE (teacher vs obs), pre-event reference level, nonresponse screening, 9 stations",
           "events": ids, "n_events_with_pairs": len(used_events), "n_pairs": n_pairs,
           "k_star_pooled_nse": float(nse[k_star]), "k_star_mean_pair_r": float(rmean[k_star]),
           "set7_rank": int(tab.loc[tab.set == REPORTING_SET, "rank"].iloc[0]),
           "set7_pooled_nse": float(nse[REPORTING_SET]),
           "params_k_star": None, "nonresponse_excluded": sorted(map(list, drop)), "nonresponse_check_vs_fixed_lists": check}
    with np.load(ENS_DIR / ids[0] / f"{k_star:03d}.npz", allow_pickle=True) as d:
        rec["params_k_star"] = dict(zip(["n_conduit", "n_imperv", "dstore_imperv", "dstore_perv",
                                         "inf_max", "inf_min", "inf_decay"], map(float, d["param_set"])))
    return rec, tab


# ── evaluation splits ──────────────────────────────────────────────────────

def build_pairs(split, cat, k_star, grid, with_gnn, exclude_extra=()):
    ids = SPLIT_EVENTS[split]
    drop, _, check = nonresponse_flags(ids, cat)
    drop = set(drop) | set(exclude_extra)
    pairs = []
    for eid in ids:
        e = cat[eid]
        obs = obs_event(e)
        if obs.empty:
            continue
        v8t, v8d = v8_event(eid, split, e)
        g = {}
        for sid in (k_star, REPORTING_SET):
            g[("t100", sid)] = grid.t100(eid, sid, e)
            if with_gnn:
                g[("gnn", sid)] = grid.gnn(eid, sid, e, split)
        for k, s in enumerate(STATIONS):
            if (eid, s) in drop or s not in obs:
                continue
            od = obs_dh_preevent(obs[s], e)
            if od is None:
                continue
            tk, ref_k = teacher_series(eid, e, k_star, k)
            t7, ref_7 = teacher_series(eid, e, REPORTING_SET, k)
            tau = g[("t100", k_star)][0]
            common = od.index.intersection(tk.index).intersection(v8t)
            common = common[(common >= tau[0]) & (common <= tau[-1])]
            if len(common) < MIN_POINTS:
                continue
            p = {"event": eid, "station": s, "times": common, "obs": od.loc[common].to_numpy(dtype=float),
                 "swmm_k": tk.loc[common].to_numpy() - ref_k, "swmm_7": t7.loc[common].to_numpy() - ref_7}
            vi = v8t.get_indexer(common)
            p["v8tucx_B"] = v8d[k, vi] - v8d[k, 0]
            for sid, ref, tag in ((k_star, ref_k, "k"), (REPORTING_SET, ref_7, "7")):
                tau_s, y = g[("t100", sid)]
                p[f"swmm_{tag}_t100"] = to_10min(tau_s, y[k], common) - ref
                if with_gnn:
                    tau_g, yg = g[("gnn", sid)]
                    gi = to_10min(tau_g, yg[k], common)
                    p[f"gnn_{tag}"] = gi - ref
                    if tag == "k":
                        p["gnn_k_ref0"] = gi
            pairs.append(p)
    return pairs, check


def grid_alignment_check(grid, cat, k_star, split):
    """y.npy (T100 teacher) must equal the npz teacher trimmed of 6 lead steps and linearly resampled."""
    out = {}
    for eid in SPLIT_EVENTS[split]:
        e = cat[eid]
        d = teacher_event(eid)[k_star].astype(float)[:, LEAD_STEPS:]
        idx = np.linspace(0, d.shape[1] - 1, 100)
        lo = np.floor(idx).astype(int); hi = np.minimum(lo + 1, d.shape[1] - 1); t = idx - lo
        ref = (1 - t) * d[:, lo] + t * d[:, hi]
        tau, y = grid.t100(eid, k_star, e)
        dt_expected = 600.0 * (d.shape[1] - 1) / 99
        out[eid] = {"max_abs_diff_m": float(np.abs(ref - y).max()),
                    "dt_s": float((tau[1] - tau[0]).total_seconds()), "dt_expected_s": dt_expected}
    return out


ROWS_MAIN = ["swmm_k", "swmm_k_t100", "gnn_k", "v8tucx_B"]
ROW_LABEL = {"swmm_k": "SWMM teacher k*", "swmm_k_t100": "SWMM k* on GNN T100 grid", "gnn_k": "GNN k*",
             "gnn_k_ref0": "GNN k* (S1: ref 0 m)", "v8tucx_B": "v8tucx SWMM (DDS B)",
             "swmm_7": "SWMM teacher set 7 (S3)", "swmm_7_t100": "SWMM set 7 T100 (S3)", "gnn_7": "GNN set 7 (S3)"}


def evaluate(pairs, rows, with_gnn, rng):
    res = {"pooled": {r: group_summary(pairs, r) for r in rows}, "per_station": {}}
    for s in STATIONS:
        ps = [p for p in pairs if p["station"] == s]
        if ps:
            res["per_station"][s] = {r: group_summary(ps, r) for r in rows}
    res["pairs"] = [{"event": p["event"], "station": p["station"], "n": len(p["obs"])} for p in pairs]
    if with_gnn:
        def approx(ps):
            return {"gnn_vs_swmm": approx_nse(ps, "gnn_k", "swmm_k"),
                    "t100_vs_swmm": approx_nse(ps, "swmm_k_t100", "swmm_k"),
                    "gnn_vs_t100": approx_nse(ps, "gnn_k", "swmm_k_t100")}

        def delta(summ):
            g, sw, t = summ["gnn_k"], summ["swmm_k"], summ["swmm_k_t100"]
            return {"dNSE_obs": g["nse_pooled"] - sw["nse_pooled"],
                    "dNSE_grid": t["nse_pooled"] - sw["nse_pooled"],
                    "dNSE_learned": g["nse_pooled"] - t["nse_pooled"],
                    "dKGE_obs": g["kge_concat"] - sw["kge_concat"],
                    "dRMSE_cm": g["rmse_cm"] - sw["rmse_cm"]}
        res["approx_pooled"] = approx(pairs)
        res["delta_pooled"] = delta(res["pooled"])
        res["delta_pooled"]["dNSE_obs_boot95"] = boot_delta(pairs, "gnn_k", "swmm_k", rng)
        res["approx_per_station"] = {s: approx([p for p in pairs if p["station"] == s]) for s in res["per_station"]}
        res["delta_per_station"] = {s: delta(v) for s, v in res["per_station"].items()}
        res["per_event_dNSE"] = {}
        for eid in sorted({p["event"] for p in pairs}):
            pe = [p for p in pairs if p["event"] == eid]
            res["per_event_dNSE"][eid] = {"swmm_k": group_summary(pe, "swmm_k")["nse_pooled"],
                                          "gnn_k": group_summary(pe, "gnn_k")["nse_pooled"],
                                          "n_pairs": len(pe)}
    return res


def pair_rows_csv(pairs, rows):
    out = []
    for p in pairs:
        for r in rows:
            out.append({"event": p["event"], "station": p["station"], "row": r,
                        **{k: v for k, v in pair_metrics(p["times"], p["obs"], p[r]).items()}})
    return pd.DataFrame(out)


def f(v, d=3):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def write_md(path, title, res, rows, with_gnn, extra_lines=()):
    L = [f"# {title}", "", *extra_lines, "", "## Pooled (all valid station–event pairs)", "",
         "| row | pairs | NSE pooled | NSE median | KGE | RMSE (cm) | PBIAS (%) | peak err median (cm) | |peak err| median (cm) | |timing| median (min) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        m = res["pooled"].get(r)
        if m:
            L.append(f"| {ROW_LABEL[r]} | {m['n_pairs']} | {f(m['nse_pooled'])} | {f(m['nse_median'])} | {f(m['kge_concat'])} | "
                     f"{f(m['rmse_cm'], 1)} | {f(m['pbias_pooled_pct'], 1)} | {f(m['peak_err_cm_median'], 1)} | "
                     f"{f(m['peak_abs_err_cm_median'], 1)} | {f(m['peak_timing_abs_min_median'], 0)} |")
    if with_gnn:
        a, d = res["approx_pooled"], res["delta_pooled"]
        L += ["", "## Approximation error and its effect on observational skill (pooled)", "",
              f"- NSE(GNN vs SWMM k*) = {f(a['gnn_vs_swmm']['nse'])}, RMSE {f(a['gnn_vs_swmm']['rmse_cm'], 1)} cm",
              f"- NSE(T100 grid vs SWMM k*) = {f(a['t100_vs_swmm']['nse'])}, RMSE {f(a['t100_vs_swmm']['rmse_cm'], 1)} cm",
              f"- NSE(GNN vs T100 grid) = {f(a['gnn_vs_t100']['nse'])}, RMSE {f(a['gnn_vs_t100']['rmse_cm'], 1)} cm",
              f"- **ΔNSE_obs = NSE(GNN,obs) − NSE(SWMM k*,obs) = {f(d['dNSE_obs'])}** "
              f"(pair bootstrap 95 %: {f(d['dNSE_obs_boot95'][0])} to {f(d['dNSE_obs_boot95'][1])})",
              f"  - of which time grid (T100 − SWMM): {f(d['dNSE_grid'])}; learned (GNN − T100): {f(d['dNSE_learned'])}",
              f"- ΔKGE = {f(d['dKGE_obs'])}, ΔRMSE = {f(d['dRMSE_cm'], 1)} cm"]
    L += ["", "## Per station: pooled NSE vs observations", "",
          "| station | pairs | " + " | ".join(ROW_LABEL[r] for r in rows) + (" | ΔNSE_obs | NSE(GNN vs SWMM) |" if with_gnn else " |"),
          "|---|---|" + "---|" * len(rows) + ("---|---|" if with_gnn else "")]
    for s, v in res["per_station"].items():
        first = next(iter(v.values()))
        cells = [f(v[r]["nse_pooled"]) if v.get(r) else "–" for r in rows]
        if with_gnn:
            cells += [f(res["delta_per_station"][s]["dNSE_obs"]), f(res["approx_per_station"][s]["gnn_vs_swmm"]["nse"])]
        L.append(f"| {s} | {first['n_pairs']} | " + " | ".join(cells) + " |")
    L += ["", "## Per station: KGE / RMSE (cm) / |peak err| median (cm) / |timing| median (min)", "",
          "| station | " + " | ".join(ROW_LABEL[r] for r in rows) + " |", "|---|" + "---|" * len(rows)]
    for s, v in res["per_station"].items():
        L.append(f"| {s} | " + " | ".join(
            f"{f(v[r]['kge_concat'], 2)} / {f(v[r]['rmse_cm'], 1)} / {f(v[r]['peak_abs_err_cm_median'], 1)} / "
            f"{f(v[r]['peak_timing_abs_min_median'], 0)}" if v.get(r) else "–" for r in rows) + " |")
    if with_gnn:
        L += ["", "## Per event pooled NSE vs observations", "", "| event | pairs | SWMM k* | GNN k* | Δ |", "|---|---|---|---|---|"]
        for eid, v in res["per_event_dNSE"].items():
            L.append(f"| {eid} | {v['n_pairs']} | {f(v['swmm_k'])} | {f(v['gnn_k'])} | {f(v['gnn_k'] - v['swmm_k'])} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensemble-dir", required=True)
    ap.add_argument("--final", action="store_true", help="also evaluate the GNN on 2024 (one final evaluation only)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    global TEACHER_NODES, V8_NODES
    TEACHER_NODES = station_nodes(TEACHER_MAP, "swmm_node")
    V8_NODES = station_nodes(V8_MAP, "swmm_node_v4")
    from src.data.private_constants import private_constants
    PUBLISHED_V8 = private_constants("observed_reference_metrics", ("2022", "2024", "2024_S2"))
    ens = Path(a.ensemble_dir)
    tag = f"{ens.parent.name}_{ens.name}" + ("_final" if a.final else "")
    out = OUT_ROOT / tag
    out.mkdir(parents=True, exist_ok=True)
    cat = catalog()
    rng = np.random.default_rng(BOOT_SEED)

    # 1) k* (calibration period, GNN-independent; fixed after the first run)
    ks_path = OUT_ROOT / "k_star.json"
    rec, tab = select_k_star(cat)
    if ks_path.exists():
        old = json.loads(ks_path.read_text(encoding="utf-8"))
        if old["k_star"] != rec["k_star"]:
            raise SystemExit(f"k* changed: {old['k_star']} -> {rec['k_star']}")
    ks_path.write_text(json.dumps(jsonable(rec), indent=1, ensure_ascii=False), encoding="utf-8")
    tab.to_csv(OUT_ROOT / "k_star_ranking_50sets.csv", index=False)
    k_star = rec["k_star"]
    log(f"k* = {k_star} (calib pooled NSE {rec['k_star_pooled_nse']:.3f}); set 7 rank {rec['set7_rank']}")

    grid = GridSource()
    summary = {"ensemble_dir": str(ens), "final": a.final, "k_star": k_star, "prereg": "reports/obs_comparison_prereg_20261211.md",
               "grid_alignment_check": {sp: grid_alignment_check(grid, cat, k_star, sp) for sp in SPLIT_EVENTS}}
    summary["model_meta"] = grid.load_model(ens, a.device)

    for split in SPLIT_EVENTS:
        with_gnn = split == "2022" or a.final
        variants = [("main", ())]
        if split == "2024":
            variants.append(("S2_drop_E029_22-0009", [("E029", "22-0009")]))
        for vname, extra in variants:
            t0 = time.time()
            pairs, check = build_pairs(split, cat, k_star, grid, with_gnn, extra)
            rows = (ROWS_MAIN if with_gnn else ["swmm_k", "swmm_k_t100", "v8tucx_B"])
            sens_rows = (["gnn_k_ref0", "swmm_7", "swmm_7_t100", "gnn_7"] if with_gnn else ["swmm_7", "swmm_7_t100"])
            res = evaluate(pairs, rows + sens_rows, with_gnn, rng)
            res["nonresponse_check"] = check
            v8_pub = PUBLISHED_V8["2024_S2" if vname.startswith("S2") else split]
            res["v8tucx_reproduction"] = {"recomputed_pooled_nse": res["pooled"]["v8tucx_B"]["nse_pooled"],
                                          "published": v8_pub}
            key = f"{split}_{vname}"
            summary[key] = res
            pair_rows_csv(pairs, rows + sens_rows).to_csv(out / f"pairs_{key}.csv", index=False)
            lines = [f"k* = set {k_star} (selected on {len(rec['events'])} calib events of the train split; "
                     f"calib pooled NSE {rec['k_star_pooled_nse']:.3f}).",
                     f"Ensemble: `{ens}` ({summary['model_meta']}).",
                     f"Nonresponse exclusions here: {check['fixed_list_pairs'] or 'none'}" + (f"; extra: {list(extra)}" if extra else ""),
                     f"v8tucx reproduction: recomputed {res['v8tucx_reproduction']['recomputed_pooled_nse']:.3f} vs published {v8_pub}.",
                     "" if with_gnn else "GNN rows withheld for 2024 (run with --final for the one final evaluation)."]
            write_md(out / f"table_{key}.md", f"Observation comparison — {split} ({vname})", res, rows, with_gnn, lines)
            sens_md = out / f"table_{key}_sensitivity.md"
            write_md(sens_md, f"Observation-comparison sensitivity rows — {split} ({vname})", res,
                     sens_rows, False, ["S1 = GNN reference level 0 m; S3 = manuscript reporting set 7."])
            log(f"{key}: {len(pairs)} pairs, {time.time() - t0:.0f}s; "
                + ", ".join(f"{r} {res['pooled'][r]['nse_pooled']:.3f}" for r in rows))
    (out / "summary.json").write_text(json.dumps(jsonable(summary), indent=1, ensure_ascii=False), encoding="utf-8")
    log("done ->", out)


if __name__ == "__main__":
    main()
