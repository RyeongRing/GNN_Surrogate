"""Parameter generalisation: SWMM runs for NEW, independently drawn LHS parameter sets.

Same teacher pipeline as results/swmm_timecorrected_v2_gauge401_fix
(scripts/run_full_swmm_ensemble_timecorrected_v2.py + src/data/swmm_ensemble.py):
  INP     inp_versions/seocho_imperv_landcover_strict.inp (sha256 FC46AF...)
  catalog data/event_catalog.json, report start = locked start - 1 h (6 lead steps)
  rain    ../paper_002/data/rainfall, AWS 401 explicit, fixed -60 min shift
  engine  pyswmm Simulation (in-process SWMM5), .out parsed by swmm.toolkit
  storage src.data.ensemble_io.save_run -> <out>/<event>/<set:03d>.npz
Only the parameter sets differ: LHS over the identical PARAM_RANGES, n=25,
seed NEW_SEED (pre-registered in the private parameter-generalisation protocol).

Each run executes in its own child process started with
CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS (no console windows).

  python scripts/run_newparams_20261211.py repro --event E131 --set 7
  python scripts/run_newparams_20261211.py run --workers 20
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import pandas as pd

INP = PROJECT / "inp_versions" / "seocho_imperv_landcover_strict.inp"
CATALOG = PROJECT / "data" / "event_catalog.json"
RAIN_DIR = PROJECT.parent / "paper_002" / "data" / "rainfall"
RAIN_SHIFT_MIN = -60
LEAD_HOURS = 1.0
ORIG_DIR = PROJECT / "results" / "swmm_timecorrected_v2_gauge401_fix"
OUT = PROJECT / "results" / "swmm_newparams_20261211"
ORIG_SEED, ORIG_N = 42, 50
NEW_SEED, NEW_N = 20261211, 25
TRAIN_EVERY = 12  # every 12th training event in catalog order, starting at position 0

CREATE_NO_WINDOW = 0x08000000
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def lead_catalog() -> dict[str, dict]:
    """Same adjustment as run_full_swmm_ensemble_timecorrected_v2.load_catalog."""
    out = {}
    for item in json.loads(CATALOG.read_text(encoding="utf-8")):
        ev = copy.deepcopy(item)
        start = ev["start"]
        ev["start"] = (pd.Timestamp(start) - pd.Timedelta(hours=LEAD_HOURS)).strftime("%Y-%m-%d %H:%M:%S")
        ev["_locked_evaluation_start"] = start
        out[ev["event_id"]] = ev
    return out


def selected_events() -> dict[str, list[str]]:
    cat = json.loads(CATALOG.read_text(encoding="utf-8"))
    train = [e["event_id"] for e in cat if e["split"] in ("calib", "train_noobs")]
    return {
        "new_train6": train[::TRAIN_EVERY][:6],  # positions 0,12,24,36,48,60
        "new_val2022": [e["event_id"] for e in cat if e["split"] == "val_modelsel"],
        "new_test2024": [e["event_id"] for e in cat if e["split"] == "test_temporal"],
    }


def param_sets(seed: int, n: int) -> list[dict]:
    from src.data.swmm_ensemble import PARAM_RANGES, latin_hypercube_sample
    sets = latin_hypercube_sample(PARAM_RANGES, n, seed)
    for i, ps in enumerate(sets):
        ps["set_id"] = i
    return sets


def rain_pickle(work: Path) -> Path:
    path = work / "rain_series.pkl"
    if not path.exists():
        from src.data.rainfall import load_hourly_rainfall
        rain = load_hourly_rainfall(RAIN_DIR, timestamp_shift_minutes=RAIN_SHIFT_MIN)
        work.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(rain, f)
    return path


# ---------------------------------------------------------------- child: one run
def cmd_one(a) -> int:
    from src.data.swmm_ensemble import _process_worker
    with open(a.rain, "rb") as f:
        rain = pickle.load(f)
    sets = param_sets(a.seed, a.n)
    ev = lead_catalog()[a.event]
    t0 = time.time()
    ev_id, sid, status = _process_worker((str(INP), sets[a.set], ev, rain, str(a.out)))
    print(json.dumps({"event": ev_id, "set": sid, "status": status, "elapsed_s": round(time.time() - t0, 1)}))
    return 0 if status == "ok" else 3


def spawn_one(event: str, set_id: int, seed: int, n: int, out: Path, rain: Path, log: Path):
    cmd = [sys.executable, str(Path(__file__).resolve()), "one", "--event", event, "--set", str(set_id),
           "--seed", str(seed), "--n", str(n), "--out", str(out), "--rain", str(rain)]
    fh = log.open("w", encoding="utf-8")
    p = subprocess.Popen(cmd, cwd=str(PROJECT), stdout=fh, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL,
                         creationflags=CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS)
    return p, fh


# ---------------------------------------------------------------- reproduction check
def cmd_repro(a) -> int:
    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    rain = rain_pickle(scratch)
    for f in (scratch / a.event).glob(f"{a.set:03d}.npz"):
        f.unlink()
    t0 = time.time()
    p, fh = spawn_one(a.event, a.set, ORIG_SEED, ORIG_N, scratch, rain, scratch / f"{a.event}_{a.set:03d}.log")
    rc = p.wait(); fh.close()
    el = time.time() - t0
    new = np.load(scratch / a.event / f"{a.set:03d}.npz", allow_pickle=True)
    old = np.load(ORIG_DIR / a.event / f"{a.set:03d}.npz", allow_pickle=True)
    rep = {"event": a.event, "set": a.set, "rc": rc, "wall_s": round(el, 1)}
    for k in ("node_depth", "link_flow"):
        rep[k] = {"shape_new": list(new[k].shape), "shape_old": list(old[k].shape)}
        if new[k].shape == old[k].shape:
            d = np.abs(new[k].astype(np.float64) - old[k].astype(np.float64))
            rep[k].update(max_abs=float(d.max()), n_diff=int((d > 0).sum()),
                          bit_identical=bool(np.array_equal(new[k], old[k])),
                          allclose_1e6=bool(np.allclose(new[k], old[k], rtol=0, atol=1e-6)))
    for k in ("node_names", "link_names", "param_set"):
        rep[k + "_equal"] = bool(np.array_equal(new[k], old[k]))
    rep["meta_new"] = json.loads(new["meta"][0]); rep["meta_old"] = json.loads(old["meta"][0])
    print(json.dumps(rep, indent=1))
    (scratch / f"repro_{a.event}_{a.set:03d}.json").write_text(json.dumps(rep, indent=1))
    ok = rc == 0 and all(rep[k].get("allclose_1e6") for k in ("node_depth", "link_flow")) \
        and rep["node_names_equal"] and rep["link_names_equal"] and rep["param_set_equal"]
    return 0 if ok else 4


# ---------------------------------------------------------------- full run
def cmd_run(a) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    work = OUT / "_work"; logs = work / "logs"; logs.mkdir(parents=True, exist_ok=True)
    rain = rain_pickle(work)
    groups = selected_events()
    events = [e for g in ("new_train6", "new_val2022", "new_test2024") for e in groups[g]]
    cat = lead_catalog()
    sets = param_sets(NEW_SEED, NEW_N)
    orig = param_sets(ORIG_SEED, ORIG_N)
    from src.data.swmm_ensemble import PARAM_RANGES
    from src.data.ensemble_io import PARAM_KEYS
    manifest = {
        "protocol_id": "paper002_timecorrected_v2",
        "purpose": "Parameter generalisation: new LHS sets, same teacher pipeline",
        "created_at": now_iso(),
        "inp_version": "landcover_strict", "inp_path": str(INP), "inp_sha256": sha256(INP),
        "catalog_path": str(CATALOG), "catalog_sha256": sha256(CATALOG),
        "rain_dir": str(RAIN_DIR.resolve()), "rain_station_id": 401,
        "rainfall_timestamp_shift_minutes": RAIN_SHIFT_MIN,
        "event_specific_lag_optimisation": False,
        "report_lead_hours": LEAD_HOURS, "report_lead_steps": int(round(LEAD_HOURS * 6)),
        "report_interval_minutes": 10,
        "locked_evaluation_start_by_event": {e: cat[e]["_locked_evaluation_start"] for e in events},
        "symmetric_baseline_window": "[event start - 60 min, event start)",
        "event_groups": groups, "train_event_rule": f"catalog-order training events at positions 0,12,24,36,48,60 ([::{TRAIN_EVERY}][:6])",
        "n_events": len(events), "n_sets": NEW_N, "n_total_runs": len(events) * NEW_N,
        "seed": NEW_SEED, "lhs_sampler": "src.data.swmm_ensemble.latin_hypercube_sample",
        "param_ranges": PARAM_RANGES, "param_keys": PARAM_KEYS,
        "param_sets": [{k: ps[k] for k in PARAM_KEYS} for ps in sets],
        "original_ensemble": {"dir": str(ORIG_DIR), "seed": ORIG_SEED, "n_sets": ORIG_N},
        "workers": a.workers, "engine": "pyswmm 2.1.0 / swmm-toolkit 0.17.0 (in-process)",
        "child_creationflags": "CREATE_NO_WINDOW|BELOW_NORMAL_PRIORITY_CLASS",
    }
    mpath = OUT / "run_manifest.json"
    if mpath.exists():
        prior = json.loads(mpath.read_text(encoding="utf-8"))
        for k in ("inp_sha256", "catalog_sha256", "seed", "n_sets", "param_sets", "event_groups"):
            if prior.get(k) != manifest.get(k):
                raise RuntimeError(f"incompatible existing manifest field {k}")
        prior["resumed_at"] = now_iso(); manifest = prior
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    # independence check against the original 50 (exact duplicates impossible by construction, recorded anyway)
    A = np.array([[p[k] for k in PARAM_KEYS] for p in sets]); B = np.array([[p[k] for k in PARAM_KEYS] for p in orig])
    if any((np.abs(B - r).max(1) == 0).any() for r in A):
        raise RuntimeError("new set duplicates an original set")

    # longest events first (better packing)
    dur = {e: (pd.Timestamp(cat[e]["end"]) - pd.Timestamp(cat[e]["start"])).total_seconds() for e in events}
    tasks = [(e, s) for e in sorted(events, key=lambda e: -dur[e]) for s in range(NEW_N)
             if not (OUT / e / f"{s:03d}.npz").exists()]
    print(f"{now_iso()} {len(tasks)} runs to do ({len(events) * NEW_N - len(tasks)} exist), {a.workers} workers", flush=True)
    status_path = work / "run_status.jsonl"
    t_start = time.time(); running = {}; attempts = {}; failed = []; done = 0
    queue = list(tasks)
    while queue or running:
        while queue and len(running) < a.workers:
            e, s = queue.pop(0)
            attempts[(e, s)] = attempts.get((e, s), 0) + 1
            p, fh = spawn_one(e, s, NEW_SEED, NEW_N, OUT, rain, logs / f"{e}_{s:03d}_try{attempts[(e, s)]}.log")
            running[p] = (e, s, fh, time.time())
        time.sleep(1.0)
        for p in [p for p in running if p.poll() is not None]:
            e, s, fh, t0 = running.pop(p); fh.close()
            ok = p.returncode == 0 and (OUT / e / f"{s:03d}.npz").exists()
            rec = {"event": e, "set": s, "rc": p.returncode, "ok": ok, "attempt": attempts[(e, s)],
                   "elapsed_s": round(time.time() - t0, 1), "t": now_iso()}
            with status_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if ok:
                done += 1
            elif attempts[(e, s)] < 2:
                queue.append((e, s))
            else:
                failed.append((e, s))
            if done % 25 == 0 and ok:
                print(f"{now_iso()} done {done}/{len(tasks)} wall {time.time() - t_start:.0f}s", flush=True)
    summ = {"total": len(events) * NEW_N, "executed": len(tasks), "success": done,
            "failed": [list(x) for x in failed], "retried": sum(1 for v in attempts.values() if v > 1),
            "wall_s": round(time.time() - t_start, 1), "completed_at": now_iso(), "output_dir": str(OUT)}
    (OUT / "run_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=1), flush=True)
    return 0 if not failed else 2


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    o = sp.add_parser("one"); o.add_argument("--event", required=True); o.add_argument("--set", type=int, required=True)
    o.add_argument("--seed", type=int, required=True); o.add_argument("--n", type=int, required=True)
    o.add_argument("--out", type=Path, required=True); o.add_argument("--rain", type=Path, required=True)
    r = sp.add_parser("repro"); r.add_argument("--event", required=True); r.add_argument("--set", type=int, required=True)
    r.add_argument("--scratch", default=str(PROJECT / "tmp" / "newparams_repro_20261211"))
    u = sp.add_parser("run"); u.add_argument("--workers", type=int, default=20)
    sp.add_parser("plan")
    a = ap.parse_args()
    if a.cmd == "one":
        return cmd_one(a)
    if a.cmd == "repro":
        return cmd_repro(a)
    if a.cmd == "plan":
        from src.data.ensemble_io import PARAM_KEYS
        print(json.dumps(selected_events(), indent=1))
        for ps in param_sets(NEW_SEED, NEW_N):
            print(ps["set_id"], [round(ps[k], 5) for k in PARAM_KEYS])
        return 0
    return cmd_run(a)


if __name__ == "__main__":
    raise SystemExit(main())
