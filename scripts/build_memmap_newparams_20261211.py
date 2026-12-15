"""Parameter generalisation: decode the new-parameter SWMM runs into memmap arrays (same format as
results/memmap_gauge401fix_20261211) and attach the original-set counterpart of
the six training events, copied by index from the existing memmap.

Dataset path is identical to scripts/build_memmap_20261211.py: TimeCorrected
adapter (6 lead steps trimmed) + aligned-rain wrapper + config_gauge401_fix_v1.yaml
(rain_dir, shift 0, T_out 100, T_rain 72). x = node_static | regime | 7 raw params.

Splits in meta.json:
  new_train6, new_val2022, new_test2024  (new sets 0..24)
  orig_train6                            (same 6 events x original sets 0..49)
Original counterparts of new_val2022 / new_test2024 are val_modelsel /
test_temporal of the existing memmap.

  python scripts/build_memmap_newparams_20261211.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np

NEW_ENS = PROJECT / "results/swmm_newparams_20261211"
ORIG_MM = PROJECT / "results/memmap_gauge401fix_20261211"
OUT = PROJECT / "results/memmap_newparams_20261211"


def new_dataset(n_sets: int):
    import yaml
    import src.data.swmm_dataset as legacy
    from src.data.swmm_dataset_timecorrected import TimeCorrectedSWMMGraphDataset
    legacy.SWMMGraphDataset = TimeCorrectedSWMMGraphDataset
    from src.models.aligned_rain import install_aligned_dataset
    install_aligned_dataset(legacy)
    from src.data.rainfall import load_hourly_rainfall
    cfg = yaml.safe_load(open(PROJECT / "configs/config_gauge401_fix_v1.yaml", encoding="utf-8"))
    d, e = cfg["data"], cfg["experiment"]
    rain = load_hourly_rainfall(PROJECT / d["rain_dir"], timestamp_shift_minutes=0)  # as src.train.build_dataloaders
    catalog = json.loads((PROJECT / d["catalog_path"]).read_text(encoding="utf-8"))
    return legacy.SWMMGraphDataset(inp_path=str(PROJECT / d["inp_path"]), ensemble_dir=str(NEW_ENS),
                                   catalog=catalog, rain_series=rain, T_out=e["T_out"],
                                   T_rain=e["T_rain"], n_sets=n_sets)


def main() -> None:
    t0 = time.time()
    man = json.loads((NEW_ENS / "run_manifest.json").read_text(encoding="utf-8"))
    groups = man["event_groups"]; n_new = man["n_sets"]
    new_params = np.array([[ps[k] for k in man["param_keys"]] for ps in man["param_sets"]], dtype=np.float32)
    ds = new_dataset(n_new)
    expect = {(e, s) for g in groups.values() for e in g for s in range(n_new)}
    got = set(map(tuple, ds._index))
    if got != expect:
        raise SystemExit(f"new ensemble incomplete: missing {sorted(expect - got)[:10]} ({len(expect - got)})")

    om = json.loads((ORIG_MM / "meta.json").read_text())
    oidx = {tuple(k): i for i, k in enumerate(om["index"])}
    oy = np.load(ORIG_MM / "y.npy", mmap_mode="r"); ox = np.load(ORIG_MM / "x.npy", mmap_mode="r")
    ora = np.load(ORIG_MM / "rain_aligned.npy", mmap_mode="r"); orn = np.load(ORIG_MM / "rain72.npy", mmap_mode="r")
    odt = np.load(ORIG_MM / "dt.npy", mmap_mode="r")

    # order: new samples grouped by split (catalog order within), then orig_train6
    rows: list[tuple[str, int, str]] = []
    splits: dict[str, list[int]] = {}
    pos = {k: i for i, k in enumerate(ds._index)}
    for g in ("new_train6", "new_val2022", "new_test2024"):
        splits[g] = []
        for e in groups[g]:
            for s in range(n_new):
                splits[g].append(len(rows)); rows.append((e, s, "new"))
    splits["orig_train6"] = []
    for e in groups["new_train6"]:
        for s in range(50):
            splits["orig_train6"].append(len(rows)); rows.append((e, s, "orig"))
    S, N, T, F = len(rows), om["N"], om["T"], om["F"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "DONE").unlink(missing_ok=True)
    y = np.lib.format.open_memmap(OUT / "y.npy", mode="w+", dtype=np.float32, shape=(S, N, T))
    x = np.lib.format.open_memmap(OUT / "x.npy", mode="w+", dtype=np.float32, shape=(S, N, F))
    ra = np.lib.format.open_memmap(OUT / "rain_aligned.npy", mode="w+", dtype=np.float32, shape=(S,) + ora.shape[1:])
    rn = np.lib.format.open_memmap(OUT / "rain72.npy", mode="w+", dtype=np.float32, shape=(S, orn.shape[1]))
    dt = np.lib.format.open_memmap(OUT / "dt.npy", mode="w+", dtype=np.float32, shape=(S,))
    np.save(OUT / "edge_index.npy", np.load(ORIG_MM / "edge_index.npy"))
    np.save(OUT / "edge_attr.npy", np.load(ORIG_MM / "edge_attr.npy"))

    for r, (e, s, src) in enumerate(rows):
        if src == "new":
            d = ds.get(pos[(e, s)])
            y[r] = d.y.numpy(); x[r] = d.x.numpy()
            ra[r] = d.rain_aligned.numpy(); rn[r] = d.rain.numpy()[:, 0]
            dt[r] = float(d.dt_seconds.reshape(-1)[0])
            ds._cache.pop(pos[(e, s)], None)
        else:
            i = oidx[(e, s)]
            y[r] = oy[i]; x[r] = ox[i]; ra[r] = ora[i]; rn[r] = orn[i]; dt[r] = odt[i]
        if r % 50 == 0:
            print(f"{r}/{S} {time.time() - t0:.0f}s", flush=True)
    y.flush(); x.flush(); ra.flush(); rn.flush(); dt.flush()

    # ---------------- sanity checks
    chk: dict = {}
    d0 = ds.get(0)
    chk["edge_index_equal_orig"] = bool(np.array_equal(d0.edge_index.numpy(), np.load(ORIG_MM / "edge_index.npy")))
    chk["edge_attr_equal_orig"] = bool(np.array_equal(d0.edge_attr.numpy(), np.load(ORIG_MM / "edge_attr.npy")))
    max_depth = np.asarray(ox[0, :, 1], dtype=np.float32)
    per_event = {}
    orig_param_sets = np.array([ox[oidx[(groups["new_train6"][0], s)], 0, 7:] for s in range(50)])
    bad = []
    for g in ("new_train6", "new_val2022", "new_test2024"):
        for e in groups[g]:
            o_rows = [oidx[(e, s)] for s in range(50)]
            n_rows = [r for r in splits[g] if rows[r][0] == e]
            yn = np.stack([y[r] for r in n_rows]); yo = np.stack([oy[i] for i in o_rows[::5]])
            rec = {
                "y_new_finite": bool(np.isfinite(yn).all()), "y_new_min": float(yn.min()), "y_new_max": float(yn.max()),
                "y_orig_min": float(yo.min()), "y_orig_max": float(yo.max()),
                "y_new_p99": float(np.percentile(yn, 99)), "y_orig_p99": float(np.percentile(yo, 99)),
                "y_new_mean_cm": float(yn.mean() * 100), "y_orig_mean_cm": float(yo.mean() * 100),
                "frac_new_above_maxdepth_1cm": float((yn > max_depth[None, :, None] + 0.01).mean()),
                "frac_orig_above_maxdepth_1cm": float((yo > max_depth[None, :, None] + 0.01).mean()),
                "rain_aligned_identical": all(np.array_equal(ra[r], ora[o_rows[0]]) for r in n_rows),
                "rain72_identical": all(np.array_equal(rn[r], orn[o_rows[0]]) for r in n_rows),
                "dt_identical": all(float(dt[r]) == float(odt[o_rows[0]]) for r in n_rows),
                "x_static_regime_identical": all(np.array_equal(x[r][:, :7], ox[o_rows[0]][:, :7]) for r in n_rows),
                "x_params_equal_new_set": all(np.array_equal(x[r][:, 7:], np.broadcast_to(new_params[rows[r][1]], (N, 7)))
                                              for r in n_rows),
                "x_params_differ_from_all_orig": all(not (np.abs(orig_param_sets - x[r][0, 7:]).max(1) == 0).any()
                                                     for r in n_rows),
            }
            per_event[e] = rec
            if not (rec["y_new_finite"] and rec["y_new_min"] >= -1e-6 and rec["rain_aligned_identical"]
                    and rec["rain72_identical"] and rec["dt_identical"] and rec["x_static_regime_identical"]
                    and rec["x_params_equal_new_set"] and rec["x_params_differ_from_all_orig"]):
                bad.append(e)
    # orig_train6 copy check
    chk["orig_train6_copy_exact"] = all(np.array_equal(y[r], oy[oidx[rows[r][:2]]]) and np.array_equal(x[r], ox[oidx[rows[r][:2]]])
                                        for r in splits["orig_train6"][::7])
    chk["per_event"] = per_event; chk["failed_events"] = bad
    chk["all_pass"] = not bad and chk["orig_train6_copy_exact"] and chk["edge_index_equal_orig"] and chk["edge_attr_equal_orig"]
    meta = {"S": S, "N": N, "T": T, "F": F, "index": [[e, s] for e, s, _ in rows], "source": [src for *_, src in rows],
            "splits": splits, "config": "configs/config_gauge401_fix_v1.yaml", "ensemble_dir": str(NEW_ENS),
            "orig_memmap": str(ORIG_MM), "orig_counterpart_split": {"new_train6": "orig_train6 (this memmap)",
                                                                     "new_val2022": "val_modelsel (orig memmap)",
                                                                     "new_test2024": "test_temporal (orig memmap)"},
            "new_param_sets": new_params.tolist(), "param_keys": man["param_keys"], "lhs_seed": man["seed"],
            "note": "y in metres; x = node_static|regime|7 raw params (float32, no normalisation, as original); "
                    "set_id in index refers to the new LHS (seed 20261211) for source=new, original LHS (seed 42) for source=orig"}
    (OUT / "meta.json").write_text(json.dumps(meta))
    (OUT / "sanity_checks.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps({k: v for k, v in chk.items() if k != "per_event"}, indent=1))
    for e, r in per_event.items():
        print(e, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    if not chk["all_pass"]:
        raise SystemExit("SANITY CHECK FAILED")
    (OUT / "DONE").write_text(f"{S} samples in {time.time() - t0:.0f}s")
    print("done", flush=True)


if __name__ == "__main__":
    main()
