"""Aggregate Bellinge transfer (decoder-head fine-tuning) + interval-transfer diagnostics over main M8 seeds."""
import json, statistics as st, pathlib
R = pathlib.Path("results/checkpoints_aligned_20261211")
SEEDS = [42, 100, 200, 300, 400, 500, 600, 700]
rows = []
for s in SEEDS:
    d = R / f"main_gated_pnorm_s{s}"
    b = json.load(open(d / "bellinge_retrain.json"))["metrics"]
    it = json.load(open(d / "bellinge_interval_transfer.json"))
    row = {"seed": s}
    for k in ("zero_shot", "adapted", "matched_pretrained", "matched_random"):
        row[f"{k}_NSE"] = b[k]["NSE"]; row[f"{k}_RMSE_cm"] = b[k]["RMSE_cm"]
    row["adapted_minus_zero"] = row["adapted_NSE"] - row["zero_shot_NSE"]
    row["pre_minus_random"] = row["matched_pretrained_NSE"] - row["matched_random_NSE"]
    flat = {k: v for k, v in it.items() if isinstance(v, (int, float))}
    row["interval"] = flat
    rows.append(row)
def ms(key):
    v = [r[key] for r in rows]
    return {"mean": st.mean(v), "sd": st.stdev(v), "min": min(v), "max": max(v), "n": len(v),
            "n_positive": sum(x > 0 for x in v)}
keys = ["zero_shot_NSE", "adapted_NSE", "matched_pretrained_NSE", "matched_random_NSE",
        "zero_shot_RMSE_cm", "adapted_RMSE_cm", "adapted_minus_zero", "pre_minus_random"]
summary = {k: ms(k) for k in keys}
ikeys = sorted(set.intersection(*[set(r["interval"]) for r in rows]))
for k in ikeys:
    v = [r["interval"][k] for r in rows]
    summary["interval." + k] = {"mean": st.mean(v), "sd": st.stdev(v), "min": min(v), "max": max(v), "n": len(v)}
out = {"seeds": SEEDS, "per_seed": rows, "summary": summary}
json.dump(out, open("results/final_aggregate_20261211/bellinge_m8_summary.json", "w"), indent=1)
for k, v in summary.items():
    print(f"{k:45s} mean={v['mean']:.4f} sd={v['sd']:.4f} min={v['min']:.4f} max={v['max']:.4f}" + (f" npos={v['n_positive']}" if 'n_positive' in v else ""))
