"""Independent 2025 evaluation: rainfall file + event selection (no SWMM, no model).

Rule (fixed before any 2025 simulation or prediction is looked at):
  * Source: KMA AWS 401 (Seocho) hourly record for 2025, official portal export
    (paper_007 archive copy, OBS_AWS_TIM_20260612110102). Same product as the 2024 file.
  * Window: the same summer window as the 2024 file (Jun 1 01:00 .. Sep 30 00:00, raw labels).
  * Events: src/data/select_events.detect_events with the original parameters
    (>=10 mm, 6 h dry gap, >=1 h), run on the full 2010-2025 raw record.
    The five 2025 events with the largest totals are taken, which is the rule
    that selected the five 2024 events.
  * Checks (abort on failure):
      (1) the paper_007 2024 export equals the paper_002 2024 summer file for station 401;
      (2) the same code reproduces the five 2024 test events of data/event_catalog.json exactly.

Outputs:
  data/rainfall_raw_2025/  (copies of the paper_002 raw files + AWS_401_2025_summer.csv)
  data/event_catalog_independent2025.json  (five events, split "test_independent2025", ids E201..E205)
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.data.select_events import detect_events, classify_regime  # noqa: E402

RAW_SRC = PROJECT.parent / "paper_002" / "data" / "rainfall"
ARCH = PROJECT.parent / "paper_007_seoul_citywide" / "data" / "hydromet" / "kma_hourly_archive"
F2024 = ARCH / "AWS_401_2024_hourly_OBS_AWS_TIM_20260612110037.csv"
F2025 = ARCH / "AWS_401_2025_hourly_OBS_AWS_TIM_20260612110102.csv"
OUT_RAW = PROJECT / "data" / "rainfall_raw_2025"
OUT_CAT = PROJECT / "data" / "event_catalog_independent2025.json"
COLS = ["stn_id", "stn_name", "datetime", "rain_mm"]


def read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="cp949", header=0, names=COLS)
    df["rain_mm"] = pd.to_numeric(df["rain_mm"], errors="coerce").fillna(0.0).clip(lower=0)
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    return df.dropna(subset=["datetime"])


def series(df: pd.DataFrame) -> pd.Series:
    return df[df.stn_id == 401].set_index("datetime")["rain_mm"].sort_index()


def main() -> None:
    # (1) product equivalence on 2024
    s24_p2 = series(read(RAW_SRC / "AWS_400_401_2024_summer.csv"))
    s24_p7 = series(read(F2024))
    lo, hi = s24_p2.index.min(), s24_p2.index.max()
    a = s24_p2.resample("1h").sum()
    b = s24_p7[(s24_p7.index >= lo) & (s24_p7.index <= hi)].resample("1h").sum().reindex(a.index, fill_value=0.0)
    diff = (a - b).abs()
    print(f"2024 window {lo}..{hi}: max|diff|={diff.max():.3f} mm, total p2={a.sum():.1f} p7={b.sum():.1f}")
    if diff.max() > 1e-6:
        raise SystemExit("ABORT: paper_007 2024 export differs from the paper_002 2024 file")

    # 2025 summer file in the same window and format
    d25 = read(F2025)
    d25 = d25[d25.stn_id == 401]
    w_lo = pd.Timestamp(lo.strftime("2025-%m-%d %H:%M"))
    w_hi = pd.Timestamp(hi.strftime("2025-%m-%d %H:%M"))
    d25 = d25[(d25.datetime >= w_lo) & (d25.datetime <= w_hi)]
    print(f"2025 window {w_lo}..{w_hi}: {len(d25)} rows, total {d25.rain_mm.sum():.1f} mm")

    OUT_RAW.mkdir(parents=True, exist_ok=True)
    for f in sorted(RAW_SRC.glob("AWS_4*.csv")):
        dst = OUT_RAW / f.name
        if not dst.exists():
            shutil.copy2(f, dst)
    out25 = OUT_RAW / "AWS_401_2025_summer.csv"
    tmp = d25.copy()
    tmp["stn_name"] = "서초"
    tmp["datetime"] = tmp["datetime"].dt.strftime("%Y-%m-%d %H:%M")
    tmp["rain_mm"] = tmp["rain_mm"].map(lambda v: f"{v:g}")
    tmp.columns = ["지점", "지점명", "일시", "강수량(mm)"]
    tmp.to_csv(out25, index=False, encoding="cp949")

    # full raw record exactly as select_events.load_aws_files builds it
    frames = []
    for f in sorted(OUT_RAW.glob("*.csv")):
        df = read(f)
        for stn in (401, 400):
            sub = df[df.stn_id == stn]
            if len(sub):
                frames.append(sub[["datetime", "rain_mm"]]); break
    full = (pd.concat(frames).drop_duplicates("datetime").sort_values("datetime")
            .set_index("datetime")["rain_mm"].resample("1h").sum().fillna(0.0))
    events = detect_events(full)
    for e in events:
        e["regime"] = classify_regime(e)

    # (2) reproduce the 2024 test events
    cat = json.loads((PROJECT / "data" / "event_catalog.json").read_text(encoding="utf-8"))
    ref24 = sorted((e["start"], e["end"], round(e["total_mm"], 1)) for e in cat if e["start"] >= "2024-01-01")
    pool24 = sorted([e for e in events if "2024-01-01" <= e["start"] < "2025-01-01"], key=lambda x: x["total_mm"], reverse=True)[:5]
    got24 = sorted((e["start"], e["end"], e["total_mm"]) for e in pool24)
    print("2024 reference:", ref24)
    print("2024 reproduced:", got24)
    if ref24 != got24:
        raise SystemExit("ABORT: selection code does not reproduce the 2024 test events")

    pool25 = [e for e in events if e["start"] >= "2025-01-01"]
    pool25.sort(key=lambda x: x["total_mm"], reverse=True)
    print(f"2025 candidate events: {len(pool25)}")
    for e in pool25:
        print("   ", e)
    sel = sorted(pool25[:5], key=lambda x: x["start"])
    for i, e in enumerate(sel):
        e["split"] = "test_independent2025"
        e["event_id"] = f"E{201 + i}"
    OUT_CAT.write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")
    print("selected:")
    for e in sel:
        print("   ", e)


if __name__ == "__main__":
    main()
