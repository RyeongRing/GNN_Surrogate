"""Extend the immutable corrected rainfall mirror; never write to raw rainfall.

Run with the same pandas environment as prepare_timecorrected_rainfall_v2.py.
Existing destinations are verified, never overwritten.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path

import pandas as pd

from prepare_timecorrected_rainfall_v2 import sha256

PROJECT = Path(__file__).resolve().parents[1]
ORIGINAL = PROJECT / "data/rainfall_timecorrected_v2"
RAW_2025 = PROJECT / "data/rainfall_raw_2025/AWS_401_2025_summer.csv"
OUT = PROJECT / "data/rainfall_timecorrected_v2_plus2025"


def transform(source: Path) -> bytes:
    """Exact read/shift/write operations of prepare_timecorrected_rainfall_v2.main."""
    frame = pd.read_csv(source, encoding="cp949", header=0,
                        names=["stn_id", "stn_name", "datetime", "rain_mm"])
    frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce")
    if frame["datetime"].isna().any():
        raise ValueError(f"Invalid timestamps in {source}")
    frame["datetime"] = frame["datetime"] + pd.Timedelta(minutes=-60)
    destination = io.BytesIO()
    frame.to_csv(destination, index=False, encoding="cp949",
                 date_format="%Y-%m-%d %H:%M:%S")
    return destination.getvalue()


def main() -> None:
    manifest = json.loads((ORIGINAL / "rainfall_transform_manifest.json").read_text(encoding="utf-8"))
    if manifest["timestamp_shift_minutes"] != -60 or manifest["event_specific_lag_optimisation"] is not False:
        raise RuntimeError("Original rainfall protocol mismatch")
    for record in manifest["files"]:
        if sha256(ORIGINAL / record["name"]) != record["output_sha256"]:
            raise RuntimeError(f"Original rainfall hash mismatch: {record['name']}")
    gate_name = "AWS_400_401_2024_summer.csv"
    raw_gate = PROJECT.parent / "paper_002/data/rainfall" / gate_name
    digest = hashlib.sha256(transform(raw_gate)).hexdigest().upper()
    if digest != sha256(ORIGINAL / gate_name):
        raise RuntimeError(f"2024 byte-identity gate failed: {digest}")
    print(f"2024 byte-identity gate PASS: {digest}", flush=True)
    before = sha256(RAW_2025)
    shifted = transform(RAW_2025)
    if sha256(RAW_2025) != before:
        raise RuntimeError("Raw 2025 rainfall changed during reading")
    shifted_hash = hashlib.sha256(shifted).hexdigest().upper()
    sources = [p for p in ORIGINAL.rglob("*") if p.is_file()]
    destinations = [(p, OUT / p.relative_to(ORIGINAL)) for p in sources]
    new_path = OUT / RAW_2025.name
    expected = {dst.relative_to(OUT) for _, dst in destinations} | {Path(RAW_2025.name)}
    if OUT.exists():
        extra = {p.relative_to(OUT) for p in OUT.rglob("*") if p.is_file()} - expected
        if extra:
            raise RuntimeError(f"Unexpected files in destination: {sorted(map(str, extra))}")
    # Preflight all existing files before copying anything.
    for src, dst in destinations:
        if dst.exists() and sha256(src) != sha256(dst):
            raise RuntimeError(f"Refusing to overwrite a different existing file: {dst}")
    if new_path.exists() and sha256(new_path) != shifted_hash:
        raise RuntimeError(f"Refusing to overwrite a different existing file: {new_path}")
    for src, dst in destinations:
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        if sha256(src) != sha256(dst):
            raise RuntimeError(f"Copy verification failed: {dst}")
    if not new_path.exists():
        new_path.write_bytes(shifted)
    if sha256(new_path) != shifted_hash:
        raise RuntimeError("Corrected 2025 write verification failed")
    print(json.dumps({"output": str(OUT), "copied_original_files": len(sources),
                      "raw_2025_sha256": before, "corrected_2025_sha256": shifted_hash,
                      "pandas_version": pd.__version__, "shift_minutes": -60}, indent=2))


if __name__ == "__main__":
    main()
