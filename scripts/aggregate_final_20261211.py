"""Read-only aggregation of Amendment-5 ensembles; never imports model code.

Only --split val_modelsel is suitable during model selection. Temporal values
require --split test_temporal --final. The JSON projector skips unrequested
branches without decoding their values (including temporal branches).

Outputs default to results/final_aggregate_20261211/; --out overrides this.
Reports include exact-key tbd_fill JSON/Markdown, ordered table rows and
placeholder coverage. Only reports are written; no inference is performed.
Standard library only; compatible with either project Python environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
PROJECT = Path(__file__).resolve().parents[1]
CHECKPOINTS = PROJECT / "results/checkpoints_aligned_20261211"
NEWPARAMS = PROJECT / "results/newparams_eval_20261211"
OUTPUT = PROJECT / "results/final_aggregate_20261211"
DESIGN = {
    "main": ("main_gated_pnorm", (42, 100, 200, 300, 400, 500, 600, 700)),
    "legacy": ("main_legacy", (42, 100, 200, 300, 400)),
    "nocont": ("nocont_gated_pnorm", (42, 100, 200)),
    "gcn": ("gcn_gated_pnorm", (42, 100, 200)),
    "gated_raw": ("main_gated", (42,)),
}
# Two-sided 95% Student-t critical values, df 1..7. The fixed design has at
# most eight ensemble seeds. No normal approximation or scipy/model import.
T975 = (None, 12.706204736432095, 4.302652729696142,
        3.182446305284263, 2.776445105197799, 2.570581835636314,
        2.446911851144969, 2.364624251592784)
WARNINGS = []


def warn(message):
    WARNINGS.append(message)
    print("WARNING: " + message, file=sys.stderr)


class ProjectedJSON:
    """Stream a JSON object, decoding only whitelisted branches.

    A selection is a mapping of allowed keys to a nested selection or None
    (decode that whole allowed value). Unselected values are scanned only for
    JSON boundaries, never converted to Python numbers/objects. This also
    avoids accidentally aggregating another split from a final-result file.
    """
    def __init__(self, stream):
        self.stream = stream
        self.ch = stream.read(1)

    def advance(self):
        self.ch = self.stream.read(1)

    def whitespace(self):
        while self.ch and self.ch.isspace():
            self.advance()

    def take(self, capture):
        self.whitespace()
        chunks = [] if capture else None
        stack = []
        quoted = escaped = False
        while self.ch:
            ch = self.ch
            if not quoted and not stack and ch in ",}":
                break
            if capture:
                chunks.append(ch)
            self.advance()
            if quoted:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    quoted = False
            elif ch == '"':
                quoted = True
            elif ch in "{[":
                stack.append(ch)
            elif ch in "}]":
                if not stack or (stack.pop(), ch) not in (("{", "}"), ("[", "]")):
                    raise ValueError("unbalanced JSON value")
        if quoted or stack:
            raise ValueError("truncated JSON value")
        return json.loads("".join(chunks)) if capture else None

    def key(self):
        self.whitespace()
        if self.ch != '"':
            raise ValueError("expected JSON object key")
        chunks = ['"']
        self.advance()
        escaped = False
        while self.ch:
            ch = self.ch
            chunks.append(ch)
            self.advance()
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                return json.loads("".join(chunks))
        raise ValueError("truncated JSON key")

    def object(self, selection):
        self.whitespace()
        if self.ch != "{":
            raise ValueError("expected JSON object")
        self.advance()
        out = {}
        seen = set()
        self.whitespace()
        while self.ch != "}":
            key = self.key()
            if key in seen:
                raise ValueError("duplicate JSON key: " + key)
            seen.add(key)
            self.whitespace()
            if self.ch != ":":
                raise ValueError("expected colon")
            self.advance()
            if key in selection:
                nested = selection[key]
                out[key] = self.take(True) if nested is None else self.object(nested)
            else:
                self.take(False)
            self.whitespace()
            if self.ch == "}":
                break
            if self.ch != ",":
                raise ValueError("expected comma")
            self.advance()
        self.advance()
        return out


def load_selected(path, selection):
    try:
        with path.open(encoding="utf-8-sig") as stream:
            reader = ProjectedJSON(stream)
            result = reader.object(selection)
            reader.whitespace()
            if reader.ch:
                raise ValueError("trailing JSON content")
            return result
    except (OSError, ValueError, RecursionError) as exc:
        warn(f"{relative(path)}: unreadable/incomplete JSON ({exc}); skipped")
        return None


def relative(path):
    return path.relative_to(PROJECT).as_posix()


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def scalars(block, prefix=""):
    """Flatten numeric scalar leaves; events are separate sampling units."""
    out = {}
    for key, value in block.items():
        if key.startswith("per_event") or key in ("paired_by_event", "per_set"):
            continue
        name = prefix + key
        if isinstance(value, dict):
            out.update(scalars(value, name + "."))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = value
    return out


def describe(by_seed):
    valid = {str(s): float(v) for s, v in by_seed.items() if finite(v)}
    values = list(valid.values())
    return {"n": len(values), "mean": statistics.mean(values) if values else None,
            "sd": statistics.stdev(values) if len(values) >= 2 else None,
            "values_by_seed": valid,
            "nonfinite_or_missing_seeds": sorted(int(s) for s in by_seed if str(s) not in valid)}


def summarize(rows, seeds=None):
    seeds = sorted(rows) if seeds is None else sorted(set(seeds) & set(rows))
    keys = sorted({key for s in seeds for key in rows[s]})
    return {key: describe({s: rows[s].get(key) for s in seeds}) for key in keys}


def direction(metric):
    """Descriptive/target-only quantities deliberately have no win count."""
    leaf = metric.rsplit(".", 1)[-1]
    if metric.startswith("newparams.") and ".delta_new_minus_orig." in metric:
        return None
    if leaf == "peak_rel_err_median":
        return "closer_to_zero"
    if leaf in ("PICR_90", "picr"):
        return "closer_to_0.90"
    if leaf in {"NSE", "dynamics_only_nse", "traj_nse_median", "traj_nse_p25", "traj_nse_p75",
                "traj_frac_nse_gt0", "peak_timing_within_30min", "corr", "skill",
                "pooled_nse_mean", "pooled_nse_min", "traj_median_mean"}:
        return "higher"
    if leaf in {"RMSE_cm", "MAE_cm", "PICR_width_cm", "peak_abs_rel_err_median",
                "peak_abs_timing_err_min_median", "false_wet_gt5cm_on_dry"} or leaf.startswith(("violation_pct", "residual_abs")):
        return "lower"
    return None


def paired(left, right):
    common = sorted(set(left) & set(right))
    keys = sorted({k for s in common for k in set(left[s]) | set(right[s])})
    metrics = {}
    for key in keys:
        seeds = [s for s in common if finite(left[s].get(key)) and finite(right[s].get(key))]
        delta = {s: left[s][key] - right[s][key] for s in seeds}
        result = describe(delta)
        n = result["n"]
        result["ci95_t"] = None
        if n >= 2:
            half = T975[n - 1] * result["sd"] / math.sqrt(n)
            result["ci95_t"] = [result["mean"] - half, result["mean"] + half]
        rule = direction(key)
        wins = ties = None
        if rule:
            def score(v):
                return v if rule == "higher" else (-v if rule == "lower" else -abs(v - (0.9 if rule == "closer_to_0.90" else 0.0)))
            comparisons = [score(left[s][key]) - score(right[s][key]) for s in seeds]
            wins = sum(v > 0 for v in comparisons)
            ties = sum(v == 0 for v in comparisons)
        result.update(direction=rule, main_better_count=wins, ties=ties, paired_seeds=seeds,
                      excluded_seeds=sorted(set(common) - set(seeds)))
        metrics[key] = result
    return {"common_seeds": common, "n_common_seeds": len(common), "metrics": metrics,
            "inference_note": "Descriptive t intervals across paired ensemble seeds; no significance claim for n=3 ablations."}


def event_comparison(main, legacy, bootstrap_seed, bootstrap_reps):
    common = sorted(set(main) & set(legacy))
    candidates = sorted({e for s in common for arm in (main, legacy)
                         for e in arm[s].get("per_event_traj_nse_median", {})})
    events, excluded = [], []
    for event in candidates:
        if not all(finite(arm[s].get("per_event_traj_nse_median", {}).get(event))
                   for arm in (main, legacy) for s in common):
            excluded.append(event)
            continue
        a = statistics.mean(main[s]["per_event_traj_nse_median"][event] for s in common)
        b = statistics.mean(legacy[s]["per_event_traj_nse_median"][event] for s in common)
        events.append({"event": event, "n_seeds": len(common), "main": a, "legacy": b, "main_minus_legacy": a - b})
    diffs = [r["main_minus_legacy"] for r in events]
    ci = None
    if len(diffs) >= 2:
        rng = random.Random(bootstrap_seed)
        draws = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(bootstrap_reps))
        def quantile(q):
            x = (len(draws) - 1) * q
            lo, hi = math.floor(x), math.ceil(x)
            return draws[lo] + (draws[hi] - draws[lo]) * (x - lo)
        ci = [quantile(0.025), quantile(0.975)]
    return {"common_seeds": common, "events": events, "excluded_events": excluded,
            "n_events": len(events), "mean_difference": statistics.mean(diffs) if diffs else None,
            "bootstrap_ci95": ci, "bootstrap_seed": bootstrap_seed, "bootstrap_reps": bootstrap_reps,
            "n_events_main_better": sum(d > 0 for d in diffs),
            "method": "Paired mean over the same ensemble seeds within each event, then equal-weight percentile bootstrap over events only; conditional on observed seeds. Incomplete/nonfinite events excluded. No node/time resampling."}


def validate_metadata(data, directory, source):
    if "n_members" in data and data["n_members"] != 5:
        warn(f"{source}: n_members != 5; skipped")
        return False
    name = data.get("dir", data.get("directory"))
    if name is not None and str(name).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] != directory.name:
        warn(f"{source}: ensemble directory metadata mismatch; skipped")
        return False
    return True


def add_ratios(block):
    for role in ("new", "orig"):
        for pe in block.get(role, {}).get("param_effect", {}).values():
            if not isinstance(pe, dict):
                continue
            teacher, model = pe.get("teacher_sd_cm"), pe.get("model_sd_cm")
            pe["sd_ratio"] = model / teacher if finite(teacher) and teacher > 0 and finite(model) else None


def discover(split):
    runs = {arm: {} for arm in DESIGN}
    groups = ("train6", "val2022") if split == "val_modelsel" else ("test2024",)
    expected = {f"{prefix}_s{s}" for prefix, seeds in DESIGN.values() for s in seeds}
    if CHECKPOINTS.exists():
        for directory in sorted(CHECKPOINTS.iterdir()):
            if directory.is_dir() and directory.name not in expected:
                warn(f"{directory.name}: outside Amendment-5 design; skipped")
    for arm, (prefix, seeds) in DESIGN.items():
        for seed in seeds:
            directory = CHECKPOINTS / f"{prefix}_s{seed}"
            missing = [f"DONE_{i:02d}" for i in range(5) if not (directory / f"DONE_{i:02d}").is_file()]
            if not (directory / "eval.json").is_file():
                missing.append("eval.json")
            if missing:
                warn(f"{directory.name}: missing {', '.join(missing)}; skipped")
                continue
            if len(list(directory.glob("DONE_0?"))) != 5:
                warn(f"{directory.name}: expected exactly five DONE_0? files; skipped")
                continue
            source = directory / "eval.json"
            data = load_selected(source, {"dir": None, "n_members": None, split: None})
            if data is None or not validate_metadata(data, directory, relative(source)):
                continue
            if not isinstance(data.get(split), dict) or not data[split]:
                warn(f"{directory.name}: {split} missing/empty; skipped")
                continue
            record = {"directory": relative(directory), "eval_source": relative(source),
                      "evaluation": data[split], "continuity": {}, "newparams": {}, "newparam_sources": {},
                      "selected_input_sha256": {relative(source): hashlib.sha256(
                          json.dumps(clean(data), sort_keys=True).encode("utf-8")).hexdigest()}}
            record["trajectory_diagnostics"] = {}
            traj = directory / f"traj_diag_{split}.json"
            if traj.is_file():
                diag = load_selected(traj, {key: None for key in
                    ("schema_version", "directory", "split", "source_npz", "per_event", "per_quartile", "unavailable")})
                if diag is not None and validate_metadata(diag, directory, relative(traj)):
                    npz = directory / f"pertraj_{split}.npz"
                    stamp = diag.get("source_npz", {})
                    valid = (diag.get("schema_version") == 1 and diag.get("split") == split
                             and isinstance(diag.get("per_event"), dict)
                             and isinstance(diag.get("per_quartile"), dict)
                             and stamp.get("name") == npz.name and npz.is_file())
                    if valid:
                        stat = npz.stat()
                        valid = (stamp.get("size_bytes"), stamp.get("mtime_ns")) == (stat.st_size, stat.st_mtime_ns)
                    if valid:
                        record["trajectory_diagnostics"] = diag
                        record["selected_input_sha256"][relative(traj)] = hashlib.sha256(
                            json.dumps(clean(diag), sort_keys=True).encode("utf-8")).hexdigest()
                    else:
                        warn(f"{relative(traj)}: split/schema/source stamp mismatch; regenerate diagnostics; skipped")
            cont = directory / "continuity_diag.json"
            if cont.exists():
                diag = load_selected(cont, {"directory": None, "splits": {split: None}})
                if diag is not None and validate_metadata(diag, directory, relative(cont)):
                    record["selected_input_sha256"][relative(cont)] = hashlib.sha256(
                        json.dumps(clean(diag), sort_keys=True).encode("utf-8")).hexdigest()
                    record["continuity"] = diag.get("splits", {}).get(split, {})
                    if not record["continuity"]:
                        warn(f"{relative(cont)}: no {split} continuity metrics")
            newdir = NEWPARAMS / f"{CHECKPOINTS.name}__{directory.name}"
            files = sorted(newdir.glob("eval_newparams*.json"))
            preferred = "eval_newparams.json" if split == "val_modelsel" else "eval_newparams_final.json"
            files.sort(key=lambda p: (p.name != preferred, p.name))
            for path in files:
                block = load_selected(path, {"dir": None, "n_members": None, **{g: None for g in groups}})
                if block is None or not validate_metadata(block, directory, relative(path)):
                    continue
                for group in groups:
                    if not isinstance(block.get(group), dict) or not block[group]:
                        continue
                    if group in record["newparams"]:
                        warn(f"{relative(path)}: duplicate {group}; using {record['newparam_sources'][group]}")
                        continue
                    value = block[group]
                    expected_splits = {"train6": ("new_train6", "orig_train6"),
                                       "val2022": ("new_val2022", "val_modelsel"),
                                       "test2024": ("new_test2024", "test_temporal")}[group]
                    if any(not isinstance(value.get(role), dict) or value[role].get("split") != target
                           for role, target in zip(("new", "orig"), expected_splits)):
                        warn(f"{relative(path)}: {group} role/split mismatch; skipped")
                        continue
                    add_ratios(value)
                    record["newparams"][group] = value
                    record["newparam_sources"][group] = relative(path)
                    record["selected_input_sha256"][relative(path) + "::" + group] = hashlib.sha256(
                        json.dumps(clean(value), sort_keys=True).encode("utf-8")).hexdigest()
            record["metrics"] = scalars(record["evaluation"])
            record["metrics"].update(scalars(record["continuity"], "continuity."))
            record["metrics"].update(scalars(record["newparams"], "newparams."))
            bad = [k for k, v in record["metrics"].items() if not finite(v)]
            if bad:
                warn(f"{directory.name}: nonfinite metrics excluded individually: {', '.join(bad)}")
            runs[arm][seed] = record
    return runs


def aggregate(runs, split, bootstrap_seed, bootstrap_reps):
    rows = {arm: {s: r["metrics"] for s, r in seeds.items()} for arm, seeds in runs.items()}
    arms = {arm: {"expected_seeds": list(DESIGN[arm][1]), "included_seeds": sorted(seeds),
                  "n_seeds": len(seeds), "metrics": summarize(rows[arm]),
                  "per_seed": seeds} for arm, seeds in runs.items()}
    paired_results = {f"main_minus_{other}": paired(rows["main"], rows[other]) for other in ("legacy", "nocont", "gcn")}
    legacy_common = sorted(set(rows["main"]) & set(rows["legacy"]))
    ablation_common = sorted(set(rows["main"]) & set(rows["nocont"]) & set(rows["gcn"]))
    subsets = {
        "traj_shared": {"seeds": legacy_common, "arms": {a: summarize(rows[a], legacy_common) for a in ("main", "legacy")}},
        "ablation_shared": {"seeds": ablation_common, "arms": {a: summarize(rows[a], ablation_common) for a in ("main", "nocont", "gcn")}},
    }
    decomposition = []
    previous = None
    for arm in ("legacy", "gated_raw", "main"):
        current = rows[arm].get(42)
        decomposition.append({"arm": arm, "seed": 42, "available": current is not None,
                              "metrics": current or {},
                              "delta_from_previous": {k: current[k] - previous[k] for k in current.keys() & previous.keys()
                                                      if finite(current[k]) and finite(previous[k])}
                              if previous is not None and current is not None else {}})
        previous = current
    return {"schema_version": 2, "split": split, "year": 2022 if split == "val_modelsel" else 2024,
            "design": "reports/retrain_preregistration_20261211.md Amendment 5",
            "notes": ["Every ensemble must have DONE_00..04 and eval.json; no checkpoints or arrays are loaded.",
                      "SD is sample SD (ddof=1); SD and t CI are null for n<2, never reported as zero.",
                      "All-arm summaries use available planned seeds. Manuscript comparisons use the explicitly recorded shared subsets.",
                      "Scalar units follow input JSON; fractions become percent only in manuscript cells.",
                      "PICR wins mean closer to nominal 0.90; signed peak bias wins mean closer to zero. Descriptive metrics have null win counts.",
                      "Interval width is lower-is-better descriptively; interpret together with coverage.",
                      "Continuity is an auxiliary training-consistent diagnostic, not evidence of mass conservation.",
                      "Missing cells are MISSING with reasons; manuscript seed-count captions must be updated until all planned seeds finish.",
                      "Parameter SD ratio is model_sd_cm / teacher_sd_cm within each seed, then summarized over seeds.",
                      "New-parameter files are linked only through the exact checkpoint parent__directory; pilots are excluded."],
            "arms": arms, "paired_differences": paired_results, "manuscript_subsets": subsets,
            "event_main_vs_legacy": event_comparison(
                {s: r["evaluation"] for s, r in runs["main"].items()},
                {s: r["evaluation"] for s, r in runs["legacy"].items()}, bootstrap_seed, bootstrap_reps),
            "decomposition_seed42": decomposition}


def fmt(value, digits=3, scale=1):
    return f"{value * scale:.{digits}f}" if finite(value) else "---"


def cell(summary, key, digits=3, scale=1, mean_only=False):
    metric = summary.get(key, {})
    mean, sd = metric.get("mean"), metric.get("sd")
    if not finite(mean):
        return "---"
    if mean_only:
        return fmt(mean, digits, scale)
    return "$" + fmt(mean, digits, scale) + r"\pm " + fmt(sd, digits, scale) + "$"


def escape(text):
    return str(text).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


YEARS = {"val_modelsel": "2022", "test_temporal": "2024"}


def braced(text, start):
    """Return a balanced TeX argument and its exclusive end (nested PICR_{90})."""
    depth = 0
    for pos in range(start, len(text)):
        if pos and text[pos - 1] == "\\":
            continue
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:pos], pos + 1
    raise ValueError("Unbalanced manuscript argument")


def placeholders(text):
    for match in re.finditer(r"\\tbd\s*\{", text):
        key, end = braced(text, match.end() - 1)
        # Ignore the macro definition and literal examples such as \\verb|\\tbd{}|.
        if ";" in key:
            yield match.start(), end, key


def tex_parts(text, delimiter):
    """Split only at top level, preserving & and line breaks inside macros."""
    parts, start, depth, pos = [], 0, 0, 0
    while pos < len(text):
        if depth == 0 and text.startswith(delimiter, pos):
            parts.append(text[start:pos])
            pos += len(delimiter)
            start = pos
            continue
        if text[pos] == "\\" and pos + 1 < len(text) and text[pos + 1] in "{}%&":
            pos += 2
            continue
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    parts.append(text[start:])
    return parts


def manuscript_inventory(sources):
    """Read-only source of truth for exact keys, duplicate occurrences and row order."""
    inventory, tables, fingerprints = [], {}, {}
    for path in sources:
        source = str(path)
        raw = path.read_text(encoding="utf-8-sig")
        fingerprints[source] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        text = re.sub(r"(?m)(?<!\\)%[^\n]*", lambda m: " " * len(m[0]), raw)
        spans = []
        for match in re.finditer(r"\\begin\{(table\*?|longtable)\}.*?\\end\{\1\}", text, re.S):
            block = match[0]
            labels = re.findall(r"\\label\{(tab:[^}]+)\}", block)
            if not labels:
                continue
            label = labels[0]
            table = {"source": source, "aliases": labels[1:], "rows": []}
            tables[label] = table
            spans.append((match.start(), match.end(), label))
            begin = re.search(r"\\begin\{(?:tabular\*?|longtable)\}(?:\[[^]]*\])?\s*\{", block)
            if begin:
                _, end = braced(block, begin.end() - 1)
                body = re.split(r"\\end\{(?:tabular\*?|longtable)\}", block[end:])[0]
                for row in tex_parts(body, r"\\"):
                    row = re.sub(r"\\(?:toprule|midrule|bottomrule|endfirsthead|endhead|endfoot|endlastfoot)\b", "", row).strip()
                    if list(placeholders(row)):
                        cells = tex_parts(row, "&")
                        table["rows"].append({"template": row, "keys": [k for _, _, k in placeholders(row)],
                                              "placeholder_cells": [{"column": column, "argument": key}
                                                                    for column, cell_text in enumerate(cells)
                                                                    for _, _, key in placeholders(cell_text)]})
        for start, end, key in placeholders(text):
            label = next((label for lo, hi, label in spans if lo <= start < hi), None)
            inventory.append({"argument": key, "source": source,
                              "line": text.count("\n", 0, start) + 1, "table": label})
    return inventory, tables, fingerprints


def metric_spec(statistic):
    """Translate manuscript terminology to existing JSON fields; never guess values."""
    s = statistic.lower()
    if "primary violation" in s:
        return "continuity.violation_pct_mean_over_events", 1, 1
    if "secondary violation" in s:
        return "continuity.secondary.violation_pct_mean_over_events", 1, 1
    if "computable" in s:
        return "traj_frac_computable", 1, 100
    if "sst" in s:
        return "between_traj_share_sst", 1, 100
    if "pooled nse" in s:
        return "NSE", 3, 1
    if "trajectory nse" in s or "traj. nse" in s:
        return "traj_nse_median", 3, 1
    if "dynamics" in s or "dyn.-only" in s:
        return "dynamics_only_nse", 3, 1
    if "positive nse" in s:
        return "traj_frac_nse_gt0", 1, 100
    if "within 30 min" in s:
        return "peak_timing_within_30min", 1, 100
    if "timing" in s:
        return "peak_abs_timing_err_min_median", 1, 1
    if "absolute relative peak" in s or "abs. rel. peak" in s:
        return "peak_abs_rel_err_median", 1, 100
    if "relative peak" in s:
        return "peak_rel_err_median", 1, 100
    if "false-wet" in s:
        return "false_wet_gt5cm_on_dry", 1, 100
    if "rmse" in s:
        return "RMSE_cm", 2, 1
    if "mae" in s:
        return "MAE_cm", 2, 1
    if "picr" in s:
        return "PICR_90", 3, 1
    return None


def arm_name(text):
    name = text.lower().strip()
    for token, arm in (("gated-raw", "gated_raw"), ("nocont", "nocont"),
                       ("gcn", "gcn"), ("l5", "legacy"), ("legacy", "legacy"), ("main", "main")):
        if name.startswith(token):
            return arm
    return None


def missing(reason, matched=True, **extra):
    return dict(status="MISSING", value="MISSING", reason=reason, matched=matched, **extra)


def result_cell(summary, digits=3, scale=1, with_sd=False):
    """Expose partial means while keeping undefined SD explicitly MISSING."""
    if not finite(summary.get("mean")):
        return missing("No finite values from eligible completed seeds", summary=summary)
    value = fmt(summary["mean"], digits, scale)
    if with_sd:
        if not finite(summary.get("sd")):
            return missing("Sample SD requires at least two finite seeds", summary=summary,
                           partial_value=value, partial_latex="$" + value + r"\pm\mathrm{MISSING}$")
        value = "$" + value + r"\pm " + fmt(summary["sd"], digits, scale) + "$"
    return dict(status="OK", value=value, matched=True, reason=None, summary=summary,
                scale=scale)


def join_cells(cells, separator=" / "):
    ok = all(c["status"] == "OK" for c in cells)
    return dict(status="OK" if ok else "MISSING", matched=all(c["matched"] for c in cells),
                value=separator.join(c.get("partial_latex", c["value"]) for c in cells),
                reason="; ".join(dict.fromkeys(c["reason"] for c in cells if c.get("reason"))) or None,
                components=cells)


def resolve_parameter_detail(parts, report):
    """Supplement S14: distinguish per-set summaries from pooled subset metrics."""
    row, stat = parts[2], parts[-1]
    s = stat.lower()
    token = re.search(r"\bG[123]\b", row if not row.isdigit() else stat)
    group = {"G1": "train6", "G2": "val2022", "G3": "test2024"}.get(token[0]) if token else (
        "val2022" if report["split"] == "val_modelsel" else "test2024")
    if (group == "test2024") != (report["split"] == "test_temporal"):
        return missing("Unrequested parameter group; only " + report["split"] + " is loaded", unrequested_split=True)
    records = report["arms"]["main"]["per_seed"]
    blocks = {seed: rec["newparams"].get(group, {}) for seed, rec in records.items()}
    role = "orig_sets_reference" if "Original" in row else "new_sets"
    details = {seed: block.get("distance_edge_report", {}).get(role, {}) for seed, block in blocks.items()}
    def scalar(getter, digits=3):
        values = {}
        for seed, detail in details.items():
            try:
                values[seed] = getter(detail)
            except (KeyError, TypeError, ValueError, statistics.StatisticsError):
                values[seed] = None
        return result_cell(describe(values), digits)
    if "/ Near" in row or "/ Middle" in row or "/ Far" in row:
        if s in ("distance range", "sets"):
            return missing("Per-set distances exist, but exact tercile boundaries/tie policy are absent from eval JSON")
        return missing("Per-set NSE/medians do not determine pooled tercile NSE or trajectory medians; pooled SSE/SST and trajectories are absent")
    if "decrease" in s or "criterion met" in s or "picr new / original" in s:
        def difference(metric):
            return describe({seed: block.get("orig", {}).get(metric) - block.get("new", {}).get(metric)
                             if finite(block.get("orig", {}).get(metric)) and finite(block.get("new", {}).get(metric)) else None
                             for seed, block in blocks.items()})
        if "criterion" in s:
            scores = [difference(k) for k in ("NSE", "traj_nse_median")]
            if not all(finite(v["mean"]) for v in scores):
                return missing("Adequacy requires paired new/original pooled and trajectory NSE", summaries=scores)
            return dict(status="OK", value="Yes" if all(v["mean"] <= 0.05 for v in scores) else "No",
                        matched=True, reason=None, summaries=scores)
        if "picr" in s:
            return join_cells([result_cell(describe({seed: block.get(role, {}).get("PICR_90")
                                                     for seed, block in blocks.items()})) for role in ("new", "orig")])
        return result_cell(difference("NSE" if "pooled" in s else "traj_nse_median"))
    if row.isdigit():
        if "distance" in s:
            return scalar(lambda d: d["per_set"][row]["nn_dist"])
        if "pooled / traj." in s:
            return join_cells([scalar(lambda d, field=field: d["per_set"][row][field])
                               for field in ("pooled_nse", "traj_nse_median")])
        if "rmse" in s:
            return scalar(lambda d: d["per_set"][row]["rmse_cm"], 2)
        return missing("Per-set " + stat + " is absent from the distance report")
    if "min / median / max" in s:
        field = "nn_dist" if "distance" in s else "pooled_nse" if "pooled" in s else "traj_nse_median"
        return join_cells([scalar(lambda d, reducer=reducer: reducer([p[field] for p in d["per_set"].values()
                                                                     if finite(p.get(field))]))
                           for reducer in (min, statistics.median, max)])
    if "rho" in s:
        field = "spearman_pooled_nse_vs_nn_dist" if "pooled" in s else "spearman_traj_median_vs_nn_dist"
        return scalar(lambda d: d[field][0])
    if "/ Edge" in row or "/ Remaining" in row or "/ Fully interior" in row:
        if s == "sets":
            def count(detail):
                counts = [p["n_edge_coords"] for p in detail["per_set"].values()]
                return sum(n >= 2 if "/ Edge" in row else n == 0 if "/ Fully interior" in row else n < 2 for n in counts)
            return scalar(count, 0)
        return missing("Requested boundary-subset pooled/trajectory/coverage score is absent; means of per-set scores are not pooled scores")
    return missing("No exact parameter-detail scalar recipe for: " + stat, matched=False)


def resolve_placeholder(argument, report):
    parts = [p.strip() for p in argument.split(";")]
    actor = parts[0]
    stat = parts[-2] if parts[-1].startswith("paired minus main") else parts[-1]
    lower, s = argument.lower(), stat.lower()
    # These sources must never be substituted with Seocho emulator scores.
    external = (("cited study", "Literature verification is outside eval JSON"),
                ("bellinge", "Bellinge transfer/coverage diagnostics are outside these eval JSONs"),
                ("observation", "Observation common-mask scores and main seed ID are absent from eval JSON"),
                ("nonresponse screening", "Observation common-mask scores and main seed ID are absent from eval JSON"),
                ("redraw", "Figure regeneration is not a scalar aggregation"),
                ("regenerate", "Figure regeneration is not a scalar aggregation"),
                ("inference", "Runtime benchmark measurements are absent from eval JSON"),
                ("speedup", "Runtime benchmark measurements are absent from eval JSON"))
    for token, reason in external:
        if token in lower:
            return missing(reason, matched=False)
    quartile_prose = s == "quartile pattern of trajectory nse and false-wet rate"
    if any(token in s for token in ("interpretation", "synthesis", "pattern")) and not quartile_prose:
        return missing("Qualitative interpretation requires the completed diagnostics and author review", matched=False)
    if "architecture" in lower or "checkpoint id" in s:
        return missing("Architecture/checkpoint metadata are not scalar eval metrics", matched=False)
    if not (arm_name(actor) or actor.lower().startswith(("swmm", "teacher"))):
        return missing("No aggregation recipe for this external source/statistic", matched=False)
    if actor.lower().startswith("swmm") and actor.lower() not in ("swmm", "swmm seed independent"):
        return missing("SWMM screening/observation diagnostics are outside emulator eval JSON", matched=False)
    if "/" in actor or " and " in actor:
        return missing("Compound diagnostic needs an explicit scoped recipe", matched=False)
    # Resolve the actual group/row, rather than the G1/G2/G3 boilerplate in keys.
    group_match = re.search(r"\b(G[123])\b", parts[2] if len(parts) > 3 else parts[1])
    group = {"G1": "train6", "G2": "val2022", "G3": "test2024"}.get(group_match[1]) if group_match else None
    if "G2 2022/G3 2024 new sets" in parts[1]:
        group = "val2022" if report["split"] == "val_modelsel" else "test2024"
    context = "; ".join(parts[1:-1])
    if "2024 minus 2022" in context:
        return missing("Requires both split aggregates in the output directory", cross_split=True)
    requested = YEARS[report["split"]]
    years = (["2024"] if group == "test2024" else ["2022"] if group else
             re.findall(r"\b202[24]\b", context))
    years = list(dict.fromkeys(years)) or [requested]
    if requested not in years:
        return missing("Unrequested split; only " + report["split"] + " is loaded", unrequested_split=True)
    arm = arm_name(actor) or "main"
    records = report["arms"][arm]["per_seed"]
    seed_match = re.search(r"seed\s*(\d+)", actor, re.I)
    if seed_match:
        selected = [int(seed_match[1])]
    elif len(parts) > 3 and parts[2].isdigit() and "minus" in actor:
        selected = [int(parts[2])]
    else:
        selected = sorted(records)
    if quartile_prose:
        # Supply the requested numerical profile; leave its interpretation to authors.
        series = []
        for field, digits, scale in (("traj_nse_median", 3, 1), ("false_wet_gt5cm_on_dry", 1, 100)):
            series.append(join_cells([result_cell(describe({seed: rec.get("trajectory_diagnostics", {})
                .get("per_quartile", {}).get(f"Q{q}", {}).get(field)
                for seed, rec in records.items() if seed in selected}), digits, scale) for q in range(1, 5)]))
        result = join_cells(series, "; ")
        result["value"] = ("trajectory NSE (Q1--Q4): " + series[0]["value"]
                           + r"; false-wet rate (Q1--Q4, \%): " + series[1]["value"])
        result.update(year=requested, available_arm_seeds=sorted(records))
        return result
    if "coverage/2023 calibration" in parts[1] and len(parts) > 3:
        scope = parts[2]
        if scope == "Q1 / Q2 / Q3 / Q4" and "picr" in s:
            return join_cells([result_cell(describe({seed: rec["metrics"].get(f"PICR_by_depth_quartile.Q{q}.picr")
                                                    for seed, rec in records.items()})) for q in range(1, 5)])
        if scope != "Overall":
            return missing("Requested coverage subgroup/resampling diagnostic is absent from eval JSON")
        if "width" in s:
            return result_cell(describe({seed: rec["metrics"].get("PICR_width_cm") for seed, rec in records.items()}), 2)
    if " and " in s or "changes" in s or "summaries" in s:
        return missing("Compound statistic needs additional explicitly scoped diagnostics", matched=False)
    # Do not map summaries of subsets to whole-split scores just because their
    # labels also contain NSE or PICR. S14 uses the explicit per-set report.
    if len(parts) > 3 and "G1 training/G2 2022/G3 2024" in parts[1]:
        row_context = parts[2]
        if "/ Seen (50)" not in row_context and "/ New (25)" not in row_context:
            return resolve_parameter_detail(parts, report)
    spec = metric_spec(stat)
    if re.search(r"\bQ[1-4]\b", context) and "depth range" in s:
        quartile = re.search(r"\bQ[1-4]\b", context)[0]
        cells = []
        for endpoint in (0, 1):
            values = {seed: rec.get("trajectory_diagnostics", {}).get("per_quartile", {})
                      .get(quartile, {}).get("depth_range_cm") for seed, rec in records.items() if seed in selected}
            summary = describe({seed: value[endpoint] if isinstance(value, list) and len(value) == 2 else None
                                for seed, value in values.items()})
            numbers = list(summary["values_by_seed"].values())
            if numbers and not all(math.isclose(numbers[0], v, abs_tol=1e-10, rel_tol=1e-10) for v in numbers):
                return missing("Seed-independent target depth ranges disagree across seeds")
            cells.append(result_cell(summary, 2))
        result = join_cells(cells, " to ")
        if result["status"] == "MISSING":
            result["reason"] = "Target depth range requires traj_diag_" + report["split"] + ".json"
        result.update(year=requested, quartile=quartile)
        return result
    # Exact compound statistics precede the generic metric dictionary.
    if "q25/q75" in s:
        return join_cells([result_cell(describe({seed: records[seed]["metrics"].get(key)
                                                for seed in selected if seed in records}), 3)
                           for key in ("traj_nse_p25", "traj_nse_p75")], " to ")
    if "event range of median trajectory nse" in s:
        events = {event for rec in records.values() for event in rec["evaluation"].get("per_event_traj_nse_median", {})}
        means = {event: describe({seed: rec["evaluation"].get("per_event_traj_nse_median", {}).get(event)
                                  for seed, rec in records.items()}) for event in sorted(events)}
        values = [v["mean"] for v in means.values() if finite(v["mean"])]
        if not values:
            return missing("No per-event trajectory NSE values", events=means)
        return dict(status="OK", value=f"{min(values):.3f} to {max(values):.3f}", reason=None,
                    matched=True, events=means, year=requested)
    if group and ("mean-depth" in s or "peak-depth" in s or "swmm sd cm" in s):
        role = "orig" if "Seen (50)" in context else "new"
        prefix = f"newparams.{group}.{role}.param_effect."
        if "swmm sd cm" in s:
            keys = [prefix + node + ".teacher_sd_cm" for node in ("node_mean", "node_peak")]
        else:
            node = "node_mean" if "mean-depth" in s else "node_peak"
            leaf = "sd_ratio" if "sd ratio" in s else "corr" if "correlation" in s else "skill"
            keys = [prefix + node + "." + leaf]
        # Let the generic paired path handle effect-skill differences.
        if "minus" not in actor:
            return join_cells([result_cell(describe({seed: records[seed]["metrics"].get(key)
                                                    for seed in selected if seed in records}), 3) for key in keys])
        spec = (keys[0], 3, 1)
    if "parameter-effect skill difference" in s:
        group = "val2022" if requested == "2022" else "test2024"
        spec = (f"newparams.{group}.new.param_effect.node_mean.skill", 3, 1)
    if not spec:
        return missing("No exact scalar aggregation recipe for: " + stat, matched=False)
    key, digits, scale = spec
    if group and not key.startswith("newparams."):
        row_context = parts[2] if len(parts) > 3 else context
        role = "orig" if "Seen (50)" in row_context else "new"
        key = f"newparams.{group}.{role}." + key
    event_match = re.search(r"\bE\d+\b", context)
    quartile_match = re.search(r"\bQ[1-4]\b", context)
    if event_match:
        branch = {"NSE": "per_event_pooled_nse", "traj_nse_median": "per_event_traj_nse_median",
                  "dynamics_only_nse": "per_event_dynamics_only_nse",
                  "peak_abs_timing_err_min_median": "per_event_peak_abs_timing_err_min_median"}.get(key)
        if key == "MAE_cm":
            return missing("Per-trajectory absolute-error sums are not saved in NPZ; SSE cannot reconstruct MAE")
        event = event_match[0]
        def getter(rec):
            value = rec["evaluation"].get(branch, {}).get(event) if branch else None
            if value is None:
                value = rec.get("trajectory_diagnostics", {}).get("per_event", {}).get(event, {}).get(key)
            # The orig block contains matching original-set event scores in some
            # new-parameter reports. Its role/split was validated in discover().
            if value is None:
                gp = "val2022" if requested == "2022" else "test2024"
                value = rec["newparams"].get(gp, {}).get("orig", {}).get(branch, {}).get(event)
            return value
    elif quartile_match:
        if key == "MAE_cm":
            return missing("Per-trajectory absolute-error sums are not saved in NPZ; SSE cannot reconstruct median trajectory MAE")
        quartile = quartile_match[0]
        def getter(rec):
            # Preserve the original full-precision eval PICR when it exists.
            if key == "PICR_90":
                value = rec["metrics"].get(f"PICR_by_depth_quartile.{quartile}.picr")
                if value is not None:
                    return value
            return rec.get("trajectory_diagnostics", {}).get("per_quartile", {}).get(quartile, {}).get(key)
    else:
        getter = lambda rec: rec["metrics"].get(key)
    with_sd = "mean/sd" in lower or bool(group and ("/ Seen (50)" in context or "/ New (25)" in context))
    def summary_for(which, seeds):
        recs = report["arms"][which]["per_seed"]
        return describe({seed: getter(recs[seed]) if seed in recs else None for seed in seeds})
    if "minus" in actor:
        left_text, right_text = actor.split("minus", 1)
        left, right = arm_name(left_text), arm_name(right_text)
        if not left or not right:
            return missing("Ambiguous comparison arms", matched=False)
        a, b = report["arms"][left]["per_seed"], report["arms"][right]["per_seed"]
        seeds = selected if seed_match or (len(parts) > 3 and parts[2].isdigit()) else sorted(set(a) & set(b))
        # seed42 may be attached to the right-hand arm in prose comparisons.
        any_seed = re.search(r"seed\s*(\d+)", actor)
        if any_seed:
            seeds = [int(any_seed[1])]
        values = {seed: getter(a[seed]) - getter(b[seed])
                  if seed in a and seed in b and finite(getter(a[seed])) and finite(getter(b[seed])) else None
                  for seed in seeds}
        result = result_cell(describe(values), digits, scale, with_sd)
        result.update(metric=key, comparison=f"{left} minus {right}", paired_seeds=seeds)
    elif "paired minus main" in lower:
        a, b = records, report["arms"]["main"]["per_seed"]
        seeds = ([int(seed_match[1])] if seed_match else [42] if arm == "gated_raw"
                 else sorted(set(a) & set(b)))
        delta = describe({seed: getter(a[seed]) - getter(b[seed])
                          if seed in a and seed in b and finite(getter(a[seed])) and finite(getter(b[seed])) else None
                          for seed in seeds})
        # Arm means use all its available planned seeds, differences only shared seeds.
        result = join_cells([result_cell(summary_for(arm, selected), digits, scale, with_sd),
                             result_cell(delta, digits, scale, with_sd)], "; difference ")
        result.update(metric=key, comparison=f"{arm} minus main", paired_seeds=seeds)
    else:
        summary = summary_for(arm, selected)
        if actor.lower().startswith(("swmm", "teacher")):
            values = list(summary["values_by_seed"].values())
            if values and not all(math.isclose(values[0], v, abs_tol=1e-10, rel_tol=1e-10) for v in values):
                return missing("Seed-independent target statistic disagrees across main seeds", metric=key)
        result = result_cell(summary, digits, scale, with_sd)
        result.update(metric=key, arm=arm)
    if result["status"] == "MISSING" and result.get("reason") == "No finite values from eligible completed seeds":
        result["reason"] = "No eligible finite JSON field " + key + " (arm incomplete or diagnostic absent)"
    result["year"] = requested
    result["available_arm_seeds"] = sorted(records)
    return result


def replace_placeholders(template, values):
    for start, end, key in reversed(list(placeholders(template))):
        value = values[key]
        replacement = value.get("display_value", value.get("partial_latex", value["value"]))
        # MISSING stays visible in copied LaTeX and is explained in the value map.
        replacement = replacement.replace("MISSING", r"\mbox{MISSING}")
        template = template[:start] + replacement + template[end:]
    return template


def render_tables(tables, values):
    rows = {}
    for label, table in tables.items():
        rows[label] = []
        for row in table["rows"]:
            rendered = replace_placeholders(row["template"], values)
            rows[label].append({"keys": row["keys"], "cells": [c.strip() for c in tex_parts(rendered, "&")],
                                "latex": rendered + r" \\"})
    return rows


def build_fill(report, sources):
    inventory, tables, fingerprints = manuscript_inventory(sources)
    values = {}
    for occurrence in inventory:
        key = occurrence["argument"]
        if key not in values:
            values[key] = resolve_placeholder(key, report)
            if "2022/2024" in key or "G2 2022/G3 2024 new sets" in key:
                value = values[key]
                raw = value.get("partial_latex", value["value"])
                value["display_value"] = raw + " / MISSING" if report["split"] == "val_modelsel" else "MISSING / " + raw
    # Occurrences (rather than unique keys) are essential: some source keys repeat.
    return {"schema_version": 2, "split": report["split"], "year": YEARS[report["split"]],
            "source_fingerprints_sha256": fingerprints,
            "notes": report["notes"], "values": values, "occurrences": inventory,
            "diagnostic_availability": diagnostic_availability(report),
            "tables": tables, "prose": [dict(o, **values[o["argument"]]) for o in inventory if o["table"] is None],
            "arms": {a: {k: v for k, v in data.items() if k in ("included_seeds", "expected_seeds")}
                     for a, data in report["arms"].items()}}


def diagnostic_availability(report):
    records = report["arms"]["main"]["per_seed"]
    checks = [("tab:traj_events", "per-event dynamics-only NSE", "dynamics_only_nse"),
              ("tab:traj_events", "per-event median absolute timing error", "peak_abs_timing_err_min_median")]
    rows = [{"table": table, "statistic": stat,
             "available_seeds": [seed for seed, rec in records.items()
                                 if any(finite(block.get(field)) for block in rec.get("trajectory_diagnostics", {})
                                        .get("per_event", {}).values())
                                 or rec["evaluation"].get("per_event_" + field)],
             "reason_if_absent": "Requires event-level " + field + " from traj_diag_" + report["split"] + ".json"}
            for table, stat, field in checks]
    rows.extend([
        {"table": "tab:traj_quartiles", "statistic": "Target depth ranges/computable fractions; pooled/trajectory/dynamics NSE; timing; false-wet rate",
         "available_seeds": [seed for seed, rec in records.items()
                             if rec.get("trajectory_diagnostics", {}).get("per_quartile")],
         "reason_if_absent": "Requires traj_diag_" + report["split"] + ".json; eval JSON alone only supplies quartile PICR"},
        {"table": "tab:traj_quartiles", "statistic": "Median trajectory MAE",
         "available_seeds": [], "reason_if_absent": "Absolute-error sums per trajectory are not saved in NPZ; SSE cannot reconstruct MAE"},
        {"table": "tab:param_distance", "statistic": "Distance-tercile ranges/counts and pooled NSE/trajectory medians/differences",
         "available_seeds": [], "reason_if_absent": "Exact tercile bin/tie policy and pooled SSE/SST/trajectory distributions are not recorded; per-set medians cannot reconstruct pooled medians"},
        {"table": "tab:obs_compare", "statistic": "Common-mask observation scores and grid/learning differences",
         "available_seeds": [], "reason_if_absent": "These eval JSONs compare against SWMM, not station observations; main seed ID and observation diagnostics are required"},
        {"table": "prose/supplement", "statistic": "Bellinge transfer, runtime/speedup, architecture counts, SWMM screening and qualitative interpretations",
         "available_seeds": [], "reason_if_absent": "Not supplied by the selected emulator eval inputs; requires the corresponding existing diagnostics or author work"},
        {"table": "continuity", "statistic": "Primary/secondary residual diagnostics",
         "available_seeds": [seed for seed, rec in records.items() if rec["continuity"]],
         "reason_if_absent": "continuity_diag.json is absent for eligible main seeds; residuals are not in eval.json"}])
    return rows


def coverage_report(fill):
    groups = {}
    for occurrence in fill["occurrences"]:
        label = occurrence["table"] or "prose/figures"
        name = occurrence["source"] + "::" + label
        group = groups.setdefault(name, {"matched": 0, "unmatched": 0, "resolved": 0, "missing": 0,
                                         "unmatched_arguments": [], "missing_arguments": []})
        key = occurrence["argument"]
        value = fill["values"][key]
        group["matched" if value["matched"] else "unmatched"] += 1
        group["resolved" if value["status"] == "OK" else "missing"] += 1
        if not value["matched"]:
            group["unmatched_arguments"].append(key)
        if value["status"] != "OK":
            group["missing_arguments"].append({"argument": key, "reason": value["reason"]})
    return groups


def fill_markdown(fill):
    lines = ["# Exact manuscript placeholder map: " + fill["split"], "",
             "Keys are exact TeX arguments. Order follows manuscript, then supplement. Duplicate occurrences are preserved.",
             "Matched means a scalar recipe is recognized; resolved means its requested data and SD are available.",
             "MISSING includes incomplete arms, unavailable diagnostics, unrequested splits and non-scalar author work.", "",
             "| Arm | Included seeds | Planned seeds |", "| --- | --- | --- |"]
    for arm, data in fill["arms"].items():
        lines.append(f"| {arm} | {data['included_seeds']} | {data['expected_seeds']} |")
    if "arms_by_year" in fill:
        for year, arms in fill["arms_by_year"].items():
            lines.extend(["", "Seeds for " + year + ": " + "; ".join(f"{a}={v['included_seeds']}" for a, v in arms.items())])
    lines.extend(["", "## Diagnostic limits of the selected eval inputs", ""])
    for item in fill["diagnostic_availability"]:
        if not item["available_seeds"]:
            lines.append(f"- {item['table']}: {item['statistic']}. {item['reason_if_absent']}.")
    def md(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    for label, table in fill["tables"].items():
        lines.extend(["", "## " + label, "", table["source"], "",
                      "| Exact argument | Value | Reason |", "| --- | --- | --- |"])
        for o in fill["occurrences"]:
            if o["table"] == label and o["source"] == table["source"]:
                key, value = o["argument"], fill["values"][o["argument"]]
                lines.append(f"| `{md(key)}` | {md(value.get('display_value', value.get('partial_latex', value['value'])))} | {md(value.get('reason') or '')} |")
        lines.extend(["", "```latex"])
        lines.extend(row["latex"] for row in render_tables({label: table}, fill["values"])[label])
        lines.append("```")
    lines.extend(["", "## Flat prose and figure scalar list", "",
                  "| Source:line | Exact argument | Value | Reason |", "| --- | --- | --- | --- |"])
    for o in fill["prose"]:
        lines.append(f"| {o['source']}:{o['line']} | `{md(o['argument'])}` | {md(o.get('display_value', o.get('partial_latex', o['value'])))} | {md(o.get('reason') or '')} |")
    return "\n".join(lines) + "\n"


def combine_fills(output, current, report, sources):
    """Combine cached, already-authorized aggregates only; never discover another split."""
    other_split = "test_temporal" if report["split"] == "val_modelsel" else "val_modelsel"
    path = output / f"aggregate_{other_split}.json"
    if not path.is_file():
        return
    other = load_selected(path, {"schema_version": None, "split": None, "notes": None,
                                 "tbd_fill": None, "arms": None})
    if not other or other.get("split") != other_split or not isinstance(other.get("arms"), dict):
        warn("Combiner: invalid cached opposite-split aggregate metadata; skipped")
        return
    previous = other.get("tbd_fill")
    if not previous:
        # Older aggregates retain the validated scalar records, which suffice
        # to rebuild the new map without reopening any evaluation source.
        if not all(a in other["arms"] and isinstance(other["arms"][a].get("per_seed"), dict) for a in DESIGN):
            warn("Combiner: old aggregate lacks per-seed scalar records; skipped")
            return
        for data in other["arms"].values():
            data["per_seed"] = {int(seed): rec for seed, rec in data["per_seed"].items()}
        other.setdefault("notes", [])
        previous = build_fill(other, sources)
    if previous.get("split") != other_split or previous.get("year") != YEARS[other_split]:
        warn("Combiner: cached fill split/year mismatch; skipped")
        return
    if previous.get("source_fingerprints_sha256") != current["source_fingerprints_sha256"]:
        warn("Combiner: manuscript fingerprints differ; regenerate both split aggregates")
        return
    by_year = {current["year"]: current, previous["year"]: previous}
    combined = {**current, "split": "combined 2022 / 2024", "year": "2022 / 2024", "values": {}}
    for key in current["values"]:
        a = by_year["2022"]["values"][key]
        b = by_year["2024"]["values"].get(key, missing("Key absent from cached aggregate", matched=False))
        if a.get("cross_split") or b.get("cross_split"):
            reports = {report["split"]: report, other_split: other}
            means = [reports[split]["arms"]["main"]["metrics"].get("NSE", {}).get("mean")
                     for split in ("val_modelsel", "test_temporal")]
            combined["values"][key] = (dict(status="OK", value=f"{means[1] - means[0]:.3f}",
                                                   matched=True, reason=None, mean=means[1] - means[0])
                                        if all(finite(v) for v in means) else missing("Main pooled NSE mean missing in one split"))
        elif a.get("unrequested_split"):
            combined["values"][key] = b
        elif b.get("unrequested_split"):
            combined["values"][key] = a
        elif "2022/2024" in key or "G2 2022/G3 2024 new sets" in key:
            combined["values"][key] = join_cells([a, b])
        else:
            combined["values"][key] = a if a["status"] == "OK" else b
    combined["prose"] = [dict(o, **combined["values"][o["argument"]]) for o in current["occurrences"] if o["table"] is None]
    combined["arms_by_year"] = {year: data["arms"] for year, data in by_year.items()}
    combined["manuscript_rows"] = render_tables(combined["tables"], combined["values"])
    for suffix, content in (("json", json.dumps(clean(combined), indent=2, ensure_ascii=False, allow_nan=False) + "\n"),
                            ("md", fill_markdown(combined))):
        (output / ("tbd_fill_combined." + suffix)).write_text(content, encoding="utf-8", newline="\n")


def write_reports(report, sources, output=OUTPUT):
    fill = build_fill(report, sources)
    rows = render_tables(fill["tables"], fill["values"])
    coverage = coverage_report(fill)
    report.update(manuscript_rows=rows, tbd_fill=fill, placeholder_coverage=coverage, warnings=list(WARNINGS))
    tex = ["% Generated rows in exact manuscript/supplement order; MISSING is explained in tbd_fill JSON."]
    for label, entries in rows.items():
        tex.extend(["", "% " + label])
        tex.extend(row["latex"] for row in entries)
    coverage_md = ["# Placeholder coverage", "",
                   "Matched = recognized scalar recipe, including explicitly unsupported JSON diagnostics. Counts are occurrences.",
                   "Resolved and missing counts distinguish available values from unfinished arms, unrequested splits and absent diagnostics.", "",
                   "| Source/table | Matched | Unmatched | Resolved | MISSING |", "| --- | --- | --- | --- | --- |"]
    for label, data in coverage.items():
        coverage_md.append(f"| {label} | {data['matched']} | {data['unmatched']} | {data['resolved']} | {data['missing']} |")
    for label, data in coverage.items():
        coverage_md.extend(["", "## " + label, "", "Unmatched exact argument strings:", ""])
        coverage_md.extend("- `" + key + "`" for key in data["unmatched_arguments"])
        if not data["unmatched_arguments"]:
            coverage_md.append("None.")
        coverage_md.extend(["", "MISSING exact argument strings and reasons:", ""])
        coverage_md.extend("- `" + item["argument"] + "`: " + item["reason"] for item in data["missing_arguments"])
    # Assertions validate inventory alignment without executing any evaluation code.
    assert all(o["argument"] in fill["values"] for o in fill["occurrences"])
    for label, table in fill["tables"].items():
        assert len(rows[label]) == len(table["rows"])
        for template, rendered in zip(table["rows"], rows[label]):
            assert template["keys"] == [cell["argument"] for cell in template["placeholder_cells"]]
            assert len(tex_parts(template["template"], "&")) == len(rendered["cells"])
    assert all(not list(placeholders(row["latex"])) for entries in rows.values() for row in entries)
    output.mkdir(parents=True, exist_ok=True)
    split = report["split"]
    files = {f"aggregate_{split}.json": json.dumps(clean(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
             f"tables_{split}.tex": "\n".join(tex) + "\n",
             f"tbd_fill_{split}.json": json.dumps(clean(fill), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
             f"tbd_fill_{split}.md": fill_markdown(fill),
             f"prose_scalars_{split}.json": json.dumps(clean({o["argument"]: fill["values"][o["argument"]]
                                                              for o in fill["prose"]}), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
             f"placeholder_coverage_{split}.json": json.dumps(clean(coverage), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
             f"placeholder_coverage_{split}.md": "\n".join(coverage_md) + "\n"}
    for name, content in files.items():
        (output / name).write_text(content, encoding="utf-8", newline="\n")
        print("saved -> " + str(output / name))
    combine_fills(output, fill, report, sources)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("val_modelsel", "test_temporal"))
    parser.add_argument("--final", action="store_true", help="authorize reading existing temporal metrics only; never performs inference")
    parser.add_argument("--bootstrap-seed", type=int, default=20261211)
    parser.add_argument("--bootstrap-reps", type=int, default=20000)
    parser.add_argument("--out", type=Path, default=OUTPUT,
                        help="report directory (default: results/final_aggregate_20261211)")
    parser.add_argument("--manuscript", type=Path, required=True, help="private typeset manuscript for the cross-check")
    parser.add_argument("--supplement", type=Path, required=True, help="private typeset supplement for the cross-check")
    args = parser.parse_args(argv)
    if args.split == "test_temporal" and not args.final:
        parser.error("test_temporal requires --final (existing values only)")
    if args.bootstrap_reps < 2:
        parser.error("--bootstrap-reps must be at least 2")
    WARNINGS.clear()
    report = aggregate(discover(args.split), args.split, args.bootstrap_seed, args.bootstrap_reps)
    write_reports(report, (args.manuscript, args.supplement), args.out.resolve())
    print(f"split={args.split}; CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")
    for arm, data in report["arms"].items():
        print(f"{arm}: n={data['n_seeds']} seeds={data['included_seeds']} "
              f"NSE={cell(data['metrics'], 'NSE')} traj_median={cell(data['metrics'], 'traj_nse_median')} "
              f"timing_min={cell(data['metrics'], 'peak_abs_timing_err_min_median')}")
    for name, result in report["paired_differences"].items():
        print(f"{name}: common_seeds={result['common_seeds']}")
    print(f"event_main_vs_legacy: n_events={report['event_main_vs_legacy']['n_events']}; warnings={len(WARNINGS)}")


if __name__ == "__main__":
    main()
