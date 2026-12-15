"""Shared I/O for the 2026-12-11 retrained ensembles (shared ensemble utilities).

Every downstream analysis of results/checkpoints_aligned_20261211/<arm>_<decoder>_s<seed>/
loads the ensemble, the Seocho splits and the Bellinge data through this module so
that all of them see the same members, the same inputs and the same metric code.

  load_ensemble(dir, device, random_init=False, n_members=5)
  seocho_loader(split)               -> PyG DataLoader over the shared memmap
  collect(model, data, device)       -> (pred, true) float64, shape (S, N, T)
  bellinge_data(config)              -> (dataset, ft_list, test_list) with rain_aligned
  scores(pred, true)                 -> pooled NSE / RMSE_cm

Checkpoint keys written by scripts/train_member_20261211.py: model_state, val_loss,
epoch, arm, decoder ('legacy' | 'bilinear' | 'gated'), seed, member, member_seed,
base_cfg, amp (absent in older pilot checkpoints -> treated as False).
Inference is always FP32 (no autocast), as in scripts/eval_aligned_ensemble_20261211.py.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.models.gnn_surrogate import EnsembleGNN, PhysicsInformedGNN
from src.models.aligned_rain import AlignedRainGNN

PROJECT = Path(__file__).resolve().parents[1]


class RetrainEnsemble(EnsembleGNN):
    """EnsembleGNN with pre-built members (legacy or aligned-rain).

    forward() is EnsembleGNN.forward unchanged (mean_depth, std_depth, mean_flow,
    std_flow, depth_stack, flow_stack). With one member the unbiased std is NaN;
    the degrees-of-freedom warning is silenced because nothing here uses std.
    """

    def __init__(self, members):
        nn.Module.__init__(self)
        self.M = len(members)
        self.members = nn.ModuleList(members)

    def forward(self, data):
        if self.M > 1:
            return super().forward(data)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return super().forward(data)


def _build_member(ck):
    if ck["decoder"] == "legacy":
        return PhysicsInformedGNN(**{**ck["base_cfg"], "temporal_decoder": False,
                                     "scalar_rain_decoder": False})
    if ck["decoder"] in ("bilinear", "gated"):
        return AlignedRainGNN(decoder_kind=ck["decoder"], **ck["base_cfg"])
    raise ValueError(f"unknown decoder {ck['decoder']!r}")


RANDOM_INIT_POLICY = (
    "member constructed on CPU right after seeding the CPU RNG with member_seed "
    "(= that member's own training-start weights, incl. node_head); then, continuing "
    "the same member-seed RNG stream, the zero-initialised decoder layers are reset with "
    "PyTorch's default nn.Linear init (reset_parameters): decoder.time_proj "
    "(bilinear/gated) and decoder.gate weight+bias (gated), so the frozen random path "
    "keeps an active random rain-temporal term. Legacy (HydraulicDecoder) has neither "
    "layer and is unchanged."
)
_ZERO_INIT_DECODER_LAYERS = ("time_proj", "gate")


def _reinit_zero_layers(member):
    """Default nn.Linear init for the zero-initialised decoder layers (random control only)."""
    done = []
    for name in _ZERO_INIT_DECODER_LAYERS:
        layer = getattr(member.decoder, name, None)
        if layer is not None:
            layer.reset_parameters()
            done.append(f"decoder.{name}")
    return done


def load_ensemble(directory, device, *, random_init=False, n_members=5):
    """Load member_00..member_{n-1}.pt with strict metadata checks.

    random_init=True returns the same architecture at random weights following
    RANDOM_INIT_POLICY: each member is constructed on CPU right after seeding the CPU
    RNG with its member_seed (what train_member_20261211.py does before training, so
    node_head equals the member's initial node_head), then decoder.time_proj /
    decoder.gate, which the architecture initialises to zero / a closed gate, are reset
    with the default nn.Linear init from the same RNG stream.
    """
    directory = Path(directory)
    files = [directory / f"member_{i:02d}.pt" for i in range(n_members)]
    if set(directory.glob("member_*.pt")) != set(files):
        found = sorted(p.name for p in directory.glob("member_*.pt"))
        raise ValueError(f"{directory}: require member_00..{n_members - 1:02d}.pt, found {found}")

    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in files]
    for ck in cks:
        ck.setdefault("amp", False)
    first = cks[0]
    members = []
    for i, ck in enumerate(cks):
        for key in ("arm", "decoder", "seed", "base_cfg", "amp"):
            if ck[key] != first[key]:
                raise ValueError(f"inconsistent {key}: {files[i]}")
        if ck["member"] != i or ck["member_seed"] != ck["seed"] * 100 + i:
            raise ValueError(f"invalid member identity: {files[i]}")
        done_path = directory / f"DONE_{i:02d}"
        if not done_path.exists():
            raise ValueError(f"member not finished (no {done_path.name}): {files[i]}")
        done = json.loads(done_path.read_text())
        if not (np.isfinite(ck["val_loss"])
                and np.isclose(done["best_val"], ck["val_loss"])
                and 1 <= ck["epoch"] <= done["epochs"]):
            raise ValueError(f"invalid completion metadata: {files[i]}")

        reinit = []
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(ck["member_seed"]))
            member = _build_member(ck)
            if random_init:
                reinit = _reinit_zero_layers(member)
        if not random_init:
            member.load_state_dict(ck["model_state"], strict=True)
        members.append(member)

    model = RetrainEnsemble(members).to(device).eval()
    model.meta = {k: first[k] for k in ("arm", "decoder", "seed", "amp")}
    model.meta["n_members"] = n_members
    model.meta["random_init"] = bool(random_init)
    if random_init:
        model.meta["random_init_policy"] = RANDOM_INIT_POLICY
        model.meta["reinitialised_layers"] = reinit
    return model


def seocho_loader(split):
    """batch_size=1, unshuffled DataLoader over the shared memmap split.

    Samples carry event_id / set_id (from meta.json index) for per-event grouping.
    """
    from torch_geometric.loader import DataLoader
    from src.data.memmap_dataset import MemmapGraphDataset

    class IdentifiedDataset(MemmapGraphDataset):
        def __getitem__(self, i):
            data = super().__getitem__(i)
            data.event_id, data.set_id = self.keys[i]
            return data

    return DataLoader(IdentifiedDataset(split), batch_size=1, shuffle=False)


@torch.no_grad()
def collect(model, dataset_or_loader, device):
    """Ensemble-mean depth and target, float64, stacked to (S, N, T)."""
    from torch_geometric.loader import DataLoader

    loader = (dataset_or_loader if isinstance(dataset_or_loader, DataLoader)
              else DataLoader(dataset_or_loader, batch_size=1, shuffle=False))
    model.eval()
    pred, true = [], []
    for batch in loader:
        batch = batch.to(device)
        pred.append(model(batch)["mean_depth"].double().cpu().numpy())
        true.append(batch.y.double().cpu().numpy())
    return np.stack(pred), np.stack(true)


# ── Bellinge ────────────────────────────────────────────────────────────────

BELLINGE_DAT_END = "2021-09-01"   # clip used by build_event_inp_bellinge (sim_end)


def bellinge_data(config, n_test_events=5):
    """Bellinge dataset (existing masking kept) + rain_aligned on the output grid.

    Output grid: the SWMM report periods start at the event start (REPORT_START)
    and run every REPORT_STEP (60 s) up to min(end + 6 h, 2021-09-01).
    Floating-point endpoint truncation may omit the last report period.
    First output = event start for every event; the count
    must equal the inclusive count or be one short (end truncated); else abort.
    """
    import pandas as pd
    from bellinge.bellinge_validate_loop24 import BELLINGE_CAT
    from bellinge.bellinge_exact_matched_corrected_v2 import build_dataset
    from src.models.aligned_rain import aligned_rain_features

    cat_path = Path(BELLINGE_CAT)
    if not cat_path.is_absolute():
        cat_path = PROJECT / cat_path
    events = json.loads(cat_path.read_text(encoding="utf-8"))
    ds = build_dataset(events, config)          # existing feature masking (feat[1], feat[-4:])
    step = float(ds.report_step_seconds)
    if step != 60.0:
        raise ValueError(f"unexpected Bellinge REPORT_STEP: {step}")

    for i, (event_id, _) in enumerate(ds._index):
        data = ds[i]                             # cached object: edits persist
        event = ds.catalog[event_id]
        count = int(round(float(data.dt_seconds.reshape(-1)[0]) * (ds.T_out - 1) / step)) + 1
        start = pd.Timestamp(event["start"])
        end = min(pd.Timestamp(event["end"]) + pd.Timedelta(hours=6),
                  pd.Timestamp(BELLINGE_DAT_END))
        full = int(round((end - start).total_seconds() / step)) + 1
        if count not in (full, full - 1):
            raise ValueError(f"{event_id}: {count} outputs, expected {full} or {full - 1}")
        data.rain_aligned = torch.from_numpy(
            aligned_rain_features(ds.rain_series, str(start), count, ds.T_out, step))
        data.first_output_offset_s = torch.tensor([0.0])
        data.n_missing_end_steps = torch.tensor([full - count])

    event_ids = list(dict.fromkeys(event for event, _ in ds._index))
    held_out = set(event_ids[-n_test_events:])
    ft = [ds[i] for i, key in enumerate(ds._index) if key[0] not in held_out]
    test = [ds[i] for i, key in enumerate(ds._index) if key[0] in held_out]
    return ds, ft, test


def scores(pred, true):
    error = pred - true
    return {
        "NSE": float(1 - np.square(error).sum() / np.square(true - true.mean()).sum()),
        "RMSE_cm": float(np.sqrt(np.square(error).mean()) * 100),
    }


def pick_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def ensemble_fingerprint(directory, n_members):
    """Identity of an ensemble: dir name + per-member (arm, decoder, seed, member_seed, epoch, val_loss, base_cfg)."""
    import hashlib
    directory = Path(directory)
    parts = [directory.name]
    for i in range(n_members):
        ck = torch.load(directory / f"member_{i:02d}.pt", map_location="cpu", weights_only=False)
        parts.append(json.dumps([ck["arm"], ck["decoder"], ck["seed"], ck["member_seed"], ck["epoch"],
                                 float(ck["val_loss"]), ck["base_cfg"]], sort_keys=True, default=str))
    return directory.name + ":" + hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
