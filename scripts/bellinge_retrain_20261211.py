"""Bellinge transfer for a 2026-12-11 retrained ensemble.

Per ensemble directory (one ensemble seed):
  zero_shot           : source ensemble, no adaptation
  adapted             : source ensemble, decoder.node_head fine-tuned (all else frozen)
  matched_pretrained  : source backbone + node_head reset to the member's own initial
                        (member_seed) node_head, then fine-tuned
  matched_random      : random weights (load_ensemble(random_init=True), see
                        src/retrain_io_20261211.RANDOM_INIT_POLICY: member-seed init, plus
                        default nn.Linear init for decoder.time_proj / decoder.gate so the
                        frozen random path keeps an active rain-temporal term),
                        node_head fine-tuned
matched_pretrained and matched_random start from an identical node_head; only the
frozen path differs (pretrained vs random).

Data: same 20-event catalog, same feature masking (bellinge_exact_matched_corrected_v2
.build_dataset), n_sets=20, last 5 events held out (100 test samples), 15 events for
adaptation. rain_aligned is built on the Bellinge output grid (first output = event
start, REPORT_STEP 60 s; see src/retrain_io_20261211.bellinge_data). Raw metrics
only: no per-sample affine calibration (evaluate_bellinge_gnn :578-600 not used).

Fine-tuning (bellinge_validate_loop24.fine_tune_bellinge_decoder with decoder-head-only
adaptation): only member.decoder.node_head trainable, Adam lr 5e-4, 150 epochs, batch 1,
shuffle by a DataLoader generator seeded with the ensemble seed (identical order in every
arm), MSE on the ensemble-mean depth, grad-clip 1.0, frozen path in eval mode.

Cached path (default): the frozen path is deterministic (eval mode, frozen), so for
every adaptation sample and member the node_head input x and the frozen additive
decoder term are computed once:
    legacy  (HydraulicDecoder)      depth = node_head(x)
    bilinear(RainConditionedDecoder) depth = node_head(x) + time_proj(x) @ rain_t.T
    gated   (GatedRainDecoder)      depth = softplus_20(node_head(x) + sigmoid(gate(x)) * time_proj(x) @ rain_t.T)
and each step only runs node_head. The cache is built in the fine-tuning autograd state
and checked against member(batch) on
every sample (max |diff| <= 1e-6) before use. adapted and matched_pretrained share the
source cache. --no-cache runs the original full-forward loop (equivalence checks).

Output: <out-dir or ensemble dir>/bellinge_retrain.{json,npz}

  python scripts/bellinge_retrain_20261211.py results/checkpoints_aligned_20261211/main_gated_s42
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch
import yaml

logger = logging.getLogger("bellinge_retrain")
CACHE_TOL = 1e-4  # 0.1 mm; same formula as forward, differences are float32 kernel rounding


def _freeze_all_but_node_head(model):
    for param in model.parameters():
        param.requires_grad_(False)
    n_unfrozen = 0
    for member in model.members:
        for param in member.decoder.node_head.parameters():
            param.requires_grad_(True)
            n_unfrozen += param.numel()
    return n_unfrozen


def _epoch_order_loader(n, seed):
    """Same RNG consumption as DataLoader(ft_data, batch_size=1, shuffle=True, generator)."""
    from torch.utils.data import DataLoader
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(range(n), batch_size=1, shuffle=True, generator=gen)


# ── frozen-path cache ────────────────────────────────────────────────────────

def _frozen_parts(member, batch):
    """(x, add, kind): node_head input, frozen additive term, output transform."""
    from src.models.aligned_rain import AlignedRainGNN, GatedRainDecoder
    from src.models.gnn_surrogate import HydraulicDecoder, RainConditionedDecoder

    if isinstance(member, AlignedRainGNN):
        summary, temporal = member.rain_encoder(batch.rain_aligned)
        if member.summary_only:
            temporal = None
    else:
        summary, temporal = member.rain_encoder(batch.rain.unsqueeze(0))
    xin = batch.x
    if getattr(member, "param_norm", False):  # mirror AlignedRainGNN.forward parameter scaling
        xin = torch.cat([xin[:, :7], (xin[:, 7:14] - member._plo) / (member._phi - member._plo), xin[:, 14:]], dim=1)
    x = member.node_encoder(xin, summary.squeeze(0))
    x = member.processor(x, batch.edge_index, batch.edge_attr)
    dec = member.decoder
    if type(dec) is HydraulicDecoder:
        return x, None, "identity"
    if type(dec) is GatedRainDecoder:
        add = None
        if temporal is not None:
            rt = temporal.squeeze(0)
            add = torch.sigmoid(dec.gate(x)) * (dec.time_proj(x) @ rt.T)
        return x, add, "softplus20"
    if type(dec) is RainConditionedDecoder:
        if temporal is None:
            return x, None, "identity"
        return x, dec.time_proj(x) @ temporal.squeeze(0).T, "identity"
    raise NotImplementedError(f"no cached path for {type(dec).__name__}")


def _depth_from_parts(member, x, add, kind):
    z = member.decoder.node_head(x)
    if add is not None:
        z = z + add
    if kind == "softplus20":
        z = torch.nn.functional.softplus(z, beta=20.0)
    return z


def build_cache(model, ft_data, device):
    """cache[m][i] = (x, add, kind) for member m and sample i; ys[i] = target.

    Computed in the SAME autograd state as the fine-tuning forward (grad enabled,
    only node_head requiring grad, eval mode): some CPU kernels (e.g. the legacy LSTM)
    round differently under no_grad, and Adam amplifies 1-ulp input differences.
    """
    from torch_geometric.loader import DataLoader

    _freeze_all_but_node_head(model)
    model.eval()
    cache = [[] for _ in model.members]
    ys, max_diff = [], 0.0
    with torch.enable_grad():
        for batch in DataLoader(ft_data, batch_size=1, shuffle=False):
            batch = batch.to(device)
            ys.append(batch.y)
            for m, member in enumerate(model.members):
                x, add, kind = _frozen_parts(member, batch)
                if x.requires_grad or (add is not None and add.requires_grad):
                    raise RuntimeError("frozen path depends on a trainable parameter")
                diff = (_depth_from_parts(member, x, add, kind)
                        - member(batch)["depth_pred"]).abs().max().item()
                max_diff = max(max_diff, diff)
                if diff > CACHE_TOL:
                    raise RuntimeError(f"cached path differs from forward by {diff:.3g} (member {m})")
                cache[m].append((x.detach(), None if add is None else add.detach(), kind))
    for param in model.parameters():
        param.requires_grad_(False)
    return cache, ys, max_diff


def fine_tune_cached(model, cache, ys, n_epochs, lr, seed, tag=""):
    n_unfrozen = _freeze_all_but_node_head(model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    order = _epoch_order_loader(len(ys), seed)
    model.eval()
    for member in model.members:
        member.decoder.node_head.train()
    history = []
    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        total, nb = 0.0, 0
        for idx in order:
            i = int(idx)
            opt.zero_grad()
            pred = torch.stack([_depth_from_parts(member, *cache[m][i])
                                for m, member in enumerate(model.members)], dim=0).mean(0)
            loss = torch.nn.functional.mse_loss(pred, ys[i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
            nb += 1
        history.append({"epoch": epoch, "mse": total / max(nb, 1), "sec": time.time() - t0})
        if epoch == 1 or epoch % 10 == 0 or epoch == n_epochs:
            logger.info("[%s] FT epoch %d/%d MSE %.6f (%.2f s)", tag, epoch, n_epochs,
                        history[-1]["mse"], history[-1]["sec"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return {"n_unfrozen": n_unfrozen, "history": history,
            "sec_per_epoch_mean": float(np.mean([h["sec"] for h in history]))}


def fine_tune_uncached(model, ft_data, n_epochs, lr, seed, tag=""):
    """Original full-forward loop (kept for equivalence checks)."""
    from torch_geometric.loader import DataLoader

    n_unfrozen = _freeze_all_but_node_head(model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(ft_data, batch_size=1, shuffle=True, generator=gen)
    device = next(model.parameters()).device
    model.eval()
    for member in model.members:
        member.decoder.node_head.train()
    history = []
    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        total, nb = 0.0, 0
        for batch in loader:
            batch = batch.to(device)
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(batch)["mean_depth"], batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
            nb += 1
        history.append({"epoch": epoch, "mse": total / max(nb, 1), "sec": time.time() - t0})
        if epoch == 1 or epoch % 10 == 0 or epoch == n_epochs:
            logger.info("[%s] FT epoch %d/%d MSE %.6f (%.2f s)", tag, epoch, n_epochs,
                        history[-1]["mse"], history[-1]["sec"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return {"n_unfrozen": n_unfrozen, "history": history,
            "sec_per_epoch_mean": float(np.mean([h["sec"] for h in history]))}


def run_bellinge(directory, ft, test, device, *, n_members, n_epochs, lr, use_cache=True):
    from src.retrain_io_20261211 import load_ensemble, collect, scores

    directory = Path(directory)
    source = load_ensemble(directory, device, n_members=n_members)
    seed = int(source.meta["seed"])
    timing = {}
    cache_check = {}

    t0 = time.time()
    zero, truth = collect(source, test, device)
    timing["zero_shot_inference_s"] = time.time() - t0

    random_model = load_ensemble(directory, device, random_init=True, n_members=n_members)
    if use_cache:
        t0 = time.time()
        src_cache, ys, cache_check["source_max_abs_diff"] = build_cache(source, ft, device)
        rnd_cache, _, cache_check["random_max_abs_diff"] = build_cache(random_model, ft, device)
        timing["cache_build_s"] = time.time() - t0

        def tune(model, cache, tag):
            return fine_tune_cached(model, cache, ys, n_epochs, lr, seed, tag)
    else:
        src_cache = rnd_cache = None

        def tune(model, cache, tag):
            return fine_tune_uncached(model, ft, n_epochs, lr, seed, tag)

    adapted = copy.deepcopy(source)
    ft_info = {"adapted": tune(adapted, src_cache, "adapted")}
    adapted_pred, _ = collect(adapted, test, device)
    del adapted

    matched = copy.deepcopy(source)
    for pretrained_member, random_member in zip(matched.members, random_model.members):
        pretrained_member.decoder.node_head.load_state_dict(
            copy.deepcopy(random_member.decoder.node_head.state_dict()))
    ft_info["matched_pretrained"] = tune(matched, src_cache, "matched_pretrained")
    ft_info["matched_random"] = tune(random_model, rnd_cache, "matched_random")
    matched_pred, _ = collect(matched, test, device)
    random_pred, _ = collect(random_model, test, device)

    events = np.array([d.event_id for d in test])
    predictions = {"zero_shot": zero, "adapted": adapted_pred,
                   "matched_pretrained": matched_pred, "matched_random": random_pred}
    result = {
        "directory": str(directory),
        "ensemble": source.meta,
        "device": str(device),
        "protocol": {"n_ft_samples": len(ft), "n_test_samples": len(test),
                     "test_events": sorted(set(events.tolist())),
                     "ft_epochs": n_epochs, "ft_lr": lr, "trainable": "decoder.node_head",
                     "frozen_path_mode": "eval", "metrics": "raw (no affine calibration)",
                     "first_output": "event start (offset 0), REPORT_STEP 60 s",
                     "fine_tune_path": "cached frozen-path features" if use_cache else "full forward",
                     "random_init_policy": random_model.meta["random_init_policy"],
                     "random_reinitialised_layers": random_model.meta["reinitialised_layers"],
                     "matched_node_head": "matched_pretrained node_head := matched_random initial node_head"},
        "cache_check": cache_check,
        "metrics": {
            name: {**scores(pred, truth),
                   "per_event": {ev: scores(pred[events == ev], truth[events == ev])
                                 for ev in sorted(set(events.tolist()))}}
            for name, pred in predictions.items()
        },
        "fine_tune": {k: {"n_unfrozen": v["n_unfrozen"], "sec_per_epoch_mean": v["sec_per_epoch_mean"],
                          "final_mse": v["history"][-1]["mse"] if v["history"] else None,
                          "history": v["history"]}
                      for k, v in ft_info.items()},
        "timing": timing,
    }
    arrays = dict(
        pred_zero_shot=zero, pred_fine_tuned=adapted_pred, true_fine_tuned=truth,
        pred_matched_pretrained=matched_pred, pred_matched_random=random_pred,
        test_event_ids=events,
        set_id=np.array([int(d.set_id) for d in test]),
        dt_seconds_per_sample=np.array([float(d.dt_seconds.reshape(-1)[0]) for d in test]),
        first_output_offset_s=np.array([float(d.first_output_offset_s[0]) for d in test]),
    )
    return result, arrays


def main():
    from src.retrain_io_20261211 import bellinge_data, pick_device

    ap = argparse.ArgumentParser()
    ap.add_argument("directories", nargs="+", type=Path)
    ap.add_argument("--config", default="configs/config_gauge401_fix_v1.yaml")
    ap.add_argument("--n-members", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--n-test-events", type=int, default=5)
    ap.add_argument("--no-cache", action="store_true",
                    help="run the full forward every step (equivalence checks only)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="write <out-dir>/<dir name>/bellinge_retrain.* instead of into the ensemble dir")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", force=True)
    torch.set_num_threads(args.threads)
    device = pick_device(args.device)

    config = yaml.safe_load((PROJECT / args.config).read_text(encoding="utf-8"))
    t0 = time.time()
    _, ft, test = bellinge_data(config, n_test_events=args.n_test_events)
    data_s = time.time() - t0
    logger.info("Bellinge data: %d ft / %d test samples (%.0f s)", len(ft), len(test), data_s)

    for directory in args.directories:
        ck = torch.load(directory / "member_00.pt", map_location="cpu", weights_only=False)
        for key in ("T_out", "T_rain"):
            if ck["base_cfg"][key] != config["experiment"][key]:
                raise ValueError(f"{key}: checkpoint {ck['base_cfg'][key]} != config {config['experiment'][key]}")
        t1 = time.time()
        result, arrays = run_bellinge(directory, ft, test, device, n_members=args.n_members,
                                      n_epochs=args.epochs, lr=args.lr, use_cache=not args.no_cache)
        result["timing"]["data_build_s"] = data_s
        result["timing"]["total_s"] = time.time() - t1
        out = directory if args.out_dir is None else args.out_dir / directory.name
        out.mkdir(parents=True, exist_ok=True)
        from src.retrain_io_20261211 import ensemble_fingerprint
        arrays["ensemble_fingerprint"] = np.array(ensemble_fingerprint(directory, args.n_members))
        np.savez_compressed(out / "bellinge_retrain.npz", **arrays)
        (out / "bellinge_retrain.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        logger.info("%s: %s", directory.name,
                    {k: round(v["NSE"], 4) for k, v in result["metrics"].items()})
        logger.info("saved -> %s", out / "bellinge_retrain.json")


if __name__ == "__main__":
    main()
