"""Train ONE ensemble member of the aligned-rain model from the shared memmap.

Arms (same as the manuscript's three model rows):
  main   : GATv2 + continuity loss (lambda from config)
  nocont : GATv2, depth MSE only (as the manuscript's no-continuity ablation)
  gcn    : GCNConv + continuity loss
Member seed = outer_seed * 100 + member. Model selection: lowest 2022 val MSE.
Output: results/checkpoints_aligned_20261211/<arm>_<decoder>_s<seed>/member_0<m>.pt + history.

  python scripts/train_member_20261211.py --arm main --decoder bilinear --seed 42 --member 0
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch
import torch.nn as nn
import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["main", "nocont", "gcn"])
    ap.add_argument("--decoder", default="bilinear", choices=["bilinear", "gated", "legacy"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--member", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--param_norm", action="store_true", help="min-max scale the 7 SWMM parameters (Amendment 5)")
    ap.add_argument("--tf32", action="store_true", help="allow TF32 matmuls (speed test)")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast for forward/loss (all arms alike)")
    ap.add_argument("--out_root", default="results/checkpoints_aligned_20261211")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    if a.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ms = a.seed * 100 + a.member
    random.seed(ms); np.random.seed(ms); torch.manual_seed(ms); torch.cuda.manual_seed_all(ms)
    cfg = yaml.safe_load(open(PROJECT / "configs/config_gauge401_fix_v1.yaml", encoding="utf-8"))
    exp = cfg["experiment"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from torch_geometric.loader import DataLoader
    from src.data.memmap_dataset import MemmapGraphDataset
    from src.models.aligned_rain import AlignedEnsembleGNN

    g = torch.Generator(); g.manual_seed(ms)
    train = DataLoader(MemmapGraphDataset("train"), batch_size=1, shuffle=True, generator=g)
    val = DataLoader(MemmapGraphDataset("val_modelsel"), batch_size=1)

    base_cfg = {"node_feat_dim": 14, "edge_feat_dim": 4, "hidden_dim": exp["hidden_dim"],
                "T_out": exp["T_out"], "T_rain": exp["T_rain"], "n_heads": exp["n_heads"],
                "n_layers": exp["n_layers"], "dropout": exp.get("dropout", 0.0),
                "conv_type": "gcn" if a.arm == "gcn" else exp.get("conv_type", "gat")}
    if a.param_norm:
        if a.decoder == "legacy":
            raise SystemExit("param_norm is implemented for aligned decoders only")
        base_cfg["param_norm"] = True
    if a.decoder == "legacy":  # summary-rainfall architecture (HydraulicDecoder, 72-h rain summary)
        from src.models.gnn_surrogate import EnsembleGNN
        model = EnsembleGNN({**base_cfg, "temporal_decoder": False, "scalar_rain_decoder": False}, M=1).to(dev)
    else:
        model = AlignedEnsembleGNN(base_cfg, M=1, decoder_kind=a.decoder).to(dev)
    use_cont = a.arm != "nocont"
    lam = exp.get("lambda_cont", 0.1)

    out = PROJECT / a.out_root / f"{a.arm}_{a.decoder}{'_pnorm' if a.param_norm else ''}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    ck = out / f"member_{a.member:02d}.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=exp["lr"], weight_decay=exp.get("weight_decay", 0.0))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                       patience=max(a.patience // 3, 1))
    best, bad, hist, t0 = float("inf"), 0, [], time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); tl = 0.0
        for b in train:
            b = b.to(dev); opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp):
                if use_cont:
                    loss = model.compute_total_loss(b, lambda_cont=lam, alpha_peak=exp.get("alpha_peak", 0.0),
                                                    use_nse_loss=exp.get("use_nse_loss", False))
                else:
                    loss = nn.functional.mse_loss(model(b)["mean_depth"].float(), b.y)
            loss = loss.float()
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tl += loss.item()
        model.eval(); vl = 0.0
        with torch.no_grad():
            for b in val:
                b = b.to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp):
                    pv = model(b)["mean_depth"]
                vl += nn.functional.mse_loss(pv.float(), b.y).item()
        vl /= len(val); sched.step(vl)
        hist.append({"epoch": ep, "train": tl / len(train), "val": vl, "t_s": round(time.time() - t0)})
        if vl < best:
            best, bad = vl, 0
            torch.save({"model_state": model.members[0].state_dict(), "val_loss": vl, "epoch": ep,
                        "arm": a.arm, "decoder": a.decoder, "seed": a.seed, "member": a.member,
                        "member_seed": ms, "base_cfg": base_cfg, "amp": a.amp}, ck)
        else:
            bad += 1
        (out / f"history_{a.member:02d}.json").write_text(json.dumps(hist, indent=0))
        print(f"{out.name} m{a.member} ep {ep} train {tl / len(train):.5f} val {vl:.5f} best {best:.5f} "
              f"bad {bad} t {time.time() - t0:.0f}s", flush=True)
        if bad >= a.patience:
            break
    (out / f"DONE_{a.member:02d}").write_text(json.dumps({"best_val": best, "epochs": len(hist)}))


if __name__ == "__main__":
    main()
