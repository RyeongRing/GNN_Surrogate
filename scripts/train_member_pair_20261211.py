"""[PAIR VARIANT] Adds a between-set difference loss: each anchor (event e, set k) is paired with a
random other set k' of the same event; loss += pair_lambda * mean((dp-dy)^2) / (mean(dy^2)+1e-8), where dp,dy are
the prediction/truth differences between the two sets. Half the samples are anchors per epoch (same forward count).

Train ONE ensemble member of the aligned-rain model from the shared memmap.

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
    ap.add_argument("--pair_lambda", type=float, default=0.5)
    ap.add_argument("--param_norm", action="store_true")
    ap.add_argument("--max_anchors", type=int, default=0, help="smoke test only")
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
        base_cfg["param_norm"] = True
    if a.decoder == "legacy":  # summary-rainfall architecture (HydraulicDecoder, 72-h rain summary)
        from src.models.gnn_surrogate import EnsembleGNN
        model = EnsembleGNN({**base_cfg, "temporal_decoder": False, "scalar_rain_decoder": False}, M=1).to(dev)
    else:
        model = AlignedEnsembleGNN(base_cfg, M=1, decoder_kind=a.decoder).to(dev)
    use_cont = a.arm != "nocont"
    lam = exp.get("lambda_cont", 0.1)

    from torch_geometric.data import Batch
    by_event = {}
    for k_, key in enumerate(train.dataset.keys):
        by_event.setdefault(key[0], []).append(k_)
    out = PROJECT / a.out_root / f"{a.arm}_{a.decoder}{'_pnorm' if a.param_norm else ''}_pair{a.pair_lambda:g}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    ck = out / f"member_{a.member:02d}.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=exp["lr"], weight_decay=exp.get("weight_decay", 0.0))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                       patience=max(a.patience // 3, 1))
    best, bad, hist, t0 = float("inf"), 0, [], time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); tl = 0.0
        ds_tr = train.dataset
        perm = torch.randperm(len(ds_tr), generator=g)[: (a.max_anchors or len(ds_tr) // 2)].tolist()
        m0 = model.members[0]

        def _fw(bb):
            pr = m0(bb, teacher_forcing=True)
            if use_cont:
                ls = m0.compute_total_loss(pr, bb.y, bb.edge_index, dt_seconds=bb.dt_seconds, lambda_cont=lam,
                                           max_depth=None, alpha_peak=exp.get("alpha_peak", 0.0),
                                           use_nse_loss=exp.get("use_nse_loss", False))
            else:
                ls = nn.functional.mse_loss(pr["depth_pred"], bb.y)
            return pr["depth_pred"], ls

        for i in perm:
            ev = ds_tr.keys[i][0]
            cand = by_event[ev]
            j = cand[int(torch.randint(len(cand) - 1, (1,), generator=g))]
            if j == i:
                j = cand[-1]
            b = Batch.from_data_list([ds_tr[i]]).to(dev); bp = Batch.from_data_list([ds_tr[j]]).to(dev)
            opt.zero_grad()
            p1, l1 = _fw(b); p2, l2 = _fw(bp)
            dy = b.y - bp.y
            ld = ((p1 - p2) - dy).pow(2).mean() / (dy.pow(2).mean() + 1e-8)
            loss = 0.5 * (l1 + l2) + a.pair_lambda * ld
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
        hist.append({"epoch": ep, "train": tl / len(perm), "val": vl, "t_s": round(time.time() - t0)})
        if vl < best:
            best, bad = vl, 0
            torch.save({"model_state": model.members[0].state_dict(), "val_loss": vl, "epoch": ep,
                        "arm": a.arm, "decoder": a.decoder, "seed": a.seed, "member": a.member,
                        "member_seed": ms, "base_cfg": base_cfg, "amp": a.amp}, ck)
        else:
            bad += 1
        (out / f"history_{a.member:02d}.json").write_text(json.dumps(hist, indent=0))
        print(f"{out.name} m{a.member} ep {ep} train {tl / len(perm):.5f} val {vl:.5f} best {best:.5f} "
              f"bad {bad} t {time.time() - t0:.0f}s", flush=True)
        if bad >= a.patience:
            break
    (out / f"DONE_{a.member:02d}").write_text(json.dumps({"best_val": best, "epochs": len(hist)}))


if __name__ == "__main__":
    main()
