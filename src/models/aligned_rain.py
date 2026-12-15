"""Time-aligned rainfall conditioning (2026-12-11 implementation).

Problem in the summary-rainfall model: the depth target is the event window
[start, end+6h] resampled to T_out=100 steps (dt differs per event), while the
rain input is the last 72 hourly values ending at the event end. A fixed
T_rain->T_out mapping cannot align rain hour and output step across events.

Fix: build rain features ON THE OUTPUT GRID t_k = start + k*dt (k=0..T_out-1),
so step k of the rain sequence and step k of the depth target are the same
clock time. Rain values are hourly intensities indexed by interval start
(timestamp-corrected AWS 401 series), applied as a step function.

Nothing here changes the default (summary-rainfall) model path.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models.gnn_surrogate import (EnsembleGNN, GraphProcessor, NodeEncoder,
                                      PhysicsInformedGNN, RainConditionedDecoder)

N_RAIN_FEAT = 8
_GRID_MIN = 10


def aligned_rain_features(rain_series: pd.Series, start: str, T_use: int, T_out: int,
                          report_step_s: float = 600.0) -> np.ndarray:
    """[T_out, N_RAIN_FEAT] features at t_k = start + k*(T_use-1)*report_step/(T_out-1).

    Exact (float64) clock times from the integer sample count, not from the float32
    dt stored in Data (which drops exact hour boundaries into the previous hour).
    Rain is an hourly step function indexed by interval start; past means and
    cumulative totals use its exact integral F(t), so nothing after t_k is included.
    """
    t0 = pd.Timestamp(start)
    dt = (T_use - 1) * report_step_s / (T_out - 1)
    off = np.arange(T_out, dtype=np.float64) * dt + 1e-6           # seconds from start
    h0 = t0.floor("h") - pd.Timedelta(hours=56)
    n_h = int(np.ceil((off[-1] + (t0 - h0).total_seconds()) / 3600.0)) + 2
    hours = pd.date_range(h0, periods=n_h, freq="h")
    r = rain_series.reindex(hours).fillna(0.0).to_numpy(np.float64)  # mm/h over [h, h+1)
    Fh = np.concatenate([[0.0], np.cumsum(r)])                      # mm before hour i

    def F(sec_from_h0: np.ndarray) -> np.ndarray:
        i = np.floor(sec_from_h0 / 3600.0).astype(int)
        return Fh[i] + r[i] * (sec_from_h0 - i * 3600.0) / 3600.0

    s0 = (t0 - h0).total_seconds()
    t = s0 + off
    i_now = np.floor(t / 3600.0).astype(int)

    def past_mean_mmh(h: float) -> np.ndarray:
        return (F(t) - F(t - h * 3600.0)) / h

    s0a = np.array([s0])
    cum_event = F(t) - F(s0a)
    cum_ante48 = float(F(s0a)[0] - F(s0a - 48 * 3600.0)[0])
    feats = np.stack([
        r[i_now] / 10.0,
        past_mean_mmh(1) / 10.0,
        past_mean_mmh(3) / 10.0,
        past_mean_mmh(6) / 10.0,
        past_mean_mmh(24) / 10.0,
        cum_event / 100.0,
        np.full(T_out, cum_ante48 / 100.0),
        np.full(T_out, np.log(max(dt, 1.0) / 600.0)),
    ], axis=1).astype(np.float32)
    return feats


def install_aligned_dataset(legacy_module) -> None:
    """Wrap the (already time-corrected) dataset class so samples carry rain_aligned."""
    Base = legacy_module.SWMMGraphDataset

    class AlignedRainDataset(Base):  # type: ignore[misc, valid-type]
        def get(self, idx):
            data = super().get(idx)
            if not hasattr(data, "rain_aligned") or data.rain_aligned is None:
                ev_id = self._index[idx][0]
                ev = self.catalog[ev_id]
                step = float(self.report_step_seconds)
                dt = float(data.dt_seconds.reshape(-1)[0])
                T_use = int(round(dt * (self.T_out - 1) / step)) + 1
                data.rain_aligned = torch.from_numpy(
                    aligned_rain_features(self.rain_series, ev["start"], T_use, self.T_out, step))
            return data

    legacy_module.SWMMGraphDataset = AlignedRainDataset


class AlignedRainEncoder(nn.Module):
    """[T_out, F] aligned features -> summary [1, d] + temporal [1, T_out, d] (causal GRU)."""

    def __init__(self, n_feat: int = N_RAIN_FEAT, d_rain: int = 32):
        super().__init__()
        self.inp = nn.Linear(n_feat, d_rain)
        self.gru = nn.GRU(d_rain, d_rain, batch_first=True)

    def forward(self, feats: torch.Tensor):
        h, h_n = self.gru(torch.relu(self.inp(feats.unsqueeze(0))))   # [1, T, d]
        return h_n[-1], h


class NodeGRUDecoder(nn.Module):
    """Per-node causal GRU over aligned rain features; h0 from the node embedding."""

    def __init__(self, hidden_dim: int, T_out: int, edge_feat_dim: int = 4,
                 d_rain: int = 32, d_gru: int = 64):
        super().__init__()
        self.T_out = T_out
        self.node_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
                                       nn.Linear(hidden_dim, T_out))
        self.h0 = nn.Linear(hidden_dim, d_gru)
        self.gru = nn.GRU(d_rain + d_gru, d_gru, batch_first=True)
        self.ctx = nn.Linear(hidden_dim, d_gru)
        self.out = nn.Linear(d_gru, 1)
        self.link_head = nn.Sequential(nn.Linear(hidden_dim * 2 + edge_feat_dim, hidden_dim),
                                       nn.ReLU(), nn.Linear(hidden_dim, T_out))

    def forward(self, x_node, edge_index, edge_attr, rain_temporal=None, y_true=None):
        N = x_node.size(0)
        rt = rain_temporal.squeeze(0)                                  # [T, d_rain]
        ctx = self.ctx(x_node).unsqueeze(1).expand(N, rt.size(0), -1)  # [N, T, d_gru]
        inp = torch.cat([rt.unsqueeze(0).expand(N, -1, -1), ctx], dim=-1)
        h0 = torch.tanh(self.h0(x_node)).unsqueeze(0).contiguous()
        h, _ = self.gru(inp, h0)                                       # [N, T, d_gru]
        depth = self.node_head(x_node) + self.out(h).squeeze(-1)
        src, dst = edge_index[0], edge_index[1]
        flow = self.link_head(torch.cat([x_node[src], x_node[dst], edge_attr], dim=-1))
        return depth, flow


class GatedRainDecoder(RainConditionedDecoder):
    """Bilinear rain response times a per-node gate in (0,1), non-negative output.

    depth = softplus_b( node_head(x) + sigmoid(gate(x)) * time_proj(x) @ rain_temporal.T )
    The gate starts mostly closed (bias -2) so dry nodes can keep the rain term off;
    softplus (beta=20, ~ReLU above a few mm) keeps depth >= 0 without dead gradients.
    """

    def __init__(self, hidden_dim: int, T_out: int, edge_feat_dim: int = 4, d_rain: int = 32):
        super().__init__(hidden_dim, T_out, edge_feat_dim, d_rain)
        self.gate = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, x_node, edge_index, edge_attr, rain_temporal=None, y_true=None):
        z = self.node_head(x_node)
        if rain_temporal is not None:
            rt = rain_temporal.squeeze(0)
            z = z + torch.sigmoid(self.gate(x_node)) * (self.time_proj(x_node) @ rt.T)
        depth = nn.functional.softplus(z, beta=20.0)
        src, dst = edge_index[0], edge_index[1]
        flow = self.link_head(torch.cat([x_node[src], x_node[dst], edge_attr], dim=-1))
        return depth, flow


class AlignedRainGNN(PhysicsInformedGNN):
    # min-max of src/data/swmm_ensemble.py PARAM_RANGES, x columns 7..13 (n_conduit .. inf_decay)
    PARAM_LO = (0.007, 0.006, 1.0, 2.0, 30.0, 0.03, 0.10)
    PARAM_HI = (0.015, 0.024, 4.5, 8.0, 250.0, 1.0, 0.45)

    def __init__(self, decoder_kind: str = "bilinear", d_rain: int = 32, param_norm: bool = False, **cfg):
        cfg = dict(cfg)
        self_param_norm = bool(param_norm)
        cfg["temporal_decoder"] = True
        cfg["scalar_rain_decoder"] = False
        super().__init__(d_rain=d_rain, **cfg)
        hidden_dim, T_out = cfg["hidden_dim"], cfg["T_out"]
        edge_feat_dim = cfg["edge_feat_dim"]
        self.rain_encoder = AlignedRainEncoder(N_RAIN_FEAT, d_rain)
        self.summary_only = decoder_kind == "summary"
        if decoder_kind in ("bilinear", "summary"):
            self.decoder = RainConditionedDecoder(hidden_dim, T_out, edge_feat_dim, d_rain)
        elif decoder_kind == "gated":
            self.decoder = GatedRainDecoder(hidden_dim, T_out, edge_feat_dim, d_rain)
        elif decoder_kind == "nodegru":
            self.decoder = NodeGRUDecoder(hidden_dim, T_out, edge_feat_dim, d_rain)
        else:
            raise ValueError(decoder_kind)
        self.param_norm = self_param_norm
        self.register_buffer("_plo", torch.tensor(self.PARAM_LO), persistent=False)
        self.register_buffer("_phi", torch.tensor(self.PARAM_HI), persistent=False)

    def forward(self, data, teacher_forcing: bool = False) -> Dict[str, torch.Tensor]:
        summary, temporal = self.rain_encoder(data.rain_aligned)
        xin = data.x
        if self.param_norm:  # scale the 7 SWMM parameters to [0, 1] (raw ranges span 0.007..250)
            xin = torch.cat([xin[:, :7], (xin[:, 7:14] - self._plo) / (self._phi - self._plo), xin[:, 14:]], dim=1)
        x = self.node_encoder(xin, summary.squeeze(0))
        x = self.processor(x, data.edge_index, data.edge_attr)
        depth, flow = self.decoder(x, data.edge_index, data.edge_attr,
                                   rain_temporal=None if self.summary_only else temporal)
        return {"depth_pred": depth, "flow_pred": flow, "node_emb": x}


class AlignedEnsembleGNN(EnsembleGNN):
    def __init__(self, base_config: Dict, M: int = 1, decoder_kind: str = "bilinear"):
        nn.Module.__init__(self)
        self.M = M
        self.members = nn.ModuleList([AlignedRainGNN(decoder_kind=decoder_kind, **base_config)
                                      for _ in range(M)])
