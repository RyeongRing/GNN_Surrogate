"""Shared-memmap dataset built by scripts/build_memmap_20261211.py.

All processes map the same files, so the OS page cache holds one copy; this lets
many member-training processes run in parallel without a 27 GB cache each.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

ROOT = Path(__file__).resolve().parents[2] / "results/memmap_gauge401fix_20261211"


class MemmapGraphDataset(Dataset):
    def __init__(self, split: str, root: Path = ROOT):
        root = Path(root)
        self.meta = json.loads((root / "meta.json").read_text())
        if not (root / "DONE").exists():
            raise RuntimeError(f"memmap not complete: {root}")
        self.idx = self.meta["splits"][split]
        self.y = np.load(root / "y.npy", mmap_mode="r")
        self.x = np.load(root / "x.npy", mmap_mode="r")
        self.ra = np.load(root / "rain_aligned.npy", mmap_mode="r")
        self.rn = np.load(root / "rain72.npy", mmap_mode="r")
        self.dt = np.load(root / "dt.npy", mmap_mode="r")
        self.edge_index = torch.from_numpy(np.load(root / "edge_index.npy"))
        self.edge_attr = torch.from_numpy(np.load(root / "edge_attr.npy"))
        self.keys = [tuple(self.meta["index"][i]) for i in self.idx]

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, k: int) -> Data:
        i = self.idx[k]
        return Data(x=torch.from_numpy(np.array(self.x[i])), edge_index=self.edge_index,
                    edge_attr=self.edge_attr, y=torch.from_numpy(np.array(self.y[i])),
                    rain=torch.from_numpy(np.array(self.rn[i])).unsqueeze(-1),
                    rain_aligned=torch.from_numpy(np.array(self.ra[i])),
                    dt_seconds=torch.tensor([float(self.dt[i])], dtype=torch.float32),
                    num_nodes=self.x.shape[1])
