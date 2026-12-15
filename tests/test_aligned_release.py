"""Synthetic checks for aligned rainfall, gated decoding and private inputs."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from src.data.private_constants import private_constants
from src.models.aligned_rain import AlignedRainGNN, aligned_rain_features
from test_public_export import synthetic_directory


class AlignedReleaseTests(unittest.TestCase):
    def test_clock_boundaries_and_causal_rain_features(self):
        hours = pd.date_range("2000-01-01", periods=80, freq="h")
        rain = pd.Series(0.0, index=hours)
        rain.loc["2000-01-03 01:00"] = 10.0
        features = aligned_rain_features(rain, "2000-01-03", 13, 13, 600)
        self.assertEqual(features.shape, (13, 8))
        np.testing.assert_equal(features[:6, 0], 0.0)
        self.assertEqual(features[6, 0], 1.0)
        self.assertEqual(features[12, 0], 0.0)
        self.assertAlmostEqual(float(features[12, 5]), 0.1, places=6)
        changed_future = rain.copy()
        changed_future.loc["2000-01-03 03:00":] = 100.0
        np.testing.assert_array_equal(
            features, aligned_rain_features(changed_future, "2000-01-03", 13, 13, 600))

    def test_scaled_gated_model_has_finite_nonnegative_depth_and_gradients(self):
        torch.manual_seed(123)
        model = AlignedRainGNN(decoder_kind="gated", param_norm=True,
                               node_feat_dim=14, edge_feat_dim=4, hidden_dim=8,
                               T_out=5, T_rain=4, n_heads=2, n_layers=1, dropout=0)
        x = torch.ones(3, 14)
        x[:, 7:] = model._plo + (model._phi - model._plo) / 2
        graph = Data(x=x, edge_index=torch.tensor([[0, 1], [1, 2]]),
                     edge_attr=torch.ones(2, 4), rain_aligned=torch.randn(5, 8))
        output = model(graph)
        depth, flow = output["depth_pred"], output["flow_pred"]
        self.assertEqual(tuple(depth.shape), (3, 5))
        self.assertEqual(tuple(flow.shape), (2, 5))
        self.assertTrue(torch.isfinite(depth).all())
        self.assertTrue((depth >= 0).all())
        (depth.square().mean() + flow.square().mean()).backward()
        self.assertTrue(torch.isfinite(model.decoder.time_proj.weight.grad).all())
        self.assertGreater(float(model.decoder.time_proj.weight.grad.abs().sum()), 0)

    def test_aligned_dataset_survives_released_loader_validation(self):
        import src.data.swmm_dataset as legacy
        from src.data.swmm_dataset_timecorrected import TimeCorrectedSWMMGraphDataset
        from src.models.aligned_rain import install_aligned_dataset
        from src.train import build_dataloaders

        catalog = [{"event_id": f"synthetic-{i}", "start": "2000-01-01",
                    "end": "2000-01-02", "split": split, "regime": "B"}
                   for i, split in enumerate(("calib", "val_modelsel", "val_conformal", "test_temporal"))]

        class SyntheticCorrected(TimeCorrectedSWMMGraphDataset):
            def __init__(self, **kwargs):
                self._index = [(e["event_id"], 0) for e in kwargs["catalog"]]
            def __len__(self):
                return len(self._index)

        config = {"data": {"inp_path": "synthetic.inp", "ensemble_dir": "synthetic",
                            "catalog_path": "synthetic.json", "rain_dir": "synthetic",
                            "report_lead_steps": 6, "n_sets": 1}, "experiment": {"batch_size": 1}}
        module = SimpleNamespace(SWMMGraphDataset=SyntheticCorrected)
        install_aligned_dataset(module)
        with patch.object(legacy, "SWMMGraphDataset", module.SWMMGraphDataset), \
             patch("src.data.rainfall.load_hourly_rainfall", return_value=pd.Series(dtype=float)), \
             patch("builtins.open", unittest.mock.mock_open(read_data=json.dumps(catalog))):
            loaders = build_dataloaders(config, "B")
        self.assertTrue(all(isinstance(loader.dataset.dataset, module.SWMMGraphDataset) for loader in loaders))

    def test_private_values_are_required_and_validated(self):
        with synthetic_directory() as temp:
            path = Path(temp) / "synthetic.json"
            with patch.dict(os.environ, {"GNN_SWMM_PRIVATE_CONSTANTS": str(path)}):
                with self.assertRaises(FileNotFoundError):
                    private_constants("bellinge_feature_means")
                path.write_text(json.dumps({"bellinge_feature_means": [1, 2, 3, 4]}), encoding="utf-8")
                self.assertEqual(private_constants("bellinge_feature_means"), [1, 2, 3, 4])
                path.write_text(json.dumps({"bellinge_feature_means": [1, 2]}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    private_constants("bellinge_feature_means")


if __name__ == "__main__":
    unittest.main()
