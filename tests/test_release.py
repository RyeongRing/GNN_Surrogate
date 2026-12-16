"""Small CPU regressions; no study data, trained weights or SWMM required."""

import ast
import importlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import yaml
from torch_geometric.data import Data

from src.checkpoints import load_members
from src.data.protocol import validate_catalog, validate_completed_runs
from src.data.swmm_dataset import _rain_window, _resample_ts, _resampled_dt_seconds
from src.data.swmm_dataset_timecorrected import TimeCorrectedSWMMGraphDataset
from src.models.conformal_uq import ConformalPredictor
from src.models.gnn_surrogate import EnsembleGNN
from test_public_export import synthetic_directory

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_python_syntax_and_yaml(self):
        for folder in ("src", "bellinge", "scripts", "tests"):
            for path in (ROOT / folder).rglob("*.py"):
                with self.subTest(file=str(path)):
                    ast.parse(path.read_text(encoding="utf-8-sig"))
        for path in (ROOT / "configs").glob("*.yaml"):
            self.assertIsInstance(yaml.safe_load(path.read_text(encoding="utf-8")), dict)

    def test_current_base_config(self):
        config = yaml.safe_load((ROOT / "configs/config_gauge401_fix_v1.yaml").read_text(encoding="utf-8"))
        self.assertEqual(config["experiment"]["ensemble_size"], 5)
        self.assertEqual(config["data"]["expected_split_counts"]["val_conformal"], 7)
        self.assertIn("gauge401_fix", config["data"]["ensemble_dir"])
        self.assertEqual(config["experiment"].get("conv_type", "gat"), "gat")

    def test_complete_checkpoints_required(self):
        model = SimpleNamespace(members=[torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)], eval=lambda: None)
        for available in (0, 1):
            with self.subTest(available=available), \
                 patch.object(Path, "is_file", side_effect=[True] * available + [False] * (2 - available)), \
                 patch("torch.load") as read:
                with self.assertRaises(FileNotFoundError):
                    load_members(model, Path("missing"), "cpu")
                read.assert_not_called()
        states = [{"model_state": member.state_dict()} for member in model.members]
        with patch.object(Path, "is_file", return_value=True), patch("torch.load", side_effect=states):
            self.assertIs(load_members(model, Path("mock"), "cpu"), model)

    def test_all_evaluation_loaders_are_strict(self):
        config = {"experiment": {"ensemble_size": 2, "hidden_dim": 8, "n_heads": 2, "n_layers": 1, "T_out": 3}}
        from src.retrain_io_20261211 import load_ensemble
        with synthetic_directory() as temp:
            with self.assertRaisesRegex(ValueError, "require member"):
                load_ensemble(Path(temp), torch.device("cpu"))
        from bellinge.bellinge_validate_loop24 import load_loop_model
        with patch.object(Path, "is_file", return_value=False), self.assertRaises(FileNotFoundError):
            load_loop_model(Path("missing"), config, torch.device("cpu"))

    def test_timestep_quantiles(self):
        true = np.arange(3000, dtype=float).reshape(30, 100) / 1000
        pred = np.zeros_like(true)
        cp = ConformalPredictor(alpha=0.1)
        cp.calibrate(pred, true)
        expected = np.quantile(true, np.ceil(0.9 * 31) / 30, axis=0, method="linear")
        self.assertEqual(cp.q_hat_dict["B"].shape, (100,))
        np.testing.assert_allclose(cp.q_hat_dict["B"], expected)
        np.testing.assert_allclose(cp.predict(pred)["upper"], np.broadcast_to(expected, true.shape))
        with self.assertRaises(ValueError):
            cp.calibrate(np.empty((0, 100)), np.empty((0, 100)))

    def test_two_graph_continuity_aggregation(self):
        import src.evaluate as evaluate
        batches = [Data(y=torch.arange(6, dtype=torch.float32).reshape(2, 3),
                        fixture_depth=torch.zeros(2, 3), fixture_flow=torch.full((1, 3), float(value)),
                        edge_index=torch.tensor([[0], [1]]), dt_seconds=torch.tensor([300.]))
                   for value in (0, 1)]

        class Model:
            def __call__(self, batch):
                return {"mean_depth": batch.fixture_depth, "mean_flow": batch.fixture_flow}

        args = SimpleNamespace(config="unused.yaml", checkpoint="unused", output="unused.json", overwrite=False,
                               regime="B", site="seocho", loop_id=300, seed=42, eval_split="test_temporal")
        with patch.object(evaluate, "parse_args", return_value=args), \
             patch("builtins.open", return_value=io.StringIO("experiment: {T_out: 3}")), \
             patch.object(Path, "exists", return_value=False), \
             patch("src.train.build_dataloaders", return_value=(batches, batches, batches, batches)), \
             patch.object(evaluate, "_load_ensemble_model", return_value=Model()), \
             patch.object(evaluate, "save_results") as save:
            evaluate.main()
        metrics = save.call_args.args[0]
        self.assertEqual(metrics["continuity_violation_pct"], 50.0)
        self.assertEqual(metrics["primary_continuity_violation_pct"], 50.0)
        self.assertEqual(metrics["continuity_n_graphs"], 2)

    def test_resampling_and_empty_rainfall(self):
        actual = _resample_ts(np.array([[2., 4.]]), 100)
        np.testing.assert_equal(actual[:, [0, -1]], [[2., 4.]])
        self.assertAlmostEqual(_resampled_dt_seconds(103, 100, 600), 618.18181818)
        rain = pd.Series([1.], index=pd.to_datetime(["2020-01-01"]))
        with self.assertRaisesRegex(ValueError, "Missing/non-finite rainfall"):
            _rain_window(rain, {"event_id": "synthetic", "start": "2024-01-01", "end": "2024-01-02"}, 72)

    def test_manifest_required_and_consistent(self):
        with patch.object(Path, "is_file", return_value=False), self.assertRaises(FileNotFoundError):
            TimeCorrectedSWMMGraphDataset(ensemble_dir="missing")
        for manifest in ({}, {"report_lead_steps": 0}, {"report_lead_steps": 6.5}):
            with patch.object(Path, "is_file", return_value=True), \
                 patch.object(Path, "read_text", return_value=json.dumps(manifest)), \
                 self.assertRaises(ValueError):
                TimeCorrectedSWMMGraphDataset(ensemble_dir="mock", report_lead_steps=6)

    def test_locked_catalog_and_archive(self):
        event = {"event_id": "synthetic", "split": "train", "regime": "B", "start": "2024-01-01", "end": "2024-01-02"}
        with self.assertRaises(ValueError):
            validate_catalog([event])
        event["split"] = "test_temporal"
        self.assertEqual(validate_catalog([event]), {"test_temporal": 1})
        with self.assertRaises(ValueError):
            validate_catalog([event, event])
        with self.assertRaises(ValueError):
            validate_completed_runs([("synthetic", 0)], [event], 2)
        validate_completed_runs([("synthetic", 0), ("synthetic", 1)], [event], 2)

    def test_current_ensemble_completion_and_identity(self):
        from src.retrain_io_20261211 import load_ensemble
        from scripts.check_release_inputs import validate_current_checkpoint
        with synthetic_directory() as temp:
            directory = Path(temp)
            states = []
            for i in range(5):
                (directory / f"member_{i:02d}.pt").touch()
                (directory / f"DONE_{i:02d}").write_text(json.dumps({"best_val": 0.2, "epochs": 2}))
                (directory / f"history_{i:02d}.json").write_text(json.dumps([
                    {"epoch": 1, "val": 0.3}, {"epoch": 2, "val": 0.2}]))
                member = torch.nn.Linear(1, 1)
                states.append({"arm": "main", "decoder": "gated", "seed": 42,
                               "base_cfg": {}, "amp": False, "member": i,
                               "member_seed": 4200 + i, "val_loss": 0.2,
                               "epoch": 2, "model_state": member.state_dict()})
            with patch("torch.load", side_effect=states):
                validate_current_checkpoint(directory)
            with patch("torch.load", side_effect=states), \
                 patch("src.retrain_io_20261211._build_member", side_effect=lambda ck: torch.nn.Linear(1, 1)):
                model = load_ensemble(directory, torch.device("cpu"))
                self.assertEqual(model.meta["n_members"], 5)
            states[4]["member_seed"] = 999
            with patch("torch.load", side_effect=states), \
                 self.assertRaisesRegex(ValueError, "identity"):
                validate_current_checkpoint(directory)
            states[4]["member_seed"] = 4204
            (directory / "DONE_04").unlink()
            with patch("torch.load", side_effect=states), \
                 patch("src.retrain_io_20261211._build_member", side_effect=lambda ck: torch.nn.Linear(1, 1)), \
                 self.assertRaisesRegex(ValueError, "not finished"):
                load_ensemble(directory, torch.device("cpu"))

    def test_figure8_missing_cache_never_loads_models(self):
        module = importlib.import_module("src.analysis.generate_fig9_retrain_20261211")
        with synthetic_directory() as temp, patch("sys.argv", ["figure8", temp]), \
             patch("src.retrain_io_20261211.load_ensemble") as load:
            with self.assertRaises(FileNotFoundError):
                module.main()
            load.assert_not_called()

    def test_current_memmap_lineage(self):
        from scripts.check_release_inputs import validate_current_memmap
        splits = ("train", "val_modelsel", "val_conformal", "test_temporal")
        catalog = [{"event_id": f"synthetic-{i}", "split": "calib" if i == 0 else split}
                   for i, split in enumerate(splits)]
        with synthetic_directory() as temp:
            directory = Path(temp)
            config = ROOT / "configs/config_gauge401_fix_v1.yaml"
            meta = {"S": 4, "N": 2, "T": 3, "F": 14, "config": "configs/config_gauge401_fix_v1.yaml",
                    "index": [[e["event_id"], 0] for e in catalog],
                    "splits": {split: [i] for i, split in enumerate(splits)}}
            (directory / "DONE").touch()
            shapes = {"y": (4, 2, 3), "x": (4, 2, 14), "rain_aligned": (4, 3, 8),
                      "rain72": (4, 72), "dt": (4,), "edge_index": (2, 1), "edge_attr": (1, 4)}
            for name, shape in shapes.items():
                np.save(directory / f"{name}.npy", np.ones(shape, dtype=int if name == "edge_index" else float))
            (directory / "meta.json").write_text(json.dumps(meta))
            self.assertEqual(validate_current_memmap(directory, catalog, 1, config)["samples"], 4)
            meta["splits"]["test_temporal"] = [0]
            (directory / "meta.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "split differs"):
                validate_current_memmap(directory, catalog, 1, config)

    def test_figure8_uses_saved_cache_and_eight_seed_summary(self):
        module = importlib.import_module("src.analysis.generate_fig9_retrain_20261211")
        with synthetic_directory() as temp:
            directory = Path(temp)
            true = np.array([[[0.0, 0.4, 0.1], [0.1, 0.5, 0.2]],
                             [[0.0, 0.6, 0.1], [0.1, 0.8, 0.2]]])
            np.savez(directory / "bellinge_retrain.npz", true_fine_tuned=true,
                     pred_fine_tuned=true * 0.9, pred_zero_shot=true * 0.5,
                     test_event_ids=np.array(["synthetic-a", "synthetic-b"]),
                     dt_seconds_per_sample=np.array([60., 60.]), first_output_offset_s=np.zeros(2))
            summary = {"zero_shot_NSE": {"mean": 0.2, "sd": 0.03},
                       "adapted_NSE": {"mean": 0.8, "sd": 0.02}}
            summary_path = directory / "summary.json"
            summary_path.write_text(json.dumps({"summary": summary}))
            out = directory / "figure8.png"
            with patch("sys.argv", ["figure8", str(directory), "--series-pct", "75", "--m8-summary",
                                    str(summary_path), "--out", str(out)]), \
                 patch("matplotlib.figure.Figure.savefig"), \
                 patch("src.retrain_io_20261211.load_ensemble") as load:
                module.main()
                load.assert_not_called()
            result = json.loads(out.with_suffix(".json").read_text())
            self.assertEqual(result["panel_a"]["adapted_NSE"], summary["adapted_NSE"])
            self.assertIn("series closest to the 75th percentile", result["node_selection_rule"])
            self.assertEqual(result["n_test_samples"], 2)

    def test_small_graph_forward(self):
        model = EnsembleGNN({"node_feat_dim": 14, "edge_feat_dim": 4, "hidden_dim": 8,
                             "n_heads": 2, "n_layers": 1, "T_out": 100, "T_rain": 72}, M=2)
        data = Data(x=torch.ones(4, 14), edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]),
                    edge_attr=torch.ones(3, 4), rain=torch.zeros(72, 1), y=torch.zeros(4, 100),
                    dt_seconds=torch.tensor([600.]))
        with torch.no_grad():
            result = model(data)
            self.assertEqual(tuple(result["mean_depth"].shape), (4, 100))
            self.assertEqual(tuple(result["mean_flow"].shape), (3, 100))
            self.assertTrue(torch.isfinite(model.compute_total_loss(data)))


if __name__ == "__main__":
    unittest.main()
