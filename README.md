# GNN-SWMM Surrogate for Urban Drainage

Research code for **A Continuity-Regularized Graph Neural Network Surrogate for Urban Drainage Simulation:
Uncertainty Quantification and Cross-Catchment Transfer**

Hyeryeong Yun and Junsuk Kang

A graph neural network (GNN) framework for emulating Storm Water Management Model
(SWMM) nodal-depth dynamics and evaluating internal consistency, uncertainty, and
cross-catchment transfer.

## v1.1.1 - 2026-12-15

Maintenance release. Renames internal rule labels in the observation-comparison
script to descriptive names (pre-event reference level, nonresponse screening).
Computations and outputs are unchanged apart from the renamed JSON keys.

## v1.1.0 - 2026-12-15

This source release adds the time-aligned rainfall pipeline, gated rain-conditioned
non-negative depth decoder, optional parameter scaling, member training, and shared
checkpoint I/O used for the current results. It also adds the component comparisons,
trajectory metrics, newly sampled parameter-set evaluation, independent 2025
evaluation, runtime benchmark, observation comparison, Bellinge adaptation and
interval transfer, and node/event coverage diagnostics. The earlier v1.0.2 workflow
remains available for its separate protocol. No study data are included, including
rainfall, network inputs, observations, processed tensors, weights, caches or figures.

Run all commands from the repository root, after supplying authorized private inputs
at the paths in the configuration and script constants. Bellinge feature means
and archived display/check values must also be supplied through the private
constants JSON described in [Data and Protocol](docs/DATA_PROTOCOL.md). The shared base configuration
is `configs/config_gauge401_fix_v1.yaml`. The member-training CLI overrides its older
epoch/patience settings with the explicitly shown 60/15 settings; decoder, operator
and scaling are selected on the CLI and recorded in each checkpoint.

```sh
python scripts/prepare_timecorrected_rainfall_v2.py --source data/rainfall_raw
python scripts/run_timecorrected_entrypoint.py scripts/build_memmap_20261211.py -- --workers 8
python scripts/train_member_20261211.py --arm main --decoder gated --param_norm --seed 42 --member 0 --epochs 60 --patience 15
```

Repeat training with `--member 0` through `--member 4` for each outer seed.
The current study uses the following settings (all FP32; no `--amp` or `--tf32`):

| Arm / checkpoint prefix | Training options | Outer seeds |
| --- | --- | --- |
| Full / `main_gated_pnorm` | `--arm main --decoder gated --param_norm` | 42, 100, 200, 300, 400, 500, 600, 700 |
| No continuity / `nocont_gated_pnorm` | `--arm nocont --decoder gated --param_norm` | 42, 100, 200, 300, 400, 500, 600, 700 |
| GCN / `gcn_gated_pnorm` | `--arm gcn --decoder gated --param_norm` | 42, 100, 200 |
| Summary rainfall / `main_legacy` | `--arm main --decoder legacy` | 42, 100, 200, 300, 400 |
| No scaling / `main_gated` | `--arm main --decoder gated` | 42 |

The summary-rainfall comparison changes the rainfall representation, decoder and
scaling together. It uses the original 72-hour rainfall summary architecture;
`--decoder legacy` is the recorded training choice. The separate `summary` decoder
class is a pilot implementation, not this comparison arm.

```sh
python scripts/eval_aligned_ensemble_20261211.py results/checkpoints_aligned_20261211/main_gated_pnorm_s42 --expect 5 --final
python scripts/continuity_diag_retrain_20261211.py results/checkpoints_aligned_20261211/main_gated_pnorm_s42 --final
python scripts/aggregate_final_20261211.py --split val_modelsel --manuscript /path/to/manuscript.tex --supplement /path/to/supplement.tex
python scripts/aggregate_final_20261211.py --split test_temporal --final --manuscript /path/to/manuscript.tex --supplement /path/to/supplement.tex
python scripts/aggregate_nocont_8seed_20261214.py --manuscript /path/to/manuscript.tex
```

Omit `--final` on the evaluator and primary continuity diagnostic for 2022-only
selection diagnostics. Conformal calibration uses 2023; `--final` also evaluates
2024. `aggregate_final_20261211.py` retains the original three-seed no-continuity
contrast. `aggregate_nocont_8seed_20261214.py` supplies the eight-seed extension and
checks it against the private typeset tables and saved earlier aggregates.
Supply the private typeset manuscript and supplement explicitly for typeset
cross-checks: `aggregate_final_20261211.py` requires `--manuscript` and
`--supplement`; the eight-seed extension requires `--manuscript` only.
Do not use the archived `run_final_protocol.py` to launch these member ensembles.

The [current result map](docs/RESULTS_MAP.md) lists the figure/table producers,
additional evaluation commands, private prerequisites and gaps in rendering
provenance. These commands have not been rerun on study inputs for this release;
synthetic checks validate software behavior only.

## Features

- **Depth emulation:** five-member GATv2Conv ensembles predict network-wide SWMM nodal depths.
- **Internal consistency:** an auxiliary edge-flux branch regularizes the relationship between depth changes and latent fluxes.
- **Uncertainty assessment:** timestep-conditioned empirical prediction intervals are evaluated across nodes and depth groups.
- **Cross-catchment transfer:** node-head adaptation is assessed on Bellinge SWMM outputs using matched pretrained and random-backbone controls.

## Quick Start

Use Python 3.11 and run commands from the repository root:

```sh
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` on PowerShell or
`source .venv/bin/activate` on POSIX. For a CPU installation:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

The tests use synthetic inputs. For GPU installation, follow the
[PyTorch](https://pytorch.org/get-started/locally/) and
[PyG](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)
installation guides. SWMM simulation dependencies are listed in
`requirements-swmm.txt`; the tested environment is recorded in
[Verification](docs/VERIFICATION.md).

## Archived v1.0.2 study workflows

Preview the matched evaluation plan:

```sh
python scripts/run_final_protocol.py
```

This command prints the plan; adding `--execute` starts evaluation.
Study runs require the authorized inputs and checkpoints specified in
[Data and Protocol](docs/DATA_PROTOCOL.md). Detailed evaluation, training, and
figure-generation commands are provided in
[Workflows and Result Mapping](docs/RESULTS_MAP.md).

## Repository Structure

| Directory | Purpose |
| --- | --- |
| `src/` | Models, data processing, training, evaluation and diagnostics |
| `configs/` | Experiment configurations |
| `scripts/` | Protocol runners and validation utilities |
| `bellinge/` | Cross-catchment adaptation and matched controls |
| `tests/` | Synthetic and command-line tests |
| `docs/` | Reproducibility and usage documentation |

## Data Availability

Access to the Seocho-gu sewer-network data requires approval from the Seoul
Metropolitan Government. Water-level observations are publicly available from
the Seoul Open Data Plaza. The SWMM model was constructed by the authors using
these data. These restricted data, their processed and simulated derivatives,
trained weights and prediction caches are excluded from this code-only release.

The published [Bellinge source data](https://doi.org/10.5194/essd-13-4779-2021) are
available separately. Study-specific input requirements are described in
[Data and Protocol](docs/DATA_PROTOCOL.md).

## Citation and License

Please cite the manuscript named above when using this code. Publication details
will be added when available.

The [MIT License](LICENSE) applies to the source code. Dataset access and reuse
follow the respective providers' terms.

Maintainer guidance: [Source-only publication](docs/PUBLISHING.md).
