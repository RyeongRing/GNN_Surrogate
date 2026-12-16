# GNN-SWMM Surrogate for Urban Drainage

Research code for **A Continuity-Regularized Graph Neural Network Surrogate for Urban Drainage Simulation: Uncertainty Quantification and Cross-Catchment Transfer**, by Hyeryeong Yun and Junsuk Kang.

Zenodo v1.1.1 ([DOI 10.5281/zenodo.25221657](https://doi.org/10.5281/zenodo.25221657)) is the archived snapshot cited by the paper. The main branch is a trimmed tree for the current paper workflow. No study data, trained weights, prediction caches or paper figures are distributed.

## Installation

Use Python 3.11 and run commands from the repository root:

```sh
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` on PowerShell or `source .venv/bin/activate` on POSIX, then install:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q tests/
```

Install pytest separately if needed. For SWMM generation also install `requirements-swmm.txt` and supply an authorized SWMM executable as required by the runner. Dependency ranges are portability guidance; a verified record of the original training/benchmark environment is not available in this tree. See [verification](docs/VERIFICATION.md) for software checks and their limits.

## Current-paper workflow

Supply the authorized inputs in [Data and Protocol](docs/DATA_PROTOCOL.md) first. The Seocho SWMM `.inp` and network/coordinate data are confidential and never distributed. The locked 92-event catalog supplies 74 training, six 2022 selection, seven 2023 conformal-calibration and five 2024 evaluation events. The common base is `configs/config_gauge401_fix_v1.yaml`; its older epoch/patience values are overridden by the member trainer's explicit 60/15 options below.

Prepare rainfall, generate the corrected 50-set/4,600-run teacher archive (or supply its verified existing copy), then build the memmap:

```sh
python scripts/prepare_timecorrected_rainfall_v2.py --source data/rainfall_raw
python scripts/run_full_swmm_ensemble_timecorrected_v2.py --rain-dir data/rainfall_raw
python scripts/run_timecorrected_entrypoint.py scripts/build_memmap_20261211.py -- --workers 8
python scripts/check_release_inputs.py --current
python scripts/train_member_20261211.py --arm main --decoder gated --param_norm --seed 42 --member 0 --epochs 60 --patience 15
```

The SWMM command runs simulations; append `--dry-run` to inspect its plan. Both rainfall commands consume raw timestamps and apply the fixed -60-minute shift once. Do not feed the shifted mirror to the runner with its default shift. The corrected adapter removes six pre-event reports before output-grid resampling.

Train members 0 through 4 for every listed ensemble seed. All current comparisons use FP32, without `--amp` or `--tf32`; member seed is `100 * seed + member`.

| Arm / directory prefix | Training options | Ensemble seeds |
| --- | --- | --- |
| Full / `main_gated_pnorm` | `--arm main --decoder gated --param_norm` | 42, 100, 200, 300, 400, 500, 600, 700 |
| No continuity / `nocont_gated_pnorm` | `--arm nocont --decoder gated --param_norm` | 42, 100, 200, 300, 400, 500, 600, 700 |
| GCN / `gcn_gated_pnorm` | `--arm gcn --decoder gated --param_norm` | 42, 100, 200 |
| Summary rainfall / `main_legacy` | `--arm main --decoder legacy` | 42, 100, 200, 300, 400 |
| No scaling / `main_gated` | `--arm main --decoder gated` | 42 |

`legacy` selects the current summary-rainfall comparison: original 72-hour summary architecture with raw parameters. The comparison changes rainfall representation, decoder and scaling together. The separate `summary` decoder class is a pilot implementation.

Evaluate each completed ensemble, then run the analyses and aggregates mapped in [Results Map](docs/RESULTS_MAP.md):

```sh
python scripts/check_release_inputs.py --current --checkpoint results/checkpoints_aligned_20261211/main_gated_pnorm_s42
python scripts/eval_aligned_ensemble_20261211.py results/checkpoints_aligned_20261211/main_gated_pnorm_s42 --expect 5 --final
python scripts/continuity_diag_retrain_20261211.py results/checkpoints_aligned_20261211/main_gated_pnorm_s42 --final
python scripts/pernode_coverage_retrain_20261211.py --ensemble-dir results/checkpoints_aligned_20261211/main_gated_pnorm_s42 --final
python scripts/bellinge_retrain_20261211.py --help
python scripts/interval_transfer_retrain_20261211.py --help
python scripts/aggregate_final_20261211.py --split val_modelsel --manuscript paper/manuscript_r1_20261211.tex --supplement paper/supplementary_r1_20261211.tex
python scripts/aggregate_final_20261211.py --split test_temporal --final --manuscript paper/manuscript_r1_20261211.tex --supplement paper/supplementary_r1_20261211.tex
python scripts/aggregate_nocont_8seed_20261214.py --manuscript paper/manuscript_r1_20261211.tex
python scripts/aggregate_continuity_secondary_8seed_20261214.py
python scripts/aggregate_bellinge_m8_20261213.py
```

The two help commands expose the additional private transfer prerequisites; execute those analyses for every required seed before aggregating. `--final` enables 2024 evaluation; omit it for 2022 selection diagnostics. Calibration remains on 2023. Supply the private TeX sources explicitly for aggregate table cross-checks. The general aggregate retains a three-seed no-continuity contrast; the dedicated eight-seed aggregate supplies the extension. Trajectory, secondary continuity, observation, unseen-parameter, independent-2025 and calibration-storm analyses have distinct inputs and must run before their respective summaries (see the result map).

Render the current plots from completed analyses:

```sh
python src/analysis/generate_fig5_ablation_8seed_20261214.py --out paper/figures/fig5_ablation
python src/analysis/generate_fig6_typical_sample_20261214.py results/checkpoints_aligned_20261211/main_gated_pnorm_s42 --final --out paper/figures/fig6_prediction_intervals.png
python src/analysis/generate_fig7_retrain_20261211.py --ensemble-dir results/checkpoints_aligned_20261211/main_gated_pnorm_s42 --final --out paper/figures/fig7_pernode_coverage.png
python src/analysis/generate_fig9_retrain_20261211.py results/checkpoints_aligned_20261211/main_gated_pnorm_s42 --final --series-pct 75 --m8-summary results/final_aggregate_20261211/bellinge_m8_summary.json --out paper/figures/fig8_bellinge_transfer.png
```

The last script's historical filename renders paper Fig. 8. Supply the actual aggregate output with `--m8-summary` if stored elsewhere. Fig. 6 chooses a median trajectory separately for each representative node and uses array indices without reading the network input. Generated figures and JSON sidecars stay private. Complete safe source chains for Figs. 1-3, supplementary S8 illustrations and S9 sensitivity remain unavailable; this tree does not establish complete paper reproduction. The two retained pilot scripts also lack a verified outcome-to-log mapping.

## Data, citation and publication

Obtain restricted Seocho inputs through authorized access to the Seoul Metropolitan Government data; observations originate from the Seoul Open Data Plaza. [Bellinge source data](https://doi.org/10.5194/essd-13-4779-2021) are available separately, with study-specific processing described in [Data and Protocol](docs/DATA_PROTOCOL.md). The [MIT License](LICENSE) covers source code, subject to the providers' separate data rights. Cite the paper and its archived Zenodo snapshot. See [Source-only publication](docs/PUBLISHING.md) before exporting any source tree.
