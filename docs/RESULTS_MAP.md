# Current result-to-code map

All result files, figures and study inputs mentioned here are private prerequisites
and are excluded from the source snapshot. This map distinguishes metric producers
from exact rendering provenance. The entries were traced from saved execution
chains, checkpoint metadata, figure sidecars and the typeset source. A listed
producer is not evidence of numerical reproduction in a new environment.

## Main-text figures

| Figure | Content | Producer and provenance |
| --- | --- | --- |
| 1 | National and city study-area locator maps | **Missing** complete source chain. The traced graticule correction depends on a pre-existing map and embeds geographic coordinates, so it is excluded. |
| 2 | Drainage network, subcatchments and monitoring stations | **Missing** exact renderer. Candidate map modules do not establish production of the displayed asset; none are added on that basis. |
| 3 | Study workflow | **Missing** exact renderer. The traced time-aligned workflow editor writes an alternative image, whereas the typeset source references the earlier artwork. |
| 4 | Observed versus SWMM performance across parameter sets and evaluation periods | `src/compute_swmm_raw_performance_gauge401fix.py` computes the metrics; `src/analysis/generate_fig_swmm_validation_gauge401fix.py` renders the corresponding set/period panels. The displayed asset matches the archived renderer output by SHA-256. Current labels omit ranks absent from the input metrics. |
| 5 | Continuity component ablation: pooled depth NSE and secondary continuity diagnostic | `src/analysis/generate_fig5_ablation_8seed_20261214.py`; inputs from `scripts/aggregate_nocont_8seed_20261214.py` and the chain `scripts/continuity_secondary_diag_20261214.py` - `scripts/aggregate_continuity_secondary_8seed_20261214.py` - `results/continuity_secondary_20261214/summary_8seed.json`. The figure sidecar identifies both aggregate sources. |
| 6 | Shallow/deep-node depth trajectories and empirical prediction intervals | `src/analysis/generate_fig6_typical_sample_20261214.py`, using `src/retrain_io_20261211.py`; final log and figure sidecar identify the within-node median-trajectory selection. `generate_fig6_retrain_20261211.py` is the earlier shared-sample rendering. |
| 7 | Node-level interval coverage stratified by mean depth | `scripts/pernode_coverage_retrain_20261211.py` - `src/analysis/generate_fig7_retrain_20261211.py`; connected in the saved final execution chain, with an identical hash for the displayed asset. |
| 8 | Bellinge zero-shot/adapted transfer and a representative hydrograph | `scripts/bellinge_retrain_20261211.py` - `src/analysis/generate_fig9_retrain_20261211.py`; saved prediction cache, figure sidecar and supplementary source establish the chain. |

## Main-text tables

Numbers follow their order in the main text. Multiple labels on Table 5 refer to
one table. Tables are assembled in the typeset source; the scripts below produce
the underlying metrics and summaries rather than editing the document.

| Table / label | Content | Metric / summary producers |
| --- | --- | --- |
| 1 / `performance` | Pooled depth accuracy and intervals | `scripts/eval_aligned_ensemble_20261211.py` - `scripts/aggregate_final_20261211.py` |
| 2 / `traj` | Node-trajectory fidelity, dynamics, peaks and false wetting | Same evaluator and aggregator; saved trajectory checks in `scripts/traj_diagnostics_from_npz_20261212.py` |
| 3 / `traj_events` | Per-event trajectory fidelity and event output intervals | Same evaluator (per-event fields), aggregator, and private memmap event metadata |
| 4 / `traj_quartiles` | Trajectory metrics and coverage by node-depth quartile | Same evaluator (quartile fields) - aggregator; target-only counts/ranges also use saved trajectory diagnostics |
| 5 / `ablation`, `baseline`, `decomp` | Paired component differences, 2022 | Evaluator - `scripts/aggregate_final_20261211.py`; no-continuity extension from `scripts/aggregate_nocont_8seed_20261214.py` |
| 6 / `ablation_2024` | Paired component differences, 2024 | Same producers on `test_temporal` with `--final` |
| 7 / `param_groups` | Newly sampled versus seen parameter sets | `scripts/run_newparams_20261211.py` - `scripts/build_memmap_newparams_20261211.py` - `scripts/eval_newparams_20261211.py` - aggregator |
| 8 / `param_distance` | Performance by distance from training parameter sets | `scripts/eval_newparams_20261211.py` - aggregator |
| 9 / `param_effect` | Reproduction of between-parameter mean and peak effects | `scripts/eval_newparams_20261211.py` - aggregator. `scripts/param_effect_compare_20261211.py` supplied the earlier pilot comparison. |
| 10 / `obs_compare` | Matched-mask observed/SWMM/GNN water-level changes | `scripts/obs_comparison_20261211.py`; station/event tables and summaries are private outputs |

## Additional evaluations and supplementary results

Use the main ensemble directory in the examples below; repeat for the recorded
seeds when a summary requires all ensembles. Supply both complete main and
no-continuity directory lists to the secondary diagnostic to write each ensemble's
`continuity_secondary.json`. Then run the secondary aggregator for the paired
eight-seed summary consumed by Figure 5. Its `--out` option overrides the default
`results/continuity_secondary_20261214/summary_8seed.json`; `--source-dir` selects
the directory of saved per-ensemble inputs.

```sh
python scripts/pernode_coverage_retrain_20261211.py --ensemble-dir results/checkpoints_aligned_20261211/main_gated_pnorm_s42 --final
python scripts/bellinge_retrain_20261211.py results/checkpoints_aligned_20261211/main_gated_pnorm_s42
python scripts/interval_transfer_retrain_20261211.py results/checkpoints_aligned_20261211/main_gated_pnorm_s42
python scripts/aggregate_bellinge_m8_20261213.py
python scripts/continuity_secondary_diag_20261214.py results/checkpoints_aligned_20261211/main_gated_pnorm_s42 results/checkpoints_aligned_20261211/nocont_gated_pnorm_s42
python scripts/aggregate_continuity_secondary_8seed_20261214.py
python scripts/audit_coverage_saved_20261213.py
python scripts/obs_comparison_20261211.py --ensemble-dir results/checkpoints_aligned_20261211/main_gated_pnorm_s42 --final
python scripts/runtime_benchmark_20261213.py --device cpu --output results/runtime_benchmark_cpu.json
```

Bellinge uses the separately obtained target inputs under `BELLINGE_DATA_ROOT`,
the locked event catalog, feature masking, output-grid rainfall, node-head-only
adaptation, and matched pretrained/random controls. Runtime SWMM measurement is
opt-in with `--time-swmm`; its default only measures the surrogate and reads saved
simulation timing metadata. All benchmark study assets remain external.

New parameter-set workflow:

```sh
python scripts/run_newparams_20261211.py run --workers 8
python scripts/build_memmap_newparams_20261211.py
python scripts/eval_newparams_20261211.py results/checkpoints_aligned_20261211/main_gated_pnorm_s42 --groups train6,val2022 --final
```

Independent 2025 workflow (after providing the private raw archive paths used by
the preparation script). Simulation uses the same timestamp-corrected runner;
pass the new catalog, raw rainfall directory and a distinct output directory:

```sh
python scripts/prep_independent_2025_20261213.py
python scripts/build_rain_timecorrected_2025_20261213.py
python scripts/run_full_swmm_ensemble_timecorrected_v2.py --catalog data/event_catalog_independent2025.json --rain-dir data/rainfall_raw_2025 --out-dir results/swmm_independent2025_20261213 --workers 6
python scripts/build_memmap_independent2025_20261213.py
python scripts/eval_independent2025_20261213.py --device cpu
python scripts/conformal_event_sensitivity_m8_20261213.py --device cpu
```

The independent evaluator reuses the saved 2023 quantiles and the original metric
AST, verifies a 2024 coverage gate, and writes separate 2025 outputs. Calibration
sensitivity resamples whole calibration storms for frozen ensembles. The saved
coverage audit instead resamples evaluation events while keeping quantiles fixed.
`src/analysis/generate_fig_glue_screening_corrected_v2.py` renders the
observational screening diagnostic from private calibration CSV/JSON inputs.
`train_member_pair_20261211.py` is retained only for the documented parameter-effect
pilot; it is not the full model's training entry point.

Private prerequisites include corrected simulation archives and manifests, event
catalogs, raw and timestamp-corrected rainfall, network inputs, observation archives,
station mappings and QC flags, memmaps, completed five-member checkpoint folders,
and saved evaluation/trajectory outputs. Typeset cross-checks require the private
typeset manuscript and supplement: supply `--manuscript` and `--supplement` to
`scripts/aggregate_final_20261211.py`, and `--manuscript` to
`scripts/aggregate_nocont_8seed_20261214.py`. Neither script supplies manuscript
path defaults. Input paths are preserved. Output prefixes were renamed to
`newparams_eval_20261211`, `trajectory_eval_20261211`,
`obs_comparison_out_20261211`, `memmap_newparams_20261211`, and
`swmm_newparams_20261211`; authorized output archives must be placed under these
new names in `results/` for public consumers to find them. Some historical
scripts also require their earlier private configuration or artwork.

## Archived v1.0.2 workflow and mappings

The remainder documents the separate earlier protocol. Its figure numbers are
historical and do not identify the current main-text figures above.

# Study workflows and result-to-code map

The final protocol is gauge401fix, with the corrected rainfall timestamps and
explicit AWS 401 selection. Filenames containing `timecorrected_v2` can be
historical names retained by final diagnostics; use this map, not the filename
alone, to identify the calculation.

| Result | Entry point | Inputs |
| --- | --- | --- |
| Primary depth metrics and empirical intervals | `src.evaluate` | gauge401 config; loop 300, seed 42; `val_modelsel` or `test_temporal`; `val_conformal` for intervals |
| Matched continuity/operator comparison | `scripts/run_final_protocol.py` | eight seeds, three final configs, loops below |
| Fixed-300s, peak-flux-normalized continuity diagnostic | `src.evaluate:compute_continuity_violation` | ALL graphs in chosen split; `continuity_violation_pct` |
| Event-dt, unnormalized continuity diagnostic (S6) | `src.evaluate:compute_primary_continuity_violation` | ALL graphs in chosen split; `primary_continuity_violation_pct` |
| Figure 6 trajectories | `src.analysis.generate_fig6_prediction_intervals_gauge401fix` | loop 300 and final loaders |
| Node-depth quartiles / Figure 7 | `src.pernode_coverage_gauge401fix`, then `src.analysis.generate_fig7_pernode_coverage_gauge401fix` | final 2024 predictions, node-level CSV |
| Calibration sensitivity | `src.loo_bootstrap_conformal_gauge401fix` | event-block LOO/bootstrap; not a significance test |
| Bellinge primary zero-shot/adaptation | `bellinge.bellinge_primary_gauge401fix` | loop 300; locked 20-event target archive |
| Matched pretrained/random control | `bellinge.bellinge_exact_matched_gauge401fix` | loops 300-307; identical node-head initialization within each pair |
| Figure 8 | `src.analysis.generate_fig9_bellinge_two_panel_gauge401fix` | original cache by default; panel (a) designated primary values, panel (b) separate illustration execution |
| Reuse of Seocho intervals on Bellinge | `scripts/recompute_bellinge_interval_transfer_final.py` | loop 300 calibration and Bellinge prediction cache |
| Observational behavioral screening | `scripts/evaluate_calibration_timecorrected_v2.py` | all 50 corrected SWMM sets and restricted sensor records |

| Outer seed | GATv2 + continuity | GATv2 without continuity | GCN + continuity |
| --- | --- | --- | --- |
| 42 | 300 | 310 | 320 |
| 100 | 301 | 311 | 321 |
| 200 | 302 | 312 | 322 |
| 300 | 303 | 313 | 323 |
| 400 | 304 | 314 | 324 |
| 500 | 305 | 315 | 325 |
| 600 | 306 | 316 | 326 |
| 700 | 307 | 317 | 327 |

Every outer seed is a five-member ensemble. The release consolidates the original
`recompute_continuity_fullsplit_gauge401fix.py`,
`recompute_primary_continuity_diag_final.py`, and
`eval_gcn_ablation_batch_gauge401fix.py` tasks into `src.evaluate` and the final
runner. Existing manuscript JSONs are not overwritten by this consolidation.
The two residual definitions remain distinct and neither validates physical
conduit flows. Pooled NSE is computed over all evaluated node-time samples.

## Running the workflows

Run these commands from the repository root after supplying the authorized inputs
listed in [Data and Protocol](DATA_PROTOCOL.md). Final configurations are
`configs/config_gauge401_fix_v1*.yaml`.

### Primary and matched evaluation

Check input files and the primary checkpoint ensemble:

```sh
python scripts/check_release_inputs.py --checkpoint results/checkpoints/loop_300
```

Evaluate the primary model on the temporal split:

```sh
python -m src.evaluate --config configs/config_gauge401_fix_v1.yaml --checkpoint results/checkpoints/loop_300 --loop_id 300 --seed 42 --eval_split test_temporal --output results/release_reproduction/primary_test.json
```

The evaluator requires a complete checkpoint ensemble and calculates pooled depth
metrics, timestep-conditioned intervals and both continuity diagnostics over the
chosen split.

Preview all eight-seed, three-arm evaluations, then summarize completed runs:

```sh
python scripts/run_final_protocol.py
python scripts/run_final_protocol.py --action summarize
```

Add `--execute` to the first command to run evaluation, or use
`--arms with_continuity --seeds 42` to select the primary arm and seed. Outputs
are saved in `results/release_reproduction`. Summaries report means, sample
standard deviations and paired differences.

### Training

Preview training for the primary ensemble:

```sh
python scripts/run_final_protocol.py --action train --arms with_continuity --seeds 42
```

Add `--execute` to start training. Replacing existing training or evaluation
artifacts requires `--overwrite` on the corresponding direct command.

### Diagnostics and figures

```sh
python -m src.pernode_coverage_gauge401fix --config configs/config_gauge401_fix_v1.yaml
python -m src.loo_bootstrap_conformal_gauge401fix --config configs/config_gauge401_fix_v1.yaml
python -m src.analysis.generate_fig6_prediction_intervals_gauge401fix --config configs/config_gauge401_fix_v1.yaml
python -m src.analysis.generate_fig7_pernode_coverage_gauge401fix
```

These commands perform inference or post-processing. Figure 6 uses the primary
checkpoint ensemble; Figure 7 reads the node-coverage CSV from the first command.

### Cross-catchment adaptation

The following commands perform node-head fine-tuning:

```sh
python -m bellinge.bellinge_primary_gauge401fix --config configs/config_gauge401_fix_v1.yaml
python -m bellinge.bellinge_exact_matched_gauge401fix --config configs/config_gauge401_fix_v1.yaml
```

Set `BELLINGE_DATA_ROOT` to use an alternative target-data location. The matched
control uses identical node-head initial weights within each pair and reports
raw pooled NSE as its primary metric.

Recreate Figure 8 from its original prediction cache:

```sh
python -m src.analysis.generate_fig9_bellinge_two_panel_gauge401fix --node 430 --sample 70
```

The default is plot-only and requires the cache. `--recompute` explicitly starts
a new 150-epoch fine-tuning run; specify a new `--cache` path to preserve the
original. Panel (a) uses designated primary-run values, while panel (b) displays
a separate execution. The displayed series NSE is a single-trajectory metric,
distinct from the node-level aggregate.

Evaluate reuse of source-catchment interval widths on Bellinge:

```sh
python scripts/recompute_bellinge_interval_transfer_final.py
```

## Historical modules

`config_timecorrected_v2*.yaml`, `src/run_matched_ablation.py`,
`src/run_extended_ablation.py`, and `src/data/select_events.py` are historical,
not final protocol instructions. Their old selectors/ablation CLIs are disabled;
helpers remain available to avoid breaking imports. Older Bellinge and figure
modules are also retained as supporting code for final modules. Run only the
entry points listed above for final results. Historical significance-test code
is not used by the final descriptive-summary runner.

The earlier-checkpoint runtime benchmark is not remeasured by this release.
Availability of a generator is not evidence that the manuscript numbers have
been reproduced in a new environment. Check hashes, checkpoint lineage, data
versions and split membership before comparing new outputs with the manuscript.
