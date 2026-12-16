# Current-paper result map

Scope: main Figs. 1-8, Tables 1-10, and supplementary sections S1-S15 in `paper/manuscript_r1_20261211.tex` and `paper/supplementary_r1_20261211.tex` (private manuscript inputs). Section order determines numbering; several TeX labels retain earlier numbers. Tables are assembled in TeX from saved analysis results; a producer need not emit final LaTeX.

## Shared production chain

The locked external catalog and raw rainfall feed `scripts/prepare_timecorrected_rainfall_v2.py` and `scripts/run_full_swmm_ensemble_timecorrected_v2.py`. The latter uses `src/data/swmm_ensemble.py`, `rainfall.py` and `ensemble_io.py` for the corrected teacher archive. The corrected dataset adapter, `src/models/aligned_rain.py` and `src/train.py` supply `scripts/build_memmap_20261211.py`. Train five members with `scripts/train_member_20261211.py`; load through `src/retrain_io_20261211.py`; evaluate with `scripts/eval_aligned_ensemble_20261211.py`. Use the arm/seed settings and 60 epochs/patience 15 from the README. Evaluation uses fixed 2023 quantiles; `--final` enables 2024.

The Seocho SWMM `.inp` and network/coordinate data are confidential and never distributed. All output arrays, node tables and sidecars described here remain external. See [Data and Protocol](DATA_PROTOCOL.md).

## Main figures

| Figure / included basename | Producer, input and selection |
| --- | --- |
| 1 / `fig1_study_area.png` | No complete exported source chain. Local-only `scripts/fix_fig1_graticule_20261213.py` edits an existing archived map and contains geographic constants; it is not a complete renderer. |
| 2 / `fig2_network_stations.png` | No verified exact renderer. Network and monitoring geography require confidentiality review. A generic network parser does not establish figure provenance. |
| 3 / `research_flow_sequential.png` | Local-only `scripts/render_fig3_sequential_20261215.py` patches archived artwork. Its complete safe artwork/font/source chain is not exported. |
| 4 / `fig4_swmm_validation.png` | `src/compute_swmm_raw_performance_gauge401fix.py` writes `results/timecorrected_v2/swmm_raw_performance_gauge401fix.json`; `src/analysis/generate_fig_swmm_validation_gauge401fix.py` renders it. Private observations/mapping and teacher sets 7/31/46 are required. Copy/rename its output `fig_swmm_validation_gauge401fix.png` to the included basename. |
| 5 / `fig5_ablation.png` | `src/analysis/generate_fig5_ablation_8seed_20261214.py`: panel (a) reads `results/final_aggregate_20261211/nocont_8seed_summary.json`; panel (b) reads `results/continuity_secondary_20261214/summary_8seed.json`. The retained `generate_fig5_violation_layout_20261214.py` supplies the same style functions as the final local helper. All eight full/no-continuity seeds must be aggregated first. |
| 6 / `fig6_prediction_intervals.png` | `src/analysis/generate_fig6_typical_sample_20261214.py <full-seed42-dir> --final --out paper/figures/fig6_prediction_intervals.png`. Current ensemble and memmap, 2023 timestep conformal calibration, exclusive depth quartiles. Choose the representative node by standardized depth/coverage distance and independently choose its median-trajectory-NSE sample in each panel. Uses array indices without reading a network input. |
| 7 / `fig7_pernode_coverage.png` | `scripts/pernode_coverage_retrain_20261211.py --ensemble-dir <full-seed42-dir> --final` writes `pernode_coverage.csv`; `src/analysis/generate_fig7_retrain_20261211.py --ensemble-dir <full-seed42-dir> --final --out paper/figures/fig7_pernode_coverage.png` plots its depth/coverage fields. CSV coordinates are private and not used for plotting. |
| 8 / `fig8_bellinge_transfer.png` | `scripts/bellinge_retrain_20261211.py` and `scripts/interval_transfer_retrain_20261211.py` for each of eight full seeds, then `scripts/aggregate_bellinge_m8_20261213.py`. `src/analysis/generate_fig9_retrain_20261211.py <full-seed42-dir> --final --series-pct 75 --m8-summary results/final_aggregate_20261211/bellinge_m8_summary.json --out paper/figures/fig8_bellinge_transfer.png`. Panel (a) uses eight-seed means/sample SD; panel (b) selects the 75th-percentile qualifying series in the seed-42 cache. Historical filename 9 means current paper Fig. 8. |

The four current renderers have been synchronized with the final local sources and scrubbed. The prior Fig. 8 aggregate-option mismatch is resolved in source; exact visual reproduction still requires the private saved inputs and fonts and has not been executed. All sidecars are private; they can contain runtime paths, sample identifiers and node indices.

## Main tables

| Table / TeX label | Calculation and saved inputs |
| --- | --- |
| 1 / `tab:performance` | Current member trainer -> aligned evaluator `eval.json` -> `scripts/aggregate_final_20261211.py`; full eight seeds vs summary rainfall five, pooled accuracy and 2023-calibrated intervals. |
| 2 / `tab:traj` | Aligned evaluator trajectory/variance/dynamics/peak/false-wet metrics and `pertraj_<split>.npz`; `scripts/traj_diagnostics_from_npz_20261212.py` and general aggregate. |
| 3 / `tab:traj_events` | Same evaluator and trajectory diagnostics, current memmap event/time metadata, then per-event aggregation. |
| 4 / `tab:traj_quartiles` | `traj_diagnostics_from_npz_20261212.py` -> `traj_diag_<split>.json` -> general aggregate; evaluator supplies depth-quartile coverage, diagnostics supply depth ranges/counts/trajectory metrics. |
| 5 / `tab:ablation` (aliases `tab:baseline`, `tab:decomp`) | All five README arms, current trainer/evaluator/trajectory diagnostics -> general aggregate; `scripts/aggregate_nocont_8seed_20261214.py` supplies eight-seed no-continuity extension. |
| 6 / `tab:ablation_2024` | Same component comparisons on frozen 2024 evaluation (`--final`). |
| 7 / `tab:param_groups` | `scripts/run_newparams_20261211.py` -> `scripts/build_memmap_newparams_20261211.py` -> `scripts/eval_newparams_20261211.py` -> general aggregate; matched original/unseen libraries, G1 train6/G2 2022/G3 2024, eight full seeds. |
| 8 / `tab:param_distance` | Current unseen evaluator `distance_report`/`per_set`, normalized LHS distance terciles -> general aggregate. |
| 9 / `tab:param_effect` | Current unseen evaluator `param_effect` across matched events/seeds -> general aggregate; mean/peak centered effects. Retained effect pilot is not this final checkpoint set. |
| 10 / `tab:obs_compare` | `scripts/obs_comparison_20261211.py --ensemble-dir <full-seed42-dir> --final`: k* selection, GNN prediction, native/T100/common masks, primary/S1/S2/S3 scores and paired station-event bootstrap. Distinct from raw SWMM diagnostic. |

## Supplementary sections (actual S1-S15 order)

| Section / included labels | Producer or provenance limit |
| --- | --- |
| S1 SWMM agreement / `tab:swmm_raw` | Same raw diagnostic as Fig. 4, sets 7/31/46, authorized observation mapping/QC and teacher arrays. |
| S2 GLUE-style screening / `fig:glue_screening` | `scripts/evaluate_calibration_timecorrected_v2.py` imports metric helpers from `scripts/evaluate_calibration_50sets.py`; corrected calibration CSV/audit -> `src/analysis/generate_fig_glue_screening_corrected_v2.py` -> `fig_glue_screening_corrected_v2.png`. Behavioral-subset history has no matched numerical export. |
| S3 Cross-catchment transfer | Current Bellinge retraining and interval transfer, same ordered locked catalog/masking as shared loader. |
| S4 GCN substitution / `tab:s5_gcn_perseed` | Member trainer `--arm gcn --decoder gated --param_norm`, three shared seeds -> current evaluator/general aggregate. |
| S5 Continuity / `tab:s6_primary_diag`, `tab:s6_secondary` | `scripts/continuity_diag_retrain_20261211.py` supplies training-consistent event residuals; `scripts/continuity_secondary_diag_20261214.py` uses `src.evaluate.compute_continuity_violation` with fixed 300 s, node peak-flux scaling and 0.01 tolerance -> `scripts/aggregate_continuity_secondary_8seed_20261214.py`. Both full/no-continuity eight seeds; use `--final` where offered. |
| S6 Hyperparameters/seed mapping | Shared base YAML/current CLI, member seed `100s+m`. Thirty-event selection history lacks a matched numerical export. The two pair/effect pilot scripts remain pending provenance confirmation. |
| S7 Random-backbone control / `tab:s8_main` | Current Bellinge retraining matched controls and eight-seed aggregate; shared loader's CPU member-seed initialization/reset policy. |
| S8 Local adjustment / `fig:s9_short09_calib_val_hydrographs`, `fig:s9_short09_2024_hydrographs` | No complete exported chain for `fig_short09_e001_e005_e169_hydrographs.png` or `fig_short09_2024_holdout_hydrographs.png`. Local-only redraw/holdout/calibration scripts need review and exact input/output matching. Keep `src/compute_swmm_raw_performance.py`: it is in the local holdout chain. The reported 749-point/NSE diagnostic needs those private protocols. |
| S9 Imperviousness / `tab:s10_imperv_sensitivity` | Uniform/strict/extended GIS teacher comparison, ten events/set 7, predates forcing correction. Exact producer and locked input/output versions are missing; unrelated validation code does not close this gap. |
| S10 Configuration / `tab:s11_config`, `tab:s11_swmm_ranges` | Base YAML, current member CLI, aligned rainfall/model modules, graph builder, corrected dataset, `swmm_ensemble.PARAM_RANGES`; per-network feature/infiltration counts depend on private input. |
| S11 Retraining / `tab:s12_armvalues_2022`, `tab:s12_armvalues_2024`, `tab:s12_scaling_effects` | Current evaluator/trajectory diagnostics/general aggregate plus eight-seed no-continuity extension; unseen evaluator for scaling effects on seed-42 full/summary/raw-gated models. |
| S11 signs/stopping / `tab:s12_signs`, `tab:s12_stopping` | Current event metrics, histories/DONE and checkpoint best epochs are preserved. No-continuity aggregate exports event-seed signs and stopping summaries. Full all-arm stopping and summary/GCN event-seed sign exporters remain missing; general aggregate's positive-event count is not the event-seed statistic. |
| S11 runtime / `tab:s12_runtime` | `scripts/runtime_benchmark_20261213.py`, seed-42 full, all 250 2024 samples, `--time-swmm 10` and authorized `--swmm-exe` for matched native reruns. Hardware/threads/timing scope must match; saved archive times alone are insufficient. |
| S11 coverage / `tab:s12_coverage`, `tab:s12_coverage_events` | Current evaluator quartiles, current per-node producer, `scripts/audit_coverage_saved_20261213.py` on canonical private graph/saved coverage arrays: degree groups, five 2024 event summaries, 10,000 whole-event draws with saved 2023 quantiles fixed. |
| S11 pilot outcomes | Exact executed decoder/seed-100/scaling/precision runs and outcome-to-log mapping remain unavailable. CLI precision switches alone do not reproduce timing claims. |
| S12 Observations / `tab:s13_eligibility`, `tab:s13_delta_2022`, `tab:s13_station_2024`, `tab:s13_delta_2024`, `tab:s13_uncertainty` | Current observation comparison: eligibility, station/event scores, pooled contrasts, masks/QC, uncertainty and three sensitivities. Private mapping rows are external. |
| S13 Unseen sets / `tab:s14_events`, `tab:s14_adequacy`, `tab:s14_boundaries`, `tab:s14_marginal`, `tab:s14_spread` | Current newparams runner/memmap/evaluator/general aggregate; 17 locked events, 425 unseen teacher runs; boundary/interior/marginal groups, distance/spread/correlation/effect diagnostics. |
| S14 Independent season / `tab:s16_independent2025` | `scripts/prep_independent_2025_20261213.py` -> `scripts/build_rain_timecorrected_2025_20261213.py` -> corrected SWMM runner with explicit new catalog/raw rainfall/output -> `scripts/build_memmap_independent2025_20261213.py` -> `scripts/eval_independent2025_20261213.py`. Frozen eight ensembles, saved 2023 quantiles, 2024 gate. |
| S14 Calibration-storm sensitivity / `tab:s16_calibration_sensitivity` | `scripts/conformal_event_sensitivity_m8_20261213.py`, current evaluator load/predict, frozen 2024 samples; recompute 2023 full/omit-one/single/bootstrap quantiles, 2,000 shared storm draws and numerical-bound checks. Distinct from evaluation-event resampling above. |
| S15 Literature / `tab:lit_compare`, `tab:lit_compare_transfer` | Manual synthesis in TeX/bibliography; no computation in this repository. |

## Live supporting dependencies

Keep `src/data/select_events.py`: its detection helpers support 2025 preparation, although its disabled selector CLI does not regenerate the original catalog. Keep `bellinge_exact_matched_corrected_v2.py`, `bellinge_validate_loop24.py`, and `bellinge_scratch_baseline.py`: shared current Bellinge loading imports their dataset/masking/random-model helpers. Keep `scripts/pertraj_eval_final_20261211.py`: the current independent evaluator reuses metric function AST from it. Shared `src/train.py`, `src/evaluate.py`, checkpoint utilities and the base model remain part of the scientific closure.

Software checks and source synchronization do not resolve absent data, missing exact producer chains, table-level gaps or original training-environment provenance. [Verification](VERIFICATION.md) distinguishes those limits from executed synthetic checks.
