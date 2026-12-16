# Input data and locked protocol

Run commands from the repository root. YAML paths are relative to that root; authorized external absolute paths also work. The Seocho SWMM `.inp` and network/coordinate data are confidential and never distributed. The restriction also covers derived topology, static features, mapping tables, simulation archives, weights, caches, spatial plots and private sidecars.

## Seocho source inputs

| Input | Default location | Required content |
| --- | --- | --- |
| Network | `inp_versions/seocho_imperv_landcover_strict.inp` | Authorized study model with unchanged infiltration method |
| Catalog | `data/event_catalog.json` | Locked ordered 92-event records and split labels |
| Raw rainfall | `data/rainfall_raw/AWS_4*.csv` | CP949 provider files: station ID/name, datetime, hourly rainfall |
| Shifted rainfall | `data/rainfall_timecorrected_v2/` | Once-shifted files and `rainfall_transform_manifest.json` |
| Teacher archive | `results/swmm_timecorrected_v2_gauge401_fix/` | `run_manifest.json`, every `{event_id}/{set_id:03d}.npz` |
| Memmap | `results/memmap_gauge401fix_20261211/` | Complete arrays, index/splits/config metadata and `DONE` |
| Ensembles | `results/checkpoints_aligned_20261211/<arm>_<decoder>_s<seed>/` | Five member checkpoints, five `DONE_00`...`DONE_04`, five `history_00.json`...`history_04.json`; scaled models use `_pnorm` before `_s<seed>` |
| Observations | `data/observations/` | Provider's native water levels, time bases, eligibility and QC inputs |
| Station mapping | `data/station_node_mapping.csv` plus protocol-specific mappings | Authorized station/network join; observation analysis also needs the teacher/V8 mapping and native SWMM outputs used by its mask comparisons |

Catalog rows include `event_id`, `start`, `end`, `regime` (A/B/C), and `split`. The locked counts are 64 `calib`, 10 `train_noobs`, six `val_modelsel` (2022), seven `val_conformal` (2023), and five `test_temporal` (2024). Both `calib` and `train_noobs` form the 74-event surrogate training set. Observational screening's `calib` label is distinct from interval calibration on `val_conformal`. `configs/config_gauge401_fix_v1.yaml` checks these counts. The disabled selector CLI does not recreate the original catalog; `src/data/select_events.py` remains because 2025 preparation uses its event-detection helpers.

Each teacher NPZ stores `node_depth` (N,T), `link_flow` (E,T), `node_names`, `link_names`, `param_set` (seven values), and `meta` (a JSON string with event/set/timestep identity); see `src/data/ensemble_io.py`. Parameter order is `n_conduit`, `n_imperv`, `dstore_imperv`, `dstore_perv`, `inf_max`, `inf_min`, `inf_decay`. The last three field names encode Green-Ampt suction head, hydraulic conductivity and initial moisture deficit in this model. Preserve the original infiltration-method settings.

All events have sets 0-49: 4,600 runs. The corrected archive manifest declares `report_lead_steps: 6` and `event_specific_lag_optimisation: false`. Remove six 10-minute pre-event reports before resampling to 100 output timesteps. Physical spacing is `REPORT_STEP * (T_in - 1) / 99` seconds; the separate Bellinge protocol has no Seocho lead trimming.

Both preparation and SWMM generation consume raw rainfall and apply -60 minutes exactly once, with AWS 401 explicitly selected:

```sh
python scripts/prepare_timecorrected_rainfall_v2.py --source data/rainfall_raw
python scripts/run_full_swmm_ensemble_timecorrected_v2.py --rain-dir data/rainfall_raw --dry-run
```

Remove `--dry-run` to generate the archive, or supply the matching existing archive. Do not apply the default shift to the already shifted mirror. The loader's `rainfall_timestamp_shift_minutes: 0` refers to this prepared mirror. Keep all 50 sets irrespective of screening rank. Optional observational screening uses `scripts/evaluate_calibration_timecorrected_v2.py --observations data/observations`.

## Current memmap and checkpoint identity

The memmap contains `y.npy`, `x.npy`, `rain_aligned.npy`, `rain72.npy`, `dt.npy`, `edge_index.npy`, `edge_attr.npy`, `meta.json`, and `DONE`. Metadata records S/N/T/F, the ordered event/set index, train/selection/calibration/evaluation split indices and the base config path. Arrays and metadata carry restricted network information and are never exported.

Each checkpoint records `model_state`, `val_loss`, `epoch`, `arm`, `decoder`, `seed`, `member`, `member_seed`, `base_cfg` and `amp` (absent in older pilots means false). Five member identities must be 0-4, with `member_seed = 100 * seed + member`; arm, decoder, seed, precision and base config must agree across members. Completion records contain `best_val` and executed `epochs`; histories contain ordered epoch/train/val/timing entries. Shared loading rejects incomplete or inconsistent ensembles. Preserve their hashes and exact provenance externally.

```sh
python scripts/check_release_inputs.py --current --checkpoint results/checkpoints_aligned_20261211/main_gated_pnorm_s42
```

This preflight checks the original Seocho catalog, complete teacher archive, lead and rainfall manifests. `--current` additionally checks memmap completion, dimensions, recorded config path and exact catalog/set/split membership; with `--checkpoint` it inspects five trusted checkpoints and matching DONE/history metadata without building a model or running inference. Without `--current`, checkpoint checking covers file existence only. Load only trusted checkpoint files.

The builder does not record original input content hashes in the memmap metadata. Therefore structural membership/config checks do not prove historical array-content identity. Maintain an external ordered manifest with catalog/rainfall/INP/config/archive/memmap/checkpoint SHA256 identities. The preflight does not validate the separate Bellinge, observation, newparams, 2025, local-adjustment or GIS protocols; their input requirements are below. File checks do not establish numerical reproduction.

## Ordered external manifests and Bellinge

The exact event IDs, dates, set order, source hashes and observation availability must come from the authorized locked package. This repository supplies no replacement event list or guessed hashes. For every workflow retain an ordered manifest of `(event_id, set_id, split, start, end, relative input path, SHA256)`, together with configuration, input model, rain transform and output identities. Preserve the memmap index and catalog ordering; counts alone are insufficient.

Set `BELLINGE_DATA_ROOT` to a directory containing `7_SWMM/BellingeSWMM_v021_nopervious.inp`, `7_SWMM/rg_bellinge_Jun2010_Aug2021.dat`, and `ensemble/{event_id}/{set_id:03d}.npz` (default `data/bellinge`). Published upstream availability does not include the study's processed model, locked catalog or output archive automatically.

Current `src/retrain_io_20261211.py` uses `BELLINGE_CAT` from `bellinge/bellinge_validate_loop24.py`: `results/bellinge_event_catalog_loop24.json`. Preserve its exact 20-event order: 15 adaptation events followed by five held-out events, sets 0-19, 400 samples. A prior strict display catalog (`results/bellinge_event_catalog_loop24_20event_strict.json`) is a different artifact and must not be substituted. The current loader uses corrected dataset/masking helpers, clips reports at the documented source end date and aligns rainfall on the 60-second output grid. Four inactive conditioning features use private Seocho training means; adaptation changes only `decoder.node_head`.

For each full ensemble, current transfer scripts write `bellinge_retrain.json`, `bellinge_retrain.npz`, and `bellinge_interval_transfer.json`. Fig. 8 reads the saved NPZ fields `pred_zero_shot`, `pred_fine_tuned`, `true_fine_tuned` (sample,node,time), `test_event_ids`, `dt_seconds_per_sample`, and `first_output_offset_s`. It does not train. Supply eight-seed `bellinge_m8_summary.json` for panel (a) and seed-42 cache with `--series-pct 75` for panel (b). New adaptation is a separate study execution.

## Other current-paper inputs

| Workflow | Private inputs and output identity requirements |
| --- | --- |
| Observations (Table 10/S12) | Full seed-42 ensemble, locked catalog, teacher/V8 station mappings, eligibility/QC and native water-level records, native SWMM outputs, T100/common-mask alignment, saved reference metrics and bootstrap settings. Keep station/network joins and generated tables private. |
| Unseen parameters (Tables 7-9/S13) | Locked 17-event selection, original and newly sampled parameter manifests, 425 unseen teacher runs, matched original libraries, current newparams memmaps, eight full ensembles; retain group/distance/seed alignment. |
| Independent 2025 (S14) | Locked independent event catalog/raw rainfall/transform manifest, separate corrected teacher output/memmap, frozen eight ensembles and saved 2023 quantiles. Reuse event detection without replacing the original 92-event split. |
| Calibration-storm sensitivity (S14) | Original seven 2023 calibration storms and frozen 2024 evaluation arrays, full/omit-one/single/bootstrap quantiles, 2,000 shared calibration-storm draws and histogram error-bound settings. |
| Evaluation-event uncertainty (S11) | Saved five-event 2024 coverage arrays and fixed saved 2023 quantiles; 10,000 whole-evaluation-event draws. This does not recalibrate on resampled 2023 storms. |
| Local adjustment (S8) | Exact calibration/validation/2024 holdout catalog, parameter protocol, native runs, alignment and saved plot inputs. Complete safe producer chain is absent; do not substitute general screening scripts. |
| GIS sensitivity (S9) | Uniform/strict/extended input-model versions, ten-event/set-7 manifest and private output hashes from the historical forcing protocol. Exact producer/version provenance remains unavailable. |
| Pilot/runtime history (S6/S11) | Executed commands, checkpoint/log/timing records, hardware/threads, seeds and budgets; the two retained pilot scripts alone do not verify reported decisions or runtime. |

## External constants

Keep the loader in `src/data/private_constants.py`. Set `GNN_SWMM_PRIVATE_CONSTANTS` to an authorized JSON file, or provide `data/private_reporting_constants.json`. There are no fallback study values. Current consumers require:

- `bellinge_feature_means`: four finite numbers in order `dstore_perv`, `inf_max`, `inf_min`, `inf_decay` from the source training library.
- `observed_reference_metrics`: an object with `2022`, `2024`, `2024_S2`, from the independently archived observation-comparison reference scores.

Obsolete display-only groups have no retained consumers and are not required. Supply authorized records without embedding their numeric contents in public source. Current Bellinge figure metrics are calculated from its supplied cache and aggregate.
