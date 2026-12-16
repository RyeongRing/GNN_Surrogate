# Release verification

## Trimmed tree: 2026-12-16

Zenodo v1.1.1 ([DOI 10.5281/zenodo.25221657](https://doi.org/10.5281/zenodo.25221657)) is the archived snapshot cited by the paper. This main-branch tree applies the approved source trim to that snapshot; it does not create a new scientific result.

The final inventory has 83 tracked files: 82 allowlisted inputs and the generated `SHA256SUMS.txt`. There are 71 Python files and one YAML configuration. The 27 selected files were removed with `git rm`; both unresolved pilot scripts remain. The four current plot renderers were synchronized with the final local sources and scrubbed of removed-source references and network-input dependence in the Fig. 6 display code. Fig. 8 now accepts the eight-seed summary. All allowlisted text bytes are UTF-8/LF; checksums cover their exact working-file bytes and omit the checksum file itself.

Executed using the available project environment (Python 3.11.15, torch 2.12.0.dev20260408+cu128, torch-geometric 2.8.0, NumPy 2.4.6, pandas 3.0.3):

- Explicit `py_compile` succeeded for all 71 Python sources; bytecode from the successful check was confined to a workspace scratch directory and removed.
- The remaining base YAML parsed successfully.
- `python -m pytest -q tests/` could not start because pytest is not installed in that environment.
- `python -B -m unittest discover -s tests -v`: all 23 tests passed, including 21 current command-line help invocations, base config, strict shared loaders, five-member completion/identity checks, memmap split consistency, current plot-only Bellinge cache/summary behavior, conformal quantiles, continuity aggregation and source-export guards. The synthetic fixture relationship between test modules is preserved.
- `scripts/build_source_release.py --check` validated the final 82-file allowlist. The manifest equals tracked paths excluding `SHA256SUMS.txt`; all 82 exact-byte SHA256 values were verified.
- Static local import scanning found no missing repository modules; retained sources contain no removed filename/module references. There are no hits for the requested disallowed prose terms in final tracked text.
- No `.inp`, `.rpt`, `.out`, `.shp`, `.npy`, `.npz`, `.pt` or `.csv` files are tracked. The four renderers contain no embedded local absolute paths, literal network IDs/coordinates or network-input references.

An initial `tempfile` compile directory received restrictive Windows permissions before bytecode could be written. Its empty `.syntax-check-49lw9za9/` directory could not be removed or have its ACL reset under the current permissions. Compilation was rerun successfully using a directory created with inherited workspace permissions. The leftover empty directory is outside the tracked/exported inventory; it contains no study data.

The preflight now optionally checks current memmap catalog/set/split membership and recorded config path, array dimensions, and five-member checkpoint/DONE/history consistency. The builder records no input content hashes, so these structural checks cannot certify historical input-byte identity. Separate Bellinge, observation, newparams, 2025 and S8/S9 protocols remain outside preflight coverage; see [Data and Protocol](DATA_PROTOCOL.md).

## Historical checks (not the current inventory)

The v1.1.1 maintenance record dated 2026-12-15 reports identifier/comment and observation-label changes, followed by compilation, unit tests and exporter checks. The v1.1.0 record dated 2026-12-15 reports 92 Python files, 22 synthetic tests and 109 allowlisted files under Python 3.11.15. An earlier verification record dated 2026-09-29 reports 18 tests, 15 CLI help invocations, six YAML configurations, strict missing-checkpoint/data-manifest rejection, continuity/quantile/tiny-graph regressions, source-export guards and a read-only integration check on authorized local artifacts with no saved predictions. These counts describe their historical snapshots only.

That historical software environment was reported as torch 2.14.0+cpu, torch-geometric 2.8.0.post1, NumPy 2.2.6 and pandas 3.0.5. It is distinct from the environment used for this trim and is not a verified original training/benchmark specification. Current dependency ranges remain portability guidance.

## Limits

No training, SWMM simulation, study inference, numerical-table reproduction, runtime measurement or rendering on private study inputs was performed. The synthetic Fig. 8 regression checks saved-data control flow and metadata with image saving mocked; it does not certify the paper image. Tests and source synchronization do not close the missing safe producer chains for Figs. 1-3, S8 illustrations or S9 sensitivity, all-arm stopping/sign summaries, pilot decision provenance, original training environment or external ordered/hash manifests. See [Results Map](RESULTS_MAP.md).

The Seocho SWMM `.inp` and network/coordinate data are confidential and never distributed. Confidential data and derivatives remain external. This checkout review makes no claim about historical Git objects or other release assets. No commit, push, remote operation, training run or publication was performed.
