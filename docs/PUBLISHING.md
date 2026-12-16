# Source-only publication

This tree contains software, one shared configuration, documentation and synthetic tests. Zenodo v1.1.1 ([DOI 10.5281/zenodo.25221657](https://doi.org/10.5281/zenodo.25221657)) remains the archived snapshot cited by the paper; the main branch is a trimmed tree. The MIT License covers source, subject to separate data-provider rights.

The Seocho SWMM `.inp` and network/coordinate data are confidential and never distributed. Exclude network geometry/connectivity, GIS, station-node mappings, native observations, simulated outputs, checkpoints, prediction caches and restricted figures, including renamed or compressed copies. No study datasets, including Bellinge inputs, are bundled.

Review coordinate-bearing CSVs, canonical `edge_index`/`edge_attr` and static/node arrays, memmaps, graph objects and metadata: extensions alone do not establish safety. Figure/provenance sidecars can contain node IDs, runtime paths, station joins and private inputs. Numeric geography or topology embedded in an otherwise allowed Python/YAML/Markdown file is also restricted. A reduced source tree does not certify privacy or complete reproduction.

## Export a reviewed snapshot

The trimmed allowlist has 82 tracked input files (83 tracked files including the generated checksum manifest). It includes `PUBLIC_FILES.txt` itself and excludes `SHA256SUMS.txt` as an input. From the repository root:

```sh
python scripts/build_source_release.py --check
python scripts/build_source_release.py --output ../gnn_surrogate_trimmed_snapshot_20261216
```

Use a new destination outside the working repository. The exporter copies exact allowlisted bytes and generates SHA256 checksums; it never includes `.git` or recursively copies directory contents. Linked/reparse paths, disallowed extensions, oversized or non-UTF-8/binary files and recognizable credentials are rejected. Content and rights review is still required. No export, commit, upload or remote change is implied by running `--check`.

For this trim, all allowlisted text files use UTF-8/LF. `SHA256SUMS.txt` hashes exactly the working-file bytes of all 82 allowlisted files, without a self-hash. The exporter preserves those bytes. If Git line-ending conversion changes a later checkout, regenerate and verify checksums for the intended export before sharing it.

Upload only an inspected source snapshot under the intended publication process. Do not upload research history or external study inputs. `.gitignore` does not protect already tracked content or old commits. A source confidentiality review of this checkout makes no claim about historical Git objects, releases or other branches. Required external inputs and unresolved producer gaps are documented in [Data and Protocol](DATA_PROTOCOL.md) and [Results Map](RESULTS_MAP.md).
