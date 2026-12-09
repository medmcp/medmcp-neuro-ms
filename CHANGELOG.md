# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0] - 2026-12-09

### Added

- `ms_disability_events`: one row per subject from a long EDSS visits table: baseline EDSS, follow-up and eligibility, time to an EDSS milestone when asked, and with `cda=True` the first confirmed disability accrual, PIRA and RAW from the R package msprog. Before, this was in medmcp-cohort, where `cda=True` without a milestone still applied EDSS 6 and marked subjects at EDSS ≥ 6 at baseline ineligible for CDA.
- `ms_disability_events` refuses an output path outside the workspace. Before (in medmcp-cohort), it wrote wherever it was told.
- The image carries R and msprog 1.0.1 (MIT; NOTICE lists both), about 130 MB. Before, it had no R.
- `segment_ms_lesions_batch`: LST-AI (or FLAMeS) over a confirmed selection, a case table or a list as one background job, with `lesion_volumes.csv`, a QC picture per case and per-case errors; a re-run skips finished cases. `lesion_batch_status` and `stop_lesion_batch` follow and stop it. Before, each scan was its own tool call.
- `segment_ms_lesions_batch` reuses a finished case only while its FLAIR and T1 are the recorded files (resolved path, size, mtime_ns, SHA-256 below 2 GB) and runs it again otherwise, counted in `n_input_changed` and `rerun_input_changed`. Before, a case pointed at another file or with a rewritten file kept its old result.
- `lesion_batch_status` and `stop_lesion_batch` accept the MedMCP job id of the background job and answer for its batch; an unknown id lists the batch ids there (newest first) and points to the start result's `job_id`. Before, the MedMCP job id failed with "No lesion batch".
- The image runs background jobs (`medmcp-neuro-ms-job`; the server is now the image's default command). Before, the server was the entrypoint and no job could run.
- `ms_disability_events` and `segment_ms_lesions_batch` follow MedMCP's file convention: without `output_path` / `output_dir` the table goes to `results/medmcp/neuro-ms/` (`<visits>_disability-events.csv`, `lesion-batch-<method>/`), each table has a `.json` sidecar (the disability record moves from `.events.json` into it), and batch job records live in `.medmcp-workspace/neuro-ms/jobs`.

## [0.4.0] - 2026-12-09

### Changed

- Outputs follow MedMCP's file convention (`_outputs.py`, copied unchanged from medmcp-template; NAMING.md there). Masks and other images go beside the FLAIR, named `<stem>[_label-X]_desc-<method>[_<suffix>]`; the stats CSVs go to `<workspace>/results/medmcp/neuro-ms/` under the FLAIR's own folders (`…/neuro-ms/BraTS/patient01/`), so cases with the same file name do not collide; every output gets a `.json` sidecar (sources, tool, version, settings). An `output_dir` you name still gets everything, now with the new names. Results also return `sidecar_paths` (and LST-AI `annotated_labels_path` and `warnings`). What each tool produces is unchanged.

  | Before (in `output_dir`, default the FLAIR's folder) | After |
  |---|---|
  | `<stem>_seg-lst.nii.gz` | `<stem>_label-lesion_desc-lstai_mask.nii.gz` (beside the FLAIR) |
  | `<stem>_desc-annotated_seg-lst.nii.gz` | `<stem>_desc-lstai_dseg.nii.gz` + `<stem>_desc-lstai_dseg.tsv` (label names) |
  | `<stem>_lesion_stats.csv` | `results/medmcp/neuro-ms/<case>/<stem>_lstai_lesion-stats.csv` |
  | `<stem>_annotated_lesion_stats.csv` | `results/medmcp/neuro-ms/<case>/<stem>_lstai_region-lesion-stats.csv` |
  | `<stem>_seg-flames.nii.gz` | `<stem>_label-lesion_desc-flames_mask.nii.gz` (beside the FLAIR) |
  | `<stem>_desc-brain.nii.gz` | `<stem>_desc-hdbet.nii.gz` (beside the FLAIR) |
  | `<stem>_seg-flames_lesion_stats.csv` | `results/medmcp/neuro-ms/<case>/<stem>_flames_lesion-stats.csv` |

- `segment_ms_lesions_flair` replaces its own earlier outputs on a re-run, as `segment_ms_lesions` does, including an existing `<stem>_desc-hdbet.nii.gz`; before, it refused when any output existed. Its outputs are put in place only once the run has succeeded, so a failed run changes nothing.
- The FLAMeS weight cache in the workspace moved from `<workspace>/.medmcp/models/flames/` to `<workspace>/.medmcp-workspace/models/flames/`; an existing one is moved on first use. `$MEDMCP_FLAMES_DIR` and the weights in the image still come first.

### Fixed

- Output names: a source whose name ends in `_` or `-` (dcm2niix's `3000534_.nii.gz`) no longer gives a doubled separator (`3000534__desc-…`); `_outputs.py` from medmcp-template.


## [0.3.0] - 2026-12-07

### Changed

- The FLAMeS weights (CC BY-NC 4.0, unmodified, named in NOTICE) are in the image. Before, `segment_ms_lesions_flair` failed on first use until someone placed a 2.3 GB archive in the workspace by hand.

## [0.2.0] - 2026-12-01

### Fixed

- Image: the HD-BET download is retried up to five times. Before, one cut-off transfer from Zenodo failed the whole build (main has been red since 24 Nov).
- `segment_ms_lesions` accepts `device="cuda"` / `"cuda:N"` and refuses unknown names at once. Before, `"cuda"` reached LST-AI as `cuda:cuda` and failed only after registration and skull stripping.

### Added

- `segment_ms_lesions_flair`: MS lesions from a FLAIR alone with FLAMeS (nnU-Net v2; HD-BET first); weights CC BY-NC 4.0, fetched into the workspace on first use (pinned revision + sha256), not in the image.
- Releases: pushing `vX.Y.Z` checks the tag against `pyproject.toml` and CHANGELOG, publishes `:X.Y.Z`, `:X.Y` and `:latest` (signed, with a GitHub Release); the image and the MCP handshake report the stack's version. Before, only `:main` existed, `__version__` said 0.0.0 and the server reported the mcp library's version.
- Every tool declares its effect (read-only, writes new files, destructive) for MedMCP's approval card.
- Template alignment to the ecosystem standard (as in medmcp-totalsegmentator):
  `NOTICE` with per-component licenses and citations (LST-AI MIT, HD-BET AGPL-3.0,
  greedy Apache-2.0, FastSurfer Apache-2.0), `scripts/shared-files.txt` +
  `sync-from-template.sh`, the Template-drift workflow, and all-contributors.

### Changed

- README rewritten to the ecosystem documentation standard: tool/skill inventories,
  pipeline description, bundled-tools table with licenses, citation section with DOIs,
  hardware requirements, and template-sync docs.
- CONTRIBUTING regenerated from the current template; ci.yml re-synced (checkout v7).

- LST-AI now installs from PyPI (`lst-ai==2.0.0rc1`) instead of a git fork; picsl-greedy
  resolves from official PyPI wheels on both amd64 and arm64 (the custom aarch64 wheel
  and its build script are gone), and FastSurfer v2.5.4 is installed by LST-AI's own
  `lst_ai.fastsurfer` module rather than a git clone + requirements filtering.

### Added

- Container scaffold: `Dockerfile` + `.dockerignore` + `.devcontainer` + `just docker-build`; `org.medmcp.stack` label; `rename.sh` also renames the Dockerfile and devcontainer.json; dev-container-first contributor docs.

- Initial template scaffold: pyproject + uv, ruff + pyright strict, pytest, just, pre-commit
- GitHub Actions CI workflow (lint, format-check, pyright, pytest on py3.12 / 3.13)
- Contributor docs: README, CONTRIBUTING, CODE_OF_CONDUCT, SECURITY
- Issue and PR templates with medical-context PHI warnings
- Rename helper script for one-shot placeholder replacement
