# medmcp-neuro-ms

Multiple-sclerosis lesion segmentation for the [medmcp](https://github.com/medmcp) ecosystem. Exposes an **MCP (Model Context Protocol) server** over stdio that an LLM agent can invoke to segment MS white-matter lesions and quantify lesion load from a T1w + FLAIR pair or from a FLAIR alone. Wraps [LST-AI](https://github.com/CompImg/LST-AI) (T1w + FLAIR) and [FLAMeS](https://huggingface.co/FrancescoLR/FLAMeS-model) (FLAIR only).

<p align="center">
  <a href="https://medmcp.ai"><b>medmcp.ai</b></a> ·
  <a href="https://github.com/medmcp/medmcp">Main repository</a>
</p>

> [!NOTE]
> **This repository is for developers** who build, extend, or run the MS lesion segmentation stack from source. **If you just want to use MedMCP, you don't need this repo** — install the MedMCP app and add this stack through the workspace UI (one-click install). See [medmcp.ai](https://medmcp.ai) or the [main repository](https://github.com/medmcp/medmcp) to get started.

> [!WARNING]
> MedMCP and its ecosystem are research software under active development and are
> **not licensed for clinical use**. LST-AI and FLAMeS are research-only tools for MS
> lesion segmentation; their output is an estimate, not a clinical finding.

---

## Tool inventory

| Tool name | Description | Inputs | Outputs |
|---|---|---|---|
| `segment_ms_lesions` | Segment MS white-matter lesions on a co-registered T1w + FLAIR pair and quantify lesion load | `t1_path: Path`, `flair_path: Path`, `output_dir: Path?`, `device: "auto"\|GPU id\|"cpu"`, `already_stripped: bool`, `annotate: bool`, `threads: int` | Binary lesion mask in FLAIR space, a McDonald-region-annotated map, per-lesion stats CSVs, `total_lesion_volume_mm3`, `lesion_count`, `region_volumes_mm3`, and the resolved device |
| `segment_ms_lesions_flair` | Segment MS lesions on a FLAIR alone with FLAMeS (nnU-Net v2) | `flair_path: Path`, `output_dir: Path?`, `skull_strip: bool`, `device: "auto"\|"cuda[:N]"\|GPU id\|"cpu"` | Binary lesion mask in FLAIR space, a stats CSV, `lesion_count`, `total_lesion_volume_mm3` / `_ml`, the HD-BET-stripped FLAIR and brain volume (when `skull_strip`), `warnings` (an implausible brain volume = a failed strip), the resolved device, and the model revision and licence. A re-run replaces its own outputs |
| `list_ms_lesion_regions` | List the McDonald-criteria lesion regions LST-AI annotates | — | 4 regions |
| `segment_ms_lesions_batch` | Segment MS lesions for many cases as **one background job** (LST-AI, or FLAMeS with `method="flames"`), resumable | `output_dir` (optional; default `results/medmcp/neuro-ms/lesion-batch-<method>/`), `cases_path` (a confirmed selection from medmcp-cohort `confirm_selection`, or a table with one row per case) or `cases` (a list), `flair_role`/`t1_role` or column names when not found by name, the single-scan tools' options, `device` | `job_id` at once; per case `<output_dir>/<case_id>/` (mask, stats, `qc.png` = three axial FLAIR slices with the mask in red, `case.json`); `<output_dir>/lesion_volumes.csv`, one row per case (status, lesion count, total volume mL/mm³, per-region mm³, paths, error). A failing case is recorded and the batch goes on; a re-run skips finished cases whose FLAIR/T1 are unchanged (path, size, mtime, SHA-256) and runs the others again (`n_input_changed`). Runs as a MedMCP background job (`medmcp-neuro-ms-job`) when the core offers it |
| `lesion_batch_status` | Progress of a lesion batch, from its files in the workspace (any chat) | `job_id?` | Status, cases finished / done / failed (with reasons) / skipped / run again because an input changed, current case, elapsed and estimated remaining time, the summary CSV; without `job_id`, every batch |
| `stop_lesion_batch` | Stop a running lesion batch | `job_id` | Status after the stop; finished cases stay, a re-run continues |
| `ms_disability_events` | MS disability outcomes per subject from a long EDSS visits table (CSV/TSV; `;`, decimal commas and dd.mm.yyyy read as such) and optionally one baseline date per subject | `visits_path`, `output_path?` (default `results/medmcp/neuro-ms/<visits>_disability-events.csv`), subject/date/EDSS columns, `baseline_path?`, follow-up rules (`min_followup_visits`, `max_gap_days`, `min_followup_days`, `min_visits_apart_days`), `milestone_edss?`, `cda: bool` + msprog settings, `relapses_path?` | One row per subject: baseline EDSS (visit nearest the baseline date within a window), visits, follow-up span, largest gap, `eligible` + reason; with `milestone_edss` the first visit at or above it or censoring (`milestone_*`, own eligibility); with `cda=True` first confirmed disability accrual, first PIRA and first RAW with times and censoring from the R package msprog (`cda_*`, `pira_*`, `raw_*`, `cda_eligible`). A `.json` sidecar with input SHA-256, msprog version and every argument. No statistics |

## Pipeline

`segment_ms_lesions` runs the full LST-AI v2 pipeline in one call: registration to MNI
space (greedy) → skull stripping (HD-BET) → a three-model UNet3D ensemble (native
PyTorch, `.pt` checkpoints) → optional region annotation derived from a FastSurfer
seg-only aseg. Both a T1w and a FLAIR of the same session are required — LST-AI is a
T1+FLAIR method and no other contrast can substitute.

- **Annotated vs. binary:** `annotate=True` (default) also produces a region-annotated
  map and per-region volumes; `annotate=False` (`--segment_only`) yields only the
  binary mask and skips the FastSurfer pass.
- **Skull stripping** is done internally by HD-BET; set `already_stripped=True` only
  when **both** inputs are already skull-stripped.

`segment_ms_lesions_flair` needs only a FLAIR: HD-BET skull stripping (skip it with
`skull_strip=False` for an already stripped FLAIR) → the FLAMeS nnU-Net v2 ensemble
(`Dataset004_WML`, trainer `nnUNetTrainer_8000epochs`, plans `nnUNetPlans`, config
`3d_fullres`, folds 0–4, `checkpoint_final.pth`, mirroring TTA — the settings of the
authors' reference app) → lesion count (3D 26-connectivity, as in the FLAMeS paper) and
volume. The FLAMeS authors skull-strip with SynthStrip `--no-csf`; this stack uses the
HD-BET it already ships, so masks near the brain surface can differ from theirs.
HD-BET can fail on thick-slice 2D FLAIR (it kept 164 mL of brain on a 3 mm raw MSLesSeg
scan); the tool reports the stripped brain volume and warns when it is outside
700–2200 mL, since lesions outside the kept region are then missing.

#### FLAMeS weights: in the image, under their own licence

The FLAMeS weights are **CC BY-NC 4.0** (non-commercial). The image ships them unmodified
under that licence, as NOTICE says; the stack's Apache-2.0 licence does not cover them,
so `segment_ms_lesions_flair` is for non-commercial use only. The image build puts them in
`/opt/flames/<revision>/`:

- pinned to revision `ea055aec0f55` of `FrancescoLR/FLAMeS-model`, archive
  `Dataset004_WML.zip`, sha256 `943f49d4997fc752322f0892b4aa6dcfce64f99a8a8c445d38785f54af09c277`
  (2,351,319,537 bytes);
- the archive must match that hash before anything is unpacked; only the five
  `checkpoint_final.pth` files and the plans/dataset JSON are unpacked (about 1.25 GB) and
  the archive is then removed, in the same layer. Each call re-hashes the unpacked files
  against the record written at unpacking;
- the checkpoints are Python pickles that nnU-Net loads with `torch.load(weights_only=False)`.
  The hash pin means "the exact bytes the authors published at that revision" — it does
  not make a pickle safe in itself, so do not swap in other weights;
- the tool looks in `$MEDMCP_FLAMES_DIR` first, then in the image, then in
  `<workspace>/.medmcp-workspace/models/flames/<revision>/` (for a local build without
  them; a cache in the older `<workspace>/.medmcp/models/flames/` is moved there on first
  use). Only
  that last place is filled at run time: outside a container the tool downloads the
  archive itself; inside MedMCP (`--network none`) it answers with the URL, the hash and
  the path to put the archive at, and the next call verifies and unpacks it.

The annotated map assigns each lesion to one of the four McDonald-criteria regions —
`Periventricular`, `Juxtacortical`, `Subcortical`, `Infratentorial` (labels 1–4, named
in its `_dseg.tsv`) — which are the rows of the region stats CSV (volumes in mm³).

## Outputs

Both tools follow MedMCP's file convention
([NAMING.md](https://github.com/medmcp/medmcp-template/blob/main/NAMING.md)): images
derived from the FLAIR go beside it, tables go to `<workspace>/results/medmcp/neuro-ms/`
under the FLAIR's own folders (`…/neuro-ms/BraTS/patient01/` for
`<workspace>/BraTS/patient01/FLAIR.nii.gz`, so cases do not overwrite each other), and every file gets a `.json` sidecar (`Sources`, `GeneratedBy`, `Parameters`). An
`output_dir` the user names gets everything, with the same names. With `FLAIR.nii.gz`:

| File | Tool | Where |
|---|---|---|
| `FLAIR_label-lesion_desc-lstai_mask.nii.gz` — binary lesion mask | `segment_ms_lesions` | beside the FLAIR |
| `FLAIR_desc-lstai_dseg.nii.gz` + `FLAIR_desc-lstai_dseg.tsv` — region-annotated map and its label names | `segment_ms_lesions` (`annotate=True`) | beside the FLAIR |
| `FLAIR_lstai_lesion-stats.csv`, `FLAIR_lstai_region-lesion-stats.csv` | `segment_ms_lesions` | `results/medmcp/neuro-ms/<case folders>/` |
| `FLAIR_label-lesion_desc-flames_mask.nii.gz` — binary lesion mask | `segment_ms_lesions_flair` | beside the FLAIR |
| `FLAIR_desc-hdbet.nii.gz` — HD-BET skull-stripped FLAIR | `segment_ms_lesions_flair` (`skull_strip=True`) | beside the FLAIR |
| `FLAIR_flames_lesion-stats.csv` | `segment_ms_lesions_flair` | `results/medmcp/neuro-ms/<case folders>/` |

A FLAIR in a folder that cannot be written (or outside the workspace) gets its images
under `results/medmcp/derived/<its folder>/`, and the result's `warnings` says so.
A re-run of either tool replaces its own outputs and their sidecars (FLAMeS also an
existing `FLAIR_desc-hdbet.nii.gz`). FLAMeS puts its outputs in place only once the
whole run has succeeded, so a failed run changes nothing.

## Skill inventory

Skills are SKILL.md files the agent loads on demand to follow multi-step workflows. They are bundled under `src/medmcp_neuro_ms/skills/` and discovered automatically via `server_config()`.

| Skill name | Description |
|---|---|
| `ms-lesion-segmentation` | Workflow for MS lesion segmentation and lesion-load quantification. Routes T1w + FLAIR to LST-AI and a FLAIR alone to FLAMeS, covers identifying the contrasts, the FLAMeS weights and their licence, device selection, reading total and per-region lesion volumes, and many cases as one background batch (`segment_ms_lesions_batch`: case list, status, resume, QC pictures). |
| `ms-disability-outcomes` | EDSS milestone, confirmed disability accrual and PIRA/RAW per subject from a long EDSS table with `ms_disability_events`: baseline, follow-up rules, which defaults to state, study-specific rules applied to the tables first, hand-off to a survival analysis. |

---

### Bundled tools

| Tool / weights | Used by | Source | License |
|---|---|---|---|
| LST-AI (`lst-ai`, pinned `2.0.0rc1`) | `segment_ms_lesions` | [upstream](https://github.com/CompImg/LST-AI); `.pt` ensemble + MNI atlas from the `v2.0.0-data` release, baked into the image | [MIT](https://github.com/CompImg/LST-AI/blob/main/LICENSE) |
| greedy (`picsl-greedy`) | registration to MNI | [upstream](https://github.com/pyushkevich/greedy), dependency | Apache-2.0 |
| HD-BET (`brainles_hd_bet`) | skull stripping | [upstream](https://github.com/BrainLesion/HD-BET); all 5 parameter folds baked | AGPL-3.0 |
| nnU-Net v2 (`nnunetv2`, pinned `2.8.1`) | `segment_ms_lesions_flair` | [upstream](https://github.com/MIC-DKFZ/nnUNet), installed into the LST-AI venv (shares its torch) | Apache-2.0 |
| FLAMeS weights (`Dataset004_WML`) | `segment_ms_lesions_flair` | [Hugging Face](https://huggingface.co/FrancescoLR/FLAMeS-model), pinned revision + sha256, baked unmodified (non-commercial use only) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| FastSurfer `v2.5.4` | region annotation (seg-only FastSurferVINN) | [upstream](https://github.com/Deep-MI/FastSurfer), installed by LST-AI; VINN checkpoints baked | [Apache-2.0](https://github.com/Deep-MI/FastSurfer/blob/dev/LICENSE) |
| msprog 1.0.1 (R) | `ms_disability_events` (`cda=True`) | [CRAN msprog](https://cran.r-project.org/package=msprog), pinned by SHA-256, installed in the image, run with Rscript | MIT |
| R (`r-base-core`, `r-cran-dplyr`, `r-cran-rlang`) | runs msprog as a separate program | Ubuntu archive, installed in the image (about 130 MB) | R: GPL-2 \| GPL-3; dplyr, rlang: MIT |

Everything the tools can touch is fetched **and asserted** at build time (and re-checked
offline in CI), so both tools run with `--network none` and never starts a job
whose weights are missing. The same holds for the FLAMeS weights.

### Citation

Results produced with this stack should cite the underlying work, not this package:

- **LST-AI** — Wiltgen T, McGinnis J, Schlaeger S, et al. LST-AI: A deep learning
  ensemble for accurate MS lesion segmentation. *NeuroImage: Clinical* 42:103611
  (2024). [doi:10.1016/j.nicl.2024.103611](https://doi.org/10.1016/j.nicl.2024.103611)
- **FLAMeS** — Dereskewicz E, La Rosa F, dos Santos Silva J, et al. A Novel
  Convolutional Neural Network for Automated Multiple Sclerosis Brain Lesion
  Segmentation. *Journal of Neuroimaging* 35(5):e70085 (2025).
  [doi:10.1111/jon.70085](https://doi.org/10.1111/jon.70085)
- **nnU-Net** (for FLAMeS) — Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH.
  nnU-Net: a self-configuring method for deep learning-based biomedical image
  segmentation. *Nature Methods* 18(2):203–211 (2021).
  [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z)
- **HD-BET** — Isensee F, et al. Automated brain extraction of multisequence MRI using
  artificial neural networks. *Human Brain Mapping* 40(17):4952–4964 (2019).
  [doi:10.1002/hbm.24750](https://doi.org/10.1002/hbm.24750)
- **greedy** — Yushkevich PA, et al. Fast Automatic Segmentation of Hippocampal
  Subfields and Medial Temporal Lobe Subregions in 3 Tesla and 7 Tesla T2-Weighted
  MRI. *Alzheimer's & Dementia* 12:P126–P127 (2016).
  [doi:10.1016/j.jalz.2016.06.205](https://doi.org/10.1016/j.jalz.2016.06.205)
- **FastSurfer** (for `annotate=True`) — cite both, as FastSurfer itself asks:
  Henschel L, et al. FastSurfer — A fast and accurate deep learning based neuroimaging
  pipeline. *NeuroImage* 219:117012 (2020).
  [doi:10.1016/j.neuroimage.2020.117012](https://doi.org/10.1016/j.neuroimage.2020.117012);
  and Henschel L, et al. FastSurferVINN: Building resolution-independence into deep
  learning segmentation methods. *NeuroImage* 251:118933 (2022).
  [doi:10.1016/j.neuroimage.2022.118933](https://doi.org/10.1016/j.neuroimage.2022.118933)

- **msprog** (for `ms_disability_events` with `cda=True`) — Montobbio N, Bovis F,
  Hofer L, et al. A community-validated tool for clinical outcome calculation in
  multiple sclerosis: Consensus development and scenario-specific recommendations.
  *Mult Scler J* (2026).
  [doi:10.1177/13524585261478492](https://doi.org/10.1177/13524585261478492)

Full third-party attribution belongs in [`NOTICE`](NOTICE).

### Hardware requirements

- `segment_ms_lesions`: CUDA GPU recommended — HD-BET, the UNet3D ensemble, and
  FastSurfer all run on torch-CUDA; registration (greedy) is CPU either way. CPU
  fallback works but is substantially slower; `annotate=True` adds a FastSurfer
  seg-only pass, which is why the stack's tool timeout is 3600 s.
- Disk: the image is large — about 13 GB, most of it the CUDA/PyTorch stack (one
  torch cu128 shared by HD-BET, the ensemble, and FastSurfer) plus the baked weights.
- This is a GPU stack (`org.medmcp.stack` → `"gpu": true`); the core launches it with
  `--device nvidia.com/gpu=all` (CDI). Images are published for **linux/amd64 and
  linux/arm64** (multi-arch manifest).
- `segment_ms_lesions_flair`: about 30 s per scan on a GPU (DGX Spark, GB10), HD-BET
  included; the FLAMeS weights add about 1.25 GB to the image.
- **Runs offline.** Every LST-AI, HD-BET, FastSurfer and FLAMeS model is baked into the
  image and nothing is downloaded at run time.

---

## Development

### Develop in the dev container (recommended)

This repo ships a dev container (`.devcontainer/`) with the full toolchain
(Python 3.12 + uv, `just`, git, Docker CLI). It derives from the shared
`medmcp-base` image, so build that once from the core repo first (`just docker-base`
in a `medmcp` checkout). Then open the repo with the **Dev Container** action in
PyCharm (2024.2+) or **Reopen in Container** in VS Code — `uv sync` runs on first
start. See the core repo's [CONTRIBUTING](https://github.com/medmcp/medmcp/blob/main/CONTRIBUTING.md)
for IDE specifics.

### Local install (alternative)

```bash
just setup     # install uv, sync dev environment, register pre-commit hooks
just check     # lint + format-check + typecheck + tests
just fix       # auto-fix lint and format
```

For local agent use, install the stack into its own uv tool environment:

```bash
uv tool install --editable .
```

The package registers itself via the `[medmcp.stacks]` entry point. The local
agent autodiscovers it on the next session — no manual config needed.

### Container image (deployment)

```bash
just docker-build           # build the stack image (FROM medmcp-base)
```

It is a stdio MCP server. The medmcp **core** launches it on demand via a
`stacks.d/medmcp-neuro-ms.toml` manifest (`docker run -i …`; GPU stacks add
`--device nvidia.com/gpu=all`, CDI), so deployment nodes need no host Python
install. Build both architectures — the core refuses to install a foreign-arch
image rather than failing later with "exec format error". Pin any GPU/CUDA build
in `pyproject.toml` against the fleet driver floor (CUDA 12.8 / driver R570).

Two environments by design (mirrors the FastSurfer pattern in `medmcp-neuro-core`):
**`/opt/lst-venv`** holds LST-AI + FastSurfer and their shared CUDA stack, isolated
and invoked as the `lst` CLI subprocess; **`/app/.venv`** is the light MCP wrapper
(`mcp` + this package) that builds the `lst` command, runs it, and parses the lesion
mask + stats into the tool result.

Behind a TLS-intercepting proxy, drop the proxy root CA as `*.crt` into `./certs/`
(gitignored) before building.

### Staying in sync with the template

Files shared with [medmcp-template](https://github.com/medmcp/medmcp-template) are
listed in `scripts/shared-files.txt`. The **Template drift** workflow reports when
one of them diverges; `./scripts/sync-from-template.sh` pulls them back. A change
that belongs in every stack goes in the template, not here.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: fork, `just setup`, `just check`, open a PR against `main`.

### Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/jqmcginnis"><img src="https://avatars.githubusercontent.com/u/33037028?v=4?s=100" width="100px;" alt="Julian McGinnis"/><br /><sub><b>Julian McGinnis</b></sub></a><br /><a href="https://github.com/medmcp/medmcp-neuro-ms/commits?author=jqmcginnis" title="Code">💻</a> <a href="https://github.com/medmcp/medmcp-neuro-ms/commits?author=jqmcginnis" title="Documentation">📖</a> <a href="#maintenance-jqmcginnis" title="Maintenance">🚧</a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the [all-contributors](https://allcontributors.org) specification — contributions of any kind are welcome!

## License

[Apache 2.0](LICENSE). Third-party tools, model weights, and templates bundled by
this stack retain their own licenses and are attributed in [`NOTICE`](NOTICE). The
image also carries R (GPL-2 | GPL-3) and the MIT-licensed R package msprog, run as a
separate program (Rscript), not linked.
