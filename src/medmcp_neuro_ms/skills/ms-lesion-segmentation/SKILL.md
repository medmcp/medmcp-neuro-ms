---
name: ms-lesion-segmentation
description: Workflow for multiple-sclerosis (MS) white-matter lesion segmentation and lesion-load quantification — LST-AI for a T1w + FLAIR pair, FLAMeS for a FLAIR alone, and a background batch job over many cases
license: Apache-2.0
compatibility: Requires the medmcp-neuro-ms MCP server (console script medmcp-neuro-ms).
---

# MS lesion segmentation & lesion-load workflow

Two tools, chosen by the scans the user has:

| Scans available | Tool | Method |
|---|---|---|
| **T1w + FLAIR** of the same session | `segment_ms_lesions` (default) | **LST-AI** — UNet3D ensemble, region annotation |
| **FLAIR only** | `segment_ms_lesions_flair` | **FLAMeS** — nnU-Net v2, five folds, FLAIR only |

`segment_ms_lesions` runs **LST-AI**: registration to MNI (picsl-greedy), skull stripping
(HD-BET), the ensemble, and (by default) a McDonald-region annotation. It reports **total
lesion load** (mm³), lesion **count** and per-region volumes.

`segment_ms_lesions_flair` runs **FLAMeS** (Dereskewicz et al., J Neuroimaging 2025):
HD-BET skull stripping (unless the FLAIR is already stripped), then the nnU-Net ensemble.
It reports the mask, lesion **count** and total volume (mm³ and mL). No region annotation.

## When to use

- The user wants **MS lesion segmentation**, a **lesion mask**, or **lesion load /
  lesion volume / lesion count** from a brain MRI.
- **T1w + FLAIR** → `segment_ms_lesions`. Run `segment_ms_lesions_flair` as well only if
  the user asks for a comparison or a second opinion; then report both side by side and
  do not average them.
- **FLAIR only** → `segment_ms_lesions_flair`. Do not refuse for a missing T1w.
- **No FLAIR** (T1w, T2w or PD only) → neither tool applies; say so. Do not pass another
  contrast in place of the FLAIR.

## Steps

1. **Identify the FLAIR (and the T1w, if any).** Match by contrast, not by guessing — the
   filename usually contains `T1w` / `FLAIR`. If you cannot tell which is which, ask.
2. **Do not skull-strip or register first.** Both tools strip internally (HD-BET). For
   LST-AI pass `already_stripped=True` only if the user states **both** images are
   skull-stripped; for FLAMeS pass `skull_strip=False` only for an already stripped FLAIR.
3. **Run the tool** with `device="auto"` (GPU when present, else CPU — tell the user if it
   resolves to CPU, which is slower). For LST-AI keep `annotate=True` (default) unless the
   user only wants the binary mask.
4. **Report lesion load.** `total_lesion_volume_mm3` (FLAMeS also gives
   `total_lesion_volume_ml`), `lesion_count` and the mask path; for LST-AI the per-region
   breakdown when present. Follow the result's `_render` rules and list only the files the
   result names.

## Where the outputs go

Both tools follow MedMCP's file convention. Leave `output_dir` empty unless the user asks
for a folder; a folder they name gets every output, with the same names.

| Output | LST-AI (`segment_ms_lesions`) | FLAMeS (`segment_ms_lesions_flair`) |
|---|---|---|
| Lesion mask, beside the FLAIR | `<flair>_label-lesion_desc-lstai_mask.nii.gz` | `<flair>_label-lesion_desc-flames_mask.nii.gz` |
| Region-annotated map, beside the FLAIR | `<flair>_desc-lstai_dseg.nii.gz` (+ `_dseg.tsv` naming labels 1–4) | — |
| Skull-stripped FLAIR, beside the FLAIR | — | `<flair>_desc-hdbet.nii.gz` (with `skull_strip=True`) |
| Stats, in `results/medmcp/neuro-ms/<FLAIR's folders>/` | `<flair>_lstai_lesion-stats.csv`, `<flair>_lstai_region-lesion-stats.csv` | `<flair>_flames_lesion-stats.csv` |

`<flair>` is the FLAIR's file name without `.nii.gz`. Every file has a `.json` sidecar
beside it saying which inputs, tool and settings made it. The two methods never write
over each other's files. Pass on the paths the result returns; do not build them
yourself. If the FLAIR's folder cannot be written, the images go to
`results/medmcp/derived/…` and the result's `warnings` says so.

## Many scans: one batch job

For more than one or two scans (a cohort, every session of a study) use
`segment_ms_lesions_batch`, not a loop of single calls. It runs as one background job and
returns a `job_id` at once.

1. **The case list.** Best: the `confirmed_path` of medmcp-cohort `confirm_selection`
   (one series per role per subject-session). Pass it as `cases_path`; the FLAIR and T1
   roles are found by name, else pass `flair_role` / `t1_role`. A table with one row per
   case (subject, optional session, FLAIR path, T1 path) works too, or a `cases` list.
2. **One method per batch.** `method="lst-ai"` (T1 + FLAIR, default) or
   `method="flames"` (FLAIR only). Do not mix methods in one `output_dir`.
3. **Before starting**, tell the user `n_to_run`, `n_already_done` and every entry of
   `problems` (cases that will not run, with the reason).
4. **Follow it** with `lesion_batch_status(job_id)` when the user asks; do not poll in a
   loop. A failed case is recorded with its error and the batch goes on.
5. **Interrupted or stopped**: call `segment_ms_lesions_batch` again with the same
   arguments; finished cases are skipped, failed ones retried. A finished case whose
   FLAIR or T1 changed (another path in the table, or the file rewritten) runs again;
   say how many (`n_input_changed`, `rerun_input_changed`).
6. **Results**: `<output_dir>/lesion_volumes.csv`, one row per case (status, lesion
   count, total volume in mL and mm³, per-region mm³ for LST-AI). Offer the `qc.png`
   pictures (three axial FLAIR slices, mask in red) for a visual check before any
   analysis, and report failed cases with their reasons. Join the CSV to clinical
   tables by `subject_id` (and `session_id`).

## FLAMeS weights

The FLAMeS weights are **CC BY-NC 4.0** (non-commercial). They are built into the image,
pinned to one revision and checked against a sha256 on every call. If a call fails
because the weights are missing (a local build without them), the message gives the URL,
the sha256 and the exact path to put `Dataset004_WML.zip`. Relay that message as it is
and stop; do not try to download it yourself or to work around the hash check.

## Region annotation

With `annotate=True`, lesions are labelled into four McDonald-criteria regions —
**Periventricular, Juxtacortical, Subcortical, Infratentorial** — written to the
annotated map (`*_desc-lstai_dseg.nii.gz`, labels named in `*_desc-lstai_dseg.tsv`)
and `*_lstai_region-lesion-stats.csv`. Call `list_ms_lesion_regions()` for the exact
region names.

## Gotchas

- **Research only.** Neither LST-AI nor FLAMeS is validated/approved for clinical use. If
  the user describes a clinical decision context, flag this clearly before proceeding.
- **FLAMeS licence.** Its weights are CC BY-NC 4.0: non-commercial use only, and results
  should cite doi:10.1111/jon.70085. Say so when you report a FLAMeS result.
- **Lesion counts differ by method.** FLAMeS counts 26-connected components, LST-AI
  6-connected ones; compare counts across the two tools with that caveat.
- **Output is a binary mask in FLAIR space** (`*_label-lesion_desc-lstai_mask.nii.gz`,
  FLAMeS `*_label-lesion_desc-flames_mask.nii.gz`) — offer to overlay it on the FLAIR in
  the viewer. The annotated map (`*_desc-lstai_dseg.nii.gz`) uses labels 1–4 for the four
  regions.
- **Lesion load comparisons over time** need consistent acquisition; raw mm³ differences
  between scans can reflect protocol/scanner changes, not true disease change — caveat any
  longitudinal comparison.
- **Re-runs replace.** Running a tool again on the same FLAIR replaces that tool's
  earlier outputs (same names); FLAMeS with `skull_strip=True` also replaces an existing
  `<flair>_desc-hdbet.nii.gz` with its own strip. To keep an earlier result, ask the
  user for another `output_dir` first. If the FLAIR is already stripped (e.g. you have
  `<flair>_desc-hdbet.nii.gz`), pass it with `skull_strip=False` instead. A failed
  FLAMeS run changes no files.
- **Runtime** — minutes on GPU (FLAMeS about half a minute per scan); substantially
  longer on CPU. The result reports which `device` was used.
- **Errors**: report and stop; do not retry with modified inputs without asking the user.
