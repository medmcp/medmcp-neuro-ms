---
name: ms-lesion-segmentation
description: Workflow for multiple-sclerosis (MS) white-matter lesion segmentation and lesion-load quantification — LST-AI for a T1w + FLAIR pair, FLAMeS for a FLAIR alone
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

## FLAMeS weights (first use)

The FLAMeS weights are **CC BY-NC 4.0** (non-commercial) and are not in the image. On
first use the tool fetches them into `<workspace>/.medmcp/models/flames/`, pinned to one
revision and checked against a sha256. The stack normally has **no network**, so the
first call usually fails with a message giving the URL, the sha256 and the exact path to
put `Dataset004_WML.zip`. Relay that message as it is and stop; do not try to download
it yourself or to work around the hash check. Once the file is in place the next call
verifies and unpacks it.

## Region annotation

With `annotate=True`, lesions are labelled into four McDonald-criteria regions —
**Periventricular, Juxtacortical, Subcortical, Infratentorial** — written to the
annotated map and `*_annotated_lesion_stats.csv`. Call `list_ms_lesion_regions()` for
the exact region names.

## Gotchas

- **Research only.** Neither LST-AI nor FLAMeS is validated/approved for clinical use. If
  the user describes a clinical decision context, flag this clearly before proceeding.
- **FLAMeS licence.** Its weights are CC BY-NC 4.0: non-commercial use only, and results
  should cite doi:10.1111/jon.70085. Say so when you report a FLAMeS result.
- **Lesion counts differ by method.** FLAMeS counts 26-connected components, LST-AI
  6-connected ones; compare counts across the two tools with that caveat.
- **Output is a binary mask in FLAIR space** (`*_seg-lst.nii.gz`, FLAMeS
  `*_seg-flames.nii.gz`) — offer to overlay it on the FLAIR in the viewer. The annotated map (`*_desc-annotated_seg-lst.nii.gz`) uses
  labels 1–4 for the four regions.
- **Lesion load comparisons over time** need consistent acquisition; raw mm³ differences
  between scans can reflect protocol/scanner changes, not true disease change — caveat any
  longitudinal comparison.
- **No overwrite (FLAMeS).** `segment_ms_lesions_flair` refuses when its output files
  already exist; ask for another `output_dir` rather than deleting anything.
- **Runtime** — minutes on GPU (FLAMeS about half a minute per scan); substantially
  longer on CPU. The result reports which `device` was used.
- **Errors**: report and stop; do not retry with modified inputs without asking the user.
