"""MS lesion segmentation using LST-AI v2 (PyTorch deep-learning ensemble).

Runs the LST-AI pipeline on a co-registered **T1w + FLAIR** pair:
registration to MNI (picsl-greedy) → skull stripping (HD-BET) → a UNet3D ensemble
lesion segmentation (native PyTorch, .pt checkpoints) → optional region annotation by
McDonald criteria (periventricular / juxtacortical / subcortical / infratentorial),
derived from a FastSurfer seg-only aseg. Outputs the binary lesion mask in FLAIR
space, the region-annotated map, the total lesion load and count, and per-region
volumes.

GPU-accelerated: HD-BET, the UNet3D ensemble, and FastSurfer all run on torch-CUDA
when a GPU is available; registration (greedy) is CPU either way.
"""

import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TypedDict

from medmcp_neuro_ms import _outputs
from medmcp_neuro_ms.tools._neuro_ms import (
    STACK,
    fallback_note,
    find_lst,
    lst_subprocess_env,
    resolve_device,
)

# Region labels of the annotated map (value = index + 1) and the rows of the region
# stats CSV (LST-AI / McDonald).
_LESION_REGIONS: list[str] = [
    "Periventricular",
    "Juxtacortical",
    "Subcortical",
    "Infratentorial",
]

# The desc- value of LST-AI's outputs in MedMCP's file convention (NAMING.md).
DESC = "lstai"

# Fixed output names LST-AI writes into its --output directory.
_LST_SEG = "space-flair_seg-lst.nii.gz"
_LST_ANNOT = "space-flair_desc-annotated_seg-lst.nii.gz"
_LST_STATS = "lesion_stats.csv"
_LST_ANNOT_STATS = "annotated_lesion_stats.csv"


class SegmentResult(TypedDict):
    """MS lesion segmentation result."""

    lesion_mask_path: str
    annotated_mask_path: str | None
    annotated_labels_path: str | None
    lesion_stats_path: str
    annotated_stats_path: str | None
    sidecar_paths: list[str]
    warnings: list[str]
    total_lesion_volume_mm3: float
    lesion_count: int
    region_volumes_mm3: dict[str, float] | None
    input_t1: str
    input_flair: str
    device: str
    _render: str


class RegionListResult(TypedDict):
    """The lesion regions LST-AI annotates."""

    regions: list[str]
    _render: str


def _parse_total_stats(path: Path) -> tuple[int, float]:
    """Parse lesion_stats.csv -> (lesion_count, total_volume_mm3).

    Columns: Num_Lesions, Num_Vox, Lesion_Volume (header + one data row).
    """
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 2:
        return 0, 0.0
    col = {name: i for i, name in enumerate(rows[0])}
    data = rows[1]
    return int(float(data[col["Num_Lesions"]])), float(data[col["Lesion_Volume"]])


def _parse_region_stats(path: Path) -> dict[str, float]:
    """Parse annotated_lesion_stats.csv -> {region: volume_mm3}.

    Columns: Region, Num_Lesions, Num_Vox, Lesion_Volume (header + one row per region).
    """
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 2:
        return {}
    col = {name: i for i, name in enumerate(rows[0])}
    region_i, vol_i = col["Region"], col["Lesion_Volume"]
    return {row[region_i]: float(row[vol_i]) for row in rows[1:] if row}


def segment_ms_lesions(
    t1_path: Path,
    flair_path: Path,
    output_dir: Path | None = None,
    device: str = "auto",
    already_stripped: bool = False,
    annotate: bool = True,
    threads: int = 4,
) -> SegmentResult:
    """Segment multiple-sclerosis lesions from a T1w + FLAIR pair using LST-AI.

    LST-AI registers the images to MNI, skull-strips them (HD-BET), runs a UNet3D
    ensemble (native PyTorch) to produce a binary lesion mask in FLAIR space, and (by
    default) annotates each lesion by region per McDonald criteria using a FastSurfer
    seg-only aseg. Both a T1w and a FLAIR are required; for a FLAIR alone use
    segment_ms_lesions_flair (FLAMeS). Annotation adds a FastSurfer
    pass, so annotate=True runs noticeably longer — especially on CPU.

    Args:
        t1_path: Absolute path to the T1w image (.nii.gz).
        flair_path: Absolute path to the FLAIR image (.nii.gz), co-registered to the T1w.
        output_dir: A folder the user asked for; every output is written into it, with
            the names below. Leave empty for the default: the masks beside the FLAIR,
            the stats CSVs in results/medmcp/neuro-ms/.
        device: 'auto' (default; GPU if present, else CPU), 'cuda' / 'cuda:N', a GPU id
            ('0', '1', …), or 'cpu'.
        already_stripped: Set True only if BOTH inputs are already skull-stripped
            (skips HD-BET). A mix of stripped/non-stripped is not supported.
        annotate: Annotate lesions by region (default True). False = binary mask only.
        threads: CPU threads for registration. Default 4.

    Outputs (MedMCP's file convention), each with a ``.json`` sidecar saying what made it;
    a re-run replaces them:

    - ``<flair stem>_label-lesion_desc-lstai_mask.nii.gz``: the binary lesion mask, in
      FLAIR space, beside the FLAIR;
    - ``<flair stem>_desc-lstai_dseg.nii.gz`` (annotate=True): the region-annotated map
      (1 Periventricular, 2 Juxtacortical, 3 Subcortical, 4 Infratentorial), beside the
      FLAIR, with ``<flair stem>_desc-lstai_dseg.tsv`` naming its labels;
    - ``<flair stem>_lstai_lesion-stats.csv`` and (annotate=True)
      ``<flair stem>_lstai_region-lesion-stats.csv`` in results/medmcp/neuro-ms/.

    Returns:
        SegmentResult with every path written, total lesion volume (mm³) and count, and
        — when annotate is True — per-region volumes.

    Raises:
        FileNotFoundError: If an input does not exist.
        ValueError: If an input is not a .nii.gz file.
        RuntimeError: If LST-AI is not installed or segmentation fails.
    """
    for label, p in (("T1w", t1_path), ("FLAIR", flair_path)):
        if not p.exists():
            raise FileNotFoundError(f"{label} input not found: {p}")
        if not p.name.endswith(".nii.gz"):
            raise ValueError(f"{label} must be a zipped NIfTI (.nii.gz): {p}")

    lst = find_lst()
    resolved_device = resolve_device(device)

    # LST-AI writes fixed filenames into --output; run it in a private scratch dir and
    # surface the results under the convention's names, so repeated runs don't clash.
    with tempfile.TemporaryDirectory() as scratch:
        lst_out = Path(scratch) / "out"
        lst_tmp = Path(scratch) / "tmp"
        cmd = [
            lst,
            "--t1",
            str(t1_path),
            "--flair",
            str(flair_path),
            "--output",
            str(lst_out),
            "--temp",
            str(lst_tmp),
            "--device",
            resolved_device,
            "--threads",
            str(threads),
        ]
        if already_stripped:
            cmd.append("--stripped")
        if not annotate:
            cmd.append("--segment_only")

        print(
            f"[medmcp-neuro-ms] segment_ms_lesions: running LST-AI on {flair_path.name} "
            f"(device={resolved_device}, annotate={annotate})...",
            file=sys.stderr,
            flush=True,
        )
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=3600, env=lst_subprocess_env()
        )
        if proc.stderr:
            sys.stderr.write(proc.stderr)
            sys.stderr.flush()

        seg_src = lst_out / _LST_SEG
        stats_src = lst_out / _LST_STATS
        if not seg_src.exists() or not stats_src.exists():
            raise RuntimeError(
                f"LST-AI failed (exit {proc.returncode}): {proc.stderr.strip()[-2000:]}"
            )

        # The mask and the annotated map lie on the FLAIR's grid: beside the FLAIR.
        lesion_mask = _outputs.derived_path(
            flair_path, desc=DESC, label="lesion", suffix="mask", output_dir=output_dir
        )
        lesion_stats = _outputs.result_path(
            STACK, f"{DESC}_lesion-stats", ".csv", source=flair_path, output_dir=output_dir
        )
        _copy(seg_src, lesion_mask)
        _copy(stats_src, lesion_stats)
        lesion_count, total_volume = _parse_total_stats(stats_src)

        annotated_mask: Path | None = None
        annotated_labels: Path | None = None
        annotated_stats: Path | None = None
        region_volumes: dict[str, float] | None = None
        if annotate and (lst_out / _LST_ANNOT).exists():
            annotated_mask = _outputs.derived_path(
                flair_path, desc=DESC, suffix="dseg", output_dir=output_dir
            )
            _copy(lst_out / _LST_ANNOT, annotated_mask)
            annotated_labels = _outputs.write_label_table(
                annotated_mask, {i: name for i, name in enumerate(_LESION_REGIONS, start=1)}
            )
            if (lst_out / _LST_ANNOT_STATS).exists():
                annotated_stats = _outputs.result_path(
                    STACK,
                    f"{DESC}_region-lesion-stats",
                    ".csv",
                    source=flair_path,
                    output_dir=output_dir,
                )
                _copy(lst_out / _LST_ANNOT_STATS, annotated_stats)
                region_volumes = _parse_region_stats(lst_out / _LST_ANNOT_STATS)

    parameters: dict[str, object] = {
        "method": "LST-AI",
        "device": resolved_device,
        "already_stripped": already_stripped,
        "annotate": annotate,
        "threads": threads,
    }
    sources = [t1_path, flair_path]
    sidecars = [
        _outputs.write_sidecar(
            path, stack=STACK, tool="segment_ms_lesions", sources=sources, parameters=parameters
        )
        for path in (lesion_mask, annotated_mask, lesion_stats, annotated_stats)
        if path is not None
    ]
    note = fallback_note(flair_path, lesion_mask, output_dir)

    result: SegmentResult = {
        "lesion_mask_path": str(lesion_mask),
        "annotated_mask_path": str(annotated_mask) if annotated_mask else None,
        "annotated_labels_path": str(annotated_labels) if annotated_labels else None,
        "lesion_stats_path": str(lesion_stats),
        "annotated_stats_path": str(annotated_stats) if annotated_stats else None,
        "sidecar_paths": [str(p) for p in sidecars],
        "warnings": [note] if note else [],
        "total_lesion_volume_mm3": round(total_volume, 2),
        "lesion_count": lesion_count,
        "region_volumes_mm3": (
            {k: round(v, 2) for k, v in region_volumes.items()} if region_volumes else None
        ),
        "input_t1": str(t1_path),
        "input_flair": str(flair_path),
        "device": resolved_device,
        "_render": (
            "DISPLAY RULES — follow exactly:\n"
            "If warnings is not empty, state each warning first, plainly.\n"
            "Report the MS lesion segmentation as a compact key-value list:\n"
            "  Lesion mask:   <lesion_mask_path>\n"
            "  Total volume:  <total_lesion_volume_mm3> mm^3\n"
            "  Lesion count:  <lesion_count>\n"
            "  Device:        <device>\n"
            "If region_volumes_mm3 is present, add a short per-region breakdown "
            "(Periventricular / Juxtacortical / Subcortical / Infratentorial) in mm^3, "
            "and mention the annotated map path. Omit internal keys.\n"
            "NEXT ACTION: Give the user the lesion mask path and total lesion load. The "
            "mask is in FLAIR space — offer to overlay it on the FLAIR in the viewer. Note "
            "that LST-AI is a research-only tool, not for clinical use."
        ),
    }
    return result


def list_ms_lesion_regions() -> RegionListResult:
    """List the lesion regions LST-AI annotates (McDonald-criteria locations).

    Returns:
        RegionListResult with the region names as they appear in the annotated stats CSV.
    """
    return {
        "regions": list(_LESION_REGIONS),
        "_render": (
            "DISPLAY RULES — follow exactly:\n"
            "State that LST-AI annotates lesions into four McDonald-criteria regions: "
            "Periventricular, Juxtacortical, Subcortical, Infratentorial.\n"
            "These are the rows of the region-lesion-stats CSV (volumes in mm^3) and labels 1-4 "
            "of the annotated map (_desc-lstai_dseg)."
        ),
    }


def _copy(src: Path, dst: Path) -> None:
    """Copy src to dst (small helper to keep the flow readable)."""
    shutil.copy(src, dst)
