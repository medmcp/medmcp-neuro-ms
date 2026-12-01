"""FLAIR-only MS lesion segmentation using FLAMeS (nnU-Net v2).

FLAMeS (Dereskewicz et al., J Neuroimaging 2025) is an nnU-Net 3D full-resolution
ensemble of five folds trained on 668 FLAIR scans. It needs only a FLAIR: when the
FLAIR is not skull-stripped yet, HD-BET strips it first (``skull_strip=True``, default).
Outputs the binary lesion mask in the FLAIR's own space, the lesion count and the total
lesion volume.

The weights are CC BY-NC 4.0 and are not part of the image: they are read from the
workspace (``<workspace>/.medmcp/models/flames``), pinned by revision and sha256 — see
``_flames_weights.py``.
"""

import json
import shutil
import subprocess
import sys
import tempfile
from importlib.resources import files as _pkg_files
from pathlib import Path
from typing import Any, TypedDict

from medmcp_neuro_ms.tools import _flames_weights as weights
from medmcp_neuro_ms.tools._neuro_ms import (
    lst_python,
    lst_subprocess_env,
    nii_stem,
    resolve_device,
)

# A skull strip whose brain is outside this range has almost certainly failed (HD-BET
# on a thick-slice 2D FLAIR can keep a fraction of the brain); adult brains are about
# 1.0-1.6 L. The FLAMeS authors excluded two MSLesSeg scans for a failed strip.
_BRAIN_ML_PLAUSIBLE = (700.0, 2200.0)

CITATION = (
    "Dereskewicz E, La Rosa F, dos Santos Silva J, et al. A Novel Convolutional Neural "
    "Network for Automated Multiple Sclerosis Brain Lesion Segmentation. J Neuroimaging "
    "35(5):e70085 (2025). doi:10.1111/jon.70085"
)


class FlamesModel(TypedDict):
    """Which weights produced the mask."""

    name: str
    repo: str
    revision: str
    archive_sha256: str
    licence: str
    citation: str
    weights_dir: str


class FlairSegmentResult(TypedDict):
    """FLAMeS lesion segmentation result."""

    lesion_mask_path: str
    lesion_stats_path: str
    brain_flair_path: str | None
    brain_volume_ml: float | None
    warnings: list[str]
    total_lesion_volume_mm3: float
    total_lesion_volume_ml: float
    lesion_count: int
    input_flair: str
    skull_stripped: bool
    device: str
    model: FlamesModel
    _render: str


def _runner() -> Path:
    return Path(str(_pkg_files("medmcp_neuro_ms") / "runners" / "flames_predict.py"))


def _last_json(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                parsed = json.loads(line)
            except ValueError:
                return None
            return parsed if isinstance(parsed, dict) else None  # pyright: ignore[reportUnknownVariableType]
    return None


def segment_ms_lesions_flair(
    flair_path: Path,
    output_dir: Path | None = None,
    skull_strip: bool = True,
    device: str = "auto",
) -> FlairSegmentResult:
    """Segment multiple-sclerosis lesions from a FLAIR alone, using FLAMeS (nnU-Net v2).

    Use this when there is a FLAIR but no T1w; with both, `segment_ms_lesions` (LST-AI)
    is the default. FLAMeS expects a skull-stripped FLAIR: keep skull_strip=True (HD-BET)
    unless the FLAIR is already skull-stripped. The mask is in the FLAIR's own space.
    Lesions are counted as 3D 26-connected components. Research use only; the weights
    are CC BY-NC 4.0 (non-commercial) and are fetched into the workspace on first use.

    Args:
        flair_path: Absolute path to the FLAIR image (.nii.gz).
        output_dir: Directory for outputs. Defaults to flair_path's directory. Existing
            outputs are never overwritten.
        skull_strip: Run HD-BET on the FLAIR first (default True). False only for a
            FLAIR that is already skull-stripped.
        device: 'auto' (default; GPU if present, else CPU), 'cuda' / 'cuda:N', a GPU id
            ('0', '1', …), or 'cpu'.

    Returns:
        FlairSegmentResult with the mask and stats paths, lesion count, total lesion
        volume (mm³ and mL), and the exact model revision used.

    Raises:
        FileNotFoundError: If the FLAIR does not exist.
        FileExistsError: If an output file already exists.
        ValueError: If the FLAIR is not a .nii.gz file, or the device is unknown.
        RuntimeError: If the weights are unavailable or inference fails.
    """
    if not flair_path.exists():
        raise FileNotFoundError(f"FLAIR input not found: {flair_path}")
    if not flair_path.name.endswith(".nii.gz"):
        raise ValueError(f"FLAIR must be a zipped NIfTI (.nii.gz): {flair_path}")
    resolved_device = resolve_device(device)
    out_dir = output_dir if output_dir is not None else flair_path.parent
    stem = nii_stem(flair_path)
    lesion_mask = out_dir / f"{stem}_seg-flames.nii.gz"
    lesion_stats = out_dir / f"{stem}_seg-flames_lesion_stats.csv"
    brain_flair = out_dir / f"{stem}_desc-brain.nii.gz" if skull_strip else None
    existing = [p for p in (lesion_mask, lesion_stats, brain_flair) if p and p.exists()]
    if existing:
        raise FileExistsError(
            "Not overwriting existing output(s): "
            + ", ".join(str(p) for p in existing)
            + ". Choose another output_dir."
        )

    model_dir = weights.ensure_weights()

    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        cmd = [
            lst_python(),
            "-I",
            str(_runner()),
            "--flair",
            str(flair_path),
            "--work",
            str(work),
            "--model-dir",
            str(model_dir),
            "--device",
            resolved_device,
        ]
        if skull_strip:
            cmd.append("--skull-strip")
        print(
            f"[medmcp-neuro-ms] segment_ms_lesions_flair: running FLAMeS on {flair_path.name} "
            f"(device={resolved_device}, skull_strip={skull_strip})...",
            file=sys.stderr,
            flush=True,
        )
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=3600, env=lst_subprocess_env()
        )
        if proc.stderr:
            sys.stderr.write(proc.stderr)
            sys.stderr.flush()
        out = _last_json(proc.stdout)
        if proc.returncode != 0 or out is None or not Path(str(out.get("seg"))).is_file():
            tail = (proc.stderr or proc.stdout).strip()[-2000:]
            raise RuntimeError(f"FLAMeS failed (exit {proc.returncode}): {tail}")

        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(out["seg"]), lesion_mask)
        written_brain: Path | None = None
        if brain_flair is not None and out.get("brain"):
            shutil.copyfile(str(out["brain"]), brain_flair)
            written_brain = brain_flair

    warnings: list[str] = []
    brain_ml = out.get("brain_volume_ml")
    brain_volume_ml = round(float(brain_ml), 1) if brain_ml is not None else None
    low, high = _BRAIN_ML_PLAUSIBLE
    if brain_volume_ml is not None and not low <= brain_volume_ml <= high:
        warnings.append(
            f"HD-BET kept {brain_volume_ml} mL of brain, outside the plausible "
            f"{low:.0f}-{high:.0f} mL: the skull strip has probably failed (common on "
            "thick-slice 2D FLAIR), so lesions outside the kept region are missing. Check "
            "brain_flair_path before using the lesion load."
        )
    count = int(out["lesion_count"])
    volume = float(out["volume_mm3"])
    # Same columns as LST-AI's lesion_stats.csv, so both tools' stats read alike.
    lesion_stats.write_text(
        f"Num_Lesions,Num_Vox,Lesion_Volume\n{count},{int(out['voxels'])},{volume}\n"
    )

    return {
        "lesion_mask_path": str(lesion_mask),
        "lesion_stats_path": str(lesion_stats),
        "brain_flair_path": str(written_brain) if written_brain else None,
        "brain_volume_ml": brain_volume_ml,
        "warnings": warnings,
        "total_lesion_volume_mm3": round(volume, 2),
        "total_lesion_volume_ml": round(volume / 1000.0, 3),
        "lesion_count": count,
        "input_flair": str(flair_path),
        "skull_stripped": skull_strip,
        "device": resolved_device,
        "model": {
            "name": "FLAMeS (nnU-Net v2, Dataset004_WML, nnUNetTrainer_8000epochs, 3d_fullres)",
            "repo": weights.REPO_ID,
            "revision": weights.REVISION,
            "archive_sha256": weights.ARCHIVE_SHA256,
            "licence": weights.LICENCE,
            "citation": CITATION,
            "weights_dir": str(model_dir),
        },
        "_render": (
            "DISPLAY RULES — follow exactly:\n"
            "If warnings is not empty, state each warning first, plainly.\n"
            "Report the FLAIR-only MS lesion segmentation as a compact key-value list:\n"
            "  Lesion mask:   <lesion_mask_path>\n"
            "  Total volume:  <total_lesion_volume_ml> mL\n"
            "  Lesion count:  <lesion_count>\n"
            "  Model:         FLAMeS (FLAIR only), revision <first 12 of model.revision>\n"
            "  Device:        <device>\n"
            "List only the files in lesion_mask_path, lesion_stats_path and (if not null) "
            "brain_flair_path — nothing else was written. Omit internal keys.\n"
            "NEXT ACTION: The mask is in FLAIR space — offer to overlay it on the FLAIR in "
            "the viewer. Say that FLAMeS is a research tool, not for clinical use, and that "
            "its weights are CC BY-NC 4.0 (non-commercial use; cite "
            "doi:10.1111/jon.70085)."
        ),
    }
