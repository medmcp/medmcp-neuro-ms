"""FLAMeS inference, run inside /opt/lst-venv (torch + nnU-Net v2 + HD-BET).

Not imported by the MCP wrapper: ``tools/flames.py`` runs it as
``/opt/lst-venv/bin/python -I flames_predict.py ...`` and reads the JSON it prints last.
It does three things, in order:

1. optionally skull-strips the FLAIR with HD-BET (LST-AI's own call into
   ``brainles_hd_bet``: all five folds, test-time augmentation on a GPU);
2. predicts the lesion mask with the FLAMeS nnU-Net ensemble — the settings of
   ``nnUNetv2_predict -d 004 -c 3d_fullres -tr nnUNetTrainer_8000epochs`` as the authors'
   app runs it: plans ``nnUNetPlans``, all five folds, ``checkpoint_final.pth``, step size
   0.5, Gaussian weighting, mirroring TTA;
3. counts lesions (3D 26-connectivity, as in the FLAMeS paper) and sums their volume,
   and reports the HD-BET brain volume so the wrapper can flag a failed strip.
"""

import argparse
import json
import sys
from pathlib import Path


def _strip(flair: Path, out: Path, device: str) -> Path:
    from lst_ai.strip import run_hdbet

    run_hdbet(str(flair), str(out), device, mode="accurate")
    if not out.is_file():
        raise RuntimeError(f"HD-BET wrote no skull-stripped image for {flair}")
    return out


def _predict(image: Path, out_stem: Path, model_dir: Path, device: str) -> Path:
    import torch
    from nnunetv2.inference.predict_from_raw_data import (
        nnUNetPredictor,
    )

    on_gpu = device != "cpu" and torch.cuda.is_available()
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_device=on_gpu,
        device=torch.device("cuda", int(device)) if on_gpu else torch.device("cpu"),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(model_dir), use_folds=(0, 1, 2, 3, 4), checkpoint_name="checkpoint_final.pth"
    )
    predictor.predict_from_files_sequential(
        [[str(image)]], [str(out_stem)], save_probabilities=False, overwrite=True
    )
    seg = out_stem.with_name(out_stem.name + ".nii.gz")
    if not seg.is_file():
        raise RuntimeError("nnU-Net wrote no segmentation")
    return seg


def _volume_ml(path: Path) -> float:
    import nibabel as nib
    import numpy as np

    img = nib.load(str(path))
    voxels = int((np.asanyarray(img.dataobj) > 0).sum())
    return voxels * float(np.prod(img.header.get_zooms()[:3])) / 1000.0


def _stats(seg: Path) -> dict[str, float | int]:
    import nibabel as nib
    import numpy as np
    from scipy.ndimage import (
        generate_binary_structure,
        label,
    )

    img = nib.load(str(seg))
    mask = np.asanyarray(img.dataobj) > 0
    _, count = label(mask, structure=generate_binary_structure(3, 3))
    voxels = int(mask.sum())
    voxel_mm3 = float(np.prod(img.header.get_zooms()[:3]))
    return {"lesion_count": int(count), "voxels": voxels, "volume_mm3": voxels * voxel_mm3}


def main() -> None:
    """Parse arguments, run the pipeline, print one JSON line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--flair", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--device", required=True)  # a GPU id or "cpu"
    ap.add_argument("--skull-strip", action="store_true")
    args = ap.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    image: Path = args.flair
    brain: Path | None = None
    if args.skull_strip:
        brain = _strip(args.flair, args.work / "brain.nii.gz", args.device)
        image = brain
    seg = _predict(image, args.work / "seg", args.model_dir, args.device)
    result = {
        "seg": str(seg),
        "brain": str(brain) if brain else None,
        # HD-BET's brain mask (LST-AI's run_hdbet names it <out>_bet.nii.gz).
        "brain_volume_ml": _volume_ml(args.work / "brain_bet.nii.gz") if brain else None,
        **_stats(seg),
    }
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
