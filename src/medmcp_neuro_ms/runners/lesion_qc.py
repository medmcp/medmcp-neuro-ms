"""A QC picture of a lesion mask on its FLAIR, run inside /opt/lst-venv (nibabel, matplotlib).

Not imported by the MCP wrapper: ``tools/batch.py`` runs it as
``/opt/lst-venv/bin/python -I lesion_qc.py <flair> <mask> <out.png> <title>`` and reads
the JSON it prints last. Three axial slices (the ones with the most lesion voxels, or
the middle ones when the mask is empty), each shown as the FLAIR alone and with the mask
in red on top, both images turned to the nearest RAS orientation.
"""

import argparse
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def _slices(mask: np.ndarray, n: int = 3) -> list[int]:
    per_slice = mask.reshape(-1, mask.shape[2]).sum(axis=0)
    if per_slice.max() == 0:
        mid = mask.shape[2] // 2
        step = max(1, mask.shape[2] // 6)
        return [mid - step, mid, mid + step]
    order = np.argsort(per_slice)[::-1]
    picked: list[int] = []
    gap = max(2, mask.shape[2] // 20)
    for z in order:
        if per_slice[z] == 0:
            break
        if all(abs(int(z) - p) >= gap for p in picked):
            picked.append(int(z))
        if len(picked) == n:
            break
    return sorted(picked)


def main() -> int:
    """Write the PNG; print {"png": ..., "slices": [...]} last."""
    p = argparse.ArgumentParser()
    p.add_argument("flair")
    p.add_argument("mask")
    p.add_argument("out")
    p.add_argument("title")
    a = p.parse_args()
    flair_img = nib.as_closest_canonical(nib.load(a.flair))
    mask_img = nib.as_closest_canonical(nib.load(a.mask))
    flair = np.asarray(flair_img.dataobj, dtype=np.float32)
    mask = np.asarray(mask_img.dataobj) > 0
    if flair.ndim == 4:
        flair = flair[..., 0]
    if mask.ndim == 4:
        mask = mask[..., 0]
    if flair.shape != mask.shape:
        print(json.dumps({"error": f"mask shape {mask.shape} differs from FLAIR {flair.shape}"}))
        return 1
    zoom_x, zoom_y = (float(z) for z in flair_img.header.get_zooms()[:2])
    lo, hi = np.percentile(flair[flair > 0] if (flair > 0).any() else flair, [1, 99])
    zs = _slices(mask)
    fig, axes = plt.subplots(2, len(zs), figsize=(4 * len(zs), 8), facecolor="black")
    for col, z in enumerate(zs):
        img = np.rot90(flair[:, :, z])
        seg = np.rot90(mask[:, :, z])
        for row in range(2):
            ax = axes[row, col]
            # Rows are y and columns x after the rotation: keep the voxels' true shape.
            aspect = zoom_y / zoom_x
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest", aspect=aspect)
            if row == 1:
                red = np.zeros((*seg.shape, 4), dtype=np.float32)
                red[seg] = (1.0, 0.0, 0.0, 0.6)
                ax.imshow(red, interpolation="nearest", aspect=aspect)
            ax.set_title(f"z={z}" + (" + mask" if row else ""), color="white", fontsize=9)
            ax.axis("off")
    fig.suptitle(a.title, color="white", fontsize=11)
    fig.tight_layout()
    fig.savefig(a.out, dpi=80, facecolor="black")
    plt.close(fig)
    print(json.dumps({"png": a.out, "slices": zs}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
