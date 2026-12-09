"""Tests for the FLAMeS (FLAIR-only) lesion segmentation tool and its weight cache.

The inference subprocess and the weights are mocked, so these run without torch,
nnU-Net, a GPU or the 2.3 GB archive. One test runs the real model; it is skipped
unless the image's venv and verified weights are present.
"""

import hashlib
import io
import json
import os
import subprocess
import sys
import urllib.error
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from medmcp_neuro_ms.tools import _flames_weights as weights
from medmcp_neuro_ms.tools.flames import FlairSegmentResult, segment_ms_lesions_flair

_RUN = "medmcp_neuro_ms.tools.flames.subprocess.run"
_ENV = "medmcp_neuro_ms.tools.flames.lst_subprocess_env"
_ENSURE = "medmcp_neuro_ms.tools.flames.weights.ensure_weights"


def _fake_run(
    cmd: list[str], *, capture_output: bool, text: bool, timeout: int, env: dict[str, str]
) -> MagicMock:
    """Write what the runner writes and print its JSON line after some log noise."""
    work = Path(cmd[cmd.index("--work") + 1])
    (work / "seg.nii.gz").write_bytes(b"\x1f\x8bseg")
    brain = None
    if "--skull-strip" in cmd:
        brain = work / "brain.nii.gz"
        brain.write_bytes(b"\x1f\x8bbrain")
    line = {
        "seg": str(work / "seg.nii.gz"),
        "brain": str(brain) if brain else None,
        "brain_volume_ml": 1234.56 if brain else None,
        "lesion_count": 12,
        "voxels": 4321,
        "volume_mm3": 3889.0,
    }
    result = MagicMock()
    result.returncode = 0
    result.stdout = "Predicting image...\nDone\n" + json.dumps(line) + "\n"
    result.stderr = ""
    return result


def _flair(tmp_path: Path) -> Path:
    flair = tmp_path / "sub-x_FLAIR.nii.gz"
    flair.write_bytes(b"\x1f\x8bfl")
    return flair


def _run(tmp_path: Path, **kwargs: Any) -> tuple[FlairSegmentResult, MagicMock]:
    with (
        patch(_ENSURE, return_value=tmp_path / "model"),
        patch(_ENV, return_value={}),
        patch(_RUN, side_effect=_fake_run) as run,
    ):
        res = segment_ms_lesions_flair(_flair(tmp_path), output_dir=tmp_path / "out", **kwargs)
    return res, run


def test_segment_reports_mask_count_and_volume(tmp_path: Path) -> None:
    """Outputs get the convention's names in output_dir; count and volume come from the runner."""
    res, run = _run(tmp_path, device="cpu")
    assert Path(res["lesion_mask_path"]).name == "sub-x_FLAIR_label-lesion_desc-flames_mask.nii.gz"
    assert Path(res["lesion_mask_path"]).is_file()
    assert res["lesion_count"] == 12
    assert res["total_lesion_volume_mm3"] == 3889.0
    assert res["total_lesion_volume_ml"] == 3.889
    assert res["device"] == "cpu"
    assert res["skull_stripped"] is True
    assert res["brain_volume_ml"] == 1234.6
    assert res["warnings"] == []
    brain = res["brain_flair_path"]
    assert brain is not None
    assert Path(brain).is_file()
    assert Path(brain).name == "sub-x_FLAIR_desc-hdbet.nii.gz"
    assert Path(res["lesion_stats_path"]).name == "sub-x_FLAIR_flames_lesion-stats.csv"
    stats = Path(res["lesion_stats_path"]).read_text().splitlines()
    assert stats == ["Num_Lesions,Num_Vox,Lesion_Volume", "12,4321,3889.0"]
    assert res["model"]["revision"] == weights.REVISION
    assert res["model"]["licence"] == "CC BY-NC 4.0"
    assert "CC BY-NC" in res["_render"]
    cmd = run.call_args[0][0]
    assert "--skull-strip" in cmd
    assert cmd[cmd.index("--device") + 1] == "cpu"
    assert cmd[cmd.index("--model-dir") + 1] == str(tmp_path / "model")
    assert cmd[1] == "-I"


def test_failed_skull_strip_is_flagged(tmp_path: Path) -> None:
    """An implausibly small HD-BET brain becomes a warning the render rules lead with."""

    def small_brain(cmd: list[str], **kwargs: Any) -> MagicMock:
        res = _fake_run(cmd, **kwargs)
        res.stdout = res.stdout.replace('"brain_volume_ml": 1234.56', '"brain_volume_ml": 164.4')
        return res

    with (
        patch(_ENSURE, return_value=tmp_path / "model"),
        patch(_ENV, return_value={}),
        patch(_RUN, side_effect=small_brain),
    ):
        # An explicit device: "auto" would probe nvidia-smi through the patched run.
        res = segment_ms_lesions_flair(_flair(tmp_path), output_dir=tmp_path / "out", device="cpu")
    assert res["brain_volume_ml"] == 164.4
    assert len(res["warnings"]) == 1
    assert "skull strip has probably failed" in res["warnings"][0]
    assert "warnings" in res["_render"]


def test_no_skull_strip_writes_no_brain(tmp_path: Path) -> None:
    """skull_strip=False passes no flag and writes no brain image."""
    res, run = _run(tmp_path, device="cuda:1", skull_strip=False)
    assert "--skull-strip" not in run.call_args[0][0]
    assert res["brain_flair_path"] is None
    assert res["device"] == "1"
    written = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert written == [
        "sub-x_FLAIR_flames_lesion-stats.csv",
        "sub-x_FLAIR_flames_lesion-stats.json",
        "sub-x_FLAIR_label-lesion_desc-flames_mask.json",
        "sub-x_FLAIR_label-lesion_desc-flames_mask.nii.gz",
    ]
    assert len(res["sidecar_paths"]) == 2


def test_rerun_replaces_its_outputs_and_an_earlier_strip(tmp_path: Path) -> None:
    """A re-run replaces the mask, the CSV, a <stem>_desc-hdbet already there and their sidecars."""
    out = tmp_path / "out"
    out.mkdir()
    for name in (
        "sub-x_FLAIR_label-lesion_desc-flames_mask.nii.gz",
        "sub-x_FLAIR_desc-hdbet.nii.gz",
        "sub-x_FLAIR_flames_lesion-stats.csv",
    ):
        (out / name).write_bytes(b"old")
    # A sidecar left by whatever made the earlier strip: replaced, not extended.
    (out / "sub-x_FLAIR_desc-hdbet.json").write_text('{"Other": "stack"}')
    res, _ = _run(tmp_path, device="cpu")
    assert Path(res["lesion_mask_path"]).read_bytes() == b"\x1f\x8bseg"
    assert Path(res["brain_flair_path"] or "").read_bytes() == b"\x1f\x8bbrain"
    assert Path(res["lesion_stats_path"]).read_text().startswith("Num_Lesions")
    brain_record = json.loads((out / "sub-x_FLAIR_desc-hdbet.json").read_text())
    assert "Other" not in brain_record
    assert brain_record["GeneratedBy"][0]["Tool"] == "segment_ms_lesions_flair"
    assert not [p.name for p in out.iterdir() if p.name.endswith(".part")]


def test_failed_run_keeps_earlier_outputs(tmp_path: Path) -> None:
    """A run that fails changes nothing: earlier outputs stay as they were."""
    out = tmp_path / "out"
    out.mkdir()
    mask = out / "sub-x_FLAIR_label-lesion_desc-flames_mask.nii.gz"
    mask.write_bytes(b"keep")
    failed = MagicMock(returncode=1, stdout="", stderr="CUDA out of memory")
    with (
        patch(_ENSURE, return_value=tmp_path / "model"),
        patch(_ENV, return_value={}),
        patch(_RUN, return_value=failed),
        pytest.raises(RuntimeError, match="FLAMeS failed"),
    ):
        segment_ms_lesions_flair(_flair(tmp_path), output_dir=out, device="cpu")
    assert mask.read_bytes() == b"keep"
    assert sorted(p.name for p in out.iterdir()) == [mask.name]


def test_runner_failure_raises(tmp_path: Path) -> None:
    """A runner that exits non-zero without its JSON line is a RuntimeError."""
    failed = MagicMock(returncode=1, stdout="", stderr="CUDA out of memory")
    with (
        patch(_ENSURE, return_value=tmp_path / "model"),
        patch(_ENV, return_value={}),
        patch(_RUN, return_value=failed),
        pytest.raises(RuntimeError, match="FLAMeS failed"),
    ):
        segment_ms_lesions_flair(_flair(tmp_path), output_dir=tmp_path / "out", device="cpu")
    assert not (tmp_path / "out").exists()


def test_bad_inputs(tmp_path: Path) -> None:
    """Missing file, wrong suffix and unknown device fail before any work."""
    with pytest.raises(FileNotFoundError):
        segment_ms_lesions_flair(tmp_path / "absent.nii.gz")
    nii = tmp_path / "x.nii"
    nii.write_bytes(b"x")
    with pytest.raises(ValueError, match="zipped NIfTI"):
        segment_ms_lesions_flair(nii)
    with pytest.raises(ValueError, match="device must be"):
        segment_ms_lesions_flair(_flair(tmp_path), device="tpu")


def test_default_places_and_sidecars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without output_dir: images beside the FLAIR, the CSV under the case's folders in results/."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    case = tmp_path / "data" / "patient01"
    case.mkdir(parents=True)
    flair = _flair(case)
    with (
        patch(_ENSURE, return_value=tmp_path / "model"),
        patch(_ENV, return_value={}),
        patch(_RUN, side_effect=_fake_run),
    ):
        res = segment_ms_lesions_flair(flair, device="cpu")
    results = tmp_path.resolve() / "results" / "medmcp" / "neuro-ms" / "data" / "patient01"
    assert (
        Path(res["lesion_mask_path"]) == case / "sub-x_FLAIR_label-lesion_desc-flames_mask.nii.gz"
    )
    assert Path(res["brain_flair_path"] or "") == case / "sub-x_FLAIR_desc-hdbet.nii.gz"
    assert Path(res["lesion_stats_path"]) == results / "sub-x_FLAIR_flames_lesion-stats.csv"
    assert sorted(p.name for p in case.iterdir()) == [
        "sub-x_FLAIR.nii.gz",
        "sub-x_FLAIR_desc-hdbet.json",
        "sub-x_FLAIR_desc-hdbet.nii.gz",
        "sub-x_FLAIR_label-lesion_desc-flames_mask.json",
        "sub-x_FLAIR_label-lesion_desc-flames_mask.nii.gz",
    ]
    assert res["sidecar_paths"] == [
        str(case / "sub-x_FLAIR_label-lesion_desc-flames_mask.json"),
        str(results / "sub-x_FLAIR_flames_lesion-stats.json"),
        str(case / "sub-x_FLAIR_desc-hdbet.json"),
    ]
    mask_record = json.loads(Path(res["sidecar_paths"][0]).read_text())
    assert mask_record["Sources"] == [str(flair)]
    assert mask_record["GeneratedBy"][0]["Tool"] == "segment_ms_lesions_flair"
    assert mask_record["Parameters"]["model_revision"] == weights.REVISION
    assert mask_record["Parameters"]["skull_strip"] is True
    brain_record = json.loads(Path(res["sidecar_paths"][2]).read_text())
    assert brain_record["Parameters"]["method"] == "HD-BET"
    assert res["warnings"] == []


def test_cases_with_the_same_file_name_do_not_collide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """patient01/FLAIR and patient02/FLAIR get their stats in their own case folders."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    stats: list[Path] = []
    for case in ("patient01", "patient02"):
        folder = tmp_path / "BraTS" / case
        folder.mkdir(parents=True)
        with (
            patch(_ENSURE, return_value=tmp_path / "model"),
            patch(_ENV, return_value={}),
            patch(_RUN, side_effect=_fake_run),
        ):
            res = segment_ms_lesions_flair(_flair(folder), device="cpu")
        stats.append(Path(res["lesion_stats_path"]))
    results = tmp_path.resolve() / "results" / "medmcp" / "neuro-ms" / "BraTS"
    assert stats == [
        results / "patient01" / "sub-x_FLAIR_flames_lesion-stats.csv",
        results / "patient02" / "sub-x_FLAIR_flames_lesion-stats.csv",
    ]
    assert all(p.is_file() for p in stats)


def test_failed_run_leaves_no_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Planning the default paths creates nothing; a failed run leaves no results folder."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    failed = MagicMock(returncode=1, stdout="", stderr="boom")
    with (
        patch(_ENSURE, return_value=tmp_path / "model"),
        patch(_ENV, return_value={}),
        patch(_RUN, return_value=failed),
        pytest.raises(RuntimeError, match="FLAMeS failed"),
    ):
        segment_ms_lesions_flair(_flair(tmp_path), device="cpu")
    assert not (tmp_path / "results").exists()


# ── weight cache ───────────────────────────────────────────────────────────────


def _fake_archive() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name in sorted(weights._NEEDED):  # pyright: ignore[reportPrivateUsage]
            zf.writestr(name, f"content of {name}")
        zf.writestr(f"{weights.MODEL_SUBDIR}/fold_0/checkpoint_best.pth", "not needed")
    return buf.getvalue()


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A cache dir via $MEDMCP_FLAMES_DIR, with the pinned hash swapped for a fake's."""
    root = tmp_path / "cache"
    monkeypatch.setenv("MEDMCP_FLAMES_DIR", str(root))
    return root


def test_cache_dir_is_under_the_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without an override the weights live in <workspace>/.medmcp-workspace/models/flames/<rev>."""
    monkeypatch.delenv("MEDMCP_FLAMES_DIR", raising=False)
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    expected = (
        tmp_path.resolve() / ".medmcp-workspace" / "models" / "flames" / weights.REVISION[:12]
    )
    assert weights.cache_dir() == expected
    assert not (tmp_path / ".medmcp-workspace").exists(), "looking up must not create it"


def test_cache_from_before_is_moved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Weights unpacked in the old <workspace>/.medmcp/models/flames are moved and still used."""
    old = tmp_path / ".medmcp" / "models" / "flames" / weights.REVISION[:12]
    _unpacked(old, monkeypatch)
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(weights, "IMAGE_DIR", tmp_path / "no-image")
    new = tmp_path.resolve() / ".medmcp-workspace" / "models" / "flames" / weights.REVISION[:12]
    assert weights.ensure_weights(allow_download=False) == new / weights.MODEL_SUBDIR
    assert (new / weights.MODEL_SUBDIR / "fold_0" / weights.CHECKPOINT).is_file()
    assert not (tmp_path / ".medmcp" / "models" / "flames").exists()


def test_override_wins_over_the_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """$MEDMCP_FLAMES_DIR beats the workspace, and the old cache is then left alone."""
    old = tmp_path / ".medmcp" / "models" / "flames"
    old.mkdir(parents=True)
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("MEDMCP_FLAMES_DIR", str(tmp_path / "mine"))
    assert weights.cache_dir() == tmp_path / "mine"
    assert old.is_dir()
    assert not (tmp_path / ".medmcp-workspace").exists()


def test_placed_archive_is_verified_unpacked_and_removed(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hand-placed archive with the pinned hash is unpacked (needed members only)."""
    data = _fake_archive()
    monkeypatch.setattr(weights, "ARCHIVE_SHA256", hashlib.sha256(data).hexdigest())
    cache.mkdir(parents=True)
    (cache / weights.ARCHIVE).write_bytes(data)

    model = weights.ensure_weights(allow_download=False)

    assert model == cache / weights.MODEL_SUBDIR
    assert (model / "fold_4" / weights.CHECKPOINT).is_file()
    assert not (model / "fold_0" / "checkpoint_best.pth").exists()
    assert not (cache / weights.ARCHIVE).exists()
    # Second call: nothing to unpack, just the re-hash.
    assert weights.ensure_weights(allow_download=False) == model


def _unpacked(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Verified weights in *root*, as the image build leaves them."""
    data = _fake_archive()
    monkeypatch.setattr(weights, "ARCHIVE_SHA256", hashlib.sha256(data).hexdigest())
    root.mkdir(parents=True)
    (root / weights.ARCHIVE).write_bytes(data)
    monkeypatch.setenv("MEDMCP_FLAMES_DIR", str(root))
    weights.ensure_weights(allow_download=False)
    monkeypatch.delenv("MEDMCP_FLAMES_DIR")
    return root


def test_image_copy_is_used_before_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the weights in the image, nothing is looked for or written in the workspace."""
    image = _unpacked(tmp_path / "opt" / "flames", monkeypatch)
    monkeypatch.setattr(weights, "IMAGE_DIR", image)
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path / "ws"))
    assert weights.ensure_weights(allow_download=False) == image / weights.MODEL_SUBDIR
    assert not (tmp_path / "ws").exists()


def test_override_wins_over_the_image_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """$MEDMCP_FLAMES_DIR is explicit, so it is used even when the image has weights."""
    image = _unpacked(tmp_path / "image", monkeypatch)
    monkeypatch.setattr(weights, "IMAGE_DIR", image)
    other = _unpacked(tmp_path / "other", monkeypatch)
    monkeypatch.setenv("MEDMCP_FLAMES_DIR", str(other))
    assert weights.ensure_weights(allow_download=False) == other / weights.MODEL_SUBDIR


def test_bake_writes_the_licence_note(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The image build's entry point unpacks the weights and names their licence."""
    data = _fake_archive()
    monkeypatch.setattr(weights, "ARCHIVE_SHA256", hashlib.sha256(data).hexdigest())
    root = tmp_path / "bake"
    root.mkdir()
    (root / weights.ARCHIVE).write_bytes(data)
    monkeypatch.delenv("MEDMCP_FLAMES_DIR", raising=False)
    assert weights.bake(root) == root / weights.MODEL_SUBDIR
    note = (root / "README.txt").read_text()
    assert "CC BY-NC 4.0" in note and weights.REVISION in note and "doi:10.1111/jon.70085" in note


def test_weights_module_runs_without_the_package() -> None:
    """The image build runs the file with ``python -I`` before the package is installed."""
    src = Path(weights.__file__).read_text()
    code = src.replace('if __name__ == "__main__":', "if False:") + "\nprint(IMAGE_DIR)\n"
    out = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == str(weights.IMAGE_DIR)


def test_wrong_hash_is_refused(cache: Path) -> None:
    """An archive that does not match the pin is never unpacked."""
    cache.mkdir(parents=True)
    (cache / weights.ARCHIVE).write_bytes(_fake_archive())
    with pytest.raises(weights.WeightsUnavailableError, match="expected 943f49d4"):
        weights.ensure_weights(allow_download=False)
    assert not (cache / "Dataset004_WML").exists()


def test_swapped_checkpoint_after_unpacking_is_refused(
    cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The per-member hashes catch a checkpoint changed after it was unpacked."""
    data = _fake_archive()
    monkeypatch.setattr(weights, "ARCHIVE_SHA256", hashlib.sha256(data).hexdigest())
    cache.mkdir(parents=True)
    (cache / weights.ARCHIVE).write_bytes(data)
    model = weights.ensure_weights(allow_download=False)
    (model / "fold_2" / weights.CHECKPOINT).write_bytes(b"something else")
    with pytest.raises(weights.WeightsUnavailableError, match="archive not found"):
        weights.ensure_weights(allow_download=False)


def test_offline_download_says_where_to_put_the_archive(cache: Path) -> None:
    """With no network (the stack's normal state) the error names URL, hash and path."""
    with (
        patch(
            "medmcp_neuro_ms.tools._flames_weights.urllib.request.urlopen",
            side_effect=urllib.error.URLError("Temporary failure in name resolution"),
        ),
        pytest.raises(weights.WeightsUnavailableError) as err,
    ):
        weights.ensure_weights()
    msg = str(err.value)
    assert weights.ARCHIVE_URL in msg
    assert weights.ARCHIVE_SHA256 in msg
    assert str(cache / weights.ARCHIVE) in msg
    assert "CC BY-NC 4.0" in msg
    assert not cache.exists(), "a failed download must not leave a (root-owned) folder"


def test_detect_workspace_mount(tmp_path: Path) -> None:
    """The one non-system bind mount is the workspace."""
    from medmcp_neuro_ms._outputs import detect_workspace_mount

    ws = tmp_path / "ws"
    ws.mkdir()
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        "1 0 0:1 / / rw - overlay overlay rw\n"
        "2 1 0:2 / /proc rw - proc proc rw\n"
        f"3 1 8:1 /home/u/ws {ws} rw - ext4 /dev/sda1 rw\n"
        "4 1 8:1 /etc/hosts /etc/hosts rw - ext4 /dev/sda1 rw\n"
    )
    assert detect_workspace_mount(mountinfo) == ws


# ── the real model (only where the image's venv and verified weights are) ──────

_REAL_FLAIR = os.environ.get("MEDMCP_FLAMES_TEST_FLAIR", "")


@pytest.mark.skipif(
    not (
        Path("/opt/lst-venv/bin/python").is_file()
        and _REAL_FLAIR
        and Path(_REAL_FLAIR).is_file()
        and (
            weights._is_ready(weights.IMAGE_DIR)  # pyright: ignore[reportPrivateUsage]
            or weights._is_ready(weights.cache_dir())  # pyright: ignore[reportPrivateUsage]
        )
    ),
    reason="needs /opt/lst-venv, verified FLAMeS weights and $MEDMCP_FLAMES_TEST_FLAIR",
)
def test_real_model(tmp_path: Path) -> None:
    """End to end on a real FLAIR: a mask with at least one lesion."""
    res = segment_ms_lesions_flair(Path(_REAL_FLAIR), output_dir=tmp_path)
    assert Path(res["lesion_mask_path"]).is_file()
    assert res["lesion_count"] > 0
