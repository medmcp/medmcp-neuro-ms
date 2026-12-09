"""The FLAMeS model weights: where they live, how they get there, and how they are checked.

The weights are CC BY-NC 4.0 (non-commercial). They ship in the published image, unmodified
and under their own licence (named in NOTICE): the image build runs this file as a script,
which fetches the archive from a pinned Hugging Face revision, checks a pinned sha256 and
unpacks the members inference needs into ``/opt/flames/<rev>/``. The checkpoints are
Python pickles that nnU-Net loads with ``torch.load(weights_only=False)``: the hash pin is
what makes loading them mean "the exact bytes the authors published at that revision".

Lookup order at run time: ``$MEDMCP_FLAMES_DIR``, then the image's copy, then a cache in
the workspace (``<workspace>/.medmcp-workspace/models/flames/<rev>/``, for a local build
or a host-native install without the baked copy; moved there from the older
``<workspace>/.medmcp/models/flames/`` on first use). Only the workspace cache is ever filled at
run time; inside MedMCP the stack has no network, so the tool then says where to put the
archive by hand.

This file imports only the standard library at module level, so the image build can run
it with ``python -I`` before the package is installed.
"""

import contextlib
import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import cast

REPO_ID = "FrancescoLR/FLAMeS-model"
# The model repo's head as of 2026-08-13; the archive itself has been unchanged since
# it was uploaded on 2024-12-30 (commit 1c34003).
REVISION = "ea055aec0f55baa15d984c4fe92035aaa21c7b5c"
ARCHIVE = "Dataset004_WML.zip"
ARCHIVE_SHA256 = "943f49d4997fc752322f0892b4aa6dcfce64f99a8a8c445d38785f54af09c277"
ARCHIVE_SIZE = 2_351_319_537
ARCHIVE_URL = f"https://huggingface.co/{REPO_ID}/resolve/{REVISION}/{ARCHIVE}"
LICENCE = "CC BY-NC 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"
# Where the image build puts the weights (read-only at run time).
IMAGE_DIR = Path("/opt/flames") / REVISION[:12]

# nnU-Net's results layout inside the archive: the one trained-model folder inference
# needs (trainer nnUNetTrainer_8000epochs, plans nnUNetPlans, config 3d_fullres).
MODEL_SUBDIR = "Dataset004_WML/nnUNetTrainer_8000epochs__nnUNetPlans__3d_fullres"
FOLDS = (0, 1, 2, 3, 4)
CHECKPOINT = "checkpoint_final.pth"
# Only these are unpacked (about 1.25 GB): the final checkpoint of each fold and the
# JSON nnU-Net reads. checkpoint_best.pth, training logs and plots stay in the zip.
_NEEDED = frozenset(
    {f"{MODEL_SUBDIR}/{name}" for name in ("plans.json", "dataset.json")}
    | {f"{MODEL_SUBDIR}/fold_{f}/{CHECKPOINT}" for f in FOLDS}
)
_MARKER = "verified.json"


class WeightsUnavailableError(RuntimeError):
    """The FLAMeS weights are not in the cache and could not be fetched."""


def cache_dir() -> Path:
    """Where the weights for the pinned revision live.

    ``$MEDMCP_FLAMES_DIR`` if set; else ``<workspace>/.medmcp-workspace/models/flames/
    <rev>`` (MedMCP's workspace state; a ``<workspace>/.medmcp/models/flames`` from before
    is moved there on first use); else (no workspace, e.g. a host-native development
    install) ``~/.cache/medmcp-neuro-ms/flames/<rev>``. The folder is not created here.
    """
    override = os.environ.get("MEDMCP_FLAMES_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    # Imported here so the image build can run this file before the package exists.
    from medmcp_neuro_ms import _outputs

    ws = _outputs.workspace_root()
    if ws is None:
        return Path.home() / ".cache" / "medmcp-neuro-ms" / "flames" / REVISION[:12]
    # create=False: a failed download must leave no (root-owned) folders behind.
    base = _outputs.state_dir(
        "models",
        "flames",
        legacy=[_outputs.legacy_state("models", "flames")],
        workspace=ws,
        create=False,
    )
    return base / REVISION[:12]


def model_dir(root: Path) -> Path:
    """The nnU-Net trained-model folder under the cache root."""
    return root / MODEL_SUBDIR


def _is_ready(root: Path) -> bool:
    """Whether the unpacked weights are there and still hash as when they were unpacked.

    The marker maps each unpacked member to its sha256, recorded while unpacking the
    verified archive; every call re-hashes the members (about 1.25 GB, a few seconds),
    so a checkpoint swapped after unpacking is refused, not loaded.
    """
    marker = root / _MARKER
    try:
        recorded: object = json.loads(marker.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(recorded, dict):
        return False
    record = cast("dict[str, object]", recorded)
    members = record.get("members")
    if record.get("archive") != ARCHIVE_SHA256 or not isinstance(members, dict):
        return False
    hashes = cast("dict[str, str]", members)
    if frozenset(hashes) != _NEEDED:
        return False
    return all(
        (root / name).is_file() and sha256_of(root / name) == hashes[name] for name in _NEEDED
    )


def sha256_of(path: Path) -> str:
    """Hex sha256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(dest: Path) -> None:
    """Fetch the pinned archive to *dest* (via a .part file)."""
    part = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(ARCHIVE_URL, timeout=60) as resp, open(part, "wb") as fh:
            shutil.copyfileobj(resp, fh, length=1 << 20)
    except OSError as exc:
        part.unlink(missing_ok=True)
        raise WeightsUnavailableError(_instructions(dest, f"download failed ({exc})")) from exc
    part.replace(dest)


def _extract(archive: Path, root: Path) -> dict[str, str]:
    """Unpack only the needed members; refuse any path that would leave *root*.

    Returns:
        Each unpacked member's sha256.
    """
    root_resolved = root.resolve()
    hashes: dict[str, str] = {}
    with zipfile.ZipFile(archive) as zf:
        missing = _NEEDED - set(zf.namelist())
        if missing:
            raise WeightsUnavailableError(f"{archive} lacks expected members: {sorted(missing)}")
        for name in sorted(_NEEDED):
            target = (root / name).resolve()
            if not target.is_relative_to(root_resolved):
                raise WeightsUnavailableError(f"refusing archive member outside cache: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            hashes[name] = sha256_of(target)
    return hashes


def _instructions(archive: Path, why: str) -> str:
    return (
        f"FLAMeS weights are not available: {why}. The stack has no network access, so "
        f"fetch the archive on a machine that does and place it at {archive}:\n"
        f"  URL:    {ARCHIVE_URL}\n"
        f"  sha256: {ARCHIVE_SHA256} ({ARCHIVE_SIZE} bytes)\n"
        f"The weights are {LICENCE} (non-commercial use only). The published image has "
        "them built in; this image does not (a local build?). Then run the tool again — it "
        "checks the hash and unpacks them once."
    )


def ensure_weights(*, allow_download: bool = True) -> Path:
    """Return the verified nnU-Net model folder, fetching and unpacking it if needed.

    Raises:
        WeightsUnavailableError: no verified weights and none could be obtained, or
            the archive does not match the pinned sha256.
    """
    if not os.environ.get("MEDMCP_FLAMES_DIR", "").strip() and _is_ready(IMAGE_DIR):
        return model_dir(IMAGE_DIR)
    root = cache_dir()
    if _is_ready(root):
        return model_dir(root)
    archive = root / ARCHIVE
    if not archive.is_file():
        if not allow_download:
            raise WeightsUnavailableError(_instructions(archive, "archive not found"))
        created = [p for p in (root, *root.parents) if not p.exists()]
        root.mkdir(parents=True, exist_ok=True)
        try:
            _download(archive)
        except WeightsUnavailableError:
            # Leave no folders behind: the stack runs as root, and a root-owned cache
            # folder would stop the user from putting the archive where we ask them to.
            for folder in created:
                with contextlib.suppress(OSError):
                    folder.rmdir()
            raise
    got = sha256_of(archive)
    if got != ARCHIVE_SHA256:
        raise WeightsUnavailableError(
            f"{archive} has sha256 {got}, expected {ARCHIVE_SHA256} (revision "
            f"{REVISION[:12]}). Not loading it — the checkpoints are pickles. Delete the "
            "file and fetch it again from the pinned URL."
        )
    members = _extract(archive, root)
    (root / _MARKER).write_text(json.dumps({"archive": ARCHIVE_SHA256, "members": members}))
    # The unpacked members are what inference reads; the 2.3 GB archive is not needed.
    archive.unlink()
    return model_dir(root)


_IMAGE_README = f"""FLAMeS model weights ({REPO_ID}, revision {REVISION}),
unpacked unmodified from {ARCHIVE} (sha256 {ARCHIVE_SHA256}): the five
fold_*/checkpoint_final.pth files and plans.json / dataset.json.
Source: https://huggingface.co/{REPO_ID}
Licence: {LICENCE} ({LICENCE_URL}). Non-commercial use only; these weights are not
covered by the stack's Apache-2.0 licence.
Cite: Dereskewicz E, La Rosa F, dos Santos Silva J, et al. A Novel Convolutional Neural
Network for Automated Multiple Sclerosis Brain Lesion Segmentation. J Neuroimaging
35(5):e70085 (2025). doi:10.1111/jon.70085
"""


def bake(root: Path = IMAGE_DIR) -> Path:
    """Image build: fetch, verify and unpack the weights into *root*, with a licence note."""
    os.environ["MEDMCP_FLAMES_DIR"] = str(root)
    model = ensure_weights()
    (root / "README.txt").write_text(_IMAGE_README)
    return model


if __name__ == "__main__":
    print("FLAMeS weights:", bake())
