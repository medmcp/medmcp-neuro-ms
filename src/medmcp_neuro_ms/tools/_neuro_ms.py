"""Shared internal utilities for medmcp-neuro-ms tools."""

import os
import shutil
import subprocess
from pathlib import Path

from medmcp_neuro_ms import _outputs
from medmcp_neuro_ms._outputs import workspace_root

# LST-AI lives in its own venv (its heavy torch/CUDA stack is kept apart from the
# lightweight mcp wrapper env); the image installs the `lst` CLI here.
_LST_VENV = Path(os.environ.get("LST_AI_VENV", "/opt/lst-venv"))

#: This stack's name in MedMCP's file convention: results go to results/medmcp/neuro-ms/.
STACK = "neuro-ms"


def results_file(what: str, ext: str, source: Path, output_dir: Path | None) -> Path:
    """Where a non-image result of *source* goes, without creating its folder.

    The same place and name as ``_outputs.result_path(STACK, what, ext, source=source,
    output_dir=output_dir)``: *output_dir* when the user named one, else the case's
    folder under ``results/medmcp/neuro-ms/`` (``…/BraTS/patient01/``), named
    ``<source stem>_<what>``. For a tool that plans its outputs before it starts and
    must not leave folders behind when it then fails.
    """
    if output_dir is not None and str(output_dir).strip():
        folder = Path(output_dir).expanduser()
    else:
        folder = _outputs.results_root() / STACK / _outputs.case_folder(source)
    return folder / _outputs.result_name(what, ext, source)


def place(src: Path, dst: Path) -> None:
    """Move a finished output into place, replacing an earlier one and its sidecar.

    The file is copied next to *dst* under a hidden name and then renamed, so *dst* is
    either the old file or the whole new one, never a partial copy. The old sidecar is
    removed so that the one written next describes only the new file.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(f".{dst.name}.part")
    try:
        shutil.copyfile(src, part)
        part.replace(dst)
    finally:
        part.unlink(missing_ok=True)
    _outputs.sidecar_path(dst).unlink(missing_ok=True)


def fallback_note(source: Path, written: Path, output_dir: Path | None) -> str | None:
    """Say so when an image derivative could not go beside its source.

    The convention sends it to ``results/medmcp/derived/…`` when the source's folder
    cannot be written (a read-only data drive) or lies outside the workspace.
    """
    if output_dir is not None and str(output_dir).strip():
        return None
    if written.parent.resolve() == source.parent.resolve():
        return None
    return (
        f"{source.parent} cannot be written (or lies outside the workspace), so the "
        f"image outputs were written to {written.parent} instead of beside {source.name}."
    )


def find_lst() -> str:
    """Locate the LST-AI ``lst`` CLI.

    Checks $LST_AI_BIN, then the isolated venv (/opt/lst-venv/bin/lst), then PATH.

    Raises:
        RuntimeError: If the lst CLI cannot be found.
    """
    override = os.environ.get("LST_AI_BIN")
    if override:
        return override
    candidate = _LST_VENV / "bin" / "lst"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    on_path = shutil.which("lst")
    if on_path:
        return on_path
    raise RuntimeError(
        "LST-AI 'lst' CLI not found. The medmcp-neuro-ms image installs it at "
        "/opt/lst-venv/bin/lst; set $LST_AI_BIN to override."
    )


def gpu_present() -> bool:
    """Return True if a CUDA GPU is visible, without importing torch.

    The wrapper venv has no torch, so probe the device nodes a CDI GPU container
    exposes (/dev/nvidia0…) and fall back to ``nvidia-smi -L``.
    """
    if any(Path("/dev").glob("nvidia[0-9]*")):
        return True
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
    except (FileNotFoundError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and "GPU" in out.stdout


def resolve_device(device: str) -> str:
    """Map a requested device to an LST-AI device token.

    LST-AI takes a GPU id ('0', '1', …) or 'cpu'. 'auto' picks the first GPU when one
    is visible, else 'cpu'. 'cuda' / 'gpu' mean the first GPU and 'cuda:N' GPU N, as in
    the other stacks; LST-AI itself would turn 'cuda' into 'cuda:cuda' and fail only after
    registration and skull stripping.

    Raises:
        ValueError: Anything else, before any work starts.
    """
    value = str(device).strip().lower()
    if value == "auto":
        return "0" if gpu_present() else "cpu"
    if value in {"cpu", "cuda", "gpu"}:
        return "cpu" if value == "cpu" else "0"
    if value.startswith("cuda:"):
        value = value.removeprefix("cuda:")
    if value.isdigit():
        return value
    raise ValueError(
        f"device must be 'auto', 'cpu', 'cuda', 'cuda:N' or a GPU id such as '0'; got {device!r}"
    )


def lst_subprocess_env() -> dict[str, str]:
    """Build the environment for the ``lst`` subprocess.

    LST-AI shells out to ``hd-bet`` (and runs in its own venv), so the venv's bin dir
    must be on PATH. torch (HD-BET and the native-PyTorch UNet3D ensemble) needs the CUDA
    runtime/cuDNN/cuBLAS shared libs; in /opt/lst-venv these come from torch's bundled
    ``nvidia-*-cu12`` packages (and torch/lib), so expose them on LD_LIBRARY_PATH.
    The CA bundle env (set on the image) is inherited for any first-run downloads.
    """
    env = dict(os.environ)
    bin_dir = _LST_VENV / "bin"
    if bin_dir.is_dir():
        env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}".rstrip(":")
    lib_dirs = [str(p) for p in _LST_VENV.glob("lib/python*/site-packages/nvidia/*/lib")]
    lib_dirs += [str(p) for p in _LST_VENV.glob("lib/python*/site-packages/torch/lib")]
    if lib_dirs:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([existing] if existing else []))
    return env


def lst_python() -> str:
    """The Python of the isolated venv that holds torch, nnU-Net, HD-BET and LST-AI."""
    return str(_LST_VENV / "bin" / "python")


def resolve_inside(path: str | Path, what: str, workspace: Path | None = None) -> Path:
    """Resolve *path* (absolute) and check that it lies inside the workspace.

    Args:
        path: The path as given in the tool call.
        what: What the path is, for the error message (``"output_path"``).
        workspace: The workspace root; detected when omitted. When no workspace can
            be determined (a host-native development install) nothing is enforced.

    Raises:
        ValueError: The path is relative, or outside the workspace.
    """
    raw = Path(path).expanduser()
    if not raw.is_absolute():
        raise ValueError(f"{what} must be an absolute path, got {str(path)!r}")
    resolved = raw.resolve()
    ws = workspace if workspace is not None else workspace_root()
    if ws is not None and not resolved.is_relative_to(ws):
        raise ValueError(f"{what} {resolved} is outside the workspace {ws}")
    return resolved
