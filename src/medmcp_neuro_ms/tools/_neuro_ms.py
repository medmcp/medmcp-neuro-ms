"""Shared internal utilities for medmcp-neuro-ms tools."""

import os
import re
import shutil
import subprocess
from pathlib import Path

# LST-AI lives in its own venv (its heavy torch/CUDA stack is kept apart from the
# lightweight mcp wrapper env); the image installs the `lst` CLI here.
_LST_VENV = Path(os.environ.get("LST_AI_VENV", "/opt/lst-venv"))

# Mount points that are never the workspace: the container's own filesystem, the
# kernel's pseudo-filesystems, and what the runtime injects (as in medmcp-neuro-core).
_SYSTEM_MOUNT_PREFIXES: tuple[str, ...] = (
    "/proc",
    "/sys",
    "/dev",
    "/etc",
    "/usr",
    "/lib",
    "/lib64",
    "/bin",
    "/sbin",
    "/run",
    "/var/run",
    "/app",
    "/opt",
)
_PSEUDO_FS: frozenset[str] = frozenset(
    {"proc", "sysfs", "devpts", "mqueue", "cgroup", "cgroup2", "overlay", "devtmpfs", "nsfs"}
)


def nii_stem(path: Path) -> str:
    """Return the NIfTI stem, stripping a .nii.gz or .nii suffix."""
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return path.stem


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


def detect_workspace_mount(mountinfo: Path = Path("/proc/self/mountinfo")) -> Path | None:
    """Find the workspace bind mount inside a stack container.

    The core gives a stack container exactly one bind mount (``-v <ws>:<ws>``) and no
    environment. Returns the single top-level non-system directory mount, or ``None``
    when there is none or more than one candidate.
    """
    try:
        lines = mountinfo.read_text().splitlines()
    except OSError:
        return None
    candidates: list[str] = []
    for line in lines:
        left, sep, right = line.partition(" - ")
        if not sep:
            continue
        fields = left.split()
        fstype = right.split()[0] if right.split() else ""
        if len(fields) < 5 or fstype in _PSEUDO_FS:
            continue
        mount_point = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[4])
        if mount_point == "/" or any(
            mount_point == p or mount_point.startswith(p + "/") for p in _SYSTEM_MOUNT_PREFIXES
        ):
            continue
        if not Path(mount_point).is_dir():
            continue
        candidates.append(mount_point.rstrip("/"))
    top = sorted(
        {c for c in candidates if not any(c != o and c.startswith(o + "/") for o in candidates)}
    )
    return Path(top[0]) if len(top) == 1 else None


def workspace_root() -> Path | None:
    """The workspace: ``MEDMCP_WORKSPACE`` if set, else the container's bind mount."""
    env = os.environ.get("MEDMCP_WORKSPACE", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return detect_workspace_mount()
