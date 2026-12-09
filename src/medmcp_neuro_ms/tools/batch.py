"""MS lesion segmentation over a list of cases, as one background job.

``segment_ms_lesions_batch`` takes the cases (a confirmed selection, a table or a list),
checks them and starts one background job that runs LST-AI (or FLAMeS) case by case:

- With a core that runs stack jobs (``MEDMCP_JOBS=1``) the tool answers with a
  ``medmcp_job`` request and the core runs ``medmcp-neuro-ms-job call
  segment_ms_lesions_batch '<arguments>'`` in a container of its own, so the batch keeps
  running when the chat is idle or closed.
- Otherwise the same command runs as a detached process in this container, which the
  core removes when the stack is idle.

Each case runs in its own process into ``<output_dir>/<case_id>/`` and ends with a
``case.json`` record (done or failed, with the reason). A case that fails is recorded
and the batch goes on. Calling the tool again with the same arguments continues: cases
whose record says done are skipped when their input files are the ones recorded (path,
size, mtime_ns, SHA-256 below 2 GB); a case whose inputs changed, and a failed one, runs
again.
``<output_dir>/lesion_volumes.csv`` (one row per case) and a QC picture per case
(``<case_id>/qc.png``: three axial FLAIR slices with the mask in red) are written as the
cases finish.
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from importlib.resources import files as _pkg_files
from pathlib import Path
from typing import Any, Literal

from medmcp_neuro_ms import _outputs
from medmcp_neuro_ms.tools import _jobs
from medmcp_neuro_ms.tools._batch import Case, find_cases
from medmcp_neuro_ms.tools._neuro_ms import (
    STACK,
    lst_python,
    lst_subprocess_env,
    resolve_device,
    resolve_inside,
    workspace_root,
)
from medmcp_neuro_ms.tools._tables import sha256_file

JsonDict = dict[str, Any]
Method = Literal["lst-ai", "flames"]

JOBS_ENV = "MEDMCP_JOBS"
SUMMARY_FILE = "lesion_volumes.csv"
CASE_RECORD = "case.json"
QC_FILE = "qc.png"
WORK_DIR = ".work"
REGIONS = ("Periventricular", "Juxtacortical", "Subcortical", "Infratentorial")
SUMMARY_COLUMNS = [
    "case_id",
    "collection",
    "subject_id",
    "session_id",
    "status",
    "lesion_count",
    "total_lesion_volume_ml",
    "total_lesion_volume_mm3",
    *[f"{r.lower()}_mm3" for r in REGIONS],
    "method",
    "device",
    "seconds",
    "lesion_mask",
    "qc_png",
    "flair",
    "t1",
    "warnings",
    "error",
]
_STARTUP_WATCH_SEC = 15.0
_LAUNCHED: dict[str, subprocess.Popen[bytes]] = {}

JOB_NOTE = (
    "MedMCP runs this as a background job in a container of its own. It keeps running "
    "when this chat is idle or closed and when MedMCP restarts, until every case is done "
    "or it is stopped (stop_lesion_batch, or Stop in the Tool stacks window)."
)
SESSION_NOTE = (
    "This runs in the background inside the neuro-ms tool container, which MedMCP removes "
    "about two minutes after the last neuro-ms tool call: it only keeps running while "
    "lesion_batch_status is called now and then. Finished cases are kept; calling "
    "segment_ms_lesions_batch again with the same arguments continues with the rest."
)
RESEARCH_NOTE = (
    "LST-AI and FLAMeS are research tools, not approved for clinical use; FLAMeS weights "
    "are CC BY-NC 4.0 (non-commercial use only)."
)


def core_runs_jobs() -> bool:
    """Whether the core offered to run the job in a container of its own."""
    return os.environ.get(JOBS_ENV, "").strip() == "1"


def _settings(
    method: str, annotate: bool, already_stripped: bool, skull_strip: bool, threads: int
) -> JsonDict:
    """What makes two runs of a case comparable (a finished case is reused only if equal)."""
    if method == "lst-ai":
        return {"method": method, "annotate": annotate, "already_stripped": already_stripped}
    return {"method": method, "skull_strip": skull_strip}


def _check_image(path: str, what: str, ws: Path | None) -> str | None:
    """Why an input image cannot be used, or None."""
    try:
        p = resolve_inside(path, what, ws)
    except ValueError as exc:
        return str(exc)
    if not p.is_file():
        return f"{what} not found: {p}"
    if not p.name.endswith(".nii.gz"):
        return f"{what} is not a .nii.gz file: {p.name}"
    return None


def read_case(case_dir: Path) -> JsonDict | None:
    """A case's ``case.json``, or None."""
    try:
        data: object = json.loads((case_dir / CASE_RECORD).read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None  # pyright: ignore[reportUnknownVariableType]


# Inputs below this size are hashed (SHA-256) for the reuse check; a 17 MB FLAIR takes
# about 30 ms. Larger files are compared by size and modification time only.
HASH_LIMIT_BYTES = 2 * 1024**3
_HASHES: dict[tuple[str, int, int], str] = {}


def input_fingerprint(path: str) -> JsonDict:
    """What identifies an input file: resolved path, size, mtime_ns, sha256 (< 2 GB)."""
    p = Path(path).resolve()
    try:
        st = p.stat()
    except OSError:
        return {"path": str(p), "size": None, "mtime_ns": None, "sha256": None}
    key = (str(p), st.st_size, st.st_mtime_ns)
    digest: str | None = None
    if st.st_size < HASH_LIMIT_BYTES:
        digest = _HASHES.get(key)
        if digest is None:
            digest = sha256_file(p)
            _HASHES[key] = digest
    return {"path": str(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest}


def case_inputs(case: JsonDict) -> JsonDict:
    """The fingerprints of a case's inputs (FLAIR, and the T1 when there is one)."""
    out: JsonDict = {"flair": input_fingerprint(str(case["flair"]))}
    if case.get("t1"):
        out["t1"] = input_fingerprint(str(case["t1"]))
    return out


def case_state(case_dir: Path, settings: JsonDict, case: JsonDict) -> str:
    """``done`` (reuse it), ``input_changed`` (done, but from other input files) or ``todo``.

    A finished case is reused only when its settings, its mask and every input (path,
    size, mtime_ns and, below 2 GB, SHA-256) are as recorded.
    """
    rec = read_case(case_dir)
    if not (
        rec
        and rec.get("status") == "done"
        and rec.get("settings") == settings
        and rec.get("lesion_mask")
        and Path(str(rec["lesion_mask"])).is_file()
    ):
        return "todo"
    return "done" if rec.get("inputs") == case_inputs(case) else "input_changed"


def case_done(case_dir: Path, settings: JsonDict, case: JsonDict) -> bool:
    """Whether the case can be reused as it is (see :func:`case_state`)."""
    return case_state(case_dir, settings, case) == "done"


def prepare_batch(
    output_dir: str | None = None,
    cases_path: str | None = None,
    cases: list[dict[str, Any]] | None = None,
    method: Method = "lst-ai",
    flair_role: str | None = None,
    t1_role: str | None = None,
    subject_column: str | None = None,
    session_column: str | None = None,
    flair_column: str | None = None,
    t1_column: str | None = None,
    annotate: bool = True,
    already_stripped: bool = False,
    skull_strip: bool = True,
    device: str = "auto",
    threads: int = 4,
) -> JsonDict:
    """Validate a segment_ms_lesions_batch call and return the job request.

    Shared by the tool and the job entrypoint, so the job refuses what the tool refuses.

    Raises:
        ValueError: A path outside the workspace, an unknown method or device, columns
            or roles that cannot be found, no runnable case, or an output folder holding
            cases finished with other settings.
        FileNotFoundError: The cases table does not exist.
    """
    if method not in ("lst-ai", "flames"):
        raise ValueError("method must be 'lst-ai' (T1 + FLAIR) or 'flames' (FLAIR only)")
    if threads < 1:
        raise ValueError("threads must be at least 1")
    resolve_device(device)  # refuse an unknown device before anything starts
    ws = workspace_root()
    if output_dir is not None and output_dir.strip():
        out = resolve_inside(output_dir, "output_dir", ws)
    else:
        out = _outputs.results_root(ws) / STACK / f"lesion-batch-{method}"
    if out.exists() and not out.is_dir():
        raise ValueError(f"output_dir {out} exists and is not a folder")
    table = resolve_inside(cases_path, "cases_path", ws) if cases_path else None
    need_t1 = method == "lst-ai"
    found = find_cases(
        cases_path=table,
        cases=cases,
        need_t1=need_t1,
        flair_role=flair_role,
        t1_role=t1_role,
        subject_column=subject_column,
        session_column=session_column,
        flair_column=flair_column,
        t1_column=t1_column,
    )
    settings = _settings(method, annotate, already_stripped, skull_strip, threads)
    runnable: list[Case] = []
    problems = [dict(p) for p in found.problems]
    for case in found.cases:
        reasons = [
            why
            for what, path in (("FLAIR", case.flair), ("T1", case.t1 if need_t1 else ""))
            if path and (why := _check_image(path, what, ws))
        ]
        if reasons:
            problems.append({"case_id": case.case_id, "reason": "; ".join(reasons)})
        else:
            runnable.append(case)
    other = [
        c.case_id
        for c in runnable
        if (rec := read_case(out / c.case_id)) is not None
        and rec.get("status") == "done"
        and rec.get("settings") != settings
    ]
    if other:
        raise ValueError(
            f"{out} holds {len(other)} finished case(s) made with other settings (e.g. "
            f"{other[0]}); choose another output_dir so the batch is one method"
        )
    states = {c.case_id: case_state(out / c.case_id, settings, c.as_dict()) for c in runnable}
    done = [cid for cid, st in states.items() if st == "done"]
    changed = [cid for cid, st in states.items() if st == "input_changed"]
    return {
        "output_dir": str(out),
        "source": found.source,
        "settings": settings,
        "device": device,
        "threads": threads,
        "cases": [c.as_dict() for c in runnable],
        "problems": problems,
        "already_done": done,
        "input_changed": changed,
        "job_id": _jobs.job_id_for(out),
        "registry": str(_jobs.registry(out)),
    }


# ── one case (runs in its own process, see medmcp_neuro_ms.job) ────────────────────


def _qc_runner() -> Path:
    return Path(str(_pkg_files("medmcp_neuro_ms") / "runners" / "lesion_qc.py"))


def write_qc(flair: Path, mask: Path, png: Path, title: str) -> str | None:
    """Draw the QC picture; the reason when it could not be drawn, else None."""
    try:
        proc = subprocess.run(
            [lst_python(), "-I", str(_qc_runner()), str(flair), str(mask), str(png), title],
            capture_output=True,
            text=True,
            timeout=300,
            env=lst_subprocess_env(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"QC picture not drawn: {exc}"
    if proc.returncode != 0 or not png.is_file():
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
        return "QC picture not drawn: " + " | ".join(tail)
    return None


_ERROR_LINE = re.compile(r"^[A-Za-z_][\w.]*(Error|Exception|Interrupt)\b.*")


def short_error(exc: BaseException) -> str:
    """The reason a case failed, in one line: the program's last error line if any.

    LST-AI's message ends with a Python traceback; its last ``SomethingError: ...`` line
    says what went wrong. The whole output stays in the job log.
    """
    text = str(exc).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    hits = [ln for ln in lines[1:] if _ERROR_LINE.match(ln)]
    first = lines[0] if lines else ""
    if hits:
        head = first.split(":", 1)[0] if first else type(exc).__name__
        return f"{type(exc).__name__}: {head}: {hits[-1][:400]}"
    return f"{type(exc).__name__}: {text[-400:]}"


def run_case(request: JsonDict, case: JsonDict) -> JsonDict:
    """Segment one case into ``<output_dir>/<case_id>/`` and write its ``case.json``.

    Never raises for a failing case: the reason goes into the record.
    """
    from medmcp_neuro_ms.tools.flames import segment_ms_lesions_flair
    from medmcp_neuro_ms.tools.segmentation import segment_ms_lesions

    settings: JsonDict = request["settings"]
    case_dir = Path(str(request["output_dir"])) / str(case["case_id"])
    work = case_dir / WORK_DIR
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    record: JsonDict = {
        **case,
        "status": "failed",
        "settings": settings,
        "device": None,
        "started_at": time.time(),
        "inputs": case_inputs(case),
    }
    t0 = time.monotonic()
    try:
        ws = workspace_root()
        for what, path in (("FLAIR", case["flair"]), ("T1", case.get("t1") or "")):
            if path and (why := _check_image(str(path), what, ws)):
                raise FileNotFoundError(why)
        if settings["method"] == "lst-ai":
            res: JsonDict = dict(
                segment_ms_lesions(
                    Path(str(case["t1"])),
                    Path(str(case["flair"])),
                    output_dir=work,
                    device=str(request["device"]),
                    already_stripped=bool(settings["already_stripped"]),
                    annotate=bool(settings["annotate"]),
                    threads=int(request["threads"]),
                )
            )
        else:
            res = dict(
                segment_ms_lesions_flair(
                    Path(str(case["flair"])),
                    output_dir=work,
                    skull_strip=bool(settings["skull_strip"]),
                    device=str(request["device"]),
                )
            )
        for item in work.iterdir():
            os.replace(item, case_dir / item.name)
        mask = case_dir / Path(str(res["lesion_mask_path"])).name
        volume_mm3 = float(res["total_lesion_volume_mm3"])
        regions: dict[str, float] = dict(res.get("region_volumes_mm3") or {})
        warnings: list[str] = list(res.get("warnings") or [])
        record.update(
            {
                "status": "done",
                "error": None,
                "device": res.get("device"),
                "lesion_count": int(res["lesion_count"]),
                "total_lesion_volume_mm3": round(volume_mm3, 2),
                "total_lesion_volume_ml": round(volume_mm3 / 1000.0, 4),
                "region_volumes_mm3": regions or None,
                "lesion_mask": str(mask),
            }
        )
        title = f"{case['case_id']}: {volume_mm3 / 1000.0:.2f} mL, {res['lesion_count']} lesions"
        qc_problem = write_qc(Path(str(case["flair"])), mask, case_dir / QC_FILE, title)
        if qc_problem:
            warnings.append(qc_problem)
        else:
            record["qc_png"] = str(case_dir / QC_FILE)
        record["warnings"] = warnings
    except Exception as exc:
        record["error"] = short_error(exc)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    record["seconds"] = round(time.monotonic() - t0, 1)
    record["finished_at"] = time.time()
    _jobs.write_json(case_dir / CASE_RECORD, record)
    return record


# ── the summary table ──────────────────────────────────────────────────────────


def summary_rows(request: JsonDict) -> list[JsonDict]:
    """One row per case of the request (input problems included), in request order."""
    out = Path(str(request["output_dir"]))
    rows: list[JsonDict] = []
    for case in request["cases"]:
        rec = read_case(out / str(case["case_id"])) or {}
        if rec and rec.get("settings") != request["settings"]:
            rec = {}
        elif rec and rec.get("status") == "done" and rec.get("inputs") != case_inputs(case):
            rec = {}  # made from other input files: re-run, not a result for this case
        regions: dict[str, Any] = dict(rec.get("region_volumes_mm3") or {})
        rows.append(
            {
                **{k: case.get(k, "") for k in ("case_id", "collection", "subject_id")},
                "session_id": case.get("session_id", ""),
                "status": rec.get("status", "pending"),
                "lesion_count": rec.get("lesion_count"),
                "total_lesion_volume_ml": rec.get("total_lesion_volume_ml"),
                "total_lesion_volume_mm3": rec.get("total_lesion_volume_mm3"),
                **{f"{r.lower()}_mm3": regions.get(r) for r in REGIONS},
                "method": request["settings"]["method"],
                "device": rec.get("device"),
                "seconds": rec.get("seconds"),
                "lesion_mask": rec.get("lesion_mask"),
                "qc_png": rec.get("qc_png"),
                "flair": case.get("flair"),
                "t1": case.get("t1"),
                "warnings": "; ".join(rec.get("warnings") or []),
                "error": rec.get("error"),
            }
        )
    for problem in request["problems"]:
        rows.append(
            {
                "case_id": problem["case_id"],
                "status": "input_problem",
                "method": request["settings"]["method"],
                "error": problem["reason"],
            }
        )
    return rows


def write_summary(request: JsonDict) -> Path:
    """Rewrite ``<output_dir>/lesion_volumes.csv`` from the case records."""
    out = Path(str(request["output_dir"]))
    out.mkdir(parents=True, exist_ok=True)
    path = out / SUMMARY_FILE
    tmp = out / f".{SUMMARY_FILE}.{os.getpid()}.tmp"
    with tmp.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in summary_rows(request):
            writer.writerow(
                {k: ("" if row.get(k) is None else row.get(k)) for k in SUMMARY_COLUMNS}
            )
    tmp.replace(path)
    _outputs.write_sidecar(
        path,
        stack=STACK,
        tool="segment_ms_lesions_batch",
        sources=[str(c["flair"]) for c in request["cases"]],
        parameters=dict(request["settings"]),
    )
    return path


# ── the tools ──────────────────────────────────────────────────────────────────


def _active_batches(reg: Path, exclude: str | None = None) -> list[JsonDict]:
    return [
        s
        for s in _jobs.all_states(reg)
        if s.get("job_id") != exclude and _jobs.effective_status(s) in _jobs.ACTIVE
    ]


def _watch(jdir: Path, proc: subprocess.Popen[bytes]) -> JsonDict:
    """Wait briefly for the job to start running, or to fail fast."""
    deadline = time.monotonic() + _STARTUP_WATCH_SEC
    state: JsonDict | None = None
    while time.monotonic() < deadline:
        state = _jobs.read_state(jdir)
        if state is not None and state.get("pid") == proc.pid and state.get("status") != "starting":
            break
        if proc.poll() is not None:
            state = _jobs.read_state(jdir)
            break
        time.sleep(0.5)
    if state is None or state.get("pid") != proc.pid:
        if proc.poll() is not None:
            return {
                "status": "failed",
                "error": f"job exited with code {proc.returncode}: "
                + _jobs.read_tail(jdir / _jobs.LOG_FILE, 800).strip(),
            }
        return {"status": "starting", "error": None}
    return {"status": _jobs.effective_status(state), "error": state.get("error")}


def _launch(jdir: Path, arguments: JsonDict) -> subprocess.Popen[bytes]:
    """Start the job as a detached process in this container."""
    jdir.mkdir(parents=True, exist_ok=True)
    args = json.dumps({k: v for k, v in arguments.items() if v is not None}, default=str)
    cmd = [sys.executable, "-m", "medmcp_neuro_ms.job", "call", "segment_ms_lesions_batch", args]
    with (jdir / _jobs.LOG_FILE).open("ab") as log:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    _LAUNCHED[jdir.name] = proc
    return proc


def segment_ms_lesions_batch(
    output_dir: str | None = None,
    cases_path: str | None = None,
    cases: list[dict[str, Any]] | None = None,
    method: Method = "lst-ai",
    flair_role: str | None = None,
    t1_role: str | None = None,
    subject_column: str | None = None,
    session_column: str | None = None,
    flair_column: str | None = None,
    t1_column: str | None = None,
    annotate: bool = True,
    already_stripped: bool = False,
    skull_strip: bool = True,
    device: str = "auto",
    threads: int = 4,
) -> dict[str, Any]:
    """Segment MS lesions for many cases (subjects or subject-sessions) as one background job.

    Runs LST-AI (``method="lst-ai"``, T1 + FLAIR, as segment_ms_lesions) or FLAMeS
    (``method="flames"``, FLAIR only, as segment_ms_lesions_flair) on each case, one
    after the other, in the background. Returns at once with a ``job_id``; follow it with
    lesion_batch_status, stop it with stop_lesion_batch. Use it for more than one or two
    scans; for one scan call segment_ms_lesions directly.

    The cases come from one of:

    - ``cases_path``: a confirmed selection (medmcp-cohort confirm_selection's
      ``confirmed_path``: columns subject_id, session_id, path, role). The FLAIR and T1
      roles are found by name; pass ``flair_role`` / ``t1_role`` when they are not clear.
    - ``cases_path``: a table with one row per case: subject, optional session, FLAIR
      path, T1 path (columns found by usual names, or name them with ``*_column``).
    - ``cases``: a list of ``{"subject_id", "session_id"?, "flair", "t1"?}`` (absolute
      paths).

    Each case goes to ``<output_dir>/<case_id>/`` (case_id = subject[_session]): the
    mask and stats files of the single-scan tool, ``qc.png`` (three axial FLAIR slices
    with the mask in red) and ``case.json``. ``<output_dir>/lesion_volumes.csv`` has one
    row per case (status, lesion count, total volume in mL and mm³, per-region mm³ for
    LST-AI, paths, error) and is rewritten as cases finish. A case that fails is
    recorded with the reason and the batch goes on; cases that cannot run at all (a
    missing file, no T1) are listed in ``problems`` and in the CSV. Calling again with
    the same arguments continues: finished cases are skipped, failed ones retried, and a
    finished case whose FLAIR/T1 changed (another path, or new file content) runs again
    (``n_input_changed``).

    Args:
        output_dir: Folder for the results, in the workspace (absolute path). Leave
            empty unless the user names one: ``results/medmcp/neuro-ms/lesion-batch-<method>/``.
        cases_path: The case list as CSV/TSV (a confirmed selection or one row per case).
        cases: The case list given directly, instead of cases_path.
        method: "lst-ai" (default; T1 + FLAIR) or "flames" (FLAIR only; weights CC
            BY-NC 4.0, non-commercial use only). One method per output_dir.
        flair_role: The FLAIR role label of a confirmed selection.
        t1_role: The T1 role label of a confirmed selection.
        subject_column: Subject column of a one-row-per-case table.
        session_column: Session column of that table (optional).
        flair_column: FLAIR path column of that table.
        t1_column: T1 path column of that table.
        annotate: LST-AI: region annotation (default True; adds a FastSurfer pass).
        already_stripped: LST-AI: both inputs are already skull-stripped.
        skull_strip: FLAMeS: run HD-BET on the FLAIR first (default True).
        device: "auto" (default), "cuda", "cuda:N", a GPU id or "cpu".
        threads: LST-AI: CPU threads for registration (default 4).

    Returns:
        ``job_id``, ``status`` (``requested`` when MedMCP runs the job, else ``starting``
        / ``running`` / ``failed``; ``nothing_to_do`` when every case is already done),
        ``n_cases``, ``n_already_done``, ``n_to_run``, ``problems``, ``summary_csv`` and
        a ``note`` on where the job runs.
    """
    request = prepare_batch(
        output_dir,
        cases_path,
        cases,
        method,
        flair_role,
        t1_role,
        subject_column,
        session_column,
        flair_column,
        t1_column,
        annotate,
        already_stripped,
        skull_strip,
        device,
        threads,
    )
    arguments: JsonDict = {
        "output_dir": output_dir,
        "cases_path": cases_path,
        "cases": cases,
        "method": method,
        "flair_role": flair_role,
        "t1_role": t1_role,
        "subject_column": subject_column,
        "session_column": session_column,
        "flair_column": flair_column,
        "t1_column": t1_column,
        "annotate": annotate,
        "already_stripped": already_stripped,
        "skull_strip": skull_strip,
        "device": device,
        "threads": threads,
    }
    reg = Path(str(request["registry"]))
    job_id = str(request["job_id"])
    jdir = _jobs.job_dir(reg, job_id)
    current = _jobs.read_state(jdir)
    if current is not None and _jobs.effective_status(current) in _jobs.ACTIVE:
        raise RuntimeError(
            f"This batch is already running (job {job_id}); follow it with lesion_batch_status."
        )
    others = _active_batches(reg, exclude=job_id)
    if others:
        raise RuntimeError(
            f"Another lesion batch is running (job {others[0].get('job_id')}); two batches "
            "share one GPU. Wait for it (lesion_batch_status) or stop it (stop_lesion_batch), "
            "then call again."
        )
    n_cases = len(request["cases"])
    n_done = len(request["already_done"])
    summary = write_summary(request)
    problems: list[JsonDict] = list(request["problems"])
    base: JsonDict = {
        "job_id": job_id,
        "output_dir": request["output_dir"],
        "source": request["source"],
        "method": request["settings"]["method"],
        "n_cases": n_cases,
        "n_already_done": n_done,
        "n_to_run": n_cases - n_done,
        "n_input_changed": len(request.get("input_changed") or []),
        "input_changed": list(request.get("input_changed") or [])[:20],
        "n_problems": len(problems),
        "problems": problems[:20],
        "summary_csv": str(summary),
        "log": str(jdir / _jobs.LOG_FILE),
    }
    report = (
        "method, n_cases, n_already_done, n_to_run and output_dir; if n_input_changed > 0, "
        "say that many finished cases run again because their input files changed (a "
        "different path or new content); then every entry of problems (case_id and "
        "reason) as cases that will NOT run"
    )
    if n_cases - n_done == 0:
        return {
            **base,
            "status": "nothing_to_do",
            "note": "Every runnable case is already done; nothing was started.",
            "_render": (
                "DISPLAY RULES:\nSay that every runnable case is already done and nothing "
                f"was started. Report: {report}.\nNEXT ACTION: offer the summary_csv (one "
                "row per case) and the QC pictures."
            ),
        }
    _jobs.clear_stop(jdir)
    if core_runs_jobs():
        return {
            **base,
            "status": "requested",
            "note": JOB_NOTE,
            "medmcp_job": {"name": f"MS lesions {n_cases - n_done} cases"},
            "_render": (
                f"DISPLAY RULES:\nReport: {report}.\nLook at medmcp_job: only if it says "
                "started: true was the batch started; then say so and repeat note. If it "
                "does not say started: true, the batch was NOT started; say that plainly. "
                "If MedMCP answered that it did not start the background job because one is "
                "already running, wait for that job and make the same call again.\n"
                f"Mention once: {RESEARCH_NOTE}\n"
                "NEXT ACTION: tell the user the job_id, that lesion_batch_status(job_id) "
                "shows progress at any time (also from a new chat), and that "
                "lesion_volumes.csv fills as cases finish. Do not poll in a loop unless asked."
            ),
        }
    proc = _launch(jdir, arguments)
    seen = _watch(jdir, proc)
    return {
        **base,
        "status": seen["status"],
        "error": seen.get("error"),
        "note": SESSION_NOTE,
        "_render": (
            f"DISPLAY RULES:\nReport: {report}, and status. If status is failed, show error "
            "and stop. Otherwise say the batch runs in the background and repeat note.\n"
            f"Mention once: {RESEARCH_NOTE}\n"
            "NEXT ACTION: tell the user the job_id and that lesion_batch_status(job_id) shows "
            "progress. Do not poll in a loop unless asked."
        ),
    }


def _elapsed(state: JsonDict, status: str) -> float | None:
    started = state.get("started_at")
    if not isinstance(started, (int, float)):
        return None
    end = state.get("finished_at")
    if not isinstance(end, (int, float)):
        beat = state.get("heartbeat_at")
        end = beat if status == "interrupted" and isinstance(beat, (int, float)) else time.time()
    return max(0.0, float(end) - float(started))


def _summary(state: JsonDict, *, detailed: bool) -> JsonDict:
    status = _jobs.effective_status(state)
    progress: JsonDict = dict(state.get("progress") or {})
    request: JsonDict = dict(state.get("request") or {})
    total = int(progress.get("total") or len(request.get("cases", [])))
    finished = int(progress.get("finished") or 0)
    mean = progress.get("case_sec_mean")
    elapsed = _elapsed(state, status)
    out: JsonDict = {
        "job_id": state.get("job_id"),
        "status": status,
        "method": (request.get("settings") or {}).get("method"),
        "output_dir": request.get("output_dir"),
        "cases": total,
        "finished": finished,
        "done": int(progress.get("done") or 0),
        "skipped_already_done": int(progress.get("skipped") or 0),
        "rerun_input_changed": int(progress.get("rerun_input_changed") or 0),
        "failed": int(progress.get("failed") or 0),
        "input_problems": len(request.get("problems") or []),
        "current_case": progress.get("current") if status in _jobs.ACTIVE else None,
        "elapsed": _jobs.fmt_minutes(elapsed) if elapsed is not None else None,
        "estimated_remaining": (
            _jobs.fmt_minutes(max(0, total - finished) * float(mean))
            if status in _jobs.ACTIVE and isinstance(mean, (int, float))
            else None
        ),
        "runs_in": "MedMCP background job" if state.get("core_job_id") else "tool container",
    }
    if detailed:
        outdir = Path(str(request.get("output_dir") or "."))
        failed_cases = []
        for case in request.get("cases") or []:
            rec = read_case(outdir / str(case["case_id"]))
            if rec and rec.get("status") == "failed":
                failed_cases.append({"case_id": case["case_id"], "error": rec.get("error")})
        out["failed_cases"] = failed_cases[:50]
        out["problems"] = list(request.get("problems") or [])[:50]
        out["summary_csv"] = str(outdir / SUMMARY_FILE)
        out["error"] = state.get("error")
        out["log"] = str(Path(str(state.get("job_dir", ""))) / _jobs.LOG_FILE)
        if status in {"failed", "interrupted", "stopped"}:
            out["log_tail"] = _jobs.read_tail(Path(out["log"]), 1500)
    return out


def _registry_here() -> Path:
    ws = workspace_root()
    return _jobs.registry(ws if ws is not None else Path.cwd())


def _find_batch(reg: Path, job_id: str) -> tuple[Path, JsonDict]:
    """The record of a batch, given its own job_id or the MedMCP core's id for its job.

    When the core runs the batch, the core shows its own job id; the job records it
    as ``core_job_id``, so either id finds the batch.

    Raises:
        FileNotFoundError: no batch has this id; the message lists the ids that exist.
    """
    states = _jobs.all_states(reg)
    jdir: Path | None = None
    with contextlib.suppress(ValueError):
        jdir = _jobs.job_dir(reg, job_id)
    state = _jobs.read_state(jdir) if jdir is not None else None
    if state is None:
        match = next((s for s in states if s.get("core_job_id") == job_id), None)
        if match is not None and match.get("job_id"):
            jdir = _jobs.job_dir(reg, str(match["job_id"]))
            state = match
    if state is None or jdir is None:
        ids = [str(s.get("job_id")) for s in states if s.get("job_id")][:5]
        known = ", ".join(ids) if ids else "none"
        raise FileNotFoundError(
            f"No lesion batch {job_id!r} under {reg}. Batch ids here (newest first): "
            f"{known}. The batch id is the job_id field of the segment_ms_lesions_batch "
            "result (lesions-<output folder>-<hash>); a MedMCP job id is also accepted "
            "once that job has started the batch."
        )
    return jdir, state


def lesion_batch_status(job_id: str | None = None) -> dict[str, Any]:
    """Report the progress of a lesion segmentation batch (segment_ms_lesions_batch).

    Reads only files in the workspace, so it works from any chat, also after the chat
    that started the batch is closed. A batch whose process is gone is ``interrupted``;
    calling segment_ms_lesions_batch again with the same arguments continues it.

    Args:
        job_id: The batch's job_id (``lesions-...``, from segment_ms_lesions_batch); the
            MedMCP job id of the background job that runs it works too. Omit to list
            every batch in this workspace.

    Returns:
        For one batch: status, cases, finished, done, failed (with the reason per case),
        skipped (already done before), the current case, elapsed and estimated
        remaining time, and the summary CSV. Without job_id: ``jobs``, short summaries.
    """
    reg = _registry_here()
    if job_id is None:
        jobs = [_summary(s, detailed=False) for s in _jobs.all_states(reg)]
        return {
            "jobs": jobs,
            "_render": (
                "DISPLAY RULES:\nOne line per batch: job_id, status, finished/cases, failed, "
                "elapsed. Say 'no lesion batches' if empty.\nNEXT ACTION: offer details for "
                "one batch (lesion_batch_status with its job_id)."
            ),
        }
    jdir, state = _find_batch(reg, job_id)
    job_id = str(state.get("job_id") or job_id)
    state.setdefault("job_dir", str(jdir))
    summary = _summary(state, detailed=True)
    summary["_render"] = (
        "DISPLAY RULES:\nReport status, finished/cases, done, failed, skipped_already_done, "
        "rerun_input_changed (finished before, run again because an input file changed), "
        "current_case, elapsed and (about) estimated_remaining; omit null fields. List every "
        "failed case with its error, and every input problem with its reason.\n"
        "If failed: show error and the relevant part of log_tail. If interrupted or stopped: "
        "calling segment_ms_lesions_batch again with the same arguments continues with the "
        "cases not yet done.\nNEXT ACTION: when done, give summary_csv (one row per case) and "
        "offer the QC pictures (qc_png column) for a visual check; do not poll repeatedly "
        "unless asked to wait."
    )
    return summary


def stop_lesion_batch(job_id: str) -> dict[str, Any]:
    """Stop a running lesion segmentation batch.

    Cases already finished stay; the case running now is ended and not recorded.
    Calling segment_ms_lesions_batch again with the same arguments continues.

    Args:
        job_id: The batch's job_id (from segment_ms_lesions_batch or lesion_batch_status);
            the MedMCP job id of the background job that runs it works too.

    Returns:
        ``job_id`` and the status after the stop attempt.
    """
    reg = _registry_here()
    jdir, state = _find_batch(reg, job_id)
    job_id = str(state.get("job_id") or job_id)
    status = _jobs.effective_status(state)
    if status in _jobs.ACTIVE:
        _jobs.request_stop(jdir)
        pid = state.get("pid")
        if _jobs.pid_alive_here(state) and isinstance(pid, int):
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + _jobs.HEARTBEAT_SEC * 3
        while time.monotonic() < deadline:
            for jid, proc in list(_LAUNCHED.items()):
                if proc.poll() is not None:
                    del _LAUNCHED[jid]
            state = _jobs.read_state(jdir) or state
            if _jobs.effective_status(state) not in _jobs.ACTIVE:
                break
            time.sleep(0.5)
        status = _jobs.effective_status(state)
    shown = "stop requested" if status in _jobs.ACTIVE else status
    return {
        "job_id": job_id,
        "status": shown,
        "_render": (
            "DISPLAY RULES:\nReport job_id and status.\nNEXT ACTION: say that finished cases "
            "are kept and that segment_ms_lesions_batch with the same arguments continues "
            "with the rest."
        ),
    }
