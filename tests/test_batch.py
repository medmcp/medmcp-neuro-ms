"""segment_ms_lesions_batch: case lists, checks, the job, resume.

The job runs for real (``medmcp-neuro-ms-job`` as a subprocess) against a fake ``lst``
(``$LST_AI_BIN``) that writes LST-AI's output files, and fails for a FLAIR whose name
says "broken". The QC picture needs /opt/lst-venv, which is not here, so it is skipped
with a warning.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from medmcp_neuro_ms.tools import _jobs
from medmcp_neuro_ms.tools._batch import find_cases
from medmcp_neuro_ms.tools.batch import (
    lesion_batch_status,
    prepare_batch,
    segment_ms_lesions_batch,
    stop_lesion_batch,
    write_summary,
)

FAKE_LST = """#!{python}
import sys
from pathlib import Path
args = sys.argv[1:]
flair = args[args.index("--flair") + 1]
if "slow" in Path(flair).name:
    import time
    time.sleep(60)
if "broken" in Path(flair).name:
    sys.stderr.write("RuntimeError: cannot read the FLAIR\\n")
    sys.exit(1)
out = Path(args[args.index("--output") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "space-flair_seg-lst.nii.gz").write_bytes(b"seg")
(out / "lesion_stats.csv").write_text("Num_Lesions,Num_Vox,Lesion_Volume\\n4,1000,1234.5\\n")
if "--segment_only" not in args:
    (out / "space-flair_desc-annotated_seg-lst.nii.gz").write_bytes(b"ann")
    (out / "annotated_lesion_stats.csv").write_text(
        "Region,Num_Lesions,Num_Vox,Lesion_Volume\\n"
        "Periventricular,2,600,700.0\\nJuxtacortical,1,200,300.0\\n"
        "Subcortical,1,200,234.5\\nInfratentorial,0,0,0.0\\n"
    )
"""


@pytest.fixture
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace with a fake lst and five subjects (one with a broken FLAIR)."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    lst = tmp_path / "bin" / "lst"
    lst.parent.mkdir()
    lst.write_text(FAKE_LST.format(python=sys.executable))
    lst.chmod(0o755)
    monkeypatch.setenv("LST_AI_BIN", str(lst))
    monkeypatch.setenv("LST_AI_VENV", str(tmp_path / "no-venv"))
    for i in range(1, 6):
        d = tmp_path / "data" / f"sub-{i:02d}"
        d.mkdir(parents=True)
        (d / "T1w.nii.gz").write_bytes(b"t1")
        name = "FLAIR_broken.nii.gz" if i == 3 else "FLAIR.nii.gz"
        (d / name).write_bytes(b"flair")
    return tmp_path


def _table(ws: Path, rows: list[tuple[str, str, str]]) -> Path:
    path = ws / "cases.csv"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["participant_id", "FLAIR", "T1"])
        w.writerows(rows)
    return path


def _five(ws: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for i in range(1, 6):
        d = ws / "data" / f"sub-{i:02d}"
        flair = next(d.glob("FLAIR*.nii.gz"))
        rows.append((f"sub-{i:02d}", str(flair), str(d / "T1w.nii.gz")))
    return rows


def _run_job(ws: Path, arguments: dict[str, Any]) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    return subprocess.run(
        [
            sys.executable,
            *("-m", "medmcp_neuro_ms.job", "call", "segment_ms_lesions_batch"),
            json.dumps(arguments),
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )


def _summary(ws: Path, name: str = "out") -> dict[str, dict[str, str]]:
    with (ws / name / "lesion_volumes.csv").open() as fh:
        return {r["case_id"]: r for r in csv.DictReader(fh)}


class TestCases:
    """Where the cases come from."""

    def test_confirmed_selection(self, ws: Path) -> None:
        """Rows pair up by role; relative paths are against the dataset folder."""
        dataset = ws / "data"
        (dataset / ".medmcp").mkdir()
        manifest = dataset / ".medmcp" / "ms_confirmed.csv"
        manifest.write_text(
            "collection,subject_id,session_id,path,role,decided_by\n"
            ",sub-01,ses-1,sub-01/FLAIR.nii.gz,FLAIR,only candidate\n"
            ",sub-01,ses-1,sub-01/T1w.nii.gz,T1w,only candidate\n"
            ",sub-02,ses-1,sub-02/FLAIR.nii.gz,FLAIR,only candidate\n"
        )
        found = find_cases(cases_path=manifest, cases=None, need_t1=True)
        assert [c.case_id for c in found.cases] == ["sub-01_ses-1"]
        assert found.cases[0].t1 == str(dataset / "sub-01" / "T1w.nii.gz")
        assert found.problems == [{"case_id": "sub-02_ses-1", "reason": "no T1w series"}]
        flames = find_cases(cases_path=manifest, cases=None, need_t1=False)
        assert len(flames.cases) == 2 and flames.cases[1].t1 == ""

    def test_unclear_roles_are_asked_for(self, ws: Path) -> None:
        """Two T1-like roles: name the one to use."""
        manifest = ws / "sel.csv"
        manifest.write_text(
            "subject_id,path,role\ns,a.nii.gz,FLAIR\ns,b.nii.gz,T1 MPRAGE\ns,c.nii.gz,T1 SE\n"
        )
        with pytest.raises(ValueError, match="t1_role"):
            find_cases(cases_path=manifest, cases=None, need_t1=True)
        found = find_cases(cases_path=manifest, cases=None, need_t1=True, t1_role="T1 SE")
        assert found.cases[0].t1.endswith("c.nii.gz")

    def test_table_columns_by_usual_names(self, ws: Path) -> None:
        """participant_id / FLAIR / T1 are found without naming them."""
        found = find_cases(cases_path=_table(ws, _five(ws)), cases=None, need_t1=True)
        assert [c.case_id for c in found.cases][:2] == ["sub-01", "sub-02"]

    def test_same_case_twice_is_an_error(self, ws: Path) -> None:
        """Two rows for one subject without sessions."""
        rows = _five(ws)
        with pytest.raises(ValueError, match="more than once"):
            find_cases(cases_path=_table(ws, [rows[0], rows[0]]), cases=None, need_t1=True)

    def test_list_without_t1_for_lst(self, ws: Path) -> None:
        """No T1: a problem for LST-AI, fine for FLAMeS."""
        items = [{"subject_id": "a", "flair": str(ws / "data/sub-01/FLAIR.nii.gz")}]
        assert find_cases(cases_path=None, cases=items, need_t1=True).problems
        assert find_cases(cases_path=None, cases=items, need_t1=False).cases


class TestPrepare:
    """Checks before anything starts."""

    def test_output_outside_the_workspace(self, ws: Path) -> None:
        """Refused."""
        with pytest.raises(ValueError, match="outside the workspace"):
            prepare_batch(str(ws.parent / "x"), cases_path=str(_table(ws, _five(ws))))

    def test_missing_file_is_a_problem_not_an_error(self, ws: Path) -> None:
        """The other cases still run."""
        rows = _five(ws)
        rows[1] = (rows[1][0], str(ws / "nope.nii.gz"), rows[1][2])
        req = prepare_batch(str(ws / "out"), cases_path=str(_table(ws, rows)))
        assert len(req["cases"]) == 4
        assert req["problems"][0]["case_id"] == "sub-02"
        assert "not found" in req["problems"][0]["reason"]

    def test_default_output_follows_the_file_convention(self, ws: Path) -> None:
        """No output_dir: results/medmcp/neuro-ms/lesion-batch-<method>/."""
        req = prepare_batch(cases_path=str(_table(ws, _five(ws))), method="flames")
        assert req["output_dir"] == str(ws / "results/medmcp/neuro-ms/lesion-batch-flames")


class TestJob:
    """The job itself, a broken case, and a resume."""

    def test_batch_broken_case_and_resume(self, ws: Path) -> None:
        """Four done, one failed with the reason; a second run skips the four."""
        args: dict[str, Any] = {
            "output_dir": str(ws / "out"),
            "cases_path": str(_table(ws, _five(ws))),
        }
        args["device"] = "cpu"
        first = _run_job(ws, args)
        assert first.returncode == 0, first.stderr
        rows = _summary(ws)
        assert [rows[f"sub-0{i}"]["status"] for i in range(1, 6)] == [
            "done",
            "done",
            "failed",
            "done",
            "done",
        ]
        assert rows["sub-01"]["total_lesion_volume_ml"] == "1.2345"
        assert rows["sub-01"]["periventricular_mm3"] == "700.0"
        assert "LST-AI failed" in rows["sub-03"]["error"]
        assert "QC picture not drawn" in rows["sub-01"]["warnings"]
        assert (ws / "out" / "sub-01" / "FLAIR_label-lesion_desc-lstai_mask.nii.gz").is_file()
        job_id = _jobs.job_id_for(ws / "out")
        status = lesion_batch_status(job_id)
        assert status["status"] == "done" and status["done"] == 4 and status["failed"] == 1
        assert status["failed_cases"][0]["case_id"] == "sub-03"

        second = _run_job(ws, args)
        assert second.returncode == 0, second.stderr
        state = _jobs.read_state(_jobs.job_dir(ws / ".medmcp-workspace/neuro-ms/jobs", job_id))
        assert state is not None
        assert state["progress"]["skipped"] == 4 and state["progress"]["failed"] == 1

    def test_tool_says_nothing_to_do(self, ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Every case done: nothing starts."""
        rows = [r for r in _five(ws) if "broken" not in Path(r[1]).name]
        args: dict[str, Any] = {"output_dir": str(ws / "out"), "cases_path": str(_table(ws, rows))}
        assert _run_job(ws, {**args, "device": "cpu"}).returncode == 0
        result = segment_ms_lesions_batch(**args, device="cpu")
        assert result["status"] == "nothing_to_do" and result["n_already_done"] == 4

    def test_core_job_request(self, ws: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """With MEDMCP_JOBS=1 the tool starts nothing and asks the core."""
        monkeypatch.setenv("MEDMCP_JOBS", "1")
        args: dict[str, Any] = {
            "output_dir": str(ws / "out"),
            "cases_path": str(_table(ws, _five(ws))),
        }
        result = segment_ms_lesions_batch(**args, device="cpu")
        assert result["status"] == "requested" and result["n_to_run"] == 5
        assert result["medmcp_job"]["name"] == "MS lesions 5 cases"
        assert not (ws / "out" / "sub-01").exists()

    def test_other_settings_in_the_output_are_refused(self, ws: Path) -> None:
        """One method per output folder."""
        rows = [r for r in _five(ws) if "broken" not in Path(r[1]).name][:1]
        args: dict[str, Any] = {"output_dir": str(ws / "out"), "cases_path": str(_table(ws, rows))}
        assert _run_job(ws, {**args, "device": "cpu"}).returncode == 0
        with pytest.raises(ValueError, match="other settings"):
            prepare_batch(**args, annotate=False)

    def test_stop_ends_the_running_case(self, ws: Path) -> None:
        """stop_lesion_batch: the job ends as stopped; the slow case is not recorded."""
        slow = ws / "data" / "sub-01" / "FLAIR_slow.nii.gz"
        slow.write_bytes(b"flair")
        rows = [("sub-01", str(slow), str(ws / "data/sub-01/T1w.nii.gz"))]
        args: dict[str, Any] = {"output_dir": str(ws / "out"), "cases_path": str(_table(ws, rows))}
        result = segment_ms_lesions_batch(**args, device="cpu")
        assert result["status"] == "running", result
        job_id = str(result["job_id"])
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if lesion_batch_status(job_id)["current_case"] == "sub-01":
                break
            time.sleep(0.2)
        stopped = stop_lesion_batch(job_id)
        assert stopped["status"] == "stopped"
        assert lesion_batch_status(job_id)["status"] == "stopped"
        rec = ws / "out" / "sub-01" / "case.json"
        assert not rec.exists()


class TestCoreJobId:
    """The MedMCP core shows its own job id; it finds the batch too."""

    def test_status_and_stop_by_core_job_id(
        self, ws: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A job started with MEDMCP_JOB_ID records it; both tools accept that id."""
        rows = [r for r in _five(ws) if "broken" not in Path(r[1]).name][:1]
        args: dict[str, Any] = {"output_dir": str(ws / "out"), "cases_path": str(_table(ws, rows))}
        monkeypatch.setenv("MEDMCP_JOB_ID", "04e6f67b3d9f")
        assert _run_job(ws, {**args, "device": "cpu"}).returncode == 0
        batch_id = _jobs.job_id_for(ws / "out")
        status = lesion_batch_status("04e6f67b3d9f")
        assert status["job_id"] == batch_id and status["status"] == "done"
        stopped = stop_lesion_batch("04e6f67b3d9f")
        assert stopped["job_id"] == batch_id and stopped["status"] == "done"

    def test_unknown_id_lists_the_batch_ids(self, ws: Path) -> None:
        """No match: the error names the batch ids, newest first, at most five."""
        reg = ws / ".medmcp-workspace/neuro-ms/jobs"
        for i in range(7):
            _jobs.write_json(
                reg / f"lesions-o{i}-0000000{i}" / _jobs.STATE_FILE,
                {"job_id": f"lesions-o{i}-0000000{i}", "status": "done", "started_at": i},
            )
        for tool in (lesion_batch_status, stop_lesion_batch):
            with pytest.raises(FileNotFoundError) as err:
                tool("04e6f67b3d9f")
            msg = str(err.value)
            assert "lesions-o6-00000006, lesions-o5-00000005" in msg
            assert "lesions-o2-00000002" in msg and "lesions-o1-00000001" not in msg
            assert "job_id field" in msg

    def test_unknown_id_without_batches(self, ws: Path) -> None:
        """No batches at all: says so."""
        with pytest.raises(FileNotFoundError, match="newest first\\): none"):
            lesion_batch_status("04e6f67b3d9f")


class TestInputChanged:
    """A finished case is reused only while its input files are the recorded ones."""

    @staticmethod
    def _first(ws: Path) -> dict[str, Any]:
        rows = _five(ws)[:2]
        args: dict[str, Any] = {"output_dir": str(ws / "out"), "cases_path": str(_table(ws, rows))}
        assert _run_job(ws, {**args, "device": "cpu"}).returncode == 0
        return args

    @staticmethod
    def _progress(ws: Path) -> dict[str, Any]:
        job_id = _jobs.job_id_for(ws / "out")
        state = _jobs.read_state(_jobs.job_dir(ws / ".medmcp-workspace/neuro-ms/jobs", job_id))
        assert state is not None
        return dict(state["progress"])

    def test_unchanged_inputs_are_skipped(self, ws: Path) -> None:
        """Same paths, same files: nothing to do."""
        args = self._first(ws)
        rec = json.loads((ws / "out" / "sub-01" / "case.json").read_text())
        assert rec["inputs"]["flair"]["sha256"] and rec["inputs"]["t1"]["size"] == 2
        result = segment_ms_lesions_batch(**args, device="cpu")
        assert result["status"] == "nothing_to_do" and result["n_input_changed"] == 0

    def test_same_case_id_other_path_runs_again(self, ws: Path) -> None:
        """The table now points sub-01 at another FLAIR."""
        args = self._first(ws)
        other = ws / "data" / "elsewhere" / "FLAIR.nii.gz"
        other.parent.mkdir()
        other.write_bytes(b"flair")
        rows = _five(ws)[:2]
        rows[0] = (rows[0][0], str(other), rows[0][2])
        _table(ws, rows)
        request = prepare_batch(**args)
        assert request["already_done"] == ["sub-02"] and request["input_changed"] == ["sub-01"]
        write_summary(request)
        assert _summary(ws)["sub-01"]["status"] != "done"  # the old result is not shown
        assert _run_job(ws, {**args, "device": "cpu"}).returncode == 0
        progress = self._progress(ws)
        assert progress["rerun_input_changed"] == 1 and progress["skipped"] == 1
        rec = json.loads((ws / "out" / "sub-01" / "case.json").read_text())
        assert rec["status"] == "done" and rec["inputs"]["flair"]["path"] == str(other.resolve())
        status = lesion_batch_status(_jobs.job_id_for(ws / "out"))
        assert status["rerun_input_changed"] == 1

    def test_same_path_new_content_runs_again(
        self, ws: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The FLAIR file is rewritten in place (new bytes, touched)."""
        args = self._first(ws)
        flair = ws / "data" / "sub-02" / "FLAIR.nii.gz"
        flair.write_bytes(b"flair, new acquisition")
        os.utime(flair, ns=(flair.stat().st_atime_ns, flair.stat().st_mtime_ns + 10**9))
        monkeypatch.setenv("MEDMCP_JOBS", "1")  # ask the core; start nothing here
        result = segment_ms_lesions_batch(**args, device="cpu")
        assert result["status"] == "requested" and result["n_to_run"] == 1
        assert result["n_input_changed"] == 1 and result["input_changed"] == ["sub-02"]

    def test_same_size_and_mtime_other_bytes_runs_again(self, ws: Path) -> None:
        """Size and mtime kept, content changed: the SHA-256 tells."""
        args = self._first(ws)
        t1 = ws / "data" / "sub-01" / "T1w.nii.gz"
        st = t1.stat()
        t1.write_bytes(b"T1")
        os.utime(t1, ns=(st.st_atime_ns, st.st_mtime_ns))
        request = prepare_batch(**args)
        assert request["input_changed"] == ["sub-01"]
