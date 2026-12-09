"""ms_disability_events: baseline visit, visit pattern, milestone; hand-checked synthetic data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

from medmcp_neuro_ms.tools._disability import disability_events
from medmcp_neuro_ms.tools._tables import parse_dates, read_table
from medmcp_neuro_ms.tools.disability import ms_disability_events

VISITS = pd.DataFrame(
    [
        # s1: baseline EDSS 3.0 (9 days after the scan), reaches 6.0 on 2017-02-01.
        ("s1", "2015-01-10", 3.0),
        ("s1", "2016-01-05", 4.0),
        ("s1", "2017-02-01", 6.0),
        ("s1", "2018-01-01", 6.5),
        # s2: never reaches 6.0, a gap over two years, one visit without EDSS.
        ("s2", "2015-03-01", 2.0),
        ("s2", "2018-06-01", 3.0),
        ("s2", "2019-01-01", None),
        ("s2", "2019-06-01", 3.5),
        # s3: already at 6.5 at baseline.
        ("s3", "2015-01-01", 6.5),
        ("s3", "2016-01-01", 7.0),
        # s4: no visit within 90 days of the scan.
        ("s4", "2014-01-01", 1.0),
        # s5: an impossible EDSS only.
        ("s5", "2015-01-01", 11.0),
    ],
    columns=pd.Index(["pid", "visit", "edss"]),
)
BASELINES = pd.DataFrame({"pid": ["s1", "s2", "s3", "s4", "s6"], "scan": ["2015-01-01"] * 5})


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """tmp_path is the workspace."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))


def _by_subject(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return {str(r["subject"]): r for r in frame.to_dict("records")}


class TestEngine:
    """The per-subject row, hand-checked."""

    def test_event_censoring_and_eligibility(self) -> None:
        """Times from the baseline date; censored at the last visit; reasons named."""
        run = disability_events(
            VISITS,
            subject="pid",
            date="visit",
            edss="edss",
            baselines=BASELINES,
            baseline_date="scan",
            milestone=6.0,
            min_followup_visits=2,
            max_gap_days=730,
        )
        rows = _by_subject(run.frame)
        s1 = rows["s1"]
        assert s1["baseline_visit_date"] == "2015-01-10" and s1["baseline_visit_days"] == 9.0
        assert s1["baseline_edss"] == 3.0 and s1["n_followup_visits"] == 3
        # 2015-01-01 → 2017-02-01 = 365 + 397 days; gaps 360, 393, 334 days.
        assert s1["milestone_event"] == 1 and s1["milestone_time_days"] == 762
        assert s1["milestone_edss"] == 6.0
        assert s1["max_gap_days"] == 393 and s1["followup_days"] == 1096
        assert s1["eligible"] == 1 and s1["milestone_eligible"] == 1
        s2 = rows["s2"]
        # Censored at 2019-06-01: 1612 days; 2015-03-01 → 2018-06-01 is the 1188-day gap.
        assert s2["milestone_event"] == 0 and s2["milestone_time_days"] == 1612
        assert s2["max_gap_days"] == 1188 and s2["n_followup_visits"] == 2
        assert s2["excluded_reason"] == "a gap between visits over 730 days"
        s3 = rows["s3"]
        # Above the milestone at baseline: out for the milestone, in for the follow-up.
        assert s3["milestone_at_baseline"] == 1 and s3["milestone_eligible"] == 0
        assert s3["eligible"] == 0  # one follow-up visit, two asked
        assert "EDSS already at or above 6" in s3["milestone_excluded_reason"]
        assert "EDSS" not in s3["excluded_reason"]
        assert rows["s4"]["excluded_reason"] == "no EDSS visit within 90 days of baseline"
        assert rows["s6"]["n_visits"] == 0
        assert run.counts["no_edss"] == 1 and run.counts["edss_out_of_range"] == 1
        assert run.counts["milestone_eligible"] == 1
        assert run.counts["milestone_events_eligible"] == 1

    def test_milestone_only_when_asked(self) -> None:
        """No milestone: no milestone columns, and EDSS at baseline excludes nobody."""
        run = disability_events(VISITS, subject="pid", date="visit", edss="edss")
        assert not [c for c in run.frame.columns if c.startswith("milestone")]
        rows = _by_subject(run.frame)
        assert rows["s3"]["eligible"] == 1 and rows["s3"]["excluded_reason"] == ""

    def test_first_visit_is_the_baseline_without_a_baseline_table(self) -> None:
        """No baselines: each subject's first visit, distance 0."""
        run = disability_events(VISITS, subject="pid", date="visit", edss="edss", milestone=6.0)
        rows = _by_subject(run.frame)
        assert rows["s2"]["baseline_date"] == "2015-03-01" and rows["s2"]["baseline_edss"] == 2.0
        assert rows["s1"]["milestone_time_days"] == 753  # 2015-01-10 → 2017-02-01
        assert any("first visit is the baseline" in n for n in run.notes)

    def test_baseline_visit_before_the_scan(self) -> None:
        """baseline_direction=before: the last visit on or before the scan."""
        visits = pd.DataFrame(
            {
                "pid": ["x"] * 3,
                "visit": ["2019-12-20", "2020-01-05", "2021-01-01"],
                "edss": [2, 3, 6],
            }
        )
        base = pd.DataFrame({"pid": ["x"], "scan": ["2020-01-01"]})
        kw: dict[str, Any] = {"subject": "pid", "date": "visit", "edss": "edss"}
        kw |= {"baselines": base, "baseline_date": "scan"}
        near = _by_subject(disability_events(visits, **kw).frame)["x"]
        assert near["baseline_edss"] == 3 and near["n_followup_visits"] == 1
        before = _by_subject(disability_events(visits, baseline_direction="before", **kw).frame)
        # The 2020-01-05 visit is after the scan, so it is a follow-up visit.
        assert before["x"]["baseline_edss"] == 2 and before["x"]["n_followup_visits"] == 2
        assert before["x"]["baseline_visit_days"] == -12.0
        after = _by_subject(disability_events(visits, baseline_direction="after", **kw).frame)
        assert after["x"]["baseline_edss"] == 3 and after["x"]["baseline_visit_days"] == 4.0

    def test_nearest_tie_goes_to_the_earlier_visit(self) -> None:
        """As far before as after: the earlier visit."""
        visits = pd.DataFrame(
            {"pid": ["x"] * 3, "visit": ["2019-12-27", "2020-01-06", "2021-01-01"]}
            | {"edss": [2, 3, 3]}
        )
        base = pd.DataFrame({"pid": ["x"], "scan": ["2020-01-01"]})
        run = disability_events(
            visits, subject="pid", date="visit", edss="edss", baselines=base, baseline_date="scan"
        )
        assert run.frame["baseline_edss"].tolist() == [2.0]

    def test_unconfirmed_single_visit_counts_as_the_milestone(self) -> None:
        """The milestone is the first visit at or above it, even if a later visit is lower."""
        visits = pd.DataFrame(
            {
                "pid": ["x"] * 3,
                "visit": ["2020-01-01", "2020-07-01", "2021-01-01"],
                "edss": [5, 6, 5],
            }
        )
        run = disability_events(visits, subject="pid", date="visit", edss="edss", milestone=6)
        row = _by_subject(run.frame)
        assert row["x"]["milestone_event"] == 1 and row["x"]["milestone_time_days"] == 182

    def test_same_day_repeats_keep_the_first(self) -> None:
        """Two EDSS on one day: the first row is used and counted."""
        visits = pd.DataFrame(
            {
                "pid": ["x"] * 3,
                "visit": ["2020-01-01", "2020-01-01", "2021-01-01"],
                "edss": [2, 3, 2],
            }
        )
        run = disability_events(visits, subject="pid", date="visit", edss="edss")
        assert run.frame["baseline_edss"].tolist() == [2.0]
        assert run.counts["same_day_repeats"] == 1

    def test_min_followup_days(self) -> None:
        """Follow-up shorter than asked is a reason."""
        visits = pd.DataFrame(
            {"pid": ["x"] * 2, "visit": ["2020-01-01", "2020-05-01"], "edss": [1, 1]}
        )
        run = disability_events(
            visits, subject="pid", date="visit", edss="edss", min_followup_days=182
        )
        assert run.frame["excluded_reason"].tolist() == ["follow-up shorter than 182 days"]

    def test_two_baselines_for_one_subject_is_an_error(self) -> None:
        """One baseline date per subject."""
        base = pd.DataFrame({"pid": ["s1", "s1"], "scan": ["2015-01-01", "2016-01-01"]})
        with pytest.raises(ValueError, match="more than once"):
            disability_events(
                VISITS,
                subject="pid",
                date="visit",
                edss="edss",
                baselines=base,
                baseline_date="scan",
            )

    def test_two_visits_apart_is_a_pairwise_check(self) -> None:
        """Two visits 210 days apart pass, though follow-up from the scan is only 150 days."""
        visits = pd.DataFrame(
            {
                "pid": ["x", "x", "y", "y"],
                "visit": ["2019-11-02", "2020-05-30", "2020-01-01", "2020-06-01"],
            }
            | {"edss": [2, 2, 2, 2]}
        )
        base = pd.DataFrame({"pid": ["x", "y"], "scan": ["2020-01-01", "2020-01-01"]})
        run = disability_events(
            visits,
            subject="pid",
            date="visit",
            edss="edss",
            baselines=base,
            baseline_date="scan",
            min_visits_apart_days=182,
        )
        rows = _by_subject(run.frame)
        assert rows["x"]["visit_span_days"] == 210 and rows["x"]["eligible"] == 1
        assert rows["y"]["visit_span_days"] == 152
        assert rows["y"]["excluded_reason"] == "no two EDSS visits 182 days apart"


class TestTables:
    """European exports: ';', decimal commas, dd.mm.yyyy."""

    def test_semicolons_decimal_commas_dotted_dates(self, tmp_path: Path) -> None:
        """Read as people export them; the dotted dates are day-first."""
        path = tmp_path / "v.csv"
        path.write_text("﻿Patient;Datum;EDSS\nA;09.06.2014;1,5\nA;24.12.2015;2\nB;01.02.2016;n.a.\n")
        frame, record = read_table(path)
        assert list(frame.columns) == ["Patient", "Datum", "EDSS"]
        assert record["rows"] == 3 and "semicolon" in record["read_as"]
        dates = parse_dates(cast("pd.Series", frame["Datum"]), "Datum")
        assert [d.strftime("%Y-%m-%d") for d in dates] == ["2014-06-09", "2015-12-24", "2016-02-01"]
        run = disability_events(frame, subject="Patient", date="Datum", edss="EDSS")
        assert run.frame["baseline_edss"].tolist()[0] == 1.5
        assert run.counts["no_edss"] == 1

    def test_ambiguous_dates_need_a_format(self) -> None:
        """01/02/2020 could be either; the error asks for date_format."""
        with pytest.raises(ValueError, match="date_format"):
            parse_dates(pd.Series(["01/02/2020", "03/04/2020"]), "d")
        got = parse_dates(pd.Series(["01/02/2020"]), "d", "%m/%d/%Y")
        assert got.iloc[0].strftime("%Y-%m-%d") == "2020-01-02"

    def test_numbers_are_not_dates(self) -> None:
        """Days since baseline are refused."""
        with pytest.raises(ValueError, match="numbers, not dates"):
            parse_dates(pd.Series(["0", "365"]), "d")


class TestTool:
    """The tool writes the CSV and its record."""

    def _kw(self, tmp_path: Path) -> dict[str, Any]:
        visits = tmp_path / "visits.csv"
        VISITS.to_csv(visits, index=False)
        base = tmp_path / "scans.csv"
        BASELINES.to_csv(base, index=False)
        return {
            "visits_path": str(visits),
            "output_path": str(tmp_path / "out" / "events.csv"),
            "subject_column": "pid",
            "date_column": "visit",
            "edss_column": "edss",
            "baseline_path": str(base),
            "baseline_date_column": "scan",
            "max_gap_days": 730,
        }

    def test_writes_csv_and_log(self, tmp_path: Path) -> None:
        """Counts in the result, inputs with SHA-256 in the log; no overwrite by default."""
        kw = self._kw(tmp_path)
        result = ms_disability_events(**kw, milestone_edss=6.0)
        assert result["subjects"] == 5 and result["eligible"] == 2
        assert result["milestone_eligible"] == 1 and result["milestone_events"] == 1
        assert result["cda_eligible"] is None
        assert result["tell_the_user"][0] == "5 subject(s); 2 meet the follow-up rules"
        table = pd.read_csv(result["output_path"])
        assert {"milestone_time_days", "milestone_event", "eligible"} <= set(table.columns)
        log = json.loads(Path(result["log_path"]).read_text())
        assert [i["role"] for i in log["inputs"]] == ["visits", "baseline"]
        assert all(len(i["sha256"]) == 64 for i in log["inputs"])
        with pytest.raises(FileExistsError):
            ms_disability_events(**kw)

    def test_output_outside_the_workspace_is_refused(self, tmp_path: Path) -> None:
        """Nothing is written outside the workspace."""
        kw = self._kw(tmp_path)
        kw["output_path"] = str(tmp_path.parent / "elsewhere.csv")
        with pytest.raises(ValueError, match="outside the workspace"):
            ms_disability_events(**kw)
        assert not (tmp_path.parent / "elsewhere.csv").exists()

    def test_default_output_follows_the_file_convention(self, tmp_path: Path) -> None:
        """No output_path: results/medmcp/neuro-ms/, named after the visits table."""
        kw = self._kw(tmp_path)
        del kw["output_path"]
        result = ms_disability_events(**kw)
        out = tmp_path / "results" / "medmcp" / "neuro-ms" / "visits_disability-events.csv"
        assert Path(result["output_path"]) == out and out.is_file()
        sidecar = json.loads(Path(result["log_path"]).read_text())
        assert Path(result["log_path"]) == out.with_suffix(".json")
        assert sidecar["GeneratedBy"][0]["Tool"] == "ms_disability_events"
        assert sidecar["Sources"][0].endswith("visits.csv")

    def test_relative_output_is_refused(self, tmp_path: Path) -> None:
        """Paths are absolute."""
        kw = self._kw(tmp_path)
        kw["output_path"] = "events.csv"
        with pytest.raises(ValueError, match="absolute"):
            ms_disability_events(**kw)

    def test_relapses_need_cda(self, tmp_path: Path) -> None:
        """A relapses table without cda says what it is for."""
        kw = self._kw(tmp_path)
        with pytest.raises(ValueError, match="cda=True"):
            ms_disability_events(**kw, relapses_path=kw["visits_path"])
