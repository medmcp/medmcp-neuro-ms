"""ms_disability_events CDA/PIRA/RAW through R msprog: hand-checked synthetic cases.

The R tests need ``Rscript`` with msprog 1.0.1 (in the image), or
``MEDMCP_RSCRIPT`` naming a command that runs it; otherwise they are skipped.
The image workflow runs the tool in the built image.

Defaults under test: roving baseline (also after a confirmed improvement),
confirmation at least 182 days later with no upper limit, EDSS steps 1.5/1.0/0.5 by baseline 0 /
1.0-5.0 / ≥5.5, and a visit from 30 days before to 90 days after a relapse onset
is relapse-associated (both ends included).
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from medmcp_neuro_ms.tools._disability import disability_events
from medmcp_neuro_ms.tools._msprog import (
    MsprogSettings,
    RscriptMissingError,
    rscript_command,
)
from medmcp_neuro_ms.tools.disability import ms_disability_events

HAVE_R = bool(os.environ.get("MEDMCP_RSCRIPT") or shutil.which("Rscript"))
needs_r = pytest.mark.skipif(not HAVE_R, reason="needs Rscript with msprog (the image has it)")

DAY0 = date(2020, 1, 1)


def _day(n: int) -> str:
    return (DAY0 + timedelta(days=n)).isoformat()


def _visits(subject: str, pattern: Sequence[tuple[int, float | None]]) -> list[dict[str, Any]]:
    return [{"pid": subject, "visit": _day(d), "edss": e} for d, e in pattern]


# The CDW at day 300 (2.0 → 3.0) confirmed at day 600; a relapse onset placed
# around the event (day 300) or the confirmation visit (day 600).
EVENT = [(0, 2.0), (300, 3.0), (600, 3.0)]
RELAPSE_CASES = {
    # subject: (relapse onset day, expected type)
    "r330": (330, "RAW"),  # event 30 days before the onset: inside
    "r331": (331, "PIRA"),  # 31 days before: outside
    "r210": (210, "RAW"),  # event 90 days after the onset: inside
    "r209": (209, "PIRA"),  # 91 days after: outside
    "r510": (510, "undefined"),  # confirmation 90 days after: not PIRA, not RAW
    "r509": (509, "PIRA"),
    "r630": (630, "undefined"),  # confirmation 30 days before the onset
    "r631": (631, "PIRA"),
}


def _case_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for sid in RELAPSE_CASES:
        rows += _visits(sid, EVENT)
    # Roving baseline after a confirmed improvement: 3.0 → 2.0 (confirmed), then
    # 3.0 is a 1.0 increase over the new reference 2.0 (CDA at day 600); with a
    # fixed baseline 3.0 never exceeds 3.0.
    rows += _visits("rove", [(0, 3.0), (200, 2.0), (400, 2.0), (600, 3.0), (800, 3.0)])
    # An increase that is not confirmed (back down), and one at the last visit.
    rows += _visits("unconf", [(0, 2.0), (200, 3.5), (400, 2.0), (600, 2.0)])
    rows += _visits("lastonly", [(0, 2.0), (200, 2.0), (400, 3.0)])
    # A visit without EDSS between event and confirmation is left out.
    rows += _visits("missing", [(0, 2.0), (300, 3.0), (450, None), (600, 3.0)])
    # Thresholds: from 0 a 1.0 step is not enough (needs 1.5); from 5.5 0.5 is.
    rows += _visits("zero", [(0, 0.0), (200, 1.0), (400, 1.0)])
    rows += _visits("zero15", [(0, 0.0), (200, 1.5), (400, 1.5)])
    rows += _visits("high", [(0, 5.5), (200, 6.0), (400, 6.0)])
    # Already at EDSS 6.5 at baseline: still analysed for CDA (no milestone asked).
    rows += _visits("six", [(0, 6.5), (200, 7.0), (400, 7.0)])
    relapses = pd.DataFrame(
        [{"pid": sid, "onset": _day(day)} for sid, (day, _) in RELAPSE_CASES.items()]
    )
    return pd.DataFrame(rows), relapses


def test_settings_map_to_msprog_arguments() -> None:
    """The visit window around an onset becomes msprog's relapse-free intervals."""
    args = MsprogSettings().to_msprog()
    assert args["baseline"] == "roving" and args["sub_threshold_rebl"] == "improvement"
    assert args["conf_days"] == "182" and args["conf_tol_after"] == "Inf"
    # Visit in [onset - 30, onset + 90] <=> relapse in [visit - 90, visit + 30].
    assert (args["indep_event_before"], args["indep_event_after"]) == ("90", "30")
    assert (args["indep_conf_before"], args["indep_conf_after"]) == ("90", "30")
    assert (args["relapse_assoc"], args["relapse_assoc_next"]) == ("90", "30")
    with pytest.raises(ValueError, match="cda_baseline"):
        MsprogSettings(baseline="moving").check()


def test_no_rscript_says_so(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Without R the error names the image and the milestone-only way."""
    monkeypatch.delenv("MEDMCP_RSCRIPT", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RscriptMissingError, match="cda=False"):
        rscript_command()


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """tmp_path is the workspace."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))


@pytest.fixture(scope="module")
def roving() -> pd.DataFrame:
    """Every case in one msprog run with the default settings."""
    visits, relapses = _case_tables()
    run = disability_events(
        visits,
        subject="pid",
        date="visit",
        edss="edss",
        cda=MsprogSettings(),
        relapses=relapses,
        relapse_date="onset",
    )
    assert run.msprog["msprog_version"] == "1.0.1"
    return run.frame.set_index("subject")


@needs_r
class TestMsprog:
    """Hand-checked expectations, one subject per case."""

    @pytest.mark.parametrize("sid", list(RELAPSE_CASES))
    def test_relapse_window_boundaries(self, roving: pd.DataFrame, sid: str) -> None:
        """-30/+90 days around the onset, both ends inside."""
        row = roving.loc[sid]
        assert row["cda_event"] == 1 and row["cda_days"] == 300
        assert row["cda_type"] == RELAPSE_CASES[sid][1]
        assert row["pira_event"] == int(RELAPSE_CASES[sid][1] == "PIRA")
        assert row["raw_event"] == int(RELAPSE_CASES[sid][1] == "RAW")

    def test_censoring_for_pira_and_raw(self, roving: pd.DataFrame) -> None:
        """No PIRA: censored at the last visit (day 600)."""
        row = roving.loc["r330"]
        assert row["pira_event"] == 0 and row["pira_time_days"] == 600
        assert row["raw_time_days"] == 300

    def test_roving_baseline_after_improvement(self, roving: pd.DataFrame) -> None:
        """3.0 → 2.0 confirmed, then 3.0 is a CDA against the new reference."""
        row = roving.loc["rove"]
        assert row["cda_event"] == 1 and row["cda_days"] == 600
        assert row["cda_from_edss"] == 2.0 and row["cda_edss"] == 3.0
        assert row["cda_type"] == "PIRA"  # no relapses at all

    def test_fixed_baseline_misses_it(self) -> None:
        """Against the fixed baseline 3.0 there is no increase."""
        visits, _ = _case_tables()
        run = disability_events(
            visits.loc[visits["pid"] == "rove"],
            subject="pid",
            date="visit",
            edss="edss",
            cda=MsprogSettings(baseline="fixed"),
        )
        assert run.frame["cda_event"].tolist() == [0]
        assert "cda_type" not in run.frame.columns  # no relapses table: no PIRA/RAW

    def test_unconfirmed_increases(self, roving: pd.DataFrame) -> None:
        """Back down at the next visit, or no visit after it: no CDA, censored."""
        assert roving.loc["unconf", "cda_event"] == 0
        assert roving.loc["unconf", "cda_time_days"] == 600
        assert roving.loc["lastonly", "cda_event"] == 0

    def test_missing_edss_is_left_out(self, roving: pd.DataFrame) -> None:
        """The empty visit does not break the confirmation."""
        assert roving.loc["missing", "cda_event"] == 1
        assert roving.loc["missing", "cda_confirmed_date"] == _day(600)

    def test_high_baseline_edss_is_cda_eligible(self, roving: pd.DataFrame) -> None:
        """Without milestone_edss no milestone excludes anyone from CDA."""
        row = roving.loc["six"]
        assert row["cda_eligible"] == 1 and row["eligible"] == 1
        assert row["cda_event"] == 1 and row["cda_edss"] == 7.0
        assert "milestone_eligible" not in roving.columns

    def test_milestone_and_cda_eligibility_are_separate(self) -> None:
        """With a milestone, EDSS 6.5 at baseline is out for the milestone only."""
        visits, _ = _case_tables()
        run = disability_events(
            visits.loc[visits["pid"].isin(["six", "high"])],
            subject="pid",
            date="visit",
            edss="edss",
            milestone=6.0,
            cda=MsprogSettings(),
        )
        rows = run.frame.set_index("subject")
        assert rows.loc["six", "milestone_eligible"] == 0
        assert rows.loc["six", "cda_eligible"] == 1 and rows.loc["six", "cda_event"] == 1
        assert rows.loc["high", "milestone_eligible"] == 1
        assert rows.loc["high", "milestone_event"] == 1
        assert run.counts["cda_events_eligible"] == 2
        assert run.counts["milestone_events_eligible"] == 1

    def test_thresholds_by_baseline(self, roving: pd.DataFrame) -> None:
        """1.5 from 0, 0.5 from 5.5."""
        assert roving.loc["zero", "cda_event"] == 0
        assert roving.loc["zero15", "cda_event"] == 1
        assert roving.loc["high", "cda_event"] == 1 and roving.loc["high", "cda_edss"] == 6.0

    def test_tool_logs_version_and_settings(self, tmp_path: Path) -> None:
        """The record names msprog's version and every argument passed to it."""
        visits, relapses = _case_tables()
        visits.to_csv(tmp_path / "visits.csv", index=False)
        relapses.to_csv(tmp_path / "relapses.csv", index=False)
        result = ms_disability_events(
            visits_path=str(tmp_path / "visits.csv"),
            output_path=str(tmp_path / "events.csv"),
            subject_column="pid",
            date_column="visit",
            edss_column="edss",
            cda=True,
            relapses_path=str(tmp_path / "relapses.csv"),
            relapse_date_column="onset",
        )
        log = json.loads(Path(result["log_path"]).read_text())
        assert log["msprog"]["msprog_version"] == "1.0.1"
        assert log["msprog"]["msprog_arguments"]["conf_days"] == "182"
        # r331, r209, r509, r631, rove, missing, zero15, high, six
        assert result["counts"]["pira_events_eligible"] == 9
        assert result["cda_events"] == 13 and result["milestone_events"] is None
        assert log["citation"].startswith("Montobbio N")
