"""Confirmed disability accrual and PIRA/RAW through the R package msprog.

msprog (MIT; Montobbio N et al., github.com/noemimontobbio/msprog) implements
confirmed disability worsening with fixed or roving baselines, confirmation
windows and relapse-based PIRA/RAW classification. This module writes the
visits, relapses and every setting as CSV into a temporary folder, runs
``runners/msprog_run.R`` with ``Rscript`` (a separate program; R and msprog
are installed in the medmcp-neuro-ms image) and reads ``MSprog()$results`` back.
Nothing of the progression logic is re-implemented here.

``MEDMCP_RSCRIPT`` may name another Rscript command (e.g. a wrapper that runs R
in a container), split like a shell command line.
"""

from __future__ import annotations

import math
import os
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

R_SCRIPT = Path(__file__).resolve().parents[1] / "runners" / "msprog_run.R"
BASELINES = ("roving", "fixed")
REBASELINE = ("none", "improvement", "change", "worsening")
PROCEED_FROM = ("firstconf", "event")


class RscriptMissingError(RuntimeError):
    """No Rscript with msprog on this machine."""


@dataclass(frozen=True)
class MsprogSettings:
    """Settings of the CDA/PIRA/RAW search, in this stack's names.

    Each maps to one ``MSprog()`` argument (see :meth:`to_msprog`). Defaults:
    roving baseline that also moves after a confirmed improvement, confirmation
    at least 182 days later with no upper limit, and an event or confirmation
    visit from 30 days before to 90 days after a relapse onset is
    relapse-associated (an event whose confirmation visit only is near a relapse
    stays ``undefined``, not RAW).
    """

    baseline: str = "roving"
    rebaseline_on: str = "improvement"
    proceed_from: str = "firstconf"
    confirmation_days: float = 182.0
    confirmation_tolerance_before_days: float = 0.0
    confirmation_tolerance_after_days: float | None = None
    sustained_days: float = 0.0
    relapse_to_baseline_days: float = 30.0
    relapse_to_event_days: float = 0.0
    relapse_to_confirmation_days: float = 30.0
    relapse_window_before_days: float = 30.0
    relapse_window_after_days: float = 90.0

    def check(self) -> None:
        """Raise ValueError for an unknown choice or a negative number of days."""
        for name, value, allowed in (
            ("cda_baseline", self.baseline, BASELINES),
            ("rebaseline_on", self.rebaseline_on, REBASELINE),
            ("proceed_from", self.proceed_from, PROCEED_FROM),
        ):
            if value not in allowed:
                raise ValueError(f"{name} must be one of {', '.join(allowed)}")
        for name, days in asdict(self).items():
            if (
                isinstance(days, float | int)
                and not isinstance(days, bool)
                and (not math.isfinite(float(days)) or float(days) < 0)
            ):
                raise ValueError(f"{name} must be a number of days ≥ 0")

    def to_msprog(self) -> dict[str, str]:
        """The ``MSprog()`` arguments, as text for ``settings.csv``.

        A visit from ``relapse_window_before_days`` before to
        ``relapse_window_after_days`` after a relapse onset is relapse-associated:
        that is a relapse from ``after`` days before to ``before`` days after the
        visit, msprog's ``relapse_indep`` (event and confirmation) and
        ``relapse_assoc`` (RAW: last onset, next onset).
        """
        after = self.confirmation_tolerance_after_days
        before_onset, after_onset = self.relapse_window_before_days, self.relapse_window_after_days
        values: dict[str, float | str] = {
            "baseline": self.baseline,
            "sub_threshold_rebl": self.rebaseline_on,
            "proceed_from": self.proceed_from,
            "conf_days": self.confirmation_days,
            "conf_tol_before": self.confirmation_tolerance_before_days,
            "conf_tol_after": "Inf" if after is None else after,
            "require_sust_days": self.sustained_days,
            "relapse_to_bl": self.relapse_to_baseline_days,
            "relapse_to_event": self.relapse_to_event_days,
            "relapse_to_conf": self.relapse_to_confirmation_days,
            "relapse_assoc": after_onset,
            "relapse_assoc_next": before_onset,
            "indep_event_before": after_onset,
            "indep_event_after": before_onset,
            "indep_conf_before": after_onset,
            "indep_conf_after": before_onset,
        }
        return {k: v if isinstance(v, str) else f"{float(v):g}" for k, v in values.items()}


def rscript_command() -> list[str]:
    """The Rscript command: ``MEDMCP_RSCRIPT`` or ``Rscript`` on the PATH.

    Raises:
        RscriptMissingError: Neither is available.
    """
    override = os.environ.get("MEDMCP_RSCRIPT")
    if override:
        return shlex.split(override)
    found = shutil.which("Rscript")
    if not found:
        raise RscriptMissingError(
            "confirmed disability accrual needs R with the msprog package (Rscript), which "
            "the medmcp-neuro-ms image has and this machine does not; run the tool in the "
            "image, or call it with cda=False"
        )
    return [found]


@dataclass
class MsprogRun:
    """``MSprog()$results`` and the versions that produced it."""

    results: pd.DataFrame
    msprog_version: str
    r_version: str
    settings: dict[str, str]


def run_msprog(
    visits: pd.DataFrame,
    relapses: pd.DataFrame | None,
    settings: MsprogSettings,
    *,
    timeout: float = 900.0,
) -> MsprogRun:
    """Run msprog on *visits* (id, date, EDSS) and optional *relapses* (id, date).

    Dates must be ``datetime64``. Returns one row per detected event (and one
    per subject without any), with dates, values and the PIRA/RAW type.

    Raises:
        RscriptMissingError: No Rscript.
        RuntimeError: R failed; the message ends with R's last lines.
    """
    settings.check()
    command = rscript_command()
    msprog_settings = settings.to_msprog()
    with tempfile.TemporaryDirectory(prefix="msprog-") as tmp:
        folder = Path(tmp)
        out = pd.DataFrame(
            {
                "id": visits["id"].astype(str),
                "date": pd.to_datetime(visits["date"]).dt.strftime("%Y-%m-%d"),
                "EDSS": visits["EDSS"].astype(float),
            }
        )
        out.to_csv(folder / "visits.csv", index=False)
        if relapses is not None:
            pd.DataFrame(
                {
                    "id": relapses["id"].astype(str),
                    "date": pd.to_datetime(relapses["date"]).dt.strftime("%Y-%m-%d"),
                }
            ).to_csv(folder / "relapses.csv", index=False)
        pd.DataFrame(
            {"key": list(msprog_settings), "value": list(msprog_settings.values())}
        ).to_csv(folder / "settings.csv", index=False)
        done = subprocess.run(  # fixed script; the arguments are paths
            [*command, str(R_SCRIPT), str(folder)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if done.returncode != 0 or not (folder / "results.csv").exists():
            tail = "\n".join((done.stderr or done.stdout).strip().splitlines()[-8:])
            raise RuntimeError(f"msprog (R) failed with exit code {done.returncode}: {tail}")
        results = pd.read_csv(folder / "results.csv", dtype={"id": str})
        lines = (folder / "version.txt").read_text().splitlines()
    return MsprogRun(
        results=results,
        msprog_version=lines[0] if lines else "unknown",
        r_version=lines[1] if len(lines) > 1 else "unknown",
        settings=msprog_settings,
    )
