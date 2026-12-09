"""Tool: per-subject EDSS follow-up, time to an EDSS milestone, CDA and PIRA/RAW (msprog)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, TypedDict

from medmcp_neuro_ms import _outputs
from medmcp_neuro_ms.tools._neuro_ms import STACK, resolve_inside, workspace_root

MSPROG_CITATION = (
    "Montobbio N, Bovis F, Hofer L, et al. A community-validated tool for clinical outcome "
    "calculation in multiple sclerosis: Consensus development and scenario-specific "
    "recommendations. Multiple Sclerosis Journal (2026). doi:10.1177/13524585261478492"
)


class DisabilityResult(TypedDict):
    """Result of ms_disability_events.

    Attributes:
        output_path: The per-subject ``.csv``.
        log_path: Its ``.json`` sidecar (MedMCP's file convention): sources, tool,
            options, inputs (with SHA-256), msprog version and arguments, counts.
        subjects: Subjects in the result.
        eligible: Subjects meeting the follow-up rules (``eligible`` = 1).
        milestone_eligible: Of those, below the milestone at baseline (null without one).
        milestone_events: Milestone events among the milestone-eligible (null without).
        cda_eligible: Subjects msprog analysed that meet the follow-up rules (null
            without ``cda``).
        cda_events: First CDA among the CDA-eligible (null without ``cda``).
        columns: Column names of the result.
        counts: Visit rows read, left out (and why), used; subjects with no baseline.
        tell_the_user: Short findings to say first.
        _render: Mandatory display instructions for this result.
    """

    output_path: str
    log_path: str
    subjects: int
    eligible: int
    milestone_eligible: int | None
    milestone_events: int | None
    cda_eligible: int | None
    cda_events: int | None
    columns: list[str]
    counts: dict[str, int]
    tell_the_user: list[str]
    _render: str


def ms_disability_events(
    visits_path: str,
    subject_column: str,
    date_column: str,
    edss_column: str,
    output_path: str | None = None,
    baseline_path: str | None = None,
    baseline_date_column: str | None = None,
    baseline_subject_column: str | None = None,
    baseline_visit: Literal["nearest", "before", "after"] = "nearest",
    baseline_window_days: float = 90.0,
    milestone_edss: float | None = None,
    min_followup_visits: int = 1,
    max_gap_days: float | None = None,
    min_followup_days: float | None = None,
    min_visits_apart_days: float | None = None,
    cda: bool = False,
    cda_baseline: Literal["roving", "fixed"] = "roving",
    rebaseline_on: Literal["improvement", "none", "change", "worsening"] = "improvement",
    confirmation_days: float = 182.0,
    confirmation_tolerance_before_days: float = 0.0,
    confirmation_tolerance_after_days: float | None = None,
    relapses_path: str | None = None,
    relapse_subject_column: str | None = None,
    relapse_date_column: str | None = None,
    relapse_window_before_days: float = 30.0,
    relapse_window_after_days: float = 90.0,
    relapse_to_baseline_days: float = 30.0,
    relapse_to_confirmation_days: float = 30.0,
    date_format: str | None = None,
    overwrite: bool = False,
) -> DisabilityResult:
    """MS disability outcomes per subject from EDSS visits: EDSS milestone, CDA, PIRA/RAW.

    Use it for "time to EDSS 6.0", "time to first confirmed disability accrual (CDA) /
    PIRA / RAW", or to check who has enough EDSS follow-up. Input: a long table, one row
    per EDSS visit (subject, date, EDSS), as CSV or TSV (``;`` separators, decimal
    commas and dd.mm.yyyy dates are read as such), and optionally a table with one
    baseline date per subject (e.g. the baseline MRI). Without it, each subject's first
    visit is the baseline. Outcomes are computed only when asked: ``milestone_edss``
    for the milestone, ``cda=True`` for CDA (and PIRA/RAW with ``relapses_path``).

    One row per subject, no subject dropped:

    - ``baseline_edss`` from the visit nearest the baseline date (or the last before,
      or the first after: ``baseline_visit``) within ``baseline_window_days``;
      ``baseline_visit_days`` = that visit's date minus the baseline date.
    - ``n_visits``, ``n_followup_visits`` (after the baseline visit),
      ``last_visit_date``, ``followup_days`` (baseline date to last visit),
      ``max_gap_days`` (largest gap between consecutive visits from the baseline visit
      on), ``visit_span_days``.
    - ``eligible`` (1/0) and ``excluded_reason``, the follow-up rules: a baseline visit
      was found, at least ``min_followup_visits`` follow-up visits, no gap over
      ``max_gap_days``, follow-up of at least ``min_followup_days`` from the baseline
      date, two EDSS visits at least ``min_visits_apart_days`` apart.
    - With ``milestone_edss``: ``milestone_event`` (1 = a follow-up visit with EDSS at
      or above it; the first such visit, not confirmed), ``milestone_date``,
      ``milestone_edss``, ``milestone_time_days`` / ``_years`` from the baseline date
      (or to the last visit when censored), ``milestone_at_baseline``, and
      ``milestone_eligible`` / ``milestone_excluded_reason`` (the follow-up rules plus
      EDSS below the milestone at baseline).
    - With ``cda=True``: confirmed disability accrual from the R package msprog
      (Montobbio et al.) on the baseline visit and the later visits: ``cda_eligible``
      (the follow-up rules; the milestone plays no part), ``cda_event``, ``cda_date``,
      ``cda_days``, ``cda_time_days`` (event, or censored at the last visit), ``n_cda``,
      ``cda_from_edss`` → ``cda_edss``, ``cda_confirmed_date``. An increase counts by
      1.5 from EDSS 0, 1.0 from 1.0-5.0, 0.5 from 5.5, confirmed at a visit at least
      ``confirmation_days`` later (no upper limit unless
      ``confirmation_tolerance_after_days``). ``cda_baseline="roving"`` moves the
      reference after each confirmed event and, with ``rebaseline_on="improvement"``,
      after a confirmed decrease; ``"fixed"`` keeps the first visit. With
      ``relapses_path`` (subject, onset date): ``cda_type`` PIRA / RAW / undefined,
      and the same four columns for the first PIRA (``pira_*``) and first RAW
      (``raw_*``). RAW: the event visit lies from ``relapse_window_before_days`` before
      to ``relapse_window_after_days`` after an onset; PIRA: neither the event nor the
      confirmation visit does; undefined: only the confirmation visit does. msprog
      also takes no reference within ``relapse_to_baseline_days`` after an onset and
      no confirmation visit within ``relapse_to_confirmation_days`` after one.

    Settings → ``MSprog()`` arguments: cda_baseline → baseline; rebaseline_on →
    sub_threshold_rebl; confirmation_days → conf_days; tolerances → conf_tol_days;
    relapse windows → relapse_indep and relapse_assoc; relapse_to_baseline_days →
    relapse_to_bl; relapse_to_confirmation_days → relapse_to_conf; always
    event="multiple", outcome="edss", proceed_from="firstconf". The msprog version and
    every argument are in the log. Study-specific rules (e.g. leaving out visits near
    a steroid course) are not options here: filter the visits table first.

    It computes no statistics: pass ``output_path`` to a survival analysis with
    ``milestone_time_days`` / ``milestone_event`` and ``milestone_eligible == 1``, or
    ``cda_time_days`` / ``cda_event`` (``pira_*``, ``raw_*``) and ``cda_eligible == 1``.

    Args:
        visits_path: Absolute path of the visits table (CSV/TSV) in the workspace.
        output_path: Absolute path of the ``.csv`` to write, in the workspace. Leave
            empty unless the user names a file: it then goes to
            ``results/medmcp/neuro-ms/<visits table's folders>/<visits>_disability-events.csv``.
        subject_column: Subject column of the visits table.
        date_column: Visit date column.
        edss_column: EDSS column.
        baseline_path: Table with one baseline date per subject (e.g. scan dates).
        baseline_date_column: Its baseline date column.
        baseline_subject_column: Its subject column (default: subject_column).
        baseline_visit: Which visit gives the baseline EDSS: nearest, before, after.
        baseline_window_days: Largest distance from the baseline date to that visit.
        milestone_edss: EDSS at or above which the milestone event counts (e.g. 6.0);
            null (default) for no milestone.
        min_followup_visits: Follow-up rule: visits needed after baseline (at least 1).
        max_gap_days: Follow-up rule: largest allowed gap between visits.
        min_followup_days: Follow-up rule: shortest follow-up from the baseline date.
        min_visits_apart_days: Follow-up rule: two EDSS visits at least this far apart.
        cda: Compute confirmed disability accrual with msprog.
        cda_baseline: Reference for CDA: roving or fixed.
        rebaseline_on: Which confirmed changes below the CDA step also move a roving
            reference: improvement, none, change, worsening.
        confirmation_days: Days from the event to the confirmation visit.
        confirmation_tolerance_before_days: How much earlier it may be.
        confirmation_tolerance_after_days: How much later it may be (null: any).
        relapses_path: Table with one row per relapse (subject, onset date).
        relapse_subject_column: Its subject column (default: subject_column).
        relapse_date_column: Its onset date column.
        relapse_window_before_days: A visit this many days before an onset is
            relapse-associated.
        relapse_window_after_days: ... and this many days after.
        relapse_to_baseline_days: No CDA reference this soon after an onset.
        relapse_to_confirmation_days: No confirmation visit this soon after an onset.
        date_format: strptime format of all dates, e.g. ``%m/%d/%Y``, when they are not
            ISO, dd.mm.yyyy or yyyymmdd.
        overwrite: Replace an existing output.

    Returns:
        A :class:`DisabilityResult`.

    Raises:
        FileExistsError: The output exists and ``overwrite`` is false.
        ValueError: A path outside the workspace, unknown columns, dates of no clear
            format, a subject twice in the baseline table, or an output that is not a
            ``.csv``.
        RuntimeError: ``cda`` without R/msprog (it is in the image), or R failed.
    """
    from medmcp_neuro_ms.tools._disability import disability_events
    from medmcp_neuro_ms.tools._msprog import MsprogSettings
    from medmcp_neuro_ms.tools._tables import read_table

    ws = workspace_root()
    if output_path is not None and output_path.strip():
        out = resolve_inside(output_path, "output_path", ws)
    else:
        source = resolve_inside(visits_path, "visits_path", ws)
        out = _outputs.result_path(STACK, "disability-events", ".csv", source=source, workspace=ws)
    if out.suffix.lower() != ".csv":
        raise ValueError(f"output_path must end in .csv: {out}")
    log_path = _outputs.sidecar_path(out)
    if not overwrite and (out.exists() or log_path.exists()):
        raise FileExistsError(
            f"{out if out.exists() else log_path} already exists; pass overwrite=True to "
            "replace it, or choose another output_path"
        )
    if relapses_path and not cda:
        raise ValueError("relapses_path is used for PIRA/RAW only: pass cda=True")
    if min_followup_visits < 1:
        raise ValueError("min_followup_visits must be at least 1")

    inputs: list[dict[str, Any]] = []

    def _read(path: str, what: str) -> Any:
        frame, record = read_table(resolve_inside(path, what, ws))
        inputs.append({**record, "role": what.removesuffix("_path")})
        return frame

    visits = _read(visits_path, "visits_path")
    baselines = _read(baseline_path, "baseline_path") if baseline_path else None
    relapses = _read(relapses_path, "relapses_path") if relapses_path else None
    if out in {Path(r["path"]) for r in inputs}:
        raise ValueError("output_path is one of the inputs; choose another name")
    settings = None
    if cda:
        settings = MsprogSettings(
            baseline=cda_baseline,
            rebaseline_on=rebaseline_on,
            confirmation_days=confirmation_days,
            confirmation_tolerance_before_days=confirmation_tolerance_before_days,
            confirmation_tolerance_after_days=confirmation_tolerance_after_days,
            relapse_to_baseline_days=relapse_to_baseline_days,
            relapse_to_confirmation_days=relapse_to_confirmation_days,
            relapse_window_before_days=relapse_window_before_days,
            relapse_window_after_days=relapse_window_after_days,
        )
        settings.check()
    run = disability_events(
        visits,
        subject=subject_column,
        date=date_column,
        edss=edss_column,
        baselines=baselines,
        baseline_subject=baseline_subject_column,
        baseline_date=baseline_date_column,
        baseline_direction=baseline_visit,
        baseline_window_days=baseline_window_days,
        milestone=milestone_edss,
        min_followup_visits=min_followup_visits,
        max_gap_days=max_gap_days,
        min_followup_days=min_followup_days,
        min_visits_apart_days=min_visits_apart_days,
        date_format=date_format,
        cda=settings,
        relapses=relapses,
        relapse_subject=relapse_subject_column,
        relapse_date=relapse_date_column,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    run.frame.to_csv(out, index=False)
    c = run.counts
    tell = [f"{c['subjects']} subject(s); {c['eligible']} meet the follow-up rules"]
    if milestone_edss is not None:
        tell.append(
            f"EDSS milestone {milestone_edss:g}: {c.get('milestone_eligible', 0)} eligible "
            f"(below it at baseline), {c.get('milestone_events_eligible', 0)} reached it "
            "(first visit at or above, unconfirmed)"
        )
    if cda:
        line = (
            f"confirmed disability accrual (msprog {run.msprog['msprog_version']}, "
            f"{cda_baseline} baseline): {c.get('cda_events_eligible', 0)} of "
            f"{c.get('cda_eligible', 0)} CDA-eligible subject(s) with a CDA"
        )
        if relapses is not None:
            line += (
                f", {c.get('pira_events_eligible', 0)} with PIRA, "
                f"{c.get('raw_events_eligible', 0)} with RAW"
            )
        else:
            line += "; no relapses table, so no PIRA/RAW"
        tell.append(line)
    tell.extend(run.notes)
    options = {
        "subject_column": subject_column,
        "date_column": date_column,
        "edss_column": edss_column,
        "baseline_date_column": baseline_date_column,
        "baseline_subject_column": baseline_subject_column,
        "baseline_visit": baseline_visit,
        "baseline_window_days": baseline_window_days,
        "milestone_edss": milestone_edss,
        "min_followup_visits": min_followup_visits,
        "max_gap_days": max_gap_days,
        "min_followup_days": min_followup_days,
        "min_visits_apart_days": min_visits_apart_days,
        "relapse_subject_column": relapse_subject_column,
        "relapse_date_column": relapse_date_column,
        "date_format": date_format,
        "cda": cda,
    }
    _outputs.write_sidecar(
        out,
        stack=STACK,
        tool="ms_disability_events",
        sources=[str(i["path"]) for i in inputs],
        parameters=options,
        extra={
            "inputs": inputs,
            "msprog": run.msprog,
            "citation": MSPROG_CITATION if cda else None,
            "counts": c,
            "notes": run.notes,
        },
    )
    return DisabilityResult(
        output_path=str(out),
        log_path=str(log_path),
        subjects=c["subjects"],
        eligible=c["eligible"],
        milestone_eligible=c.get("milestone_eligible") if milestone_edss is not None else None,
        milestone_events=(
            c.get("milestone_events_eligible") if milestone_edss is not None else None
        ),
        cda_eligible=c.get("cda_eligible") if cda else None,
        cda_events=c.get("cda_events_eligible") if cda else None,
        columns=[str(col) for col in run.frame.columns],
        counts=c,
        tell_the_user=tell[:10],
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Say tell_the_user first: subjects, who meets the follow-up rules, the "
            "milestone and CDA counts that are present, and every visit row left out. "
            "Then the rules used and the output_path. Do NOT display subject identifiers, "
            "dates or row values.\n"
            "NEXT ACTION: join covariates (e.g. lesion volume, age) by subject, then run a "
            "survival analysis on the CSV: milestone_time_days / milestone_event with "
            "milestone_eligible == 1, or cda_time_days / cda_event (pira_*, raw_*) with "
            "cda_eligible == 1. Do not compute statistics here. When CDA was computed, "
            "cite msprog (the log names the citation)."
        ),
    )
