"""The cases of a lesion-segmentation batch: from a confirmed selection, a table or a list.

Three ways to name the cases, all ending in the same list of :class:`Case`:

- A **confirmed selection** (medmcp-cohort ``confirm_selection``'s ``*_confirmed.csv``):
  one row per series with ``subject_id`` (``session_id``, ``collection`` when present),
  ``path`` and ``role``. The rows of one subject-session pair up by role
  (``flair_role``, ``t1_role``); a relative ``path`` is taken against the dataset the
  selection belongs to (the folder holding its ``.medmcp/``).
- A **table** with one row per case: a subject column, an optional session column, a
  FLAIR path column and (for LST-AI) a T1 path column. Relative paths are taken
  against the table's folder.
- A **list** of ``{"subject_id", "session_id"?, "flair", "t1"?}``.

A case that cannot run (no FLAIR, no T1 for LST-AI, a role twice, a path outside the
workspace) is kept as a *problem* with the reason; the other cases still run.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from medmcp_neuro_ms.tools._tables import read_table

_SAFE = re.compile(r"[^A-Za-z0-9_.\-]+")
SUBJECT_NAMES = ("subject_id", "subject", "participant_id", "patient_id", "patient", "case_id")
SESSION_NAMES = ("session_id", "session", "timepoint", "visit")
FLAIR_NAMES = ("flair", "flair_path", "flair_file")
T1_NAMES = ("t1", "t1_path", "t1w", "t1w_path", "t1_file")


@dataclass
class Case:
    """One case: who it is and its images."""

    case_id: str
    subject_id: str
    session_id: str = ""
    collection: str = ""
    flair: str = ""
    t1: str = ""

    def as_dict(self) -> dict[str, str]:
        """The case as plain strings (for the job request and the records)."""
        return asdict(self)


@dataclass
class Found:
    """The cases, the ones that cannot run (with why), and where they came from."""

    cases: list[Case] = field(default_factory=lambda: list[Case]())
    problems: list[dict[str, str]] = field(default_factory=lambda: list[dict[str, str]]())
    source: str = ""


def clean_id(text: str) -> str:
    """An id usable as a folder name."""
    return _SAFE.sub("_", text).strip("_.") or "case"


def case_id_for(subject: str, session: str = "", collection: str = "") -> str:
    """``[collection_]subject[_session]``, cleaned for a folder name."""
    return clean_id("_".join(p for p in (collection, subject, session) if p))


def _pick_column(columns: list[str], given: str | None, names: tuple[str, ...]) -> str | None:
    if given:
        if given not in columns:
            raise ValueError(f"no column {given!r}; the table has: {', '.join(columns)}")
        return given
    lower = {c.lower(): c for c in columns}
    return next((lower[n] for n in names if n in lower), None)


def _abs(value: str, base: Path) -> str:
    p = Path(value).expanduser()
    return str(p if p.is_absolute() else (base / p).resolve())


def _text(row: dict[str, Any], key: str | None) -> str:
    if key is None:
        return ""
    value = row.get(key)
    return "" if value is None or pd.isna(value) else str(value).strip()


def dataset_dir(manifest: Path) -> Path:
    """The dataset a selection manifest belongs to (it lives in ``<dataset>/.medmcp/``)."""
    folder = manifest.resolve().parent
    return folder.parent if folder.name == ".medmcp" else folder


def _guess_role(roles: list[str], want: str) -> str | None:
    """The one role label that names *want* (``flair`` / ``t1``), or None."""
    if want == "flair":
        hits = [r for r in roles if "flair" in r.lower()]
    else:
        hits = [
            r
            for r in roles
            if re.search(r"t1", r, re.I)
            and not re.search(r"flair|contrast|\bce\b|gd|post|\+", r, re.I)
        ]
    return hits[0] if len(hits) == 1 else None


def from_selection(
    frame: pd.DataFrame,
    manifest: Path,
    *,
    flair_role: str | None,
    t1_role: str | None,
    need_t1: bool,
) -> Found:
    """Cases from a confirmed selection (rows with ``subject_id``, ``path``, ``role``).

    Raises:
        ValueError: The roles cannot be told apart, or a named role is not in it.
    """
    rows: list[dict[str, Any]] = frame.to_dict("records")
    roles = list(dict.fromkeys(_text(r, "role") for r in rows if _text(r, "role")))
    flair = flair_role or _guess_role(roles, "flair")
    t1 = t1_role or (_guess_role(roles, "t1") if need_t1 else None)
    if flair is None or (need_t1 and t1 is None):
        raise ValueError(
            f"the selection's roles are {roles}; name the FLAIR role (flair_role)"
            + (" and the T1 role (t1_role)" if need_t1 else "")
        )
    for name, label in (("flair_role", flair), ("t1_role", t1)):
        if label is not None and label not in roles:
            raise ValueError(f"{name} {label!r} is not a role of this selection: {roles}")
    base = dataset_dir(manifest)
    out = Found(
        source=f"{manifest} (confirmed selection, roles {flair}" + (f", {t1})" if t1 else ")")
    )
    units: dict[tuple[str, str, str], dict[str, list[str]]] = {}
    for row in rows:
        unit = (_text(row, "collection"), _text(row, "subject_id"), _text(row, "session_id"))
        role = _text(row, "role")
        status = _text(row, "status")
        if not unit[1] or role not in {flair, t1}:
            continue
        slot = units.setdefault(unit, {})
        if status and status != "ok":
            slot.setdefault("_skip", []).append(f"{role}: status {status}")
            continue
        slot.setdefault(role, []).append(
            _abs(_text(row, "path"), base) if _text(row, "path") else ""
        )
    for (collection, subject, session), slot in units.items():
        cid = case_id_for(subject, session, collection)
        reasons = list(slot.get("_skip", []))
        for label in [flair] + ([t1] if t1 else []):
            got = slot.get(label, [])
            if not got or not got[0]:
                reasons.append(f"no {label} series")
            elif len(got) > 1:
                reasons.append(f"{label} {len(got)} times (parts); one series per role is needed")
        if reasons:
            out.problems.append({"case_id": cid, "reason": "; ".join(reasons)})
            continue
        out.cases.append(
            Case(
                case_id=cid,
                subject_id=subject,
                session_id=session,
                collection=collection,
                flair=slot[flair][0],
                t1=slot[t1][0] if t1 else "",
            )
        )
    return out


def from_table(
    frame: pd.DataFrame,
    table: Path,
    *,
    subject_column: str | None,
    session_column: str | None,
    flair_column: str | None,
    t1_column: str | None,
    need_t1: bool,
) -> Found:
    """Cases from a table with one row per case.

    Raises:
        ValueError: A needed column is missing or not found by its usual names.
    """
    columns = [str(c) for c in frame.columns]
    subject = _pick_column(columns, subject_column, SUBJECT_NAMES)
    session = _pick_column(columns, session_column, SESSION_NAMES)
    flair = _pick_column(columns, flair_column, FLAIR_NAMES)
    t1 = _pick_column(columns, t1_column, T1_NAMES)
    missing = [
        name
        for name, col in (("subject_column", subject), ("flair_column", flair))
        + ((("t1_column", t1),) if need_t1 else ())
        if col is None
    ]
    if missing:
        raise ValueError(
            f"{table.name}: name the column(s) {', '.join(missing)}; the table has: "
            f"{', '.join(columns)}"
        )
    out = Found(source=f"{table} (one row per case)")
    base = table.resolve().parent
    for row in frame.to_dict("records"):
        sid = _text(row, subject)
        ses = _text(row, session)
        cid = case_id_for(sid, ses)
        f, t = _text(row, flair), _text(row, t1)
        reasons: list[str] = []
        if not sid:
            reasons.append(f"no subject in {subject!r}")
        if not f:
            reasons.append(f"no FLAIR path in {flair!r}")
        if need_t1 and not t:
            reasons.append(f"no T1 path in {t1!r}")
        if reasons:
            out.problems.append({"case_id": cid, "reason": "; ".join(reasons)})
            continue
        out.cases.append(
            Case(
                case_id=cid,
                subject_id=sid,
                session_id=ses,
                flair=_abs(f, base),
                t1=_abs(t, base) if t else "",
            )
        )
    return out


def from_list(items: list[dict[str, Any]], *, need_t1: bool) -> Found:
    """Cases from ``[{"subject_id", "session_id"?, "flair", "t1"?}]``.

    Raises:
        ValueError: An entry that is not such a mapping, or has a relative path.
    """
    out = Found(source=f"{len(items)} case(s) given in the call")
    for i, item in enumerate(items):
        unknown = set(item) - {"subject_id", "session_id", "flair", "t1"}
        if unknown:
            raise ValueError(
                f"cases[{i}] has unknown key(s) {sorted(unknown)}; use subject_id, "
                "session_id, flair, t1"
            )
        sid = str(item.get("subject_id") or "").strip()
        ses = str(item.get("session_id") or "").strip()
        f = str(item.get("flair") or "").strip()
        t = str(item.get("t1") or "").strip()
        for p in (f, t):
            if p and not Path(p).is_absolute():
                raise ValueError(f"cases[{i}]: paths must be absolute, got {p!r}")
        cid = case_id_for(sid or f"case{i + 1}", ses)
        reasons = [
            why
            for bad, why in (
                (not sid, "no subject_id"),
                (not f, "no flair"),
                (
                    need_t1 and not t,
                    "no t1 (LST-AI needs a T1; method='flames' takes a FLAIR alone)",
                ),
            )
            if bad
        ]
        if reasons:
            out.problems.append({"case_id": cid, "reason": "; ".join(reasons)})
            continue
        out.cases.append(Case(case_id=cid, subject_id=sid, session_id=ses, flair=f, t1=t))
    return out


def find_cases(
    *,
    cases_path: Path | None,
    cases: list[dict[str, Any]] | None,
    need_t1: bool,
    flair_role: str | None = None,
    t1_role: str | None = None,
    subject_column: str | None = None,
    session_column: str | None = None,
    flair_column: str | None = None,
    t1_column: str | None = None,
) -> Found:
    """The batch's cases from exactly one of *cases_path* and *cases*.

    Raises:
        ValueError: Neither or both given, unreadable roles or columns, no case at
            all, or two cases with the same id.
    """
    if (cases_path is None) == (cases is None):
        raise ValueError("give either cases_path (a CSV) or cases (a list), not both")
    if cases is not None:
        found = from_list(cases, need_t1=need_t1)
    else:
        assert cases_path is not None
        frame, _ = read_table(cases_path)
        lower = {str(c).lower() for c in frame.columns}
        if {"subject_id", "path", "role"} <= lower:
            frame.columns = [str(c).lower() for c in frame.columns]
            found = from_selection(
                frame, cases_path, flair_role=flair_role, t1_role=t1_role, need_t1=need_t1
            )
        else:
            found = from_table(
                frame,
                cases_path,
                subject_column=subject_column,
                session_column=session_column,
                flair_column=flair_column,
                t1_column=t1_column,
                need_t1=need_t1,
            )
    seen: dict[str, int] = {}
    for case in found.cases:
        seen[case.case_id] = seen.get(case.case_id, 0) + 1
    twice = sorted(k for k, n in seen.items() if n > 1)
    if twice:
        raise ValueError(
            f"{len(twice)} case id(s) appear more than once (e.g. {twice[0]!r}); give a "
            "session column so each subject-session is one case"
        )
    if not found.cases and not found.problems:
        raise ValueError(f"no case found in {found.source}")
    return found
