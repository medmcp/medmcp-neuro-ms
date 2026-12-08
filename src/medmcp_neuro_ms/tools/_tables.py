"""Read clinical tables as people export them: CSV/TSV, ``;`` separators, decimal commas.

Shared by the tools that read a table (the EDSS visits of ``ms_disability_events``, the
case list of ``segment_ms_lesions_batch``). Nothing here interprets a value beyond its
type: a column whose every value is a decimal-comma number (``1,5``) becomes a number,
and a date column is parsed with one format for the whole column.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from pathlib import Path
from typing import Any, cast

import pandas as pd

TABLE_SUFFIXES = (".csv", ".tsv", ".tab", ".txt")
_DECIMAL_COMMA = re.compile(r"^[+-]?\d+,\d+$")
_PLAIN_INT = re.compile(r"^[+-]?\d+$")
# Whole-column date shapes that need no guessing. A dotted date is day-first
# everywhere it is used (dd.mm.yyyy); a slashed one is not, so it needs date_format.
_DATE_SHAPES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?$"), "ISO8601"),
    (re.compile(r"^\d{1,2}\.\d{1,2}\.\d{4}$"), "%d.%m.%Y"),
    (re.compile(r"^\d{1,2}\.\d{1,2}\.\d{2}$"), "%d.%m.%y"),
    (re.compile(r"^\d{8}$"), "%Y%m%d"),
)


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _delimiter(text: str, suffix: str) -> str:
    if suffix in {".tsv", ".tab"}:
        return "\t"
    header = text.split("\n", 1)[0]
    try:
        return csv.Sniffer().sniff(text[:8192], delimiters=",;\t").delimiter
    except csv.Error:
        # The sniffer gives up on short or uneven files; the header line decides.
        counts = {d: header.count(d) for d in (";", "\t", ",")}
        best = max(counts, key=lambda d: counts[d])
        return best if counts[best] else ","


def decimal_commas_to_numbers(frame: pd.DataFrame) -> list[str]:
    """Turn text columns whose every value is a decimal-comma number into numbers.

    Returns the names of the columns converted.
    """
    converted: list[str] = []
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            continue
        text = series.dropna().astype(str).str.strip()
        text = text[text != ""]
        if text.empty:
            continue
        is_comma = text.str.match(_DECIMAL_COMMA)
        is_int = text.str.match(_PLAIN_INT)
        if bool(is_comma.any()) and bool((is_comma | is_int).all()):
            dotted = series.astype("string").str.strip().str.replace(",", ".", regex=False)
            numbers = cast("pd.Series", pd.to_numeric(dotted, errors="coerce"))
            frame[column] = numbers.astype("float64")
            converted.append(str(column))
    return converted


def read_table(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read a CSV/TSV table; also say how it was read.

    The separator is sniffed (``,``, ``;`` or tab), a UTF-8 byte-order mark is dropped,
    every value is read as text first, and columns of decimal-comma numbers become
    numbers. Excel files are not read: export the sheet as CSV.

    Returns:
        The frame and a record: ``path``, ``read_as``, ``rows``, ``sha256``.

    Raises:
        FileNotFoundError: The file does not exist.
        ValueError: Not a CSV/TSV file.
    """
    if not path.is_file():
        raise FileNotFoundError(f"table not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls", ".xlsm", ".ods"}:
        raise ValueError(f"{path.name} is a spreadsheet; export the sheet as CSV and pass that")
    if suffix not in TABLE_SUFFIXES:
        raise ValueError(f"{path.name}: expected a .csv or .tsv table")
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    sep = _delimiter(text, suffix)
    frame = pd.read_csv(
        io.StringIO(text), sep=sep, dtype=str, keep_default_na=False, na_values=[""]
    )
    frame.columns = [str(c).strip() for c in frame.columns]
    for column in frame.columns:
        frame[column] = frame[column].astype("string").str.strip().replace("", pd.NA)
    commas = decimal_commas_to_numbers(frame)
    how = {",": "comma-separated", ";": "semicolon-separated", "\t": "tab-separated"}[sep]
    if commas:
        how += f"; decimal commas read as numbers in {', '.join(commas)}"
    return frame, {
        "path": str(path),
        "read_as": how,
        "rows": len(frame),
        "sha256": sha256_file(path),
    }


def date_format_of(series: pd.Series) -> str | None:
    """The one recognised date format the values of *series* have, or None.

    Values of no recognised shape ("n.a.", "unknown") do not count; two recognised
    shapes in one column (ISO and dotted dates mixed) give None.
    """
    text = series.dropna().astype(str).str.strip()
    text = text[text != ""]
    if text.empty:
        return None
    found = [fmt for shape, fmt in _DATE_SHAPES if bool(text.str.match(shape).any())]
    return found[0] if len(found) == 1 else None


def parse_dates(series: pd.Series, what: str, date_format: str | None = None) -> pd.Series:
    """Parse a column of dates with one format for the whole column.

    Without ``date_format``: ISO dates (``2020-01-31``), dotted day-first dates
    (``31.01.2020``) and eight-digit ``20200131`` are recognised; anything else needs
    ``date_format`` (a strptime format such as ``%m/%d/%Y``). Values that do not parse
    become empty (NaT) and are counted by the caller.

    Raises:
        ValueError: The column holds numbers (days since baseline, not dates), or its
            format is not recognised and no ``date_format`` was given.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series)
    text = series.astype("string").str.strip()
    fmt = date_format or date_format_of(text)
    if fmt is None:
        filled = text.dropna()
        numbers = cast("pd.Series", pd.to_numeric(filled, errors="coerce"))
        if len(filled) and bool(numbers.notna().all()):
            raise ValueError(f"{what} holds numbers, not dates; give calendar dates")
        examples = ", ".join(repr(v) for v in filled.head(3).tolist())
        raise ValueError(
            f"{what}: the date format is not clear from the values ({examples}); pass "
            "date_format, e.g. '%d.%m.%Y' or '%m/%d/%Y'"
        )
    parsed = pd.to_datetime(text, format=fmt, errors="coerce")
    return cast("pd.Series", parsed).astype("datetime64[ns]")
