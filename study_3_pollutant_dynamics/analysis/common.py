"""Small shared helpers for MARL result tables and inequality summaries."""
from __future__ import annotations

import csv
import gzip
from pathlib import Path
from typing import Iterable, Mapping


def gini_nonnegative(values: Iterable[float]) -> float:
    """Return the Gini coefficient after clipping negative inputs to zero."""
    numbers = [max(0.0, float(value)) for value in values]
    total = sum(numbers)
    if not numbers or total == 0.0:
        return 0.0
    count = len(numbers)
    return sum(abs(left - right) for left in numbers for right in numbers) / (2 * count * total)


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    """Read a CSV or gzip-compressed CSV as dictionaries."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: str | Path, rows: Iterable[Mapping], *, first_row_fields: bool = False) -> None:
    """Write rows using stable first-seen field order and ignore extra keys."""
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if first_row_fields:
        fields = list(rows[0])
    else:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
