"""Writing study results."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tactile_intelligence.experiments.provenance import git_revision, software_versions

Row = Mapping[str, Any]


def _rounded(value: Any) -> Any:
    return float(f"{value:.6g}") if isinstance(value, float) else value


def write_csv(path: Path, rows: Sequence[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows([{k: _rounded(v) for k, v in row.items()} for row in rows])


def write_summary(path: Path, summary: Row) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {**summary, "versions": software_versions(), "git": git_revision()}
    path.write_text(json.dumps(document, indent=2) + "\n")
