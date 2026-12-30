"""Vendored third-party files are exactly the recorded upstream files."""

from __future__ import annotations

import hashlib

from tactile_intelligence.assets import PANDA


def test_vendored_panda_matches_its_checksums() -> None:
    lines = (PANDA / "CHECKSUMS.sha256").read_text().splitlines()
    recorded = {name: digest for digest, name in (line.split("  ./", 1) for line in lines)}
    present = {
        path.relative_to(PANDA).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in PANDA.rglob("*")
        if path.is_file() and path.name != "CHECKSUMS.sha256"
    }
    assert present == recorded
    assert "LICENSE" in present
