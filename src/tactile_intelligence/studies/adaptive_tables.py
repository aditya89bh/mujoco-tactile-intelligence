"""All tables of the comparison again, from its saved episodes and without simulation."""

from pathlib import Path

from tactile_intelligence.studies.adaptive_benchmark import (
    FROZEN,
    analyse,
    load_frozen,
    read_episodes,
)


def run(output: Path, workers: int | None = None, frozen: Path = FROZEN) -> None:
    del workers
    analyse(output, read_episodes(output / "episodes.csv"), load_frozen(frozen))
