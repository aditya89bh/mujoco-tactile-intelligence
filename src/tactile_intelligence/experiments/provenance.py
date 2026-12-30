"""Run manifests: enough to identify and repeat an episode or study."""

from __future__ import annotations

import dataclasses
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

import tactile_intelligence
from tactile_intelligence.experiments.episode import EpisodeResult


def software_versions() -> dict[str, str]:
    return {
        "tactile_intelligence": tactile_intelligence.__version__,
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.machine()}",
    }


def git_revision() -> dict[str, Any]:
    """Commit of the source checkout, or nulls outside one."""
    root = Path(__file__).parent

    def git(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *arguments], capture_output=True, text=True, check=True
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return result.stdout.strip()

    # Uncommitted study output does not change how a run was produced.
    status = git("status", "--porcelain", "--", ":/src", ":/configs", ":/uv.lock")
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def save_run(result: EpisodeResult, directory: Path) -> Path:
    """Write the trace and its manifest to a directory named after the configuration."""
    config = result.config
    target = directory / f"{config.name}-{config.digest[:12]}"
    target.mkdir(parents=True, exist_ok=True)
    result.trace.save(target / "trace.npz")
    manifest = {
        "config": config.to_dict(),
        "config_digest": config.digest,
        "trace_digest": result.trace.digest,
        "metrics": dataclasses.asdict(result.metrics),
        "versions": software_versions(),
        "git": git_revision(),
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return target
