"""Interactive viewing and still images of the bench."""

from __future__ import annotations

import contextlib
import struct
import time
import zlib
from pathlib import Path

import mujoco
import numpy as np

from tactile_intelligence.config import ExperimentConfig
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.experiments.episode import (
    EpisodeInterruptedError,
    EpisodeResult,
    run_episode,
)


def view_episode(config: ExperimentConfig, speed: float = 1.0) -> EpisodeResult | None:
    """Play one episode in the MuJoCo viewer; None if the window was closed early."""
    from mujoco import viewer

    bench = GripperBench(config)
    with viewer.launch_passive(bench.model, bench.data) as window:
        show_contacts(window.opt)
        frame_every = max(1, round(1 / 60 / bench.timestep_s * speed))
        start, step = time.perf_counter(), 0

        def on_step() -> bool:
            nonlocal step
            step += 1
            if step % frame_every == 0:
                window.sync()
                time.sleep(max(0.0, bench.time_s / speed - (time.perf_counter() - start)))
            return bool(window.is_running())

        try:
            return run_episode(config, bench, on_step)
        except EpisodeInterruptedError:
            return None


def show_contacts(option: mujoco.MjvOption) -> None:
    option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True


def render_episode(
    config: ExperimentConfig, path: Path, time_s: float, size: tuple[int, int] = (960, 720)
) -> None:
    """Save a PNG of the bench at one instant of the episode."""
    width, height = size
    bench = GripperBench(config)
    bench.model.vis.global_.offwidth = width
    bench.model.vis.global_.offheight = height

    def on_step() -> bool:
        return bench.time_s < time_s

    with contextlib.suppress(EpisodeInterruptedError):
        run_episode(config, bench, on_step)
    option = mujoco.MjvOption()
    show_contacts(option)
    renderer = mujoco.Renderer(bench.model, height, width)
    try:
        renderer.update_scene(bench.data, camera="front", scene_option=option)
        write_png(path, renderer.render())
    finally:
        renderer.close()


def write_png(path: Path, pixels: np.ndarray) -> None:
    """Write an 8-bit RGB image without an imaging dependency."""
    height, width, _ = pixels.shape
    rows = b"".join(b"\0" + row.tobytes() for row in pixels.astype(np.uint8))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows, 9))
        + chunk(b"IEND", b"")
    )
