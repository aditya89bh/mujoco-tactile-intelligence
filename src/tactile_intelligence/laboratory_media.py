"""Stills and annotated videos of the laboratory, rendered by the simulator itself.

Frames come from the running episode, so what is shown is what was computed. Arrows are
MuJoCo's contact forces. The plots beside the video reveal the recorded trace in step
with the picture. Videos need matplotlib and an ``ffmpeg`` executable.
"""

from __future__ import annotations

import contextlib
import math
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.config import ManipulationConfig
from tactile_intelligence.environments.panda_cell import PandaCell
from tactile_intelligence.experiments.episode import EpisodeInterruptedError
from tactile_intelligence.experiments.manipulation import (
    CARRY,
    ManipulationResult,
    Stage,
    run_manipulation,
)
from tactile_intelligence.experiments.metrics import SLIP_DISPLACEMENT_M, SLIP_ROTATION_RAD
from tactile_intelligence.experiments.trace import Trace
from tactile_intelligence.visualisation import show_contacts, write_png

Image = NDArray[np.uint8]

FRAMES_PER_S = 20
MAIN_SIZE = (800, 720)
SIDE_SIZE = (480, 300)
# Displacements beyond this leave the plot: the object has been lost.
PLOT_LIMIT_MM = 5.0
TURN_LIMIT_DEG = 25.0


class SceneCamera:
    """Offscreen renderer for named cameras of a decorated cell."""

    def __init__(
        self, cell: PandaCell, width: int, height: int, *, forces: bool, still: bool = False
    ) -> None:
        self._cell = cell
        self._option = mujoco.MjvOption()
        if forces:
            show_contacts(self._option)
            vis = cell.model.vis
            vis.map.force = 0.02  # metres per newton, times the scale of the scene
            vis.scale.forcewidth = 0.012
            vis.scale.contactwidth = 0.02
            vis.scale.contactheight = 0.01
        if not still:
            # Without a GPU the shadow map dominates the cost of a frame.
            cell.model.vis.quality.shadowsize = 2048
        cell.model.vis.global_.offwidth = max(width, cell.model.vis.global_.offwidth)
        cell.model.vis.global_.offheight = max(height, cell.model.vis.global_.offheight)
        self._renderer = mujoco.Renderer(cell.model, height, width)

    def render(self, camera: str) -> Image:
        self._renderer.update_scene(self._cell.data, camera=camera, scene_option=self._option)
        pixels: Image = self._renderer.render()
        return pixels.copy()

    def close(self) -> None:
        self._renderer.close()


def render_still(
    config: ManipulationConfig,
    path: Path,
    camera: str = "overview",
    time_s: float = 0.0,
    size: tuple[int, int] = (1600, 1000),
    *,
    forces: bool = False,
) -> None:
    """Save the cell as it looks at one instant of the task."""
    cell = PandaCell(config, visuals=True)
    if time_s > 0:
        with contextlib.suppress(EpisodeInterruptedError):
            run_manipulation(config, cell, lambda: cell.time_s < time_s)
    # Twice the size and averaged: MuJoCo's own multisampling leaves jagged shadows.
    view = SceneCamera(cell, 2 * size[0], 2 * size[1], forces=forces, still=True)
    try:
        pixels = view.render(camera).astype(np.uint16)
    finally:
        view.close()
    halved = pixels.reshape(size[1], 2, size[0], 2, 3).mean(axis=(1, 3))
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, halved.astype(np.uint8))


def render_video(
    config: ManipulationConfig,
    path: Path,
    camera: str = "task",
    side_camera: str = "gripper",
    turning: bool = False,
) -> ManipulationResult:
    """Run the task once and save an annotated video of it.

    ``turning`` plots the object's angle in the hand in place of its displacement.
    """
    cell = PandaCell(config, visuals=True)
    main = SceneCamera(cell, *MAIN_SIZE, forces=True)
    side = SceneCamera(cell, *SIDE_SIZE, forces=True)
    frames: list[tuple[Image, Image]] = []
    every = round(1 / FRAMES_PER_S / cell.timestep_s)
    step = 0

    def on_step() -> bool:
        nonlocal step
        if step % every == 0:
            frames.append((main.render(camera), side.render(side_camera)))
        step += 1
        return True

    try:
        result = run_manipulation(config, cell, on_step)
    finally:
        main.close()
        side.close()
    if result.trace is None:
        raise ValueError(f"the task cannot be planned: {result.detail}")
    plots = _Plots(result, (SIDE_SIZE[0], MAIN_SIZE[1] - SIDE_SIZE[1]), turning)
    images = (
        np.hstack([left, np.vstack([right, plots.at(index * every)])])
        for index, (left, right) in enumerate(frames)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = MAIN_SIZE[0] + SIDE_SIZE[0], MAIN_SIZE[1]
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(1 / (every * cell.timestep_s)), "-i", "-",
        "-c:v", "libx264", "-crf", "24", "-preset", "slow", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]  # fmt: skip
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        for image in images:
            encoder.stdin.write(image.tobytes())
    if encoder.returncode:
        raise RuntimeError(f"ffmpeg failed with code {encoder.returncode}")
    return result


def in_hand_displacement_mm(trace: Trace) -> NDArray[np.float64]:
    """Slip in the pad plane since the lift began; NaN unless the object is carried."""
    offset = trace["truth/object_in_gripper_m"][:, 1:]
    carried = np.isin(trace["phase"], [*CARRY, Stage.PLACE])
    shift = np.full(offset.shape[0], np.nan)
    if carried.any():
        start = offset[int(np.flatnonzero(carried)[0])]
        shift[carried] = np.linalg.norm(offset[carried] - start, axis=1) * 1e3
    return shift


def in_hand_turn_deg(trace: Trace) -> NDArray[np.float64]:
    """Angle about the closing axis since the lift began; NaN unless the object is carried."""
    matrices = trace["truth/object_rotation_in_gripper"].reshape(-1, 3, 3)
    carried = np.isin(trace["phase"], [*CARRY, Stage.PLACE])
    turn = np.full(len(matrices), np.nan)
    if carried.any():
        angle = np.unwrap(np.arctan2(matrices[carried, 2, 1], matrices[carried, 1, 1]))
        turn[carried] = np.degrees(np.abs(angle - angle[0]))
    return turn


class _Plots:
    """Two plots drawn once; each frame shows them up to its own time."""

    def __init__(
        self, result: ManipulationResult, size: tuple[int, int], turning: bool = False
    ) -> None:
        assert result.trace is not None
        trace = result.trace
        self._steps = trace["phase"].size
        self._empty, boxes = _draw(result.config, trace, size, curves=False, turning=turning)
        self._full, _ = _draw(result.config, trace, size, curves=True, turning=turning)
        self._left, self._right = boxes[0][0], boxes[0][1]
        self._rows = [slice(round(top), round(bottom)) for _, _, top, bottom in boxes]

    def at(self, step: int) -> Image:
        share = min(1.0, step / max(1, self._steps - 1))
        cut = round(self._left + share * (self._right - self._left))
        image = self._empty.copy()
        image[:, :cut] = self._full[:, :cut]
        for rows in self._rows:
            image[rows, cut] = 150
        return image


def _draw(
    config: ManipulationConfig,
    trace: Trace,
    size: tuple[int, int],
    *,
    curves: bool,
    turning: bool = False,
) -> tuple[Image, list[tuple[float, float, float, float]]]:
    """The plots as pixels, and each plot's left, right, top and bottom pixel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from tactile_intelligence.studies.figures import BLUE, INK, MUTED, style

    dpi = 100
    figure, (force, slip) = plt.subplots(
        2, 1, figsize=(size[0] / dpi, size[1] / dpi), dpi=dpi, sharex=True
    )
    time, target = trace["time_s"], config.episode.controller.target_force_n
    normal = trace["truth/pad_normal_n"].mean(axis=1)
    if turning:
        title, threshold = "Object angle in the hand (degrees)", math.degrees(SLIP_ROTATION_RAD)
        shift, name, limit = in_hand_turn_deg(trace), "allowed ", TURN_LIMIT_DEG
    else:
        title, threshold = "Object displacement in the hand (mm)", SLIP_DISPLACEMENT_M * 1e3
        shift, name, limit = in_hand_displacement_mm(trace), "slip limit ", PLOT_LIMIT_MM
    shift = np.minimum(shift, 1.2 * limit)
    controller = "C1 closed loop" if config.episode.controller.kind == "c1_force" else "C0 fixed"
    style(force, f"Grip force per finger (N), {controller}", "", "")
    style(slip, title, "time (s)", "")
    force.axhline(target, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    force.text(time[-1], target, "target ", ha="right", va="bottom", fontsize=8, color=INK)
    slip.axhline(threshold, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    slip.text(time[-1], threshold, name, ha="right", va="bottom", fontsize=8, color=INK)
    if curves:
        force.plot(time, normal, color=BLUE, linewidth=2)
        slip.plot(time, shift, color=BLUE, linewidth=2)
    force.set_ylim(0, 1.35 * max(target, float(normal.max())))
    # The same scale for every turning object, so that videos can stand side by side.
    slip.set_ylim(-0.1, limit if turning or np.nanmax(shift) > threshold else 1.5 * threshold)
    force.set_xlim(time[0], time[-1])
    figure.tight_layout()
    canvas = FigureCanvasAgg(figure)
    canvas.draw()  # type: ignore[no-untyped-call]
    rgba = np.asarray(canvas.buffer_rgba())  # type: ignore[no-untyped-call]
    pixels: Image = rgba[..., :3].copy()
    extents = [axes.get_window_extent() for axes in (force, slip)]
    plt.close(figure)
    # Matplotlib counts rows from the bottom.
    return pixels, [(b.x0, b.x1, size[1] - b.y1, size[1] - b.y0) for b in extents]
