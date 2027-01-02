"""Two grip controllers on the same scenario, side by side, as a video.

Above, for each: the grasp, and the pressure and shear that its sensor reports. Below: grip
force against the true need, and the object's motion as a share of what is allowed. Needs
matplotlib and an ``ffmpeg`` executable.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from tactile_intelligence.config import ExperimentConfig
from tactile_intelligence.experiments.adaptive_episodes import AdaptiveResult, run_adaptive
from tactile_intelligence.experiments.adaptive_scenarios import SEQUENCE, needed_over_time
from tactile_intelligence.experiments.metrics import SLIP_DISPLACEMENT_M, SLIP_ROTATION_RAD
from tactile_intelligence.interfaces import FloatArray, GripController, Observation
from tactile_intelligence.tactile_media import DPI, FRAMES_PER_S, SIZE, Image

SCENE = (380, 330)
LIFT_S = SEQUENCE.settle_s + SEQUENCE.grasp_s


@dataclass
class Shown:
    name: str
    result: AdaptiveResult
    scenes: list[Image]
    normal: list[FloatArray]
    shear: list[FloatArray]


def used_share(result: AdaptiveResult) -> FloatArray:
    """Motion of the object over what is allowed; above 1 the grasp has failed."""
    series = result.series
    return np.maximum(
        series["shift_m"] / SLIP_DISPLACEMENT_M, series["turn_rad"] / SLIP_ROTATION_RAD
    )


Watch = Callable[[Any, Observation, float], None]
Play = Callable[[GripController, Watch], AdaptiveResult]


def record(
    name: str,
    config: ExperimentConfig,
    made: GripController,
    slowdown: float,
    play: Play | None = None,
    view: tuple[float, float] = (0.24, 90),
) -> Shown:
    """One episode with a rendered scene for every video frame from the lift on.

    ``play`` runs it, by default on the bench of Phase 05. ``view``: distance and azimuth.
    """
    renderer: mujoco.Renderer | None = None
    camera = mujoco.MjvCamera()
    (camera.distance, camera.azimuth), camera.elevation = view, -12
    every = round(1 / FRAMES_PER_S / slowdown / config.controller.period_s)
    scenes: list[Image] = []
    normal: list[FloatArray] = []
    shear: list[FloatArray] = []
    count = 0

    def watch(env: Any, seen: Observation, time_s: float) -> None:
        nonlocal count, renderer
        if time_s < LIFT_S - 1e-9:
            return
        if renderer is None:
            renderer = mujoco.Renderer(env.model, SCENE[1], SCENE[0])
        if count % every == 0 and seen.tactile is not None:
            camera.lookat = env.data.body("carriage").xpos
            renderer.update_scene(env.data, camera=camera)
            scenes.append(renderer.render().copy())
            normal.append(seen.tactile[0].normal_n.copy())
            shear.append(seen.tactile[0].shear_n.copy())
        count += 1

    try:
        if play is None:
            result = run_adaptive(config, made, on_control=watch)
        else:
            result = play(made, watch)
    finally:
        if renderer is not None:
            renderer.close()
    return Shown(name, result, scenes, normal, shear)


def compare_video(
    config: ExperimentConfig,
    controllers: list[tuple[str, GripController]],
    path: Path,
    slowdown: float = 4.0,
    play: Play | None = None,
    needs: tuple[FloatArray, FloatArray] | None = None,
    view: tuple[float, float] = (0.24, 90),
) -> list[AdaptiveResult]:
    """Run two controllers and save them next to each other. Returns both results."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.lines import Line2D

    from tactile_intelligence.studies.figures import AXIS, BLUE, GRID, INK, MUTED, ORANGE, style

    shown = [record(name, config, made, slowdown, play, view) for name, made in controllers]
    frames = max(len(s.scenes) for s in shown)
    step = 1 / FRAMES_PER_S / slowdown
    figure = plt.figure(figsize=(SIZE[0] / DPI, SIZE[1] / DPI), dpi=DPI)
    canvas = FigureCanvasAgg(figure)
    colours = (BLUE, ORANGE)
    side = round(len(shown[0].normal[0]) ** 0.5)
    half = config.gripper.pad_half_size_m[1] * 1e3
    axis = (np.arange(side) - (side - 1) / 2) * 2 * half / side
    grid = np.meshgrid(axis, axis, indexing="ij")
    top = max(float(np.max(s.normal)) for s in shown)
    pull = max(float(np.linalg.norm(np.array(s.shear), axis=2).max()) for s in shown)
    drawn: list[tuple[Any, Any, Any, Any]] = []
    for k, (one, colour) in enumerate(zip(shown, colours, strict=True)):
        left = 0.02 + 0.5 * k
        figure.text(left, 0.955, one.name, fontsize=11, color=INK, weight="bold")
        figure.add_artist(Line2D([left, left + 0.46], [0.94, 0.94], color=colour, linewidth=3))
        scene = figure.add_axes((left, 0.44, SCENE[0] / SIZE[0] * 0.95, 0.47))
        scene.axis("off")
        picture = scene.imshow(one.scenes[0])
        patch = figure.add_axes((left + 0.31, 0.53, 0.155, 0.31))
        pressure = patch.imshow(
            np.zeros((side, side)), origin="lower", extent=(-half, half, -half, half),
            cmap="Blues", vmin=0, vmax=0.9 * top,
        )  # fmt: skip
        arrows = patch.quiver(
            *grid, np.zeros((side, side)), np.zeros((side, side)), color=INK,
            scale=pull / 3.0, scale_units="xy", angles="xy", width=0.008,
        )  # fmt: skip
        style(patch, "Reported pressure and shear", "pad y (mm)", "")
        patch.grid(visible=False)
        verdict = figure.text(left + 0.31, 0.445, "", fontsize=10, color=INK, weight="bold")
        drawn.append((picture, pressure, arrows, verdict))
    force = figure.add_axes((0.05, 0.085, 0.42, 0.27))
    motion = figure.add_axes((0.55, 0.085, 0.42, 0.27))
    time, need = needs or needed_over_time(config)
    force.fill_between(time, need, color=GRID, linewidth=0, label="true need")
    lines = []
    for one, colour in zip(shown, colours, strict=True):
        series = one.result.series
        (a,) = force.plot([], [], color=colour, linewidth=2, label=one.name)
        (b,) = motion.plot([], [], color=colour, linewidth=2)
        lines.append((a, b, series["time_s"], series["force_n"], used_share(one.result)))
    style(force, "Grip force (N per finger)", "time since the lift (s)", "")
    style(motion, "Motion in the hand, as a share of the limit", "time since the lift (s)", "")
    highest = max(float(s.result.series["force_n"].max()) for s in shown)
    force.set_ylim(0, 1.25 * max(highest, float(need.max())))
    force.legend(frameon=False, fontsize=8, ncols=3, loc="upper left", labelcolor=INK)
    motion.set_ylim(0, 2)
    motion.axhline(1, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    for axes in (force, motion):
        axes.set_xlim(0, float(time[-1]))
        axes.spines["bottom"].set_color(AXIS)
    clock = figure.text(0.05, 0.4, "", fontsize=9, color=INK)

    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FRAMES_PER_S), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", str(path),
    ]  # fmt: skip
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        assert process.stdin is not None
        for frame in range(frames):
            now = frame * step
            for one, (picture, pressure, arrows, verdict), line in zip(
                shown, drawn, lines, strict=True
            ):
                at = min(frame, len(one.scenes) - 1)
                picture.set_data(one.scenes[at])
                pressure.set_data(one.normal[at].reshape(side, side).T)
                shear = one.shear[at].reshape(side, side, 2)
                arrows.set_UVC(shear[..., 0], shear[..., 1])
                until = int(np.searchsorted(line[2], now + 1e-9, side="right"))
                line[0].set_data(line[2][:until], line[3][:until])
                line[1].set_data(line[2][:until], np.minimum(line[4][:until], 2.0))
                text = "holds" if (line[4][:until] <= 1).all() else "moved too far"
                if frame >= len(one.scenes) and one.result.outcome["dropped"]:
                    text = "lost"
                verdict.set_text(text)
            clock.set_text(f"t = {now:.2f} s, {slowdown:g} times slowed")
            canvas.draw()  # type: ignore[no-untyped-call]
            rgba: Any = np.asarray(canvas.buffer_rgba())  # type: ignore[no-untyped-call]
            process.stdin.write(rgba[..., :3].tobytes())
    plt.close(figure)
    if process.returncode:
        raise RuntimeError("ffmpeg failed")
    return [s.result for s in shown]
