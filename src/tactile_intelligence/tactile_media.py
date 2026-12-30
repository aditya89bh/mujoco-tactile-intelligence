"""What a fingertip feels, live or as a video, next to what the simulator knows.

The two never share a panel. "Observation" is the frame a controller would receive.
"Simulation truth" is privileged: contact states, slip and object motion. Videos need
matplotlib and an ``ffmpeg`` executable; the live window needs a display.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.analysis.slip_labels import SlipState
from tactile_intelligence.analysis.tactile import estimate_contact
from tactile_intelligence.config import ExperimentConfig
from tactile_intelligence.environments.base import GraspEnvironment
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.experiments.sequence import Phase
from tactile_intelligence.experiments.tactile_episodes import TactileEpisode, record_episode
from tactile_intelligence.experiments.trace import Trace

Image = NDArray[np.uint8]

FRAMES_PER_S = 20
SIZE = (1280, 720)
SCENE_SIZE = (440, 440)
DPI = 100
SLIDING_M_S = 0.05e-3
SLID_M = 10e-6
STATES = ("no contact", "sticks", "has slid, rests", "slides now")
ARROW, CENTRE = "#191919", "#f47230"
STATE_COLOURS = ("#f1f1f1", "#257de0", "#f9c0a0", "#f47230")


def contact_states(trace: Trace) -> NDArray[np.int64]:
    """Index into ``STATES`` for every row and taxel of the left fingertip. Privileged."""
    carried = np.isin(trace["phase"], (Phase.LIFT, Phase.HOLD))
    slip = trace["truth/taxel_slip_m"][:, 0]
    path = np.linalg.norm(slip - slip[int(np.flatnonzero(carried)[0])], axis=2)
    states: NDArray[np.int64] = np.where(path >= SLID_M, 2, 1)
    states[~carried] = 1
    states[trace["truth/taxel_slip_speed_m_s"][:, 0] >= SLIDING_M_S] = 3
    states[trace["truth/taxel_normal_n"][:, 0] <= 1e-6] = 0
    return states


class TactilePanel:
    """One fingertip: pressure map with shear, contact states, and curves over time."""

    def __init__(self, episode: TactileEpisode, *, scene: bool) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        from tactile_intelligence.studies.figures import BLUE, INK, MUTED, ORANGE, style

        trace = episode.trace
        self._time = trace["time_s"]
        config = episode.result.config
        assert config.fingertip is not None
        n = config.fingertip.taxels
        self._shape = (n, n)
        half = config.gripper.pad_half_size_m[1] * 1e3
        self._area = (2 * half * 1e-3 / n) ** 2
        axis = (np.arange(n) - (n - 1) / 2) * 2 * half / n
        self._grid = np.meshgrid(axis, axis, indexing="ij")

        # The left fingertip. Its forces act on the object.
        self._normal = trace["obs/tactile_normal_n"][:, 0]
        self._shear = trace["obs/tactile_shear_n"][:, 0]
        carried = np.isin(trace["phase"], (Phase.LIFT, Phase.HOLD))
        first = int(np.flatnonzero(carried)[0])
        self._states = contact_states(trace)
        offset = trace["truth/object_in_gripper_m"][:, 1:]
        moved = np.linalg.norm(offset - offset[first], axis=1) * 1e3
        moved[~carried] = np.nan
        self._labels = trace["label/object_state"]
        centres = self._normal @ np.column_stack([a.ravel() for a in self._grid])
        total = self._normal.sum(axis=1, keepdims=True)
        self._centre = np.where(total > 0.2, centres / np.maximum(total, 1e-9), np.nan)

        self.figure = plt.figure(figsize=(SIZE[0] / DPI, SIZE[1] / DPI), dpi=DPI)
        left = SCENE_SIZE[0] / SIZE[0] if scene else 0.0
        width = (1 - left) / 2
        top, height = 0.42, 0.44
        observed = self.figure.add_axes((left + 0.04, top, width - 0.075, height))
        truth = self.figure.add_axes((left + width + 0.03, top, width - 0.075, height))
        for x, text, colour in (
            (left + 0.04, "OBSERVATION: what the sensor reports", BLUE),
            (left + width + 0.03, "SIMULATION TRUTH: never sent to a controller", ORANGE),
        ):
            self.figure.text(x, 0.95, text, fontsize=9, color=INK, weight="bold")
            self.figure.add_artist(
                Line2D([x, x + width - 0.075], [0.935, 0.935], color=colour, linewidth=2)
            )
        extent = (-half, half, -half, half)
        pressure = self._normal / self._area * 1e-3
        self._pressure = observed.imshow(
            np.zeros(self._shape), origin="lower", extent=extent, cmap="Blues",
            vmin=0, vmax=float(np.quantile(pressure.max(axis=1), 0.98)),
        )  # fmt: skip
        bar = self.figure.colorbar(self._pressure, ax=observed, fraction=0.046, pad=0.03)
        bar.set_label("pressure estimate (kPa)", fontsize=8, color=MUTED)
        bar.ax.tick_params(labelsize=7, colors=MUTED, length=0)
        largest = max(1e-6, float(np.linalg.norm(self._shear, axis=2).max()))
        self._arrows = observed.quiver(
            *self._grid, np.zeros(self._shape), np.zeros(self._shape), color=INK,
            scale=largest / 2.6, scale_units="xy", angles="xy", width=0.006,
        )  # fmt: skip
        (self._trail,) = observed.plot([], [], color=ORANGE, linewidth=1.5)
        (self._point,) = observed.plot([], [], "o", color=ORANGE, markersize=8, mec="white")
        colours = ListedColormap(STATE_COLOURS)
        self._map = truth.imshow(
            np.zeros(self._shape), origin="lower", extent=extent, cmap=colours, vmin=0, vmax=3
        )
        truth.legend(
            handles=[
                Patch(facecolor=c, edgecolor=MUTED, linewidth=0.5, label=s)
                for c, s in zip(STATE_COLOURS, STATES, strict=True)
            ],
            loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=2, frameon=False, fontsize=8,
        )  # fmt: skip
        style(observed, "Pressure, shear arrows, centre of pressure", "pad y (mm)", "pad z (mm)")
        style(truth, "", "", "")
        for axes in (observed, truth):
            axes.grid(visible=False)
        self._title = truth.set_title("", loc="left", fontsize=10, color=INK)

        bottom = (0.05, 0.085, 0.42, 0.2), (0.545, 0.085, 0.43, 0.2)
        load = self.figure.add_axes(bottom[0])
        motion = self.figure.add_axes(bottom[1])
        style(load, "Observed total normal and shear force (N)", "time (s)", "")
        style(motion, "True object displacement in the hand (mm)", "time (s)", "")
        shear = np.linalg.norm(self._shear.sum(axis=1), axis=1)
        self._curves = [
            (load.plot([], [], color=BLUE, linewidth=2, label="normal")[0], total[:, 0]),
            (load.plot([], [], color=ORANGE, linewidth=2, label="shear")[0], shear),
            (motion.plot([], [], color=BLUE, linewidth=2)[0], moved),
        ]
        load.set_ylim(0, 1.25 * float(np.quantile(total, 0.99)))
        load.legend(frameon=False, fontsize=8, ncols=2, loc="lower right")
        motion.set_ylim(0, min(3.0, max(0.2, 1.2 * float(np.nanmax(moved)))))
        for state, text in ((SlipState.GROSS, "gross slip"),):
            when = episode.onset_s(state)
            if when is not None:
                motion.axvline(when, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
                motion.text(
                    when, motion.get_ylim()[1], f" {text}", fontsize=8, color=INK, va="top"
                )
        for axes in (load, motion):
            axes.set_xlim(self._time[0], self._time[-1])
        self._clock = self.figure.text(0.05, 0.325, "", fontsize=9, color=INK)

    def show(self, time_s: float) -> None:
        """Draw the state at one instant."""
        row = min(int(np.searchsorted(self._time, time_s)), len(self._time) - 1)
        # Images run over (z, y): rows are z.
        pressure = self._normal[row].reshape(self._shape) / self._area * 1e-3
        self._pressure.set_data(pressure.T)
        shear = self._shear[row].reshape(*self._shape, 2)
        self._arrows.set_UVC(shear[..., 0], shear[..., 1])
        recent = self._centre[max(0, row - 100) : row + 1]
        self._trail.set_data(recent[:, 0], recent[:, 1])
        self._point.set_data(recent[-1:, 0], recent[-1:, 1])
        states = self._states[row]
        self._map.set_data(states.reshape(self._shape).T)
        loaded = max(1, int((states > 0).sum()))
        name = SlipState(int(self._labels[row])).name.lower().replace("_", " ")
        slid = 100 * float((states >= 2).sum()) / loaded
        self._title.set_text(f"Contact states: {slid:.0f} % have slid. Label: {name}")
        for line, values in self._curves:
            line.set_data(self._time[: row + 1], values[: row + 1])
        self._clock.set_text(f"t = {self._time[row]:.2f} s")

    def pixels(self) -> Image:
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        canvas = FigureCanvasAgg(self.figure)
        canvas.draw()  # type: ignore[no-untyped-call]
        rgba: Any = np.asarray(canvas.buffer_rgba())  # type: ignore[no-untyped-call]
        image: Image = rgba[..., :3].copy()
        return image


def render_video(config: ExperimentConfig, path: Path, slowdown: float = 4.0) -> TactileEpisode:
    """Run a bench episode once and save it, slowed down, with both sides of the panel."""
    import matplotlib

    matplotlib.use("Agg")
    bench = GripperBench(config)
    renderer = mujoco.Renderer(bench.model, SCENE_SIZE[1], SCENE_SIZE[0])
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 0.24, 90, -12
    every = max(1, round(1 / FRAMES_PER_S / slowdown / bench.timestep_s))
    scenes: list[tuple[float, Image]] = []
    step = 0

    def on_step(_: GraspEnvironment) -> None:
        nonlocal step
        if step % every == 0:
            camera.lookat = bench.data.body("carriage").xpos
            renderer.update_scene(bench.data, camera=camera)
            scenes.append((bench.time_s, renderer.render().copy()))
        step += 1

    try:
        episode = record_episode(config, environment=bench, on_step=on_step)
    finally:
        renderer.close()
    panel = TactilePanel(episode, scene=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE[0]}x{SIZE[1]}",
        "-r", str(FRAMES_PER_S), "-i", "-",
        "-c:v", "libx264", "-crf", "24", "-preset", "slow", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ]  # fmt: skip
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        for time_s, scene in scenes:
            encoder.stdin.write(_compose(panel, time_s, scene).tobytes())
    if encoder.returncode:
        raise RuntimeError(f"ffmpeg failed with code {encoder.returncode}")
    return episode


def _compose(panel: TactilePanel, time_s: float, scene: Image) -> Image:
    panel.show(time_s)
    image = panel.pixels()
    image[: SCENE_SIZE[1], : SCENE_SIZE[0]] = scene
    return image


def watch(config: ExperimentConfig, refresh_hz: float = 20.0) -> TactileEpisode:
    """Live pressure maps of both fingertips while the episode is being simulated.

    Shows observations only. Needs a display; the simulation waits for the drawing.
    """
    # Not studies.figures: importing it selects a backend without windows.
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    artists: list[tuple[Any, Any, Any]] = []
    every = max(1, round(1 / refresh_hz / config.solver.timestep_s))
    step = 0

    def on_step(env: GraspEnvironment) -> None:
        nonlocal step
        step += 1
        frames = env.observe().tactile
        if step % every or frames is None:
            return
        if not artists:
            for axis, frame, name in zip(axes, frames, ("left", "right"), strict=True):
                n = round(len(frame.normal_n) ** 0.5)
                y, z = frame.positions_m.T * 1e3
                edge = float(y.max()) * n / (n - 1)
                image = axis.imshow(
                    np.zeros((n, n)), origin="lower", extent=(-edge, edge, -edge, edge),
                    cmap="Blues", vmin=0, vmax=1,
                )  # fmt: skip
                arrows = axis.quiver(
                    y, z, y * 0, z * 0, color=ARROW, scale=0.1, scale_units="xy", angles="xy"
                )
                (point,) = axis.plot([], [], "o", color=CENTRE, mec="white")
                axis.set_title(f"{name} fingertip, pressure estimate (kPa)", loc="left")
                figure.colorbar(image, ax=axis)
                artists.append((image, arrows, point))
        for (image, arrows, point), frame in zip(artists, frames, strict=True):
            estimate = estimate_contact(frame)
            n = round(len(frame.normal_n) ** 0.5)
            pressure = estimate.pressure_pa.reshape(n, n).T * 1e-3
            image.set_data(pressure)
            image.set_clim(0, max(image.get_clim()[1], float(pressure.max())))
            arrows.set_UVC(*frame.shear_n.T)
            point.set_data(*(estimate.centre_m[:, None] * 1e3))
        figure.suptitle(f"observation at t = {frames[0].time_s:.2f} s")
        plt.pause(0.001)

    return record_episode(config, on_step=on_step)
