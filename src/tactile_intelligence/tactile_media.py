"""What a fingertip feels, live or as a video, next to what the simulator knows.

The two never share a panel. "Observation" is the frame a controller would receive.
"Simulation truth" is privileged: contact states, slip and object motion. Videos need
matplotlib and an ``ffmpeg`` executable; the live window needs a display.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.analysis.slip_labels import SlipState
from tactile_intelligence.analysis.tactile import estimate_contact
from tactile_intelligence.config import ExperimentConfig
from tactile_intelligence.detection.detectors import DetectorDesign, SlipDetector
from tactile_intelligence.environments.base import GraspEnvironment
from tactile_intelligence.environments.bench import GripperBench
from tactile_intelligence.experiments.metrics import SLIP_ROTATION_RAD
from tactile_intelligence.experiments.sequence import Phase
from tactile_intelligence.experiments.tactile_episodes import TactileEpisode, record_episode
from tactile_intelligence.experiments.trace import Trace
from tactile_intelligence.interfaces import (
    FingertipForce,
    Observation,
    TactileFrame,
    TactileSource,
)
from tactile_intelligence.simulation.taxels import taxel_grid

Image = NDArray[np.uint8]

FRAMES_PER_S = 20
SIZE = (1280, 720)
SCENE_SIZE = (440, 440)
DPI = 100
DETECTOR_PERIOD_S = 0.002  # the detectors were designed for this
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


def turned_angle(episode: TactileEpisode) -> NDArray[np.float64]:
    """Angle (rad) of the object about the closing axis since the lift, for every row."""
    every = round(len(episode.result.trace["time_s"]) / len(episode.trace["time_s"]))
    matrices = episode.result.trace["truth/object_rotation_in_gripper"][::every]
    matrices = matrices.reshape(-1, 3, 3)
    angle = np.unwrap(np.arctan2(matrices[:, 2, 1], matrices[:, 1, 1]))
    first = int(np.flatnonzero(episode.trace["phase"] == Phase.LIFT)[0])
    turned: NDArray[np.float64] = angle - angle[first]
    return turned


@dataclass(frozen=True)
class DetectorTrace:
    """What an online detector said during an episode. It saw reported frames only."""

    name: str
    threshold: float
    score: NDArray[np.float64]  # NaN before the lift
    alarm: NDArray[np.bool_]


def run_detector(episode: TactileEpisode, name: str, design: DetectorDesign) -> DetectorTrace:
    """Feed the reported frames of an episode to an online detector, in order."""
    trace, config = episode.trace, episode.result.config
    assert config.fingertip is not None
    places = taxel_grid(config.fingertip.taxels, config.gripper.pad_half_size_m[1:])
    row_s = float(trace["time_s"][1] - trace["time_s"][0])
    every = max(1, round(DETECTOR_PERIOD_S / row_s))
    detector = SlipDetector(design, every * row_s)
    rows = len(trace["time_s"])
    score, alarm = np.full(rows, np.nan), np.zeros(rows, dtype=np.bool_)
    for row in range(0, rows, every):
        phase = trace["phase"][row]
        if phase not in (Phase.SETTLE, Phase.GRASP, Phase.LIFT, Phase.HOLD):
            break
        frames = [
            TactileFrame(
                float(trace["time_s"][row]),
                TactileSource.TAXEL_ARRAY,
                places,
                1.0,
                trace["obs/tactile_normal_n"][row, f],
                trace["obs/tactile_shear_n"][row, f],
                trace["obs/tactile_valid"][row, f].astype(np.bool_),
            )
            for f in (0, 1)
        ]
        force = FingertipForce(0.0, (0.0, 0.0))
        found = detector.update(
            Observation(
                float(trace["time_s"][row]), 0.0, 0.0, force, force, (frames[0], frames[1])
            ),
            unloaded=phase == Phase.SETTLE,
            carrying=phase in (Phase.LIFT, Phase.HOLD),
        )
        if found is not None:
            score[row : row + every], alarm[row : row + every] = found.score, found.alarm
    return DetectorTrace(name, design.threshold, score, alarm)


class TactilePanel:
    """One fingertip: pressure map with shear, contact states, and curves over time."""

    def __init__(
        self,
        episode: TactileEpisode,
        *,
        scene: bool,
        detector: DetectorTrace | None = None,
        turning: bool = False,
    ) -> None:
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
        if turning:
            moved = np.degrees(np.abs(turned_angle(episode)))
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
        self._detector = detector
        observed_title = "Observed total normal and shear force (N)"
        if detector is not None:
            observed_title = f"Detector output: {detector.name}, score / threshold"
        style(load, observed_title, "time (s)", "")
        motion_title = "True object displacement in the hand (mm)"
        if turning:
            motion_title = "True turn of the object in the hand (degrees)"
        style(motion, motion_title, "time (s)", "")
        shear = np.linalg.norm(self._shear.sum(axis=1), axis=1)
        self._curves = [(motion.plot([], [], color=BLUE, linewidth=2)[0], moved)]
        if detector is None:
            self._curves += [
                (load.plot([], [], color=BLUE, linewidth=2, label="normal")[0], total[:, 0]),
                (load.plot([], [], color=ORANGE, linewidth=2, label="shear")[0], shear),
            ]
            load.set_ylim(0, 1.25 * float(np.quantile(total, 0.99)))
            load.legend(frameon=False, fontsize=8, ncols=2, loc="lower right")
        else:
            relative = detector.score / detector.threshold
            alarmed = np.where(detector.alarm, relative, np.nan)
            self._curves += [
                (load.plot([], [], color=BLUE, linewidth=1.5, label="score")[0], relative),
                (load.plot([], [], color=ORANGE, linewidth=3, label="alarm")[0], alarmed),
            ]
            load.axhline(1, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
            load.set_ylim(0, 1.6)
            load.legend(frameon=False, fontsize=8, ncols=2, loc="upper left")
        motion.set_ylim(0, min(3.0, max(0.2, 1.2 * float(np.nanmax(moved)))))
        if turning:
            motion.set_ylim(0, min(25.0, max(5.0, 1.2 * float(np.nanmax(moved)))))
            motion.axhline(np.degrees(SLIP_ROTATION_RAD), color=MUTED, linewidth=1)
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
        warned = self._detector is not None and bool(self._detector.alarm[row])
        self._clock.set_text(f"t = {self._time[row]:.2f} s" + ("   SLIP ALARM" * warned))

    def pixels(self) -> Image:
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        canvas = FigureCanvasAgg(self.figure)
        canvas.draw()  # type: ignore[no-untyped-call]
        rgba: Any = np.asarray(canvas.buffer_rgba())  # type: ignore[no-untyped-call]
        image: Image = rgba[..., :3].copy()
        return image


def render_video(
    config: ExperimentConfig,
    path: Path,
    slowdown: float = 4.0,
    detector: tuple[str, DetectorDesign] | None = None,
    turning: bool = False,
) -> TactileEpisode:
    """Run a bench episode once and save it, slowed down, with both sides of the panel.

    ``turning`` shows the object's angle in place of its displacement.
    """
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
    shown = None if detector is None else run_detector(episode, *detector)
    panel = TactilePanel(episode, scene=True, detector=shown, turning=turning)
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
