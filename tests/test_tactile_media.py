"""What the detector video shows must be what an online detector would have said."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tactile_intelligence.config import load_config
from tactile_intelligence.detection.detectors import DetectorDesign, ShearDistribution
from tactile_intelligence.experiments.sequence import Phase
from tactile_intelligence.experiments.tactile_episodes import TactileEpisode, record_episode
from tactile_intelligence.tactile_media import TactilePanel, run_detector

DESIGN = DetectorDesign(ShearDistribution(), "exponential 5 ms", 0.8)


@pytest.fixture(scope="module")
def slipping() -> TactileEpisode:
    return record_episode(load_config(Path("configs/tactile/gross_slip.toml")))


def test_detector_speaks_only_while_carrying_and_finds_the_slip(slipping: TactileEpisode) -> None:
    found = run_detector(slipping, "D3", DESIGN)
    phase = slipping.trace["phase"]
    assert np.isnan(found.score[phase < Phase.LIFT]).all()
    assert np.isfinite(found.score[(phase == Phase.LIFT) | (phase == Phase.HOLD)]).all()
    assert found.alarm.any()


def test_panel_separates_detector_and_truth(slipping: TactileEpisode) -> None:
    pytest.importorskip("matplotlib").use("Agg")
    found = run_detector(slipping, "D3", DESIGN)
    panel = TactilePanel(slipping, scene=False, detector=found)
    at = float(slipping.trace["time_s"][np.flatnonzero(found.alarm)[0]])
    panel.show(at)
    titles = [axes.get_title(loc="left") for axes in panel.figure.axes]
    assert any(t.startswith("Detector output: D3") for t in titles)
    assert any("SLIP ALARM" in text.get_text() for text in panel.figure.texts)
    assert panel.pixels().shape == (720, 1280, 3)
