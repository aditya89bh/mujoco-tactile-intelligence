"""Scoring of detectors on samples and on events, as fixed in docs/detector_evaluation_protocol.md.

Scores and events only; nothing here knows how a score was made.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from tactile_intelligence.detection.detectors import Alarm
from tactile_intelligence.interfaces import FloatArray

HORIZON_S = 0.1
WINDOW_S = 0.5
REQUIRED_LEAD_S = 0.05
MAX_FALSE_ALARMS_PER_MIN = 2.0

BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class Truth:
    """What the evaluation needs to know about one episode. Times in seconds; NaN if absent."""

    start_s: float
    until_s: float
    gross_s: float
    near_limit_s: float
    failure_s: float
    # When the true friction utilisation was at least 0.8. Privileged, from forces.
    near_limit: tuple[tuple[float, float], ...] = ()

    def is_near_limit(self, time_s: float) -> bool:
        return any(a - 1e-9 <= time_s <= b + 1e-9 for a, b in self.near_limit)

    @property
    def slips(self) -> bool:
        return bool(np.isfinite(self.gross_s))

    @property
    def warnable(self) -> bool:
        return self.slips and self.gross_s - self.near_limit_s >= REQUIRED_LEAD_S - 1e-9

    @property
    def quiet_s(self) -> float:
        """Time in which any alarm is false."""
        end = self.gross_s - WINDOW_S if self.slips else self.until_s
        return max(0.0, end - self.start_s)


class EventClass(StrEnum):
    IN_TIME = "warned in time"
    LATE = "warned late"
    AFTER = "detected after onset"
    MISSED = "missed"


@dataclass(frozen=True)
class EpisodeScore:
    event: EventClass | None  # None without gross slip
    lead_s: float  # alarm to gross slip; negative after onset; NaN if missed
    false_alarms: tuple[float, ...]
    # Those of them raised far from the friction limit.
    unjustified: int


def score_alarms(
    starts_s: Sequence[float], truth: Truth, required_s: float = REQUIRED_LEAD_S
) -> EpisodeScore:
    """Sort the alarms of one episode. The first one inside the window decides."""
    tiny = 1e-9
    seen = [t for t in starts_s if truth.start_s - tiny <= t <= truth.until_s + tiny]
    if not truth.slips:
        return EpisodeScore(None, float("nan"), tuple(seen), _far(seen, truth))
    opening = truth.gross_s - WINDOW_S
    early = tuple(t for t in seen if t < opening - tiny)
    inside = [t for t in seen if t >= opening - tiny]
    if not inside:
        return EpisodeScore(EventClass.MISSED, float("nan"), early, _far(early, truth))
    lead = truth.gross_s - inside[0]
    if lead >= required_s - tiny:
        kind = EventClass.IN_TIME
    else:
        kind = EventClass.LATE if lead > tiny else EventClass.AFTER
    return EpisodeScore(kind, lead, early, _far(early, truth))


def _far(times_s: Sequence[float], truth: Truth) -> int:
    return sum(not truth.is_near_limit(t) for t in times_s)


def alarm_starts(
    scores: FloatArray, thresholds: FloatArray, first_s: float, sample_s: float = 0.002
) -> list[list[list[float]]]:
    """Alarm times for every threshold and episode from scores shaped (episodes, samples)."""
    alarm = Alarm(thresholds[:, None], sample_s)
    found: list[list[list[float]]] = [[[] for _ in scores] for _ in thresholds]
    for step in range(scores.shape[1]):
        _, starts = alarm.update(scores[None, :, step])
        if starts.any():
            for which, episode in np.argwhere(starts).tolist():
                found[which][episode].append(first_s + step * sample_s)
    return found


def false_alarm_rate(
    scored: Sequence[EpisodeScore], truths: Sequence[Truth], *, unjustified: bool = False
) -> float:
    """False alarms per minute of time in which any alarm is false."""
    quiet = sum(t.quiet_s for t in truths)
    count = sum(s.unjustified if unjustified else len(s.false_alarms) for s in scored)
    return 60 * count / quiet if quiet > 0 else 0.0


def share_in_time(scored: Sequence[EpisodeScore]) -> float:
    events = [s for s in scored if s.event is not None]
    if not events:
        return float("nan")
    return sum(s.event is EventClass.IN_TIME for s in events) / len(events)


def choose_threshold(
    scores: FloatArray,
    truths: Sequence[Truth],
    first_s: float,
    sample_s: float = 0.002,
    *,
    unjustified: bool = False,
) -> tuple[float, bool]:
    """The threshold rule of the protocol. Returns it and whether it meets the limit.

    Candidates are 150 quantiles of the scores in the scored time, dense at the top.
    ``unjustified`` counts only false alarms far from the friction limit: the "risk"
    operating point.
    """
    times = first_s + sample_s * np.arange(scores.shape[1])
    until = np.array([t.until_s for t in truths])
    values = scores[times[None] <= until[:, None]]
    candidates = np.unique(np.quantile(values, 1 - np.geomspace(1e-4, 0.7, 150)))
    candidates = candidates[candidates > 1e-9]
    if not candidates.size:
        return float("inf"), False
    results = []
    for threshold, found in zip(
        candidates, alarm_starts(scores, candidates, first_s, sample_s), strict=True
    ):
        scored = [score_alarms(s, t) for s, t in zip(found, truths, strict=True)]
        rate = false_alarm_rate(scored, truths, unjustified=unjustified)
        results.append((share_in_time(scored), float(threshold), rate))
    allowed = [r for r in results if r[2] <= MAX_FALSE_ALARMS_PER_MIN]
    if allowed:
        return max(allowed)[1], True
    return min(results, key=lambda r: (r[2], -r[1]))[1], False


@dataclass(frozen=True)
class Samples:
    """Scored samples of many episodes, flattened."""

    score: FloatArray
    positive: BoolArray
    episode: NDArray[np.intp]


def collect_samples(
    scores: FloatArray,
    truths: Sequence[Truth],
    first_s: float,
    sample_s: float = 0.002,
    *,
    visible_only: bool = False,
    every: int = 1,
) -> Samples:
    """``visible_only`` drops positive samples from before the grasp came near its limit,
    for which a sudden load may not have begun."""
    times = first_s + sample_s * np.arange(scores.shape[1])
    keep = np.stack([(times >= t.start_s - 1e-9) & (times <= t.until_s + 1e-9) for t in truths])
    positive = np.stack(
        [times >= (t.gross_s if t.slips else np.inf) - HORIZON_S - 1e-9 for t in truths]
    )
    if visible_only:
        hidden = np.stack([times < t.near_limit_s - 1e-9 for t in truths])
        keep &= ~(positive & hidden)
    keep &= np.arange(times.size) % every == 0
    episode = np.broadcast_to(np.arange(len(truths))[:, None], scores.shape)
    return Samples(scores[keep], positive[keep], episode[keep])


class RankedSamples:
    """Areas under the ROC and precision-recall curves, for any weighting of the episodes.

    Samples are sorted once; a resample of episodes only changes their weights. Equal
    scores form one point of the curve.
    """

    def __init__(self, samples: Samples) -> None:
        order = np.argsort(-samples.score, kind="stable")
        score = samples.score[order]
        self._positive = samples.positive[order].astype(np.float64)
        self._episode = samples.episode[order]
        self._last = np.append(np.flatnonzero(np.diff(score)), score.size - 1)
        self.threshold = score[self._last]
        self._episodes = int(samples.episode.max()) + 1

    def curve(self, weights: FloatArray | None = None) -> tuple[FloatArray, FloatArray]:
        """True and false positives at every distinct threshold, highest first."""
        weight = np.ones(self._episodes) if weights is None else weights
        each = weight[self._episode]
        hits = np.cumsum(each * self._positive)[self._last]
        return hits, np.cumsum(each)[self._last] - hits

    def areas(self, weights: FloatArray | None = None) -> tuple[float, float]:
        """(AUROC, average precision)."""
        hits, alarms = self.curve(weights)
        if hits[-1] <= 0 or alarms[-1] <= 0:
            return float("nan"), float("nan")
        before = np.concatenate([[0.0], hits[:-1]])
        gained = hits - before
        negatives = np.diff(alarms, prepend=0.0)
        roc = float((negatives * (before + 0.5 * gained)).sum() / (hits[-1] * alarms[-1]))
        precision = hits / np.maximum(hits + alarms, 1e-12)
        return roc, float((gained * precision).sum() / hits[-1])


def resample_weights(episodes: int, resamples: int = 2000, seed: int = 0) -> FloatArray:
    """How often each episode is drawn, (resamples, episodes)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(episodes, size=(resamples, episodes))
    counts = np.zeros((resamples, episodes))
    np.add.at(counts, (np.arange(resamples)[:, None], draws), 1.0)
    return counts


def interval(values: FloatArray) -> tuple[float, float]:
    """95 % percentile interval."""
    finite = values[np.isfinite(values)]
    if not finite.size:
        return float("nan"), float("nan")
    low, high = np.quantile(finite, [0.025, 0.975])
    return float(low), float(high)


def sample_rates(samples: Samples, threshold: float) -> dict[str, float]:
    """Precision, recall, F1 and false-positive rate of single samples at a threshold."""
    called = samples.score >= threshold
    tp = float((called & samples.positive).sum())
    fp = float((called & ~samples.positive).sum())
    fn = float((~called & samples.positive).sum())
    tn = float((~called & ~samples.positive).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "false_positive_rate": fp / max(fp + tn, 1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
