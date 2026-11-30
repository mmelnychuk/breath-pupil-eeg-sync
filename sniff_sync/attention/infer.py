"""Predict attention for a recording or for a live 10 hertz stream.

Each prediction uses the 30 seconds that end at that moment, and the next
prediction is one second later. A live caller keeps the predictions it has
already emitted. Extending the traces does not change them.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sniff_sync.attention.classify import (
    accuracy_report,
    causal_median_high,
    causal_thirds,
    session_median_high,
    session_thirds,
)
from sniff_sync.attention.constants import SAMPLE_RATE_HZ, STRIDE_SAMPLES
from sniff_sync.attention.preprocess import (
    align_attention,
    apply_channel_std,
    end_indices,
    find_attention_file,
    load_attention_csv,
    prepare_traces,
    traces_from_recording,
    window_features,
)


@dataclass
class AttentionResult:
    """Predictions, the two splits, and scores when labels were available."""

    time_seconds: np.ndarray
    prediction: np.ndarray
    median_high: np.ndarray
    third: np.ndarray
    median: float
    low_edge: float
    high_edge: float
    trained_on: str
    caveat: str
    scores: dict | None = None
    attention: np.ndarray | None = None
    source: str = ""

    @property
    def median_name(self):
        return np.where(self.median_high, "high", "low")


def _empty_result(trained_on, caveat, source):
    return AttentionResult(
        time_seconds=np.zeros(0, dtype=float),
        prediction=np.zeros(0, dtype=float),
        median_high=np.zeros(0, dtype=bool),
        third=np.zeros(0, dtype=int),
        median=float("nan"),
        low_edge=float("nan"),
        high_edge=float("nan"),
        trained_on=trained_on,
        caveat=caveat,
        scores=None,
        attention=None,
        source=source,
    )


class Predictor:
    """The bundled network, or a checkpoint passed in."""

    def __init__(self, checkpoint=None, session_directory=None):
        from sniff_sync.attention.model import load_checkpoint

        self.model, self.channel_std, self.metadata = load_checkpoint(
            checkpoint, session_directory=session_directory
        )
        self.trained_on = str(self.metadata.get("trained_on") or "simulated")
        self.caveat = str(self.metadata.get("caveat") or "")

    def predict_windows(self, features):
        from sniff_sync.attention.model import forward_numpy

        scaled = apply_channel_std(features, self.channel_std)
        return forward_numpy(self.model, scaled)

    def predict_traces(
        self,
        breathing,
        pupil,
        delta,
        alpha,
        attention=None,
        sample_rate_hz=SAMPLE_RATE_HZ,
        time_seconds=None,
        source="traces",
        causal=False,
    ):
        """Predict once a second from the first complete 30-second window.

        ``causal`` classes each prediction from the predictions so far. Leave
        it false for a finished recording, which is split on the whole session.
        """
        traces, grid = prepare_traces(
            breathing, pupil, delta, alpha, sample_rate_hz=sample_rate_hz, time_seconds=time_seconds
        )
        ends = end_indices(traces.shape[1], training_grid=False)
        features, ends = window_features(traces, ends=ends)
        if ends.size == 0:
            return _empty_result(self.trained_on, self.caveat, source)
        predicted = self.predict_windows(features)
        times = grid[ends]
        labels = None
        if attention is not None:
            labels = _attention_at_ends(
                attention,
                breathing,
                sample_rate_hz=sample_rate_hz,
                time_seconds=time_seconds,
                grid=grid,
                ends=ends,
            )
        return _pack(times, predicted, labels, self.trained_on, self.caveat, source, causal=causal)

    def predict_recording(self, session, pupil_path=None, pupil_offset=None, attention_path=None, channels=None):
        """Predict through a saved session directory."""
        loaded = traces_from_recording(
            session, pupil_path=pupil_path, pupil_offset=pupil_offset, channels=channels
        )
        label_path = Path(attention_path) if attention_path else find_attention_file(session)
        attention = None
        if label_path is not None:
            label_time, label_values = load_attention_csv(label_path)
            attention = align_attention(loaded["time_seconds"], label_time, label_values)
        return self.predict_traces(
            loaded["breathing"],
            loaded["pupil"],
            loaded["delta"],
            loaded["alpha"],
            attention=attention,
            sample_rate_hz=SAMPLE_RATE_HZ,
            time_seconds=loaded["time_seconds"],
            source=str(session),
            causal=False,
        )


class LivePredictor:
    """One new prediction per second, once 30 seconds are buffered.

    Predictions already emitted are kept. A later buffer does not recompute
    them, so a sample that has not arrived yet cannot change them.
    """

    def __init__(self, predictor=None, checkpoint=None, session_directory=None):
        self.predictor = predictor if predictor is not None else Predictor(checkpoint, session_directory=session_directory)
        self.times = []
        self.values = []
        self._last_time = None

    def reset(self):
        self.times = []
        self.values = []
        self._last_time = None

    def update(self, time_seconds, breathing, pupil, delta, alpha):
        """Consider the latest 10 hertz buffer and maybe append one prediction."""
        traces, grid = prepare_traces(
            breathing, pupil, delta, alpha, sample_rate_hz=SAMPLE_RATE_HZ, time_seconds=time_seconds
        )
        features, ends = window_features(traces, ends=end_indices(traces.shape[1], training_grid=False))
        if ends.size == 0:
            return self.result()
        stamps = grid[ends]
        period = STRIDE_SAMPLES / SAMPLE_RATE_HZ
        if self._last_time is None:
            keep = np.ones(ends.size, dtype=bool)
        else:
            keep = stamps >= self._last_time + period - 1e-6
        if not np.any(keep):
            return self.result()
        predicted = self.predictor.predict_windows(features[keep])
        for stamp, value in zip(stamps[keep], predicted):
            self.times.append(float(stamp))
            self.values.append(float(value))
        self._last_time = float(stamps[keep][-1])
        return self.result()

    def result(self):
        times = np.asarray(self.times, dtype=float)
        values = np.asarray(self.values, dtype=float)
        return _pack(
            times,
            values,
            None,
            self.predictor.trained_on,
            self.predictor.caveat,
            source="live",
            causal=True,
        )


def _attention_at_ends(attention, breathing, sample_rate_hz, time_seconds, grid, ends):
    """Attention at each window end, on the 10 hertz grid."""
    attention = np.asarray(attention, dtype=float)
    source_length = np.asarray(breathing).shape[0]
    if attention.shape[0] == grid.shape[0]:
        on_grid = attention
    elif attention.shape[0] == source_length:
        if time_seconds is None:
            source_time = np.arange(source_length, dtype=float) / float(sample_rate_hz)
        else:
            source_time = np.asarray(time_seconds, dtype=float)
        on_grid = align_attention(grid, source_time, attention)
    else:
        raise ValueError("Attention labels must line up with the traces or with the 10 hertz grid.")
    return on_grid[ends]


def _pack(times, predicted, attention, trained_on, caveat, source, causal):
    times = np.asarray(times, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if causal:
        median_high = causal_median_high(predicted)
        third = causal_thirds(predicted)
        _high, median = session_median_high(predicted)
        _labels, low_edge, high_edge = session_thirds(predicted)
    else:
        median_high, median = session_median_high(predicted)
        third, low_edge, high_edge = session_thirds(predicted)
    scores = None
    labels = None
    if attention is not None:
        labels = np.asarray(attention, dtype=float)
        if labels.shape != predicted.shape:
            raise ValueError("Attention labels and predictions must be the same length.")
        finite = np.isfinite(labels)
        if np.any(finite):
            scores = accuracy_report(labels, predicted)
    return AttentionResult(
        time_seconds=times,
        prediction=predicted,
        median_high=median_high,
        third=third,
        median=float(median),
        low_edge=float(low_edge),
        high_edge=float(high_edge),
        trained_on=str(trained_on),
        caveat=str(caveat),
        scores=scores,
        attention=labels,
        source=str(source),
    )


def write_prediction_csv(result, path):
    """Write one row per prediction."""
    from sniff_sync.attention.classify import THIRD_NAME

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_seconds", "prediction", "median_split", "third", "attention"])
        attention = result.attention
        for index, (stamp, value, high, third) in enumerate(
            zip(result.time_seconds, result.prediction, result.median_high, result.third)
        ):
            label = ""
            if attention is not None and np.isfinite(attention[index]):
                label = "%.6f" % float(attention[index])
            writer.writerow(
                [
                    "%.6f" % float(stamp),
                    "%.6f" % float(value),
                    "high" if bool(high) else "low",
                    THIRD_NAME.get(int(third), ""),
                    label,
                ]
            )
    return path
