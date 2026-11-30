"""Score a finished recording, or a live stream one second at a time.

A prediction at time t uses the 300 samples that end at t and no sample
after t. On a recording, the high/low split and the thirds use the whole
session. On a live stream, each new prediction is classed from the
predictions already produced, including itself and not including later ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sniff_sync.attention.classify import (
    accuracy_report,
    causal_median_high,
    causal_tertile_labels,
    median_high,
    tertile_edges,
    tertile_labels,
)
from sniff_sync.attention.model import SIMULATED_TRAINING_NOTE
from sniff_sync.attention.preprocess import (
    SAMPLE_RATE_HZ,
    STRIDE_SAMPLES,
    WINDOW_SAMPLES,
    prediction_end_indices,
    prepare_windows,
)


@dataclass
class AttentionPrediction:
    """Predictions and the two classifications, aligned to ``time_seconds``."""

    time_seconds: np.ndarray
    prediction: np.ndarray
    third: np.ndarray
    median_high: np.ndarray
    confident_extreme: np.ndarray
    median: float
    tertile_low: float
    tertile_high: float
    scores: dict | None
    trained_on: str
    note: str


def _empty_prediction(trained_on, note):
    return AttentionPrediction(
        time_seconds=np.zeros(0, dtype=float),
        prediction=np.zeros(0, dtype=float),
        third=np.zeros(0, dtype=int),
        median_high=np.zeros(0, dtype=bool),
        confident_extreme=np.zeros(0, dtype=bool),
        median=float("nan"),
        tertile_low=float("nan"),
        tertile_high=float("nan"),
        scores=None,
        trained_on=trained_on,
        note=note,
    )


def _classify(prediction, causal):
    prediction = np.asarray(prediction, dtype=float).reshape(-1)
    if prediction.size == 0:
        return (
            np.zeros(0, dtype=int),
            np.zeros(0, dtype=bool),
            float("nan"),
            float("nan"),
            float("nan"),
        )
    if causal:
        third = causal_tertile_labels(prediction)
        high, median = causal_median_high(prediction)
    else:
        third = tertile_labels(prediction)
        high, median = median_high(prediction)
    low_edge, high_edge = tertile_edges(prediction)
    return third, high, float(median), float(low_edge), float(high_edge)


def predict_traces(
    times,
    traces,
    labels=None,
    predictor=None,
    weights_path=None,
    stride_samples=STRIDE_SAMPLES,
    causal_classes=False,
):
    """Predict attention for traces already on the 10 hertz grid.

    ``traces`` has shape (4, samples). ``labels``, when given, has one value
    per sample and is read at the last sample of each window. Classes use the
    whole run unless ``causal_classes`` is set.
    """
    if predictor is None:
        from sniff_sync.attention.model import load_pretrained

        predictor = load_pretrained(weights_path)
    traces = np.asarray(traces, dtype=float)
    times = np.asarray(times, dtype=float).reshape(-1)
    if times.size != traces.shape[1]:
        raise ValueError("times and traces must cover the same samples.")
    if labels is not None:
        labels = np.asarray(labels, dtype=float).reshape(-1)
        if labels.shape != (traces.shape[1],):
            raise ValueError("labels must be one value per sample.")
    note = str(getattr(predictor, "metadata", {}).get("note", SIMULATED_TRAINING_NOTE))
    trained_on = str(getattr(predictor, "trained_on", "simulated"))
    ends = prediction_end_indices(traces.shape[1], stride_samples=stride_samples)
    features, kept = prepare_windows(traces, ends, channel_std=predictor.channel_std)
    if kept.size == 0:
        return _empty_prediction(trained_on, note)
    predicted = np.asarray(predictor.predict_features(features), dtype=float).reshape(-1)
    third, high, median, low_edge, high_edge = _classify(predicted, causal_classes)
    scores = None
    if labels is not None:
        scores = accuracy_report(labels[kept], predicted)
    return AttentionPrediction(
        time_seconds=times[kept],
        prediction=predicted,
        third=third,
        median_high=high,
        confident_extreme=third != 1,
        median=median,
        tertile_low=low_edge,
        tertile_high=high_edge,
        scores=scores,
        trained_on=trained_on,
        note=note,
    )


class AttentionStream:
    """Causal sliding window over a growing 10 hertz buffer.

    ``predict_features`` scores windows that ``prepare_windows`` has already
    scaled. Call ``push`` with newly arrived samples. Predictions already
    emitted do not change when later samples arrive.
    """

    def __init__(self, predict_features, channel_std=None, stride_samples=STRIDE_SAMPLES):
        self.predict_features = predict_features
        self.channel_std = None if channel_std is None else np.asarray(channel_std, dtype=float)
        self.stride_samples = int(stride_samples)
        self._times = np.zeros(0, dtype=float)
        self._traces = np.zeros((4, 0), dtype=float)
        self._next_end = WINDOW_SAMPLES - 1
        self.time_seconds = []
        self.prediction = []
        self.third = []
        self.median_high = []
        self.median = float("nan")
        self.tertile_low = float("nan")
        self.tertile_high = float("nan")

    def push(self, times, traces):
        """Append samples that are strictly newer than the buffer, and emit.

        A trailing stretch that is not yet finite is left unstored, so a later
        call can supply it. Interior gaps are kept, and a window that contains
        one is skipped rather than filled.
        """
        times = np.asarray(times, dtype=float).reshape(-1)
        traces = np.asarray(traces, dtype=float)
        if traces.ndim != 2 or traces.shape[0] != 4 or traces.shape[1] != times.size:
            raise ValueError("traces must have shape (4, samples) and match times.")
        order = np.argsort(times, kind="mergesort")
        times = times[order]
        traces = traces[:, order]
        # A restarted session, or a clock step backwards, should not keep
        # appending onto predictions from the previous run.
        if self._times.size and times.size and float(times[-1]) + 1.0 < float(self._times[-1]):
            self._times = np.zeros(0, dtype=float)
            self._traces = np.zeros((4, 0), dtype=float)
            self._next_end = WINDOW_SAMPLES - 1
            self.time_seconds = []
            self.prediction = []
            self.third = []
            self.median_high = []
            self.median = float("nan")
            self.tertile_low = float("nan")
            self.tertile_high = float("nan")
        if self._times.size:
            fresh = times > float(self._times[-1]) + 0.5 / SAMPLE_RATE_HZ
            times = times[fresh]
            traces = traces[:, fresh]
        if times.size == 0:
            return
        finite = np.isfinite(traces).all(axis=0) & np.isfinite(times)
        if not finite.any():
            return
        last = int(np.max(np.flatnonzero(finite)))
        self._times = np.concatenate([self._times, times[: last + 1]])
        self._traces = np.concatenate([self._traces, traces[:, : last + 1]], axis=1)
        self._emit()

    def _emit(self):
        ends = []
        while self._next_end < self._times.size:
            ends.append(self._next_end)
            self._next_end += self.stride_samples
        if not ends:
            return
        features, kept = prepare_windows(self._traces, ends, channel_std=self.channel_std)
        if kept.size == 0:
            return
        predicted = np.asarray(self.predict_features(features), dtype=float).reshape(-1)
        if predicted.shape != kept.shape:
            raise ValueError("The model returned %d predictions for %d windows." % (predicted.size, kept.size))
        for end, value in zip(kept, predicted):
            self.prediction.append(float(value))
            self.time_seconds.append(float(self._times[int(end)]))
            self.third.append(int(tertile_labels(self.prediction)[-1]))
            high, threshold = median_high(self.prediction)
            self.median_high.append(bool(high[-1]))
            self.median = float(threshold)
            self.tertile_low, self.tertile_high = tertile_edges(self.prediction)

    def as_prediction(self, trained_on="simulated", note=SIMULATED_TRAINING_NOTE, scores=None):
        third = np.asarray(self.third, dtype=int)
        return AttentionPrediction(
            time_seconds=np.asarray(self.time_seconds, dtype=float),
            prediction=np.asarray(self.prediction, dtype=float),
            third=third,
            median_high=np.asarray(self.median_high, dtype=bool),
            confident_extreme=third != 1,
            median=float(self.median),
            tertile_low=float(self.tertile_low),
            tertile_high=float(self.tertile_high),
            scores=scores,
            trained_on=trained_on,
            note=note,
        )
