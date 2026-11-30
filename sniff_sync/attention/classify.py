"""High/low and three-way splits of a predicted attention trace.

The median split calls a value high when it is at or above the median, and
low otherwise. The thirds split uses the one-third and two-thirds quantiles.
Values below the lower quantile are the low third. Values at or above the
upper quantile are the high third. Everything between them is the middle
third.

The middle third is the unreliable zone. The low third and the high third
are the confident extremes.

On a finished recording the quantiles are taken over that whole recording.
On a live stream each new prediction is classed from the predictions made
so far, including itself, and not from predictions that have not arrived.
Those live labels are kept: a later prediction does not recolour an earlier one.

When true attention is available, the scores below are the ones reported for
the simulated held-out sessions (79 percent, 67 percent, 90 percent and 95
percent):

* Median-split accuracy. Both the true attention and the prediction are
  called high when they are at or above the median of the true attention.
* Three-way accuracy. The third of the prediction, among the predictions, is
  compared with the third of the true attention, among the true values.
* Extreme-third accuracy. The same three-way comparison, only on the windows
  whose true attention is in the low or the high third.
* Both-extremes accuracy. The same comparison on the windows where the
  prediction and the true attention are both in an extreme third.
"""

from __future__ import annotations

import math

import numpy as np

LOW = 0
MIDDLE = 1
HIGH = 2
UNKNOWN = -1

THIRD_NAME = {
    LOW: "low",
    MIDDLE: "middle",
    HIGH: "high",
    UNKNOWN: "",
}

# Reported on the simulated held-out sessions. Shown next to a labelled
# recording so a new run can be compared with that result.
SIMULATED_REFERENCE = {
    "median_accuracy": 0.79,
    "thirds_accuracy": 0.67,
    "extreme_accuracy": 0.90,
    "both_extreme_accuracy": 0.95,
}


def session_median_high(values, threshold=None):
    """Boolean high/low labels, and the threshold that produced them.

    High means at or above the median. With an odd count the middle value is
    high. Pass ``threshold`` to reuse a median from another series, which is
    what the median-split accuracy does with the true attention.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.zeros(0, dtype=bool), float("nan")
    if threshold is None:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return np.zeros(values.shape, dtype=bool), float("nan")
        threshold = float(np.median(finite))
    threshold = float(threshold)
    labels = np.isfinite(values) & (values >= threshold)
    return labels, threshold


def session_thirds(values):
    """Low, middle and high thirds over the whole series.

    Fewer than three finite values cannot form thirds. Those labels are
    ``UNKNOWN``. The low edge is the one-third quantile and the high edge is
    the two-thirds quantile.
    """
    values = np.asarray(values, dtype=float)
    labels = np.full(values.shape, UNKNOWN, dtype=int)
    finite = np.isfinite(values)
    if int(finite.sum()) < 3:
        return labels, float("nan"), float("nan")
    low_edge, high_edge = np.quantile(values[finite], [1.0 / 3.0, 2.0 / 3.0])
    low_edge = float(low_edge)
    high_edge = float(high_edge)
    labels[finite] = MIDDLE
    labels[finite & (values < low_edge)] = LOW
    labels[finite & (values >= high_edge)] = HIGH
    return labels, low_edge, high_edge


def causal_median_high(values):
    """High/low label of each sample from the median of the samples so far."""
    values = np.asarray(values, dtype=float)
    labels = np.zeros(values.shape, dtype=bool)
    for index in range(values.size):
        prefix, _threshold = session_median_high(values[: index + 1])
        labels[index] = bool(prefix[-1])
    return labels


def causal_thirds(values):
    """Third of each sample from the quantiles of the samples so far.

    The label at index ``i`` does not read ``values[i + 1:]``.
    """
    values = np.asarray(values, dtype=float)
    labels = np.full(values.shape, UNKNOWN, dtype=int)
    for index in range(values.size):
        prefix, _low, _high = session_thirds(values[: index + 1])
        labels[index] = int(prefix[-1])
    return labels


def _extreme(labels):
    return (labels == LOW) | (labels == HIGH)


def accuracy_report(true, predicted):
    """The four scores for one recording that has attention labels.

    ``true`` and ``predicted`` are lined up, one number per window. A score
    is not-a-number when the subset it needs is empty.
    """
    true = np.asarray(true, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if true.shape != predicted.shape:
        raise ValueError("True attention and the predictions must be the same length.")
    usable = np.isfinite(true) & np.isfinite(predicted)
    true = true[usable]
    predicted = predicted[usable]
    empty = {
        "n": 0,
        "median_accuracy": float("nan"),
        "thirds_accuracy": float("nan"),
        "extreme_accuracy": float("nan"),
        "both_extreme_accuracy": float("nan"),
        "correlation": float("nan"),
        "n_extreme_true": 0,
        "n_both_extreme": 0,
    }
    if true.size == 0:
        return empty
    threshold = float(np.median(true))
    true_high = true >= threshold
    pred_high = predicted >= threshold
    median_accuracy = float(np.mean(true_high == pred_high))
    true_third, _true_low, _true_high_edge = session_thirds(true)
    pred_third, _pred_low, _pred_high_edge = session_thirds(predicted)
    if np.any(true_third == UNKNOWN) or np.any(pred_third == UNKNOWN):
        thirds_accuracy = float("nan")
        extreme_accuracy = float("nan")
        both_extreme_accuracy = float("nan")
        n_extreme_true = 0
        n_both_extreme = 0
    else:
        match = true_third == pred_third
        thirds_accuracy = float(np.mean(match))
        extreme_true = _extreme(true_third)
        both = extreme_true & _extreme(pred_third)
        n_extreme_true = int(extreme_true.sum())
        n_both_extreme = int(both.sum())
        extreme_accuracy = float(np.mean(match[extreme_true])) if n_extreme_true else float("nan")
        both_extreme_accuracy = float(np.mean(match[both])) if n_both_extreme else float("nan")
    if true.size < 2 or float(np.std(true)) < 1e-12 or float(np.std(predicted)) < 1e-12:
        correlation = float("nan")
    else:
        correlation = float(np.corrcoef(true, predicted)[0, 1])
    return {
        "n": int(true.size),
        "median_accuracy": median_accuracy,
        "thirds_accuracy": thirds_accuracy,
        "extreme_accuracy": extreme_accuracy,
        "both_extreme_accuracy": both_extreme_accuracy,
        "correlation": correlation,
        "n_extreme_true": n_extreme_true,
        "n_both_extreme": n_both_extreme,
    }


def format_percent(value):
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return "not available"
    return "%.0f%%" % (100.0 * float(value))


def format_scores(scores):
    """One sentence each for the four accuracies, plus the simulated reference."""
    if not scores or not scores.get("n"):
        return "No attention labels to score."
    text = (
        "Median split %s. Three-way thirds %s. Extreme thirds only %s. "
        "Both prediction and truth in the extreme thirds %s. "
        "On simulated held-out data these were 79%%, 67%%, 90%% and 95%%."
        % (
            format_percent(scores.get("median_accuracy")),
            format_percent(scores.get("thirds_accuracy")),
            format_percent(scores.get("extreme_accuracy")),
            format_percent(scores.get("both_extreme_accuracy")),
        )
    )
    return text
