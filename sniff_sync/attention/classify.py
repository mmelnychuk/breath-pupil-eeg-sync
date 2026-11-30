"""High/low split and thirds for a run of attention predictions.

On a finished recording the cut-points are taken from the whole session.
On a live stream each new prediction is classed from the predictions so far,
not from ones that have not arrived yet.

The median split used for accuracy follows the training run: both the truth
and the prediction are called high when they are at or above the median of
the true attention in that session. The line drawn on a recording that has
no labels uses the median of the predictions, because there is no other one.

Thirds are tertiles. The bottom and top thirds are the confident extremes.
The middle third is the zone where the training run was least reliable.
"""

from __future__ import annotations

import numpy as np

LOW = 0
MIDDLE = 1
HIGH = 2
THIRD_NAME = ("low", "middle", "high")


def _finite(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    return values, np.isfinite(values)


def tertile_edges(values):
    """Lower and upper tertile of the finite values. ``(nan, nan)`` when fewer than three."""
    values, finite = _finite(values)
    data = values[finite]
    if data.size < 3:
        return float("nan"), float("nan")
    low, high = np.quantile(data, [1.0 / 3.0, 2.0 / 3.0], method="linear")
    return float(low), float(high)


def tertile_labels(values, edges=None):
    """0 low, 1 middle, 2 high.

    With fewer than three finite values, or with no spread between the
    tertiles, every point is middle. A value on the lower edge is middle;
    a value on the upper edge is high.
    """
    values, finite = _finite(values)
    labels = np.full(values.shape, MIDDLE, dtype=int)
    if edges is None:
        low, high = tertile_edges(values)
    else:
        low, high = float(edges[0]), float(edges[1])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        return labels
    data = values[finite]
    assigned = np.full(data.shape, MIDDLE, dtype=int)
    assigned[data < low] = LOW
    assigned[data >= high] = HIGH
    labels[finite] = assigned
    return labels


def median_high(values, threshold=None):
    """Boolean high/low split, and the threshold that was used.

    High means at or above the threshold. The default threshold is the
    median of the finite values.
    """
    values, finite = _finite(values)
    if threshold is None:
        threshold = float(np.median(values[finite])) if finite.any() else float("nan")
    else:
        threshold = float(threshold)
    high = np.zeros(values.shape, dtype=bool)
    if np.isfinite(threshold):
        high[finite] = values[finite] >= threshold
    return high, threshold


def causal_tertile_labels(values):
    """Third of each point from the values up to and including that point."""
    values = np.asarray(values, dtype=float).reshape(-1)
    labels = np.full(values.shape, MIDDLE, dtype=int)
    for index in range(values.size):
        labels[index] = tertile_labels(values[: index + 1])[-1]
    return labels


def causal_median_high(values):
    """Whether each point is at or above the median of the points so far."""
    values = np.asarray(values, dtype=float).reshape(-1)
    high = np.zeros(values.shape, dtype=bool)
    threshold = float("nan")
    for index in range(values.size):
        step, threshold = median_high(values[: index + 1])
        high[index] = bool(step[-1])
    return high, threshold


def _fraction(match):
    match = np.asarray(match, dtype=bool)
    if match.size == 0:
        return float("nan")
    return float(np.mean(match))


def accuracy_report(true, predicted):
    """Four accuracies for one session that has both labels and predictions.

    * ``median_split_accuracy`` — both series are split at the median of the
      true attention. This is the split the training run reported (about 79
      percent on the simulated held-out sessions).
    * ``thirds_accuracy`` — the true values are split into thirds of the true
      values, the predictions into thirds of the predictions, and the two
      labels are compared.
    * ``extreme_thirds_accuracy`` — the same comparison, kept only where the
      prediction is in the bottom or top third.
    * ``both_extreme_accuracy`` — kept only where the prediction and the truth
      are both in an extreme third.

    On the simulated held-out sessions those last three were about 67, 90 and
    95 percent. Empty subsets are reported as not-a-number.
    """
    true = np.asarray(true, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    if true.shape != predicted.shape:
        raise ValueError("true and predicted must be the same length.")
    valid = np.isfinite(true) & np.isfinite(predicted)
    true = true[valid]
    predicted = predicted[valid]
    if true.size == 0:
        empty = float("nan")
        return {
            "n": 0,
            "median_split_accuracy": empty,
            "thirds_accuracy": empty,
            "extreme_thirds_accuracy": empty,
            "both_extreme_accuracy": empty,
            "n_extreme_predictions": 0,
            "n_both_extreme": 0,
            "true_median": empty,
        }
    true_high, threshold = median_high(true)
    predicted_high, _ignored = median_high(predicted, threshold=threshold)
    true_third = tertile_labels(true)
    predicted_third = tertile_labels(predicted)
    same_third = true_third == predicted_third
    extreme_prediction = predicted_third != MIDDLE
    both_extreme = extreme_prediction & (true_third != MIDDLE)
    return {
        "n": int(true.size),
        "median_split_accuracy": _fraction(true_high == predicted_high),
        "thirds_accuracy": _fraction(same_third),
        "extreme_thirds_accuracy": _fraction(same_third[extreme_prediction]),
        "both_extreme_accuracy": _fraction(same_third[both_extreme]),
        "n_extreme_predictions": int(extreme_prediction.sum()),
        "n_both_extreme": int(both_extreme.sum()),
        "true_median": float(threshold),
    }


def format_scores(scores):
    """One sentence each for the four accuracies, or a short fallback."""
    if not scores or not scores.get("n"):
        return "No attention labels were found, so accuracy is not reported."

    def percent(key):
        value = scores.get(key, float("nan"))
        if value is None or not np.isfinite(value):
            return "n/a"
        return "%.1f%%" % (100.0 * float(value))

    return (
        "Median-split accuracy %s. Three-way thirds accuracy %s. "
        "Accuracy on the extreme thirds only %s. "
        "Accuracy where both the prediction and the truth are in the extreme thirds %s."
        % (
            percent("median_split_accuracy"),
            percent("thirds_accuracy"),
            percent("extreme_thirds_accuracy"),
            percent("both_extreme_accuracy"),
        )
    )


def third_name(label):
    try:
        return THIRD_NAME[int(label)]
    except (TypeError, ValueError, IndexError):
        return "middle"
