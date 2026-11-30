"""Predict attention from breathing, pupil diameter, and two electroencephalography envelopes.

The shipped weights were trained on simulated sessions. Importing this package
does not import PyTorch; the model is loaded only when a prediction or a
training run asks for it.

    from sniff_sync.attention import load_pretrained, predict_traces, prepare_windows
"""

from sniff_sync.attention.classify import (
    accuracy_report,
    causal_median_high,
    causal_tertile_labels,
    format_scores,
    median_high,
    tertile_labels,
)
from sniff_sync.attention.infer import AttentionStream, predict_traces
from sniff_sync.attention.preprocess import (
    CHANNEL_NAMES,
    SAMPLE_RATE_HZ,
    STRIDE_SAMPLES,
    WINDOW_SAMPLES,
    WINDOW_SECONDS,
    prepare_windows,
)

__all__ = [
    "CHANNEL_NAMES",
    "SAMPLE_RATE_HZ",
    "STRIDE_SAMPLES",
    "WINDOW_SAMPLES",
    "WINDOW_SECONDS",
    "AttentionStream",
    "accuracy_report",
    "causal_median_high",
    "causal_tertile_labels",
    "format_scores",
    "load_pretrained",
    "median_high",
    "predict_traces",
    "prepare_windows",
    "tertile_labels",
]


def load_pretrained(path=None):
    """Load the convolutional model and the channel scaling saved with it.

    PyTorch is imported here. Install it with ``pip install -e '.[attention]'``.
    """
    from sniff_sync.attention.model import load_pretrained as _load

    return _load(path)
