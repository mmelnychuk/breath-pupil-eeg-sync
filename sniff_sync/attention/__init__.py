"""Predict a hidden attention level from breathing, pupil diameter, and electroencephalography.

The network is a small convolution followed by a gated recurrent unit. It was
trained on simulated sessions. PyTorch is not imported here; loading the
weights does that, and the rest of this package runs without it.

0 is a lapse and 1 is on-task. See docs/attention.md.
"""

from sniff_sync.attention.classify import accuracy_report, session_median_high, session_thirds
from sniff_sync.attention.constants import SAMPLE_RATE_HZ, TRACE_NAMES
from sniff_sync.attention.files import SIMULATED_CAVEAT

__all__ = [
    "SAMPLE_RATE_HZ",
    "SIMULATED_CAVEAT",
    "TRACE_NAMES",
    "accuracy_report",
    "predict_recording",
    "session_median_high",
    "session_thirds",
]


def predict_recording(session, **kwargs):
    """Predict attention for a session directory. Needs PyTorch."""
    from sniff_sync.attention.infer import Predictor

    checkpoint = kwargs.pop("checkpoint", None)
    session_directory = kwargs.pop("session_directory", None)
    return Predictor(checkpoint, session_directory=session_directory).predict_recording(session, **kwargs)
