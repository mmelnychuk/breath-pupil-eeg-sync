"""Sizes shared by the attention model, the windows, and the simulator.

The published network reads 30 seconds at 10 hertz: 300 samples, four traces,
then the sine and cosine of each trace's phase, so 12 channels. A new
prediction is made once a second, which is 10 samples at that rate.
"""

from __future__ import annotations

SAMPLE_RATE_HZ = 10.0
WINDOW_SECONDS = 30.0
WINDOW_SAMPLES = 300
STRIDE_SAMPLES = 10
HILBERT_PAD = 40
N_TRACES = 4
N_CHANNELS = 12

# Order inside every window. Delta and alpha are envelopes, not raw electrodes.
TRACE_NAMES = ("breathing", "pupil", "delta", "alpha")

# The published run lined its windows up with another model that needed 15
# one-second steps of history, and dropped the first 14. The saved weights
# were trained on that grid. Live and recorded predictions start as soon as
# 30 seconds are in hand, and do not drop those steps.
TRAINING_GRID_DROP = 14

# Seed of the 80 coupled sessions the published weights were trained on.
PUBLISHED_POOL_SEED = 20261130
PUBLISHED_N_TRAIN = 80
PUBLISHED_DURATION_SECONDS = 480.0
PUBLISHED_MODEL_SEED = 0


def channel_names():
    """Twelve names: four detrended traces, their phase sines, then their phase cosines."""
    return (
        tuple(TRACE_NAMES)
        + tuple("sine of %s phase" % name for name in TRACE_NAMES)
        + tuple("cosine of %s phase" % name for name in TRACE_NAMES)
    )
