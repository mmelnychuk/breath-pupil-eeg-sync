"""Windows for the attention model.

A window is 30 seconds at 10 hertz: 300 samples of four traces. Each trace is
linearly detrended inside that window. The sine and cosine of its Hilbert
phase, computed on the same window after a reflected pad, are appended. That
is 12 channels by 300 samples. Channels are then divided by standard
deviations taken from the training sessions. The label, when there is one, is
the attention value at the last sample of the window.

Nothing in a window is read from after its last sample. The reflected pad is
only a boundary treatment for the phase estimate; it is not future data.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE_HZ = 10.0
WINDOW_SECONDS = 30.0
WINDOW_SAMPLES = 300
STRIDE_SAMPLES = 10  # one window per second
HILBERT_PAD = 40

# Order is fixed. The first four are the traces. The next four are the sines
# of their phases, and the last four are the cosines, in the same order.
CHANNEL_NAMES = (
    "breathing",
    "pupil diameter",
    "delta envelope",
    "alpha envelope",
)


def feature_channel_names():
    """Names of the 12 channels, in the order the model expects."""
    names = list(CHANNEL_NAMES)
    names.extend("sine of %s phase" % name for name in CHANNEL_NAMES)
    names.extend("cosine of %s phase" % name for name in CHANNEL_NAMES)
    return tuple(names)


def prediction_end_indices(n_samples, window_samples=WINDOW_SAMPLES, stride_samples=STRIDE_SAMPLES):
    """Inclusive end index of each window. The first window ends at sample 299.

    One window is emitted every ``stride_samples`` after 30 seconds are
    present. This is the grid used for inference: one prediction a second.
    """
    n_samples = int(n_samples)
    if n_samples < window_samples:
        return np.zeros(0, dtype=int)
    return np.arange(window_samples - 1, n_samples, stride_samples, dtype=int)


def training_end_indices(
    n_samples,
    window_samples=WINDOW_SAMPLES,
    stride_samples=STRIDE_SAMPLES,
    history_steps=15,
):
    """Window ends used when the shipped weights were trained.

    The training run lined this model up with another model that needed 15
    seconds of earlier context, and dropped those first 14 windows. The
    channel scaling has to be computed on that same grid. Inference itself
    starts at the first complete 30-second window.
    """
    n_samples = int(n_samples)
    starts = np.arange(0, n_samples - window_samples + 1, stride_samples)
    exclusive_ends = starts + window_samples
    if history_steps > 1:
        exclusive_ends = exclusive_ends[history_steps - 1 :]
    if exclusive_ends.size == 0:
        return np.zeros(0, dtype=int)
    return exclusive_ends.astype(int) - 1


def detrend_windows(windows):
    """Linear detrend along time. ``windows`` is (count, channels, time)."""
    windows = np.asarray(windows)
    count, channels, length = windows.shape
    del count, channels
    x = np.arange(length, dtype=np.float64)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    values = windows.astype(np.float64, copy=False)
    slope = (values * x).sum(axis=-1, keepdims=True) / denom
    intercept = values.mean(axis=-1, keepdims=True)
    return (values - intercept - slope * x).astype(np.float32)


def hilbert_sin_cos(windows, pad=HILBERT_PAD):
    """Sine and cosine of the Hilbert phase, with a reflected pad.

    ``windows`` is (count, channels, time). The pad is reflected from inside
    the window, so samples outside the window are not used. The result is
    (count, 2 * channels, time): all sines, then all cosines.
    """
    from scipy.signal import hilbert

    windows = np.asarray(windows)
    if windows.shape[-1] <= pad:
        raise ValueError("A window must be longer than the reflected pad.")
    padded = np.pad(windows, ((0, 0), (0, 0), (pad, pad)), mode="reflect")
    phase = np.angle(hilbert(padded, axis=-1)[..., pad:-pad])
    return np.concatenate([np.sin(phase), np.cos(phase)], axis=1).astype(np.float32)


def apply_channel_std(features, channel_std):
    """Divide each channel by its training standard deviation.

    A non-positive or tiny value is treated as 1, so a dead channel does not
    explode. The mean is not removed: detrending already took it out of the
    four traces, and the phase channels were not centred during training.
    """
    features = np.asarray(features, dtype=np.float32)
    scale = np.asarray(channel_std, dtype=np.float64).reshape(-1)
    if scale.shape != (features.shape[1],):
        raise ValueError(
            "channel_std must have one value per channel (%d), not %d."
            % (features.shape[1], scale.size)
        )
    scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
    return features / scale.reshape(1, -1, 1)


def channel_standard_deviation(features):
    """Per-channel standard deviation over windows and time. Population form."""
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 3:
        raise ValueError("features must have shape (windows, channels, time).")
    scale = features.std(axis=(0, 2))
    scale = np.where(scale < 1e-8, 1.0, scale)
    return scale.astype(np.float64)


def prepare_windows(traces, end_indices, channel_std=None, window_samples=WINDOW_SAMPLES):
    """Build model inputs for inclusive ``end_indices``.

    ``traces`` has shape (4, samples) in the order breathing, pupil diameter,
    delta envelope, alpha envelope, already sampled at 10 hertz. A window
    that contains a non-finite sample is skipped. Windows that would start
    before the recording, or end after it, raise ``ValueError``.

    Returns ``(features, kept_ends)``. ``features`` has shape
    (kept, 12, 300). When ``channel_std`` is given, channels are divided by it.
    """
    traces = np.asarray(traces, dtype=np.float64)
    if traces.ndim != 2 or traces.shape[0] != 4:
        raise ValueError(
            "traces must have shape (4, samples): breathing, pupil diameter, "
            "delta envelope, alpha envelope. Got %s." % (traces.shape,)
        )
    ends = np.asarray(end_indices, dtype=int).reshape(-1)
    kept = []
    chunks = []
    n_samples = traces.shape[1]
    for end in ends:
        end = int(end)
        start = end - window_samples + 1
        if start < 0 or end >= n_samples:
            raise ValueError(
                "Window ending at sample %d does not fit in a recording of %d samples."
                % (end, n_samples)
            )
        chunk = traces[:, start : end + 1]
        if chunk.shape[1] != window_samples or not np.isfinite(chunk).all():
            continue
        chunks.append(chunk)
        kept.append(end)
    kept = np.asarray(kept, dtype=int)
    if not chunks:
        return np.zeros((0, 12, window_samples), dtype=np.float32), kept
    detrended = detrend_windows(np.stack(chunks, axis=0))
    features = np.concatenate([detrended, hilbert_sin_cos(detrended)], axis=1)
    if channel_std is not None:
        features = apply_channel_std(features, channel_std)
    return features, kept


def resample_uniform(times, values, rate_hz=SAMPLE_RATE_HZ):
    """Linear interpolation onto an even grid at ``rate_hz``.

    The grid starts at the first sample and stops at the last. It does not
    extend past the data. Gaps are not filled specially: interpolation draws
    a straight line between neighbouring samples, which is the same bridge
    the rest of the suite uses for a short hole. A caller that already has
    the four attention traces at 10 hertz does not need this.
    """
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if times.ndim != 1 or values.shape != times.shape:
        raise ValueError("times and values must be one-dimensional and the same length.")
    if times.size < 2:
        raise ValueError("Resampling needs at least two samples.")
    if np.any(np.diff(times) <= 0):
        order = np.argsort(times, kind="mergesort")
        times = times[order]
        values = values[order]
        unique, starts = np.unique(times, return_index=True)
        if unique.size != times.size:
            averaged = np.empty(unique.size)
            edges = list(starts) + [times.size]
            for index, (begin, finish) in enumerate(zip(edges[:-1], edges[1:])):
                averaged[index] = np.nanmean(values[begin:finish])
            times = unique
            values = averaged
    if times.size < 2 or not np.isfinite(times).all():
        raise ValueError("Resampling needs at least two finite timestamps.")
    step = 1.0 / float(rate_hz)
    count = int(np.floor((times[-1] - times[0]) / step + 1e-9)) + 1
    grid = times[0] + np.arange(count) * step
    grid = grid[grid <= times[-1] + 1e-9]
    finite = np.isfinite(values)
    output = np.full(grid.shape, np.nan, dtype=float)
    if finite.sum() < 2:
        return grid, output
    output_mask = (grid >= times[finite][0]) & (grid <= times[finite][-1])
    output[output_mask] = np.interp(grid[output_mask], times[finite], values[finite])
    return grid, output
