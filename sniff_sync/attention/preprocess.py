"""Windows for the attention network.

A window is 30 seconds of breathing, pupil diameter, the delta envelope and
the alpha envelope, already on a 10 hertz grid. Each channel is detrended
inside that window. The sine and cosine of the Hilbert phase, also computed
inside the window, are appended. Nothing in a window is taken from after its
last sample: the phase uses a reflected copy of the window, not the samples
that follow it.

The network then expects each of the twelve channels divided by the standard
deviation of that channel on the training sessions. Those twelve numbers are
stored with the weights. The mean is not subtracted. After the detrend the
mean of a window is already zero, which is how the published training run
treated the traces.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from sniff_sync.attention.constants import (
    HILBERT_PAD,
    N_CHANNELS,
    N_TRACES,
    SAMPLE_RATE_HZ,
    STRIDE_SAMPLES,
    TRACE_NAMES,
    TRAINING_GRID_DROP,
    WINDOW_SAMPLES,
)
from sniff_sync.timefmt import unix_seconds


def end_indices(n_samples, training_grid=False):
    """Inclusive last-sample index of each window.

    The default grid emits one window per second, starting at the first
    moment 30 seconds are available. ``training_grid`` drops the first 14 of
    those windows, which is the grid the published weights were standardised
    on.
    """
    n_samples = int(n_samples)
    if n_samples < WINDOW_SAMPLES:
        return np.zeros(0, dtype=int)
    if training_grid:
        starts = np.arange(0, n_samples - WINDOW_SAMPLES + 1, STRIDE_SAMPLES)
        ends = starts + WINDOW_SAMPLES
        if ends.size <= TRAINING_GRID_DROP:
            return np.zeros(0, dtype=int)
        return (ends[TRAINING_GRID_DROP:] - 1).astype(int)
    first = WINDOW_SAMPLES - 1
    return np.arange(first, n_samples, STRIDE_SAMPLES, dtype=int)


def finite_ends(traces, ends):
    """Drop windows that contain a missing sample.

    ``traces`` is shaped (4, n). A window is kept only when all four traces
    are finite on all 300 samples up to and including its end.
    """
    traces = np.asarray(traces, dtype=float)
    ends = np.asarray(ends, dtype=int)
    if ends.size == 0:
        return ends
    keep = np.ones(ends.size, dtype=bool)
    for index, end in enumerate(ends):
        end = int(end)
        start = end - WINDOW_SAMPLES + 1
        if start < 0 or end >= traces.shape[1]:
            keep[index] = False
            continue
        keep[index] = bool(np.isfinite(traces[:, start : end + 1]).all())
    return ends[keep]


def detrend_windows(windows):
    """Remove a straight line from each channel of each window.

    ``windows`` has shape (n, channels, time). The fit is ordinary least
    squares along time, and the result is float32, matching the training run.
    """
    windows = np.asarray(windows)
    if windows.ndim != 3:
        raise ValueError("Windows must have shape (n, channels, time).")
    _n, _channels, length = windows.shape
    axis = np.arange(length, dtype=np.float64)
    axis = axis - axis.mean()
    denom = float((axis * axis).sum())
    if denom <= 0.0:
        raise ValueError("A window needs at least two samples to detrend.")
    values = windows.astype(np.float64, copy=False)
    slope = (values * axis).sum(axis=-1, keepdims=True) / denom
    intercept = values.mean(axis=-1, keepdims=True)
    return (values - intercept - slope * axis).astype(np.float32)


def hilbert_sin_cos(windows):
    """Sine and cosine of the Hilbert phase, after a reflected pad.

    The pad is a reflection of the window itself. Samples outside the window
    are not read. ``windows`` has shape (n, channels, time) and the return
    value has twice as many channels, sines first.
    """
    from scipy.signal import hilbert

    windows = np.asarray(windows, dtype=np.float64)
    if windows.ndim != 3:
        raise ValueError("Windows must have shape (n, channels, time).")
    pad = HILBERT_PAD
    padded = np.pad(windows, ((0, 0), (0, 0), (pad, pad)), mode="reflect")
    analytic = hilbert(padded, axis=-1)
    phase = np.angle(analytic[..., pad:-pad])
    return np.concatenate([np.sin(phase), np.cos(phase)], axis=1).astype(np.float32)


def stack_traces(breathing, pupil, delta, alpha):
    """Four traces as an array of shape (4, n), in the model's channel order."""
    columns = [np.asarray(breathing, dtype=float), np.asarray(pupil, dtype=float), np.asarray(delta, dtype=float), np.asarray(alpha, dtype=float)]
    length = columns[0].shape[0]
    if any(column.shape[0] != length for column in columns):
        raise ValueError("Breathing, pupil, delta and alpha must be the same length.")
    return np.stack(columns, axis=0)


def window_features(traces, ends=None, training_grid=False):
    """Detrended traces plus phase features for each window.

    ``traces`` is (4, n) at 10 hertz. Returns ``(features, ends)`` where
    features has shape (n_windows, 12, 300). Channels are not scaled here.
    """
    traces = np.asarray(traces, dtype=float)
    if traces.ndim != 2 or traces.shape[0] != N_TRACES:
        raise ValueError("Expected four traces with shape (4, n).")
    if ends is None:
        ends = end_indices(traces.shape[1], training_grid=training_grid)
    ends = finite_ends(traces, ends)
    if ends.size == 0:
        return np.zeros((0, N_CHANNELS, WINDOW_SAMPLES), dtype=np.float32), ends
    index = ends.reshape(-1, 1) + np.arange(WINDOW_SAMPLES) - (WINDOW_SAMPLES - 1)
    raw = np.transpose(traces[:, index], (1, 0, 2)).astype(np.float32, copy=False)
    detrended = detrend_windows(raw)
    phase = hilbert_sin_cos(detrended)
    features = np.concatenate([detrended, phase], axis=1)
    return features, ends


def apply_channel_std(features, channel_std):
    """Divide each channel by the training-session standard deviation."""
    scale = np.asarray(channel_std, dtype=np.float32).reshape(1, -1, 1)
    if scale.shape[1] != N_CHANNELS:
        raise ValueError("Expected %d channel scales, got %d." % (N_CHANNELS, scale.shape[1]))
    return np.asarray(features, dtype=np.float32) / scale


class ChannelStat:
    """Population standard deviation of each channel, over windows and time.

    This is the reduction the training run used: NumPy's standard deviation
    with the zero degrees-of-freedom default, and no mean removed first.
    Adding sessions one at a time matches concatenating them.
    """

    def __init__(self, n_channels=N_CHANNELS):
        self.n_channels = int(n_channels)
        self.count = 0
        self._sum = np.zeros(self.n_channels, dtype=np.float64)
        self._sumsq = np.zeros(self.n_channels, dtype=np.float64)

    def add(self, features):
        values = np.asarray(features, dtype=np.float64)
        if values.size == 0:
            return
        if values.ndim != 3 or values.shape[1] != self.n_channels:
            raise ValueError("Features must have shape (n, %d, time)." % self.n_channels)
        self.count += int(values.shape[0] * values.shape[2])
        self._sum += values.sum(axis=(0, 2))
        self._sumsq += np.square(values).sum(axis=(0, 2))

    def std(self):
        if self.count <= 0:
            raise ValueError("No windows have been added.")
        mean = self._sum / self.count
        variance = self._sumsq / self.count - np.square(mean)
        scale = np.sqrt(np.maximum(variance, 0.0))
        scale = np.where(scale < 1e-8, 1.0, scale)
        return scale


def population_channel_std(features):
    """Channel scales for one array of shape (n, 12, time)."""
    stat = ChannelStat(n_channels=np.asarray(features).shape[1])
    stat.add(features)
    return stat.std()


def resample_trace(values, source_rate_hz, target_rate_hz=SAMPLE_RATE_HZ):
    """Linear resample onto ``target_rate_hz``. Missing samples stay missing.

    Interpolation does not cross a missing stretch. A series that is already
    on the target rate is returned unchanged.
    """
    values = np.asarray(values, dtype=float)
    source_rate_hz = float(source_rate_hz)
    target_rate_hz = float(target_rate_hz)
    if values.size == 0:
        return values.copy()
    if source_rate_hz <= 0 or target_rate_hz <= 0:
        raise ValueError("Sample rates must be positive.")
    if abs(source_rate_hz - target_rate_hz) <= 1e-9:
        return values.copy()
    if values.size == 1:
        return values.copy()
    duration = (values.size - 1) / source_rate_hz
    n_out = int(np.floor(duration * target_rate_hz)) + 1
    source_time = np.arange(values.size, dtype=float) / source_rate_hz
    target_time = np.arange(n_out, dtype=float) / target_rate_hz
    output = np.full(n_out, np.nan, dtype=float)
    finite = np.isfinite(values)
    if not np.any(finite):
        return output
    padded = np.concatenate([[False], finite, [False]])
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    for start, stop in zip(starts, stops):
        if stop - start < 2:
            continue
        piece_t = source_time[start:stop]
        select = (target_time >= piece_t[0]) & (target_time <= piece_t[-1])
        if np.any(select):
            output[select] = np.interp(target_time[select], piece_t, values[start:stop])
    return output


def prepare_traces(breathing, pupil, delta, alpha, sample_rate_hz=SAMPLE_RATE_HZ, time_seconds=None):
    """Put the four traces on one 10 hertz grid.

    When ``time_seconds`` is given it is the time of each input sample, and
    the output times follow the same clock. Otherwise time starts at 0.
    """
    sample_rate_hz = float(sample_rate_hz)
    traces = stack_traces(breathing, pupil, delta, alpha)
    if time_seconds is None:
        time_seconds = np.arange(traces.shape[1], dtype=float) / sample_rate_hz
    else:
        time_seconds = np.asarray(time_seconds, dtype=float)
        if time_seconds.shape[0] != traces.shape[1]:
            raise ValueError("time_seconds must match the traces.")
    if abs(sample_rate_hz - SAMPLE_RATE_HZ) <= 1e-9 and _is_uniform(time_seconds, SAMPLE_RATE_HZ):
        return traces, time_seconds
    start = float(time_seconds[0])
    stop = float(time_seconds[-1])
    if not np.isfinite(start) or not np.isfinite(stop) or stop <= start:
        raise ValueError("The trace times do not increase.")
    n_out = int(np.floor((stop - start) * SAMPLE_RATE_HZ)) + 1
    grid = start + np.arange(n_out, dtype=float) / SAMPLE_RATE_HZ
    output = np.full((N_TRACES, n_out), np.nan, dtype=float)
    for row in range(N_TRACES):
        output[row] = _interp_onto(grid, time_seconds, traces[row])
    return output, grid


def _is_uniform(time_seconds, rate_hz):
    if time_seconds.size < 2:
        return True
    step = np.diff(time_seconds)
    return bool(np.max(np.abs(step - (1.0 / rate_hz))) <= 1e-6)


def _interp_onto(grid, time_seconds, values):
    output = np.full(grid.shape, np.nan, dtype=float)
    finite = np.isfinite(values) & np.isfinite(time_seconds)
    if not np.any(finite):
        return output
    padded = np.concatenate([[False], finite, [False]])
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    for start, stop in zip(starts, stops):
        if stop - start < 2:
            continue
        piece_t = time_seconds[start:stop]
        piece_v = values[start:stop]
        if np.any(np.diff(piece_t) <= 0):
            order = np.argsort(piece_t, kind="mergesort")
            piece_t = piece_t[order]
            piece_v = piece_v[order]
            unique, index = np.unique(piece_t, return_index=True)
            piece_t = unique
            piece_v = piece_v[index]
            if piece_t.size < 2:
                continue
        select = (grid >= piece_t[0]) & (grid <= piece_t[-1])
        if np.any(select):
            output[select] = np.interp(grid[select], piece_t, piece_v)
    return output


def traces_from_recording(session, pupil_path=None, pupil_offset=None, channels=None):
    """Breathing, pupil diameter, delta and alpha for one saved session.

    The envelopes are the post-session reference: forward-backward filters on
    the frontal electrodes, then the same 10 hertz grid the live view uses.
    Delta is 1 to 4 hertz and alpha is 8 to 12 hertz. This is the offline
    path. The live path uses the causal filters in the rolling history.
    """
    from sniff_sync.nlid.load import find_pupil_file, load_breathing, load_eeg, load_pupil
    from sniff_sync.reference import reference_signals
    from sniff_sync.rolling import DEFAULT_EEG_CHANNELS

    root = Path(session)
    breath_path = root / "breathing.csv"
    eeg_path = root / "eeg.csv"
    if not breath_path.is_file() or not eeg_path.is_file():
        raise ValueError("Expected breathing.csv and eeg.csv in %s." % root)
    channel_names = tuple(channels) if channels else DEFAULT_EEG_CHANNELS
    breath_time, breath = load_breathing(breath_path)
    eeg_time, eeg_channels = load_eeg(eeg_path, channels=channel_names)
    pupil_file = Path(pupil_path) if pupil_path else find_pupil_file(root)
    if pupil_file is None:
        raise ValueError(
            "No pupil-diameter file in %s. The hub writes pupil_diameter.csv, or a Pupil Capture "
            "pupil_positions.csv can be placed in the session." % root
        )
    pupil_series = load_pupil(pupil_file, offset=pupil_offset)
    signals = reference_signals(breath_time, breath, pupil_series, eeg_time, eeg_channels)
    return {
        "time_seconds": np.asarray(signals["time"], dtype=float),
        "breathing": np.asarray(signals["breathing"], dtype=float),
        "pupil": np.asarray(signals["pupil diameter"], dtype=float),
        "delta": np.asarray(signals["delta"], dtype=float),
        "alpha": np.asarray(signals["alpha"], dtype=float),
        "pupil_file": str(pupil_file),
    }


def load_attention_csv(path):
    """Read ``unix_time`` and ``attention`` from a label file.

    Attention is 0 for a lapse and 1 for on-task. Times follow the same Unix
    clock as the rest of the session. A millisecond clock (values above 1e11)
    is divided by 1000, as the breathing files are.
    """
    path = Path(path)
    times = []
    values = []
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("%s has no header." % path)
        lookup = {_normalise(name): name for name in reader.fieldnames}
        time_column = _first(lookup, ("unix time", "unix_time", "time", "timestamp"))
        value_column = _first(lookup, ("attention", "label", "target"))
        if time_column is None or value_column is None:
            raise ValueError(
                "%s needs unix_time and attention columns. Found: %s"
                % (path, ", ".join(reader.fieldnames))
            )
        for row in reader:
            raw_time = (row.get(time_column) or "").strip()
            raw_value = (row.get(value_column) or "").strip()
            if not raw_time or not raw_value:
                continue
            times.append(unix_seconds(raw_time))
            values.append(float(raw_value))
    if not times:
        raise ValueError("%s has no attention samples." % path)
    order = np.argsort(times, kind="mergesort")
    return np.asarray(times, dtype=float)[order], np.asarray(values, dtype=float)[order]


def align_attention(time_seconds, label_time, label_values):
    """Attention on ``time_seconds``. Samples outside the labels stay missing."""
    return _interp_onto(np.asarray(time_seconds, dtype=float), np.asarray(label_time, dtype=float), np.asarray(label_values, dtype=float))


def find_attention_file(session):
    """``attention.csv`` in a session directory, or None."""
    path = Path(session) / "attention.csv"
    if path.is_file():
        return path
    return None


def _normalise(name):
    return " ".join(name.strip().lower().replace("_", " ").split())


def _first(lookup, options):
    for option in options:
        found = lookup.get(_normalise(option))
        if found:
            return found
    return None
