"""Read a session directory onto the four 10 hertz traces the model expects.

Breathing, pupil diameter, and the electroencephalography are resampled with
the same forward-and-backward filters as the post-session coupling reference,
so a finished recording has no filter delay. The two electroencephalography
inputs are the delta envelope (1 to 4 hertz) and the alpha envelope (8 to 12
hertz), averaged over the frontal electrodes the rest of the suite uses.
They are envelopes, not raw electrode traces: that is what the simulator
showed the network.

A live stream does not come through here. It uses the hub's rolling history,
whose filters are causal once their delay has been removed.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from sniff_sync.nlid.load import find_pupil_file, load_breathing, load_eeg, load_pupil
from sniff_sync.reference import reference_signals
from sniff_sync.rolling import DEFAULT_EEG_CHANNELS
from sniff_sync.timefmt import unix_seconds

LABEL_FILENAMES = ("attention.csv", "attention_labels.csv")


def find_sessions(paths):
    """Session directories, either passed directly or as children of a folder.

    A session is a directory that contains ``breathing.csv``. A folder of
    sessions is accepted so a whole experiment directory can be passed at once.
    """
    found = []
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise ValueError("No such path: %s" % path)
        if (path / "breathing.csv").is_file():
            found.append(path)
            continue
        if path.is_dir():
            children = sorted(
                child for child in path.iterdir() if child.is_dir() and (child / "breathing.csv").is_file()
            )
            if children:
                found.extend(children)
                continue
        raise ValueError(
            "%s has no breathing.csv, and it does not contain session directories that do." % path
        )
    if not found:
        raise ValueError("No session directories were given.")
    return found


def _find_column(fieldnames, options):
    lookup = {" ".join(name.strip().lower().replace("_", " ").split()): name for name in (fieldnames or [])}
    for option in options:
        found = lookup.get(option)
        if found:
            return found
    return None


def load_attention_labels(path):
    """Unix times and attention values from a label file.

    The value is the hidden level the model should predict: 0 is a lapse and
    1 is on-task. Rows can be at any rate; they are lined up with the 10 hertz
    grid by the caller.
    """
    path = Path(path)
    times = []
    values = []
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        time_column = _find_column(reader.fieldnames, ("unix time", "unix_time", "time", "timestamp"))
        value_column = _find_column(reader.fieldnames, ("attention", "label", "on task", "on_task"))
        if time_column is None or value_column is None:
            raise ValueError(
                "%s needs a Unix time column and an attention column. Found: %s"
                % (path, ", ".join(reader.fieldnames or []))
            )
        for row in reader:
            raw_time = (row.get(time_column) or "").strip()
            raw_value = (row.get(value_column) or "").strip()
            if not raw_time or not raw_value:
                continue
            times.append(unix_seconds(raw_time))
            values.append(float(raw_value))
    if not times:
        raise ValueError("%s has no attention labels." % path)
    order = np.argsort(np.asarray(times), kind="mergesort")
    return np.asarray(times, dtype=float)[order], np.asarray(values, dtype=float)[order]


def align_labels(label_times, label_values, times):
    """Interpolate labels onto ``times``. Outside the labelled span, values are missing."""
    label_times = np.asarray(label_times, dtype=float)
    label_values = np.asarray(label_values, dtype=float)
    times = np.asarray(times, dtype=float)
    output = np.full(times.shape, np.nan, dtype=float)
    if label_times.size == 1:
        same = np.isclose(times, label_times[0])
        output[same] = label_values[0]
        return output
    inside = (times >= label_times[0]) & (times <= label_times[-1])
    output[inside] = np.interp(times[inside], label_times, label_values)
    return output


def find_label_file(session):
    root = Path(session)
    for name in LABEL_FILENAMES:
        path = root / name
        if path.is_file():
            return path
    return None


def load_aligned_recording(session, pupil_offset=None, channels=None, pupil_path=None):
    """Return ``(times, traces, labels)`` for one session.

    ``traces`` has shape (4, samples) at 10 hertz. ``labels`` is ``None`` when
    the session has no attention file, and otherwise one value per sample,
    missing where the label file does not cover the grid.
    """
    root = Path(session)
    breath_path = root / "breathing.csv"
    eeg_path = root / "eeg.csv"
    if not breath_path.is_file():
        raise ValueError("No breathing.csv in %s." % root)
    if not eeg_path.is_file():
        raise ValueError("No eeg.csv in %s." % root)
    breath_time, breath = load_breathing(breath_path)
    channel_names = list(channels) if channels else list(DEFAULT_EEG_CHANNELS)
    eeg_time, eeg_channels = load_eeg(eeg_path, channels=channel_names)
    pupil_file = Path(pupil_path) if pupil_path else find_pupil_file(root)
    if pupil_file is None:
        raise ValueError(
            "No pupil-diameter file in %s. The hub writes pupil_diameter.csv, or a Pupil Capture "
            "pupil_positions.csv can be placed in the session." % root
        )
    pupil_series = load_pupil(pupil_file, offset=pupil_offset)
    signals = reference_signals(breath_time, breath, pupil_series, eeg_time, eeg_channels)
    traces = np.vstack(
        [
            np.asarray(signals["breathing"], dtype=float),
            np.asarray(signals["pupil diameter"], dtype=float),
            np.asarray(signals["delta"], dtype=float),
            np.asarray(signals["alpha"], dtype=float),
        ]
    )
    times = np.asarray(signals["time"], dtype=float)
    label_path = find_label_file(root)
    labels = None
    if label_path is not None:
        label_times, label_values = load_attention_labels(label_path)
        labels = align_labels(label_times, label_values, times)
    return times, traces, labels
