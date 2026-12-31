"""Write session files in the same layout the capture suite already uses.

Breathing and electroencephalography columns match sniff_sync.records.
The gyroscope is not part of those files, so it is written separately.
Each write is flushed from Python. The files are also forced to disk
about once a second, and again when the session stops.
"""

from __future__ import annotations

import csv
import os
import threading
import time
from pathlib import Path

# Same fourteen names and order as sniff_sync.eeg_channels.EPOC_CHANNELS.
EPOC_CHANNELS = [
    "AF3",
    "F7",
    "F3",
    "FC5",
    "T7",
    "P7",
    "O1",
    "O2",
    "P8",
    "T8",
    "FC6",
    "F4",
    "F8",
    "AF4",
]

# Same timestamp text as sniff_sync.timefmt.format_timestamp.
TIMESTAMP_FORMAT = ".6f"

# Force buffered rows onto the disk at least this often.
DISK_SYNC_SECONDS = 1.0


def format_timestamp(value: float) -> str:
    return format(float(value), TIMESTAMP_FORMAT)


class CsvLog:
    """Append rows to one comma-separated values file."""

    def __init__(self, path: Path, columns: list[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._columns = columns
        self._lock = threading.Lock()
        self._fh = open(self.path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=columns, extrasaction="ignore")
        self._writer.writeheader()
        self._fh.flush()
        self._last_sync = time.monotonic()
        self.rows_written = 0

    def write(self, row: dict) -> None:
        with self._lock:
            self._writer.writerow(row)
            self._fh.flush()
            self.rows_written += 1
            now = time.monotonic()
            if now - self._last_sync >= DISK_SYNC_SECONDS:
                os.fsync(self._fh.fileno())
                self._last_sync = now

    def close(self) -> None:
        with self._lock:
            try:
                self._fh.flush()
                os.fsync(self._fh.fileno())
            except OSError:
                pass
            try:
                self._fh.close()
            except OSError:
                pass


class BreathingLog(CsvLog):
    """getSniffs.py columns, plus the empty trigger columns the suite writes.

    A pressure sample leaves Trigger and trigger_id empty. Stage 1 writes
    no trigger rows.
    """

    columns = ["Unix Time", "Nasal Pressure", "Trigger", "trigger_id"]

    def __init__(self, path):
        super().__init__(Path(path), self.columns)

    def write_sample(self, unix_time: float, nasal_pressure: float) -> None:
        self.write(
            {
                "Unix Time": format_timestamp(unix_time),
                "Nasal Pressure": format(float(nasal_pressure), ".6f"),
                "Trigger": "",
                "trigger_id": "",
            }
        )


class EegLog(CsvLog):
    """Electroencephalography samples in the suite layout.

    Channel values use the same three-decimal text as sniff_sync.records.
    Stage 1 writes no trigger rows, but the kind, label, and trigger_id
    columns stay in the file so later readers still see the suite format.
    """

    columns = ["unix_time", "kind", "label", "trigger_id", "counter"] + list(EPOC_CHANNELS)

    def __init__(self, path):
        super().__init__(Path(path), self.columns)

    def write_sample(self, unix_time: float, channels: dict, counter="") -> None:
        row = {
            "unix_time": format_timestamp(unix_time),
            "kind": "sample",
            "label": "",
            "trigger_id": "",
            "counter": "" if counter is None else counter,
        }
        for name in EPOC_CHANNELS:
            value = channels.get(name, "")
            row[name] = "" if value == "" or value is None else format(float(value), ".3f")
        self.write(row)


class GyroLog(CsvLog):
    """Two-axis gyroscope samples from the original Emotiv EPOC headset."""

    columns = ["unix_time", "gyro_x", "gyro_y"]

    def __init__(self, path):
        super().__init__(Path(path), self.columns)

    def write_sample(self, unix_time: float, gyro_x: float, gyro_y: float) -> None:
        self.write(
            {
                "unix_time": format_timestamp(unix_time),
                "gyro_x": format(float(gyro_x), ".3f"),
                "gyro_y": format(float(gyro_y), ".3f"),
            }
        )
