"""Start and stop one recording session at a time.

The first button press creates a session folder named by the start time
and starts the sources. The next press stops every source and closes
every file. Control-C and a termination signal also stop cleanly.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from raspberry_pi.recorder import __version__
from raspberry_pi.recorder.button import Button, SimulatedButton
from raspberry_pi.recorder.sources import (
    BREATHING_SAMPLE_RATE_HZ,
    EEG_SAMPLE_RATE_HZ,
    GYRO_SAMPLE_RATE_HZ,
    SampleSource,
    SimulatedBreathingSource,
    SimulatedEpocSource,
)
from raspberry_pi.recorder.writers import BreathingLog, EegLog, GyroLog


def software_commit() -> str:
    """Return the current git commit, or an empty string if git cannot say."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return ""
    if result.returncode != 0:
        return ""
    return (result.stdout or "").strip()


def session_folder_name(start_unix: float) -> str:
    """Name a session folder from its Unix start time, in Coordinated Universal Time."""
    stamp = datetime.fromtimestamp(start_unix, tz=timezone.utc)
    microseconds = int(round((start_unix - int(start_unix)) * 1_000_000))
    if microseconds >= 1_000_000:
        stamp = datetime.fromtimestamp(int(start_unix) + 1, tz=timezone.utc)
        microseconds = 0
    return stamp.strftime("%Y%m%dT%H%M%S") + ("%06d" % microseconds) + "Z"


class Recorder:
    """Record simulated breathing, electroencephalography, and gyroscope samples."""

    def __init__(
        self,
        output_directory,
        button: Button | None = None,
        breathing_source: SampleSource | None = None,
        epoc_source: SampleSource | None = None,
    ):
        self.output_directory = Path(output_directory)
        self.button = button if button is not None else SimulatedButton()
        self.breathing_source = breathing_source if breathing_source is not None else SimulatedBreathingSource()
        self.epoc_source = epoc_source if epoc_source is not None else SimulatedEpocSource()
        self.session_directory = None
        self._recording = threading.Event()
        self._shutdown = threading.Event()
        self._session_closed = threading.Event()
        self._session_closed.set()
        self._threads = []
        self._breathing_log = None
        self._eeg_log = None
        self._gyro_log = None
        self._start_unix = None
        self._lock = threading.Lock()

    def request_shutdown(self) -> None:
        """Ask the run loop to stop. Used by Control-C, a termination signal, and tests."""
        self._shutdown.set()
        self.button.press()

    def run(self) -> None:
        self.output_directory.mkdir(parents=True, exist_ok=True)
        previous_int = signal.getsignal(signal.SIGINT)
        previous_term = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)
        try:
            print("Press Enter to start recording. Press Enter again to stop. Control-C also stops.")
            while not self._shutdown.is_set():
                if not self.button.wait_for_press(timeout=0.2):
                    continue
                if self._shutdown.is_set():
                    break
                if not self._recording.is_set():
                    self.start_session()
                else:
                    self.stop_session()
                    print("Stopped. Press Enter to start another session, or Control-C to leave.")
        finally:
            if self._recording.is_set():
                self.stop_session()
            self.button.close()
            signal.signal(signal.SIGINT, previous_int)
            signal.signal(signal.SIGTERM, previous_term)

    def _handle_signal(self, signum, frame) -> None:
        self.request_shutdown()

    def start_session(self) -> Path:
        with self._lock:
            if self._recording.is_set():
                return self.session_directory
            start_unix = time.time()
            folder = self.output_directory / session_folder_name(start_unix)
            suffix = 1
            while folder.exists():
                folder = self.output_directory / (session_folder_name(start_unix) + "_%d" % suffix)
                suffix += 1
            folder.mkdir(parents=True, exist_ok=False)
            self.session_directory = folder
            self._start_unix = start_unix
            self._breathing_log = BreathingLog(folder / "breathing.csv")
            self._eeg_log = EegLog(folder / "eeg.csv")
            self._gyro_log = GyroLog(folder / "gyro.csv")
            self.breathing_source.open()
            self.epoc_source.open()
            self._session_closed.clear()
            self._recording.set()
            self._threads = [
                threading.Thread(target=self._run_breathing, name="breathing", daemon=True),
                threading.Thread(target=self._run_epoc, name="epoc", daemon=True),
            ]
            for thread in self._threads:
                thread.start()
            print("Recording to %s" % folder)
            return folder

    def stop_session(self) -> None:
        with self._lock:
            if not self._recording.is_set():
                return
            self._recording.clear()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self.breathing_source.close()
        self.epoc_source.close()
        if self._breathing_log is not None:
            self._breathing_log.close()
        if self._eeg_log is not None:
            self._eeg_log.close()
        if self._gyro_log is not None:
            self._gyro_log.close()
        stop_unix = time.time()
        self._write_session_info(stop_unix)
        self._threads = []
        self._session_closed.set()
        print("Closed %s" % self.session_directory)

    def wait_until_closed(self, timeout=None) -> bool:
        return self._session_closed.wait(timeout)

    def _run_breathing(self) -> None:
        while self._recording.is_set():
            sample = self.breathing_source.read()
            if sample is None:
                break
            if not self._recording.is_set():
                break
            self._breathing_log.write_sample(sample["unix_time"], sample["nasal_pressure"])

    def _run_epoc(self) -> None:
        while self._recording.is_set():
            sample = self.epoc_source.read()
            if sample is None:
                break
            if not self._recording.is_set():
                break
            unix_time = sample["unix_time"]
            self._eeg_log.write_sample(unix_time, sample["channels"], counter=sample.get("counter", ""))
            self._gyro_log.write_sample(unix_time, sample["gyro_x"], sample["gyro_y"])

    def _write_session_info(self, stop_unix: float) -> None:
        info = {
            "start_unix": self._start_unix,
            "stop_unix": stop_unix,
            "breathing_sample_rate_hz": BREATHING_SAMPLE_RATE_HZ,
            "eeg_sample_rate_hz": EEG_SAMPLE_RATE_HZ,
            "gyro_sample_rate_hz": GYRO_SAMPLE_RATE_HZ,
            "sources_simulated": bool(self.breathing_source.simulated and self.epoc_source.simulated),
            "software_version": __version__,
            "git_commit": software_commit(),
        }
        path = self.session_directory / "session.json"
        with open(path, "w") as handle:
            json.dump(info, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
