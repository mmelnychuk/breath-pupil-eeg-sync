"""Stage 1 Raspberry Pi recorder, with simulated sources and a programmatic button.

These tests use only the Python standard library, so they can run on a
Raspberry Pi or on an emulated Debian system without the capture suite.
"""

from __future__ import annotations

import csv
import json
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from raspberry_pi.recorder.button import SimulatedButton
from raspberry_pi.recorder.recorder import Recorder
from raspberry_pi.recorder.sources import (
    BREATHING_SAMPLE_RATE_HZ,
    EEG_SAMPLE_RATE_HZ,
    GYRO_SAMPLE_RATE_HZ,
)
from raspberry_pi.recorder.writers import EPOC_CHANNELS

ROOT = Path(__file__).resolve().parents[1]
# These column lists are the ones sniff_sync.records writes.
BREATHING_COLUMNS = ["Unix Time", "Nasal Pressure", "Trigger", "trigger_id"]
EEG_COLUMNS = ["unix_time", "kind", "label", "trigger_id", "counter"] + list(EPOC_CHANNELS)
GYRO_COLUMNS = ["unix_time", "gyro_x", "gyro_y"]


def _read_rows(path: Path):
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _times_from(rows, column):
    return [float(row[column]) for row in rows]


def _assert_increasing_without_large_gaps(test, times, expected_interval, slack):
    test.assertGreaterEqual(len(times), 2)
    gaps = [later - earlier for earlier, later in zip(times, times[1:])]
    test.assertTrue(all(gap > 0 for gap in gaps), "timestamps must increase")
    test.assertLessEqual(max(gaps), expected_interval + slack)


def _load_breathing_samples(path: Path):
    """Read nasal-pressure samples the same way the suite loaders do."""
    times = []
    values = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("Trigger") or "").strip():
                continue
            raw_time = (row.get("Unix Time") or "").strip()
            raw_value = (row.get("Nasal Pressure") or "").strip()
            if not raw_time or not raw_value:
                continue
            times.append(float(raw_time))
            values.append(float(raw_value))
    return times, values


def _load_eeg_samples(path: Path):
    """Read electroencephalography sample rows the same way the suite loaders do."""
    times = []
    channels = {name: [] for name in EPOC_CHANNELS}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            kind = (row.get("kind") or "").strip().lower()
            if kind and kind != "sample":
                continue
            raw_time = (row.get("unix_time") or "").strip()
            if not raw_time:
                continue
            parsed = {}
            any_value = False
            for name in EPOC_CHANNELS:
                raw = (row.get(name) or "").strip()
                if not raw:
                    parsed[name] = None
                    continue
                parsed[name] = float(raw)
                any_value = True
            if not any_value:
                continue
            times.append(float(raw_time))
            for name in EPOC_CHANNELS:
                channels[name].append(parsed[name])
    return times, channels


class RecorderSessionTests(unittest.TestCase):
    def test_programmatic_button_records_and_stops_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            button = SimulatedButton(listen_stdin=False)
            recorder = Recorder(tmp, button=button)
            started = {}

            def drive():
                time.sleep(0.2)
                button.press()
                deadline = time.time() + 3.0
                while time.time() < deadline and recorder.session_directory is None:
                    time.sleep(0.02)
                started["directory"] = recorder.session_directory
                time.sleep(2.0)
                button.press()
                recorder.wait_until_closed(timeout=3.0)
                recorder.request_shutdown()

            driver = threading.Thread(target=drive, name="test-button")
            driver.start()
            recorder.run()
            driver.join(timeout=5.0)

            session = Path(started["directory"])
            self.assertTrue(session.is_dir())
            breathing_path = session / "breathing.csv"
            eeg_path = session / "eeg.csv"
            gyro_path = session / "gyro.csv"
            info_path = session / "session.json"
            for path in (breathing_path, eeg_path, gyro_path, info_path):
                self.assertTrue(path.is_file(), path)

            breathing_header, breathing_rows = _read_rows(breathing_path)
            eeg_header, eeg_rows = _read_rows(eeg_path)
            gyro_header, gyro_rows = _read_rows(gyro_path)
            self.assertEqual(breathing_header, BREATHING_COLUMNS)
            self.assertEqual(eeg_header, EEG_COLUMNS)
            self.assertEqual(gyro_header, GYRO_COLUMNS)

            info = json.loads(info_path.read_text())
            duration = float(info["stop_unix"]) - float(info["start_unix"])
            self.assertGreater(duration, 1.5)
            self.assertLess(duration, 4.0)
            self.assertTrue(info["sources_simulated"])
            self.assertEqual(info["breathing_sample_rate_hz"], BREATHING_SAMPLE_RATE_HZ)
            self.assertEqual(info["eeg_sample_rate_hz"], EEG_SAMPLE_RATE_HZ)
            self.assertEqual(info["gyro_sample_rate_hz"], GYRO_SAMPLE_RATE_HZ)

            expected_breath = duration * BREATHING_SAMPLE_RATE_HZ
            expected_eeg = duration * EEG_SAMPLE_RATE_HZ
            expected_gyro = duration * GYRO_SAMPLE_RATE_HZ
            self.assertAlmostEqual(len(breathing_rows), expected_breath, delta=max(4.0, 0.2 * expected_breath))
            self.assertAlmostEqual(len(eeg_rows), expected_eeg, delta=max(16.0, 0.2 * expected_eeg))
            self.assertAlmostEqual(len(gyro_rows), expected_gyro, delta=max(16.0, 0.2 * expected_gyro))
            self.assertEqual(len(eeg_rows), len(gyro_rows))

            breath_times = _times_from(breathing_rows, "Unix Time")
            eeg_times = _times_from(eeg_rows, "unix_time")
            gyro_times = _times_from(gyro_rows, "unix_time")
            _assert_increasing_without_large_gaps(self, breath_times, 1.0 / BREATHING_SAMPLE_RATE_HZ, 0.05)
            _assert_increasing_without_large_gaps(self, eeg_times, 1.0 / EEG_SAMPLE_RATE_HZ, 0.03)
            _assert_increasing_without_large_gaps(self, gyro_times, 1.0 / GYRO_SAMPLE_RATE_HZ, 0.03)
            self.assertEqual(eeg_times, gyro_times)

            for row in breathing_rows:
                self.assertEqual(row["Trigger"], "")
                self.assertEqual(row["trigger_id"], "")
                self.assertNotEqual(row["Nasal Pressure"], "")
            for row in eeg_rows:
                self.assertEqual(row["kind"], "sample")
                for name in EPOC_CHANNELS:
                    self.assertNotEqual(row[name], "")

            loaded_breath_times, loaded_pressure = _load_breathing_samples(breathing_path)
            loaded_eeg_times, loaded_channels = _load_eeg_samples(eeg_path)
            self.assertEqual(len(loaded_breath_times), len(breathing_rows))
            self.assertEqual(len(loaded_eeg_times), len(eeg_rows))
            self.assertEqual(set(loaded_channels), set(EPOC_CHANNELS))
            self.assertGreater(loaded_pressure[0], -1.0)
            self.assertLess(loaded_pressure[0], 1.0)

            self.assertFalse(recorder._recording.is_set())
            self.assertTrue(recorder._session_closed.is_set())

    def test_termination_signal_closes_the_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            process = subprocess.Popen(
                [sys.executable, "-m", "raspberry_pi.recorder", "--output", tmp],
                cwd=str(ROOT),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                time.sleep(0.3)
                process.stdin.write("\n")
                process.stdin.flush()
                deadline = time.time() + 3.0
                session = None
                while time.time() < deadline:
                    folders = [path for path in Path(tmp).iterdir() if path.is_dir()]
                    if folders and (folders[0] / "breathing.csv").exists():
                        session = folders[0]
                        break
                    time.sleep(0.05)
                self.assertIsNotNone(session)
                time.sleep(0.6)
                process.send_signal(signal.SIGTERM)
                stdout, stderr = process.communicate(timeout=5.0)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate(timeout=2.0)
            self.assertEqual(process.returncode, 0, stderr)
            self.assertTrue((session / "session.json").is_file())
            self.assertTrue((session / "eeg.csv").is_file())
            self.assertTrue((session / "gyro.csv").is_file())
            info = json.loads((session / "session.json").read_text())
            self.assertGreater(info["stop_unix"], info["start_unix"])
            _header, rows = _read_rows(session / "breathing.csv")
            self.assertGreater(len(rows), 5)


def _suite_available():
    try:
        import sniff_sync.records  # noqa: F401
        import sniff_sync.nlid.load  # noqa: F401
    except ImportError:
        return False
    return True


@unittest.skipUnless(_suite_available(), "capture suite packages are not installed")
class SuiteFormatTests(unittest.TestCase):
    def test_written_columns_match_the_suite_writers(self):
        from sniff_sync.records import BreathingLog, EegLog

        self.assertEqual(BREATHING_COLUMNS, BreathingLog.columns)
        self.assertEqual(EEG_COLUMNS, EegLog.columns)

    def test_suite_loaders_read_a_recorded_session(self):
        from sniff_sync.nlid.load import load_breathing, load_eeg

        with tempfile.TemporaryDirectory() as tmp:
            button = SimulatedButton(listen_stdin=False)
            recorder = Recorder(tmp, button=button)
            recorder.start_session()
            time.sleep(0.6)
            recorder.stop_session()
            session = Path(recorder.session_directory)
            breath_times, _pressure = load_breathing(session / "breathing.csv")
            eeg_times, channels = load_eeg(session / "eeg.csv")
            self.assertGreater(len(breath_times), 5)
            self.assertGreater(len(eeg_times), 20)
            self.assertEqual(set(channels), set(EPOC_CHANNELS))


if __name__ == "__main__":
    unittest.main()
