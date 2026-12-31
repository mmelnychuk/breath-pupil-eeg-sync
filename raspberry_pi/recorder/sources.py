"""Sample sources behind one small interface.

A later serial breathing reader and a later Emotiv EPOC reader should
implement the same methods: open, read, and close. Stage 1 only ships
simulated sources. Each read returns one sample, or waits until the next
sample is due.
"""

from __future__ import annotations

import math
import time

from raspberry_pi.recorder.writers import EPOC_CHANNELS

BREATHING_SAMPLE_RATE_HZ = 20.0
EEG_SAMPLE_RATE_HZ = 128.0
GYRO_SAMPLE_RATE_HZ = 128.0


class SampleSource:
    """Common interface for one timed stream.

    name: short stream name used in messages.
    sample_rate_hz: intended samples per second.
    simulated: True when the numbers are invented rather than read from hardware.
    """

    name = "source"
    sample_rate_hz = 0.0
    simulated = True

    def open(self) -> None:
        raise NotImplementedError

    def read(self):
        """Return the next sample dict, or None if the source has ended."""
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class _PacedClock:
    """Emit samples on a steady schedule using one Unix clock."""

    def __init__(self, sample_rate_hz: float):
        self.interval = 1.0 / float(sample_rate_hz)
        self._next = None
        self._origin_monotonic = None

    def start(self) -> None:
        self._origin_monotonic = time.monotonic()
        self._next = self._origin_monotonic

    def wait_for_next(self) -> float:
        """Sleep until the next sample is due. Return elapsed seconds since start."""
        now = time.monotonic()
        delay = self._next - now
        if delay > 0:
            time.sleep(delay)
        elapsed = time.monotonic() - self._origin_monotonic
        self._next += self.interval
        return elapsed


class SimulatedBreathingSource(SampleSource):
    """Invent nasal pressure at 20 samples per second.

    That is the rate Michael Melnychuk's getSniffs.py reads from the
    Sniff Logic sensor over Universal Serial Bus serial. The waveform is
    a slow sine, the same shape the suite simulator uses.
    """

    name = "breathing"
    sample_rate_hz = BREATHING_SAMPLE_RATE_HZ
    simulated = True

    def __init__(self):
        self._clock = _PacedClock(self.sample_rate_hz)
        self._open = False

    def open(self) -> None:
        self._clock.start()
        self._open = True

    def read(self):
        if not self._open:
            return None
        elapsed = self._clock.wait_for_next()
        pressure = 0.25 * math.sin(2 * math.pi * 0.25 * elapsed)
        return {
            "unix_time": time.time(),
            "nasal_pressure": pressure,
        }

    def close(self) -> None:
        self._open = False


class SimulatedEpocSource(SampleSource):
    """Invent original Emotiv EPOC packets at 128 samples per second.

    Each packet carries the fourteen electroencephalography channels and
    the two gyroscope axes. Channel values use the same numeric scale the
    suite stores: the decoder multiplies each 14-bit level by 0.5151515151.
    Gyroscope values are raw sensor numbers, not calibrated degrees.
    """

    name = "epoc"
    sample_rate_hz = EEG_SAMPLE_RATE_HZ
    simulated = True

    def __init__(self):
        self._clock = _PacedClock(self.sample_rate_hz)
        self._open = False
        self._counter = 0

    def open(self) -> None:
        self._clock.start()
        self._counter = 0
        self._open = True

    def read(self):
        if not self._open:
            return None
        elapsed = self._clock.wait_for_next()
        unix_time = time.time()
        delta_amplitude = 40.0 + 20.0 * math.sin(2 * math.pi * 0.05 * elapsed)
        alpha_amplitude = 25.0 + 15.0 * math.sin(2 * math.pi * 0.08 * elapsed + 1.0)
        channels = {}
        for index, name in enumerate(EPOC_CHANNELS):
            phase = 0.15 * index
            channels[name] = (
                400.0
                + delta_amplitude * math.sin(2 * math.pi * 2.0 * elapsed + phase)
                + alpha_amplitude * math.sin(2 * math.pi * 10.0 * elapsed + phase)
            )
        # Typical resting readings noted in the emokit announcement are
        # about 102 on the X axis and 204 on the Y axis. Those numbers
        # have not been checked on this headset.
        gyro_x = 102.0 + 8.0 * math.sin(2 * math.pi * 0.3 * elapsed)
        gyro_y = 204.0 + 8.0 * math.cos(2 * math.pi * 0.3 * elapsed)
        sample = {
            "unix_time": unix_time,
            "counter": self._counter,
            "channels": channels,
            "gyro_x": gyro_x,
            "gyro_y": gyro_y,
        }
        self._counter = (self._counter + 1) % 128
        return sample

    def close(self) -> None:
        self._open = False
