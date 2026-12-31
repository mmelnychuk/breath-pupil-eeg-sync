"""Start and stop control behind one small interface.

Stage 1 uses a simulated button: press Enter in the terminal, or call
press() from a test. A later physical button on the Raspberry Pi would
replace this class. gpiozero is not required now.
"""

from __future__ import annotations

import sys
import threading


class Button:
    """Common interface for a press that starts or stops recording."""

    def wait_for_press(self, timeout=None) -> bool:
        """Block until a press arrives. Return False if the wait timed out."""
        raise NotImplementedError

    def press(self) -> None:
        """Deliver a press. Tests use this. A physical button would not need it."""
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class SimulatedButton(Button):
    """Terminal Enter key, plus a programmatic press for tests.

    When listen_stdin is true and standard input is a terminal, a
    background thread treats each Enter as a press.
    """

    def __init__(self, listen_stdin: bool = True):
        self._pressed = threading.Event()
        self._closed = threading.Event()
        self._listen_stdin = bool(listen_stdin) and sys.stdin is not None
        self._thread = None
        if self._listen_stdin:
            self._thread = threading.Thread(target=self._read_stdin, name="simulated-button", daemon=True)
            self._thread.start()

    def _read_stdin(self) -> None:
        while not self._closed.is_set():
            try:
                line = sys.stdin.readline()
            except (OSError, ValueError):
                return
            if line == "":
                return
            self.press()

    def wait_for_press(self, timeout=None) -> bool:
        arrived = self._pressed.wait(timeout)
        if arrived:
            self._pressed.clear()
            return True
        return False

    def press(self) -> None:
        self._pressed.set()

    def close(self) -> None:
        self._closed.set()
        self._pressed.set()


# Place where a General Purpose Input Output (GPIO) button would be wired
# in later, for example with gpiozero:
#
#     from gpiozero import Button as GpioZeroButton
#
#     class GpioButton(Button):
#         def __init__(self, pin=17):
#             self._device = GpioZeroButton(pin)
#             self._pressed = threading.Event()
#             self._device.when_pressed = self._pressed.set
#
#         def wait_for_press(self, timeout=None) -> bool:
#             arrived = self._pressed.wait(timeout)
#             if arrived:
#                 self._pressed.clear()
#             return arrived
#
#         def press(self) -> None:
#             self._pressed.set()
#
#         def close(self) -> None:
#             self._device.close()
#
# gpiozero is not imported here, and it does not need to be installed
# for stage 1.
