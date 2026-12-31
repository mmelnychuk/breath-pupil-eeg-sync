"""Command line: python3 -m raspberry_pi.recorder --output recordings"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from raspberry_pi.recorder.recorder import Recorder


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Record simulated breathing, electroencephalography, and gyroscope "
            "samples on one Unix clock. Press Enter to start and again to stop."
        )
    )
    parser.add_argument(
        "--output",
        default="recordings",
        help="Directory that will hold one folder per session. Default: recordings",
    )
    args = parser.parse_args(argv)
    recorder = Recorder(Path(args.output))
    recorder.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
