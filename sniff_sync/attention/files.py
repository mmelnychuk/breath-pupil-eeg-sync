"""Where the attention weights live, and the wording that goes with them.

This module does not import PyTorch. The window can show the simulated-data
warning before anyone turns prediction on.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from sniff_sync.attention.constants import channel_names

BUNDLED_NAME = "conv_gru_simulated.pt"

SIMULATED_CAVEAT = (
    "Trained on simulated data from the 2018 coupled-oscillator model. "
    "In that simulator, attention also scales phase noise, so performance on a real recording "
    "is unknown until the model is retrained on labelled data."
)
RECORDINGS_CAVEAT = "Trained on labelled recordings rather than on the simulator."


def bundled_checkpoint():
    return Path(__file__).resolve().parent / BUNDLED_NAME


def bundled_metadata_path():
    return bundled_checkpoint().with_suffix(".json")


def read_metadata(path=None):
    """Read the sidecar description next to a weight file.

    A missing sidecar returns the simulated-data wording. That is what the
    weights shipped with this package were trained on.
    """
    if path is None:
        path = bundled_metadata_path()
    path = Path(path)
    if path.suffix == ".pt":
        path = path.with_suffix(".json")
    if not path.is_file():
        return {
            "trained_on": "simulated",
            "caveat": SIMULATED_CAVEAT,
            "channel_names": list(channel_names()),
        }
    return json.loads(path.read_text())


def resolve_checkpoint(path=None, session_directory=None):
    """Which weight file to load.

    An explicit path wins, then the ``SNIFF_SYNC_ATTENTION_CHECKPOINT``
    environment variable, then ``attention_model.pt`` in the session
    directory, then the weights shipped with the package.
    """
    if path:
        return Path(path)
    env = os.environ.get("SNIFF_SYNC_ATTENTION_CHECKPOINT", "").strip()
    if env:
        return Path(env)
    if session_directory:
        candidate = Path(session_directory) / "attention_model.pt"
        if candidate.is_file():
            return candidate
    return bundled_checkpoint()
