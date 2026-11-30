"""Convolutional front end and a gated recurrent unit.

Importing this module does not import PyTorch. The library is loaded when a
model is built, trained, or asked to score a window.

The architecture matches the training run: two stride-2 convolutions, a
gated recurrent unit of width 32, and a linear readout of the final hidden
state. The input is 12 channels by 300 samples. The output is one number,
the attention level at the last sample, with 0 as a lapse and 1 as on-task.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sniff_sync.attention.preprocess import SAMPLE_RATE_HZ, WINDOW_SAMPLES, feature_channel_names

WEIGHTS_NAME = "conv_gru_n80_seed0.pt"

SIMULATED_TRAINING_NOTE = (
    "These weights were trained on simulated data from the 2018 coupled-oscillator model. "
    "In that simulator the attention level also scales phase noise, so a score on simulated "
    "data is not a measurement of attention in a real recording. Real-data performance is "
    "unknown until the model is retrained on labelled recordings."
)

LABELLED_TRAINING_NOTE = (
    "These weights were trained on labelled recordings. "
    "The prediction is only as trustworthy as those labels."
)


def packaged_weights():
    """Path of the weights shipped with this package."""
    return Path(__file__).resolve().parent / "weights" / WEIGHTS_NAME


def require_torch():
    """Import PyTorch, or raise an error that says how to install it."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise ImportError(
            "Attention prediction needs PyTorch. Install it with:\n"
            "  pip install -e '.[attention]'"
        ) from exc
    return torch, nn


def build_conv_gru(seed=None, n_channels=12, hidden=32):
    """An untrained network. ``seed`` fixes the initial weights for a training run."""
    torch, nn = require_torch()

    class ConvGRU(nn.Module):
        def __init__(self):
            super().__init__()
            if seed is not None:
                torch.manual_seed(int(seed))
            self.conv = nn.Sequential(
                nn.Conv1d(n_channels, 32, kernel_size=7, stride=2, padding=3),
                nn.ELU(),
                nn.Conv1d(32, 32, kernel_size=7, stride=2, padding=3),
                nn.ELU(),
            )
            self.gru = nn.GRU(32, hidden, batch_first=True)
            self.head = nn.Linear(hidden, 1)

        def forward(self, features):
            # features: (batch, channels, time) -> (batch, shortened time, 32)
            sequence = self.conv(features).transpose(1, 2)
            _outputs, hidden_state = self.gru(sequence)
            return self.head(hidden_state[-1]).squeeze(-1)

    return ConvGRU()


def forward_numpy(module, features):
    """Run a batch of windows. ``features`` is (batch, 12, 300) and already scaled."""
    torch, _nn = require_torch()
    module.eval()
    array = np.ascontiguousarray(features, dtype=np.float32)
    with torch.no_grad():
        predicted = module(torch.from_numpy(array))
    return predicted.detach().cpu().numpy().reshape(-1).astype(np.float64)


def _torch_load(path):
    torch, _nn = require_torch()
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class LoadedAttentionModel:
    """A network plus the channel scaling that has to travel with it."""

    def __init__(self, module, channel_std, metadata):
        self.module = module
        self.channel_std = np.asarray(channel_std, dtype=np.float64).reshape(-1)
        self.metadata = dict(metadata)
        self.trained_on = str(self.metadata.get("trained_on", "simulated"))
        if self.channel_std.shape != (12,):
            raise ValueError("channel_std must have 12 values, one per input channel.")
        if np.any(self.channel_std <= 0) or not np.isfinite(self.channel_std).all():
            raise ValueError("channel_std must be finite and positive.")

    def predict_features(self, features):
        """Score windows that have already been divided by ``channel_std``."""
        if features.size == 0:
            return np.zeros(0, dtype=np.float64)
        return forward_numpy(self.module, features)


def load_pretrained(path=None):
    """Load weights and the channel scaling stored in the same file.

    The file written by the original training run held the weight tensors
    only. The copy shipped here adds the per-channel standard deviations.
    A checkpoint without them is refused, because the network was trained
    on scaled channels and the scaling is not recoverable from the weights.
    """
    path = Path(path) if path else packaged_weights()
    if not path.is_file():
        raise FileNotFoundError("No attention weights at %s." % path)
    blob = _torch_load(path)
    if isinstance(blob, dict) and "state" in blob:
        state = blob["state"]
        metadata = {key: value for key, value in blob.items() if key != "state"}
    else:
        state = blob
        metadata = {}
    if "channel_std" not in metadata:
        raise ValueError(
            "The checkpoint at %s has weights but no channel scaling. "
            "Each input channel is divided by a standard deviation computed on the "
            "training sessions, and that vector has to be saved with the model." % path
        )
    module = build_conv_gru(seed=None)
    module.load_state_dict(state)
    module.eval()
    metadata.setdefault("sample_rate_hz", SAMPLE_RATE_HZ)
    metadata.setdefault("window_samples", WINDOW_SAMPLES)
    metadata.setdefault("channel_names", list(feature_channel_names()))
    metadata.setdefault(
        "note",
        SIMULATED_TRAINING_NOTE if str(metadata.get("trained_on", "simulated")) == "simulated" else LABELLED_TRAINING_NOTE,
    )
    return LoadedAttentionModel(module, metadata["channel_std"], metadata)


def save_checkpoint(path, module, channel_std, metadata):
    """Write weights and scaling into one file."""
    torch, _nn = require_torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(metadata)
    payload["channel_std"] = np.asarray(channel_std, dtype=np.float64)
    payload["state"] = {key: value.detach().cpu() for key, value in module.state_dict().items()}
    torch.save(payload, path)
    return path
