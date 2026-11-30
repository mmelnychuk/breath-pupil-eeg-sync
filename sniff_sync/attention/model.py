"""The convolutional front end and gated recurrent unit.

PyTorch is optional. If it is not installed, importing this module still
succeeds and constructing the network raises ImportError with the install
line. The rest of the capture suite does not import this module.

The architecture is the published ConvGRU: two stride-2 convolutions, a
gated recurrent unit of width 32, and a linear readout. The readout is not
passed through a sigmoid. Training used squared error against attention in
[0, 1], so a prediction is usually in that range and is not forced into it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sniff_sync.attention.constants import N_CHANNELS, channel_names
from sniff_sync.attention.files import RECORDINGS_CAVEAT, SIMULATED_CAVEAT, resolve_checkpoint

_INSTALL_HINT = "Attention prediction needs PyTorch. Install it with: pip install -e '.[attention]'"


try:
    import torch
    from torch import nn
except ImportError:  # PyTorch is optional. The rest of the suite does not need it.
    torch = None
    nn = None


def torch_available():
    return torch is not None and nn is not None


def _import_torch():
    if torch is None or nn is None:
        raise ImportError(_INSTALL_HINT)
    return torch, nn


if nn is not None:

    class ConvGRU(nn.Module):
        """Convolutional front end followed by a gated recurrent unit.

        Two convolutions shorten the 300-sample window. The recurrent unit
        reads that sequence, and a linear layer reads its final state. The
        input is shaped (batch, 12, 300).
        """

        def __init__(self, n_channels=N_CHANNELS, seed=0, hidden=32):
            super().__init__()
            torch.manual_seed(int(seed))
            self.conv = nn.Sequential(
                nn.Conv1d(n_channels, 32, 7, stride=2, padding=3),
                nn.ELU(),
                nn.Conv1d(32, 32, 7, stride=2, padding=3),
                nn.ELU(),
            )
            self.gru = nn.GRU(32, hidden, batch_first=True)
            self.head = nn.Linear(hidden, 1)

        def forward(self, features):
            encoded = self.conv(features).transpose(1, 2)
            _output, state = self.gru(encoded)
            return self.head(state[-1]).squeeze(-1)

else:

    class ConvGRU:  # type: ignore[no-redef]
        """Stand-in so the name can be imported when PyTorch is not installed."""

        def __init__(self, n_channels=N_CHANNELS, seed=0, hidden=32):
            raise ImportError(_INSTALL_HINT)


def save_checkpoint(path, model, channel_std, metadata):
    """Write the weights, the twelve channel scales, and a sidecar description."""
    torch, _nn = _import_torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = np.asarray(channel_std, dtype=np.float64).reshape(-1)
    if scale.shape != (N_CHANNELS,):
        raise ValueError("channel_std must have %d values." % N_CHANNELS)
    payload = {
        "state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        "channel_std": torch.tensor(scale, dtype=torch.float64),
    }
    for key, value in dict(metadata).items():
        if key in payload:
            raise ValueError("Metadata key %r clashes with the checkpoint." % key)
        payload[key] = value
    torch.save(payload, path)
    sidecar = {key: _jsonable(value) for key, value in dict(metadata).items()}
    sidecar["channel_std"] = [float(item) for item in scale]
    sidecar["channel_names"] = list(channel_names())
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")
    return path


def load_checkpoint(path=None, session_directory=None):
    """Load the network and the channel scales.

    Returns ``(model, channel_std, metadata)``. The model is in evaluation mode.
    """
    torch, _nn = _import_torch()
    path = resolve_checkpoint(path, session_directory=session_directory)
    if not path.is_file():
        raise FileNotFoundError("No attention weights at %s." % path)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or "state" not in blob:
        raise ValueError("%s does not contain a state dictionary." % path)
    if "channel_std" not in blob:
        raise ValueError(
            "%s has weights but no channel scales. Those scales are the per-channel "
            "standard deviations of the training windows, and the network expects them." % path
        )
    model = ConvGRU()
    model.load_state_dict(blob["state"])
    model.eval()
    scale = np.asarray(blob["channel_std"], dtype=np.float64).reshape(-1)
    metadata = {key: value for key, value in blob.items() if key not in ("state", "channel_std")}
    metadata["path"] = str(path)
    metadata.setdefault("trained_on", "simulated")
    metadata.setdefault("caveat", SIMULATED_CAVEAT if metadata["trained_on"] == "simulated" else RECORDINGS_CAVEAT)
    return model, scale, metadata


def forward_numpy(model, features, batch=256):
    """Run the network on an array of shape (n, 12, 300)."""
    torch, _nn = _import_torch()
    features = np.asarray(features, dtype=np.float32)
    if features.size == 0:
        return np.zeros(0, dtype=np.float64)
    model.eval()
    pieces = []
    tensor = torch.from_numpy(np.ascontiguousarray(features))
    with torch.no_grad():
        for start in range(0, tensor.shape[0], int(batch)):
            pieces.append(model(tensor[start : start + int(batch)]).detach().cpu().numpy())
    return np.concatenate(pieces).astype(np.float64)


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value
