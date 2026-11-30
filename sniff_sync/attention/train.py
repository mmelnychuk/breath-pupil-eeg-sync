"""Train the attention network on simulated sessions or on labelled recordings.

The loop matches the published run. The loss is the mean squared error.
Adam uses a learning rate of 0.001 and a weight decay of 0.0001, and the
gradient is clipped at 5. Early stopping watches the mean per-session
correlation on the validation sessions, waits at least 5 epochs, stops after
7 epochs without an improvement, and never runs more than 30 epochs unless
asked. The weights from the best validation epoch are the ones that are saved.

Channel scales are the per-channel standard deviation of the training
windows only. Validation windows are divided by those same numbers.

A labelled recording is a session directory plus ``attention.csv`` with
columns ``unix_time`` and ``attention`` (0 lapse, 1 on-task). The traces are
the same 10 hertz breathing, pupil diameter, delta envelope and alpha
envelope that a prediction uses.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sniff_sync.attention.constants import (
    PUBLISHED_DURATION_SECONDS,
    PUBLISHED_N_TRAIN,
    PUBLISHED_POOL_SEED,
    SAMPLE_RATE_HZ,
)
from sniff_sync.attention.model import RECORDINGS_CAVEAT, SIMULATED_CAVEAT, save_checkpoint
from sniff_sync.attention.preprocess import (
    ChannelStat,
    align_attention,
    apply_channel_std,
    find_attention_file,
    load_attention_csv,
    prepare_traces,
    traces_from_recording,
    window_features,
)
from sniff_sync.attention.simulate import simulate_dataset

LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH = 64
MAX_EPOCHS = 30
PATIENCE = 7
MIN_EPOCHS = 5


def _features_for_session(session, training_grid):
    traces, grid = prepare_traces(
        session.breathing,
        session.pupil,
        session.delta,
        session.alpha,
        sample_rate_hz=session.sample_rate_hz,
    )
    features, ends = window_features(traces, training_grid=training_grid)
    if ends.size == 0:
        return None
    return {
        "features": features,
        "targets": np.asarray(session.attention, dtype=np.float64)[ends].astype(np.float32),
        "session_id": int(session.session_id),
    }


def _concat(parts):
    return {
        "features": np.concatenate([part["features"] for part in parts], axis=0),
        "targets": np.concatenate([part["targets"] for part in parts], axis=0),
        "session_ids": np.concatenate(
            [np.full(part["targets"].shape, part["session_id"], dtype=int) for part in parts], axis=0
        ),
    }


def packs_from_sessions(sessions, training_grid=False):
    """Windows for each session that is long enough. Sessions with no window are skipped."""
    parts = []
    for session in sessions:
        part = _features_for_session(session, training_grid=training_grid)
        if part is not None:
            parts.append(part)
    if not parts:
        raise ValueError("None of the sessions produced a 30-second window.")
    return _concat(parts)


def channel_std_from_sessions(sessions, training_grid=False):
    """Training-session channel scales, without holding every window at once."""
    stat = ChannelStat()
    found = False
    for session in sessions:
        part = _features_for_session(session, training_grid=training_grid)
        if part is None:
            continue
        stat.add(part["features"])
        found = True
    if not found:
        raise ValueError("None of the sessions produced a 30-second window.")
    return stat.std()


def published_channel_std(n_sessions=PUBLISHED_N_TRAIN, seed=PUBLISHED_POOL_SEED, duration_seconds=PUBLISHED_DURATION_SECONDS):
    """Scales for the shipped weights: 80 coupled sessions, seed 20261130.

    The original weight file stored the state dictionary only. These scales
    are recomputed from the same pool the weights were trained on, using the
    window grid that training used (one window a second, first 14 dropped).
    """
    sessions = simulate_dataset(
        n_sessions=n_sessions,
        duration_seconds=duration_seconds,
        coupled=True,
        seed=seed,
    )
    return channel_std_from_sessions(sessions, training_grid=True)


def _mean_session_correlation(true, predicted, session_ids):
    scores = []
    for session_id in np.unique(session_ids):
        mask = session_ids == session_id
        if np.std(true[mask]) < 1e-12 or np.std(predicted[mask]) < 1e-12:
            scores.append(0.0)
        else:
            scores.append(float(np.corrcoef(true[mask], predicted[mask])[0, 1]))
    return float(np.mean(scores)) if scores else 0.0


def train_network(
    train_pack,
    val_pack,
    channel_std,
    *,
    seed=0,
    epochs=MAX_EPOCHS,
    patience=PATIENCE,
    min_epochs=MIN_EPOCHS,
    learning_rate=LR,
    weight_decay=WEIGHT_DECAY,
):
    """Fit a new network. Returns ``(model, history)`` with the best epoch restored."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from sniff_sync.attention.model import ConvGRU, forward_numpy

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = ConvGRU(seed=int(seed))
    train_features = apply_channel_std(train_pack["features"], channel_std)
    val_features = apply_channel_std(val_pack["features"], channel_std)
    optimiser = torch.optim.Adam(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
    inputs = torch.tensor(np.ascontiguousarray(train_features), dtype=torch.float32)
    targets = torch.tensor(np.ascontiguousarray(train_pack["targets"]), dtype=torch.float32)
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=BATCH, shuffle=True)
    best_score = -1e9
    best_state = None
    best_epoch = 0
    quiet = 0
    history = []
    limit = max(1, int(epochs))
    for epoch in range(1, limit + 1):
        model.train()
        losses = []
        for batch_inputs, batch_targets in loader:
            predicted = model(batch_inputs)
            loss = torch.mean((predicted - batch_targets) ** 2)
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            losses.append(float(loss.item()))
        model.eval()
        val_predicted = forward_numpy(model, val_features)
        val_score = _mean_session_correlation(val_pack["targets"], val_predicted, val_pack["session_ids"])
        val_mse = float(np.mean((val_predicted - val_pack["targets"]) ** 2))
        history.append(
            {
                "epoch": epoch,
                "train_mse": float(np.mean(losses)) if losses else float("nan"),
                "val_mse": val_mse,
                "val_mean_session_r": val_score,
            }
        )
        if val_score > best_score + 1e-4:
            best_score = val_score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
            quiet = 0
        else:
            quiet += 1
        if epoch >= int(min_epochs) and quiet >= int(patience):
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {
        "history": history,
        "best_epoch": best_epoch,
        "best_val_mean_session_r": best_score,
        "n_epochs": len(history),
    }


def _write(path, model, channel_std, trained_on, extra):
    caveat = SIMULATED_CAVEAT if trained_on == "simulated" else RECORDINGS_CAVEAT
    metadata = {
        "trained_on": trained_on,
        "caveat": caveat,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "window_seconds": 30.0,
        "normalisation": "per-channel population standard deviation of the training windows; the mean is not subtracted",
    }
    metadata.update(extra)
    return save_checkpoint(path, model, channel_std, metadata)


def train_on_simulated(
    output,
    n_sessions=8,
    n_validation=2,
    seed=PUBLISHED_POOL_SEED,
    model_seed=0,
    duration_seconds=120.0,
    epochs=MAX_EPOCHS,
):
    """Train on new draws from the oscillator simulator.

    The default is a short run so it can be tried. The published weights used
    80 training sessions of 480 seconds and 8 validation sessions, with pool
    seed 20261130. Pass those numbers to repeat that setup. The validation
    sessions are the ones simulated after the training sessions, so they do
    not share a seed with them.
    """
    n_sessions = int(n_sessions)
    n_validation = int(n_validation)
    if n_sessions < 1 or n_validation < 1:
        raise ValueError("Simulated training needs at least one training session and one validation session.")
    sessions = simulate_dataset(
        n_sessions=n_sessions + n_validation,
        duration_seconds=float(duration_seconds),
        coupled=True,
        seed=int(seed),
    )
    train_sessions = sessions[:n_sessions]
    val_sessions = sessions[n_sessions:]
    channel_std = channel_std_from_sessions(train_sessions, training_grid=False)
    train_pack = packs_from_sessions(train_sessions, training_grid=False)
    val_pack = packs_from_sessions(val_sessions, training_grid=False)
    model, history = train_network(train_pack, val_pack, channel_std, seed=int(model_seed), epochs=epochs)
    path = _write(
        output,
        model,
        channel_std,
        "simulated",
        {
            "n_train_sessions": n_sessions,
            "n_validation_sessions": n_validation,
            "pool_seed": int(seed),
            "model_seed": int(model_seed),
            "duration_seconds": float(duration_seconds),
            "best_epoch": history["best_epoch"],
            "best_val_mean_session_r": history["best_val_mean_session_r"],
        },
    )
    return path, history


class _RecordingSession:
    """The same fields the simulator sessions have, filled from a directory."""

    def __init__(self, session_id, traces, attention):
        self.session_id = int(session_id)
        self.sample_rate_hz = SAMPLE_RATE_HZ
        self.breathing = traces["breathing"]
        self.pupil = traces["pupil"]
        self.delta = traces["delta"]
        self.alpha = traces["alpha"]
        self.attention = attention


def _load_labelled(path, session_id):
    root = Path(path)
    loaded = traces_from_recording(root)
    label_path = find_attention_file(root)
    if label_path is None:
        raise ValueError("No attention.csv in %s. Add unix_time and attention columns." % root)
    label_time, label_values = load_attention_csv(label_path)
    attention = align_attention(loaded["time_seconds"], label_time, label_values)
    return _RecordingSession(session_id, loaded, attention)


def train_on_recordings(output, recordings, validation=None, model_seed=0, epochs=MAX_EPOCHS):
    """Train on session directories that contain attention.csv.

    With two or more recordings and no validation list, the last recording is
    held out. With one recording, the last fifth of its windows is held out.
    Channel scales come from the training windows only.
    """
    recordings = [Path(path) for path in recordings]
    if not recordings:
        raise ValueError("Pass at least one labelled recording.")
    validation = [Path(path) for path in (validation or [])]
    if validation:
        train_sessions = [_load_labelled(path, index) for index, path in enumerate(recordings)]
        val_sessions = [_load_labelled(path, index) for index, path in enumerate(validation)]
        channel_std = channel_std_from_sessions(train_sessions, training_grid=False)
        train_pack = packs_from_sessions(train_sessions, training_grid=False)
        val_pack = packs_from_sessions(val_sessions, training_grid=False)
    elif len(recordings) >= 2:
        train_sessions = [_load_labelled(path, index) for index, path in enumerate(recordings[:-1])]
        val_sessions = [_load_labelled(recordings[-1], 0)]
        channel_std = channel_std_from_sessions(train_sessions, training_grid=False)
        train_pack = packs_from_sessions(train_sessions, training_grid=False)
        val_pack = packs_from_sessions(val_sessions, training_grid=False)
    else:
        session = _load_labelled(recordings[0], 0)
        part = _features_for_session(session, training_grid=False)
        if part is None or part["targets"].size < 5:
            raise ValueError("The recording needs at least five 30-second windows to train and validate.")
        split = max(1, int(round(part["targets"].size * 0.8)))
        if split >= part["targets"].size:
            split = part["targets"].size - 1
        train_part = {
            "features": part["features"][:split],
            "targets": part["targets"][:split],
            "session_id": 0,
        }
        val_part = {
            "features": part["features"][split:],
            "targets": part["targets"][split:],
            "session_id": 1,
        }
        stat = ChannelStat()
        stat.add(train_part["features"])
        channel_std = stat.std()
        train_pack = _concat([train_part])
        val_pack = _concat([val_part])
    # Windows whose label was missing are dropped. align_attention leaves
    # those as not-a-number, and a not-a-number target would poison the loss.
    train_pack = _drop_missing_targets(train_pack)
    val_pack = _drop_missing_targets(val_pack)
    if train_pack["targets"].size == 0 or val_pack["targets"].size == 0:
        raise ValueError("The attention labels do not cover any 30-second window.")
    model, history = train_network(train_pack, val_pack, channel_std, seed=int(model_seed), epochs=epochs)
    path = _write(
        output,
        model,
        channel_std,
        "recordings",
        {
            "recordings": [str(path) for path in recordings],
            "validation": [str(path) for path in validation],
            "model_seed": int(model_seed),
            "best_epoch": history["best_epoch"],
            "best_val_mean_session_r": history["best_val_mean_session_r"],
        },
    )
    return path, history


def _drop_missing_targets(pack):
    keep = np.isfinite(pack["targets"])
    return {
        "features": pack["features"][keep],
        "targets": pack["targets"][keep],
        "session_ids": pack["session_ids"][keep],
    }
