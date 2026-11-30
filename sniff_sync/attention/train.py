"""Train the attention network on labelled recordings or on the simulator.

Channel scaling is computed from the training windows only, then applied to
the validation windows. Early stopping watches the mean correlation, within
each validation session, between the prediction and the label, and restores
the best epoch. The target is the label at the last sample of each
30-second window.

When several sessions are given, the last portion is held out as whole
sessions. When only one session is given, the last fifth of its windows is
held out. Those windows still overlap the training windows by most of their
30 seconds, so a single-session run is only a check that training runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sniff_sync.attention.model import (
    LABELLED_TRAINING_NOTE,
    SIMULATED_TRAINING_NOTE,
    build_conv_gru,
    forward_numpy,
    require_torch,
    save_checkpoint,
)
from sniff_sync.attention.oscillator import observation_traces, simulate_dataset
from sniff_sync.attention.preprocess import (
    SAMPLE_RATE_HZ,
    STRIDE_SAMPLES,
    WINDOW_SAMPLES,
    apply_channel_std,
    channel_standard_deviation,
    feature_channel_names,
    prediction_end_indices,
    prepare_windows,
)
from sniff_sync.attention.recording import find_label_file, find_sessions, load_aligned_recording


def windows_from_records(records, channel_std=None):
    """Stack 30-second windows from records that each have traces and attention."""
    features = []
    targets = []
    session_ids = []
    for record in records:
        traces = np.asarray(record["traces"], dtype=float)
        attention = np.asarray(record["attention"], dtype=float).reshape(-1)
        if attention.shape != (traces.shape[1],):
            raise ValueError("Session %s attention does not match its traces." % record.get("session_id"))
        ends = prediction_end_indices(traces.shape[1])
        window, kept = prepare_windows(traces, ends, channel_std=channel_std)
        labels = attention[kept]
        good = np.isfinite(labels)
        if not np.any(good):
            continue
        features.append(window[good])
        targets.append(labels[good].astype(np.float32))
        session_ids.append(np.full(int(np.sum(good)), int(record["session_id"]), dtype=int))
    if not features:
        raise ValueError(
            "No usable windows. Each session needs at least 30 seconds at 10 hertz "
            "and an attention label at the end of a window."
        )
    return {
        "features": np.concatenate(features, axis=0),
        "targets": np.concatenate(targets, axis=0),
        "session_ids": np.concatenate(session_ids, axis=0),
    }


def _pearson(left, right):
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.size < 2 or np.std(left) < 1e-12 or np.std(right) < 1e-12:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def mean_session_correlation(targets, predicted, session_ids):
    scores = []
    for session_id in np.unique(session_ids):
        mask = session_ids == session_id
        scores.append(_pearson(targets[mask], predicted[mask]))
    if not scores:
        return 0.0
    return float(np.mean(scores))


def _split_records(records, validation_fraction):
    """Hold out whole sessions when there is more than one."""
    if len(records) < 2:
        return records, []
    n_val = int(round(len(records) * float(validation_fraction)))
    n_val = min(max(1, n_val), len(records) - 1)
    return records[:-n_val], records[-n_val:]


def _split_one_session_windows(table, validation_fraction):
    """Last fraction of one session's windows, in time order."""
    if int(table["targets"].size) < 2:
        raise ValueError(
            "Need at least two 30-second windows so one can be held out for early stopping. "
            "Record more than 31 seconds, or add a second session."
        )
    n_val = int(round(table["targets"].size * float(validation_fraction)))
    n_val = min(max(1, n_val), table["targets"].size - 1)
    train = {key: value[:-n_val] for key, value in table.items()}
    validation = {key: value[-n_val:] for key, value in table.items()}
    return train, validation


def records_from_simulator(
    n_sessions,
    duration_seconds=120.0,
    seed=0,
    coupled=True,
    n_validation=None,
):
    """Simulated sessions split into training and validation.

    Validation sessions are extra draws with the same seed sequence as
    ``simulate_dataset``, placed after the training sessions. They are not
    used to compute channel scaling.
    """
    n_sessions = int(n_sessions)
    if n_validation is None:
        n_validation = max(1, n_sessions // 10)
    n_validation = int(n_validation)
    sessions = simulate_dataset(
        n_sessions=n_sessions + n_validation,
        duration_seconds=float(duration_seconds),
        coupled=bool(coupled),
        seed=int(seed),
    )
    records = []
    for session in sessions:
        records.append(
            {
                "session_id": int(session.session_id),
                "traces": observation_traces(session),
                "attention": np.asarray(session.attention, dtype=float),
            }
        )
    return records[:n_sessions], records[n_sessions:]


def records_from_recordings(paths, pupil_offset=None, channels=None):
    """Labelled session directories. Each one must contain an attention file."""
    records = []
    missing = []
    for index, session in enumerate(find_sessions(paths)):
        if find_label_file(session) is None:
            missing.append(str(session))
            continue
        times, traces, labels = load_aligned_recording(
            session, pupil_offset=pupil_offset, channels=channels
        )
        del times
        records.append(
            {
                "session_id": index,
                "traces": traces,
                "attention": labels,
                "path": str(session),
            }
        )
    if missing:
        raise ValueError(
            "These sessions have no attention.csv (columns: unix time, attention, "
            "with 0 as a lapse and 1 as on-task):\n  %s" % "\n  ".join(missing)
        )
    if not records:
        raise ValueError("No labelled recordings were found.")
    return records


def train_model(
    train_records,
    validation_records=None,
    output=None,
    epochs=30,
    patience=7,
    min_epochs=5,
    batch_size=64,
    learning_rate=1e-3,
    weight_decay=1e-4,
    seed=0,
    trained_on="labelled recordings",
    validation_fraction=0.2,
):
    """Fit a new network and save it, scaling included, to ``output``.

    Returns the path and a small summary. ``trained_on`` is stored in the
    file so the live view can say whether the weights are still the
    simulated ones.
    """
    torch, nn = require_torch()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    validation_records = list(validation_records or [])
    train_records = list(train_records)
    if not validation_records:
        train_records, validation_records = _split_records(train_records, validation_fraction)
    if validation_records:
        train_table = windows_from_records(train_records)
        validation_table = windows_from_records(validation_records)
    else:
        train_table, validation_table = _split_one_session_windows(
            windows_from_records(train_records), validation_fraction
        )
    scale = channel_standard_deviation(train_table["features"])
    train_table["features"] = apply_channel_std(train_table["features"], scale)
    validation_table["features"] = apply_channel_std(validation_table["features"], scale)

    module = build_conv_gru(seed=int(seed))
    optimizer = torch.optim.Adam(module.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
    features = train_table["features"]
    targets = train_table["targets"].astype(np.float32)
    generator = np.random.default_rng(int(seed))
    best_score = -1e9
    best_state = None
    best_epoch = 0
    since_improvement = 0
    history = []
    n_epochs = max(1, int(epochs))
    for epoch in range(1, n_epochs + 1):
        module.train()
        order = generator.permutation(targets.size)
        losses = []
        for start in range(0, targets.size, int(batch_size)):
            chosen = order[start : start + int(batch_size)]
            batch_features = torch.from_numpy(np.ascontiguousarray(features[chosen], dtype=np.float32))
            batch_targets = torch.from_numpy(np.ascontiguousarray(targets[chosen], dtype=np.float32))
            predicted = module(batch_features)
            loss = torch.mean((predicted - batch_targets) ** 2)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(module.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.item()))
        validation_prediction = forward_numpy(module, validation_table["features"])
        score = mean_session_correlation(
            validation_table["targets"], validation_prediction, validation_table["session_ids"]
        )
        history.append(
            {
                "epoch": epoch,
                "train_mse": float(np.mean(losses)) if losses else float("nan"),
                "val_mean_session_r": score,
            }
        )
        if score > best_score + 1e-4:
            best_score = score
            best_epoch = epoch
            since_improvement = 0
            best_state = {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
        else:
            since_improvement += 1
        if epoch >= min(int(min_epochs), n_epochs) and since_improvement >= int(patience):
            break
    if best_state is not None:
        module.load_state_dict(best_state)
    module.eval()
    note = SIMULATED_TRAINING_NOTE if trained_on == "simulated" else LABELLED_TRAINING_NOTE
    metadata = {
        "trained_on": trained_on,
        "note": note,
        "best_epoch": int(best_epoch),
        "best_val_r": float(best_score),
        "seed": int(seed),
        "n_train_windows": int(train_table["targets"].size),
        "n_validation_windows": int(validation_table["targets"].size),
        "n_train_sessions": int(len(np.unique(train_table["session_ids"]))),
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "window_samples": WINDOW_SAMPLES,
        "stride_samples": STRIDE_SAMPLES,
        "channel_names": list(feature_channel_names()),
        "history": history,
    }
    destination = None
    if output:
        destination = str(save_checkpoint(Path(output), module, scale, metadata))
    return {
        "path": destination,
        "channel_std": scale,
        "module": module,
        "metadata": metadata,
    }
