"""Rebuild the channel scaling and pack it into the shipped checkpoint.

The training run saved ``best.pt`` with the weight tensors, the best epoch,
and the validation correlation. It did not save the per-channel standard
deviations. Those are recomputed here from the same 80 coupled sessions the
weights were trained on: pool seed 20261130, 480 seconds, windows on the
training grid (the first 14 one-second windows of each session dropped, as
in that run).

The slow attention series in the original pool came from a helper that was
not in the uploaded files. This regeneration uses the series in
``oscillator.py``. The four observed traces use the uploaded amplitudes,
coupling, and phase noise, so the standard deviations are the ones that
generator produces. They are stored in the checkpoint next to the weights.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from sniff_sync.attention.model import (
    SIMULATED_TRAINING_NOTE,
    build_conv_gru,
    packaged_weights,
    require_torch,
    save_checkpoint,
)
from sniff_sync.attention.oscillator import DURATION_SECONDS, N_TRAIN, POOL_SEED, observation_traces, session_seed, simulate_session
from sniff_sync.attention.preprocess import (
    SAMPLE_RATE_HZ,
    STRIDE_SAMPLES,
    WINDOW_SAMPLES,
    feature_channel_names,
    prepare_windows,
    training_end_indices,
)


def feature_moments(session_index, pool_seed=POOL_SEED, duration_seconds=DURATION_SECONDS):
    """Sum and sum of squares of one training session's unscaled windows."""
    session = simulate_session(
        duration_seconds=float(duration_seconds),
        coupled=True,
        session_id=int(session_index),
        seed=session_seed(pool_seed, session_index, coupled=True),
    )
    traces = observation_traces(session)
    ends = training_end_indices(traces.shape[1])
    features, kept = prepare_windows(traces, ends)
    if kept.size != ends.size:
        raise RuntimeError("Session %s produced a non-finite window." % session_index)
    values = features.astype(np.float64)
    return (
        values.sum(axis=(0, 2)),
        np.square(values).sum(axis=(0, 2)),
        int(values.shape[0] * values.shape[2]),
    )


def _moments_job(task):
    session_index, pool_seed, duration_seconds = task
    return feature_moments(session_index, pool_seed=pool_seed, duration_seconds=duration_seconds)


def recompute_training_channel_std(
    n_sessions=N_TRAIN,
    pool_seed=POOL_SEED,
    duration_seconds=DURATION_SECONDS,
    workers=None,
):
    """Per-channel standard deviation on the coupled training pool."""
    tasks = [(index, int(pool_seed), float(duration_seconds)) for index in range(int(n_sessions))]
    if workers is None:
        workers = min(4, os.cpu_count() or 1)
    workers = max(1, int(workers))
    if workers == 1 or len(tasks) == 1:
        moments = [_moments_job(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            moments = list(pool.map(_moments_job, tasks))
    total = np.zeros(12, dtype=np.float64)
    squares = np.zeros(12, dtype=np.float64)
    count = 0
    for summed, squared, n_values in moments:
        total += summed
        squares += squared
        count += int(n_values)
    if count <= 0:
        raise RuntimeError("The training pool produced no windows.")
    mean = total / count
    variance = np.maximum(squares / count - np.square(mean), 0.0)
    scale = np.sqrt(variance)
    scale = np.where(scale < 1e-8, 1.0, scale)
    return scale.astype(np.float64)


def assemble_checkpoint(source_path, output_path, channel_std, n_sessions=N_TRAIN, pool_seed=POOL_SEED):
    """Copy the trained weights and store ``channel_std`` beside them."""
    torch, _nn = require_torch()
    try:
        blob = torch.load(source_path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(source_path, map_location="cpu")
    if not isinstance(blob, dict) or "state" not in blob:
        raise ValueError("Expected a checkpoint dict with a 'state' entry in %s." % source_path)
    module = build_conv_gru(seed=None)
    module.load_state_dict(blob["state"])
    module.eval()
    scale = np.asarray(channel_std, dtype=np.float64).reshape(-1)
    metadata = {
        "trained_on": "simulated",
        "note": SIMULATED_TRAINING_NOTE,
        "best_epoch": int(blob.get("best_epoch", 0)),
        "best_val_r": float(blob.get("best_val_r", float("nan"))),
        "seed": 0,
        "n_train": int(n_sessions),
        "pool_seed": int(pool_seed),
        "condition": "coupled",
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "window_samples": WINDOW_SAMPLES,
        "window_seconds": 30.0,
        "stride_samples": STRIDE_SAMPLES,
        "channel_names": list(feature_channel_names()),
        "scaling": (
            "Per-channel standard deviation of the 12-channel windows on the coupled "
            "training sessions. The original checkpoint stored weights only; this vector "
            "was recomputed from the simulator on that pool's seed, length, and window grid."
        ),
    }
    return save_checkpoint(output_path, module, scale, metadata)


def write_packaged_checkpoint(source_path, channel_std=None, workers=None):
    """Recompute scaling if needed, and write ``weights/conv_gru_n80_seed0.pt``."""
    if channel_std is None:
        channel_std = recompute_training_channel_std(workers=workers)
    return assemble_checkpoint(source_path, packaged_weights(), channel_std)
