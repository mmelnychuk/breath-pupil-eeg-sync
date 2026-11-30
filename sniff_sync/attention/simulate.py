"""Coupled-oscillator sessions for training and for a simulated check.

This is the 2018 respiration, locus coeruleus and attention model used to
train the published weights (Melnychuk et al., Psychophysiology, equation 2,
doi 10.1111/psyp.13091), with the two departures recorded in that experiment.

The printed respiratory line uses the locus coeruleus coefficient. The author
confirmed that this is a typographical error, and respiration has its own
coefficient. The paper does not give the coupling function. The sine of a
phase difference is used here. There is no direct breathing-to-attention term.

The paper's attentional oscillator is a fast cycle, not a slow level. The
training target is a separate attention level between 0 and 1. It does not
change the amplitude of the observed traces. It scales the four coupling
strengths, and it scales the phase-noise intensity: 0.10 radians per
square-root second at high attention and 0.50 at low attention. A network can
therefore track attention on these sessions by how rough or how tightly locked
a window is. That route is not available in the same way in a real recording,
which is why a model trained here has an unknown error on real data.

The four observed traces, at 10 hertz, are breathing, pupil diameter, and the
delta and alpha envelopes. Those envelopes stand in for the two envelopes the
capture suite computes. They are not raw electrode channels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sniff_sync.attention.constants import SAMPLE_RATE_HZ

# Integration step, in seconds. The traces are still stored at 10 hertz.
STEP_SECONDS = 0.005

PHASE_NOISE_HIGH_ATTENTION = 0.10
PHASE_NOISE_LOW_ATTENTION = 0.50
EPSILON_LOW = 0.0
# Figure 5's 0.33 did not lock the attentional oscillator on every session
# once this phase-noise term was included. 0.45 is the coefficient that
# figure needed at 0.12 hertz, and it is used at every respiratory rate here.
EPSILON_HIGH = 0.45


@dataclass
class SessionData:
    """One simulated session on the 10 hertz grid."""

    attention: np.ndarray
    breathing: np.ndarray
    pupil: np.ndarray
    delta: np.ndarray
    alpha: np.ndarray
    delta_to_alpha: np.ndarray
    coupled: bool
    session_id: int
    sample_rate_hz: float
    phases: np.ndarray


def session_seed(base, index, coupled=True):
    """Seed for one session. A null twin adds 10,000, as in the training pool."""
    return int(base) + 17 * int(index) + (0 if coupled else 10_000)


def hidden_attention(n, rng, sample_rate_hz=SAMPLE_RATE_HZ):
    """Slow attention in (0, 1). 0 is a lapse and 1 is on-task.

    Two sinusoids, with periods between about 45 and 180 seconds, are passed
    through a logistic. The level moves several times in an eight-minute
    session and is nearly constant inside one 30-second window.
    """
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=float)
    time = np.arange(n, dtype=float) / float(sample_rate_hz)
    raw = np.zeros(n, dtype=float)
    for low_hz, high_hz, scale in (
        (1.0 / 180.0, 1.0 / 90.0, 1.0),
        (1.0 / 90.0, 1.0 / 45.0, 0.55),
    ):
        frequency = float(rng.uniform(low_hz, high_hz))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        raw = raw + scale * np.sin(2.0 * math.pi * frequency * time + phase)
    return 1.0 / (1.0 + np.exp(-1.15 * raw))


def ornstein_uhlenbeck(n, dt, tau, std, rng):
    """Stationary Ornstein-Uhlenbeck process with the requested standard deviation."""
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=float)
    phi = math.exp(-float(dt) / float(tau))
    innov = float(std) * math.sqrt(max(0.0, 1.0 - phi * phi))
    shocks = rng.normal(0.0, 1.0, size=n)
    out = np.empty(n, dtype=float)
    out[0] = float(std) * float(shocks[0])
    for index in range(1, n):
        out[index] = phi * out[index - 1] + innov * float(shocks[index])
    return out


def integrate_phases(
    attention_level,
    respiratory_hz,
    locus_hz,
    refresh_hz,
    coupled,
    rng,
    sample_rate_hz=SAMPLE_RATE_HZ,
    step_seconds=STEP_SECONDS,
    modulate_coupling=True,
    modulate_noise=True,
):
    """Euler-Maruyama integration of the corrected equation 2.

    Returns phases of shape (3, n) on the output grid: attentional refresh,
    locus coeruleus, respiration. Each output sample is the phase at the
    start of that sample's inner steps.
    """
    attention_level = np.asarray(attention_level, dtype=float)
    n_out = int(attention_level.size)
    steps_per_sample = int(round((1.0 / float(sample_rate_hz)) / float(step_seconds)))
    if steps_per_sample < 1:
        raise ValueError("The integration step is larger than the output sample period.")
    n_steps = n_out * steps_per_sample
    level = np.repeat(attention_level, steps_per_sample)
    mean_level = float(np.mean(attention_level)) if n_out else 0.0
    mean_eps = EPSILON_LOW + mean_level * (EPSILON_HIGH - EPSILON_LOW)
    mean_noise = PHASE_NOISE_HIGH_ATTENTION + (1.0 - mean_level) * (
        PHASE_NOISE_LOW_ATTENTION - PHASE_NOISE_HIGH_ATTENTION
    )
    if bool(coupled) and bool(modulate_coupling):
        epsilon = EPSILON_LOW + level * (EPSILON_HIGH - EPSILON_LOW)
    else:
        epsilon = np.full(n_steps, mean_eps)
    if bool(coupled) and bool(modulate_noise):
        noise_intensity = PHASE_NOISE_HIGH_ATTENTION + (1.0 - level) * (
            PHASE_NOISE_LOW_ATTENTION - PHASE_NOISE_HIGH_ATTENTION
        )
    else:
        noise_intensity = np.full(n_steps, mean_noise)

    omega = 2.0 * math.pi * np.array([refresh_hz, locus_hz, respiratory_hz], dtype=float)
    phase0 = rng.uniform(0.0, 2.0 * math.pi, size=3)
    noise = rng.normal(0.0, 1.0, size=(n_steps, 3))
    recorded = np.empty((3, n_out), dtype=float)
    sqrt_dt = math.sqrt(float(step_seconds))
    dt = float(step_seconds)
    p0 = float(phase0[0])
    p1 = float(phase0[1])
    p2 = float(phase0[2])
    w0 = float(omega[0])
    w1 = float(omega[1])
    w2 = float(omega[2])
    n0 = noise[:, 0]
    n1 = noise[:, 1]
    n2 = noise[:, 2]
    cursor = 0
    for step in range(n_steps):
        if step % steps_per_sample == 0:
            recorded[0, cursor] = p0
            recorded[1, cursor] = p1
            recorded[2, cursor] = p2
            cursor += 1
        eps = float(epsilon[step])
        kick = float(noise_intensity[step]) * sqrt_dt
        sine_lc_a = math.sin(p1 - p0)
        sine_r_lc = math.sin(p2 - p1)
        p0 = p0 + (w0 + eps * sine_lc_a) * dt + kick * float(n0[step])
        p1 = p1 + (w1 + eps * (-sine_lc_a + sine_r_lc)) * dt + kick * float(n1[step])
        p2 = p2 + (w2 + eps * (-sine_r_lc)) * dt + kick * float(n2[step])
    return np.mod(recorded, 2.0 * math.pi)


def simulate_session(
    duration_seconds=480.0,
    coupled=True,
    session_id=0,
    seed=0,
    sample_rate_hz=SAMPLE_RATE_HZ,
    modulate_coupling=True,
    modulate_noise=True,
):
    """One session. Shorter than 30 seconds is rejected: that is one window."""
    rng = np.random.default_rng(int(seed))
    n = int(round(float(duration_seconds) * float(sample_rate_hz)))
    if n < int(float(sample_rate_hz) * 30):
        raise ValueError("A session must be at least 30 seconds long.")
    dt = 1.0 / float(sample_rate_hz)
    time = np.arange(n) * dt
    attention = hidden_attention(n, rng, sample_rate_hz=sample_rate_hz)

    respiratory_hz = float(rng.uniform(0.22, 0.30))
    locus_hz = respiratory_hz + float(rng.uniform(-0.03, -0.015))
    refresh_hz = respiratory_hz + float(rng.uniform(0.02, 0.04))
    phases = integrate_phases(
        attention,
        respiratory_hz=respiratory_hz,
        locus_hz=locus_hz,
        refresh_hz=refresh_hz,
        coupled=coupled,
        rng=rng,
        sample_rate_hz=sample_rate_hz,
        modulate_coupling=modulate_coupling,
        modulate_noise=modulate_noise,
    )
    phase_a = phases[0]
    phase_lc = phases[1]
    phase_r = phases[2]

    breath_amp = float(rng.uniform(0.22, 0.32))
    pupil_base_mm = float(rng.uniform(3.6, 4.6))
    pupil_amp = float(rng.uniform(0.22, 0.30))
    delta_base = float(rng.uniform(18.0, 26.0))
    alpha_base = float(rng.uniform(14.0, 22.0))
    delta_ripple = 0.12 * delta_base
    alpha_ripple = 0.12 * alpha_base

    pupil_wander = ornstein_uhlenbeck(n, dt, tau=20.0, std=0.05, rng=rng)
    delta_wander = ornstein_uhlenbeck(n, dt, tau=16.0, std=0.06 * delta_base, rng=rng)
    alpha_wander = ornstein_uhlenbeck(n, dt, tau=16.0, std=0.06 * alpha_base, rng=rng)

    breathing = breath_amp * np.sin(phase_r) + rng.normal(0.0, 0.012, size=n)
    pupil = (
        pupil_base_mm
        + pupil_amp * (np.sin(phase_lc) + 0.3 * np.sin(2.0 * phase_lc))
        + pupil_wander
        + rng.normal(0.0, 0.03, size=n)
    )
    n_blinks = int(round(18.0 * float(duration_seconds) / 60.0))
    blink_len = max(1, int(round(0.2 * float(sample_rate_hz))))
    pupil_with_gaps = pupil.copy()
    for _blink in range(n_blinks):
        start = int(rng.integers(0, n))
        pupil_with_gaps[start : min(n, start + blink_len)] = np.nan
    finite = np.isfinite(pupil_with_gaps)
    if finite.any() and not finite.all():
        pupil = np.interp(time, time[finite], pupil_with_gaps[finite])
    else:
        pupil = pupil_with_gaps
    pupil = np.clip(pupil, 1.5, 8.0)

    alpha = alpha_base + alpha_wander + alpha_ripple * np.sin(phase_a) + rng.normal(0.0, 0.03 * alpha_base, size=n)
    delta = delta_base + delta_wander + delta_ripple * np.sin(phase_a + 0.7) + rng.normal(0.0, 0.03 * delta_base, size=n)
    alpha = np.clip(alpha, 1.0, None)
    delta = np.clip(delta, 1.0, None)
    floor = 0.001 * float(np.median(alpha))
    delta_to_alpha = delta / np.maximum(alpha, floor)
    return SessionData(
        attention=attention.astype(float),
        breathing=breathing.astype(float),
        pupil=pupil.astype(float),
        delta=delta.astype(float),
        alpha=alpha.astype(float),
        delta_to_alpha=delta_to_alpha.astype(float),
        coupled=bool(coupled),
        session_id=int(session_id),
        sample_rate_hz=float(sample_rate_hz),
        phases=phases.astype(float),
    )


def simulate_dataset(
    n_sessions=6,
    duration_seconds=480.0,
    coupled=True,
    seed=0,
    modulate_coupling=True,
    modulate_noise=True,
):
    """Several sessions. Session ``i`` uses ``seed + 17 * i``, plus 10,000 when uncoupled."""
    sessions = []
    for index in range(int(n_sessions)):
        sessions.append(
            simulate_session(
                duration_seconds=duration_seconds,
                coupled=coupled,
                session_id=index,
                seed=session_seed(seed, index, coupled=coupled),
                modulate_coupling=modulate_coupling,
                modulate_noise=modulate_noise,
            )
        )
    return sessions
