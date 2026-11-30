"""Coupled-oscillator simulator used to train the shipped attention model.

This follows Melnychuk et al. 2018, Equation 2, as implemented for the
convolutional-network experiment. The paper is Melnychuk, Dockree, O'Connell,
Murphy, Balsters and Robertson, "Coupling of respiration and attention via the
locus coeruleus: Effects of meditation and pranayama," Psychophysiology 55(9),
2018, doi 10.1111/psyp.13091.

Equation 2, as printed, is:

    dφ_A  / dt  =  ω_A  +  ε_A  F_A  (φ_A,  φ_LC)        +  ξ_A
    dφ_LC / dt  =  ω_LC +  ε_LC F_LC (φ_LC, φ_A, φ_R)    +  ξ_LC
    dφ_R  / dt  =  ω_R  +  ε_LC F_R  (φ_R,  φ_LC)        +  ξ_R

Two documented departures from the printed equation, and nothing else
attributed to the paper:

1. The respiratory line uses ε_LC in print. The author has confirmed that
   this is a typographical error: respiration has its own coupling strength
   ε_R. That correction is used here.

2. The paper does not specify F. This uses the Kuramoto sine of a phase
   difference. The three-argument function is the sum of the two pairwise
   sines. There is no direct breathing–attention term.

The paper's attentional oscillator is fast. The hidden target here is a
separate slow level between 0 and 1. It does not shift the mean or the
amplitude of the observed signals. It scales the coupling strengths, and it
also scales the phase-noise intensity, so high attention tightens phase
locking and low attention loosens it. That second part is why a model can
track attention by noticing how rough a window is. On real recordings that
route is not available in the same form, and performance there is unknown.

Observed signals, all with attention-independent amplitudes:

- Breathing is the sine of the respiratory phase.
- Pupil diameter is a baseline plus a fixed-amplitude function of the locus
  coeruleus phase, with a second harmonic so the waveform is not a pure sine.
- The delta and alpha envelopes each have a baseline, a slow wander, and a
  fixed-amplitude ripple locked to the attentional oscillator.

The null twin keeps the same hidden attention and the same mean coupling and
mean noise, held constant, so attention has no effect.

The slow attention series itself was generated, in the training code, by a
helper that was not in the uploaded experiment files. The series below is a
logistic transform of a one-minute Ornstein–Uhlenbeck process plus a
per-session offset. It has the role the experiment relied on: slow, in (0, 1),
and not an amplitude knob. Channel scaling for the shipped weights was
recomputed from this generator. Amplitudes are drawn from the same ranges as
the experiment, so the per-channel standard deviations are the ones that
generator produces on the 80-session training pool.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sniff_sync.attention.preprocess import SAMPLE_RATE_HZ

# Integration step, in seconds. The saved traces are still 10 hertz.
STEP_SECONDS = 0.005

# Phase-noise intensity, in radians per square-root second. Not from the paper.
PHASE_NOISE_HIGH_ATTENTION = 0.10
PHASE_NOISE_LOW_ATTENTION = 0.50

# Coupling at low attention. With this phase-noise term, the 0.33 labelled on
# Figure 5 at 0.25 and 0.35 hertz did not lock the attentional oscillator on
# every session, so the experiment used 0.45, the coefficient Figure 5 needed
# at 0.12 hertz, at every respiratory rate here.
EPSILON_LOW = 0.0
EPSILON_HIGH = 0.45

DURATION_SECONDS = 480.0
POOL_SEED = 20261130
N_TRAIN = 80
# A model window is 30 seconds, so a session shorter than that is rejected.
WINDOW_FLOOR_SECONDS = 30.0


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


def observation_traces(session):
    """The four model inputs, shape (4, samples)."""
    return np.stack(
        [session.breathing, session.pupil, session.delta, session.alpha],
        axis=0,
    )


def reference_epsilon(respiratory_hz):
    """Figure 5: 0.45 at 0.12 hertz, 0.33 at 0.25 and 0.35 hertz."""
    if float(respiratory_hz) <= 0.16:
        return 0.45
    return 0.33


def _ornstein_uhlenbeck(n_samples, dt, tau, std, rng):
    """Stationary Ornstein–Uhlenbeck process with the given standard deviation."""
    n_samples = int(n_samples)
    if n_samples <= 0:
        return np.zeros(0, dtype=float)
    phi = math.exp(-float(dt) / float(tau))
    innovation = float(std) * math.sqrt(max(0.0, 1.0 - phi * phi))
    values = np.empty(n_samples, dtype=float)
    values[0] = float(rng.normal(0.0, float(std)))
    if n_samples == 1:
        return values
    shocks = rng.normal(0.0, innovation, size=n_samples - 1)
    for index in range(1, n_samples):
        values[index] = phi * values[index - 1] + shocks[index - 1]
    return values


def hidden_attention(n_samples, rng, sample_rate_hz=SAMPLE_RATE_HZ):
    """Slow attention in (0, 1). It does not set the amplitude of the traces.

    A per-session offset plus a one-minute Ornstein–Uhlenbeck process, passed
    through a logistic function. Thirty seconds of this series still looks
    like one level, which is what a 30-second window is asked to read out.
    """
    dt = 1.0 / float(sample_rate_hz)
    offset = float(rng.normal(0.0, 0.45))
    latent = _ornstein_uhlenbeck(n_samples, dt, tau=60.0, std=0.75, rng=rng)
    return 1.0 / (1.0 + np.exp(-(offset + latent)))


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
    """Euler–Maruyama integration. Returns phases (3, samples): refresh, locus, breath.

    The two coupling sines that the printed equation writes in the opposite
    direction are the negatives of the two sines computed here, so each step
    evaluates two sines rather than four. The update is the same.
    """
    attention_level = np.asarray(attention_level, dtype=float)
    n_out = int(attention_level.size)
    steps_per_sample = int(round((1.0 / float(sample_rate_hz)) / float(step_seconds)))
    if steps_per_sample < 1:
        raise ValueError("The integration step is larger than the output sample period.")
    n_steps = n_out * steps_per_sample
    level = np.repeat(attention_level, steps_per_sample)
    mean_level = float(np.mean(attention_level))
    mean_eps = EPSILON_LOW + mean_level * (EPSILON_HIGH - EPSILON_LOW)
    mean_noise = PHASE_NOISE_HIGH_ATTENTION + (1.0 - mean_level) * (
        PHASE_NOISE_LOW_ATTENTION - PHASE_NOISE_HIGH_ATTENTION
    )
    if coupled and modulate_coupling:
        epsilon = EPSILON_LOW + level * (EPSILON_HIGH - EPSILON_LOW)
    else:
        epsilon = np.full(n_steps, mean_eps)
    if coupled and modulate_noise:
        noise_intensity = PHASE_NOISE_HIGH_ATTENTION + (1.0 - level) * (
            PHASE_NOISE_LOW_ATTENTION - PHASE_NOISE_HIGH_ATTENTION
        )
    else:
        noise_intensity = np.full(n_steps, mean_noise)

    omega = 2.0 * math.pi * np.array([refresh_hz, locus_hz, respiratory_hz], dtype=float)
    phase0, phase1, phase2 = (float(value) for value in rng.uniform(0.0, 2.0 * math.pi, size=3))
    noise = rng.normal(0.0, 1.0, size=(n_steps, 3))
    noise0 = noise[:, 0].tolist()
    noise1 = noise[:, 1].tolist()
    noise2 = noise[:, 2].tolist()
    epsilon = epsilon.tolist()
    noise_intensity = noise_intensity.tolist()
    omega0, omega1, omega2 = (float(value) for value in omega)
    step = float(step_seconds)
    sqrt_step = math.sqrt(step)
    sine = math.sin
    recorded0 = [0.0] * n_out
    recorded1 = [0.0] * n_out
    recorded2 = [0.0] * n_out
    for out_index in range(n_out):
        recorded0[out_index] = phase0
        recorded1[out_index] = phase1
        recorded2[out_index] = phase2
        base = out_index * steps_per_sample
        for offset in range(steps_per_sample):
            index = base + offset
            coupling = epsilon[index]
            scale = noise_intensity[index] * sqrt_step
            sine_locus_attention = sine(phase1 - phase0)
            sine_breath_locus = sine(phase2 - phase1)
            phase0 += (omega0 + coupling * sine_locus_attention) * step + scale * noise0[index]
            phase1 += (
                omega1 + coupling * (-sine_locus_attention + sine_breath_locus)
            ) * step + scale * noise1[index]
            phase2 += (omega2 + coupling * (-sine_breath_locus)) * step + scale * noise2[index]
    two_pi = 2.0 * math.pi
    phases = np.vstack(
        [
            np.mod(np.asarray(recorded0), two_pi),
            np.mod(np.asarray(recorded1), two_pi),
            np.mod(np.asarray(recorded2), two_pi),
        ]
    )
    return phases


def simulate_session(
    duration_seconds=DURATION_SECONDS,
    coupled=True,
    session_id=0,
    seed=0,
    sample_rate_hz=SAMPLE_RATE_HZ,
    modulate_coupling=True,
    modulate_noise=True,
):
    """One session. ``seed`` is the whole session seed, not the pool base."""
    rng = np.random.default_rng(int(seed))
    n_samples = int(round(float(duration_seconds) * float(sample_rate_hz)))
    if n_samples < int(float(sample_rate_hz) * WINDOW_FLOOR_SECONDS):
        raise ValueError("A session must be at least 30 seconds long.")
    dt = 1.0 / float(sample_rate_hz)
    time = np.arange(n_samples) * dt
    attention = hidden_attention(n_samples, rng, sample_rate_hz=sample_rate_hz)
    respiratory_hz = float(rng.uniform(0.22, 0.30))
    # Small offsets so unlocked oscillators do not share a period by accident.
    # The locus coeruleus stays close to the respiratory rate.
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
    phase_attention, phase_locus, phase_breath = phases
    breath_amplitude = float(rng.uniform(0.22, 0.32))
    pupil_base = float(rng.uniform(3.6, 4.6))
    pupil_amplitude = float(rng.uniform(0.22, 0.30))
    delta_base = float(rng.uniform(18.0, 26.0))
    alpha_base = float(rng.uniform(14.0, 22.0))
    delta_ripple = 0.12 * delta_base
    alpha_ripple = 0.12 * alpha_base
    pupil_wander = _ornstein_uhlenbeck(n_samples, dt, tau=20.0, std=0.05, rng=rng)
    delta_wander = _ornstein_uhlenbeck(n_samples, dt, tau=16.0, std=0.06 * delta_base, rng=rng)
    alpha_wander = _ornstein_uhlenbeck(n_samples, dt, tau=16.0, std=0.06 * alpha_base, rng=rng)
    breathing = breath_amplitude * np.sin(phase_breath) + rng.normal(0.0, 0.012, size=n_samples)
    pupil = (
        pupil_base
        + pupil_amplitude * (np.sin(phase_locus) + 0.3 * np.sin(2.0 * phase_locus))
        + pupil_wander
        + rng.normal(0.0, 0.03, size=n_samples)
    )
    # Short blinks, about 18 a minute, then filled in, matching the experiment.
    n_blinks = int(round(18.0 * float(duration_seconds) / 60.0))
    blink_len = max(1, int(round(0.2 * float(sample_rate_hz))))
    pupil_with_gaps = pupil.copy()
    for _blink in range(n_blinks):
        start = int(rng.integers(0, n_samples))
        pupil_with_gaps[start : min(n_samples, start + blink_len)] = np.nan
    finite = np.isfinite(pupil_with_gaps)
    if finite.any() and not finite.all():
        pupil = np.interp(time, time[finite], pupil_with_gaps[finite])
    else:
        pupil = pupil_with_gaps
    pupil = np.clip(pupil, 1.5, 8.0)
    alpha = (
        alpha_base
        + alpha_wander
        + alpha_ripple * np.sin(phase_attention)
        + rng.normal(0.0, 0.03 * alpha_base, size=n_samples)
    )
    delta = (
        delta_base
        + delta_wander
        + delta_ripple * np.sin(phase_attention + 0.7)
        + rng.normal(0.0, 0.03 * delta_base, size=n_samples)
    )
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


def session_seed(pool_seed, session_index, coupled=True):
    """Seed used for one session of a pool. Null twins sit 10,000 above."""
    return int(pool_seed) + 17 * int(session_index) + (0 if coupled else 10_000)


def simulate_dataset(
    n_sessions=6,
    duration_seconds=DURATION_SECONDS,
    coupled=True,
    seed=0,
    modulate_coupling=True,
    modulate_noise=True,
):
    """Several sessions. Session ``i`` uses ``session_seed(seed, i, coupled)``."""
    sessions = []
    for index in range(int(n_sessions)):
        sessions.append(
            simulate_session(
                duration_seconds=duration_seconds,
                coupled=coupled,
                session_id=index,
                seed=session_seed(seed, index, coupled),
                modulate_coupling=modulate_coupling,
                modulate_noise=modulate_noise,
            )
        )
    return sessions
