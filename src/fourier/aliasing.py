"""Sampling, aliasing and anti-aliasing (FMP C2/C2S2_DigitalSignalSampling).

A sinusoid of frequency f sampled at rate fs is indistinguishable from one at any
frequency f' = |f - k fs| for an integer k. Frequencies above fs/2 (the Nyquist
frequency) therefore fold back into the range [0, fs/2]. The standard remedy is a
low-pass filter that removes content above fs/2 before the samples are kept.
"""
import numpy as np
from scipy.signal import decimate as _decimate


def alias_frequency(f, fs):
    """Apparent frequency of a sinusoid at f Hz after sampling at fs Hz, folded into [0, fs/2]."""
    f = np.asarray(f, dtype=float)
    return np.abs(f - fs * np.round(f / fs))


def sample_tone(f, fs, dur, amp=1.0, phase=0.0):
    """Sample ``amp * cos(2 pi f t + phase)`` at rate fs for ``dur`` seconds."""
    n = np.arange(int(round(dur * fs)))
    return amp * np.cos(2 * np.pi * f * n / fs + phase)


def antialias_decimate(x, factor):
    """Low-pass filter and keep every ``factor``-th sample (scipy's zero-phase FIR decimation)."""
    return _decimate(np.asarray(x, dtype=float), factor, ftype="fir", zero_phase=True)


def naive_decimate(x, factor):
    """Keep every ``factor``-th sample with no filtering. This is what causes aliasing."""
    return np.asarray(x)[::factor]
