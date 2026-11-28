"""Mel scale and mel spectrogram.

The mel scale is a perceptual pitch scale: equal steps in mel correspond to equal
perceived pitch intervals, roughly linear below 1 kHz and logarithmic above. We use the
HTK formula m = 2595 log10(1 + f / 700). A mel filterbank is a set of triangular filters
spaced evenly on the mel axis. Each filter sums the STFT power inside its band, so a mel
spectrogram has far fewer rows than a linear spectrogram.
"""
import numpy as np


def hz_to_mel(f):
    """Frequency in Hz to mel (HTK formula)."""
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=float) / 700.0)


def mel_to_hz(m):
    """Mel to frequency in Hz (inverse of :func:`hz_to_mel`)."""
    return 700.0 * (10.0 ** (np.asarray(m, dtype=float) / 2595.0) - 1.0)


mel_scale_to_hz = mel_to_hz


def mel_filterbank(sr, n_fft, n_mels=40, fmin=0.0, fmax=None, slaney_norm=True):
    """Triangular mel filterbank of shape ``(n_mels, n_fft // 2 + 1)``.

    With ``slaney_norm`` each filter is scaled to unit area, so that filters at high
    frequencies (which are wider) do not dominate.
    """
    fmax = sr / 2.0 if fmax is None else fmax
    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mel_points)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, centre, hi = hz[i], hz[i + 1], hz[i + 2]
        rising = (freqs - lo) / (centre - lo)
        falling = (hi - freqs) / (hi - centre)
        fb[i] = np.maximum(0.0, np.minimum(rising, falling))
    if slaney_norm:
        fb *= (2.0 / (hz[2:] - hz[:-2]))[:, None]
    return fb


def mel_spectrogram(power_spec, sr, n_mels=40, fmin=0.0, fmax=None, slaney_norm=True):
    """Mel spectrogram from a power spectrogram of shape ``(n_fft // 2 + 1, n_frames)``."""
    n_fft = 2 * (power_spec.shape[0] - 1)
    fb = mel_filterbank(sr, n_fft, n_mels, fmin, fmax, slaney_norm)
    return fb @ power_spec
