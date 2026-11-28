"""Constant-Q transform (CQT), written directly from its definition.

The STFT has the same window length for every frequency, so low notes get poor
frequency resolution and high notes get poor time resolution. The CQT uses geometrically
spaced bins (for example 12 per octave, one per semitone). Each bin has a constant
quality factor Q = f_k / bandwidth_k, so its window length N_k = Q * sr / f_k shrinks as
frequency rises. This matches how musical pitch is organized.

This implementation is a teaching version: each bin is a correlation of the signal
with a windowed complex exponential, computed with FFT convolution. It is not
optimized. For production use, see ``librosa.cqt``.
"""
import numpy as np
from scipy.signal import fftconvolve


def cqt_frequencies(fmin, n_bins, bins_per_octave=12):
    """Centre frequency of each CQT bin: fmin * 2^(k / bins_per_octave)."""
    return fmin * 2.0 ** (np.arange(n_bins) / bins_per_octave)


def cqt(x, sr, fmin=110.0, n_bins=48, bins_per_octave=12, hop=512):
    """Magnitude constant-Q spectrogram of shape ``(n_bins, n_frames)``.

    The output is normalized so that a sinusoid of amplitude A in bin k has magnitude
    close to A / 2 at its centre frequency.
    """
    x = np.asarray(x, dtype=float)
    Q = 1.0 / (2.0 ** (1.0 / bins_per_octave) - 1.0)
    freqs = cqt_frequencies(fmin, n_bins, bins_per_octave)
    out = np.zeros((n_bins, len(range(0, len(x), hop))))
    for k, f in enumerate(freqs):
        N_k = int(np.ceil(Q * sr / f))
        n = np.arange(N_k)
        w = np.hanning(N_k + 2)[1:-1]
        kernel = w * np.exp(-2j * np.pi * f * n / sr)
        kernel /= np.sum(w)
        # z[m] = sum_n x[m + n - (N_k - 1)] * kernel[n]; shift so frame t is centred at t
        z = fftconvolve(x, kernel[::-1], mode="full")
        start = N_k - 1 - N_k // 2
        y = z[start:start + len(x)]
        out[k] = 2.0 * np.abs(y[::hop])
    return out
