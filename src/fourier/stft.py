"""Short-time Fourier transform (STFT), its inverse, and the time/frequency axes.

* ``N``: window length in samples. It sets the frequency resolution, Fs / N.
* ``H``: hop size in samples. It sets the time step between frames, H / Fs.
* ``window``: window shape, e.g. ``"hann"`` or ``"boxcar"`` (rectangular).

Frame ``m`` covers samples ``m*H ... m*H + N - 1`` and is centred at ``m*H + N/2``.
"""
import numpy as np
from scipy.signal import get_window as _scipy_get_window


def get_window(name, N):
    """Window of length N. Periodic (DFT-even) windows are used so that overlap-add is exact."""
    return _scipy_get_window(name, N, fftbins=True)


def stft(x, N, H, window="hann"):
    """STFT of a real signal.

    Returns:
        complex array of shape ``(N // 2 + 1, n_frames)``. Only non-negative frequencies are kept.
        Frames run over full windows only, so ``n_frames = 1 + (len(x) - N) // H``.
    """
    x = np.asarray(x, dtype=float)
    if H < 1 or N < 1:
        raise ValueError("N and H must be positive")
    if len(x) < N:
        raise ValueError("signal shorter than one window")
    w = get_window(window, N)
    n_frames = 1 + (len(x) - N) // H
    frames = np.stack([x[m * H:m * H + N] * w for m in range(n_frames)], axis=1)
    return np.fft.rfft(frames, axis=0)


def istft(X, N, H, window="hann", length=None):
    """Inverse STFT by weighted overlap-add.

    Each frame is inverted with the inverse FFT and multiplied by the window. The
    sum is normalized by the summed squared window, which gives exact reconstruction
    wherever at least one window covers a sample. Two limits apply. Samples not covered
    by any full window are not recovered: the first sample (the window is zero there)
    and the tail after the last full frame. Where the hop exceeds the window length,
    gaps are left between frames and those samples are lost.
    """
    X = np.asarray(X)
    w = get_window(window, N)
    n_frames = X.shape[1]
    frames = np.fft.irfft(X, n=N, axis=0)
    L = (n_frames - 1) * H + N
    y = np.zeros(L)
    norm = np.zeros(L)
    for m in range(n_frames):
        y[m * H:m * H + N] += frames[:, m] * w
        norm[m * H:m * H + N] += w ** 2
    covered = norm > 1e-10
    y[covered] /= norm[covered]
    if length is not None:
        y = y[:length] if len(y) >= length else np.pad(y, (0, length - len(y)))
    return y


def frame_times(n_frames, N, H, sr):
    """Centre time (seconds) of each STFT frame."""
    return (np.arange(n_frames) * H + N / 2) / sr


def frame_freqs(N, sr):
    """Frequency (Hz) of each STFT bin: k * sr / N for k = 0 .. N/2."""
    return np.arange(N // 2 + 1) * sr / N
