"""Illustrated tour of the Fourier toolbox. Run from the project root:

    python demo/run_demo.py

Writes figures and ``report.html`` to ``demo/output/``.
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fourier as F  # noqa: E402

OUT = ROOT / "demo" / "output"
SR = 16000
FIGS = []


def save(fig, name, caption):
    path = OUT / name
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    FIGS.append((name, caption))
    print("wrote", name)


def db(x, floor=-90):
    return np.maximum(20 * np.log10(np.abs(x) + 1e-12), floor)


def spectrogram_ax(ax, X, N, H, sr, title, fmax=None, log_freq=False):
    S = db(X, -80)
    t = F.frame_times(X.shape[1], N, H, sr)
    f = F.frame_freqs(N, sr)
    im = ax.pcolormesh(t, f, S, shading="auto", cmap="magma", vmin=-80, vmax=S.max())
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (Hz)")
    ax.set_ylim(0, fmax or sr / 2)
    return im


# ---------------------------------------------------------------- test signals
def tones_and_chirp():
    """0-1 s: 440 Hz | 1-2 s: 1000 Hz | 2-3 s: chirp 200->4000 Hz | 3.5 s: click | 4-5 s: 880 + 900 Hz."""
    t = np.arange(5 * SR) / SR
    x = np.zeros_like(t)
    x[t < 1] = np.sin(2 * np.pi * 440 * t[t < 1])
    m = (t >= 1) & (t < 2)
    x[m] = np.sin(2 * np.pi * 1000 * t[m])
    m = (t >= 2) & (t < 3)
    tt = t[m] - 2
    x[m] = np.sin(2 * np.pi * (200 * tt + (4000 - 200) / 2 * tt ** 2))
    x[int(3.5 * SR):int(3.5 * SR) + 80] += np.hanning(160)[:80] * 1.5
    m = (t >= 4) & (t < 5)
    x[m] = 0.5 * np.sin(2 * np.pi * 880 * t[m]) + 0.5 * np.sin(2 * np.pi * 900 * t[m])
    return x


def note_scale(notes=(60, 62, 64, 65, 67, 69, 71, 72), dur=0.5):
    """A harmonic tone for each MIDI note (sine plus 2nd and 3rd harmonics)."""
    parts = []
    for midi in notes:
        f0 = 440 * 2 ** ((midi - 69) / 12)
        t = np.arange(int(dur * SR)) / SR
        env = np.exp(-3 * t / dur)
        tone = sum((0.5 ** (h - 1)) * np.sin(2 * np.pi * h * f0 * t) for h in (1, 2, 3))
        parts.append(env * tone)
    x = np.concatenate(parts)
    return x / np.max(np.abs(x))


# ---------------------------------------------------------------- 1. DFT as correlation
def fig_dft_basis():
    N = 64
    n = np.arange(N)
    x = np.sin(2 * np.pi * 3 * n / N) + 0.5 * np.sin(2 * np.pi * 7 * n / N)
    k = 3
    basis = np.exp(-2j * np.pi * k * n / N)
    X = F.dft(x)
    fig, ax = plt.subplots(3, 1, figsize=(8, 7))
    ax[0].stem(n, x, basefmt=" ")
    ax[0].set_title("Signal x(n): a 3-cycle sine plus a weaker 7-cycle sine")
    ax[1].plot(n, basis.real, label="Re: cos basis, k=3")
    ax[1].plot(n, basis.imag, label="Im: -sin basis, k=3")
    ax[1].set_title("Basis vector exp(-2 pi i k n / N) for k = 3: the DFT correlates x with this")
    ax[1].legend(fontsize=8)
    ax[2].stem(np.arange(N // 2), np.abs(X[: N // 2]) / N * 2, basefmt=" ")
    ax[2].set_title(f"|X(k)| (scaled): peaks at k=3 (amp 1) and k=7 (amp 0.5)")
    ax[2].set_xlabel("bin k")
    fig.tight_layout()
    save(fig, "fig01_dft_basis.png", "The DFT correlates the signal with a complex exponential for each bin k. A peak appears where the signal contains that frequency.")


# ---------------------------------------------------------------- 2. DFT vs FFT
def fig_fft_timing():
    sizes = [2 ** p for p in range(6, 13)]
    t_dft, t_fft, t_np = [], [], []
    rng = np.random.default_rng(0)
    for N in sizes:
        x = rng.standard_normal(N)
        t0 = time.perf_counter(); F.dft(x); t_dft.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); F.fft_radix2(x); t_fft.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); np.fft.fft(x); t_np.append(time.perf_counter() - t0)
    x = rng.standard_normal(1024)
    err = np.max(np.abs(F.fft_radix2(x) - np.fft.fft(x)))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.loglog(sizes, np.array(t_dft) * 1e3, "o-", label="DFT, direct O(N^2)")
    ax.loglog(sizes, np.array(t_fft) * 1e3, "s-", label="radix-2 FFT, O(N log N) (pure Python)")
    ax.loglog(sizes, np.array(t_np) * 1e3, "^-", label="numpy.fft (compiled)")
    ax.set_xlabel("N (signal length)")
    ax.set_ylabel("time (ms)")
    ax.set_title(f"DFT vs FFT. Max |difference from numpy| for N=1024: {err:.1e}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    save(fig, "fig02_fft_timing.png", "The direct DFT costs O(N^2). The radix-2 FFT costs O(N log N) and gives the same result as numpy. Compiled numpy is faster still.")


# ---------------------------------------------------------------- 3. Why STFT
def fig_ft_vs_stft():
    x = tones_and_chirp()
    fig, ax = plt.subplots(2, 1, figsize=(9, 7))
    X_full = np.abs(np.fft.rfft(x))
    ax[0].plot(F.frame_freqs(len(x), SR), X_full / len(x))
    ax[0].set_xlim(0, 5000)
    ax[0].set_title("Full-length Fourier transform: frequencies appear, but when they occur is lost")
    ax[0].set_xlabel("frequency (Hz)")
    N, H = 2048, 512
    X = F.stft(x, N, H)
    spectrogram_ax(ax[1], X, N, H, SR, "Short-time Fourier transform (window 128 ms): time and frequency together", fmax=5000)
    fig.tight_layout()
    save(fig, "fig03_ft_vs_stft.png", "The plain Fourier transform averages over the whole signal and cannot tell the 440 Hz, 1000 Hz and chirp sections apart in time. The STFT localizes them.")


# ---------------------------------------------------------------- 4. Window size
def fig_window_size():
    x = tones_and_chirp()
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for a, N in zip(ax, [256, 1024, 4096]):
        H = N // 4
        X = F.stft(x, N, H)
        spectrogram_ax(a, X, N, H, SR,
                       f"N = {N} ({1000 * N / SR:.0f} ms)\nfreq res {SR / N:.1f} Hz, hop {1000 * H / SR:.1f} ms",
                       fmax=1500)
    fig.suptitle("Window size: long windows resolve close tones (880 vs 900 Hz at 4-5 s) but blur timing; short windows do the reverse", fontsize=10)
    fig.tight_layout()
    save(fig, "fig04_window_size.png", "Window length N sets the trade-off. Resolution is SR/N in frequency and N/SR in time. For the 880 and 900 Hz tones, N = 256 gives one merged peak at 891 Hz. N = 1024 and N = 4096 resolve two peaks (877/904 Hz and 881/900 Hz).")


# ---------------------------------------------------------------- 5. Window type
def fig_window_type():
    N = 1024
    n = np.arange(N)
    f = (100 + 0.5) * SR / N  # tone halfway between bins 100 and 101 (off-bin)
    x = np.sin(2 * np.pi * f * np.arange(N) / SR)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    freqs = F.frame_freqs(N, SR)
    for name, win in [("rectangular (boxcar)", "boxcar"), ("Hann", "hann")]:
        w = F.get_window(win, N)
        X = np.fft.rfft(x * w)
        ax[0].plot(freqs, db(X / N * 2) , label=name)
    ax[0].set_xlim(0, 1500)
    ax[0].set_ylim(-100, 5)
    ax[0].set_xlabel("frequency (Hz)")
    ax[0].set_ylabel("magnitude (dB)")
    ax[0].set_title("Off-bin tone: rectangular window leaks energy far from the peak")
    ax[0].legend(fontsize=8)
    for name, win in [("rectangular (boxcar)", "boxcar"), ("Hann", "hann")]:
        ax[1].plot(n, F.get_window(win, N), label=name)
    ax[1].set_title("Window shapes in time")
    ax[1].set_xlabel("sample")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig05_window_type.png", "Abrupt window edges (rectangular) spread energy over many bins. Smooth windows such as Hann reduce this leakage at the cost of a slightly wider main lobe.")


# ---------------------------------------------------------------- 6. Hop length
def fig_hop_length():
    N = 1024
    t = np.arange(2 * SR) / SR
    x = np.zeros_like(t)
    x[int(0.5 * SR):int(0.5 * SR) + 40] = np.hanning(80)[:40] * 2   # short click at 0.5 s
    x[int(1.0 * SR):] += np.sin(2 * np.pi * 800 * t[int(1.0 * SR):])
    hops = [N // 8, N // 4, N // 2, N]
    fig, ax = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
    rows = []
    for a, H in zip(ax, hops):
        X = F.stft(x, N, H)
        spectrogram_ax(a, X, N, H, SR, f"hop H = {H} ({1000 * H / SR:.1f} ms)\n{X.shape[1]} frames", fmax=2000)
        rows.append((H, X.shape[1], 1000 * H / SR))
    fig.suptitle("Hop size sets the time step between frames. Smaller hops give smoother time pictures and more frames (more redundancy)", fontsize=10)
    fig.tight_layout()
    save(fig, "fig06_hop_length.png", "The hop size H is the time step between frames. Smaller H gives more frames with more overlap and smoother images, at the cost of more data. The click at 0.5 s is localized in every panel to within one hop.")
    # Reconstruction table: window N = 1024, Hann
    recon = []
    rng = np.random.default_rng(7)
    y = rng.standard_normal(4 * SR)
    for H in [N // 4, N // 2, N, 2 * N]:
        r = F.istft(F.stft(y, N, H), N, H, length=len(y))
        interior = slice(N, -N)
        err = float(np.max(np.abs(r - y)[interior]))
        recon.append((H, err, err < 1e-8))
    return rows, recon


# ---------------------------------------------------------------- 7. Aliasing
def fig_aliasing():
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    # (a) 9 kHz tone at two sampling rates
    for fs, col in [(32000, "C0"), (16000, "C3")]:
        x = F.sample_tone(9000, fs, dur=1.0)
        X = np.abs(np.fft.rfft(x)) / len(x) * 2
        ax[0, 0].plot(F.frame_freqs(len(x), fs), X, col, label=f"fs = {fs} Hz")
    ax[0, 0].set_xlim(0, 12000)
    ax[0, 0].set_title("A 9 kHz tone: at fs = 16 kHz it appears at 7 kHz (= 16 - 9)")
    ax[0, 0].set_xlabel("frequency (Hz)")
    ax[0, 0].legend(fontsize=8)
    ax[0, 0].axvline(8000, color="k", ls="--", lw=1)
    ax[0, 0].text(8100, 0.9, "Nyquist (fs/2)", fontsize=8)

    # (b) chirp 0-12 kHz sampled at 16 kHz: spectrogram folds back at Nyquist
    fs = 16000
    dur = 3.0
    t = np.arange(int(dur * fs)) / fs
    chirp = np.sin(2 * np.pi * (2000 * t + (10000 / (2 * dur)) * t ** 2))  # 2 kHz -> 12 kHz
    N, H = 512, 128
    X = F.stft(chirp, N, H)
    spectrogram_ax(ax[0, 1], X, N, H, fs, "Chirp 2 -> 12 kHz sampled at 16 kHz:\nabove 8 kHz it folds back down", fmax=8000)
    ax[0, 1].axhline(8000, color="w", ls="--", lw=1)

    # (c) decimation 32k -> 16k: naive vs anti-aliased, on a mix of 3 kHz and 9 kHz
    fs0 = 32000
    x = F.sample_tone(3000, fs0, 1.0) + F.sample_tone(9000, fs0, 1.0)
    naive = F.naive_decimate(x, 2)
    anti = F.antialias_decimate(x, 2)
    for sig, lab, c in [(naive, "naive (keep every 2nd sample)", "C3"), (anti, "low-pass, then keep every 2nd", "C2")]:
        Xs = np.abs(np.fft.rfft(sig[300:-300] * np.hanning(len(sig) - 600))) * 2 / len(sig)
        ax[1, 0].plot(F.frame_freqs(len(sig) - 600, 16000), Xs, c, label=lab)
    ax[1, 0].set_xlim(0, 8000)
    ax[1, 0].set_title("Decimating 32 -> 16 kHz (3 kHz + 9 kHz mix):\n9 kHz aliases to 7 kHz unless low-pass filtered", fontsize=10)
    ax[1, 0].set_xlabel("frequency (Hz)")
    ax[1, 0].legend(fontsize=8)

    # (d) alias map
    f = np.linspace(0, 24000, 2000)
    ax[1, 1].plot(f, F.alias_frequency(f, 16000), label="fs = 16 kHz")
    ax[1, 1].plot(f, F.alias_frequency(f, 8000), label="fs = 8 kHz")
    ax[1, 1].plot(f, f, "k:", lw=1, label="no aliasing (y = x)")
    ax[1, 1].set_xlabel("true frequency (Hz)")
    ax[1, 1].set_ylabel("apparent frequency (Hz)")
    ax[1, 1].set_title("Apparent frequency = |f - k fs|:\nfrequencies above fs/2 fold back", fontsize=10)
    ax[1, 1].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig07_aliasing.png", "Sampling below twice the highest frequency causes aliasing. Content above fs/2 reappears at a lower frequency. A low-pass filter before decimation removes it.")


# ---------------------------------------------------------------- 8. Mel vs linear
def fig_mel_vs_linear():
    x = note_scale()
    N, H = 1024, 256
    X = F.stft(x, N, H)
    P = np.abs(X) ** 2
    M = F.mel_spectrogram(P, SR, n_mels=40, fmax=8000)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    spectrogram_ax(ax[0], X, N, H, SR, "Linear-frequency spectrogram (513 bins)", fmax=4000)
    t = F.frame_times(X.shape[1], N, H, SR)
    mel_pts = F.mel_to_hz(np.linspace(F.hz_to_mel(0), F.hz_to_mel(8000), 41))
    im = ax[1].pcolormesh(t, np.arange(40), db(M, -80), shading="auto", cmap="magma")
    ax[1].set_title("Mel spectrogram (40 mel bands): low notes get more resolution")
    ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("mel band index")
    fig.tight_layout()
    save(fig, "fig08_mel_vs_linear.png", "A linear spectrogram spends most of its rows on high frequencies. The mel spectrogram groups them into perceptually spaced bands, giving a compact input for audio models.")


# ---------------------------------------------------------------- 9. CQT vs STFT
def fig_cqt_vs_stft():
    x = note_scale()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    N, H = 2048, 512
    X = F.stft(x, N, H)
    spectrogram_ax(ax[0], X, N, H, SR, f"STFT, fixed window {N} (low notes blurred in frequency)", fmax=1500)
    C = F.cqt(x, SR, fmin=130.8, n_bins=36, bins_per_octave=12, hop=H)
    t = np.arange(C.shape[1]) * H / SR
    f = F.cqt_frequencies(130.8, 36, 12)
    ax[1].pcolormesh(t, f, db(C, -80), shading="auto", cmap="magma")
    ax[1].set_yscale("log")
    ax[1].set_title("Constant-Q transform: one bin per semitone, log frequency axis")
    ax[1].set_xlabel("time (s)")
    ax[1].set_ylabel("frequency (Hz, log)")
    fig.tight_layout()
    save(fig, "fig09_cqt_vs_stft.png", "The CQT uses a window that gets shorter as pitch rises, so every semitone gets the same relative resolution. The STFT uses one window length for all frequencies.")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_dft_basis()
    fig_fft_timing()
    fig_ft_vs_stft()
    fig_window_size()
    fig_window_type()
    rows, recon = fig_hop_length()
    fig_aliasing()
    fig_mel_vs_linear()
    fig_cqt_vs_stft()
  


if __name__ == "__main__":
    main()
