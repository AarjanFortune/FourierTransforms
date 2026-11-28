"""Tests for DFT/FFT, STFT, mel, CQT and aliasing against numpy, scipy and librosa."""
import numpy as np
import pytest

import fourier as F


# ---------------- DFT / FFT ----------------
@pytest.mark.parametrize("N", [1, 2, 8, 64, 256])
def test_fft_radix2_matches_numpy(N):
    x = np.random.default_rng(N).standard_normal(N) + 1j * np.random.default_rng(N + 1).standard_normal(N)
    assert np.allclose(F.fft_radix2(x), np.fft.fft(x), atol=1e-9)


def test_dft_definition_matches_numpy():
    x = np.random.default_rng(0).standard_normal(37)  # non-power-of-two works for the DFT
    assert np.allclose(F.dft(x), np.fft.fft(x), atol=1e-9)


def test_inverses_recover_signal():
    x = np.random.default_rng(1).standard_normal(128)
    assert np.allclose(F.ifft_radix2(F.fft_radix2(x)).real, x, atol=1e-9)
    assert np.allclose(F.idft(F.dft(x)).real, x, atol=1e-9)


def test_fft_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        F.fft_radix2(np.zeros(12))


def test_parseval_identity():
    x = np.random.default_rng(2).standard_normal(256)
    X = F.fft_radix2(x)
    assert np.sum(np.abs(X) ** 2) == pytest.approx(256 * np.sum(x ** 2))


def test_dft_of_pure_tone_peaks_at_its_bin():
    N, k = 128, 9
    x = np.cos(2 * np.pi * k * np.arange(N) / N)
    mag = np.abs(F.fft_radix2(x))
    assert np.argmax(mag[: N // 2]) == k


# ---------------- STFT ----------------
def test_stft_frame_count_and_shape():
    x = np.zeros(10000)
    X = F.stft(x, N=1024, H=256)
    assert X.shape == (513, 1 + (10000 - 1024) // 256)


@pytest.mark.parametrize("H", [128, 256, 512])
def test_stft_istft_round_trip_interior(H):
    x = np.random.default_rng(3).standard_normal(8192)
    y = F.istft(F.stft(x, 1024, H), 1024, H, length=len(x))
    assert np.max(np.abs(y - x)[1024:-1024]) < 1e-9


def test_hop_larger_than_half_window_loses_samples():
    x = np.random.default_rng(4).standard_normal(8192)
    y = F.istft(F.stft(x, 1024, 2048), 1024, 2048, length=len(x))
    assert np.max(np.abs(y - x)[1024:-1024]) > 0.1


def test_stft_pure_tone_bin_and_time_axis():
    sr, N, H, f = 16000, 1024, 512, 1000.0
    x = np.cos(2 * np.pi * f * np.arange(sr) / sr)
    X = F.stft(x, N, H)
    peak_bin = np.argmax(np.abs(X).mean(axis=1))
    assert F.frame_freqs(N, sr)[peak_bin] == pytest.approx(f, abs=sr / N)
    assert F.frame_times(X.shape[1], N, H, sr)[0] == pytest.approx(N / 2 / sr)


def test_window_is_periodic_hann():
    from scipy.signal import get_window
    assert np.allclose(F.get_window("hann", 64), get_window("hann", 64, fftbins=True))


def test_stft_rejects_short_signal():
    with pytest.raises(ValueError):
        F.stft(np.zeros(100), N=1024, H=256)


# ---------------- Mel ----------------
def test_mel_scale_roundtrip_and_monotone():
    f = np.linspace(0, 8000, 200)
    assert np.allclose(F.mel_to_hz(F.hz_to_mel(f)), f, atol=1e-6)
    assert np.all(np.diff(F.hz_to_mel(f)) > 0)


def test_mel_filterbank_shape_and_nonnegativity():
    fb = F.mel_filterbank(sr=16000, n_fft=1024, n_mels=40)
    assert fb.shape == (40, 513)
    assert np.all(fb >= 0)
    # Filter centres increase with frequency
    centres = np.argmax(fb, axis=1)
    assert np.all(np.diff(centres) >= 0)


def test_mel_filterbank_slaney_unit_area():
    fb = F.mel_filterbank(sr=16000, n_fft=2048, n_mels=20, slaney_norm=True)
    areas = fb.sum(axis=1)
    # Areas are equal to within discretisation error
    assert np.max(areas) / np.min(areas) < 1.6


def test_mel_spectrogram_reduces_rows():
    P = np.abs(F.stft(np.random.default_rng(5).standard_normal(16000), 1024, 512)) ** 2
    M = F.mel_spectrogram(P, sr=16000, n_mels=40)
    assert M.shape == (40, P.shape[1])


# ---------------- CQT ----------------
def test_cqt_frequencies_are_geometric():
    f = F.cqt_frequencies(110.0, 25, bins_per_octave=12)
    assert f[12] == pytest.approx(220.0)
    assert np.allclose(f[1:] / f[:-1], 2 ** (1 / 12))


def test_cqt_peak_at_tone_pitch():
    sr = 22050
    x = np.cos(2 * np.pi * 440.0 * np.arange(sr) / sr)  # A4
    C = F.cqt(x, sr, fmin=110.0, n_bins=36, bins_per_octave=12, hop=2048)
    peak = F.cqt_frequencies(110.0, 36, 12)[np.argmax(C.mean(axis=1))]
    assert peak == pytest.approx(440.0, rel=0.03)


def test_cqt_agrees_with_librosa_on_peak():
    librosa = pytest.importorskip("librosa")
    sr = 22050
    x = np.cos(2 * np.pi * 330.0 * np.arange(2 * sr) / sr)
    ours = F.cqt(x, sr, fmin=110.0, n_bins=36, hop=2048)
    ref = np.abs(librosa.cqt(x, sr=sr, fmin=110.0, n_bins=36, hop_length=2048))
    assert np.argmax(ours.mean(axis=1)) == np.argmax(ref.mean(axis=1))


# ---------------- Aliasing ----------------
def test_alias_frequency_folding():
    assert F.alias_frequency(9000, 16000) == pytest.approx(7000)
    assert F.alias_frequency(12000, 16000) == pytest.approx(4000)
    assert F.alias_frequency(3000, 16000) == pytest.approx(3000)


def test_sampled_tone_above_nyquist_appears_at_alias():
    fs = 16000
    x = F.sample_tone(9000, fs, dur=1.0)
    k = np.argmax(np.abs(np.fft.rfft(x)))
    assert F.frame_freqs(len(x), fs)[k] == pytest.approx(7000, abs=1.0)


def test_antialias_removes_energy_that_would_alias():
    fs = 32000
    x = F.sample_tone(9000, fs, dur=1.0)
    naive = F.naive_decimate(x, 2)          # 16 kHz, 9 kHz aliases to 7 kHz
    filtered = F.antialias_decimate(x, 2)   # low-pass first, so 9 kHz is removed
    e_naive = np.sum(naive ** 2)
    e_filtered = np.sum(filtered[200:-200] ** 2)  # skip filter edge transients
    assert e_filtered < 0.01 * e_naive
