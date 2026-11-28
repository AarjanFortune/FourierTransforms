"""fourier: from the DFT to the STFT, mel spectrogram, CQT and aliasing, implemented from scratch."""
from .dft import dft, dft_matrix, fft_radix2, idft, ifft_radix2
from .stft import get_window, istft, stft, frame_times, frame_freqs
from .mel import hz_to_mel, mel_filterbank, mel_scale_to_hz, mel_to_hz, mel_spectrogram
from .cqt import cqt, cqt_frequencies
from .aliasing import alias_frequency, antialias_decimate, naive_decimate, sample_tone

__version__ = "0.1.0"
