# Fourier fundamentals for audio: DFT, FFT, STFT, mel, CQT and aliasing

Each transform is implemented from its definition and checked against numpy, scipy and librosa.
The demo produces illustrated figures on window size, hop length, window shape and aliasing,
plus an HTML report.

## Contents

| Module | What it contains |
|---|---|
| `fourier.dft` | DFT matrix, direct DFT/IDFT (O(N²)), radix-2 Cooley-Tukey FFT and inverse (O(N log N)) |
| `fourier.stft` | STFT with window and hop parameters, weighted overlap-add inverse, frame time and frequency axes |
| `fourier.mel` | HTK mel scale, triangular mel filterbank (optional Slaney area normalization), mel spectrogram |
| `fourier.cqt` | Constant-Q transform from its definition, with geometric bins and per-bin window length |
| `fourier.aliasing` | Alias frequency formula, sinusoid sampling, naive decimation versus anti-aliased decimation |

## Install and run

```bash
pip install -e ".[test]"
pytest                          # 28 tests: FFT vs numpy, STFT round trip, mel, CQT vs librosa, aliasing
python demo/run_demo.py         # figures + demo/output/report.html
```

## Key results

- Radix-2 FFT matches `numpy.fft.fft` to within floating-point error.
- STFT with a periodic Hann window reconstructs the signal to about 1e-15 in the interior when the hop is
  at most N/2. With a hop of N or 2N, samples are lost (gaps in window coverage). The edge samples that no full
  window covers are also not recovered.
- A 9 kHz tone sampled at 16 kHz appears at 7 kHz. Low-pass filtering before decimation removes it.
- At window N = 256 (16 ms) two tones at 880 and 900 Hz merge into one peak at 891 Hz. At N = 1024 and N = 4096
  they are resolved.

## Limitations

- The FFT is written in pure Python for teaching and is much slower than `numpy.fft`.
- The CQT is a direct teaching implementation. For real use, `librosa.cqt` is faster and handles more options.
- The mel scale uses the HTK formula. Librosa's default is the Slaney scale, which differs below 1 kHz.
# FourierTransforms
