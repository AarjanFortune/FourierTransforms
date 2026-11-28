"""Discrete Fourier transform (DFT) and fast Fourier transform (FFT).

Definition (FMP C2/C2_DFT-FFT):  X(k) = sum_{n=0}^{N-1} x(n) exp(-2 pi i k n / N)

* :func:`dft` evaluates the definition directly as a matrix-vector product, O(N^2).
* :func:`fft_radix2` is the Cooley-Tukey radix-2 divide-and-conquer algorithm, O(N log N).
  It requires N to be a power of two.
"""
import numpy as np


def dft_matrix(N):
    """The N x N DFT matrix with entries exp(-2 pi i k n / N)."""
    n = np.arange(N)
    return np.exp(-2j * np.pi * np.outer(n, n) / N)


def dft(x):
    """DFT by direct evaluation of the definition (matrix-vector product)."""
    x = np.asarray(x, dtype=complex)
    return dft_matrix(len(x)) @ x


def idft(X):
    """Inverse DFT by direct evaluation: x(n) = (1/N) sum_k X(k) exp(+2 pi i k n / N)."""
    X = np.asarray(X, dtype=complex)
    N = len(X)
    return dft_matrix(N).conj() @ X / N


def fft_radix2(x):
    """Radix-2 Cooley-Tukey FFT. Splits x into even and odd samples and recombines them.

    Each level uses the identity
        X(k)       = E(k) + W^k O(k)
        X(k + N/2) = E(k) - W^k O(k),   with W = exp(-2 pi i / N),
    where E and O are the DFTs of the even- and odd-indexed samples.
    """
    x = np.asarray(x, dtype=complex)
    N = len(x)
    if N == 0 or N & (N - 1):
        raise ValueError(f"fft_radix2 needs a power-of-two length, got {N}")
    if N == 1:
        return x.copy()
    even = fft_radix2(x[0::2])
    odd = fft_radix2(x[1::2])
    twiddled = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + twiddled, even - twiddled])


def ifft_radix2(X):
    """Inverse of :func:`fft_radix2`, via the conjugation identity ifft(X) = conj(fft(conj(X))) / N."""
    X = np.asarray(X, dtype=complex)
    return np.conj(fft_radix2(np.conj(X))) / len(X)
