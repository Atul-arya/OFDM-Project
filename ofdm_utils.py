# ofdm_utils.py — OFDM Transceiver + Channel Model
# Used by every day's script

import numpy as np
from params import *


# ══════════════════════════════════════════════════════════════════
# Modulation / Demodulation
# ══════════════════════════════════════════════════════════════════

def bpsk_mod(bits):
    """0 → -1+0j,  1 → +1+0j"""
    return (2.0 * bits.astype(float) - 1.0).astype(complex)

def bpsk_demod(symbols):
    """Hard decision on real part"""
    return (np.real(symbols) > 0).astype(int)


# ══════════════════════════════════════════════════════════════════
# Channel Model
# ══════════════════════════════════════════════════════════════════

def generate_channel(n_paths=N_PATHS):
    """
    Generate ONE Rayleigh fading channel realization.
    Each tap ~ CN(0, 1/L)  →  total power = 1.
    Returns h of shape (n_paths,) complex.
    """
    return (np.random.randn(n_paths) + 1j * np.random.randn(n_paths)) / np.sqrt(2 * n_paths)


def generate_channel_batch(n_samples, n_paths=N_PATHS):
    """Generate n_samples channel realizations. Shape: (n_samples, n_paths)"""
    return (np.random.randn(n_samples, n_paths) +
            1j * np.random.randn(n_samples, n_paths)) / np.sqrt(2 * n_paths)


def channel_freq_response(h, n_fft=N_FFT):
    """
    Convert time-domain taps h → frequency domain H via zero-padded FFT.
    h : (n_paths,)   →   H : (n_fft,)
    Convolution theorem: Y[k] = H[k] * X[k]  (valid because N_CP >= N_PATHS)
    """
    h_pad = np.zeros(n_fft, dtype=complex)
    h_pad[:len(h)] = h
    return np.fft.fft(h_pad)


def channel_freq_response_batch(h_batch, n_fft=N_FFT):
    """Vectorized version. h_batch: (n_samples, n_paths) → H: (n_samples, n_fft)"""
    n_samples = h_batch.shape[0]
    h_pad = np.zeros((n_samples, n_fft), dtype=complex)
    h_pad[:, :h_batch.shape[1]] = h_batch
    return np.fft.fft(h_pad, axis=1)


# ══════════════════════════════════════════════════════════════════
# OFDM Transmitter
# ══════════════════════════════════════════════════════════════════

def ofdm_tx(bits):
    """
    OFDM Transmitter.
    1. BPSK modulate data bits
    2. Insert pilots at PILOT_POS
    3. IFFT → time domain
    4. Prepend cyclic prefix

    bits : (N_DATA_SC,)
    Returns:
        tx : (N_FFT + N_CP,)  time-domain signal
        X  : (N_FFT,)         frequency-domain symbol (for reference)
    """
    assert len(bits) == N_DATA_SC, f"Expected {N_DATA_SC} bits, got {len(bits)}"

    X = np.zeros(N_FFT, dtype=complex)
    X[PILOT_POS] = PILOT_VALUE
    X[DATA_POS]  = bpsk_mod(bits)

    # IFFT: frequency → time
    x_time = np.fft.ifft(X)   # shape (N_FFT,)

    # Cyclic prefix = last N_CP samples of x_time
    tx = np.concatenate([x_time[-N_CP:], x_time])
    return tx, X


# ══════════════════════════════════════════════════════════════════
# Channel Application (time domain)
# ══════════════════════════════════════════════════════════════════

def apply_channel(tx, h, snr_db):
    """
    Linear convolution with multipath channel + AWGN.

    tx     : (N_FFT + N_CP,)
    h      : (N_PATHS,)
    snr_db : scalar

    The CP length N_CP >= N_PATHS ensures the linear convolution within
    the data portion acts as circular convolution → Y[k] = H[k]*X[k].

    Returns rx : (N_FFT + N_CP,)
    """
    rx_clean = np.convolve(tx, h)[: N_FFT + N_CP]

    sig_power = np.mean(np.abs(rx_clean) ** 2)
    snr_lin   = 10 ** (snr_db / 10)
    noise_std = np.sqrt(sig_power / (2 * snr_lin))

    noise = noise_std * (np.random.randn(N_FFT + N_CP) +
                         1j * np.random.randn(N_FFT + N_CP))
    return rx_clean + noise


# ══════════════════════════════════════════════════════════════════
# OFDM Receiver
# ══════════════════════════════════════════════════════════════════

def ofdm_rx(rx):
    """
    OFDM Receiver.
    1. Remove cyclic prefix
    2. FFT → frequency domain

    rx : (N_FFT + N_CP,)
    Returns Y : (N_FFT,)

    After this: Y[k] = H[k] * X[k] + W[k]
    """
    x_no_cp = rx[N_CP: N_CP + N_FFT]
    return np.fft.fft(x_no_cp)


# ══════════════════════════════════════════════════════════════════
# Equalization + BER
# ══════════════════════════════════════════════════════════════════

def equalize_zf(Y, H_est):
    """
    Zero-Forcing equalization: X_hat[k] = Y[k] / H_est[k]
    Returns estimated data symbols at DATA_POS.
    """
    eps = 1e-9  # avoid divide-by-zero
    X_hat = Y[DATA_POS] / (H_est[DATA_POS] + eps)
    return X_hat


def compute_ber_one_snr(estimator_fn, snr_db, n_trials=N_TRIALS):
    """
    Monte Carlo BER at a single SNR point.
    estimator_fn: function(Y) → H_est (N_FFT,)
    """
    errors = 0
    total  = 0
    for _ in range(n_trials):
        bits  = np.random.randint(0, 2, N_DATA_SC)
        tx, _ = ofdm_tx(bits)
        h     = generate_channel()
        rx    = apply_channel(tx, h, snr_db)
        Y     = ofdm_rx(rx)

        H_est    = estimator_fn(Y)
        X_hat    = equalize_zf(Y, H_est)
        bits_hat = bpsk_demod(X_hat)

        errors += np.sum(bits_hat != bits)
        total  += N_DATA_SC

    return errors / total


def run_ber_simulation(estimators_dict, snr_range=SNR_EVAL_RANGE, n_trials=N_TRIALS):
    """
    Full BER vs SNR simulation for multiple estimators.

    estimators_dict: { 'Name': estimator_fn, ... }
        For 'Perfect CSI', estimator_fn receives (Y, H_true) — handled specially.

    Returns: { 'Name': np.array(ber values) }
    """
    import sys

    results = {name: [] for name in estimators_dict}

    for snr_db in snr_range:
        print(f"  SNR = {snr_db:2d} dB ...", end=" ", flush=True)
        counters = {name: [0, 0] for name in estimators_dict}   # [errors, total]

        for _ in range(n_trials):
            bits  = np.random.randint(0, 2, N_DATA_SC)
            tx, _ = ofdm_tx(bits)
            h     = generate_channel()
            H_true = channel_freq_response(h)
            rx    = apply_channel(tx, h, snr_db)
            Y     = ofdm_rx(rx)

            for name, fn in estimators_dict.items():
                if name == "Perfect CSI":
                    H_est = H_true
                else:
                    H_est = fn(Y)

                X_hat    = equalize_zf(Y, H_est)
                bits_hat = bpsk_demod(X_hat)

                counters[name][0] += np.sum(bits_hat != bits)
                counters[name][1] += N_DATA_SC

        for name in results:
            ber = counters[name][0] / counters[name][1]
            results[name].append(max(ber, 1e-6))   # floor to avoid log(0)
        print("done")

    return {name: np.array(v) for name, v in results.items()}
