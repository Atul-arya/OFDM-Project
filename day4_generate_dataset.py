"""
DAY 4 — Generate ML Training Dataset
=====================================
Goal: Create (input, label) pairs to train the DNN and CNN.

For DNN:
  input  = [Re(Y[PILOT_POS]), Im(Y[PILOT_POS])]   shape: (2*N_PILOTS,) = (16,)
  label  = [Re(H_true), Im(H_true)]                shape: (2*N_FFT,)   = (128,)

For CNN (slightly different input format):
  input  = sparse LS estimate on full grid          shape: (3, N_FFT) = (3, 64)
              channel 0 = H_ls_sparse.real
              channel 1 = H_ls_sparse.imag
              channel 2 = mask (1 at pilots, 0 elsewhere)
  label  = [Re(H_true), Im(H_true)]                shape: (2, N_FFT) = (2, 64)

SNR is randomized per sample → model learns to work at any SNR.

Run: python day4_generate_dataset.py
Output: dataset.npz  (~30MB, generates in <1 minute)
"""

import numpy as np
import time
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from params import *
from ofdm_utils import (
    generate_channel, channel_freq_response,
    ofdm_tx, apply_channel, ofdm_rx
)


# ═══════════════════════════════════════════════════════════════
# Helper: build CNN sparse input from received Y
# ═══════════════════════════════════════════════════════════════

def make_cnn_input(Y):
    """
    Convert received frequency-domain signal Y (N_FFT,) to CNN input.
    1. Compute noisy LS estimate at pilot positions
    2. Place on N_FFT grid (sparse), zeros elsewhere
    3. Return shape (3, N_FFT): [real, imag, mask]
    """
    H_ls_pilots = Y[PILOT_POS] / PILOT_VALUE

    sparse_re = np.zeros(N_FFT, dtype=np.float32)
    sparse_im = np.zeros(N_FFT, dtype=np.float32)
    mask      = np.zeros(N_FFT, dtype=np.float32)

    sparse_re[PILOT_POS] = H_ls_pilots.real.astype(np.float32)
    sparse_im[PILOT_POS] = H_ls_pilots.imag.astype(np.float32)
    mask[PILOT_POS]      = 1.0

    return np.stack([sparse_re, sparse_im, mask], axis=0)   # (3, N_FFT)


# ═══════════════════════════════════════════════════════════════
# Dataset Generator
# ═══════════════════════════════════════════════════════════════

def generate_dataset(n_samples, snr_min=SNR_TRAIN_MIN, snr_max=SNR_TRAIN_MAX):
    """
    Returns:
      dnn_inputs  : (n_samples, 2*N_PILOTS)      float32
      cnn_inputs  : (n_samples, 3, N_FFT)        float32
      labels_dnn  : (n_samples, 2*N_FFT)         float32
      labels_cnn  : (n_samples, 2, N_FFT)        float32
    """
    dnn_inputs  = np.zeros((n_samples, 2 * N_PILOTS), dtype=np.float32)
    cnn_inputs  = np.zeros((n_samples, 3, N_FFT),     dtype=np.float32)
    labels_dnn  = np.zeros((n_samples, 2 * N_FFT),    dtype=np.float32)
    labels_cnn  = np.zeros((n_samples, 2, N_FFT),     dtype=np.float32)

    for i in range(n_samples):
        # Random SNR for this sample
        snr_db = np.random.uniform(snr_min, snr_max)

        # Random channel
        h      = generate_channel()
        H_true = channel_freq_response(h)

        # Transmit through channel
        bits   = np.random.randint(0, 2, N_DATA_SC)
        tx, _  = ofdm_tx(bits)
        rx     = apply_channel(tx, h, snr_db)
        Y      = ofdm_rx(rx)

        # DNN input: received pilots (real + imag concatenated)
        Y_pilots = Y[PILOT_POS]
        dnn_inputs[i] = np.concatenate([Y_pilots.real, Y_pilots.imag]).astype(np.float32)

        # CNN input: sparse LS on full grid
        cnn_inputs[i] = make_cnn_input(Y)

        # Labels: true channel (real + imag)
        labels_dnn[i] = np.concatenate([H_true.real, H_true.imag]).astype(np.float32)
        labels_cnn[i] = np.stack([H_true.real, H_true.imag], axis=0).astype(np.float32)

        if (i + 1) % 10_000 == 0:
            print(f"  Generated {i+1:,} / {n_samples:,} samples")

    return dnn_inputs, cnn_inputs, labels_dnn, labels_cnn


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("DAY 4 — ML Dataset Generation")
    print("=" * 55)
    print(f"\nGenerating {TRAIN_SAMPLES:,} training + {VAL_SAMPLES:,} validation samples")
    print(f"SNR range: [{SNR_TRAIN_MIN}, {SNR_TRAIN_MAX}] dB  (randomized per sample)\n")

    t0 = time.time()

    print("Generating TRAINING set...")
    dnn_X_tr, cnn_X_tr, dnn_Y_tr, cnn_Y_tr = generate_dataset(TRAIN_SAMPLES)

    print("\nGenerating VALIDATION set...")
    dnn_X_val, cnn_X_val, dnn_Y_val, cnn_Y_val = generate_dataset(VAL_SAMPLES)

    print(f"\nTime taken: {time.time()-t0:.1f}s")

    # Save
    np.savez(DATASET_FILE,
             dnn_X_train=dnn_X_tr, dnn_Y_train=dnn_Y_tr,
             dnn_X_val=dnn_X_val,   dnn_Y_val=dnn_Y_val,
             cnn_X_train=cnn_X_tr, cnn_Y_train=cnn_Y_tr,
             cnn_X_val=cnn_X_val,   cnn_Y_val=cnn_Y_val)

    file_size = os.path.getsize(DATASET_FILE) / 1e6
    print(f"✓ Saved: {DATASET_FILE}  ({file_size:.1f} MB)")

    print("\n=== Dataset Summary ===")
    print(f"  DNN input  shape (train): {dnn_X_tr.shape}  → 2*N_PILOTS = {2*N_PILOTS} features")
    print(f"  DNN label  shape (train): {dnn_Y_tr.shape}  → 2*N_FFT   = {2*N_FFT} targets")
    print(f"  CNN input  shape (train): {cnn_X_tr.shape}  → [real,imag,mask] x N_FFT")
    print(f"  CNN label  shape (train): {cnn_Y_tr.shape}  → [real,imag] x N_FFT")

    print("\n=== Day 4 Complete ===")
    print("Tomorrow: Feed this into a DNN and train it.")
