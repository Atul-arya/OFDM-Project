# params.py — Global OFDM System Parameters
# Import this in every day's script

import numpy as np

# ─────────────────────────────────────────
# OFDM System
# ─────────────────────────────────────────
N_FFT      = 64    # Total subcarriers
N_CP       = 16    # Cyclic prefix length (must be >= N_PATHS)
N_PILOTS   = 8     # Pilot subcarriers (evenly spaced)
N_PATHS    = 6     # Multipath channel taps

PILOT_SPACING = N_FFT // N_PILOTS   # = 8

# Subcarrier index arrays
PILOT_POS = np.arange(0, N_FFT, PILOT_SPACING)                            # [0,8,16,...,56]
DATA_POS  = np.array([k for k in range(N_FFT) if k not in PILOT_POS])    # 56 positions
N_DATA_SC = len(DATA_POS)   # 56

PILOT_VALUE = 1.0 + 0j   # Known pilot symbol at TX

# ─────────────────────────────────────────
# Simulation / Training
# ─────────────────────────────────────────
TRAIN_SAMPLES = 50_000
VAL_SAMPLES   = 5_000
SNR_TRAIN_MIN = 0    # dB  (train model to be robust across SNR)
SNR_TRAIN_MAX = 30   # dB

SNR_EVAL_RANGE = np.arange(0, 31, 3)   # 0, 3, 6, ..., 30 dB
N_TRIALS       = 2000                   # Monte Carlo trials per SNR point

# ─────────────────────────────────────────
# Files
# ─────────────────────────────────────────
DATASET_FILE   = "dataset.npz"
DNN_MODEL_FILE = "dnn_model.pt"
CNN_MODEL_FILE = "cnn_model.pt"

if __name__ == "__main__":
    print("=== OFDM System Configuration ===")
    print(f"  FFT Size:            {N_FFT}")
    print(f"  Cyclic Prefix:       {N_CP}")
    print(f"  Pilot Positions:     {PILOT_POS}")
    print(f"  Data Subcarriers:    {N_DATA_SC}")
    print(f"  Channel Paths:       {N_PATHS}")
    print(f"  Training Samples:    {TRAIN_SAMPLES:,}")
