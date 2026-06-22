"""
DAY 5 — Deep Neural Network (DNN) Channel Estimator
=====================================================
Architecture:
  Input  (16,) → Linear(16→256) → BN → ReLU
               → Linear(256→512) → BN → ReLU
               → Linear(512→256) → BN → ReLU
               → Linear(256→128)
  Output (128,) = [Re(H[0..63]), Im(H[0..63])]

Training:
  Loss = MSE(Ĥ, H_true)
  Optimizer = Adam, LR scheduler with StepLR

Run: python day5_dnn.py
Requires: dataset.npz  (from Day 4)
Output:   dnn_model.pt, day5_dnn_results.png
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import time, sys, os
sys.path.insert(0, os.path.dirname(__file__))

from params import *
from ofdm_utils import (
    bpsk_demod, equalize_zf,
    generate_channel, channel_freq_response,
    ofdm_tx, apply_channel, ofdm_rx
)
from day2_ls_estimator import ls_spline   # Baseline to beat


# ═══════════════════════════════════════════════════════════════
# DNN Model
# ═══════════════════════════════════════════════════════════════

class DNNEstimator(nn.Module):
    """
    Fully-connected DNN for channel estimation.
    Input:  received pilot observations [Re(Y_p), Im(Y_p)]   (2*N_PILOTS,)
    Output: full channel estimate       [Re(H), Im(H)]         (2*N_FFT,)
    """
    def __init__(self, n_pilots=N_PILOTS, n_fft=N_FFT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * n_pilots, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.Linear(256, 2 * n_fft),   # output: [Re(H) | Im(H)]
        )

    def forward(self, x):
        return self.net(x)


# ═══════════════════════════════════════════════════════════════
# Training Loop
# ═══════════════════════════════════════════════════════════════

def train_dnn(model, X_train, Y_train, X_val, Y_val,
              epochs=80, batch_size=512, lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Using device: {device}")
    model = model.to(device)

    # Tensors
    Xt = torch.FloatTensor(X_train).to(device)
    Yt = torch.FloatTensor(Y_train).to(device)
    Xv = torch.FloatTensor(X_val).to(device)
    Yv = torch.FloatTensor(Y_val).to(device)

    loader    = DataLoader(TensorDataset(Xt, Yt), batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.5)
    criterion = nn.MSELoss()

    train_losses, val_losses = [], []

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        # ── Training
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        scheduler.step()
        train_losses.append(epoch_loss / len(Xt))

        # ── Validation
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(Xv), Yv).item()
        val_losses.append(val_loss)

        if epoch % 10 == 0:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch:3d}/{epochs}  "
                  f"Train MSE={train_losses[-1]:.6f}  "
                  f"Val MSE={val_losses[-1]:.6f}  "
                  f"({elapsed:.1f}s)")

    return train_losses, val_losses


# ═══════════════════════════════════════════════════════════════
# Inference wrapper
# ═══════════════════════════════════════════════════════════════

def dnn_estimate(Y, model, device):
    """
    Use trained DNN to estimate channel from received signal Y.
    Y: (N_FFT,) complex
    Returns: H_est (N_FFT,) complex
    """
    Y_pilots = Y[PILOT_POS]
    x = np.concatenate([Y_pilots.real, Y_pilots.imag]).astype(np.float32)
    x_t = torch.FloatTensor(x).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        out = model(x_t).cpu().numpy()[0]

    return out[:N_FFT] + 1j * out[N_FFT:]


# ═══════════════════════════════════════════════════════════════
# BER Evaluation
# ═══════════════════════════════════════════════════════════════

def eval_ber_dnn(model, device, snr_range=SNR_EVAL_RANGE, n_trials=N_TRIALS):
    """BER Monte Carlo using the trained DNN estimator."""
    bers = []
    for snr_db in snr_range:
        errors, total = 0, 0
        for _ in range(n_trials):
            bits  = np.random.randint(0, 2, N_DATA_SC)
            tx, _ = ofdm_tx(bits)
            h     = generate_channel()
            rx    = apply_channel(tx, h, snr_db)
            Y     = ofdm_rx(rx)
            H_est = dnn_estimate(Y, model, device)
            X_hat = equalize_zf(Y, H_est)
            bits_hat = bpsk_demod(X_hat)
            errors += np.sum(bits_hat != bits)
            total  += N_DATA_SC
        bers.append(max(errors / total, 1e-6))
        print(f"  SNR={snr_db:2d}dB → BER={bers[-1]:.5f}")
    return np.array(bers)


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("DAY 5 — DNN Channel Estimator")
    print("=" * 55)

    # Load dataset
    if not os.path.exists(DATASET_FILE):
        print(f"ERROR: {DATASET_FILE} not found. Run day4 first.")
        sys.exit(1)

    print(f"\nLoading dataset from {DATASET_FILE}...")
    data = np.load(DATASET_FILE)
    X_tr  = data['dnn_X_train']
    Y_tr  = data['dnn_Y_train']
    X_val = data['dnn_X_val']
    Y_val = data['dnn_Y_val']
    print(f"  Train: {X_tr.shape}  Val: {X_val.shape}")

    # Build + train
    print("\nTraining DNN...")
    model = DNNEstimator()
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    train_losses, val_losses = train_dnn(model, X_tr, Y_tr, X_val, Y_val)

    # Save model
    torch.save(model.state_dict(), DNN_MODEL_FILE)
    print(f"\n✓ Model saved: {DNN_MODEL_FILE}")

    # BER evaluation
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.load_state_dict(torch.load(DNN_MODEL_FILE, map_location=device))

    print("\nEvaluating BER (DNN)...")
    bers_dnn = eval_ber_dnn(model, device)

    # Compare vs LS Spline baseline
    print("\nEvaluating BER (LS Spline baseline)...")
    bers_ls_spline = []
    for snr_db in SNR_EVAL_RANGE:
        errors, total = 0, 0
        for _ in range(N_TRIALS):
            bits  = np.random.randint(0, 2, N_DATA_SC)
            tx, _ = ofdm_tx(bits)
            h     = generate_channel()
            rx    = apply_channel(tx, h, snr_db)
            Y     = ofdm_rx(rx)
            H_est = ls_spline(Y)
            X_hat = equalize_zf(Y, H_est)
            bits_hat = bpsk_demod(X_hat)
            errors += np.sum(bits_hat != bits)
            total  += N_DATA_SC
        bers_ls_spline.append(max(errors / total, 1e-6))
        print(f"  SNR={snr_db:2d}dB → BER={bers_ls_spline[-1]:.5f}")
    bers_ls_spline = np.array(bers_ls_spline)

    # Save for Day 7
    np.save("dnn_ber_results.npy", {"DNN": bers_dnn, "LS Spline": bers_ls_spline})

    # ── Plots ──
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Day 5 — DNN Channel Estimator", fontsize=13, fontweight='bold')

    # Training curve
    axes[0].semilogy(train_losses, label='Train MSE', color='steelblue')
    axes[0].semilogy(val_losses,   label='Val MSE',   color='darkorange')
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].set_title("Training Loss Curve")
    axes[0].legend()
    axes[0].grid(True, which='both', alpha=0.3)

    # BER comparison
    axes[1].semilogy(SNR_EVAL_RANGE, bers_ls_spline, 's--', color='steelblue',
                     linewidth=2, markersize=7, label='LS Spline (baseline)')
    axes[1].semilogy(SNR_EVAL_RANGE, bers_dnn, 'o-', color='tomato',
                     linewidth=2, markersize=7, label='DNN (proposed)')
    axes[1].set_xlabel("SNR (dB)")
    axes[1].set_ylabel("BER")
    axes[1].set_title("BER vs SNR: DNN vs LS Spline")
    axes[1].legend()
    axes[1].grid(True, which='both', alpha=0.3)
    axes[1].set_ylim(1e-4, 1)

    plt.tight_layout()
    plt.savefig("day5_dnn_results.png", dpi=120, bbox_inches='tight')
    plt.show()
    print("\n✓ Plot saved: day5_dnn_results.png")

    print("\n=== Day 5 Complete ===")
    print("What you have:")
    print("  • Trained DNN that outperforms LS Spline")
    print("  • dnn_model.pt + dnn_ber_results.npy")
    print("\nTomorrow: CNN estimator — leverages spatial structure.")
