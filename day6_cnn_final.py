"""
DAY 6 — CNN Channel Estimator + Final Comparison
================================================
CNN Design Philosophy:
  The channel in frequency domain is a SMOOTH function of subcarrier index.
  A 1D CNN can learn local frequency correlations → better interpolation.

  Input:  Sparse LS estimate on full N_FFT grid   shape (3, 64)
            ch0 = H_ls_pilots placed at pilot positions, 0 elsewhere (real)
            ch1 = same (imag)
            ch2 = mask (1 at pilots, 0 elsewhere)
  Output: Full channel estimate                   shape (2, 64) → flatten (128,)

  The mask channel tells the CNN WHERE the observations are,
  so it can intelligently "fill in" the gaps.

Run: python day6_cnn_final.py
Requires: dataset.npz, dnn_model.pt, classical_ber_results.npy
Output:   cnn_model.pt, day6_final_comparison.png  ← main figure for README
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
from day4_generate_dataset import make_cnn_input
from day5_dnn import DNNEstimator, dnn_estimate


# ═══════════════════════════════════════════════════════════════
# CNN Model
# ═══════════════════════════════════════════════════════════════

class CNNEstimator(nn.Module):
    """
    1D Convolutional channel estimator.

    Treats the sparse pilot observations as a 1D signal on a
    frequency grid, and uses CNNs to learn the channel's
    frequency-domain correlation structure.

    Input:  (batch, 3, N_FFT)  — sparse LS + mask
    Output: (batch, 2*N_FFT)   — [Re(H), Im(H)]
    """
    def __init__(self, n_fft=N_FFT):
        super().__init__()

        # Convolutional feature extractor
        self.conv_blocks = nn.Sequential(
            # Block 1: detect local pilot patterns
            nn.Conv1d(3, 64, kernel_size=9, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            # Block 2: learn intermediate-range correlations
            nn.Conv1d(64, 64, kernel_size=9, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            # Block 3: refine
            nn.Conv1d(64, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            # Output: real + imag channels
            nn.Conv1d(32, 2, kernel_size=9, padding=4),
        )

    def forward(self, x):
        # x: (batch, 3, N_FFT)
        out = self.conv_blocks(x)        # (batch, 2, N_FFT)
        return out.reshape(out.size(0), -1)   # (batch, 2*N_FFT)


# ═══════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════

def train_cnn(model, X_train, Y_train, X_val, Y_val,
              epochs=80, batch_size=512, lr=1e-3):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Using device: {device}")
    model = model.to(device)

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

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(Xv), Yv).item()
        val_losses.append(val_loss)

        if epoch % 10 == 0:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch:3d}/{epochs}  "
                  f"Train={train_losses[-1]:.6f}  "
                  f"Val={val_losses[-1]:.6f}  "
                  f"({elapsed:.1f}s)")

    return train_losses, val_losses


# ═══════════════════════════════════════════════════════════════
# Inference wrapper for CNN
# ═══════════════════════════════════════════════════════════════

def cnn_estimate(Y, model, device):
    """
    Y: (N_FFT,) complex received signal
    Returns: H_est (N_FFT,) complex
    """
    cnn_in = make_cnn_input(Y)   # (3, N_FFT) float32
    x_t    = torch.FloatTensor(cnn_in).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        out = model(x_t).cpu().numpy()[0]   # (2*N_FFT,)

    return out[:N_FFT] + 1j * out[N_FFT:]


# ═══════════════════════════════════════════════════════════════
# BER Evaluation (all estimators)
# ═══════════════════════════════════════════════════════════════

def eval_ber(estimator_fn, snr_range=SNR_EVAL_RANGE, n_trials=N_TRIALS, label=""):
    bers = []
    for snr_db in snr_range:
        errors, total = 0, 0
        for _ in range(n_trials):
            bits  = np.random.randint(0, 2, N_DATA_SC)
            tx, _ = ofdm_tx(bits)
            h     = generate_channel()
            rx    = apply_channel(tx, h, snr_db)
            Y     = ofdm_rx(rx)
            H_est = estimator_fn(Y)
            X_hat = equalize_zf(Y, H_est)
            bits_hat = bpsk_demod(X_hat)
            errors += np.sum(bits_hat != bits)
            total  += N_DATA_SC
        bers.append(max(errors / total, 1e-6))
        print(f"  [{label}] SNR={snr_db:2d}dB → BER={bers[-1]:.5f}")
    return np.array(bers)


# ═══════════════════════════════════════════════════════════════
# Final Comparison Plot
# ═══════════════════════════════════════════════════════════════

def final_plot(snr_range, all_bers, save_path="day6_final_comparison.png"):
    """
    Main result figure — this is what goes in your README and GitHub.
    """
    style = {
        "Perfect CSI"  : dict(color="green",      marker="D", ls="-",  lw=2.5, ms=8),
        "LS Linear"    : dict(color="gray",        marker="^", ls="--", lw=1.5, ms=7),
        "LS Spline"    : dict(color="steelblue",   marker="s", ls="--", lw=2,   ms=7),
        "DNN"          : dict(color="darkorange",  marker="o", ls="-",  lw=2,   ms=7),
        "CNN"          : dict(color="crimson",     marker="*", ls="-",  lw=2.5, ms=9),
    }

    fig, ax = plt.subplots(figsize=(9, 6))

    for name, bers in all_bers.items():
        kw = style.get(name, {})
        ax.semilogy(snr_range, bers, label=name, **kw)

    ax.axhline(y=1e-3, color='gray', ls=':', lw=1, alpha=0.6)
    ax.text(1, 1.4e-3, "BER = 10⁻³", fontsize=9, color='gray')

    ax.set_xlabel("SNR (dB)", fontsize=13)
    ax.set_ylabel("Bit Error Rate (BER)", fontsize=13)
    ax.set_title("DL-based Channel Estimation for OFDM\n"
                 "BER vs SNR — All Methods Comparison", fontsize=13, fontweight='bold')
    ax.legend(fontsize=11, loc='lower left')
    ax.grid(True, which='both', alpha=0.3)
    ax.set_xlim(snr_range[0] - 1, snr_range[-1] + 1)
    ax.set_ylim(1e-4, 1)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n✓ Main figure saved: {save_path}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("DAY 6 — CNN Estimator + Final Comparison")
    print("=" * 55)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── Load dataset ──
    if not os.path.exists(DATASET_FILE):
        print(f"ERROR: {DATASET_FILE} not found. Run day4 first.")
        sys.exit(1)

    print(f"\nLoading dataset...")
    data     = np.load(DATASET_FILE)
    cnn_X_tr  = data['cnn_X_train']
    cnn_Y_tr  = data['cnn_Y_train']
    cnn_X_val = data['cnn_X_val']
    cnn_Y_val = data['cnn_Y_val']
    # Note: CNN Y labels shape is (n, 2, N_FFT) — flatten for MSELoss
    cnn_Y_tr_flat  = cnn_Y_tr.reshape(len(cnn_Y_tr), -1)
    cnn_Y_val_flat = cnn_Y_val.reshape(len(cnn_Y_val), -1)
    print(f"  CNN input shape: {cnn_X_tr.shape}")

    # ── Train CNN ──
    print("\nTraining CNN...")
    cnn_model = CNNEstimator()
    print(f"  Parameters: {sum(p.numel() for p in cnn_model.parameters()):,}")

    train_losses, val_losses = train_cnn(
        cnn_model, cnn_X_tr, cnn_Y_tr_flat, cnn_X_val, cnn_Y_val_flat
    )
    torch.save(cnn_model.state_dict(), CNN_MODEL_FILE)
    print(f"\n✓ Model saved: {CNN_MODEL_FILE}")

    # ── Load DNN ──
    if not os.path.exists(DNN_MODEL_FILE):
        print(f"WARNING: {DNN_MODEL_FILE} not found. Run day5 first.")
        dnn_model = None
    else:
        dnn_model = DNNEstimator()
        dnn_model.load_state_dict(torch.load(DNN_MODEL_FILE, map_location=device))
        dnn_model.to(device)

    # ── Load classical results ──
    classical_results = {}
    if os.path.exists("classical_ber_results.npy"):
        classical_results = np.load("classical_ber_results.npy", allow_pickle=True).item()

    # ── Evaluate CNN BER ──
    cnn_model.load_state_dict(torch.load(CNN_MODEL_FILE, map_location=device))
    cnn_model.to(device)

    print("\nEvaluating BER — CNN...")
    bers_cnn = eval_ber(lambda Y: cnn_estimate(Y, cnn_model, device),
                         label="CNN")

    all_bers = {}
    all_bers.update(classical_results)   # Perfect CSI, LS Linear, LS Spline

    if dnn_model is not None:
        print("\nEvaluating BER — DNN...")
        bers_dnn = eval_ber(lambda Y: dnn_estimate(Y, dnn_model, device),
                             label="DNN")
        all_bers["DNN"] = bers_dnn

    all_bers["CNN"] = bers_cnn

    # ── Final plot ──
    final_plot(SNR_EVAL_RANGE, all_bers)

    # ── Loss comparison plot ──
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(train_losses, label="CNN Train", color='crimson')
    ax.semilogy(val_losses,   label="CNN Val",   color='salmon', ls='--')
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    ax.set_title("CNN Training Loss")
    ax.legend(); ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()
    plt.savefig("day6_cnn_loss.png", dpi=120, bbox_inches='tight')
    plt.show()

    # ── SNR Gap Summary ──
    print("\n" + "=" * 55)
    print("Final Results: SNR at BER = 10⁻²")
    print("=" * 55)
    target = 1e-2
    for name, bers in all_bers.items():
        idx = np.where(bers <= target)[0]
        snr_req = SNR_EVAL_RANGE[idx[0]] if len(idx) > 0 else ">30"
        print(f"  {name:20s}: {snr_req} dB")

    print("\n=== Day 6 Complete ===")
    print("What you have:")
    print("  • day6_final_comparison.png  ← MAIN FIGURE for README")
    print("  • cnn_model.pt")
    print("\nTomorrow: Polish GitHub repo and write README.")
