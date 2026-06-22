"""
DAY 1 — OFDM Transceiver: Build It, See It, Trust It
=====================================================
Goal: Simulate one complete OFDM symbol through a multipath channel.
      Use PERFECT channel knowledge to verify the system works.
      Plot: channel response, received constellation, BER vs SNR baseline.

Run: python day1_transceiver.py
"""

import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from params import *
from ofdm_utils import (
    bpsk_mod, bpsk_demod,
    generate_channel, channel_freq_response,
    ofdm_tx, apply_channel, ofdm_rx,
    equalize_zf, run_ber_simulation
)

np.random.seed(42)

# ─────────────────────────────────────────────────────────
# STEP 1: One Complete Transmission (sanity check)
# ─────────────────────────────────────────────────────────
print("=" * 55)
print("DAY 1 — OFDM Transceiver Sanity Check")
print("=" * 55)

bits_tx   = np.random.randint(0, 2, N_DATA_SC)
tx, X     = ofdm_tx(bits_tx)
h         = generate_channel()
H_true    = channel_freq_response(h)

rx_20dB   = apply_channel(tx, h, snr_db=20)
Y_20dB    = ofdm_rx(rx_20dB)

# Perfect equalization using true channel
X_hat_perfect = Y_20dB[DATA_POS] / H_true[DATA_POS]
bits_rx        = bpsk_demod(X_hat_perfect)

ber_perfect = np.mean(bits_rx != bits_tx)
print(f"\n  Transmitted bits (first 10): {bits_tx[:10]}")
print(f"  Received bits   (first 10): {bits_rx[:10]}")
print(f"\n  BER with perfect CSI @ SNR=20dB: {ber_perfect:.4f}")
print(f"  (Expected: very close to 0.0)\n")


# ─────────────────────────────────────────────────────────
# STEP 2: Quick BER vs SNR (perfect CSI — upper bound)
# ─────────────────────────────────────────────────────────
print("Running BER vs SNR with Perfect CSI (upper bound)...")
snr_range_coarse = np.arange(0, 31, 6)
bers_perfect = []

for snr in snr_range_coarse:
    errors, total = 0, 0
    for _ in range(500):
        b    = np.random.randint(0, 2, N_DATA_SC)
        tx_,_ = ofdm_tx(b)
        h_   = generate_channel()
        H_   = channel_freq_response(h_)
        rx_  = apply_channel(tx_, h_, snr)
        Y_   = ofdm_rx(rx_)
        X_h  = Y_[DATA_POS] / H_[DATA_POS]
        b_h  = bpsk_demod(X_h)
        errors += np.sum(b_h != b)
        total  += N_DATA_SC
    bers_perfect.append(max(errors / total, 1e-6))
    print(f"  SNR={snr:2d}dB → BER={bers_perfect[-1]:.4f}")


# ─────────────────────────────────────────────────────────
# STEP 3: Plots
# ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Day 1 — OFDM Transceiver Verification", fontsize=13, fontweight='bold')

# Plot 1: Channel frequency response
axes[0].plot(np.abs(H_true), color='steelblue', linewidth=1.5)
axes[0].set_title("Channel Frequency Response |H[k]|")
axes[0].set_xlabel("Subcarrier Index k")
axes[0].set_ylabel("Magnitude")
axes[0].axvline(x=PILOT_POS[0], color='red', linestyle='--', alpha=0.4, label='Pilot positions')
for p in PILOT_POS[1:]:
    axes[0].axvline(x=p, color='red', linestyle='--', alpha=0.4)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Constellation before and after equalization
axes[1].scatter(Y_20dB[DATA_POS].real, Y_20dB[DATA_POS].imag,
                s=20, alpha=0.5, label='Before equalization', color='tomato')
axes[1].scatter(X_hat_perfect.real, X_hat_perfect.imag,
                s=20, alpha=0.5, label='After equalization (perfect CSI)', color='steelblue')
axes[1].axvline(x=0, color='black', linewidth=0.5)
axes[1].set_title("BPSK Constellation @ SNR=20dB")
axes[1].set_xlabel("In-phase (I)")
axes[1].set_ylabel("Quadrature (Q)")
axes[1].legend(fontsize=8)
axes[1].grid(True, alpha=0.3)
axes[1].set_xlim(-3, 3)
axes[1].set_ylim(-3, 3)

# Plot 3: BER vs SNR
axes[2].semilogy(snr_range_coarse, bers_perfect, 'o-', color='green',
                 linewidth=2, markersize=6, label='Perfect CSI (upper bound)')
axes[2].set_title("BER vs SNR — Perfect CSI")
axes[2].set_xlabel("SNR (dB)")
axes[2].set_ylabel("BER")
axes[2].legend()
axes[2].grid(True, which='both', alpha=0.3)
axes[2].set_ylim(1e-4, 1)

plt.tight_layout()
plt.savefig("day1_output.png", dpi=120, bbox_inches='tight')
plt.show()
print("\n✓ Plot saved: day1_output.png")
print("\n=== Day 1 Complete ===")
print("What you built:")
print("  • Full OFDM transceiver (TX → Rayleigh channel → RX)")
print("  • Verified Y[k] = H[k]*X[k]+W[k] relationship")
print("  • Perfect CSI BER curve = your upper bound / target")
print("\nTomorrow: Replace 'perfect CSI' with LS estimator from pilots.")
