"""
DAY 2 — Least Squares (LS) Channel Estimator
=============================================
Goal: Implement LS estimator from pilot observations.
      Visualize estimated vs true channel.
      Understand the interpolation problem.

Key math:
  At pilot subcarrier k:   Y[k] = H[k] * X_p + W[k]
  LS estimate:             Ĥ[k] = Y[k] / X_p   (only at pilot positions)
  Then interpolate to all subcarriers.

Run: python day2_ls_estimator.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from params import *
from ofdm_utils import (
    generate_channel, channel_freq_response,
    ofdm_tx, apply_channel, ofdm_rx
)

np.random.seed(0)


# ═══════════════════════════════════════════════════════════════
# CLASSICAL ESTIMATORS
# ═══════════════════════════════════════════════════════════════

def ls_linear(Y):
    """
    LS estimation with LINEAR interpolation.
    Step 1: Get H at pilots  →  Ĥ_pilot[k] = Y[k] / X_p
    Step 2: Linear interpolation → all N_FFT subcarriers
    """
    H_pilots = Y[PILOT_POS] / PILOT_VALUE

    f_re = interp1d(PILOT_POS, H_pilots.real, kind='linear', fill_value='extrapolate')
    f_im = interp1d(PILOT_POS, H_pilots.imag, kind='linear', fill_value='extrapolate')

    all_k = np.arange(N_FFT)
    return f_re(all_k) + 1j * f_im(all_k)


def ls_spline(Y):
    """
    LS estimation with CUBIC SPLINE interpolation.
    Smoother than linear — better for frequency-selective fading.
    """
    H_pilots = Y[PILOT_POS] / PILOT_VALUE

    f_re = interp1d(PILOT_POS, H_pilots.real, kind='cubic', fill_value='extrapolate')
    f_im = interp1d(PILOT_POS, H_pilots.imag, kind='cubic', fill_value='extrapolate')

    all_k = np.arange(N_FFT)
    return f_re(all_k) + 1j * f_im(all_k)


# ═══════════════════════════════════════════════════════════════
# VISUALIZE ONE CHANNEL REALIZATION
# ═══════════════════════════════════════════════════════════════

def visualize_estimation(snr_db=15):
    bits     = np.random.randint(0, 2, N_DATA_SC)
    tx, X    = ofdm_tx(bits)
    h        = generate_channel()
    H_true   = channel_freq_response(h)

    rx       = apply_channel(tx, h, snr_db)
    Y        = ofdm_rx(rx)

    H_ls_lin    = ls_linear(Y)
    H_ls_spline = ls_spline(Y)

    # Pilot observations (noisy)
    H_obs_pilots = Y[PILOT_POS] / PILOT_VALUE

    k = np.arange(N_FFT)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"Day 2 — LS Channel Estimation  (SNR = {snr_db} dB)", fontsize=13, fontweight='bold')

    # --- Plot 1: Real part ---
    ax = axes[0, 0]
    ax.plot(k, H_true.real, 'k-', linewidth=2, label='True H (real)')
    ax.plot(k, H_ls_lin.real, 'b--', linewidth=1.5, label='LS Linear (real)')
    ax.plot(k, H_ls_spline.real, 'r--', linewidth=1.5, label='LS Spline (real)')
    ax.scatter(PILOT_POS, H_obs_pilots.real, s=60, color='orange', zorder=5, label='Pilot obs. (noisy)')
    ax.set_title("Real Part of H[k]")
    ax.set_xlabel("Subcarrier k")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Plot 2: Imaginary part ---
    ax = axes[0, 1]
    ax.plot(k, H_true.imag, 'k-', linewidth=2, label='True H (imag)')
    ax.plot(k, H_ls_lin.imag, 'b--', linewidth=1.5, label='LS Linear (imag)')
    ax.plot(k, H_ls_spline.imag, 'r--', linewidth=1.5, label='LS Spline (imag)')
    ax.scatter(PILOT_POS, H_obs_pilots.imag, s=60, color='orange', zorder=5, label='Pilot obs. (noisy)')
    ax.set_title("Imaginary Part of H[k]")
    ax.set_xlabel("Subcarrier k")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Plot 3: Magnitude ---
    ax = axes[1, 0]
    ax.plot(k, np.abs(H_true), 'k-', linewidth=2, label='|H_true|')
    ax.plot(k, np.abs(H_ls_lin), 'b--', linewidth=1.5, label='|H_ls_linear|')
    ax.plot(k, np.abs(H_ls_spline), 'r--', linewidth=1.5, label='|H_ls_spline|')
    ax.scatter(PILOT_POS, np.abs(H_obs_pilots), s=60, color='orange', zorder=5, label='|Pilot obs.|')
    ax.set_title("Channel Magnitude |H[k]|")
    ax.set_xlabel("Subcarrier k")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Plot 4: Estimation Error ---
    ax = axes[1, 1]
    err_lin    = np.abs(H_ls_lin - H_true) ** 2
    err_spline = np.abs(H_ls_spline - H_true) ** 2
    ax.plot(k, 10 * np.log10(err_lin + 1e-10), 'b-', linewidth=1.5,
            label=f'Linear   MSE={np.mean(err_lin):.4f}')
    ax.plot(k, 10 * np.log10(err_spline + 1e-10), 'r-', linewidth=1.5,
            label=f'Spline   MSE={np.mean(err_spline):.4f}')
    ax.set_title("Per-Subcarrier Estimation Error (dB)")
    ax.set_xlabel("Subcarrier k")
    ax.set_ylabel("|Ĥ - H|² (dB)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("day2_output.png", dpi=120, bbox_inches='tight')
    plt.show()
    print("✓ Plot saved: day2_output.png")

    mse_lin    = np.mean(np.abs(H_ls_lin - H_true) ** 2)
    mse_spline = np.mean(np.abs(H_ls_spline - H_true) ** 2)
    print(f"\n  MSE  LS Linear  : {mse_lin:.6f}")
    print(f"  MSE  LS Spline  : {mse_spline:.6f}")
    print(f"  → Spline {'better' if mse_spline < mse_lin else 'worse'} than Linear (this channel realization)")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("DAY 2 — LS Channel Estimation")
    print("=" * 55)

    print("\nVisualizing estimation at SNR=15dB...")
    visualize_estimation(snr_db=15)

    print("\n=== Day 2 Complete ===")
    print("What you learned:")
    print("  • LS = Y_pilot / X_pilot  (one-line estimator)")
    print("  • Linear vs Spline interpolation tradeoff")
    print("  • Channel estimation error = future BER penalty")
    print("\nTomorrow: Full BER vs SNR curves for classical methods.")
    print("Export these functions — Day 3 imports them directly:")
    print("  from day2_ls_estimator import ls_linear, ls_spline")
