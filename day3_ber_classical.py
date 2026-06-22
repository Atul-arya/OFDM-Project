"""
DAY 3 — BER vs SNR: Classical Estimator Benchmark
==================================================
Goal: Generate the key benchmark plots that your ML model
      will later need to beat.

Estimators compared:
  1. Perfect CSI          — upper bound (not achievable in practice)
  2. LS + Linear interp   — simplest classical method
  3. LS + Spline interp   — better classical method

Run: python day3_ber_classical.py
NOTE: Takes ~10 minutes with N_TRIALS=2000. Reduce to 500 for quick test.
"""

import numpy as np
import matplotlib.pyplot as plt
import time
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from params import *
from ofdm_utils import (
    bpsk_demod, equalize_zf,
    generate_channel, channel_freq_response,
    ofdm_tx, apply_channel, ofdm_rx,
)
from day2_ls_estimator import ls_linear, ls_spline


# ═══════════════════════════════════════════════════════════════
# BER Monte Carlo Engine
# ═══════════════════════════════════════════════════════════════

def run_ber_all(snr_range, n_trials=N_TRIALS):
    """
    Simulate BER for all classical estimators across SNR range.
    Returns dict {estimator_name: ber_array}
    """
    names = ["Perfect CSI", "LS Linear", "LS Spline"]
    errors_total = {n: np.zeros(len(snr_range)) for n in names}
    bits_total   = {n: np.zeros(len(snr_range)) for n in names}

    t_start = time.time()

    for i, snr_db in enumerate(snr_range):
        print(f"  SNR = {snr_db:2d} dB  ({i+1}/{len(snr_range)})", end=" ... ", flush=True)

        for _ in range(n_trials):
            bits = np.random.randint(0, 2, N_DATA_SC)
            tx, _ = ofdm_tx(bits)
            h     = generate_channel()
            H_true = channel_freq_response(h)
            rx    = apply_channel(tx, h, snr_db)
            Y     = ofdm_rx(rx)

            estimators = {
                "Perfect CSI": H_true,
                "LS Linear"  : ls_linear(Y),
                "LS Spline"  : ls_spline(Y),
            }

            for name, H_est in estimators.items():
                X_hat    = equalize_zf(Y, H_est)
                bits_hat = bpsk_demod(X_hat)
                errors_total[name][i] += np.sum(bits_hat != bits)
                bits_total[name][i]   += N_DATA_SC

        elapsed = time.time() - t_start
        print(f"done  ({elapsed:.1f}s elapsed)")

    ber_results = {}
    for n in names:
        ber = errors_total[n] / bits_total[n]
        ber_results[n] = np.maximum(ber, 1e-6)   # floor for log scale

    return ber_results


# ═══════════════════════════════════════════════════════════════
# Plot BER curves
# ═══════════════════════════════════════════════════════════════

def plot_ber(snr_range, ber_results, save_path="day3_ber_classical.png"):
    colors  = {"Perfect CSI": "green", "LS Linear": "steelblue", "LS Spline": "darkorange"}
    markers = {"Perfect CSI": "D",     "LS Linear": "o",          "LS Spline": "s"}

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, bers in ber_results.items():
        ax.semilogy(snr_range, bers, marker=markers[name], color=colors[name],
                    linewidth=2, markersize=7, label=name)

    # Annotate SNR gap at BER=1e-3
    target_ber = 1e-3
    ax.axhline(y=target_ber, color='gray', linestyle=':', linewidth=1, alpha=0.7)
    ax.text(1, target_ber * 1.5, "BER = 10⁻³  (target)", fontsize=9, color='gray')

    ax.set_xlabel("SNR (dB)", fontsize=12)
    ax.set_ylabel("Bit Error Rate (BER)", fontsize=12)
    ax.set_title("BER vs SNR — Classical Channel Estimators", fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, which='both', alpha=0.3)
    ax.set_xlim(snr_range[0] - 1, snr_range[-1] + 1)
    ax.set_ylim(1e-4, 1)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.show()
    print(f"\n✓ Plot saved: {save_path}")


# ═══════════════════════════════════════════════════════════════
# SNR gap analysis
# ═══════════════════════════════════════════════════════════════

def analyze_gap(snr_range, ber_results):
    print("\n" + "=" * 55)
    print("SNR Gap Analysis at BER = 10⁻²")
    print("=" * 55)

    target_ber = 1e-2
    snr_at_target = {}

    for name, bers in ber_results.items():
        # Find SNR where BER crosses target
        idx = np.where(bers <= target_ber)[0]
        if len(idx) > 0:
            snr_at_target[name] = snr_range[idx[0]]
            print(f"  {name:20s}: {snr_range[idx[0]]:2d} dB")
        else:
            print(f"  {name:20s}: > {snr_range[-1]} dB (never reached)")

    if "Perfect CSI" in snr_at_target and "LS Linear" in snr_at_target:
        gap_lin    = snr_at_target["LS Linear"]    - snr_at_target["Perfect CSI"]
        print(f"\n  SNR gap (LS Linear  vs Perfect CSI): {gap_lin:+.0f} dB")
    if "Perfect CSI" in snr_at_target and "LS Spline" in snr_at_target:
        gap_spline = snr_at_target["LS Spline"]   - snr_at_target["Perfect CSI"]
        print(f"  SNR gap (LS Spline  vs Perfect CSI): {gap_spline:+.0f} dB")

    print("\n  Your DNN/CNN target: close this gap!")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("DAY 3 — BER Benchmark: Classical Estimators")
    print("=" * 55)
    print(f"\nSettings: {len(SNR_EVAL_RANGE)} SNR points, {N_TRIALS} trials each")
    print("(Change N_TRIALS in params.py to speed up during development)\n")

    ber_results = run_ber_all(snr_range=SNR_EVAL_RANGE, n_trials=N_TRIALS)
    plot_ber(SNR_EVAL_RANGE, ber_results)
    analyze_gap(SNR_EVAL_RANGE, ber_results)

    # Save results for later comparison in Day 6/7
    np.save("classical_ber_results.npy", ber_results)
    print("\n✓ Saved: classical_ber_results.npy")

    print("\n=== Day 3 Complete ===")
    print("What you have now:")
    print("  • classical_ber_results.npy  — your baseline to beat")
    print("  • day3_ber_classical.png     — Figure 1 of your project")
    print("\nTomorrow: Generate ML training dataset.")
