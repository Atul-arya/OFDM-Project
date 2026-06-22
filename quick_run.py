"""
QUICK RUN — Execute Full Pipeline (Days 1-6 in Sequence)
========================================================
Run this once to complete the entire project.

time python quick_run.py
→ Expected runtime: ~1.5 - 2 hours depending on machine

All outputs (plots, models, datasets) saved automatically.
"""

import subprocess
import sys
import os
import time

# ═══════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════

DAYS = [
    ("Day 1", "day1_transceiver.py",     "OFDM Transceiver Verification"),
    ("Day 2", "day2_ls_estimator.py",    "Classical LS Estimator"),
    ("Day 3", "day3_ber_classical.py",   "Classical BER Benchmark"),
    ("Day 4", "day4_generate_dataset.py", "ML Dataset Generation"),
    ("Day 5", "day5_dnn.py",              "DNN Channel Estimator"),
    ("Day 6", "day6_cnn_final.py",        "CNN + Final Comparison"),
]

# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def run_pipeline():
    print("\n" + "=" * 70)
    print("  FULL PIPELINE: Days 1-6")
    print("=" * 70)
    print(f"\nEstimated runtime: 1.5 - 2 hours")
    print(f"(Reduce N_TRIALS in params.py to speed up)\n")

    total_time = time.time()
    results = {}

    for day_num, (day_name, script, description) in enumerate(DAYS, 1):
        print(f"\n{'='*70}")
        print(f"[{day_num}/6] {day_name}: {description}")
        print(f"{'='*70}")

        t0 = time.time()

        try:
            result = subprocess.run(
                [sys.executable, script],
                capture_output=False,
                text=True,
                timeout=3600   # 1 hour timeout per day
            )

            elapsed = time.time() - t0
            if result.returncode == 0:
                print(f"\n✅ {day_name} PASSED  ({elapsed:.1f}s)")
                results[day_name] = "PASS"
            else:
                print(f"\n❌ {day_name} FAILED  (returncode: {result.returncode})")
                results[day_name] = "FAIL"
                print("(Continuing to next day...)")

        except subprocess.TimeoutExpired:
            print(f"\n⏱ {day_name} TIMEOUT (>1 hour)")
            results[day_name] = "TIMEOUT"
        except Exception as e:
            print(f"\n❌ {day_name} ERROR: {e}")
            results[day_name] = "ERROR"

        print()

    # ── Summary ──
    total_elapsed = time.time() - total_time
    print("\n" + "=" * 70)
    print("  FINAL SUMMARY")
    print("=" * 70)

    for day, status in results.items():
        symbol = "✅" if status == "PASS" else "❌"
        print(f"  {symbol}  {day}: {status}")

    print(f"\nTotal time: {total_elapsed / 60:.1f} minutes")

    # ── Output files check ──
    print("\n" + "=" * 70)
    print("  OUTPUT FILES")
    print("=" * 70)

    expected_files = [
        ("day1_output.png",              "OFDM verification plots"),
        ("day2_output.png",              "LS estimation visualization"),
        ("day3_ber_classical.png",       "Classical methods baseline (FIGURE 1)"),
        ("dataset.npz",                  "ML training/validation data"),
        ("dnn_model.pt",                 "Trained DNN weights"),
        ("day5_dnn_results.png",         "DNN training curves + BER"),
        ("cnn_model.pt",                 "Trained CNN weights"),
        ("day6_final_comparison.png",    "All methods BER comparison (MAIN FIGURE)"),
        ("day6_cnn_loss.png",            "CNN training loss"),
    ]

    for fname, description in expected_files:
        exists = "✅" if os.path.exists(fname) else "❌"
        print(f"  {exists}  {fname:30s}  — {description}")

    print("\n" + "=" * 70)
    print("  NEXT STEPS")
    print("=" * 70)
    print("""
1. Review the 6 plots:
   - day6_final_comparison.png  ← Main figure for LinkedIn/Resume
   - day3_ber_classical.png     ← Shows classical baseline

2. Update GitHub README with results

3. Prepare 30-second pitch (see README.md)

4. Update LinkedIn with project details
""")

    return all(s == "PASS" for s in results.values())


if __name__ == "__main__":
    try:
        success = run_pipeline()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠ Pipeline interrupted by user")
        sys.exit(1)
