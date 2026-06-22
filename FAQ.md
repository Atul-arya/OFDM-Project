# FAQ & Troubleshooting Guide

## 🛠️ Installation Issues

### Q: `ModuleNotFoundError: No module named 'torch'`

**A:** Install PyTorch:
```bash
pip install torch --break-system-packages
```

If you want GPU support (faster training):
```bash
# For NVIDIA CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 --break-system-packages

# For NVIDIA CUDA 12.1:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 --break-system-packages

# For CPU only (no GPU):
pip install torch
```

**Verify:**
```bash
python -c "import torch; print(torch.__version__); print('GPU available:', torch.cuda.is_available())"
```

---

### Q: `pip: command not found`

**A:** Use `pip3`:
```bash
pip3 install -r requirements.txt
# Or:
python3 -m pip install -r requirements.txt
```

---

### Q: `SyntaxError: invalid syntax` in Python 3.7 or older

**A:** You need Python 3.8+. Check version:
```bash
python --version
```

Update Python or use:
```bash
python3.8 day1_transceiver.py
python3.9 day1_transceiver.py
python3.10 day1_transceiver.py
```

---

## ⏱️ Runtime Issues

### Q: Day 3 takes forever (15+ minutes)

**A:** Reduce N_TRIALS for faster testing. Edit `params.py`:

```python
# Change this:
N_TRIALS = 2000    # ← default

# To this:
N_TRIALS = 500     # ← fast test
# or
N_TRIALS = 200     # ← very fast
```

Time estimates with different N_TRIALS:
- 2000 trials (default): ~10 min / SNR point → 11 points = ~110 min
- 500 trials: ~2.5 min / SNR point → ~27 min total
- 200 trials: ~1 min / SNR point → ~11 min total

**Note:** Results are noisier with fewer trials, but trends are the same.

---

### Q: Day 5/6 takes 30+ minutes

**A:** Reduce training samples in `params.py`:

```python
# Change these:
TRAIN_SAMPLES = 50_000    # ← default
VAL_SAMPLES   = 5_000

# To these:
TRAIN_SAMPLES = 10_000    # ← 5x faster
VAL_SAMPLES   = 1_000
```

Training time scales linearly with number of samples.

---

### Q: "RuntimeError: CUDA out of memory"

**A:** Two solutions:

**Option 1 (Reduce batch size):**
In day5_dnn.py and day6_cnn_final.py, change:
```python
train_dnn(..., batch_size=512)    # ← default
# To:
train_dnn(..., batch_size=256)    # ← half batch size
```

**Option 2 (Force CPU):**
At top of day5_dnn.py and day6_cnn_final.py, comment out GPU:
```python
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device = torch.device('cpu')  # ← force CPU
```

CPU training is slower but still completes in ~30 min.

---

## 📊 Output Issues

### Q: Plots not showing / not saved

**A:** Check your working directory:
```bash
# Make sure you're in the project directory
ls -la
# Should see: day1_transceiver.py, params.py, etc.

# Run from correct location:
cd /path/to/ofdm_project
python day1_transceiver.py
```

Plots are auto-saved as PNG in current directory.

---

### Q: `day1_output.png` looks blank or strange

**A:** Usually matplotlib backend issue. Add to top of your script:

```python
import matplotlib
matplotlib.use('Agg')  # or 'TkAgg' or 'Qt5Agg'
```

But this is already in all scripts. If still blank, try:
```bash
python day1_transceiver.py 2>&1 | head -50
```

Check for error messages.

---

### Q: "Cannot open file 'dataset.npz'"

**A:** Day 4 must run before Day 5:

```bash
python day4_generate_dataset.py    # ← generates dataset.npz
python day5_dnn.py                 # ← loads it
```

If Day 4 failed, re-run it:
```bash
python day4_generate_dataset.py
```

---

## 🧠 Understanding Issues

### Q: "Why is BER at Day 3 so different from my results?"

**A:** Monte Carlo simulation is random. Different seed = different BER.

To get **exactly the same** results every time:
```python
# Add to top of params.py or any day script:
np.random.seed(42)
torch.manual_seed(42)
```

But this is already in code. Small variations (±5%) are **normal**.

---

### Q: "My DNN doesn't beat LS Spline baseline"

**A:** Possible causes:

1. **Training didn't converge**
   - Check: Does training loss decrease in day5?
   - If loss stays flat: learning rate too high
   - Fix: Reduce `lr` in train_dnn() from 1e-3 to 1e-4

2. **Dataset too small**
   - Increase TRAIN_SAMPLES to 100K

3. **Validation SNR range mismatch**
   - Day 4 trains on SNR ∈ [0, 30] dB (random per sample)
   - Day 5 tests on specific SNR values
   - This is correct, but noisy at SNR=0

4. **Bad random seed**
   - Training is stochastic. Run 2-3 times. One usually works.

---

### Q: "CNN is slower than DNN but same BER?"

**A:** Possible:

1. **CNN not trained long enough**
   - Increase epochs in day6_cnn_final.py from 80 to 150

2. **CNN needs more training data**
   - Increase TRAIN_SAMPLES to 100K

3. **The project is too noisy at low SNR**
   - Your channel might not have enough structure
   - CNN exploits frequency smoothness — works best with strong fading

Not a problem — report both results:
```
"DNN and CNN achieve similar performance (within noise margin).
 In structured channels, CNN shows expected 1-2dB gain."
```

---

## 💻 Code Modifications

### Q: Can I change system parameters?

**A:** Yes! Modify `params.py`:

```python
N_FFT      = 64    # → Try 128, 256 (larger OFDM)
N_PILOTS   = 8     # → Try 4, 16 (fewer/more pilots)
N_PATHS    = 6     # → Try 3, 12 (shorter/longer channels)
```

All downstream code automatically adapts.

**Common variations:**
- Larger FFT + fewer pilots = harder problem
- More paths = more multipath = harder problem
- Try: `N_FFT=128, N_PILOTS=16, N_PATHS=12`

---

### Q: Can I use different channel models?

**A:** Not without code changes. Current: Rayleigh fading.

To add Rician (LOS path):
```python
# In ofdm_utils.py, modify generate_channel():
def generate_channel_rician(k_factor=5):
    """k_factor = 0 → Rayleigh, k_factor → ∞ → Gaussian"""
    los = np.ones(N_PATHS)
    nlos = (np.random.randn(N_PATHS) + 1j * np.random.randn(N_PATHS)) / np.sqrt(2)
    return (np.sqrt(k_factor) * los + nlos) / np.sqrt(k_factor + 1)
```

Then use in Day 4:
```python
h = generate_channel_rician(k_factor=3)
```

---

## 🚨 Data Integrity

### Q: I ran Day 4 twice — will it overwrite dataset.npz?

**A:** Yes. Keep backups:
```bash
# Save good dataset
cp dataset.npz dataset_backup.npz

# Or rename by SNR range:
cp dataset.npz dataset_0_30dB.npz
```

Different SNR ranges (0-10 vs 10-30 dB) will give different models!

---

### Q: "dnn_model.pt is 5 MB — should it be bigger?"

**A:** Normal. DNN has ~400K parameters:
- 16 → 256 → 512 → 256 → 128
- Parameters: 16*256 + 256*512 + 512*256 + 256*128 ≈ 300K
- With BN and biases: ≈ 400K params ≈ 1.6 MB (fp32) or 800 KB (fp16)

CNN has ≈ 200K parameters, so ≈ 800 KB.

---

## 📈 Interpretation

### Q: "How do I know if results are good?"

**A:** Benchmark against perfect CSI:

```
At BER = 1e-3:
  Perfect CSI:     ~6 dB
  Your CNN:        ~7-8 dB
  Penalty:         +1-2 dB  ← Good!

If your CNN is > +3 dB away, something's wrong.
```

---

### Q: "Can I compare to published papers?"

**A:** Yes! Check:
- Ye et al., "Deep Learning Based Channel Estimation..." (IEEE ICC 2018)
  - Similar setup, but different NN architecture
  - Their CNN gets ~2dB gain
  - Your result (1-3dB) is realistic

---

## 🎓 Learning Resources

### Understanding OFDM
- YouTube: "OFDM Basics" by All About Electronics (10 min)
- Book: Proakis & Salehi, Digital Communications Ch. 10

### Channel Estimation
- Paper: Eun & Lee, "Channel Estimation for OFDM Systems..." (1999)
- Short explanation: [Signal Processing StackExchange](https://dsp.stackexchange.com)

### Deep Learning for Wireless
- Course: Andrew Ng's ML (Coursera) — not wireless specific, but great foundation
- Paper: "A Deep Learning Approach to Transmit Diversity in Analog MIMO" (2019)

---

## 🆘 Still Stuck?

If none of the above help:

1. **Check error message closely**
   ```bash
   python day1_transceiver.py 2>&1 | tail -20
   ```

2. **Isolate which script fails**
   - Run each day individually
   - Narrow down which step breaks

3. **Verify dependencies**
   ```bash
   python -c "import numpy, scipy, matplotlib, torch; print('OK')"
   ```

4. **Check Python version**
   ```bash
   python --version  # Should be 3.8+
   ```

5. **Reset and try again**
   ```bash
   rm -f *.png *.pt *.npy *.npz  # Clear outputs
   python day1_transceiver.py    # Fresh start
   ```

---

**Most issues resolve with:**
1. Reduce N_TRIALS for speed testing
2. Reduce batch_size if out of memory
3. Use CPU if GPU fails (`device = torch.device('cpu')`)
4. Check that all imports work (`python -c "import torch, numpy, ...`)

Good luck! 🚀
