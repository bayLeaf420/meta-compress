"""Rows for gpu_small: sigmoid warmup 1e-6 -> 9e-5 over 50 epochs, hold 9e-5 for 250, cosine 9e-5 -> 5e-6 over 200."""
import math

lo, peak, end = 1e-6, 9e-5, 5e-6
sig = lambda z: 1 / (1 + math.exp(-z))
rows = ["    # sigmoid warmup, 5-epoch blocks"]
for i in range(10):  # z in [-6, 6], normalised so the curve runs exactly lo -> peak
    z = -6 + 12 * (i * 5 + 2.5) / 50
    f = (sig(z) - sig(-6)) / (sig(6) - sig(-6))
    rows.append(f"    - [5, {lo + (peak - lo) * f:.6e}, 256]")
rows += ["    # hold", f"    - [250, {peak:.6e}, 256]", "    # cosine cooldown, 10-epoch blocks"]
for i in range(20):
    rows.append(f"    - [10, {end + (peak - end) * 0.5 * (1 + math.cos(math.pi * (i * 10 + 5) / 200)):.6e}, 256]")
print("\n".join(rows))
