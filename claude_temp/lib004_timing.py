"""Time candidate solutions for library-004 at the planned max size."""
import time
import torch

B, C, H, W, lo, hi = 256, 256, 2, 2, -32, 31
K = hi - lo + 1
x = torch.randint(-300, 300, (B, C, H, W))


def scatter(x):
    idx = (x.clamp(lo, hi) - lo).flatten(2)  # [B, C, HW]
    return torch.zeros(B, C, K, dtype=torch.int64).scatter_add_(2, idx, torch.ones_like(idx))


def bincount_offset(x):
    idx = (x.clamp(lo, hi) - lo).flatten(2) + torch.arange(B * C).view(B, C, 1) * K
    return torch.bincount(idx.flatten(), minlength=B * C * K).view(B, C, K)


def loop(x):
    out = torch.zeros(B, C, K, dtype=torch.int64)
    for b in range(B):
        for c in range(C):
            out[b, c] = torch.bincount(x[b, c].clamp(lo, hi).flatten() - lo, minlength=K)
    return out


for f in [scatter, bincount_offset, loop]:
    t = time.perf_counter(); r = f(x); print(f.__name__, round(time.perf_counter() - t, 3), "s", r.sum().item())
