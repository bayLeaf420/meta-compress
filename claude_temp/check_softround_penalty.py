"""Compare softround_overfit_penalty with the true derivative of softround (autograd), at a few x and T."""
import torch
from model.tuneable.rounding import softround, softround_overfit_penalty

x = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64, requires_grad=True)
for T in (0.05, 0.3, 1.0):
    (d,) = torch.autograd.grad(softround(x, T).sum(), x)
    p = softround_overfit_penalty(x.detach(), T)
    print(f"T={T}: x={x.detach().tolist()}\n  true ds/dx = {[round(v, 4) for v in d.tolist()]}\n  penalty    = {[round(v, 4) for v in p.tolist()]}")
