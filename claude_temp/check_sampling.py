"""Smoke check of sample_rt: order r <= t, range (0, 1), r = t exactly on the flow-matching share, logit mean."""
import torch

from model.tuneable.sampling import sample_rt

torch.manual_seed(0)
r, t, fm = sample_rt(100_000, data_proportion=0.75)
print("r <= t", bool((r <= t).all()))
print("in (0, 1)", bool(((r > 0) & (t < 1)).all()))
print("fm share", fm.float().mean().item())  # expect 0.75
print("r == t exactly on fm", bool((r[fm] == t[fm]).all()), "and never off fm", bool((r[~fm] < t[~fm]).all()))
print("logit(t) mean on fm", torch.logit(t[fm]).mean().item())  # expect about -0.4
