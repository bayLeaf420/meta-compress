import torch
import torch.nn.functional as F


def freq_tables(y, lo, hi):
    """One-hot over the alphabet, summed over positions."""
    return F.one_hot((y.clamp(lo, hi) - lo).flatten(2), hi - lo + 1).sum(2)
