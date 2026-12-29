import torch
from torch import Tensor


# adapted from third_party/pMF/pmf.py:150-180 (logit_normal_dist, sample_tr). Changed: JAX -> torch; shapes [B]
# instead of [B, 1, 1, 1]; returns (r, t) in this repo's order (pMF returns (t, r)); P_mean, P_std, data_proportion
# become arguments (pMF defaults -0.4, 1.0, 0.5); pMF's optional tr_uniform branch (10% of pairs drawn U(0, 1)) became
# `uniform`, which draws all pairs U(0, 1). Same time convention as pMF: image at 0, noise/latent at 1.
def logit_normal(bz: int, P_mean: float, P_std: float, device=None) -> Tensor:
    """bz draws of sigmoid(N(P_mean, P_std^2)), in (0, 1)."""
    return torch.sigmoid(torch.randn(bz, device=device) * P_std + P_mean)


def sample_rt(bz: int, P_mean: float = -0.4, P_std: float = 1.0, data_proportion: float = 0.5,
              device=None, uniform: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    """Per-sample times r <= t [B], logit-normal or (uniform) U(0, 1); the first int(bz * data_proportion) have r = t."""
    if uniform:
        t, r = torch.rand(bz, device=device), torch.rand(bz, device=device)
    else:
        t = logit_normal(bz, P_mean, P_std, device)
        r = logit_normal(bz, P_mean, P_std, device)
    fm_mask = torch.arange(bz, device=device) < int(bz * data_proportion)  # [B] bool
    r = torch.where(fm_mask, t, r)
    return torch.minimum(r, t), torch.maximum(r, t), fm_mask
