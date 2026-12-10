import torch
from torch import Tensor


# adapted from third_party/pMF/pmf.py:150-180 (logit_normal_dist, sample_tr). Changed: JAX -> torch; shapes [B]
# instead of [B, 1, 1, 1]; returns (r, t) in this repo's order (pMF returns (t, r)); P_mean, P_std, data_proportion
# become arguments (pMF defaults -0.4, 1.0, 0.5); dropped the optional tr_uniform branch (10% uniform pairs), off by
# default in pMF. Same time convention as pMF: image at 0, noise/latent at 1.
def logit_normal(bz: int, P_mean: float, P_std: float, device=None) -> Tensor:
    """bz draws of sigmoid(N(P_mean, P_std^2)), in (0, 1)."""
    return torch.sigmoid(torch.randn(bz, device=device) * P_std + P_mean)


def sample_rt(bz: int, P_mean: float = -0.4, P_std: float = 1.0, data_proportion: float = 0.5,
              device=None) -> tuple[Tensor, Tensor, Tensor]:
    """Per-sample times r <= t [B]; the first int(bz * data_proportion) samples have r = t (flow matching)."""
    t = logit_normal(bz, P_mean, P_std, device)
    r = logit_normal(bz, P_mean, P_std, device)
    fm_mask = torch.arange(bz, device=device) < int(bz * data_proportion)  # [B] bool
    r = torch.where(fm_mask, t, r)
    return torch.minimum(r, t), torch.maximum(r, t), fm_mask
