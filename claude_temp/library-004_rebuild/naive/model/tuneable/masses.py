import torch
from torch import Tensor
from torch.nn import functional as F

from model.tuneable.prior import LatentPrior
from model.tuneable.rounding import quantize_latent, softround_overfit_penalty


def codelength_bits(
    z: torch.Tensor,  # [B, C, H, W], float soft-rounded latent in [0, 255] (keeps its graph)
    logits: torch.Tensor,  # [K, p * p * C]
    mean: torch.Tensor,  # [K, p * p * C]
    scale: torch.Tensor,  # [K, p * p * C]
    patch_size: int,
) -> torch.Tensor:
    """
    Function to calculate probability mass of quantized latent z, Given a weighted sum of 'K' logistics, with a unique distribution per dimension of each p by p patch of image.
    """
    B, C, H, W = z.shape
    K, D = logits.shape
    p = patch_size

    assert H % p == 0 and W % p == 0
    assert D == p * p * C

    # [B, C, H, W] -> [B, 1, C, H // p, p, W // p, p] (to broadcast with mean, logits, scale)
    z = z.view(B, C, H // p, p, W // p, p).unsqueeze(1)

    # z = z.permute(0, 1, 2, 4, 3, 5, 6).reshape(B, (H * W) // p ** 2, C * p ** 2) # finally [B, HW/p^2, Cp^2]
    # z = z.unsqueeze(1) # [B, L, D] -> [B, 1, L, D]

    z = z.to(torch.float32)  # differentiable cast; a no-op for a float32 z

    # logits, mean, scale = logits[None, :, None, :], mean[None, :, None, :], scale[None, :, None, :] # [K, D] -> [1, K, 1, D]

    # [K, p * p * C] -> [1, K, C, 1, p, 1, p] (to broadcast with z)
    logits = logits.view(K, C, p, p)[None, :, :, None, :, None, :]
    mean = mean.view(K, C, p, p)[None, :, :, None, :, None, :]
    scale = F.softplus(scale.view(K, C, p, p)[None, :, :, None, :, None, :])

    low = (z - 0.5 - mean) / scale
    high = (z + 0.5 - mean) / scale

    mid = F.logsigmoid(high) + F.logsigmoid(-low) + torch.log(-torch.expm1(-1.0 / scale))

    lnP_k = torch.where(z <= 0, F.logsigmoid(high), torch.where(z >= 255, F.logsigmoid(-low), mid))
    lnW = F.log_softmax(logits, dim=1)
    lnP = torch.logsumexp(lnW + lnP_k, dim=1)  # [B, K, L, D] -> [B, L, D]
    bits = -lnP / torch.log(torch.tensor(2.0, dtype=torch.float32))

    return bits.flatten(start_dim=1).sum(1)  # [B, L, D] -> [B,]


def mass_codelength(y: Tensor, prior: LatentPrior, patch_size: int, rounding_mode: str, T: float) -> Tensor:
    rounded_y = quantize_latent(y, rounding_mode, T)
    return codelength_bits(rounded_y, prior.logits, prior.mean, prior.scale, patch_size)


def rounding_regularizer(y: Tensor, rounding_mode: str, T: float) -> Tensor:
    if rounding_mode == "soft":
        return softround_overfit_penalty(y, T)
    elif rounding_mode == "hard":
        return torch.zeros((y.shape[0],), dtype=y.dtype, device=y.device)
    else:
        raise ValueError(f"Invalid input: '{rounding_mode}'. Expected 'soft' or 'hard'.")
