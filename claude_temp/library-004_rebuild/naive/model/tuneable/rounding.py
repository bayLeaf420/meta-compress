import math

import torch
from torch import Tensor, Value


def softround(x: Tensor, T: float) -> Tensor:
    """Apply the soft round function with temperature t on a tensor x.

    Args:
        x (Tensor): Input tensor of any size
        t (float): Soft round temperature

    Returns:
        Tensor: Soft-rounded tensor
    """
    delta = x - torch.floor(x) - 0.5
    return torch.floor(x) + 0.5 * torch.tanh(delta / T) / torch.tanh(torch.tensor(1 / (2 * T))) + 0.5


def softround_overfit_penalty(x: Tensor, T: float):
    """
    Implement a smoother approx of d/dx(softround(x)) as a part of the loss.
    This should penalise model overfitting against the softround function itself.
    """
    # raise NotImplementedError("To be imlemented")
    delta_factor = torch.cos(math.pi * x) / (T * math.pi)
    t_factor = torch.tensor(1.0 / (2.0 * T))
    return (t_factor * torch.cosh(-delta_factor).reciprocal().square() / torch.tanh(t_factor)).flatten(1).mean(1)


def quantize_latent(y: Tensor, rounding_mode: str, T: float) -> Tensor:
    if rounding_mode == "soft":
        return softround(y, T)
    elif rounding_mode == "hard":
        return y + (torch.round(y) - y).detach()
    else:
        raise ValueError(f"Invalid input: '{rounding_mode}'. Expected 'soft' or 'hard'.")
