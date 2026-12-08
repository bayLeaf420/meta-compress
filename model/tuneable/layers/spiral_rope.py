# No library or reference covers this, because a manual implementation was requested; the factorisation into
# 1-D row/column tables follows the user's FactorizedSpiralRoME reference.
import math

import torch
from torch import Tensor, nn


class SpiralRopeTables(nn.Module):
    """Precomputed 1-D cos/sin tables for spiral RoPE in pixel units, sliced to the token grid at run time."""

    def __init__(self, head_dim: int, patch_size: int, min_period: float, max_period: float,
                 max_tokens: int, num_directions: int = 4):
        super().__init__()
        assert head_dim % (2 * num_directions) == 0
        K, M = num_directions, head_dim // (2 * num_directions)
        self.K, self.M, self.max_tokens = K, M, max_tokens

        f64 = torch.float64
        phi = torch.arange(K, dtype=f64) * math.pi / K  # [K] directions spread over [0, pi)
        # One geometric ladder of K*M periods; direction k takes every K-th one, so directions are staggered.
        periods = min_period * (max_period / min_period) ** (torch.arange(K * M, dtype=f64) / (K * M - 1))
        omega = (2 * math.pi / periods).view(M, K).T  # [K*M] -> [K, M] rad/px
        pos = (torch.arange(max_tokens, dtype=f64) + 0.5) * patch_size  # [N] token centres in px

        # Angle of pair (k, m) is omega_km * (x cos phi_k + y sin phi_k); split into a row part and a column part.
        ang_y = pos[:, None, None] * torch.sin(phi)[None, :, None] * omega[None]  # [N, K, M]
        ang_x = pos[:, None, None] * torch.cos(phi)[None, :, None] * omega[None]  # [N, K, M]
        # Angles are formed in fp64 and only the cos/sin results are stored, in fp32.
        for name, val in (("cos_y", ang_y.cos()), ("sin_y", ang_y.sin()),
                          ("cos_x", ang_x.cos()), ("sin_x", ang_x.sin())):
            self.register_buffer(name, val.float(), persistent=False)

    def forward(self, *, H: int, W: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return (cos_y, sin_y) of shape [H, K, M] and (cos_x, sin_x) of shape [W, K, M]."""
        assert H <= self.max_tokens and W <= self.max_tokens
        return self.cos_y[:H], self.sin_y[:H], self.cos_x[:W], self.sin_x[:W]
