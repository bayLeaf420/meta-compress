import math

import torch
from torch import Tensor, nn
from torch.distributions import Categorical
from torch.nn import functional as F


class LatentPrior(nn.Module):
    """Module storing parameters of per-patch mixture of K logistics."""

    def __init__(self, K: int, patch_size: int, in_chans: int):
        super().__init__()
        shape_reference = (K, patch_size * patch_size * in_chans)
        self.K = K
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.logits = nn.Parameter(torch.empty(*shape_reference))
        self.mean = nn.Parameter(torch.empty(*shape_reference))
        self.scale = nn.Parameter(torch.empty(*shape_reference))
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize parameters as close to N(0, 1) but noisy to ensure gradient exists for K > 1. Doesn't matter for K=1 but noise
        still kept regardless."""

        # nn.init.zeros_(self.logits)
        # nn.init.zeros_(self.mean)
        nn.init.constant_(self.scale, math.sqrt(3.0) / math.pi)
        nn.init.uniform_(self.logits, a=-0.05 / self.K, b=0.05 / self.K)
        nn.init.uniform_(self.mean, a=-0.05 / self.K, b=0.05 / self.K)

    def sample_like(self, x: Tensor) -> Tensor:
        """Draw one latent sample with x's shape from the patch-wise logistic mixture."""
        B, C, H, W = x.shape
        p, K = self.patch_size, self.K
        assert C == self.in_chans
        assert H % p == 0 and W % p == 0

        shape = (B, K, C, H // p, p, W // p, p)
        logits = self.logits.view(1, K, C, 1, p, 1, p).expand(shape)
        mean = self.mean.view(1, K, C, 1, p, 1, p).expand(shape)
        scale = F.softplus(self.scale.view(1, K, C, 1, p, 1, p)).expand(shape)
        order = (0, 2, 3, 4, 5, 6, 1)  # [B, K, C, h, p, w, p] -> [..., K]
        logits, mean, scale = (t.permute(*order) for t in (logits, mean, scale))
        idx = Categorical(logits=logits).sample().unsqueeze(-1)  # [..., K] -> [..., 1]
        loc = mean.gather(-1, idx).squeeze(-1)
        s = scale.gather(-1, idx).squeeze(-1)
        u = torch.rand_like(loc).clamp_(1e-6, 1 - 1e-6)
        sample = loc + s * (torch.log(u) - torch.log1p(-u))  # logistic sample
        return sample.reshape(B, C, H, W)  # [B, C, h, p, w, p] already in image order
