import math

import torch
from torch import nn


class LatentPrior(nn.Module):
    """Module storing parameters of per-patch mixture of K logistics."""

    def __init__(self, K: int, patch_size: int, in_chans: int):
        super().__init__()
        shape_reference = (K, patch_size * patch_size * in_chans)
        self.K = K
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
