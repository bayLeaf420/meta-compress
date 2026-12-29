# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the DINOv3 License found in third_party/dinov3/LICENSE.md
#
# Adapted from https://github.com/facebookresearch/dinov3,
# dinov3/layers/attention.py, commit 11c5863838518425a70b32aa11546a9583ae28e2
#
# adapted from previous-code/prev-code-2/layers/rms_norm.py: copied unchanged (it has no intra-package imports to fix)

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def reset_parameters(self) -> None:
        nn.init.constant_(self.weight, 1)

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        output = self._norm(x.float()).type_as(x)
        return output * self.weight
