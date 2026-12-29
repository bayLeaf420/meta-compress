# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the DINOv3 License found in third_party/dinov3/LICENSE.md
#
# Adapted from https://github.com/facebookresearch/dinov3,
# dinov3/layers/attention.py, commit 11c5863838518425a70b32aa11546a9583ae28e2
#
# Modifications: Removed the multi-crop training related functions.
#
# adapted from previous-code/prev-code-2/layers/attention.py: replaced the axial rope_rotate_half/rope_apply with
# spiral_rope_apply, and apply_rope now takes the four spiral tables (cos_y, sin_y, cos_x, sin_x).

# type: ignore
import math
from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from contextlib import contextmanager


try:
    from jvp_flash_attention import JVPAttn
except ImportError:
    JVPAttn=None


_JVP_FLASH = False
    
@contextmanager
def use_jvp_flash_attention():
    """Route JVP attentoin throuhg JVP flash attention for this block"""
    global _JVP_FLASH
    old = _JVP_FLASH
    _JVP_FLASH = True
    try:
        yield
    finally:
        _JVP_FLASH = False


# RoPE-related functions:
# adapted from the user's FactorizedSpiralRoME reference: tables arrive as arguments (sliced to the grid) instead
# of fixed-size buffers, and the rotation is by +theta (the reference rotates by -theta; either is relative).
def spiral_rope_apply(x: Tensor, cos_y: Tensor, sin_y: Tensor, cos_x: Tensor, sin_x: Tensor) -> Tensor:
    """Rotate adjacent channel pairs by theta = theta_y + theta_x, built from 1-D row and column tables."""
    B, Nh, L, D = x.shape
    H, K, M = cos_y.shape
    W = cos_x.shape[0]
    a, b = x.reshape(B, Nh, H, W, K, M, 2).unbind(-1)  # [B, Nh, H*W, D] -> 2 * [B, Nh, H, W, K, M]
    cy, sy = cos_y.view(1, 1, H, 1, K, M), sin_y.view(1, 1, H, 1, K, M)
    cx, sx = cos_x.view(1, 1, 1, W, K, M), sin_x.view(1, 1, 1, W, K, M)
    C = cy * cx - sy * sx  # cos(theta_y + theta_x), broadcast to [1, 1, H, W, K, M]
    S = sy * cx + cy * sx  # sin(theta_y + theta_x)
    out = torch.stack((a * C - b * S, a * S + b * C), dim=-1)  # [B, Nh, H, W, K, M, 2]
    return out.reshape(B, Nh, L, D)


class LinearKMaskedBias(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        o = self.out_features
        assert o % 3 == 0
        if self.bias is not None:
            self.register_buffer(
                "bias_mask", torch.full_like(self.bias, fill_value=math.nan)
            )

    def forward(self, input: Tensor) -> Tensor:
        masked_bias = (
            self.bias * self.bias_mask.to(self.bias.dtype)
            if self.bias is not None
            else None
        )
        return F.linear(input, self.weight, masked_bias)


class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        mask_k_bias: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        linear_class = LinearKMaskedBias if mask_k_bias else nn.Linear
        self.qkv = linear_class(dim, dim * 3, bias=qkv_bias, device=device)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias, device=device)
        self.proj_drop = nn.Dropout(proj_drop)

    def apply_rope(
        self, q: Tensor, k: Tensor, rope: Tuple[Tensor, Tensor, Tensor, Tensor]
    ) -> Tuple[Tensor, Tensor]:
        # All operations will use the dtype of rope, the output is cast back to the dtype of q and k
        q_dtype = q.dtype
        k_dtype = k.dtype
        cos_y, sin_y, cos_x, sin_x = rope
        rope_dtype = cos_y.dtype
        q = q.to(dtype=rope_dtype)
        k = k.to(dtype=rope_dtype)
        N = q.shape[-2]
        prefix = N - cos_y.shape[0] * cos_x.shape[0]
        assert prefix >= 0
        q_prefix = q[:, :, :prefix, :]
        q = spiral_rope_apply(q[:, :, prefix:, :], *rope)  # [B, head, hw, D//head]
        q = torch.cat((q_prefix, q), dim=-2)  # [B, head, N, D//head]
        k_prefix = k[:, :, :prefix, :]
        k = spiral_rope_apply(k[:, :, prefix:, :], *rope)  # [B, head, hw, D//head]
        k = torch.cat((k_prefix, k), dim=-2)  # [B, head, N, D//head]
        q = q.to(dtype=q_dtype)
        k = k.to(dtype=k_dtype)
        return q, k

    def forward(self, x: Tensor, attn_bias=None, rope: Tensor = None, attn_mask=None) -> Tensor:
        qkv = self.qkv(x)
        attn_v = self.compute_attention(qkv=qkv, attn_bias=attn_bias, rope=rope, attn_mask=attn_mask)
        x = self.proj(attn_v)
        x = self.proj_drop(x)
        return x

    # def forward_list(self, x_list, attn_bias=None, rope_list=None) -> List[Tensor]:
    #     assert len(x_list) == len(rope_list)  # should be enforced by the Block
    #     x_flat, shapes, num_tokens = cat_keep_shapes(x_list)
    #     qkv_flat = self.qkv(x_flat)
    #     qkv_list = uncat_with_shapes(qkv_flat, shapes, num_tokens)
    #     att_out = []
    #     for _, (qkv, _, rope) in enumerate(zip(qkv_list, shapes, rope_list)):
    #         att_out.append(self.compute_attention(qkv, attn_bias=attn_bias, rope=rope))
    #     x_flat, shapes, num_tokens = cat_keep_shapes(att_out)
    #     x_flat = self.proj(x_flat)
    #     return uncat_with_shapes(x_flat, shapes, num_tokens)

    def compute_attention(
        self, qkv: Tensor, attn_bias=None, rope=None, attn_mask=None,
    ) -> Tensor:
        assert attn_bias is None
        B, N, _ = qkv.shape
        C = self.qkv.in_features

        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [t.transpose(1, 2) for t in [q, k, v]]
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        # no fp32 cast: in case S the jvp runs under no_grad (losses.py), so the math kernel's softmax backward never sees
        # an fp32 tangent grad, and the primal pass keeps the autocast dtype so flash can be chosen
        if _JVP_FLASH and JVPAttn is not None:
            x = JVPAttn.fwd_dual(q, k, v, attn_mask=attn_mask) # [B, head, N, D/head]
        else:
            x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)  # [B, head, N, D//head]
        x = x.transpose(1, 2) # [B, head, N, D/head] -> [B, N, head, D/head]
        return x.reshape([B, N, C]) # [B, N, D]
