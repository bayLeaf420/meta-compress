from collections.abc import Callable

from torch import Tensor, nn

from model.tuneable.conditioning import BlockModulation, modulate
from model.tuneable.layers.attention import SelfAttention
from model.tuneable.layers.ffn_layers import Mlp


# adapted from previous-code/prev-code-2/layers/block.py:27-145 (SelfAttentionBlock, from DINOv3).
# Changed: dropped the drop_path / sample-drop branch and LayerScale (init_values); norm_layer replaced by LayerNorm
# without learned affine (the affine comes from the modulation); added per-block adaLN modulation over all six chunks
# of the shared S(c) and gated residuals (DiT adaLN-Zero), so the block is the identity at init.
class AttnBlock(nn.Module):
    """Global self-attention + FFN block with RoPE, modulated by the shared S(c)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        act_layer: Callable[..., nn.Module] = nn.SiLU,
        attn_class: Callable[..., nn.Module] = SelfAttention,
        ffn_layer: Callable[..., nn.Module] = Mlp,
        mask_k_bias: bool = False,
        device=None,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False, device=device)
        self.attn = attn_class(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            mask_k_bias=mask_k_bias,
            device=device,
        )

        self.norm2 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False, device=device)
        mlp_hidden_dim = int(dim * ffn_ratio)
        self.mlp = ffn_layer(
            in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop, bias=ffn_bias, device=device
        )
        self.modulation = BlockModulation(dim, n_chunks=6)  # s_i, E_i in R^{6D}

    def forward(self, x: Tensor, shared: Tensor, rope: tuple[Tensor, Tensor] | None = None) -> Tensor:
        """x [B, R + N, D] (registers first), shared S(c) [B, 6D], rope (sin, cos) [N, head_dim] for image tokens."""
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(shared)  # [B, 6D] -> 6 x [B, D]
        h = self.attn(modulate(self.norm1(x), shift1, scale1), rope=rope)  # [B, R + N, D] -> [B, R + N, D]
        x = x + gate1.unsqueeze(1) * h  # gate [B, D] -> [B, 1, D], broadcast over tokens
        h = self.mlp(modulate(self.norm2(x), shift2, scale2))  # [B, R + N, D] -> [B, R + N, D]
        x = x + gate2.unsqueeze(1) * h
        return x


# adapted from timm/models/convnext.py:123-219 (ConvNeXtBlock, timm 1.0.31), channels-last path (2).
# Changed: kept only the stride-1, same-width path (dropped out_chs/stride/dilation/shortcut, conv_mlp, use_grn,
# drop_path); create_conv2d -> nn.Conv2d(groups=dim, padding=k//2); LayerNorm without learned affine; timm Mlp -> the
# same ffn_layer class as AttnBlock; layer-scale gamma replaced by adaLN modulation from the FFN slice of S(c)
# (shift2, scale2, gate2), gate on the residual, so the block is the identity at init. Tokens are flattened to
# [B, hw, D] instead of permuted to [B, h, w, D], because modulate broadcasts over dim 1.
class ConvBlock(nn.Module):
    """ConvNeXt block (depthwise conv + FFN) on the token grid, modulated by the FFN slice of the shared S(c)."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        ffn_ratio: float = 4.0,
        conv_bias: bool = True,
        act_layer: Callable[..., nn.Module] = nn.SiLU,
        ffn_layer: Callable[..., nn.Module] = Mlp,
        device=None,
    ) -> None:
        super().__init__()
        self.conv_dw = nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim, bias=conv_bias, device=device)
        self.norm = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False, device=device)
        self.mlp = ffn_layer(in_features=dim, hidden_features=int(ffn_ratio * dim), act_layer=act_layer, device=device)
        self.modulation = BlockModulation(dim, n_chunks=3, first_chunk=3)  # s_i, E_i in R^{3D}

    def forward(self, x: Tensor, shared: Tensor) -> Tensor:
        """x [B, D, h, w] token grid, shared S(c) [B, 6D]."""
        shift, scale, gate = self.modulation(shared)  # [B, 6D] -> 3 x [B, D]
        B, D, h, w = x.shape
        shortcut = x
        x = self.conv_dw(x)  # [B, D, h, w] -> [B, D, h, w] depthwise kxk
        x = x.flatten(2).transpose(1, 2)  # [B, D, h, w] -> [B, hw, D]
        x = self.mlp(modulate(self.norm(x), shift, scale))  # [B, hw, D] -> [B, hw, D]
        x = gate.unsqueeze(1) * x  # gate [B, D] -> [B, 1, D], broadcast over tokens
        x = x.transpose(1, 2).reshape(B, D, h, w)  # [B, hw, D] -> [B, D, h, w]
        return shortcut + x
