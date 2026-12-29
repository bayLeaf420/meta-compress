import math

import torch
from torch import Tensor, nn

from model.tuneable.blocks import AttnBlock, ConvBlock
from model.tuneable.conditioning import BlockModulation, Conditioner, SharedModulation, modulate
from model.tuneable.embed import Patchify, Unpatchify
from model.tuneable.layers.ffn_layers import Mlp, SwiGLUFFN
from model.tuneable.layers.spiral_rope import SpiralRopeTables

# adapted from previous-code/prev-code-2/model/pmf_swin_model.py:10-16: kept only the two searched entries.
ffn_layer_dict = {"mlp": Mlp, "swiglu": SwiGLUFFN}


class Backbone(nn.Module):
    """Patchify, a per-layer mix of global-attention and ConvNeXt blocks under shared adaLN, modulated norm, Unpatchify."""

    def __init__(
        self,
        in_chans: int,
        out_chans: int,
        patch_size: int,
        embed_dim: int,
        head_dim: int,
        layer_types: list[str],
        dw_kernel: int,
        ffn_ratio: float,
        ffn_layer: str,
        n_registers: int,
        cond_inputs: tuple[str, ...],
        rope_max_period_px: float = 4096.0,
        freq_dim: int = 256,
    ):
        super().__init__()
        assert embed_dim % head_dim == 0
        assert set(layer_types) <= {"attn", "conv"}
        num_heads, ffn = embed_dim // head_dim, ffn_layer_dict[ffn_layer]
        self.patch_size = patch_size
        self.patchify = Patchify(patch_size, in_chans, embed_dim)
        use_cond_tokens = bool(layer_types) and layer_types[0] == "attn"
        self.conditioner = Conditioner(embed_dim, cond_inputs, freq_dim, tokens=use_cond_tokens)
        self.shared_modulation = SharedModulation(embed_dim)
        # Tables cover images up to rope_max_period_px on a side.
        self.rope = SpiralRopeTables(
            head_dim,
            patch_size=patch_size,
            min_period=2 * patch_size,
            max_period=rope_max_period_px,
            max_tokens=math.ceil(rope_max_period_px / patch_size),
        )
        # registers only reach a block if the first block is attention; otherwise they would be unused parameters
        n_reg = n_registers if layer_types and layer_types[0] == "attn" else 0
        self.registers = nn.Parameter(torch.empty(1, n_reg, embed_dim))
        nn.init.trunc_normal_(self.registers, std=0.02)
        self.blocks = nn.ModuleList(
            AttnBlock(embed_dim, num_heads, ffn_ratio=ffn_ratio, ffn_layer=ffn)
            if kind == "attn"
            else ConvBlock(embed_dim, kernel_size=dw_kernel, ffn_ratio=ffn_ratio, ffn_layer=ffn)
            for kind in layer_types
        )
        self.norm_final = nn.LayerNorm(embed_dim, eps=1e-6, elementwise_affine=False)
        self.final_modulation = BlockModulation(embed_dim, n_chunks=2)  # s_f, E_f on shift1, scale1
        self.unpatchify = Unpatchify(patch_size, out_chans, embed_dim)

    def forward(self, x: Tensor, r: Tensor, t: Tensor, lam: Tensor | None = None, mode: Tensor | None = None) -> Tensor:
        """x [B, in_chans, H, W] with H, W divisible by patch_size -> raw output [B, out_chans, H, W]."""
        B, _, H, W = x.shape
        assert H % self.patch_size == 0 and W % self.patch_size == 0
        h, w = H // self.patch_size, W // self.patch_size
        c, cond_tokens = self.conditioner.forward_with_tokens(r, t, lam, mode)
        shared = self.shared_modulation(c)  # [B] inputs -> c [B, D] -> S(c) [B, 6D]
        rope = self.rope(H=h, W=w)  # (cos_y, sin_y) [h, K, M], (cos_x, sin_x) [w, K, M]

        x = self.patchify(x).flatten(1, 2)  # [B, in_chans, H, W] -> [B, h, w, D] -> [B, hw, D]
        prefix = [self.registers.expand(B, -1, -1)]
        if cond_tokens is not None:
            prefix.append(cond_tokens)
        x = torch.cat([*prefix, x], dim=1)  # [B, hw, D] -> [B, R + 12 + hw, D] for attn-first models
        for block in self.blocks:
            if isinstance(block, AttnBlock):
                if x.dim() == 4:
                    x = x.flatten(2).transpose(1, 2)  # grid [B, D, h, w] -> tokens [B, hw, D]
                x = block(x, shared, rope=rope)
            else:
                if x.dim() == 3:
                    x = x[:, -h * w :].transpose(1, 2).reshape(B, -1, h, w)  # [B, R + hw, D] -> [B, D, h, w], drops registers
                x = block(x, shared)

        if x.dim() == 4:
            x = x.flatten(2).transpose(1, 2)  # [B, D, h, w] -> [B, hw, D]
        x = x[:, -h * w :]  # [B, R + hw, D] -> [B, hw, D], drops registers if still present
        shift, scale = self.final_modulation(shared)  # [B, 6D] -> 2 x [B, D]
        x = modulate(self.norm_final(x), shift, scale)
        return self.unpatchify(x.reshape(B, h, w, -1))  # [B, hw, D] -> [B, h, w, D] -> [B, out_chans, H, W]


def layer_types_from_genes(genes: list[str], depth: int) -> list[str]:
    """Block types of the first depth layers of a NAS genome (one "attn"/"conv" gene per layer)."""
    return genes[:depth]


def count_params(module: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


if __name__ == "__main__":
    toymodel = Backbone(3, 4, 8, 32, 16, ["attn", "attn", "conv"], 3, 2.0, "mlp", 2, ("lam", "mode"))
    myimg = torch.randn(2, 3, 256, 256)
    latent = toymodel(
        myimg, torch.full((2,), 0.1), torch.full((2,), 0.9), lam=torch.full((2,), 100.0), mode=torch.zeros(2, dtype=torch.long)
    )
