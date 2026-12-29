import pytest
import torch

from model.tuneable.blocks import AttnBlock, ConvBlock
from model.tuneable.layers.ffn_layers import Mlp, SwiGLUFFN
from model.tuneable.layers.spiral_rope import SpiralRopeTables

D, HEADS, P, R, H, W = 64, 1, 8, 4, 4, 6  # tiny config: head_dim 64, 4 registers, 4x6 grid (32x48 input)


def rope_table() -> tuple[torch.Tensor, ...]:
    """Spiral RoPE tables (cos_y, sin_y, cos_x, sin_x) for the 4x6 token grid."""
    rope = SpiralRopeTables(D // HEADS, patch_size=P, min_period=2 * P, max_period=4096.0, max_tokens=4096 // P)
    return rope(H=H, W=W)


@pytest.mark.parametrize("ffn_layer", [Mlp, SwiGLUFFN])
def test_attn_block_identity_at_init(ffn_layer):
    block = AttnBlock(D, HEADS, ffn_ratio=2.0, ffn_layer=ffn_layer)
    x = torch.randn(2, R + H * W, D)
    y = block(x, torch.zeros(2, 6 * D), rope=rope_table())  # S(c) is zero at init
    assert y.shape == x.shape
    assert torch.equal(y, x)


def test_attn_block_changes_x_when_gates_open():
    block = AttnBlock(D, HEADS, ffn_ratio=2.0)
    x = torch.randn(2, R + H * W, D)
    y = block(x, torch.randn(2, 6 * D), rope=rope_table())
    assert y.shape == x.shape
    assert not torch.allclose(y, x)


@pytest.mark.parametrize("ffn_layer", [Mlp, SwiGLUFFN])
@pytest.mark.parametrize("kernel", [3, 7])
def test_conv_block_identity_at_init(ffn_layer, kernel):
    block = ConvBlock(D, kernel_size=kernel, ffn_ratio=2.0, ffn_layer=ffn_layer)
    x = torch.randn(2, D, H, W)
    y = block(x, torch.zeros(2, 6 * D))
    assert y.shape == x.shape
    assert torch.equal(y, x)


def test_conv_block_modulation_is_per_sample():
    block = ConvBlock(D, kernel_size=3, ffn_ratio=2.0)
    x, shared = torch.randn(2, D, 2, 3), torch.randn(2, 6 * D)  # h == B, where a wrong broadcast would go unnoticed
    y = block(x, shared)
    assert not torch.allclose(y, x)
    torch.testing.assert_close(y[:1], block(x[:1], shared[:1]))  # sample 0 alone gives the same result
