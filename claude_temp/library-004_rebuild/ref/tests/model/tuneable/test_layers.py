import torch

from model.tuneable.layers.attention import SelfAttention
from model.tuneable.layers.ffn_layers import Mlp, SwiGLUFFN
from model.tuneable.layers.rms_norm import RMSNorm
from model.tuneable.layers.spiral_rope import SpiralRopeTables

D, HEADS, P = 64, 1, 8  # tiny config: embed_dim 64, head_dim 64, patch 8


def test_imports_build():
    x = torch.randn(2, 5, D)
    assert Mlp(D, 2 * D)(x).shape == x.shape
    assert SwiGLUFFN(D, 2 * D)(x).shape == x.shape
    assert RMSNorm(D)(x).shape == x.shape


def make_spiral() -> SpiralRopeTables:
    """Spiral RoPE tables with periods from 2 * patch_size to 4096 px."""
    return SpiralRopeTables(D // HEADS, patch_size=P, min_period=2 * P, max_period=4096.0, max_tokens=4096 // P)


def test_attention_with_rope_keeps_shape():
    R, h, w = 4, 4, 6  # registers, token grid (32x48 input at patch 8)
    rope = make_spiral()(H=h, W=w)
    assert rope[0].shape == (h, 4, D // HEADS // 8) and rope[2].shape == (w, 4, D // HEADS // 8)
    x = torch.randn(2, R + h * w, D)
    assert SelfAttention(D, num_heads=HEADS)(x, rope=rope).shape == x.shape


def test_spiral_rope_keeps_registers_and_depends_only_on_offset():
    R, h, w = 2, 6, 5
    q = torch.randn(D).expand(1, 1, R + h * w, D).clone()  # same vector at every token
    qr, _ = SelfAttention(D, num_heads=HEADS).apply_rope(q, q.clone(), make_spiral()(H=h, W=w))
    assert torch.equal(qr[..., :R, :], q[..., :R, :])
    g = qr[0, 0, R:].view(h, w, D)  # rotated copies on the grid
    torch.testing.assert_close(g[0, 0] @ g[2, 1], g[3, 2] @ g[5, 3])  # same offset (2, 1), shifted origin
    assert not torch.allclose(g[0, 0] @ g[2, 1], g[0, 0] @ g[1, 3])  # different offset
