import pytest
import torch

from model.tuneable.backbone import Backbone, count_params, layer_types_from_genes

LAYERS = [["attn", "attn"], ["conv", "conv"], ["attn", "conv", "attn"], ["conv", "attn"]]


def tiny(layer_types: list[str], cond_inputs: tuple[str, ...], ffn_layer: str = "mlp") -> Backbone:
    """Tiny laptop config: patch 8, embed_dim 64, head_dim 64, 4 registers."""
    return Backbone(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=layer_types,
                    dw_kernel=3, ffn_ratio=2.0, ffn_layer=ffn_layer, n_registers=4, cond_inputs=cond_inputs)


@pytest.mark.parametrize("layer_types", LAYERS)
@pytest.mark.parametrize("ffn_layer", ["mlp", "swiglu"])
def test_output_shape_non_square(layer_types, ffn_layer):
    x, r, t = torch.rand(2, 3, 32, 48), torch.tensor([0.1, 0.4]), torch.tensor([0.6, 0.4])  # r <= t
    assert tiny(layer_types, ("r", "t"), ffn_layer)(x, r, t).shape == (2, 6, 32, 48)


@pytest.mark.parametrize("layer_types", LAYERS)
def test_every_parameter_gets_a_gradient(layer_types):
    net = tiny(layer_types, ("r", "t", "lam", "mode"))
    r, t = torch.tensor([0.1, 0.4]), torch.tensor([0.6, 0.4])  # r <= t
    out = net(torch.rand(2, 3, 32, 48), r, t, torch.tensor([0.1, 1.0]), torch.tensor([0, 1]))
    out.sum().backward()
    missing = [n for n, p in net.named_parameters() if p.requires_grad and p.grad is None]
    assert missing == []  # an unused parameter would break DDP without find_unused_parameters


def test_layer_types_from_genes():
    genes = ["attn", "conv"] * 12  # 24 genes, as the search samples them
    assert layer_types_from_genes(genes, 4) == ["attn", "conv", "attn", "conv"]


def test_count_params_by_hand():
    net = Backbone(in_chans=3, out_chans=6, patch_size=4, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
                   dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=("r", "t"))
    patchify = (48 * 3 * 4 * 4 + 48) + (48 * 64 + 64) + 48  # DCT conv + 1x1 proj + gate scale
    conditioner = 2 * ((256 * 64 + 64) + (64 * 64 + 64))  # r and t ScalarEmbedding MLPs
    shared = 64 * 384 + 384  # S(c) Linear D -> 6D
    registers = 4 * 64
    mlp = (64 * 128 + 128) + (128 * 64 + 64)  # ffn_ratio 2
    attn = 64 * 192 + (64 * 64 + 64) + mlp + 2 * 384  # qkv (no bias) + proj + FFN + s_i, E_i in R^{6D}
    conv = (64 * 3 * 3 + 64) + mlp + 2 * 192  # depthwise 3x3 + FFN + s_i, E_i in R^{3D}
    final = 2 * 128  # s_f, E_f in R^{2D}
    unpatchify = (64 * 96 + 96) + (96 * 6 * 4 * 4 + 6)  # 1x1 proj + IDCT transposed conv
    cond_tokens = 2 * (64 * 256 + 256)  # r and t token projections, 4 tokens each
    expected = patchify + conditioner + cond_tokens + shared + registers + attn + conv + final + unpatchify
    assert expected == 172358
    assert count_params(net) == expected  # DCT and IDCT bases are trained (initialised as the transforms)
