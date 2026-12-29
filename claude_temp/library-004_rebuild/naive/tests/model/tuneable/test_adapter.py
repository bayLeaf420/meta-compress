import torch

from model.tuneable.adapter import Adapter

D_DINO = 384  # DINOv3 ViT-S width


def test_output_shape_non_square():
    tokens = torch.randn(2, 3, 5, D_DINO)  # 3x5 grid of 16-px patches
    assert Adapter(D_DINO)(tokens).shape == (2, 3, 48, 80)


def test_every_parameter_gets_a_gradient():
    adapter = Adapter(D_DINO)
    adapter(torch.randn(2, 3, 5, D_DINO)).sum().backward()
    assert all(p.grad is not None for p in adapter.parameters())


def test_each_patch_depends_only_on_its_token():
    adapter = Adapter(D_DINO)
    tokens = torch.randn(1, 3, 5, D_DINO, requires_grad=True)
    adapter(tokens)[0, :, 16:32, 32:48].sum().backward()  # output pixels of patch (1, 2)
    touched = (tokens.grad[0].abs().sum(-1) > 0).nonzero().tolist()
    assert touched == [[1, 2]]
