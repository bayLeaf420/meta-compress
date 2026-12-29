import torch
from torch.nn import functional as F

import math

import pytest

from model.tuneable.masses import codelength_bits


z_shapes = [
        (1, 1, 1, 1), # edge case 1
        (1, 1, 1, 1),
        (2, 3, 48, 48),
        (1, 4, 256, 128),
        ]
patch_sizes = [1, 1, 6, 8]
logits_shapes = [
        (1, 1),
        (4, 1),
        (23, 6 * 6 * 3),
        (44, 8 * 8 * 4),
        ]

zs = []
lgs = []
ms = []
scs = []
ps = patch_sizes
for i in range(len(z_shapes)):
    zs.append(torch.randint(0, 255, z_shapes[i]))
    temp = torch.randn((3,*logits_shapes[i]))
    ms.append(temp[0, :])
    lgs.append(temp[1, :])
    scs.append(F.softplus(temp[2, :]))


def test_finiteness_for_random_input():
    outputs = []
    for i in range(len(z_shapes)):
        outputs.append(codelength_bits(zs[i], lgs[i], ms[i], scs[i], patch_sizes[i]))

    assert all(torch.isfinite(t).all() for t in outputs)


def test_finiteness_for_tail_input():
    zs = []
    for sh in z_shapes:
        zs.append(torch.randint(254, 255, sh))
    outputs = []
    for i in range(len(z_shapes)):
        outputs.append(codelength_bits(zs[i], lgs[i], ms[i], scs[i], patch_sizes[i]))

    assert all(torch.isfinite(t).all() for t in outputs)


def test_shapes():
    outputs = []
    for i in range(len(z_shapes)):
        outputs.append(codelength_bits(zs[i], lgs[i], ms[i], scs[i], patch_sizes[i]))

    assert all(outputs[i].shape == (z_shapes[i][0],) for i in range(len(z_shapes)))



def test_gradient_reaches_soft_rounded_z():
    from model.tuneable.rounding import softround

    torch.manual_seed(0)
    y = (torch.rand(2, 3, 8, 8) * 255).requires_grad_()  # encoder output before rounding
    K, D = 5, 4 * 4 * 3
    logits, mean, scale = torch.randn(K, D), 128 + 30 * torch.randn(K, D), F.softplus(torch.randn(K, D)) * 10
    codelength_bits(softround(y, 0.3), logits, mean, scale, 4).sum().backward()

    assert y.grad is not None and torch.isfinite(y.grad).all() and (y.grad != 0).any()


@pytest.mark.parametrize("zval", [-10.0, -1.0, 0.0, 1.0, 254.0, 255.0, 256.0, 300.0])
def test_codelength_uses_bin_mass_at_every_z(zval):
    z = torch.full((2, 1, 2, 2), zval)
    mean = torch.full((1, 1), zval)
    logits = torch.zeros(1, 1)
    scale = torch.zeros(1, 1)  # softplus(0) = ln 2
    s = F.softplus(scale)
    mass = torch.sigmoid((zval + 0.5 - mean) / s) - torch.sigmoid((zval - 0.5 - mean) / s)
    expected = torch.full((2,), (-torch.log2(mass).item()) * z[0].numel())
    torch.testing.assert_close(codelength_bits(z, logits, mean, scale, patch_size=1), expected)
