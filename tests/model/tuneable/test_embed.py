import torch
import torch.nn.functional as F

from model.tuneable.embed import ClassEmbedding, Patchify, ScalarEmbedding, Unpatchify, dct_conv_weight


def test_idct_is_exact_inverse_of_dct():
    w = dct_conv_weight(4, 3).float()
    x = torch.rand(2, 3, 32, 48)
    y = F.conv_transpose2d(F.conv2d(x, w, stride=4), w, stride=4)
    torch.testing.assert_close(y, x, atol=1e-5, rtol=0)


def test_frequency_first_keeps_every_colour_channel():
    w = dct_conv_weight(16, 3)  # 768 output channels
    assert torch.equal(w[0, :, 0, 0] != 0, torch.tensor([True, False, False]))  # R DC first
    assert torch.equal(w[1, :, 0, 0] != 0, torch.tensor([False, True, False]))  # then G DC
    kept = (w[:512].abs().sum(dim=(2, 3)) > 0).sum(dim=0)  # [3] coefficients per colour in the first 512
    assert kept.min() >= 170


def test_patchify_unpatchify_near_identity_at_init():
    torch.manual_seed(0)
    patch, unpatch = Patchify(4, 3, 64), Unpatchify(4, 3, 64)  # 64 >= 4**2 * 3
    x = torch.rand(2, 3, 32, 48)
    y = unpatch(patch(x))
    assert (y - x).abs().max() < 0.05


def test_non_square_shapes():
    tokens = Patchify(8, 3, 64)(torch.rand(2, 3, 32, 48))
    assert tokens.shape == (2, 4, 6, 64)
    assert Unpatchify(8, 6, 64)(tokens).shape == (2, 6, 32, 48)


def test_scalar_embedding_shape_and_distinct_inputs():
    emb = ScalarEmbedding(64)
    out = emb(torch.tensor([0.0, 500.0, 1000.0]))  # t * 1000, as the backbone will feed it
    assert out.shape == (3, 64)
    assert not torch.allclose(out[0], out[1])


def test_class_embedding_has_spare_row():
    emb = ClassEmbedding(2, 64)
    assert emb.embedding_table.weight.shape == (3, 64)  # rows 0 lossy, 1 lossless, 2 spare
    assert emb(torch.tensor([0, 1])).shape == (2, 64)
