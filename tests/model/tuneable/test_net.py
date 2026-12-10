import pytest
import torch

from model.tuneable.codec import jump
from model.tuneable.losses import kl_codelength
from model.tuneable.net import TuneableCodec

DEC = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=("r", "t", "lam", "mode"))
KEYS = {"codelength", "dec_dist", "enc_dist", "lam", "beta"}


@pytest.fixture
def net() -> TuneableCodec:
    """Tiny codec with a random-weight teacher (weights=None never downloads)."""
    torch.manual_seed(0)
    return TuneableCodec(DEC, dino_weights=None, lam=100.0, beta=0.1)


def test_encoder_mirrors_decoder_without_sharing(net):
    dec_types = [type(b).__name__ for b in net.dec.net.blocks]
    enc_types = [type(b).__name__ for b in net.enc.net.blocks]
    assert enc_types == dec_types[::-1]
    assert not set(map(id, net.enc.parameters())) & set(map(id, net.dec.parameters()))


def test_forward_returns_finite_per_image_terms(net):
    out = net(torch.rand(2, 3, 32, 48))
    assert set(out) == KEYS
    assert all(v.shape == (2,) and torch.isfinite(v).all() for v in out.values())
    torch.testing.assert_close(out["lam"], torch.full((2,), 100.0))
    torch.testing.assert_close(out["beta"], torch.full((2,), 0.1))


def test_gradients_reach_trainable_parts_not_teacher(net):
    out = net(torch.rand(2, 3, 32, 48))
    (out["codelength"] + out["lam"] * (out["dec_dist"] + out["beta"] * out["enc_dist"])).sum().backward()
    for part in (net.enc, net.dec, net.adapter):
        assert all(p.grad is not None for p in part.parameters())
    assert all(p.grad is None for p in net.teacher.parameters())


def test_one_step_shapes_and_no_graph(net):
    out = net.one_step(torch.rand(2, 3, 32, 48))
    assert out["psnr"].shape == out["bpp"].shape == (2,)
    assert out["x_phi"].shape == (2, 3, 32, 48)
    assert not any(v.requires_grad for v in out.values())


def test_one_step_equals_two_jumps(net):
    x = torch.rand(2, 3, 32, 48)
    zero, one = torch.zeros(2), torch.ones(2)
    lam, mode = torch.full((2,), 100.0), torch.zeros(2, dtype=torch.long)
    with torch.no_grad():
        eps_hat, _ = jump(net.enc, x, zero, one, lam, mode)  # encoder r = 0 -> t = 1
        x_rec, _ = jump(net.dec, eps_hat, zero, one, lam, mode)  # decoder t = 1 -> r = 0
    torch.testing.assert_close(net.one_step(x)["x_phi"], x_rec)


def test_one_step_psnr_and_bpp_formulas(net):
    x = torch.rand(2, 3, 32, 48)
    out = net.one_step(x)
    mse = (out["x_phi"].clamp(0, 1) - x).pow(2).flatten(1).mean(1)
    torch.testing.assert_close(out["psnr"], -10 * torch.log10(mse))
    with torch.no_grad():
        mu, sigma = net.enc.pred(x, torch.zeros(2), torch.ones(2), torch.full((2,), 100.0), torch.zeros(2, dtype=torch.long))
    torch.testing.assert_close(out["bpp"], kl_codelength(mu, sigma) / (32 * 48))
