import torch

from model.tuneable.codec import Decoder, Encoder, jump

NET = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=("r", "t", "lam", "mode"))


def test_encoder_pred_shapes_and_positive_scale():
    zeta_r, r, t = torch.rand(2, 3, 32, 48), torch.tensor([0.3, 0.8]), torch.ones(2)
    lam, mode = torch.tensor([0.1, 1.0]), torch.tensor([0, 1])
    eps_theta, b = Encoder(NET).pred(zeta_r, r, t, lam, mode)  # t = 1, the full jump to the latent
    assert eps_theta.shape == b.shape == (2, 3, 32, 48)
    assert (b > 0).all()


def test_decoder_pred_shapes_and_positive_scale():
    z_t, r, t = torch.rand(2, 3, 32, 48), torch.zeros(2), torch.tensor([0.3, 0.8])
    lam, mode = torch.tensor([0.1, 1.0]), torch.tensor([0, 1])
    x_phi, b = Decoder(NET).pred(z_t, r, t, lam, mode)  # r = 0, the full jump to the image
    assert x_phi.shape == b.shape == (2, 3, 32, 48)
    assert (b > 0).all()


def test_encoder_jump():
    enc, zeta_r = Encoder(NET), torch.rand(2, 3, 32, 48)
    r, lam, mode = torch.tensor([0.3, 0.8]), torch.tensor([0.1, 1.0]), torch.tensor([0, 1])
    eps_theta, _ = enc.pred(zeta_r, r, torch.ones(2), lam, mode)
    zeta_1, b = jump(enc, zeta_r, r, torch.ones(2), lam, mode)  # t = 1 jumps up to the predicted latent
    torch.testing.assert_close(zeta_1, eps_theta)
    assert (b > 0).all()
    zeta_t, _ = jump(enc, zeta_r, r, r, lam, mode)  # t = r: the state is unchanged
    torch.testing.assert_close(zeta_t, zeta_r)
    zeta_end, _ = jump(enc, zeta_r, torch.ones(2), torch.ones(2), lam, mode)  # r = t = 1: clamp avoids 0/0
    assert torch.isfinite(zeta_end).all()


def test_decoder_jump():
    dec, z_t = Decoder(NET), torch.rand(2, 3, 32, 48)
    t, lam, mode = torch.tensor([0.3, 0.8]), torch.tensor([0.1, 1.0]), torch.tensor([0, 1])
    x_phi, _ = dec.pred(z_t, torch.zeros(2), t, lam, mode)
    z_0, b = jump(dec, z_t, torch.zeros(2), t, lam, mode)  # r = 0 jumps back to the predicted image
    torch.testing.assert_close(z_0, x_phi)
    assert (b > 0).all()
    z_r, _ = jump(dec, z_t, t, t, lam, mode)  # r = t: the state is unchanged
    torch.testing.assert_close(z_r, z_t)
    z_end, _ = jump(dec, z_t, torch.zeros(2), torch.zeros(2), lam, mode)  # r = t = 0: clamp avoids 0/0
    assert torch.isfinite(z_end).all()
