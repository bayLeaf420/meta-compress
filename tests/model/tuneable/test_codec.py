import torch

from model.tuneable.codec import Decoder, Encoder, jump

NET = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=("t", "dt", "lam", "mode"))


def test_encoder_pred_shapes_and_positive_scale():
    z_r, r = torch.rand(2, 3, 32, 48), torch.tensor([0.3, 0.8])
    lam, mode = torch.tensor([0.1, 1.0]), torch.tensor([0, 1])
    eps_theta, b = Encoder(NET).pred(z_r, r, r, lam, mode)  # dt = r, the full jump to the latent
    assert eps_theta.shape == b.shape == (2, 3, 32, 48)
    assert (b > 0).all()


def test_decoder_pred_shapes_and_positive_scale():
    zeta_t, t = torch.rand(2, 3, 32, 48), torch.tensor([0.3, 0.8])
    lam, mode = torch.tensor([0.1, 1.0]), torch.tensor([0, 1])
    x_phi, b = Decoder(NET).pred(zeta_t, t, 1 - t, lam, mode)  # dt = 1 - t, the full jump to the image
    assert x_phi.shape == b.shape == (2, 3, 32, 48)
    assert (b > 0).all()


def test_encoder_jump():
    enc, z_r = Encoder(NET), torch.rand(2, 3, 32, 48)
    r, lam, mode = torch.tensor([0.3, 0.8]), torch.tensor([0.1, 1.0]), torch.tensor([0, 1])
    eps_theta, _ = enc.pred(z_r, r, r, lam, mode)
    z_0, b = jump(enc, z_r, r, r, lam, mode)  # dt = r jumps down to time 0, the predicted latent
    torch.testing.assert_close(z_0, eps_theta)
    assert (b > 0).all()
    z_t, _ = jump(enc, z_r, r, torch.zeros(2), lam, mode)  # dt = 0: t = r, the state is unchanged
    torch.testing.assert_close(z_t, z_r)
    z_end, _ = jump(enc, z_r, torch.zeros(2), torch.zeros(2), lam, mode)  # r = 0, dt = 0: clamp avoids 0/0
    assert torch.isfinite(z_end).all()


def test_decoder_jump():
    dec, zeta_t = Decoder(NET), torch.rand(2, 3, 32, 48)
    t, lam, mode = torch.tensor([0.3, 0.8]), torch.tensor([0.1, 1.0]), torch.tensor([0, 1])
    x_phi, _ = dec.pred(zeta_t, t, 1 - t, lam, mode)
    zeta_1, b = jump(dec, zeta_t, t, 1 - t, lam, mode)  # dt = 1 - t jumps up to time 1, the predicted image
    torch.testing.assert_close(zeta_1, x_phi)
    assert (b > 0).all()
    zeta_r, _ = jump(dec, zeta_t, t, torch.zeros(2), lam, mode)  # dt = 0: r = t, the state is unchanged
    torch.testing.assert_close(zeta_r, zeta_t)
    zeta_end, _ = jump(dec, zeta_t, torch.ones(2), torch.zeros(2), lam, mode)  # t = 1, dt = 0: clamp avoids 0/0
    assert torch.isfinite(zeta_end).all()
