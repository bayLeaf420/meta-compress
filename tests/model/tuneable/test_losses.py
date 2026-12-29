import math

import torch

from model.tuneable.codec import Decoder, Encoder
from torch.func import jvp
from torch.nn.attention import SDPBackend, sdpa_kernel

from model.tuneable.losses import (decoder_distortion, encoder_distortion, encoder_velocity, kl_codelength,
                                   tuneable_loss, tuneable_terms, velocity_kl)

MU_P, SIG_P = 0.2, 1.5


def test_kl_matches_closed_form_in_bits():
    torch.manual_seed(0)
    mu, sig = torch.randn(2, 3, 4, 5), torch.rand(2, 3, 4, 5) + 0.1
    doc = math.log(SIG_P) - sig.log() + (sig ** 2 + (mu - MU_P) ** 2) / (2 * SIG_P ** 2) - 0.5  # nats per element
    bits = kl_codelength(mu, sig, MU_P, SIG_P)
    assert bits.shape == (2,)
    torch.testing.assert_close(bits, doc.flatten(1).sum(1) / math.log(2))


def test_kl_is_zero_at_the_prior():
    mu, sig = torch.full((1, 3, 4, 5), MU_P), torch.full((1, 3, 4, 5), SIG_P)
    torch.testing.assert_close(kl_codelength(mu, sig, MU_P, SIG_P), torch.zeros(1))


def test_kl_gradients_are_finite():
    torch.manual_seed(0)
    mu = torch.randn(2, 3, 4, 5, requires_grad=True)
    sig = (torch.rand(2, 3, 4, 5) + 0.1).requires_grad_()
    kl_codelength(mu, sig, MU_P, SIG_P).sum().backward()
    assert torch.isfinite(mu.grad).all() and torch.isfinite(sig.grad).all()


NET = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=("r", "t", "lam", "mode"))


def open_encoder() -> Encoder:
    """Tiny Encoder with every parameter re-drawn, so the zero-init gates do not make it trivial."""
    torch.manual_seed(0)
    enc = Encoder(NET)
    for p in enc.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return enc


def enc_inputs():
    """x, eps, xi [2, 3, 32, 48]; one sample with r < t and one with r = t; lam, mode."""
    torch.manual_seed(1)
    x, eps, xi = torch.rand(2, 3, 32, 48), torch.randn(2, 3, 32, 48), torch.randn(2, 3, 32, 48)
    return x, eps, xi, torch.tensor([0.2, 0.5]), torch.tensor([0.6, 0.5]), torch.tensor([0.1, 1.0]), torch.tensor([0, 1])


def test_encoder_distortion_shapes():
    x, eps, xi, r, t, lam, mode = enc_inputs()
    L, mu, sigma, eps_hat = encoder_distortion(open_encoder(), x, eps, r, t, xi, lam, mode)
    assert L.shape == (2,)
    assert mu.shape == sigma.shape == eps_hat.shape == x.shape
    torch.testing.assert_close(eps_hat, mu + sigma * xi)


def test_encoder_distortion_matches_typ_expansion():
    enc = open_encoder()
    x, eps, xi, r, t, lam, mode = enc_inputs()
    L, _, _, eps_hat = encoder_distortion(enc, x, eps, r, t, xi, lam, mode)
    c = lambda s: s.view(-1, 1, 1, 1)

    def u_of(r_):  # u along the path, by direct evaluation
        zeta = c(r_) * eps + (1 - c(r_)) * x
        m, s = enc.pred(zeta, r_, t, lam, mode)
        return (m + s * xi - zeta) / (1 - c(r_))

    h = 3e-4  # fp32 central difference; the gap to the JVP shrinks with h down to here
    J = (u_of(r + h) - u_of(r - h)) / (2 * h)
    d = eps_hat - eps
    L_doc = (d.pow(2) / c(1 - r) ** 2 - 2 * c((t - r) / (1 - r)) * d * J + c(t - r) ** 2 * J.pow(2)).flatten(1).sum(1)
    torch.testing.assert_close(L, L_doc, rtol=1e-3, atol=0.0)
    torch.testing.assert_close(L[1], d[1].pow(2).sum() / (1 - r[1]) ** 2)  # r = t: plain endpoint MSE


def test_encoder_distortion_reaches_every_encoder_parameter():
    enc = open_encoder()
    x, eps, xi, r, t, lam, mode = enc_inputs()
    encoder_distortion(enc, x, eps, r, t, xi, lam, mode)[0].sum().backward()
    assert all(p.grad is not None for p in enc.parameters() if p.requires_grad)


def test_encoder_distortion_target_carries_gradient_to_eps():
    x, eps, xi, r, t, lam, mode = enc_inputs()
    eps.requires_grad_()
    encoder_distortion(open_encoder(), x, eps, r, t, xi, lam, mode)[0].sum().backward()
    assert eps.grad is not None and eps.grad.abs().sum() > 0  # the adapter is trained through eps


def test_encoder_velocity_matches_encoder_distortion_on_straight_path():
    enc = open_encoder()
    x, eps, xi, r, t, lam, mode = enc_inputs()
    zeta = r.view(-1, 1, 1, 1) * eps + (1 - r.view(-1, 1, 1, 1)) * x
    a, B, _, _ = encoder_velocity(enc, zeta, eps - x, r, t, lam, mode)
    L = encoder_distortion(enc, x, eps, r, t, xi, lam, mode)[0]  # sg only changes gradients, not the value
    torch.testing.assert_close((a + B * xi - (eps - x)).pow(2).flatten(1).sum(1), L, rtol=1e-4, atol=1e-3)


def test_encoder_velocity_matches_typ_closed_form():
    enc = open_encoder()
    x, eps, xi, r, t, lam, mode = enc_inputs()
    c = lambda s: s.view(-1, 1, 1, 1)
    state, tangent = c(r) * eps + (1 - c(r)) * x, eps - x  # straight path, as in training.typ Step 2
    a, B, mu, sigma = encoder_velocity(enc, state, tangent, r, t, lam, mode)
    with sdpa_kernel(SDPBackend.MATH):  # no forward-mode AD in the flash kernel
        _, (dmu, dsig) = jvp(lambda z, r_: enc.pred(z, r_, t, lam, mode), (state, r), (tangent, torch.ones_like(r)))
    k, g = c((1 - t) / (1 - r) ** 2), c((t - r) / (1 - r))
    a_doc = mu - x + (k - 1) * (mu - eps) - g * dmu
    torch.testing.assert_close(a, a_doc, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(B, k * sigma - g * dsig, rtol=1e-4, atol=1e-5)


def test_encoder_velocity_stops_gradient_through_the_tangent():
    x, eps, xi, r, t, lam, mode = enc_inputs()
    tangent = (eps - x).requires_grad_()
    state = x.clone().requires_grad_()
    a, B, _, _ = encoder_velocity(open_encoder(), state, tangent, r, t, lam, mode)
    (a.sum() + B.sum()).backward()
    assert tangent.grad is None  # case S: du/dr is a constant from a graph-free JVP
    assert state.grad is not None and state.grad.abs().sum() > 0  # the primal pass still carries the gradient


def test_encoder_velocity_backprop_mode_trains_tangent():
    x, eps, xi, r, t, lam, mode = enc_inputs()
    tangent = (eps - x).requires_grad_()
    state = x.clone().requires_grad_()
    a, B, _, _ = encoder_velocity(open_encoder(), state, tangent, r, t, lam, mode, "backprop")
    (a.sum() + B.sum()).backward()
    assert tangent.grad is not None and tangent.grad.abs().sum() > 0
    assert state.grad is not None and state.grad.abs().sum() > 0


def test_velocity_kl_matches_typ_step_4():
    torch.manual_seed(2)
    a, B, x = torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8), torch.rand(2, 3, 8, 8)
    ref = math.log(SIG_P) - B.abs().log() + (B ** 2 + (a + x - MU_P) ** 2) / (2 * SIG_P ** 2) - 0.5
    torch.testing.assert_close(velocity_kl(a, B, x, MU_P, SIG_P), ref.flatten(1).sum(1) / math.log(2), rtol=1e-5,
                               atol=1e-3)


def test_velocity_kl_is_the_gaussian_codelength_at_r_t_zero():
    torch.manual_seed(3)
    mu, sigma, x = torch.randn(2, 3, 8, 8), torch.rand(2, 3, 8, 8) + 0.1, torch.rand(2, 3, 8, 8)
    torch.testing.assert_close(velocity_kl(mu - x, sigma, x, MU_P, SIG_P), kl_codelength(mu, sigma, MU_P, SIG_P),
                               rtol=1e-5, atol=1e-3)


def test_velocity_kl_is_finite_with_finite_grad_at_zero_B():
    B = torch.zeros(1, 1, 2, 2, requires_grad=True)
    kl = velocity_kl(torch.zeros(1, 1, 2, 2), B, torch.zeros(1, 1, 2, 2))
    kl.sum().backward()
    assert torch.isfinite(kl).all() and torch.isfinite(B.grad).all()


def open_decoder() -> Decoder:
    """Tiny Decoder with every parameter re-drawn, so the zero-init gates do not make it trivial."""
    torch.manual_seed(0)
    dec = Decoder(NET)
    for p in dec.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return dec


def test_decoder_distortion_shapes():
    x, eps_hat, _, r, t, lam, mode = enc_inputs()
    L, x_phi, _ = decoder_distortion(open_decoder(), x, eps_hat, r, t, lam, mode)
    assert L.shape == (2,)
    assert x_phi.shape == x.shape


def test_decoder_distortion_matches_typ_expansion():
    dec = open_decoder()
    x, eps_hat, _, r, t, lam, mode = enc_inputs()
    L, x_phi, _ = decoder_distortion(dec, x, eps_hat, r, t, lam, mode)
    c = lambda s: s.view(-1, 1, 1, 1)

    def u_of(t_):  # u along the path, by direct evaluation
        z = c(t_) * eps_hat + (1 - c(t_)) * x
        return (z - dec.pred(z, r, t_, lam, mode)[0]) / c(t_)

    h = 3e-4  # fp32 central difference; the gap to the JVP shrinks with h down to here
    J = (u_of(t + h) - u_of(t - h)) / (2 * h)
    e = x_phi - x
    L_doc = (e.pow(2) / c(t) ** 2 - 2 * c((t - r) / t) * e * J + c(t - r) ** 2 * J.pow(2)).flatten(1).sum(1)
    torch.testing.assert_close(L, L_doc, rtol=1e-3, atol=0.0)
    torch.testing.assert_close(L[1], e[1].pow(2).sum() / t[1] ** 2)  # r = t: plain endpoint MSE


def test_decoder_distortion_reaches_decoder_and_eps_hat():
    dec = open_decoder()
    x, eps_hat, _, r, t, lam, mode = enc_inputs()
    eps_hat.requires_grad_()
    decoder_distortion(dec, x, eps_hat, r, t, lam, mode)[0].sum().backward()
    assert all(p.grad is not None for p in dec.parameters() if p.requires_grad)
    assert eps_hat.grad.abs().sum() > 0  # the encoder is trained through eps_hat


def test_tuneable_loss_weights_and_averages():
    out = {"codelength": torch.tensor([10.0, 20.0]), "dec_dist": torch.tensor([1.0, 2.0]),
           "enc_dist": torch.tensor([3.0, 4.0]), "lam": torch.tensor([100.0, 100.0]), "beta": torch.tensor([0.1, 0.1])}
    # per image: 10 + 100 * (1 + 0.1 * 3) = 140 and 20 + 100 * (2 + 0.1 * 4) = 260, each divided by 1 + 100
    torch.testing.assert_close(tuneable_loss(out, None), torch.tensor(200.0 / 101))


def test_tuneable_loss_beta_zero_drops_encoder_distortion():
    out = {"codelength": torch.tensor([5.0]), "dec_dist": torch.tensor([2.0]), "enc_dist": torch.tensor([1e6]),
           "lam": torch.tensor([3.0]), "beta": torch.tensor([0.0])}
    torch.testing.assert_close(tuneable_loss(out, None), torch.tensor(11.0 / 4))  # (5 + 3 * 2) / (1 + 3)


def test_tuneable_loss_includes_regularizer_inside_per_image_weighting():
    out = {"codelength": torch.tensor([10.0, 20.0]), "dec_dist": torch.tensor([1.0, 2.0]),
           "enc_dist": torch.tensor([3.0, 4.0]), "lam": torch.tensor([100.0, 100.0]),
           "beta": torch.tensor([0.1, 0.1]), "reg": torch.tensor([2.0, 4.0])}
    # per image: 140 + 0.01 * 2 and 260 + 0.01 * 4, then each divided by 1 + 100
    torch.testing.assert_close(tuneable_loss(out, None), torch.tensor(((140.02 + 260.04) / 2) / 101))


def test_tuneable_terms_switches_between_mass_and_kl_rate():
    gaussian = {"kl_target_bpp": torch.tensor([1.0, 3.0]), "kl_velocity_bpp": torch.tensor([5.0, 7.0]),
                "x_psnr": torch.tensor([9.0, 11.0]), "v_psnr": torch.tensor([13.0, 15.0])}
    mass = {**gaussian, "mass_bpp": torch.tensor([2.0, 4.0])}
    assert set(tuneable_terms(gaussian)) == {"kl_target_bpp", "kl_velocity_bpp", "x_psnr", "v_psnr"}
    torch.testing.assert_close(tuneable_terms(gaussian)["kl_target_bpp"], torch.tensor(2.0))
    assert set(tuneable_terms(mass)) == {"mass_bpp", "kl_velocity_bpp", "x_psnr", "v_psnr"}
    torch.testing.assert_close(tuneable_terms(mass)["mass_bpp"], torch.tensor(3.0))
