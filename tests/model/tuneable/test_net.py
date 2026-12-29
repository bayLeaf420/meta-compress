import pytest
import torch

from model.tuneable.codec import jump
from model.tuneable import net as net_module
from model.tuneable.losses import decoder_distortion, encoder_velocity, kl_codelength, tuneable_loss, velocity_kl
from model.tuneable.masses import mass_codelength
from model.tuneable.net import TuneableCodec
from model.tuneable.rounding import quantize_latent

DEC = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=("r", "t", "lam", "mode"))
KEYS = {"codelength", "dec_dist", "enc_dist", "lam", "beta", "kl_target_bpp", "kl_velocity_bpp", "x_psnr", "v_psnr"}


@pytest.fixture
def net() -> TuneableCodec:
    """Tiny codec."""
    torch.manual_seed(0)
    return TuneableCodec(DEC, lam=100.0, beta=0.1)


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


def test_gradients_reach_encoder_and_decoder(net):
    out = net(torch.rand(2, 3, 32, 48))
    (out["codelength"] + out["lam"] * (out["dec_dist"] + out["beta"] * out["enc_dist"])).sum().backward()
    for part in (net.enc, net.dec):
        assert all(p.grad is not None for p in part.parameters() if p.requires_grad)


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


def test_mass_one_step_uses_quantized_endpoint_and_mass_codelength():
    net = TuneableCodec(DEC, lam=100.0, beta=0.1, mass=True, prior_K=2, rounding_mode="hard", temperature=0.0)
    x = torch.rand(2, 3, 32, 48)
    out = net.one_step(x)
    assert out["psnr"].shape == out["bpp"].shape == (2,)
    assert out["x_phi"].shape == x.shape
    assert not any(v.requires_grad for v in out.values())

    with torch.no_grad():
        zero, one = torch.zeros(2), torch.ones(2)
        lam, mode = torch.full((2,), 100.0), torch.zeros(2, dtype=torch.long)
        y = net.enc.pred(x, zero, one, lam, mode)
        z = quantize_latent(y, "hard", 0.0)
        x_phi, _ = net.dec.pred(z, zero, one, lam, mode)
        bpp = mass_codelength(y, net.prior, net.prior.patch_size, "hard", 0.0) / (32 * 48)
        mse = (x_phi.clamp(0, 1) - x).pow(2).flatten(1).mean(1)
    torch.testing.assert_close(out["x_phi"], x_phi)
    torch.testing.assert_close(out["bpp"], bpp)
    torch.testing.assert_close(out["psnr"], 10 * torch.log10(1 / mse))


def test_mass_forward_returns_finite_terms_and_gradients():
    net = TuneableCodec(DEC, lam=100.0, beta=0.1, mass=True, prior_K=2, n_min=3, n_max=3, grad_steps=1)
    x = torch.rand(2, 3, 32, 48)
    out = net(x)
    assert set(out) == {"codelength", "dec_dist", "enc_dist", "lam", "beta", "kl_target_bpp", "kl_velocity_bpp",
                        "mass_bpp", "x_psnr", "v_psnr", "reg"}
    assert all(v.shape == (2,) and torch.isfinite(v).all() for v in out.values())
    assert torch.count_nonzero(out["enc_dist"]) == 0
    torch.testing.assert_close(out["mass_bpp"], out["kl_target_bpp"])

    tuneable_loss(out, None).backward()
    for part in (net.enc, net.dec, net.prior):
        grads = [p.grad for p in part.parameters() if p.requires_grad]
        assert any(g is not None and torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("mass", [False, True])
def test_activation_checkpoint_matches_plain(mass):
    torch.manual_seed(0)
    net = TuneableCodec(DEC, lam=100.0, beta=0.1, mass=mass, prior_K=2, n_min=2, n_max=2, grad_steps=1)
    x = torch.rand(2, 3, 32, 48)

    torch.manual_seed(1)
    out_off = net(x)
    grads_off = torch.autograd.grad(tuneable_loss(out_off, None), list(net.parameters()), allow_unused=True)

    net.checkpoint = True
    torch.manual_seed(1)
    out_on = net(x)
    grads_on = torch.autograd.grad(tuneable_loss(out_on, None), list(net.parameters()), allow_unused=True)

    for key in out_off:
        torch.testing.assert_close(out_on[key], out_off[key])
    for a, b in zip(grads_on, grads_off):
        if a is None or b is None:
            assert a is None and b is None
        else:
            torch.testing.assert_close(a, b)


@pytest.mark.parametrize("jvp_mode", ["stop_gradient", "backprop"])
def test_activation_checkpoint_with_compiled_steps(jvp_mode):
    net = TuneableCodec(DEC, lam=100.0, beta=0.1, mass=True, prior_K=2, n_min=2, n_max=2, grad_steps=1,
                        checkpoint=True, jvp_mode=jvp_mode)
    net.compile(backend="eager")
    for _ in range(2):
        out = net(torch.rand(2, 3, 32, 48))
        assert all(torch.isfinite(v).all() for v in out.values())
        (out["codelength"] + out["lam"] * out["dec_dist"]).sum().backward()
    for part in (net.enc, net.dec):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in part.parameters())


@pytest.mark.parametrize("n, expected_calls", [(1, 1), (3, 2)])
def test_first_step_is_loss_carrying_only_for_single_jump(monkeypatch, n, expected_calls):
    calls = []

    def spy(enc, state, tangent, r, t, *args):
        calls.append((r, t))
        return encoder_velocity(enc, state, tangent, r, t, *args)

    monkeypatch.setattr(net_module, "encoder_velocity", spy)
    torch.manual_seed(0)
    TuneableCodec(DEC, lam=100.0, beta=0.1, n_min=n, n_max=n)(torch.rand(2, 3, 32, 48))
    assert len(calls) == expected_calls
    if n == 1:
        torch.testing.assert_close(calls[0][0], torch.zeros(2))
    else:
        assert (calls[0][0] > 0).all()  # step 1 is rollout-only for n > 1
    torch.testing.assert_close(calls[-1][1], torch.ones(2))
    for (_, t_prev), (r, t) in zip(calls, calls[1:]):
        torch.testing.assert_close(r, t_prev)  # each step starts where the previous one ended
        assert (r <= t).all()


def test_one_step_rollout_codelength_is_the_velocity_kl_from_x(net):
    x = torch.rand(2, 3, 32, 48)
    torch.manual_seed(5)
    out = net(x)
    torch.manual_seed(5)
    eps = net.mu_p + net.sigma_p * torch.randn_like(x)  # forward draws eps first
    lam, mode = torch.full((2,), 100.0), torch.zeros(2, dtype=torch.long)
    a, B, _, _ = encoder_velocity(net.enc, x, eps - x, torch.zeros(2), torch.ones(2), lam, mode)
    torch.testing.assert_close(out["codelength"], velocity_kl(a, B, x, net.mu_p, net.sigma_p))


def test_multi_step_rollout_trains_encoder_and_decoder():
    torch.manual_seed(0)
    net = TuneableCodec(DEC, lam=100.0, beta=0.1, n_min=2, n_max=3)
    out = net(torch.rand(2, 3, 32, 48))
    assert all(v.shape == (2,) and torch.isfinite(v).all() for v in out.values())
    torch.testing.assert_close(out["enc_dist"], torch.zeros(2))
    (out["codelength"] + out["lam"] * out["dec_dist"]).sum().backward()
    for part in (net.enc, net.dec):
        assert all(p.grad is not None for p in part.parameters() if p.requires_grad)


def test_rollout_weights_rate_by_one_minus_r_squared_and_decoder_by_t_d_squared(monkeypatch):
    rs, kl_eps, kl_v, t_ds, ds = [], [], [], [], []

    def spy_enc(enc, state, tangent, r, t, *args):
        rs.append(r)
        return encoder_velocity(enc, state, tangent, r, t, *args)

    def spy_kl(*args):
        kl_eps.append(kl_codelength(*args))
        return kl_eps[-1]

    def spy_vkl(*args):
        kl_v.append(velocity_kl(*args))
        return kl_v[-1]

    def spy_dec(dec, x, y, r_d, t_d, *args, **kwargs):
        t_ds.append(t_d)
        out = decoder_distortion(dec, x, y, r_d, t_d, *args, **kwargs)
        ds.append(out[0])
        return out

    for name, f in [("encoder_velocity", spy_enc), ("kl_codelength", spy_kl), ("velocity_kl", spy_vkl),
                    ("decoder_distortion", spy_dec)]:
        monkeypatch.setattr(net_module, name, f)
    torch.manual_seed(0)
    net = TuneableCodec(DEC, lam=100.0, beta=0.1, n_min=3, n_max=3)
    out = net(torch.rand(2, 3, 32, 48))

    assert len(rs) == 2 and (rs[0] > 0).all()  # step 1 is rollout-only, so the loss starts after it
    g = net.gamma
    rate = sum((1 - r) ** 2 * ((1 - g) * ke + g * kv) for r, ke, kv in zip(rs, kl_eps, kl_v))
    torch.testing.assert_close(out["codelength"], rate)
    torch.testing.assert_close(out["dec_dist"], sum(t_d ** 2 * d for t_d, d in zip(t_ds, ds)))
