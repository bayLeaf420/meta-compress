"""Per-step velocity KL vs 1 - r (encoder) and decoder distortion vs t, on the small untrained codec at fixed draws."""
import torch
from model.tuneable.losses import decoder_distortion, encoder_velocity, velocity_kl
from model.tuneable.net import TuneableCodec

dec_net = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=32, head_dim=32, layer_types=["attn"], dw_kernel=3,
               ffn_ratio=1.0, ffn_layer="mlp", n_registers=4, cond_inputs=["r", "t", "lam", "mode"], freq_dim=32)
torch.manual_seed(0)
net = TuneableCodec(dec_net=dec_net, lam=10.0, beta=0.0, n_min=2, n_max=2)
B, hw = 16, 32 * 32
x = torch.rand(B, 3, 32, 32)
eps = net.mu_p + net.sigma_p * torch.randn_like(x)  # [B, 3, 32, 32]
lam, mode = torch.full((B,), 10.0), torch.zeros(B, dtype=torch.long)

print("encoder step r -> t = r + (1 - r) / 2, state on the straight path, tangent (eps - state) / (1 - r)")
for gap in [0.5, 0.2, 0.1, 0.04, 0.01]:  # 1 - r
    r = torch.full((B,), 1 - gap)
    t = r + gap / 2
    state = (1 - r.view(-1, 1, 1, 1)) * x + r.view(-1, 1, 1, 1) * eps  # [B, 3, H, W]
    tangent = (eps - state) / gap
    with torch.no_grad():
        a, Bv, mu, sigma = encoder_velocity(net.enc, state, tangent, r, t, lam, mode)
        kl = velocity_kl(a, Bv, x, net.mu_p, net.sigma_p) / hw  # [B] bpp
    print(f"  1-r {gap:5.2f}: velocity KL median {kl.median():9.1f} bpp, max {kl.max():9.1f}, |a| mean {a.abs().mean():8.2f}")

print("decoder at (r, t) = (0, t), x_hat = eps, eps_hat drawn from the prior")
for t_val in [0.9, 0.5, 0.1, 0.05, 0.01]:
    t, r = torch.full((B,), t_val), torch.zeros(B)
    with torch.no_grad():
        d, x_phi, v_err = decoder_distortion(net.dec, x, eps, r, t, lam, mode, alpha=0.1)  # [B], x_phi, [B]
    print(f"  t {t_val:4.2f}: distortion (alpha 0.1) median {d.median():12.1f}, max {d.max():12.1f}; ||V - v||^2 median {v_err.median():12.1f}")

print("how often small gaps occur: smallest 1 - r over a rollout's steps, and smallest uniform decoder t, 10,000 draws")
for n in [2, 12, 24]:
    s = torch.rand(10000, n - 1).sort(dim=1).values
    print(f"  n {n:2d}: median min(1 - r) {(1 - s[:, -1]).median():.3f}, P(min(1 - r) < 0.02) {((1 - s[:, -1]) < 0.02).float().mean():.2f}")
tt = torch.rand(10000)
print(f"  decoder t ~ U(0, 1): P(t < 0.05) {(tt < 0.05).float().mean():.2f}, P(t < 0.01) {(tt < 0.01).float().mean():.3f}")
