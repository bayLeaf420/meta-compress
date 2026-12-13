"""Check that at (r, t) = (0, 1) the velocity KL depends on the encoder's (mu, sigma) only through their JVP."""
import torch
from torch.func import jvp
from torch.nn.attention import SDPBackend, sdpa_kernel

from model.tuneable.losses import encoder_velocity, velocity_kl
from model.tuneable.net import TuneableCodec

torch.manual_seed(0)
dec_net = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=32, head_dim=32, layer_types=["attn"], dw_kernel=3,
               ffn_ratio=1.0, ffn_layer="mlp", n_registers=4, cond_inputs=["r", "t", "lam", "mode"], freq_dim=32)
net = TuneableCodec(dec_net=dec_net, lam=10.0, beta=0.0)
enc = net.enc
B = 2
x = torch.rand(B, 3, 32, 32)
eps = torch.randn_like(x)
r, t = torch.zeros(B), torch.ones(B)
lam, mode = torch.full((B,), 10.0), torch.zeros(B, dtype=torch.long)

# 1. closed form: a + x = eps - mu', B = -sigma', with (mu', sigma') the JVP of enc.pred along (eps - x, dr = 1)
a, Bv, mu, sigma = encoder_velocity(enc, x, eps - x, r, t, lam, mode)
with sdpa_kernel(SDPBackend.MATH):
    _, (dmu, dsigma) = jvp(lambda s, r_: enc.pred(s, r_, t, lam, mode), (x, r), (eps - x, torch.ones_like(r)))
print(f"max |(a + x) - (eps - mu')| = {((a + x) - (eps - dmu)).abs().max().item():.3e}")
print(f"max |B - (-sigma')|        = {(Bv + dsigma).abs().max().item():.3e}")


# 2. shift mu and scale-shift sigma by constants: values change, derivatives do not, so the KL must not change
class Shifted:
    """Encoder whose pred adds constants to mu and sigma."""

    def __init__(self, enc):
        self.enc = enc

    def pred(self, s, r_, t_, lam_, mode_):
        m, sg = self.enc.pred(s, r_, t_, lam_, mode_)
        return m + 3.0, sg + 0.5  # [B, C, H, W] each


kl0 = velocity_kl(a, Bv, x)
a2, B2, mu2, sigma2 = encoder_velocity(Shifted(enc), x, eps - x, r, t, lam, mode)
kl1 = velocity_kl(a2, B2, x)
print(f"mean |mu change| = {(mu2 - mu).abs().mean().item():.3f}, mean |sigma change| = {(sigma2 - sigma).abs().mean().item():.3f}")
print(f"KL original {kl0.tolist()}")
print(f"KL shifted  {kl1.tolist()}")
print(f"max |KL difference| = {(kl1 - kl0).abs().max().item():.3e} bits")
