"""Smoke check of encoder_distortion on a tiny Encoder: shape, JVP vs finite difference, typ expansion, gradients."""
import torch

from model.tuneable.codec import Encoder
from model.tuneable.losses import encoder_distortion

torch.manual_seed(0)
NET = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=("r", "t", "lam", "mode"))
enc = Encoder(NET)
for p in enc.parameters():  # the zero-init gates make the net trivial at init; open them for a real check
    torch.nn.init.normal_(p, std=0.05)
x, eps, xi = torch.rand(2, 3, 32, 48), torch.randn(2, 3, 32, 48), torch.randn(2, 3, 32, 48)
r, t = torch.tensor([0.2, 0.5]), torch.tensor([0.6, 0.5])
lam, mode = torch.tensor([0.1, 1.0]), torch.tensor([0, 1])

L, mu, sigma, eps_hat = encoder_distortion(enc, x, eps, r, t, xi, lam, mode)
print("shapes", tuple(L.shape), tuple(eps_hat.shape))  # expect (2,) (2, 3, 32, 48)

c = lambda s: s.view(-1, 1, 1, 1)
def u_of(r_):  # u along the path, by direct evaluation
    zeta = c(r_) * eps + (1 - c(r_)) * x
    m, s = enc.pred(zeta, r_, t, lam, mode)
    return (m + s * xi - zeta) / (1 - c(r_))
h = 3e-4  # fp32 (ScalarEmbedding's sinusoids are always float32); the FD gap shrinks with h down to here
J = (u_of(r + h) - u_of(r - h)) / (2 * h)
delta = eps_hat - eps
L_doc = (delta.pow(2) / c(1 - r) ** 2 - 2 * c((t - r) / (1 - r)) * delta * J + c(t - r) ** 2 * J.pow(2)).flatten(1).sum(1)
print("matches typ expansion (finite-difference J)", torch.allclose(L, L_doc, rtol=1e-3), (L / L_doc - 1).abs().max().item())
print("r = t sample is plain endpoint MSE", torch.allclose(L[1], delta[1].pow(2).sum() / (1 - r[1]) ** 2, rtol=1e-5))

L.sum().backward()
print("every encoder parameter has a grad", all(p.grad is not None for p in enc.parameters()))
