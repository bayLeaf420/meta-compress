"""Smoke check of decoder_distortion on a tiny Decoder: shape, typ expansion with a finite-difference J, gradients."""
import torch

from model.tuneable.codec import Decoder
from model.tuneable.losses import decoder_distortion

torch.manual_seed(0)
NET = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=("r", "t", "lam", "mode"))
dec = Decoder(NET)
for p in dec.parameters():  # the zero-init gates make the net trivial at init; open them for a real check
    torch.nn.init.normal_(p, std=0.05)
x, eps_hat = torch.rand(2, 3, 32, 48), torch.randn(2, 3, 32, 48, requires_grad=True)
r, t = torch.tensor([0.2, 0.5]), torch.tensor([0.6, 0.5])
lam, mode = torch.tensor([0.1, 1.0]), torch.tensor([0, 1])

L, x_phi = decoder_distortion(dec, x, eps_hat, r, t, lam, mode)
print("shapes", tuple(L.shape), tuple(x_phi.shape))  # expect (2,) (2, 3, 32, 48)

c = lambda s: s.view(-1, 1, 1, 1)
with torch.no_grad():
    def u_of(t_):  # u along the path, by direct evaluation
        z = c(t_) * eps_hat + (1 - c(t_)) * x
        return (z - dec.pred(z, r, t_, lam, mode)[0]) / c(t_)
    for h in (1e-3, 3e-4):
        J = (u_of(t + h) - u_of(t - h)) / (2 * h)
        e = x_phi - x
        L_doc = (e.pow(2) / c(t) ** 2 - 2 * c((t - r) / t) * e * J + c(t - r) ** 2 * J.pow(2)).flatten(1).sum(1)
        print(f"h={h} matches typ expansion", torch.allclose(L, L_doc, rtol=1e-3), (L / L_doc - 1).abs().max().item())
    print("r = t sample is plain endpoint MSE", torch.allclose(L[1], e[1].pow(2).sum() / t[1] ** 2, rtol=1e-5))

L.sum().backward()
print("every decoder parameter has a grad", all(p.grad is not None for p in dec.parameters()))
print("eps_hat gets a grad (encoder path)", bool(eps_hat.grad.abs().sum() > 0))
