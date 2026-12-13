"""Smoke check of decoder_distortion's alpha: endpoints, linearity in alpha, and no effect at r = t."""
import torch
from model.tuneable.losses import decoder_distortion
from model.tuneable.net import TuneableCodec

torch.manual_seed(0)
dec_net = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=32, head_dim=32, layer_types=["attn"], dw_kernel=3,
               ffn_ratio=1.0, ffn_layer="mlp", n_registers=4, cond_inputs=["r", "t", "lam", "mode"], freq_dim=32)
dec = TuneableCodec(dec_net=dec_net, lam=10.0, beta=0.0).dec
B = 2
x, eps_hat = torch.rand(B, 3, 32, 32), torch.randn(B, 3, 32, 32)
r, t = torch.tensor([0.2, 0.1]), torch.tensor([0.7, 0.9])
lam, mode = torch.full((B,), 10.0), torch.zeros(B, dtype=torch.long)
L = {a: decoder_distortion(dec, x, eps_hat, r, t, lam, mode, alpha=a)[0] for a in (0.0, 0.1, 1.0)}
print("alpha 0, 0.1, 1:", {a: [round(v, 2) for v in L[a].tolist()] for a in L})
print("alpha 0.1 = 0.9 L0 + 0.1 L1:", torch.allclose(L[0.1], 0.9 * L[0.0] + 0.1 * L[1.0], rtol=1e-5))
Lrt = [decoder_distortion(dec, x, eps_hat, t, t, lam, mode, alpha=a)[0] for a in (0.0, 1.0)]
print("at r = t, alpha 0 vs 1 max |diff|:", (Lrt[0] - Lrt[1]).abs().max().item())
