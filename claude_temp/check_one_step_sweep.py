"""Smoke: one_step over 6 log-spaced λ gives one (psnr, bpp) pair per λ, and lam=None matches lam=self.lam."""
import numpy as np
import torch
from model.tuneable.net import TuneableCodec
DEC = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=["r", "t", "lam", "mode"])
torch.manual_seed(0)
net, x = TuneableCodec(DEC, None, lam=100.0, beta=0.0).eval(), torch.rand(2, 3, 32, 32)
for lam in np.logspace(-1, 3, 6):
    o = net.one_step(x, float(lam))
    print(f"lam {lam:8.3f} psnr {o['psnr'].mean():.3f} bpp {o['bpp'].mean():.4f}")
print("default == lam 100:", torch.equal(net.one_step(x)["x_phi"], net.one_step(x, 100.0)["x_phi"]))
for m in net.modules():  # un-zero the adaLN gates so the conditioning (and so λ) reaches the output
    if hasattr(m, "adaLN_modulation"):
        torch.nn.init.normal_(m.adaLN_modulation[-1].weight, std=0.02)
print("after un-zeroing adaLN, psnr per lam:",
      [round(net.one_step(x, float(l))["psnr"].mean().item(), 3) for l in np.logspace(-1, 3, 6)])
