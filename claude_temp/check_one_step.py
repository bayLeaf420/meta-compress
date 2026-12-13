"""Smoke check of TuneableCodec.one_step: shapes, PSNR formula, bpp = KL bits / pixels, matches jump()."""
import torch

from model.tuneable.codec import jump
from model.tuneable.losses import kl_codelength
from model.tuneable.net import TuneableCodec

torch.manual_seed(0)
DEC = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=("r", "t", "lam", "mode"))
net = TuneableCodec(DEC, dino_weights=None, lam=100.0, beta=0.1)
x = torch.rand(2, 3, 32, 48)
out = net.one_step(x)
print({k: tuple(v.shape) for k, v in out.items()})  # psnr (2,), bpp (2,), x_phi (2, 3, 32, 48)
mse = (out["x_phi"].clamp(0, 1) - x).pow(2).flatten(1).mean(1)
print("psnr formula", torch.allclose(out["psnr"], -10 * torch.log10(mse)))
z0, one = torch.zeros(2), torch.ones(2)
lam, mode = torch.full((2,), 100.0), torch.zeros(2, dtype=torch.long)
with torch.no_grad():
    eps_hat, sigma = jump(net.enc, x, z0, one, lam, mode)  # encoder jump r = 0 -> t = 1
    x_rec, _ = jump(net.dec, eps_hat, z0, one, lam, mode)  # decoder jump t = 1 -> r = 0
    mu = net.enc.pred(x, z0, one, lam, mode)[0]
print("matches two jumps", torch.allclose(out["x_phi"], x_rec, atol=1e-6))
print("bpp = KL bits / pixels", torch.allclose(out["bpp"], kl_codelength(mu, sigma) / (32 * 48)))
