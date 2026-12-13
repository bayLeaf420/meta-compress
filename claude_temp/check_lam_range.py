"""Smoke: TuneableCodec with lam_range draws a distinct lam per image inside the range."""
import torch
from model.tuneable.net import TuneableCodec
DEC = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=["r", "t", "lam", "mode"])
torch.manual_seed(0)
net = TuneableCodec(DEC, None, lam=100.0, beta=0.0, lam_range=(0.1, 1000.0))
lam = net(torch.rand(4, 3, 32, 32))["lam"]
print("lam", lam.tolist(), "in range", bool(((lam >= 0.1) & (lam <= 1000)).all()), "distinct", len(set(lam.tolist())))
