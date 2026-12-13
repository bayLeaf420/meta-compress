"""Smoke: TuneableCodec without teacher/adapter runs forward + backward and holds no adapter or teacher parameters."""
import torch
from model.tuneable.losses import tuneable_loss
from model.tuneable.net import TuneableCodec
DEC = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=["r", "t", "lam", "mode"])
torch.manual_seed(0)
net = TuneableCodec(DEC, lam=100.0, beta=0.1)
print("submodules:", [n for n, _ in net.named_children()])
out = net(torch.rand(2, 3, 32, 32))
tuneable_loss(out, None).backward()
print({k: [round(v, 2) for v in out[k].tolist()] for k in ("codelength", "dec_dist", "enc_dist")})
print("all params have grad:", all(p.grad is not None for p in net.parameters()))
