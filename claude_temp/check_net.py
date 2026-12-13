"""Smoke check of TuneableCodec on a tiny config with a random-weight teacher: dict shapes, mirror, gradient routing."""
import torch

from model.tuneable.net import TuneableCodec

torch.manual_seed(0)
DEC = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=("r", "t", "lam", "mode"))
net = TuneableCodec(DEC, dino_weights=None, lam=100.0, beta=0.1)
dec_types = [type(b).__name__ for b in net.dec.net.blocks]
enc_types = [type(b).__name__ for b in net.enc.net.blocks]
print("decoder blocks", dec_types, "encoder blocks", enc_types, "mirrored", enc_types == dec_types[::-1])
print("no shared params", not (set(map(id, net.enc.parameters())) & set(map(id, net.dec.parameters()))))

out = net(torch.rand(2, 3, 32, 48))
print({k: tuple(v.shape) for k, v in out.items()})  # expect each (2,)
print("all finite", all(bool(torch.isfinite(v).all()) for v in out.values()))
(out["codelength"] + out["lam"] * (out["dec_dist"] + out["beta"] * out["enc_dist"])).sum().backward()
groups = {"enc": net.enc, "dec": net.dec, "adapter": net.adapter}
print({k: all(p.grad is not None for p in m.parameters()) for k, m in groups.items()})
print("teacher untouched", all(p.grad is None for p in net.teacher.parameters()))
