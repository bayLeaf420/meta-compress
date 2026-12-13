"""Smoke check of trainer.build_net: the tuneable branch builds TuneableCodec + tuneable_loss from an OmegaConf config."""
import torch
from omegaconf import OmegaConf

from model.tuneable.net import TuneableCodec
from trainer import build_net

cfg = OmegaConf.create({"model": {"kind": "tuneable", "tuneable": {
    "dec_net": dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
                    dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=["r", "t", "lam", "mode"]),
    "dino_weights": None, "lam": 100.0, "beta": 0.1, "data_proportion": 0.75}}})
net, loss_f, terms_f = build_net(cfg)
print("net", type(net).__name__, "loss_f", loss_f.__name__, "terms_f", terms_f)
print("isinstance", isinstance(net, TuneableCodec))
torch.manual_seed(0)
loss = loss_f(net(torch.rand(2, 3, 32, 48)), None)
print("loss scalar finite", loss.dim() == 0 and bool(torch.isfinite(loss)))
