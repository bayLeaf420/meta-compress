"""Smoke check of Model.run_network's bf16 autocast on CPU with a tiny TuneableCodec: dtypes, finite loss, grads."""
import torch
from omegaconf import OmegaConf

from model.model import Model
from model.tuneable.losses import tuneable_loss
from model.tuneable.net import TuneableCodec

DEC = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=("r", "t", "lam", "mode"))
for bf16 in (False, True):
    torch.manual_seed(0)
    cfg = OmegaConf.create({"device": "cpu", "dist": {"gpus": 0}, "job_logging_cfg": {"version": 1},
                            "train": {"compile": False, "bf16": bf16, "optimizer": {"mode": "adam", "adam": {"lr": 1e-4}}}})
    model = Model(cfg, TuneableCodec(DEC, None, 100.0, 0.1), tuneable_loss)
    seen = set()
    hook = model.net.dec.net.blocks[0].attn.qkv.register_forward_hook(lambda m, i, o: seen.add(o.dtype))
    out = model.run_network(torch.rand(2, 3, 32, 48))
    loss = tuneable_loss(out, None)
    loss.backward()
    hook.remove()
    print(f"bf16={bf16}: qkv Linear output dtypes {seen}, loss {loss.dtype} finite {bool(torch.isfinite(loss))},",
          "param dtype", next(model.net.parameters()).dtype,
          "| rope table", model.net.dec.net.rope.cos_y.dtype,
          "| grads all set", all(p.grad is not None for p in model.net.dec.parameters()))
