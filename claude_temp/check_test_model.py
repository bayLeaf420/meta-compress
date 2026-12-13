"""Smoke check of utils.test_model with TuneableCodec on CPU: logs test_loss and the one-step PSNR and bpp."""
import torch
from omegaconf import OmegaConf

from model.tuneable.losses import tuneable_loss
from model.tuneable.net import TuneableCodec
from utils.test_model import test_model

torch.manual_seed(0)
DEC = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=("r", "t", "lam", "mode"))
cfg = OmegaConf.create({"device": "cpu", "dist": {"gpus": 0}, "job_logging_cfg": {"version": 1}})


class Stub:  # the parts of Model that test_model touches
    net, loss_f, step, epoch = TuneableCodec(DEC, None, 100.0, 0.1), staticmethod(tuneable_loss), 7, 0
    def inference(self, x): return self.net(x)
    def save_best(self, loss): pass


class Rec:  # Writer stand-in that records what is logged
    logged = {}
    def logging_with_step(self, v, step, name): self.logged[name] = (round(v, 4), step)


loader = [(torch.rand(2, 3, 32, 48), torch.zeros(2)) for _ in range(2)]
w = Rec()
test_model(cfg, Stub(), loader, w)
print(w.logged)  # expect test_loss, test_one_step_psnr, test_one_step_bpp, all at step 7
