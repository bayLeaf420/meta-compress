import pytest
import torch
from omegaconf import OmegaConf

from model.model import Model
from model.tuneable.losses import tuneable_loss
from model.tuneable.net import TuneableCodec

DEC = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=("r", "t", "lam", "mode"))


def make_model(train_extra: dict) -> Model:
    """CPU Model around a tiny TuneableCodec (random-weight teacher)."""
    torch.manual_seed(0)
    cfg = OmegaConf.create({"device": "cpu", "dist": {"gpus": 0}, "job_logging_cfg": {"version": 1},
                            "train": {"compile": False, "optimizer": {"mode": "adam", "adam": {"lr": 1e-4}},
                                      **train_extra}})
    return Model(cfg, TuneableCodec(DEC, None, 100.0, 0.1), tuneable_loss)


def qkv_dtype(model: Model) -> torch.dtype:
    """Output dtype of the first decoder block's qkv Linear in one run_network call."""
    seen = []
    hook = model.net.dec.net.blocks[0].attn.qkv.register_forward_hook(lambda m, i, o: seen.append(o.dtype))
    model.run_network(torch.rand(2, 3, 32, 48))
    hook.remove()
    return seen[0]


@pytest.mark.parametrize("train_extra, expected", [({}, torch.float32), ({"bf16": False}, torch.float32),
                                                   ({"bf16": True}, torch.bfloat16)])
def test_bf16_flag_controls_matmul_dtype(train_extra, expected):
    assert qkv_dtype(make_model(train_extra)) == expected  # no key means off, so DMCI configs are unchanged


def test_bf16_keeps_params_and_rope_tables_fp32():
    model = make_model({"bf16": True})
    qkv_dtype(model)
    assert all(p.dtype == torch.float32 for p in model.net.parameters())
    assert model.net.dec.net.rope.cos_y.dtype == torch.float32


def test_bf16_train_step_gives_finite_loss_and_grads():
    model = make_model({"bf16": True})
    loss = tuneable_loss(model.run_network(torch.rand(2, 3, 32, 48)), None)
    loss.backward()
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    for part in (model.net.enc, model.net.dec, model.net.adapter):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in part.parameters())
