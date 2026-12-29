import torch
from omegaconf import OmegaConf

import trainer
from model.model import rd_loss, rd_terms
from model.tuneable.losses import tuneable_loss
from model.tuneable.net import TuneableCodec

DEC = dict(in_chans=3, out_chans=6, patch_size=8, embed_dim=64, head_dim=64, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=4, cond_inputs=["r", "t", "lam", "mode"])


def tuneable_cfg():
    """Config selecting the tuneable codec, tiny."""
    return OmegaConf.create({"model": {"kind": "tuneable", "tuneable": {
        "dec_net": DEC, "lam": 100.0, "beta": 0.1, "data_proportion": 0.75}}})


def test_tuneable_kind_builds_codec_and_its_loss():
    net, loss_f, terms_f = trainer.build_net(tuneable_cfg())
    assert isinstance(net, TuneableCodec)
    assert loss_f is tuneable_loss and terms_f is None
    assert net.rt["data_proportion"] == 0.75 and net.lam == 100.0


def test_tuneable_build_gives_finite_scalar_loss():
    net, loss_f, _ = trainer.build_net(tuneable_cfg())
    torch.manual_seed(0)
    loss = loss_f(net(torch.rand(2, 3, 32, 48)), None)
    assert loss.dim() == 0 and torch.isfinite(loss)


def test_no_model_section_keeps_dmci(monkeypatch):
    monkeypatch.setattr(trainer, "Net_arch", lambda cfg: "dmci-stub")  # building real DMCI is not needed to test routing
    assert trainer.build_net(OmegaConf.create({"model": None})) == ("dmci-stub", rd_loss, rd_terms)


def test_gpu_small_enables_mass_and_prior_schedule():
    cfg = OmegaConf.load("config/job/gpu_small.yaml")
    assert cfg.data.manifest == "inputs/manifest_openimages_flickr2w_train.jsonl"
    assert cfg.data.val_manifest == "inputs/manifest_flickr2w_val800.jsonl"
    assert cfg.model.tuneable.mass is True
    assert cfg.model.tuneable.prior_K == 8
    assert cfg.model.tuneable.checkpoint is True
    assert cfg.model.tuneable.jvp_mode == "stop_gradient"
    assert cfg.model.tuneable.dec_net.embed_dim == 256
    assert len(cfg.model.tuneable.dec_net.layer_types) == 10
    assert len(cfg.train.prior_schedule) == len(cfg.train.schedule)
