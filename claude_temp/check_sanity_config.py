"""Compose config job=sanity with Hydra, show the overrides took effect, and build the net from it (random teacher)."""
from hydra import compose, initialize
from omegaconf import OmegaConf

from model.tuneable.backbone import count_params
from trainer import build_net

with initialize(version_base="1.2", config_path="../config"):
    cfg = compose("default", overrides=["job=sanity", "working_dir=.", "model.tuneable.dino_weights=null"])
print("name", cfg.name, "| epochs", cfg.num_epoch, "| batch", cfg.train.batch_size, "| gpus", cfg.dist.gpus)
print("schedule rows", len(cfg.train.schedule), "| epochs covered", sum(r[0] for r in cfg.train.schedule))
print("inherited from train.yaml: optimizer", cfg.train.optimizer.mode, "| keep_best", cfg.log.keep_best)
net, loss_f, _ = build_net(cfg)
print("net", type(net).__name__, "| loss", loss_f.__name__)
print("params enc/dec/adapter (M)", [round(count_params(m) / 1e6, 2) for m in (net.enc, net.dec, net.adapter)])
print("encoder blocks", [type(b).__name__[:4] for b in net.enc.net.blocks])
print("dino_weights required:", OmegaConf.is_missing(OmegaConf.load("config/job/sanity.yaml").model.tuneable, "dino_weights"))
