"""Compose job=gpu_sanity; build its TuneableCodec with random DINOv3 weights; print key settings and parameter counts."""
from hydra import compose, initialize
from omegaconf import OmegaConf
from trainer import build_net

with initialize(version_base="1.2", config_path="../config"):
    cfg = compose("default", overrides=["job=gpu_sanity", "working_dir=."])
print("manifest", cfg.data.manifest, "| batch", cfg.train.batch_size, "| gpus", cfg.dist.gpus, "| epochs", cfg.num_epoch)
print("lam_curriculum", OmegaConf.to_container(cfg.model.lam_curriculum))
print("schedule epochs", sum(r[0] for r in cfg.train.schedule))

net, _, _ = build_net(cfg)
count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
print(f"trainable M: enc {count(net.enc)/1e6:.1f} dec {count(net.dec)/1e6:.1f} adapter {count(net.adapter)/1e6:.2f}")
