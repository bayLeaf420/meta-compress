"""Compose job=sanity and job=gpu_sanity; build each TuneableCodec through trainer.build_net; print parameter counts."""
from hydra import compose, initialize
from trainer import build_net

for job in ("sanity", "gpu_sanity"):
    with initialize(version_base="1.2", config_path="../config"):
        cfg = compose("default", overrides=[f"job={job}", "working_dir=."])
    net, _, _ = build_net(cfg)
    print(job, "children", [n for n, _ in net.named_children()],
          f"trainable M {sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6:.1f}")
