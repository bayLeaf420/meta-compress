"""Peak memory and step time of gpu_small training steps at a fixed n, for several batch sizes. argv: device n batches...; bf16 autocast if the config sets train.bf16."""
import os
import sys
import time
import torch
from hydra import compose, initialize
from omegaconf import OmegaConf
from model.tuneable.losses import tuneable_loss
from model.tuneable.net import TuneableCodec

dev, n, batches = sys.argv[1], int(sys.argv[2]), [int(b) for b in sys.argv[3:]]
initialize(version_base=None, config_path="../config")
c = compose("default", overrides=["job=gpu_small", "working_dir=."])
kwargs = OmegaConf.to_container(c.model.tuneable)
if "CHECKPOINT" in os.environ:
    kwargs["checkpoint"] = bool(int(os.environ["CHECKPOINT"]))
if "JVP_MODE" in os.environ:
    kwargs["jvp_mode"] = os.environ["JVP_MODE"]
net = TuneableCodec(**kwargs).to(dev)
use_compile = bool(int(os.environ.get("COMPILE", "0")))
if use_compile:
    net.compile()
net.n_min = net.n_max = n
opt = torch.optim.Adam(net.parameters(), lr=1e-6)
bf16 = bool(int(os.environ["BF16"])) if "BF16" in os.environ else bool(c.train.bf16)
print(f"bf16 {bf16}, checkpoint {net.checkpoint}, compile {use_compile}, jvp_mode {net.jvp_mode}, "
      f"n {n}, grad_steps {net.grad_steps}, "
      f"trainable {sum(p.numel() for p in net.parameters()):,}", flush=True)
for bs in batches:
    x = torch.rand(bs, 3, 256, 256, device=dev)  # [bs, 3, 256, 256] like the training crops
    try:
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(3):
            t0 = time.time()
            with torch.autocast(device_type=torch.device(dev).type, dtype=torch.bfloat16, enabled=bf16):  # as Model
                out = net(x)
            loss = tuneable_loss(out, None)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if dev == "cuda":
                torch.cuda.synchronize()
            times.append(time.time() - t0)
        peak = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else float("nan")
        print(f"batch {bs}: peak {peak:.1f} GiB, step {min(times):.2f} s ({bs / min(times):.1f} img/s)", flush=True)
    except torch.OutOfMemoryError:
        print(f"batch {bs}: OOM", flush=True)
        break
