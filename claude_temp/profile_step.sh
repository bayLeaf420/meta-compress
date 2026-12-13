#!/usr/bin/env bash
# Per-GPU training-step timing for Net_arch, one process (no DDP all-reduce).
# Run on an idle GPU, from any folder:  CUDA_VISIBLE_DEVICES=0 bash claude_temp/profile_step.sh
# Env: STEPS (timed steps, default 50), WARMUP (default 10). Output is also saved to logs/.
# Reading it: A much slower than B -> data loading is the bottleneck. B->C and C->D:
# gain from cudnn.benchmark and from dropping per-step host syncs. E's ms/step close
# to D's -> the GPU is mostly idle at batch 2, so bigger batches cost almost nothing.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
LOG=logs/$(date +%Y-%m-%d_%H-%M-%S)_profile_step.log
STEPS=${STEPS:-50} WARMUP=${WARMUP:-10} python - <<'EOF' 2>&1 | tee "$LOG"
import os, time, torch
from hydra import compose, initialize
from torch.nn.utils import clip_grad_norm_
from dataset.dataloader import DataloaderMode, create_dataloader
from model.model import rd_loss
from model.model_arch import Net_arch
STEPS, WARMUP = int(os.environ["STEPS"]), int(os.environ["WARMUP"])
dev = "cuda" if torch.cuda.is_available() else "cpu"
with initialize(version_base="1.2", config_path="config"):
    cfg = compose("default", overrides=["working_dir=.", "random_seed=0", "dist.gpus=0",
                                        "data.use_background_generator=false"])
print(f"device={torch.cuda.get_device_name() if dev == 'cuda' else 'cpu'} torch={torch.__version__} steps={STEPS}")
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
def run(name, batches, host_syncs=True, benchmark=False):
    """Mean wall-clock ms per optimizer step over STEPS steps, after WARMUP steps."""
    torch.backends.cudnn.benchmark = benchmark
    torch.manual_seed(0)
    net = Net_arch(cfg).to(dev).train()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    for i in range(WARMUP + STEPS):
        if i == WARMUP:
            sync(); t0 = time.perf_counter()
        x = next(batches).to(dev, non_blocking=True)
        opt.zero_grad()
        loss = rd_loss(net(x), x)
        loss.backward()
        norm = clip_grad_norm_(net.parameters(), max_norm=0.1)
        if host_syncs:  # what Model does each step: isfinite check, loss.item(), norm.item()
            torch.isfinite(norm).item(); loss.item(); norm.item()
        opt.step()
    sync()
    ms = (time.perf_counter() - t0) / STEPS * 1000
    print(f"{name:<36} {ms:8.1f} ms/step {x.size(0) * 1000 / ms:7.0f} patches/s")
def loader():
    for x, _ in create_dataloader(cfg, DataloaderMode.train, 0):  # real patches, 4 workers
        yield x
def fixed(b):
    x = torch.rand(b, 3, 256, 256, device=dev)
    while True:
        yield x
run("A real loader, b2 (as training now)", loader())
run("B fixed batch, b2", fixed(2))
run("C fixed, b2, cudnn.benchmark", fixed(2), benchmark=True)
run("D fixed, b2, benchmark, no syncs", fixed(2), host_syncs=False, benchmark=True)
run("E fixed, b8, benchmark, no syncs", fixed(8), host_syncs=False, benchmark=True)
EOF
