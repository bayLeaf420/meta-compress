#!/usr/bin/env bash
# Batch-size sweep for one GPU with the run's settings (cudnn.benchmark, compile, one host
# sync per step): ms/step, peak memory, and how many epochs fit in HOURS on 8 GPUs.
# Then one real-loader run at LOADER_BATCH to see whether data loading keeps up.
# Run on an idle GPU:  CUDA_VISIBLE_DEVICES=0 bash claude_temp/profile_batch.sh
# Env: BATCHES ("2 8 16 32 64 128"), STEPS (30), WARMUP (10), COMPILE (1), HOURS (12),
#      LOADER_BATCH (16), WORKERS (8). Output is also saved to logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
LOG=logs/$(date +%Y-%m-%d_%H-%M-%S)_profile_batch.log
BATCHES=${BATCHES:-"2 8 16 32 64 128"} STEPS=${STEPS:-30} WARMUP=${WARMUP:-10} COMPILE=${COMPILE:-1} \
HOURS=${HOURS:-12} LOADER_BATCH=${LOADER_BATCH:-16} WORKERS=${WORKERS:-8} python - <<'EOF' 2>&1 | tee "$LOG"
import math, os, time, torch, torch._dynamo
from hydra import compose, initialize
from torch.nn.utils import clip_grad_norm_
from dataset.dataloader import DataloaderMode, create_dataloader
from model.model import rd_loss
from model.model_arch import Net_arch
E = os.environ
STEPS, WARMUP, HOURS = int(E["STEPS"]), int(E["WARMUP"]), float(E["HOURS"])
dev = "cuda" if torch.cuda.is_available() else "cpu"
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
torch.backends.cudnn.benchmark = True
with initialize(version_base="1.2", config_path="config"):
    cfg = compose("default", overrides=["working_dir=.", "random_seed=0", "dist.gpus=0",
                  "data.use_background_generator=false", f"train.num_workers={E['WORKERS']}"])
per_gpu = 136997 / 8  # train patches each GPU sees per epoch
print(f"device={torch.cuda.get_device_name() if dev == 'cuda' else 'cpu'} compile={E['COMPILE']} steps={STEPS}")
def run(name, batches, b):
    """ms/step, peak GB and epochs-in-HOURS for batch b per GPU; None on out-of-memory."""
    torch._dynamo.reset(); torch.manual_seed(0)
    net = Net_arch(cfg).to(dev).train()
    if E["COMPILE"] == "1":
        net.compile()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    try:
        for i in range(WARMUP + STEPS):
            if i == WARMUP:
                sync(); t0 = time.perf_counter()
            x = next(batches).to(dev, non_blocking=True)
            opt.zero_grad()
            loss = rd_loss(net(x), x); loss.backward()
            norm = clip_grad_norm_(net.parameters(), max_norm=0.1)
            if math.isfinite(torch.stack([loss.detach(), norm]).tolist()[1]):  # one sync, as Model
                opt.step()
        sync()
    except torch.OutOfMemoryError:
        print(f"{name:<22} out of memory"); return None
    ms = (time.perf_counter() - t0) / STEPS * 1000
    gb = torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else float("nan")
    epoch_min = per_gpu / b * ms / 60000
    print(f"{name:<22} {ms:8.1f} ms/step {8 * b * 1000 / ms:7.0f} patches/s (8 GPUs) "
          f"{gb:5.1f} GB  epoch {epoch_min:5.1f} min  {0.95 * HOURS * 60 / epoch_min:5.0f} epochs in {HOURS:g} h")
    return ms
def fixed(b):
    x = torch.rand(b, 3, 256, 256, device=dev)
    while True:
        yield x
for b in map(int, E["BATCHES"].split()):
    if run(f"fixed batch {b}", fixed(b), b) is None:
        break
lb = int(E["LOADER_BATCH"])
cfg.train.batch_size = lb
run(f"real loader batch {lb}", (x for x, _ in create_dataloader(cfg, DataloaderMode.train, 0)), lb)
EOF
