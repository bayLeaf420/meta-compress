#!/usr/bin/env bash
# Light check (tiny Linear net, safe on a laptop):
# 1. config: schedule covers epochs 0..799, peak lr, batch/workers, checkpoint epochs.
# 2. Model.load_network now restores weights into a DDP-wrapped net (1-process gloo DDP).
# Expected: schedule_epochs=801 lr_epoch0=0.00113 lr_epoch800=5.66e-06 batch=64 workers=24/24 chkpt_epochs=17
#           ddp_resume_weights_loaded=True
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
import os
import torch
import torch.distributed as dist
from hydra import compose, initialize
from omegaconf import open_dict
from torch.nn.parallel import DistributedDataParallel as DDP
from model.model import Model
from utils.train_model import lr_for_epoch

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "device=cpu", "dist.gpus=0", "train.compile=false"])
with open_dict(c):
    c.job_logging_cfg = {"version": 1}
s = c.train.schedule
print(f"schedule_epochs={sum(r[0] for r in s)} lr_epoch0={lr_for_epoch(s, 0)} lr_epoch800={lr_for_epoch(s, c.num_epoch)} "
      f"batch={c.train.batch_size} workers={c.train.num_workers}/{c.test.num_workers} "
      f"chkpt_epochs={len(range(0, c.num_epoch + 1, c.log.chkpt_interval))}")

os.environ.update(MASTER_ADDR="localhost", MASTER_PORT="29512")
dist.init_process_group("gloo", rank=0, world_size=1)
torch.manual_seed(0); src = torch.nn.Linear(4, 4)
torch.manual_seed(1); m = Model(c, torch.nn.Linear(4, 4), None, rank=0)
m.net = DDP(m.net)                       # as on GPUs: Model wraps the net in DDP
m.load_network(loaded_net=src.state_dict())  # save_network format: no "module." prefix
print(f"ddp_resume_weights_loaded={torch.equal(m.net.module.weight, src.weight)}")
dist.destroy_process_group()
EOF
