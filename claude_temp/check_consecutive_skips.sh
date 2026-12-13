#!/usr/bin/env bash
# NaN batches are skipped, not fatal; train_model stops only on a run of
# max_consecutive_skips (set to 3 here; config default 100).
# Expected: single_nan: raised=False skipped=1 streak=0
#           nan_nan_good_nan_nan: raised=False skipped=4 streak=2
#           three_nan: raised=True step_of_stop=3
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
import torch
from hydra import compose, initialize
from omegaconf import open_dict
from model.model import Model, rd_loss
from model.model_arch import Net_arch
from utils.train_model import train_model

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "device=cpu", "dist.gpus=0",
                                      "train.max_consecutive_skips=3"])
with open_dict(c):
    c.job_logging_cfg = {"version": 1}

torch.manual_seed(0)
good = torch.rand(2, 3, 128, 128)
nan = good.clone(); nan[0, 0, 0, 0] = float("nan")
G, N = (good, good), (nan, nan)

def run(batches):
    m = Model(c, Net_arch(c), rd_loss, rank=0)
    m.epoch = 0
    try:
        train_model(c, m, batches, None)
        raised = False
    except Exception as e:
        raised = "Training diverged" in str(e)
    return m, raised

m, r = run([N, G])
print(f"single_nan: raised={r} skipped={m.log.skipped_steps} streak={m.log.consecutive_skips}")
m, r = run([N, N, G, N, N])
print(f"nan_nan_good_nan_nan: raised={r} skipped={m.log.skipped_steps} streak={m.log.consecutive_skips}")
m, r = run([N, N, N, G])
print(f"three_nan: raised={r} step_of_stop={m.step}")
EOF
