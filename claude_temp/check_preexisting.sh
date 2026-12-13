#!/usr/bin/env bash
# Light check (tiny Linear net): what save_training_state and save_best do when the
# checkpoint folder already holds files from earlier runs.
# Pre-existing: same-name old run  t_8559.state, t_8559.pt, t_best_epoch2.pt, t_best_epoch7.pt
#               other-name run     other_5.state, other_best_epoch1.pt
# New run "t": best losses by epoch 0:5.0 1:4.0 2:3.0 3:6.0 4:2.0, then a state save at step 500.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=claude_temp/preexisting
rm -rf "$OUT"; mkdir -p "$OUT"
for f in t_8559.state t_8559.pt t_best_epoch2.pt t_best_epoch7.pt other_5.state other_best_epoch1.pt; do
    echo old > "$OUT/$f"
done

.venv/bin/python - "$OUT" <<'EOF'
import os, sys
import torch
from hydra import compose, initialize
from omegaconf import open_dict
from model.model import Model

d = sys.argv[1]
with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "device=cpu", "dist.gpus=0", "train.compile=false",
                                      "name=t", f"log.chkpt_dir={d}"])
with open_dict(c):
    c.job_logging_cfg = {"version": 1}
m = Model(c, torch.nn.Linear(4, 4), None, rank=0)
for epoch, loss in enumerate([5.0, 4.0, 3.0, 6.0, 2.0]):
    m.epoch = epoch
    m.save_best(loss)
m.step = 500
m.save_training_state()

def origin(f):
    return "old" if open(os.path.join(d, f), "rb").read() == b"old\n" else "new"
print("tracked_best=" + str([os.path.basename(p) for _, p in m.best]))
for f in sorted(os.listdir(d)):
    print(f"  {f:<24} {origin(f)}")
EOF
