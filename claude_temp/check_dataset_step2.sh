#!/usr/bin/env bash
# Step 2 check: one train batch through create_dataloader.
# Expected: (2, 3, 256, 256) torch.float32 True
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
from hydra import compose, initialize
from dataset.dataloader import DataloaderMode, create_dataloader

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "random_seed=0", "dist.gpus=0", "train.num_workers=2"])
x, y = next(iter(create_dataloader(c, DataloaderMode.train, 0)))
print(tuple(x.shape), x.dtype, bool((x == y).all()))
EOF
