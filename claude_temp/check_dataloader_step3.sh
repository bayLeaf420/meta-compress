#!/usr/bin/env bash
# Step 3 check: rank 0's DistributedSampler (8 GPUs) repeats its order unless
# set_epoch is called, and trainer.py still imports.
# Expected: DistributedSampler 19012 same_without_set_epoch=True same_after_set_epoch=False
#           trainer imports
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
from hydra import compose, initialize
from dataset.dataloader import DataloaderMode, create_dataloader

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "random_seed=0", "dist.gpus=8"])
s = create_dataloader(c, DataloaderMode.train, 0).sampler
e0 = list(s)[:5]
again = list(s)[:5]
s.set_epoch(1)
e1 = list(s)[:5]
print(type(s).__name__, len(s), f"same_without_set_epoch={e0 == again}", f"same_after_set_epoch={e0 == e1}")

import trainer  # noqa: F401
print("trainer imports")
EOF
