#!/usr/bin/env bash
# Light check (2-image manifest, 2 workers, no model): both loaders keep their workers
# across epochs (same worker PIDs in epoch 0 and 1), and num_workers=0 still works.
# Expected: train persistent=True same_workers_across_epochs=True
#           test persistent=True same_workers_across_epochs=True
#           zero_workers_ok=True
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=claude_temp/persistent_workers
mkdir -p "$OUT"
head -n 2 inputs/manifest.jsonl > "$OUT/manifest.jsonl"

.venv/bin/python - "$OUT/manifest.jsonl" <<'EOF'
import os, sys
from hydra import compose, initialize
from dataset.dataloader import DataloaderMode, create_dataloader

def pids(loader):
    """Worker PIDs of the loader's current iterator, after one full epoch."""
    for _ in loader:
        pass
    return sorted(w.pid for w in loader._iterator._workers)

with initialize(version_base="1.2", config_path="config"):
    base = ["working_dir=.", "random_seed=0", "dist.gpus=0", f"data.manifest={sys.argv[1]}",
            "data.use_background_generator=false", "train.batch_size=2", "test.batch_size=2"]
    c = compose("default", overrides=base + ["train.num_workers=2", "test.num_workers=2"])
    c0 = compose("default", overrides=base + ["train.num_workers=0", "test.num_workers=0"])
for name, mode in [("train", DataloaderMode.train), ("test", DataloaderMode.test)]:
    loader = create_dataloader(c, mode, 0)
    print(f"{name} persistent={loader.persistent_workers} same_workers_across_epochs={pids(loader) == pids(loader)}")
x, _ = next(iter(create_dataloader(c0, DataloaderMode.train, 0)))
print(f"zero_workers_ok={tuple(x.shape) == (2, 3, 256, 256)}")
EOF
