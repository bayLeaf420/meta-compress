#!/usr/bin/env bash
# Split wired into Dataset_: train and test loaders come from disjoint image
# sets, and both yield (x, x) RGB patch batches.
# Expected: train_patches=136997 test_patches=15096 image_overlap=0
#           train (2, 3, 256, 256) True / test (64, 3, 256, 256) True
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
from hydra import compose, initialize
from dataset.dataloader import DataloaderMode, create_dataloader

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "random_seed=0", "dist.gpus=0",
                                      "train.num_workers=2", "test.num_workers=2"])
tr = create_dataloader(c, DataloaderMode.train, 0)
te = create_dataloader(c, DataloaderMode.test, 0)
overlap = {r["path"] for r in tr.dataset.dataset.rows} & {r["path"] for r in te.dataset.dataset.rows}
print(f"train_patches={len(tr.dataset)} test_patches={len(te.dataset)} image_overlap={len(overlap)}")
for name, loader in [("train", tr), ("test", te)]:
    x, y = next(iter(loader))
    print(name, tuple(x.shape), bool((x == y).all()), end=" / " if name == "train" else "\n")
EOF
