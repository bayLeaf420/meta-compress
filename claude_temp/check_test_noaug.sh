#!/usr/bin/env bash
# Test split: same patch whatever torch's seed (fixed crop, no jitter/orient),
# different crops for repeats of one image; train split still changes with the seed.
# Expected: test_same_across_seeds=True test_repeats_differ=True train_changes_with_seed=True
#           test_equals_plain_crop=True
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2
from dataset.patches import PatchDataset, crop, PATCH

m, r = "inputs/manifest.jsonl", "inputs"
te = PatchDataset(m, r, key=0, split="test")
tr = PatchDataset(m, r, key=0, split="train")
assert te.rows[0]["path"] == te.rows[1]["path"]  # first test image has >1 crop

torch.manual_seed(0); a0, a1, t0 = te[0], te[1], tr[0]
torch.manual_seed(1); b0, t1 = te[0], tr[0]

# Reference: the plain fixed crop, no orientation or jitter applied.
with Image.open(f"{r}/{te.rows[0]['path']}") as img:
    ref = v2.functional.pil_to_tensor(crop(img.convert("RGB"), PATCH, np.random.default_rng([0, 0]))).float() / 255.0

print(f"test_same_across_seeds={torch.equal(a0, b0)} test_repeats_differ={not torch.equal(a0, a1)} "
      f"train_changes_with_seed={not torch.equal(t0, t1)}")
print(f"test_equals_plain_crop={torch.equal(a0, ref)}")
EOF
