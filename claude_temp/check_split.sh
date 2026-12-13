#!/usr/bin/env bash
# Image-level split check: 90/10 by image, no image on both sides, same split
# on every construction, and split=None still gives the whole manifest.
# Expected: images train=72122 test=8014 overlap=0 union=80136 deterministic=True
#           patches train+test=152093 whole=152093
set -euo pipefail
cd "$(dirname "$0")/.."

.venv/bin/python - <<'EOF'
from dataset.patches import PatchDataset

m, r = "inputs/manifest.jsonl", "inputs"
tr = PatchDataset(m, r, key=0, split="train")
te = PatchDataset(m, r, key=0, split="test")
te2 = PatchDataset(m, r, key=0, split="test")
whole = PatchDataset(m, r, key=0)

p_tr = {row["path"] for row in tr.rows}
p_te = {row["path"] for row in te.rows}
print(f"images train={len(p_tr)} test={len(p_te)} overlap={len(p_tr & p_te)} "
      f"union={len(p_tr | p_te)} deterministic={te.rows == te2.rows}")
print(f"patches train+test={len(tr) + len(te)} whole={len(whole)}")
EOF
