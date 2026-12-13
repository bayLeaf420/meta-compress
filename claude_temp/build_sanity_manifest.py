"""Sample 2,000 rows of inputs/manifest.jsonl (seed 0) into inputs/manifest_sanity.jsonl; print what the subset holds."""
import json
import random
from collections import Counter

rows = [json.loads(line) for line in open("inputs/manifest.jsonl")]
sub = random.Random(0).sample(rows, 2000)
with open("inputs/manifest_sanity.jsonl", "w") as f:
    for row in sub:
        f.write(json.dumps(row) + "\n")

patches = sum(r["n_patches"] for r in sub)
print("rows", len(sub), "of", len(rows), "| unique paths", len({r["path"] for r in sub}))
print("sources", dict(Counter(r["source"] for r in sub).most_common()))
print("n_patches total", patches, "| per image mean", round(patches / len(sub), 2))
train_patches = patches * 0.9  # image-level 90/10 split, so about 90% of the crops
print("approx train steps per epoch at batch 32", round(train_patches / 32))
