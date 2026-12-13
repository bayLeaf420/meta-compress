"""Sample 20,000 flicker_2W_images rows of inputs/manifest.jsonl (seed 0) into inputs/manifest_flickr2w.jsonl."""
# adapted from claude_temp/build_sanity_manifest.py: filtered to source flicker_2W_images, 20,000 rows, new output path
import json
import random

rows = [json.loads(line) for line in open("inputs/manifest.jsonl")]
rows = [r for r in rows if r["source"] == "flicker_2W_images"]
sub = random.Random(0).sample(rows, 20000)
with open("inputs/manifest_flickr2w.jsonl", "w") as f:
    for row in sub:
        f.write(json.dumps(row) + "\n")

patches = sum(r["n_patches"] for r in sub)
print("rows", len(sub), "of", len(rows), "| unique paths", len({r["path"] for r in sub}))
print("n_patches total", patches, "| per image mean", round(patches / len(sub), 2))
print("sizes w x h min", min((r["width"], r["height"]) for r in sub), "max", max((r["width"], r["height"]) for r in sub))
