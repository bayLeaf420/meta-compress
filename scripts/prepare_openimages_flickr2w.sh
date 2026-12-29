#!/usr/bin/env bash
# Download the full OpenImages V7 validation split and build the OpenImages+Flickr2W train manifest and the
# 800-image Flickr2W validation manifest. Run from the repo root after activating the venv. The training manifest
# samples OI_IMAGES (default 20,000) OpenImages images; set OI_IMAGES=0 to use all of them.
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT="${ROOT:-inputs/data}"
PY="${PYTHON:-python}"
OI_IMAGES="${OI_IMAGES:-20000}"  # 0 means use every OpenImages V7 validation image
VAL_IMAGES="${VAL_IMAGES:-800}"
WORKERS="${WORKERS:-64}"  # HARDWARE.md: at most 64 CPU workers unless load average is near zero
FLICKR_MANIFEST="inputs/manifest_flickr2w.jsonl"
TRAIN_MANIFEST="inputs/manifest_openimages_flickr2w_train.jsonl"
VAL_MANIFEST="inputs/manifest_flickr2w_val800.jsonl"
TMP_MANIFEST="inputs/manifest_openimages_v7_all_sources.tmp.jsonl"

count_images() { find "$1" -type f 2>/dev/null | wc -l; }

# 41,620 is the full OpenImages V7 validation image count; a smaller count means an interrupted extraction.
# dataset/download.sh extracts to openimages-val; accept either that or the older open_images_val name.
OI_DIR=""
OI_COUNT=0
for d in "$ROOT/open_images_val" "$ROOT/openimages-val"; do
    if [ -d "$d" ]; then
        n=$(count_images "$d")
        if [ "$n" -gt "$OI_COUNT" ]; then
            OI_DIR="$d"
            OI_COUNT="$n"
        fi
    fi
done

if [ "$OI_COUNT" -lt 41620 ]; then
    echo "Downloading and extracting OpenImages V7 validation..."
    ROOT="$ROOT" bash dataset/download.sh openimages
    OI_DIR=""
    OI_COUNT=0
    for d in "$ROOT/open_images_val" "$ROOT/openimages-val"; do
        if [ -d "$d" ]; then
            n=$(count_images "$d")
            if [ "$n" -gt "$OI_COUNT" ]; then
                OI_DIR="$d"
                OI_COUNT="$n"
            fi
        fi
    done
fi

if [ "$OI_COUNT" -lt 41620 ]; then
    echo "OpenImages extraction incomplete: found $OI_COUNT images" >&2
    exit 1
fi

echo "Building an index of $ROOT (OpenImages: $OI_COUNT files)..."
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    "$PY" dataset/build_manifest.py --root "$ROOT" --out "$TMP_MANIFEST" --workers "$WORKERS"

"$PY" - "$TMP_MANIFEST" "$FLICKR_MANIFEST" "$TRAIN_MANIFEST" "$VAL_MANIFEST" "$(basename "$OI_DIR")" \
    "$OI_IMAGES" "$VAL_IMAGES" <<'PY'
import json
import math
import random
import sys

from sklearn.model_selection import train_test_split

tmp, flickr_path, train_path, val_path, oi_source, oi_images, val_images = sys.argv[1:]
oi_images = int(oi_images)
val_images = int(val_images)

with open(tmp) as f:
    oi_rows = [row for row in map(json.loads, f) if row["source"] == oi_source]
oi_available = len(oi_rows)
if oi_images and oi_images < oi_available:
    oi_rows = random.Random(0).sample(oi_rows, oi_images)
with open(flickr_path) as f:
    flickr_rows = list(map(json.loads, f))

flickr_train, flickr_val = train_test_split(flickr_rows, test_size=val_images, random_state=0)
flickr_val = [{**row, "n_patches": 1} for row in flickr_val]  # one fixed crop per validation image

train_rows = oi_rows + flickr_train
for path, rows in ((train_path, train_rows), (val_path, flickr_val)):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

gpus, batch = 8, 96
train_crops = sum(row["n_patches"] for row in train_rows)
steps = math.ceil(train_crops / gpus) // batch
print(f"OpenImages rows: {len(oi_rows):,} images, {sum(r['n_patches'] for r in oi_rows):,} crops")
print(f"OpenImages available: {oi_available:,} images")
print(f"Flickr2W train rows: {len(flickr_train):,} images, {sum(r['n_patches'] for r in flickr_train):,} crops")
print(f"Train manifest: {len(train_rows):,} images, {train_crops:,} crops, ~{steps} steps/epoch at {gpus}x{batch}")
print(f"Validation manifest: {len(flickr_val):,} images, {len(flickr_val):,} crops (one fixed crop each)")
print(f"Wrote {train_path}")
print(f"Wrote {val_path}")
PY

rm -f "$TMP_MANIFEST"
