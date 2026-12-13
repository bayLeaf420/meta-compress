#!/usr/bin/env bash
# Light check (trained checkpoint, CPU): run the CLI on a 300x200 crop of the eval image
# (pads to 320x256 -> 1x2 tiles: 256x256 and a 64-wide edge tile) at qp 0 and 63.
# Expected: qp=0 bpp=0.2792 psnr=24.00 dB / qp=63 bpp=1.5276 psnr=37.01 dB (seeded; within ±0.5% of estimate_bpp_crop.sh),
#           then: saved=[(300, 200), (300, 200)]
set -euo pipefail
cd "$(dirname "$0")/.."
D=claude_temp/recon_check
mkdir -p $D
.venv/bin/python -c "from PIL import Image; Image.open('eval/ales-krivec-26511.png').crop((800, 600, 1100, 800)).save('$D/crop.png')"
.venv/bin/python -m scripts.reconstruct_patchwise --image $D/crop.png --qps 0 63 --out_dir $D
.venv/bin/python -c "from PIL import Image; print('saved=' + str([Image.open('$D/crop_qp%d.png' % q).size for q in (0, 63)]))"
