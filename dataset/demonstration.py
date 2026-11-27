"""End-to-end check to run straight after ssh-ing into the GPU box.

Downloads a dataset, builds the manifest, pulls one batch through the loader and
writes the patches out as a grid you can look at:

    python preprocess/demonstration.py                      # DIV2K, 3.3 GB
    python preprocess/demonstration.py --datasets div2k openimages

Everything after the download is what training will do, so a sane-looking grid
means the manifest, the crops and the augmentations are all working.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from preprocess.build_manifest import build_manifest, summarise
from preprocess.patches import PatchDataset


def download(datasets: list[str], root: str | Path) -> None:
    script = REPO_ROOT / "preprocess" / "download.sh"
    subprocess.run(["bash", str(script), *datasets], check=True,
                   env={**os.environ, "ROOT": str(root)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["div2k"])
    ap.add_argument("--root", default=str(REPO_ROOT / "inputs"))
    ap.add_argument("--n", type=int, default=16, help="patches to show")
    ap.add_argument("--out", default="patch_grid.png")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    if not args.skip_download:
        download(args.datasets, args.root)

    manifest = Path(args.root) / "manifest.jsonl"
    rows = build_manifest(args.root, manifest)
    for source, stat in sorted(summarise(rows).items()):
        print(f"{source:28s} {stat['images']:7d} images  {stat['patches']:8d} patches  "
              f"{stat['stretched']:6d} stretched")

    dataset = PatchDataset(manifest, args.root)
    loader = DataLoader(dataset, batch_size=args.n, shuffle=True, num_workers=4)
    x = next(iter(loader))

    print(f"\nbatch {tuple(x.shape)} {x.dtype}  range [{x.min():.3f}, {x.max():.3f}]")
    # Every value must be k/255: the rate term codes 8-bit bins, and a patch off
    # that grid makes the reported bpd wrong.
    print(f"on the 8-bit grid: {bool(torch.equal(x * 255, torch.round(x * 255)))}")
    print(f"{len(dataset)} patches per epoch from {len(rows)} images")

    save_image(x, args.out, nrow=4)
    print(f"\nwrote {args.n} patches to {Path(args.out).resolve()}  (scp it over, or open it in the IDE)")
