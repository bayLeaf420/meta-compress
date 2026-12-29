"""Index every usable image under a data root as one JSONL row per image.

    python preprocess/build_manifest.py --root inputs/data --out inputs/manifest.jsonl

Optionally add --patch_size and --min_side flags for patch size and minimum side settings.

A row is {path, width, height, source, n_patches, stretch}. Paths are relative to
the root so the manifest survives being copied to another machine.
"""

import argparse
import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from PIL import Image
# 'Image' class contains filename, format, mode (pixel format: "1", "L", "RGB", ...), size (tuple: (width, height)), width, height, palette, info (metadata),

PATCH = 256
# Shorter sides get stretched up to PATCH; below 192 that is more than a 1.33x
# stretch, which distorts texture too much, so such images are dropped.
MIN_SIDE = 192
EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
EXIF_ORIENTATION = 0x0112 # 0x0112 (hexadecimal) or 274 is the tag ID for EXIF orientation tag in image files like jpeg. It contains up to 8 orientation values with:
# 1: Horizontal
# 2: Mirror horizontal
# 3: Rotate 180
# .
# .
# .
# 8: Rotate 90 degree ACW


def n_patches(width: int, height: int, patch: int = PATCH, cap: int = 8) -> int:
    """Crops one image is worth: one per 4 patch-areas, so a 1024x1024 gives 4 if patch=256."""
    return max(1, min(cap, (width * height) // (4 * patch * patch)))


def probe(root: Path, path: Path, patch: int = PATCH, min_side: int = MIN_SIDE) -> dict[str, str | int | bool] | None:
    """Header-only read of one image. None if a side is below min_side."""
    # EXIF orientation is ignored on purpose: the loader applies a random one of
    # the 8 flips/rotations anyway, which are exactly the 8 EXIF orientations.
    with Image.open(path) as im: # Image.open() identifies given image file and opens it (acc to Operating Systems, "opening" a file imples going to the handle and parsing just the header, and stopping. Only the reference and some metadata is loaded in memory), but data is not read (loaded into mem) until load() is called.
        width, height = im.size # Data does not need to be loaded to find width and height metadata that is anyways obtained by PIL upon open()
    if min(width, height) < min_side:
        return None
    rel = path.relative_to(root)
    # Returns path of image relative to root.
    return {
        "path": str(rel),
        "width": width,
        "height": height,
        # rel.parts[0] loads the first directory within the inputs directory since image path is "folder_name/img_name.png"
        "source": rel.parts[0],
        # Counted on the stretched size, which is what the loader crops from.
        "n_patches": n_patches(max(width, patch), max(height, patch)),
        "stretch": min(width, height) < patch,
    }

def image_paths(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTS)
    # pathlib .suffix() checks file extension. EXTS is a list of file extensions for images.
    # pathlib's rglob() is a recursive scan, checks all sub-folders and files.
    # sort the paths for determinism


def build_manifest(
    root: str | Path, out: str | Path, workers: int = 8,
    patch: int = PATCH, min_side: int = MIN_SIDE,
) -> list[dict[str, str | int | bool]]:
    """Write one JSONL row per readable image; return the rows written."""
    root = Path(root)
    paths = image_paths(root)
    # Big ass list of all paths to images.
    with Pool(workers) as pool:
        # Pool() is a class from multiprocessing lib
        # Pool object controls bunch of worker processes to submit "jobs"
        # imap(): iterator based map(). map() chops iterable into 'chunksize' sized chunks and hands off to workers.
        # imap_unordered is just faster I think.
        # ordered imap() gives identical manifest for identical data
        rows = [r for r in pool.imap(partial(probe, root, patch=patch, min_side=min_side), paths, chunksize=256) if r]
        # here 'partial' is used to freeze the parameter 'root' into the function 'probe'. Eq to passing lambda x: probe(x, root) as a Callable arg.
        # multiprocessing.Pool.imap() takes in an Iterable, divides it among 'workers,' s.t. each has 'chunksize' elements.
        # It then applies the Callable passed to it to every element and return a new Iterable.
        # Basically [path1, path2, ..., pathn] -> [dict1, ..., dictn]
        # Construct a list of metadata dicts per path.

    with open(out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
            # Iterate over the metadata dicts and dump them into a json file in the 'out' path.
            # Can be loaded again later by:
            # with open(in_path, "r") as f:
            #     my_meta_data = json.load(f)
    return rows
    # 'rows' is a list of dicts. It is iterated through and dumped into a 'JSONL'- JSON Lines file.
    # JSONL contains one valid json object per line.


def summarise(rows: list[dict[str, str | int | bool]]) -> dict[str, dict[str, int]]:
    """Per-source image count, crop count and how many need stretching."""
    sources = {}
    for row in rows:
        s = sources.setdefault(row["source"], {"images": 0, "patches": 0, "stretched": 0})
        s["images"] += 1
        s["patches"] += row["n_patches"]
        s["stretched"] += int(row["stretch"])
    return sources


def print_summary(rows):
    for source, stat in sorted(summarise(rows).items()):
        print(f"{source:28s} {stat['images']:7d} images  {stat['patches']:8d} patches  "
              f"{stat['stretched']:6d} stretched")
    print(f"total {len(rows)} images -> {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    # object to parse arguments. Can pass the following to its' __init__:
    # 'prog': Name of program, default gen from __main__ module attributes and sys.argv[0].
    # bunch of logging/reference stuff, then after:
    # 'parents': A list of ArgumentParser objects whose arguments to include in the current object as well.
    # conflict_handler: handle conflict between contradictory args. Not necessary.
    # add_help: Add a -h/---help option to parser, default is True.
    # allow_abbrev: Allows abbreviation if unambiguous, default True.
    # random error handling stuff and formatting/theme stuff.
    ap.add_argument("--root", default="inputs/data")
    # argparse.ArgumentParser.add_argument() method: pass in name or flags, (name is '-foo', flag is '-f')
    # action: thing to do when encountering this arg.
    # nargs: number of command-line args that *should* be consumed(?) OH if n_args of an argument is '3' it will consume 3 consecutive arguments and assume convert them to a list of size 3.
    # const: value required by some action and nargs selections.
    # default: obv
    # type: The type to which the command line arg should be converted.
    # choices: Sequence of allowable values, limits what can be passed.
    # dest: name of attribute to which the stuff passed to an arg is passed to in python.
    ap.add_argument("--out", default="inputs/manifest.jsonl")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patch_size", type=int, default=256)
    ap.add_argument("--min_side", type=int, default=192)
    args = ap.parse_args()

    rows = build_manifest(args.root, args.out, workers=args.workers, patch=args.patch_size, min_side=args.min_side)
    # build manifest i.g.?
    print_summary(rows)
