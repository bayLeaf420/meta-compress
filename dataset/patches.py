"""Random 256x256 patches from the manifest, for the training DataLoader.

Nothing here resamples an image that is big enough to crop: only a side between
192 and 256 is stretched up to 256 (the manifest drops anything shorter), and the
other side is left alone. Augmentation is limited to the 8 flip/rotate
orientations (pure pixel permutations) plus colour jitter, so the texture
statistics the rate term has to learn stay intact.
"""

import json
from pathlib import Path

import numpy as np

import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision.transforms import v2

from dataset.build_manifest import PATCH


def load_rows(manifest: str | Path) -> list[dict[str, str | int | bool]]:
    """
    'manifest' is a path to the JSONL file, where each line contains a JSON object containing image metadata.
    """
    with open(manifest) as f:
        return [json.loads(line) for line in f]


def crop(img: Image.Image, patch: int, rng: np.random.Generator) -> Image.Image:
    """One random patch. Only a side shorter than `patch` is stretched, up to it."""
    width, height = img.size # img.size returns 2-tuple (W, H), does not return channels
    if min(width, height) < patch:
        width, height = max(width, patch), max(height, patch) # Stretch the smaller side to 'patch'
        img = img.resize((width, height), Image.Resampling.BICUBIC) # BICUBIC is a resampling filter for upscaling the image.
        # BICUBIC is worse in quality than Lanczos, but that has shit performance.
    x0 = float(rng.integers(0, width - patch + 1))
    y0 = float(rng.integers(0, height - patch + 1)) # PIL.Image Coordinate system, uses floats.
    return img.crop((x0, y0, x0 + patch, y0 + patch))


def orient(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """A uniformly random one of the 8 flips/rotations: reindexing, no interpolation."""
    if rng.random() < 0.5:
        x = torch.flip(x, dims=[2]) # flip the image along 2nd dim with 0.5 probability.
    return torch.rot90(x, rng.integers(4), dims=[1, 2]).contiguous() # type: ignore


class PatchDataset(Dataset):
    """Rows repeated by n_patches, so a large image contributes several crops."""

    def __init__(
        self, manifest: str | Path, root: str | Path, key: int,
        split: str | None = None, test_fraction: float = 0.1, split_seed: int = 0, pre_split: bool = False,
    ) -> None:
        self.root = Path(root)
        rows = load_rows(manifest)
        if split is not None and not pre_split:
            # Split images, not patches, so no image has crops on both sides.
            train, test = train_test_split(rows, test_size=test_fraction, random_state=split_seed)
            rows = {"train": train, "test": test}[split]
        self.rows = [row for row in rows for _ in range(int(row["n_patches"]))]
        self.jitter = v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)
        self.key = key
        self.augment = split != "test"
        self.split_seed = split_seed
        self.seed: int | None = None
        self.rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> torch.Tensor:
        # torch.initial_seed() is base_seed + worker_id inside a DataLoader worker,
        # redrawn each epoch; rebuilding on change means no worker reuses a stream
        # it inherited by fork. Same seed source as PyTorch's worker_init_fn recipe.
        if self.augment:
            seed = torch.initial_seed()
            if self.seed != seed:
                self.seed, self.rng = seed, np.random.default_rng([self.key, seed])
            random = self.rng
        else:
            # Test: crop position fixed by index, identical every epoch and run,
            # so test loss is comparable across checkpoints.
            random = np.random.default_rng([self.split_seed, i])
        row = self.rows[i]
        # Opened here rather than in __init__: file handles do not survive the
        # fork into DataLoader workers.
        with Image.open(self.root / str(row["path"])) as img:
            img = crop(img.convert("RGB"), PATCH, random)

        x = v2.functional.pil_to_tensor(img)  # uint8 (3, PATCH, PATCH)
        if self.augment:
            x = orient(x, random)
            x = self.jitter(x)  # on uint8, so the result stays on the 8-bit grid
        return x.float() / 255.0
