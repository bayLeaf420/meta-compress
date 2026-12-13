"""Compose job=gpu_sanity; count the test split's images and crops; print the batch sizes."""
from hydra import compose, initialize
from dataset.patches import PatchDataset

with initialize(version_base="1.2", config_path="../config"):
    cfg = compose("default", overrides=["job=gpu_sanity", "working_dir=."])
kw = dict(manifest=cfg.data.manifest, root="inputs/data", key=0, test_fraction=cfg.data.test_fraction, split_seed=0)
te, tr = PatchDataset(split="test", **kw), PatchDataset(split="train", **kw)
print("test images", len({r["path"] for r in te.rows}), "crops", len(te), "| train crops", len(tr))
print("batch per GPU train", cfg.train.batch_size, "test", cfg.test.batch_size, "| train steps/epoch @384", len(tr) // 384)
