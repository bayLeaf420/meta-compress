import json

from omegaconf import OmegaConf

from dataset.dataloader import DataloaderMode, Dataset_


def write_manifest(path, n_patches):
    with open(path, "w") as f:
        f.write(json.dumps({"path": "a.png", "width": 64, "height": 64, "source": "test",
                            "n_patches": n_patches, "stretch": True}) + "\n")


def test_dataset_uses_separate_train_and_val_manifests(tmp_path):
    write_manifest(tmp_path / "train.jsonl", 2)
    write_manifest(tmp_path / "val.jsonl", 1)
    cfg = OmegaConf.create({
        "random_seed": 0,
        "data": {
            "manifest": str(tmp_path / "train.jsonl"),
            "val_manifest": str(tmp_path / "val.jsonl"),
            "root": str(tmp_path),
            "test_fraction": 800,
            "split_seed": 0,
        },
    })

    train = Dataset_(cfg, DataloaderMode.train)
    val = Dataset_(cfg, DataloaderMode.test)

    assert len(train) == 2  # train manifest rows are used as-is, not split again
    assert len(val) == 1  # test mode uses val_manifest, not train manifest
    assert train.dataset.augment and not val.dataset.augment
