from pathlib import Path

import pytest
from omegaconf import OmegaConf
from PIL import Image

from scripts.sanity_stage_a import main


ROOT = Path(__file__).resolve().parents[1]
DEC = dict(in_chans=3, out_chans=6, patch_size=4, embed_dim=32, head_dim=16, layer_types=["attn", "conv"],
           dw_kernel=3, ffn_ratio=2.0, ffn_layer="mlp", n_registers=2, cond_inputs=["r", "t", "lam", "mode"])


@pytest.mark.parametrize("mass", [False, True])
def test_stage_a_runs(tmp_path, mass):
    image = tmp_path / "tile.png"
    Image.new("RGB", (16, 16), (120, 80, 40)).save(image)
    cfg = OmegaConf.load(ROOT / "config/sanity_stage_a.yaml")
    cfg.image = str(image)
    cfg.n = 2
    cfg.size = 8
    cfg.steps = 2
    cfg.warmup_steps = 1
    cfg.recon_lams = [1.0]
    cfg.recon_dir = str(tmp_path / "recon")
    cfg.tuneable = OmegaConf.create({
        "dec_net": DEC, "lam": 100.0, "beta": 0.0001, "data_proportion": 0.75,
        "n_min": 2, "n_max": 2, "mass": mass, "prior_K": 2,
    })
    main(cfg)
    assert list((tmp_path / "recon").glob("*/recon_grid.png"))
