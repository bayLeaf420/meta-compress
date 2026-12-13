"""
Sample images from a pretrained BiFlow model.

Usage:
    python sample.py [--num_samples 8] [--guidance 0.0] [--output_dir ./samples]
"""

import os
import argparse

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
from flax.training import checkpoints

from configs.load_config import get_config
import models.biflow as biflow
from models.biflow import BiFlow, generate
from utils.trainstate_util import create_model, initialized
from utils.vis_util import float_to_uint8, make_grid_visualization

def print_keys_recursive(d, prefix=""):
    """Recursively print every nested key."""
    if isinstance(d, dict):
        for key in d.keys():
            full_key = f"{prefix}.{key}" if prefix else key
            print(full_key)
            print_keys_recursive(d[key], full_key)

def parse_args():
    parser = argparse.ArgumentParser(description="Sample images from BiFlow model")
    parser.add_argument("--ckpt_path", type=str,
                        required=True,
                        help="Path to checkpoint directory")
    parser.add_argument("--num_samples", type=int, default=8,
                        help="Number of images to sample")
    parser.add_argument("--guidance", type=float, default=0.0,
                        help="Guidance scale for sampling")
    parser.add_argument("--output_dir", type=str, default="./samples",
                        help="Directory to save sampled images")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--save_grid", action="store_true", default=True,
                        help="Save a grid visualization")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- 1. Load config ----
    print("Loading config...")
    config = get_config("remote_run")

    # ---- 2. Create model ----
    print(f"Creating model: {config.model.name}")
    model: BiFlow = create_model(
        model_cls=getattr(biflow, config.model.name),
        half_precision=False,
        num_classes=config.dataset.num_classes,
        just_eval=True,
        **config.model,
    )

    # ---- 3. Initialize parameters ----
    print("Initializing model parameters...")
    rng = jax.random.PRNGKey(args.seed)
    params, batch_stats = initialized(rng, config.dataset.image_size, model)
    
    print_keys_recursive(params["reverse_model"])
    
    # assert False

    # Build a dummy state dict for checkpoint restore
    state_dict = {
        "params": params,
        "batch_stats": batch_stats,
        "step": 0,
    }

    # ---- 4. Load checkpoint ----
    print(f"Loading checkpoint from {args.ckpt_path}...")
    restored = checkpoints.restore_checkpoint(args.ckpt_path, state_dict)
    params = restored["params"]
    step = int(restored["step"])
    print(f"Checkpoint loaded (step {step})")

    # ---- 5. Generate latent samples ----
    print(f"Generating {args.num_samples} samples...")
    num_blocks = model.num_blocks  # 8 for BiFlow_B_2
    guidance = jnp.array(
        [args.guidance] * num_blocks + [args.guidance], dtype=jnp.float32
    )

    rng_sample = jax.random.PRNGKey(args.seed + 1)
    params_dict = {"params": params, "batch_stats": {}}

    latent_images = generate(
        params_dict, model, rng_sample,
        n_sample=args.num_samples,
        guidance=guidance,
        ema=True,
    )
    # latent_images: (num_samples, 32, 32, 4) in latent space
    print(f"Latent samples shape: {latent_images.shape}")

    # ---- 6. Decode latents with VAE ----
    print("Loading VAE decoder...")
    from diffusers.models.vae_flax import FlaxAutoencoderKL
    vae, vae_params = FlaxAutoencoderKL.from_pretrained(
        "pcuenq/sd-vae-ft-mse-flax"
    )

    print("Decoding latent samples to images...")
    # latent_images is (B, H, W, C), VAE expects (B, C, H, W)
    latents = latent_images.transpose((0, 3, 1, 2))  # (B, 4, 32, 32)
    latents = latents / 0.18215

    decoded = vae.apply(
        {"params": vae_params}, latents,
        return_dict=False, method=FlaxAutoencoderKL.decode
    )[0]  # (B, 3, 256, 256)

    # Convert to (B, H, W, C)
    images = decoded.transpose((0, 2, 3, 1))  # (B, 256, 256, 3)
    print(f"Decoded images shape: {images.shape}")

    # ---- 7. Save images ----
    images_uint8 = float_to_uint8(images)  # [-1, 1] -> [0, 255]

    for i in range(args.num_samples):
        img = Image.fromarray(np.array(images_uint8[i]))
        save_path = os.path.join(args.output_dir, f"sample_{i:04d}.png")
        img.save(save_path)
        print(f"  Saved {save_path}")

    # Save grid
    if args.save_grid and args.num_samples >= 4:
        grid_size = min(8, args.num_samples)
        grid = make_grid_visualization(images, grid=grid_size, max_bz=1, to_uint8=True)
        grid_img = Image.fromarray(np.array(grid[0]))
        grid_path = os.path.join(args.output_dir, "grid.png")
        grid_img.save(grid_path)
        print(f"  Saved grid: {grid_path}")

    print("Done!")


if __name__ == "__main__":
    main()
