from typing import Any

from flax import linen as nn
import jax
import jax.numpy as jnp

from functools import partial

from models.attention import safe_split
from models.tarflow import (
    PermutationFlip,
    InContextMetaBlock,
    improvedTARFlow,
    reverse_block,
)
from models.reverse import InContextViT, InContextBlock

############################


class BiFlow(nn.Module):
    """BiFlow"""

    img_size: int
    out_channels: int
    patch_size: int
    num_blocks: int

    forward_num_layers: int
    reverse_num_layers: int
    forward_channels: int
    reverse_channels: int
    forward_pos_emb: str = "learned"
    reverse_pos_emb: str = "rope"
    num_class_tokens: int = 8
    num_guidance_tokens: int = 1

    num_classes: int = 1000
    dtype: Any = jnp.float32
    label_drop_rate: float = 0.1

    clip_range: float = None
    noise_level: float = 0.3
    norm_p: float = 0.0
    norm_eps: float = 0.001
    just_eval: bool = False

    lpips: bool = False
    convnext: bool = False
    lpips_weight: float = 1.0
    convnext_weight: float = 1.0
    forward_name: None | str = None

    def setup(self):
        self.forward_model = improvedTARFlow(
            img_size=self.img_size,
            out_channels=self.out_channels,
            channels=self.forward_channels,
            patch_size=self.patch_size,
            num_layers=self.forward_num_layers,
            num_blocks=self.num_blocks,
            num_classes=self.num_classes,
            dtype=self.dtype,
            clip_range=self.clip_range,
            position_embed=self.forward_pos_emb,
        )

        reverse_fn = partial(
            InContextViT,
            img_size=self.img_size,
            out_channels=self.out_channels,
            channels=self.reverse_channels,
            patch_size=self.patch_size,
            num_layers=self.reverse_num_layers,
            num_blocks=self.num_blocks + 1,
            num_classes=self.num_classes,
            dtype=self.dtype,
            label_drop_rate=self.label_drop_rate,
            position_embed=self.reverse_pos_emb,
            num_class_tokens=self.num_class_tokens,
            num_guidance_tokens=self.num_guidance_tokens,
        )
        self.reverse_model = reverse_fn(name="reverse_model")
        self.reverse_model_ema = reverse_fn(name="reverse_model_ema")

    def patchify(self, x):
        B, H, W, C = x.shape
        assert C == self.out_channels, "input must be RGB image"
        x = x.reshape(
            B,
            H // self.patch_size,
            self.patch_size,
            W // self.patch_size,
            self.patch_size,
            C,
        )
        x = x.transpose(0, 1, 3, 2, 4, 5)
        patch_num = self.img_size // self.patch_size
        num_patches = patch_num**2
        x = x.reshape(B, num_patches, self.patch_size * self.patch_size * C)
        return x

    def unpatchify(self, x):
        B, T, C = x.shape
        x = x.reshape(
            B,
            self.img_size // self.patch_size,
            self.img_size // self.patch_size,
            self.patch_size,
            self.patch_size,
            self.out_channels,
        )
        x = x.transpose(0, 1, 3, 2, 4, 5)
        x = x.reshape(B, self.img_size, self.img_size, self.out_channels)
        return x

    def preprocess(
        self,
        x: jnp.ndarray,
        ema: bool = True,
    ):
        return jax.lax.cond(
            ema,
            lambda: self.reverse_model_ema.preprocess(x),
            lambda: self.reverse_model.preprocess(x),
        )

    def final_head(
        self,
        x: jnp.ndarray,
        ema: bool = True,
    ):
        # used for generation
        return jax.lax.cond(
            ema,
            lambda: self.reverse_model_ema.final_head(x),
            lambda: self.reverse_model.final_head(x),
        )

    def initialize(
        self,
        x: jnp.ndarray,
        y: jnp.ndarray | None = None,
    ):
        if not self.just_eval:
            self.forward_model(x, y)
        x = self.patchify(x)  # [B, T, C]
        self.reverse_model(x, y, y, rng=jax.random.PRNGKey(0))
        self.reverse_model_ema(x, y, y, rng=jax.random.PRNGKey(0))

    def adp_wgt(self, loss: jnp.ndarray, p: float):
        adp_wt = (loss + self.norm_eps) ** p
        loss = loss / jax.lax.stop_gradient(adp_wt)
        return jnp.mean(loss)

    def __call__(
        self,
        x: jnp.ndarray,
        y: jnp.ndarray | None = None,
        raw_image: jnp.ndarray | None = None,
        aux_fn=None,
    ):
        """
        Reverse Model Train step.
        """
        rng = self.make_rng("dropout")
        rng, rng_2 = safe_split(rng)
        rng, rng_3 = safe_split(rng)
        rng, rng_4 = safe_split(rng)

        noise = jax.random.normal(rng_3, x.shape)
        guidance = jax.random.uniform(rng_4, shape=y.shape, minval=0.0, maxval=0.5)
        x_tilde = x + self.noise_level * noise

        xs, z = self.forward_model(x_tilde, y)

        x = self.patchify(x)[None, :, :, :]  # [B, T, C]
        xs = jnp.concatenate([xs, x], axis=0)

        zs = self.reverse_model(z, y, guidance, rng=rng_2)
        x_prime = self.unpatchify(zs[-1])  # (B, H, W, C)

        loss = jnp.mean((xs - zs) ** 2, axis=(0, 2, 3))  # (num_blocks, B)

        lpips, convnext_dist, loss_dict = aux_fn(x_prime, raw_image)

        loss = self.adp_wgt(loss, self.norm_p)
        lpips = self.adp_wgt(lpips, self.norm_p)
        convnext_dist = self.adp_wgt(convnext_dist, self.norm_p)

        loss = loss + self.lpips_weight * lpips + self.convnext_weight * convnext_dist

        loss_dict["loss"] = loss

        return loss, loss_dict

    def learned_inverse(
        self,
        x: jnp.ndarray,
        y: jnp.ndarray | None = None,
        guidance: float | jnp.ndarray = 0.0,
        ema: bool = True,
    ):
        assert ema
        x = self.reverse_model_ema.preprocess(x)

        guidance = (
            guidance
            if isinstance(guidance, jnp.ndarray)
            else jnp.ones((x.shape[0],), dtype=x.dtype) * guidance
        )

        for i in range(self.num_blocks + 1):
            block = self.reverse_model_ema.blocks[i]
            guidance_i = jnp.ones_like(y, dtype=x.dtype) * guidance[i]
            x = block(x, y, guidance_i)

        x = self.reverse_model_ema.final_head(x)
        return x


def explicit_inverse(
    params,
    biflow: BiFlow,
    x: jnp.ndarray,
    y: jnp.ndarray | None = None,
    guidance: float = 0,
):
    """
    used for forward generation.
    """

    patch_num = biflow.img_size // biflow.patch_size
    num_patches = patch_num**2
    in_channels = biflow.out_channels * biflow.patch_size * biflow.patch_size

    block = InContextMetaBlock(
        in_channels=in_channels,
        channels=biflow.forward_channels,
        num_patches=num_patches,
        num_layers=biflow.forward_num_layers,
        num_classes=biflow.num_classes,
        permutation=PermutationFlip(i % 2 == 1),
        clip_range=biflow.clip_range,
    )

    for i in range(biflow.num_blocks - 1, -1, -1):
        block_param = params["params"]["forward_model"][f"blocks_{i}"]
        x = reverse_block({"params": block_param}, block, x, y, guidance=guidance)

    x = biflow.unpatchify(x)

    return x


def learned_inverse(
    params,
    biflow: BiFlow,
    x: jnp.ndarray,
    y: jnp.ndarray | None = None,
    guidance: float | jnp.ndarray = 0.0,
    ema: bool = True,
):

    x = biflow.apply(params, x, ema, method=biflow.preprocess)

    guidance = (
        guidance
        if isinstance(guidance, jnp.ndarray)
        else jnp.ones((x.shape[0],), dtype=x.dtype) * guidance
    )

    block = InContextBlock(
        input_size=biflow.img_size,
        patch_size=biflow.patch_size,
        in_channels=biflow.out_channels,
        hidden_size=biflow.reverse_channels,
        depth=biflow.reverse_num_layers,
        num_classes=biflow.num_classes,
        position_embed=biflow.reverse_pos_emb,
        num_class_tokens=biflow.num_class_tokens,
        num_guidance_tokens=biflow.num_guidance_tokens,
    )

    for i in range(biflow.num_blocks + 1):

        def get_reverse_model_param():
            return params["params"]["reverse_model"][f"blocks_{i}"]

        def get_reverse_model_ema_param():
            return params["params"]["reverse_model_ema"][f"blocks_{i}"]

        block_param = jax.lax.cond(
            ema, get_reverse_model_ema_param, get_reverse_model_param
        )

        guidance_i = jnp.ones_like(y, dtype=x.dtype) * guidance[i]

        x = block.apply({"params": block_param}, x, y, guidance_i)

    x = biflow.apply(params, x, ema, method=biflow.final_head)

    return x


# move this out from model for JAX compilation
def generate(params, model: BiFlow, rng, n_sample, guidance, ema=True, sample_idx=None):
    """
    Generate samples from the model.
    """

    num_patches = (model.img_size // model.patch_size) ** 2
    in_channels = model.out_channels * model.patch_size ** 2
    x_shape = (n_sample, num_patches, in_channels)

    rng, rng_1, rng_2 = jax.random.split(rng, 3)

    z = jax.random.normal(rng_1, x_shape, dtype=model.dtype)

    if sample_idx is not None:
        all_y = jnp.arange(n_sample, dtype=jnp.int32)
        y = all_y + sample_idx * n_sample
        y = y % model.num_classes
    else:
        y = jax.random.randint(rng_2, (n_sample,), 0, model.num_classes)

    x = learned_inverse(params, model, z, y, guidance=guidance, ema=ema)

    return x


iTARFlow_B_2 = partial(
    improvedTARFlow, 
    channels=384, 
    patch_size=2, 
    num_layers=8, 
    num_blocks=8
)

iTARFlow_M_2 = partial(
    improvedTARFlow, 
    channels=512, 
    patch_size=2, 
    num_layers=9, 
    num_blocks=10
)

iTARFlow_L_2 = partial(
    improvedTARFlow, 
    channels=576, 
    patch_size=2, 
    num_layers=9, 
    num_blocks=12
)

iTARFlow_XL_2 = partial(
    improvedTARFlow, 
    channels=640, 
    patch_size=2, 
    num_layers=9, 
    num_blocks=15
)

BiFlow_B_2 = partial(
    BiFlow,
    img_size=32,
    out_channels=4,
    forward_channels=384,
    patch_size=2,
    forward_num_layers=8,
    num_blocks=8,
    reverse_channels=384,
    reverse_num_layers=8,
    reverse_pos_emb="rope",
    forward_pos_emb="learned",
)
