# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------
import jax
import jax.numpy as jnp
from jax import random
from flax import linen as nn
from typing import Any
import math
from functools import partial
from models.timm_models import Attention, Mlp, PatchEmbed
from models.torch_models import TorchLinear, RMSNorm, TorchEmbedding
from models.attention import safe_split, unsqueeze

DiTLinear = partial(TorchLinear, weight_init="xavier_uniform", bias_init="zeros")
DiTAttention = partial(Attention, linear_layer=DiTLinear)
DiTMlp = partial(Mlp, linear_layer=DiTLinear)


#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    hidden_size: int
    frequency_embedding_size: int = 256

    def setup(self):
        frequency_embedding_size = self.frequency_embedding_size
        hidden_size = self.hidden_size
        self.mlp = nn.Sequential(
            [
                TorchLinear(
                    frequency_embedding_size,
                    hidden_size,
                    bias=True,
                    weight_init="0.02",
                    bias_init="zeros",
                ),
                nn.silu,
                TorchLinear(
                    hidden_size,
                    hidden_size,
                    bias=True,
                    weight_init="0.02",
                    bias_init="zeros",
                ),
            ]
        )

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = jnp.exp(
            -math.log(max_period)
            * jnp.arange(start=0, stop=half, dtype=jnp.float32)
            / half
        )
        args = t[:, None].astype(jnp.float32) * freqs[None]
        embedding = jnp.concat([jnp.cos(args), jnp.sin(args)], axis=-1)
        if dim % 2:
            embedding = jnp.concatenate(
                [embedding, jnp.zeros_like(embedding[:, :1])], axis=-1
            )
        return embedding

    def __call__(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """

    num_classes: int
    hidden_size: int

    def setup(self):
        num_classes = self.num_classes
        hidden_size = self.hidden_size
        self.embedding_table = TorchEmbedding(
            num_classes + 1, hidden_size
        )

    def __call__(self, labels):
        embeddings = self.embedding_table(labels)
        return embeddings

class InContextLayer(nn.Module):
    """
    A DiT block with in-context conditioning.
    """
    hidden_size: int
    mlp_ratio: float = 4.0
    rope: bool = False
    
    def setup(self):
        hidden_size = self.hidden_size; 

        self.norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.attn = DiTAttention(hidden_size, rope=self.rope)
        self.norm2 = RMSNorm(hidden_size, eps=1e-6)

        mlp_hidden_dim = int(hidden_size * self.mlp_ratio)
        approx_gelu = lambda: partial(nn.gelu, approximate=True)
        self.mlp = DiTMlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu)
    
    def __call__(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))

        return x

class InContextBlock(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """

    input_size: int = 32
    patch_size: int = 2
    in_channels: int = 4
    hidden_size: int = 1152
    depth: int = 28
    mlp_ratio: float = 4.0
    num_classes: int = 1000
    num_class_tokens: int = 16
    num_guidance_tokens: int = 16
    position_embed: str = 'sin' # 'rope'

    def setup(self):
        in_channels = self.in_channels
        self.out_channels = in_channels

        self.blocks = nn.Sequential(
            [
                InContextLayer(self.hidden_size, mlp_ratio=self.mlp_ratio, rope=self.position_embed=='rope')
                for _ in range(self.depth)
            ]
        )
        
        self.class_cond_tokens = self.param('class_cond_tokens', nn.initializers.normal(stddev=0.02),
                                           (self.num_class_tokens, self.hidden_size))
        self.guidance_tokens = self.param('guidance_tokens', nn.initializers.normal(stddev=0.02),
                                           (self.num_guidance_tokens, self.hidden_size))

        self.guidance_embedder = TimestepEmbedder(hidden_size=self.hidden_size)
        self.class_embedder = LabelEmbedder(self.num_classes, self.hidden_size)



    def __call__(self, x, y, guidance):
        """
        modified version from DiT.
        x: (B, T, C) input patchified image
        y: (B,) class labels
        ---
        return: (B, T, C)
        """
        c = self.class_embedder(y) # (B, C)
        c_tokens = self.class_cond_tokens + unsqueeze(c, 1) # (B, 16, C)
        guidance = self.guidance_embedder(guidance) # (B, C)
        g_tokens = self.guidance_tokens + unsqueeze(guidance, 1) # (B, 16, C)
        
        x = jnp.concatenate([x, c_tokens, g_tokens], axis=1)
        x = self.blocks(x)
        x = x[:,:-(self.num_class_tokens + self.num_guidance_tokens)] # remove class and guidance tokens
        return x

class InContextViT(nn.Module):
    img_size: int = 32
    out_channels: int = 4
    channels: int = 384 # hidden_channels
    patch_size: int = 2
    num_layers: int = 12
    num_blocks: int = 9
    num_classes: int = 1000
    dtype: Any = jnp.float32
    label_drop_rate: float = 0.1
    position_embed: str = 'sin' # 'rope'
    num_class_tokens: int = 16
    num_guidance_tokens: int = 16

    def setup(self):
        assert self.position_embed in ['sin', 'rope'], f'Unknown position embedding type: {self.position_embed}'
        self.blocks = [
            InContextBlock(
                input_size=self.img_size,
                patch_size=self.patch_size,
                in_channels=self.out_channels,
                hidden_size=self.channels,
                depth=self.num_layers,
                num_classes=self.num_classes,
                position_embed=self.position_embed,
                num_class_tokens=self.num_class_tokens,
                num_guidance_tokens=self.num_guidance_tokens,
            ) for _ in range(self.num_blocks)
        ]
        self.z_embedder = PatchEmbed(
            self.img_size, self.patch_size, self.out_channels, self.channels, bias=True
        )

        self.heads = [
            TorchLinear(self.channels, self.out_channels * self.patch_size ** 2, weight_init='zeros', bias_init='zeros') for _ in range(self.num_blocks)
        ]
    
    def unpatchify(self, x):
        B, T, C = x.shape
        x = x.reshape(B, self.img_size // self.patch_size, self.img_size // self.patch_size, self.patch_size, self.patch_size, self.out_channels)
        x = x.transpose(0, 1, 3, 2, 4, 5)
        x = x.reshape(B, self.img_size, self.img_size, self.out_channels)
        return x

    def preprocess(
        self,
        z: jnp.ndarray,
    ):
        z = self.unpatchify(z)
        z = self.z_embedder(z)
        return z
    
    def final_head(
        self, 
        x: jnp.ndarray
    ):
        x = self.heads[-1](x)
        x = self.unpatchify(x)
        return x

    def __call__(
        self,
        z: jnp.ndarray,
        y: jnp.ndarray | None = None,
        guidance: jnp.ndarray | None = None,
        rng = None,
    ):
        """
        used for biflow training.
        input: z, the output of the forward flow (prior space)
        Return: a sequence of output of biflow, from noise to image
        """
        B, T, C = z.shape
        rng, rng_used = safe_split(rng)

        z = self.preprocess(z)

        drop_id = (random.uniform(shape=(B,), key=rng_used) < self.label_drop_rate)
        y = jnp.where(drop_id, self.num_classes, y)
        guidance = jnp.where(y == self.num_classes, 0.0, guidance)

        y_null = jnp.ones_like(y, dtype=y.dtype) * self.num_classes
        guidance_null = jnp.zeros_like(guidance)

        zs = []
        hi = z
        
        for i in range(self.num_blocks):
            hi_cond = self.blocks[i](hi, y, guidance=guidance)

            hi_uncond = self.blocks[i](hi, y_null, guidance=guidance_null)
            hi_uncond = jax.lax.stop_gradient(hi_uncond)

            hi = (hi_cond + guidance[:, None, None] * hi_uncond) / (1 + guidance[:, None, None])

            zs.append(self.heads[i](hi))
        
        zs = jnp.stack(zs, axis=0)
        assert zs.shape == (self.num_blocks, B, T, C), f"zs shape: {zs.shape}, {B}, {T}, {C}"
        return zs
