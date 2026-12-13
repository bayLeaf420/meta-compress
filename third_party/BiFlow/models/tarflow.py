from typing import Any

from flax import linen as nn
import jax
import jax.numpy as jnp

from models.torch_models import torch_linear, TorchLinear
from models.attention import *

class PermutationFlip:
    """Permutation and flip for images."""

    def __init__(self, flip: bool = True):
        self.flip = flip

    def __call__(self, x: jnp.ndarray):
        # inverse: legacy, not used.
        if self.flip:
            x = jnp.flip(x, axis=1)
        return x
    
class InContextLayer(nn.Module):
    """
    A DiT block with in-context conditioning.
    """
    channels: int
    dtype: Any = jnp.float32
    
    def setup(self):
        self.norm1 = nn.LayerNorm(use_bias=False, use_scale=False, dtype=self.dtype)
        self.attn = ConditionalAttention(in_channels=self.channels, dtype=self.dtype)
        self.norm2 = nn.LayerNorm(use_bias=False, use_scale=False, dtype=self.dtype)
        self.mlp = MLP(out_channels=self.channels, dtype=self.dtype)
    
    def __call__(self, 
                x: jnp.ndarray, 
                c: jnp.ndarray,
                k_cache: dict | None = None,
                v_cache: dict | None = None,
                mask: jnp.ndarray | None = None, # (T, T)
                which_cache: str = 'cond', 
                train: bool = True,
        ):
        c = c.reshape(-1, 1, self.channels)
        
        attn, k_cache, v_cache = self.attn(x, mask, c, k_cache=k_cache, v_cache=v_cache, which_cache=which_cache, train=train)
        x = x + attn
        
        x = x + self.mlp(self.norm2(x))

        return x, k_cache, v_cache

class FinalLayer(nn.Module):
    """
    The final layer of MetaBlock.
    """

    hidden_dim: int
    out_channels: int
    dtype: Any = jnp.float32

    def setup(self):
        hidden_dim = self.hidden_dim
        self.norm_final = nn.LayerNorm(use_bias=False, use_scale=False, dtype=self.dtype)

        self.proj_out = nn.Dense(
            features=2*self.out_channels, # for mu and alpha
            dtype=self.dtype, 
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros
        )

        self.adaLN_modulation = nn.Sequential(
            [
                nn.silu,
                TorchLinear(
                    hidden_dim,
                    2 * hidden_dim,
                    bias=True,
                    weight_init="zeros",
                    bias_init="zeros",
                ),
            ]
        )

    def __call__(self, x, c):
        shift, scale = jnp.split(self.adaLN_modulation(c), 2, axis=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.proj_out(x)
        return x

class InContextMetaBlock(nn.Module):
    """Meta block."""

    in_channels: int
    channels: int
    num_patches: int
    num_layers: int
    num_classes: int
    permutation: PermutationFlip
    dtype: Any = jnp.float32
    clip_range: float = None
    
    def setup(self):
        self.proj_in = torch_linear(features=self.channels, dtype=self.dtype)

        self.pos_embedding = self.param('pos_embedding',
                                        nn.initializers.normal(stddev=0.02),
                                        (1, self.num_patches, self.channels))
        self.class_embedding = self.param('class_embedding',
                                nn.initializers.normal(stddev=0.02),
                                (self.num_classes, self.channels))
        
        self.blocks = [InContextLayer(channels=self.channels, dtype=self.dtype) for _ in range(self.num_layers)]
        
        self.proj_out = FinalLayer(hidden_dim=self.channels, out_channels=self.in_channels, dtype=self.dtype)
        self.attn_mask = lambda: jnp.tril(jnp.ones((self.num_patches, self.num_patches), dtype=jnp.bool))
        
    def __call__(self, 
                x: jnp.ndarray, 
                y: jnp.ndarray | None = None,
                train: bool = True,
            ):
        """
        Args:
            x: [B, T, C]
            y: [B]
            train: bool
        """
        x_in = self.permutation(x)
        x = self.proj_in(x_in)
        x = x + self.permutation(self.pos_embedding) # [B, T, C]
            
        mask = (y < 0).astype(jnp.float32).reshape(-1, 1)
        c = (1 - mask) * self.class_embedding[y] + mask * self.class_embedding.mean(axis=0)

        for block in self.blocks:
            x, _, _ = block(x, c, mask=self.attn_mask(), train=train)
        
        x = self.proj_out(x, c) # [B, T, 2*C]
        x = jnp.concatenate([jnp.zeros_like(x[:, :1]), x[:, :-1]], axis=1)

        x = jnp.clip(x, -self.clip_range, self.clip_range)
        alpha, mu = jnp.split(x, 2, axis=-1)
            
        x_new = (x_in - mu) * jnp.exp(-alpha) # [B, T, C_in]
        log_jacob = - alpha.mean(axis=(1, 2))
        
        x_new = self.permutation(x_new)
        return x_new, log_jacob, alpha, mu

    def reverse_step(
        self, 
        x: jnp.ndarray, 
        i: int,
        y: jnp.ndarray | None = None, 
        k_cache: dict | None = None,
        v_cache: dict | None = None,
        which_cache: str = 'cond', 
    ):
        """
        Args:
            x: [B, T, C]
            y: [B]
            which_cache: str
        """
        B, T, C = x.shape
        x_in = jax.lax.dynamic_slice(x, (0, i, 0), (x.shape[0], 1, x.shape[2]))
        assert x_in.shape == (B, 1, C)
        x = self.proj_in(x_in)

        pos_embed = self.permutation(self.pos_embedding)
        x = x + jax.lax.dynamic_slice(pos_embed, (0, i, 0), (pos_embed.shape[0], 1, pos_embed.shape[2]))
        
        if y is not None:
            c = self.class_embedding[y]
        else:
            c = self.class_embedding.mean(axis=0).reshape(1, -1).repeat(B, axis=0)
        
        for bi, block in enumerate(self.blocks):
            mask = self.attn_mask()
            mask = jax.lax.dynamic_slice(mask, (i, 0), (1, mask.shape[1]))
            x, k_cache[bi], v_cache[bi] = block(x, c, k_cache=k_cache[bi], v_cache=v_cache[bi], which_cache=which_cache, train=False, mask=mask)
        
        x = self.proj_out(x, c) # [B, 1, 2*C]
        x = jnp.clip(x, -self.clip_range, self.clip_range)
        alpha, mu = jnp.split(x, 2, axis=-1)

        return alpha, mu, k_cache, v_cache # [B, C_in]

class improvedTARFlow(nn.Module):
    """Normalizing flow."""
    
    img_size: int = 32
    out_channels: int = 4
    channels: int = 384
    patch_size: int = 2
    num_layers: int = 8
    num_blocks: int = 8
    num_classes: int = 1000
    dtype: Any = jnp.float32
    clip_range: float = 1.0
    position_embed: str = 'learned'
    
    def setup(self):
        patch_num = self.img_size // self.patch_size
        self.num_patches = patch_num ** 2
        in_channels = self.out_channels * self.patch_size * self.patch_size
        assert self.patch_size * patch_num == self.img_size, "img_size must be divisible by num_patches"
                
        self.blocks = [
            InContextMetaBlock(
                in_channels=in_channels, 
                channels=self.channels, 
                num_patches=self.num_patches, 
                num_layers=self.num_layers, 
                num_classes=self.num_classes, 
                permutation=PermutationFlip(i % 2 == 1),
                clip_range=self.clip_range,
            ) for i in range(self.num_blocks)
        ]
        
    def patchify(self, x):
        B, H, W, C = x.shape
        assert C == self.out_channels, "input must be RGB image"
        x = x.reshape(B, H // self.patch_size, self.patch_size, W // self.patch_size, self.patch_size, C)
        x = x.transpose(0, 1, 3, 2, 4, 5)
        x = x.reshape(B, self.num_patches, self.patch_size * self.patch_size * C)
        return x

    def initialize(self,
                x: jnp.ndarray, 
                y: jnp.ndarray | None = None, 
        ):
        self.__call__(x, y)
        
    def __call__(self, 
                x: jnp.ndarray, 
                y: jnp.ndarray | None = None, 
        ):
        """
        Args:
            x: [B, H, W, C]
            y: [B]
        """
        x = self.patchify(x)  # [B, T, C]
        xs = [x]

        for block in self.blocks:
            x, _, _, _ = block(x, y)
            xs.append(x)
    
        xs = jnp.flip(jnp.stack(xs[:-1], axis=0), axis=0)
        xs = jax.lax.stop_gradient(xs)
        x = jax.lax.stop_gradient(x)

        return xs, x

def reverse_block(
    params,
    block: InContextMetaBlock, 
    x: jnp.ndarray, 
    y: jnp.ndarray | None = None,
    guidance: float = 0,
    ):
    """
    Args:
        x: [B, T, C]
        y: [B]
    reverse: (x-mu) * exp(-alpha)
    """
    x = block.permutation(x)
    B, T, C = x.shape

    num_heads = max(1, block.channels // 64)
    head_dim = block.channels // num_heads
    k_cache, v_cache = [{'cond': jnp.full((B, T, num_heads, head_dim), fill_value=jnp.nan), 'uncond': jnp.full((B, T, num_heads, head_dim), fill_value=jnp.nan), "idx": 0} for _ in range(block.num_layers)], [{'cond': jnp.full((B, T, num_heads, head_dim), fill_value=1e8), 'uncond': jnp.full((B, T, num_heads, head_dim), fill_value=1e8), "idx": 0} for _ in range(block.num_layers)]
    
    assert T == block.num_patches
    
    # loop over num_tokens.
    def step_fn(i, vals):
        x_step, k_cache_step, v_cache_step = vals
        for obj in k_cache_step + v_cache_step:
            obj['idx'] = i
        alpha_i, mu_i, k_cache_step, v_cache_step = block.apply(params, x=x_step, i=i, y=y, k_cache=k_cache_step, v_cache=v_cache_step, which_cache='cond', method=block.reverse_step)
        
        alpha_i_uncond, mu_i_uncond, k_cache_step, v_cache_step = block.apply(params, x=x_step, i=i, y=None, k_cache=k_cache_step, v_cache=v_cache_step, which_cache='uncond', method=block.reverse_step)
        
        alpha_i = (1 + guidance * (i+1) / (T - 1)) * alpha_i - guidance * (i+1) / (T - 1) * alpha_i_uncond
        mu_i = (1 + guidance * (i+1) / (T - 1)) * mu_i - guidance * (i+1) / (T - 1) * mu_i_uncond
        
        x_sliced = jax.lax.dynamic_slice(x_step, (0, i+1, 0), (x_step.shape[0], 1, x_step.shape[2]))
        assert x_sliced.shape == (B, 1, C)
        val = x_sliced * jnp.exp(alpha_i.astype(jnp.float32)) + mu_i
        x_step = jax.lax.dynamic_update_slice(x_step, val, (0, i+1, 0))
        return x_step, k_cache_step, v_cache_step
    
    x, _, _ = jax.lax.fori_loop(0, T-1, step_fn, (x, k_cache, v_cache))
    return block.permutation(x)