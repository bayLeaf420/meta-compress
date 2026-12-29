from typing import Any

from flax import linen as nn
import jax
import jax.numpy as jnp

from models.torch_models import torch_linear

def unsqueeze(t, dim):
    return jnp.expand_dims(t, axis=dim)

def modulate(x, shift, scale):
    """do an affine transformation on x"""
    return x * (1 + unsqueeze(scale, 1)) + unsqueeze(shift, 1)

def safe_split(rng):
    if rng is None:
        return None, None
    else:
        return jax.random.split(rng)

def attention(q, k, v, mask, dtype=jnp.float32):
    """
    Compute the attention weights and output.
    sanity check with nn.dot_product_attention
    qkv shape: [B, T, num_head, head_dim]
    """
    head_dim = q.shape[-1]
    q = q / jnp.sqrt(head_dim).astype(dtype)
    dot_product = jnp.einsum('...qhd, ...khd->...hqk', q, k)

    # deal with mask
    big_neg = jnp.finfo(dtype).min # to avoid -inf
    dot_product = jnp.where(mask, dot_product, big_neg)
    
    attn_weights = nn.softmax(dot_product, axis=-1).astype(dtype)
    
    # Compute the output
    output = jnp.einsum('...hqk,...khd->...qhd', attn_weights, v)
    
    return output
    
class ConditionalAttention(nn.Module):
    """Attention mechanism."""

    in_channels: int
    dtype: Any = jnp.float32
    
    def setup(self):
        self.num_heads = max(1, self.in_channels // 64)

        self.head_dim = self.in_channels // self.num_heads
        assert self.head_dim * self.num_heads == self.in_channels, 'in_channels must be divisible by num_heads'

        self.qkv = torch_linear(features=3 * self.in_channels, dtype=self.dtype)
        self.proj = torch_linear(features=self.in_channels, dtype=self.dtype)
        self.norm = nn.LayerNorm(dtype=self.dtype)
        
    def __call__(self, 
                 x: jnp.ndarray,
                 mask, 
                 c: jnp.ndarray,
                 k_cache: dict | None = None, 
                 v_cache: dict | None = None, 
                 which_cache: str = 'cond', 
                 train: bool = True,
                ):

        num_heads = self.num_heads
        
        assert c is not None, 'c must be provided for ConditionalAttention'
        assert mask is not None, 'this KV cache impl. is different and require attn mask'
        B, T, C = x.shape
        B_c, T_c, C_c = c.shape
        assert C == C_c and B == B_c, "x and c must have the same number of channels and batch size"

        x = jnp.concatenate([x,c], axis=1)
        x = self.norm(x.astype(self.dtype))
        qkv = self.qkv(x) # [B, T, 3 * C]
        q, k, v = jnp.split(qkv, 3, axis=-1)

        q = q.reshape(B, T+T_c, num_heads, self.head_dim)
        k = k.reshape(B, T+T_c, num_heads, self.head_dim)
        v = v.reshape(B, T+T_c, num_heads, self.head_dim) # [B, T, H, D]
        q = q[:, :-T_c]
        
        if train:
            assert k_cache is None and v_cache is None, 'k_cache and v_cache must be None during training'
        else:
            k_c, v_c = k[:, -T_c:], v[:, -T_c:]
            k, v = k[:, :-T_c], v[:, :-T_c]
            k_idx = k_cache["idx"]
            v_idx = v_cache["idx"]
            k = jax.lax.dynamic_update_slice(k_cache[which_cache], k, (0, k_idx, 0, 0))
            v = jax.lax.dynamic_update_slice(v_cache[which_cache], v, (0, v_idx, 0, 0))
            k_cache[which_cache] = k
            v_cache[which_cache] = v
            k = jnp.concatenate([k, k_c], axis=1)  # append the class token key
            v = jnp.concatenate([v, v_c], axis=1)

        mask = jnp.concatenate([mask, jnp.ones((mask.shape[0], T_c), dtype=mask.dtype)], axis=1)

        attn = attention(q, k, v, mask=mask, dtype=self.dtype).reshape(B, T, C)

        attn = self.proj(attn) # [B, T, C]

        return attn, k_cache, v_cache

class MLP(nn.Module):
    """MLP."""

    # in_channels: int
    out_channels: int
    dtype: Any = jnp.float32

    def setup(self):
        self.norm = nn.LayerNorm(dtype=self.dtype)
        self.net1 = torch_linear(features=4*self.out_channels, dtype=self.dtype)
        self.net2 = torch_linear(features=self.out_channels, dtype=self.dtype)

    def __call__(self, x: jnp.ndarray):

        x = self.norm(x.astype(self.dtype))
        x = self.net1(x)

        x = jax.nn.gelu(x, approximate=False)
        x = self.net2(x)

        return x