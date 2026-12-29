import jax
import jax.numpy as jnp
from flax import linen as nn

def rotate_half(x: jnp.ndarray):
    D = x.shape[-1]
    x = x.reshape(*x.shape[:-1], D // 2, 2)
    x1, x2 = x[..., 0], x[..., 1]
    x = jnp.concatenate([-x2, x1], axis=-1)
    return x

def rope(dim, T, idx=None):
    freqs = 1. / (10000 ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
    t = jnp.arange(T, dtype=jnp.float32)
    freqs = jnp.einsum('i,j->ij', t, freqs)[..., None] # (T, D/2, 1)
    freqs = jnp.tile(freqs, (1, 1, 2)).reshape(T, dim) # (T, D)
    # for 2D embedding
    freqs = jnp.concatenate([jnp.tile(freqs[:, None, :], (1, T, 1)), jnp.tile(freqs[None, :, :], (T, 1, 1))], axis=-1)  # (T, T, 2D)
    sin = jnp.sin(freqs).reshape(1, -1, 1, 2 * dim)
    cos = jnp.cos(freqs).reshape(1, -1, 1, 2 * dim)
    if idx is not None:
        sin = jax.lax.dynamic_slice(sin, (0, idx, 0, 0), (1, 1, 1, 2 * dim))
        cos = jax.lax.dynamic_slice(cos, (0, idx, 0, 0), (1, 1, 1, 2 * dim))
    return sin, cos # (1, T, 1, D)

class RoPE(nn.Module):
    '''
    Embeds scalar timesteps into vector representations.
    '''
    hidden_size: int
    sequence_len: int

    def setup(self): pass

    def __call__(self, x, idx=None):
        if idx is not None: assert x.shape[1] == 1
        sin, cos = rope(dim=self.hidden_size, T=self.sequence_len, idx=idx)
        sin = sin.squeeze(2)[:, None, None, :, :]
        cos = cos.squeeze(2)[:, None, None, :, :]
        return x * cos + rotate_half(x) * sin


class PatchEmbed(nn.Module):
    input_size: int
    initial_patch_size: int
    in_channels: int
    hidden_size: int
    bias: bool = True

    def setup(self):
        self.patch_size = (self.initial_patch_size, self.initial_patch_size)
        self.img_size = self.input_size
        self.img_size, self.grid_size, self.num_patches = self._init_img_size(
            self.img_size
        )

        self.proj = nn.Conv(
            self.hidden_size,
            kernel_size=self.patch_size,
            strides=self.patch_size,
            use_bias=self.bias,
            kernel_init=nn.initializers.xavier_uniform(in_axis=(0, 1, 2), out_axis=-1),
            bias_init=nn.initializers.zeros,
        )

    def _init_img_size(self, img_size: int):
        assert self.patch_size
        img_size = (img_size, img_size)
        grid_size = tuple([s // p for s, p in zip(img_size, self.patch_size)])
        num_patches = grid_size[0] * grid_size[1]
        return img_size, grid_size, num_patches

    def __call__(self, x):
        B, H, W, C = x.shape  # (2, 32, 32, 4)
        assert C < 7, "likely you miss the transpose, get x.shape = {}".format(x.shape)
        assert (
            H == self.img_size[0] and W == self.img_size[1]
        ), "input size does not match, input size is {}, but self.shape is {}".format(
            (H, W), self.img_size
        )
        x = self.proj(x)  # (B, H/p, W/p, hidden_c)
        x = x.reshape(B, -1, x.shape[3])  # NHWC -> NLC
        return x


class Attention(nn.Module):
    dim: int
    linear_layer: nn.Module
    rope: bool = False

    def setup(self):
        self.head_dim = 64
        self.scale = self.head_dim ** -0.5

        self.qkv = self.linear_layer(self.dim, self.dim * 3, bias=True)
        self.proj = self.linear_layer(self.dim, self.dim, bias=True)

        if self.rope: 
            self.pe = RoPE(hidden_size=self.head_dim // 2, sequence_len=16)

    def __call__(self, x):
        num_heads = max(1, x.shape[-1] // 64)

        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, num_heads, self.head_dim)
            .transpose(2, 0, 3, 1, 4)
        )  # 3, B, num_heads, N, head_dim

        q, k, v = jnp.split(qkv, 3, axis=0)

        if self.rope:
            q = jnp.concatenate([self.pe(q[:, :, :, :256]), q[:, :, :, 256:]], axis=3) # deal with c
            k = jnp.concatenate([self.pe(k[:, :, :, :256]), k[:, :, :, 256:]], axis=3)

        q = q * self.scale
        attn = q @ k.transpose(0, 1, 2, 4, 3)  # 1, B, num_heads, i, j
        attn = jax.nn.softmax(attn, axis=-1)
        x = attn @ v

        x = x[0].transpose(0, 2, 1, 3).reshape(B, N, C)
        x = self.proj(x)
        return x

class Mlp(nn.Module):
    in_features: int
    hidden_features: int
    act_layer: nn.Module
    linear_layer: nn.Module

    def setup(self):
        in_features = self.in_features
        hidden_features = self.hidden_features

        self.fc1 = self.linear_layer(in_features, hidden_features, bias=True)
        self.act = self.act_layer()
        self.fc2 = self.linear_layer(hidden_features, in_features, bias=True)

    def __call__(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x
