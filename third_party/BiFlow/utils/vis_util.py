import jax
import jax.numpy as jnp


def float_to_uint8(x):
    x = x * 0.5 + 0.5
    x = jnp.clip(x * 255, 0, 255).astype(jnp.uint8)
    x = jax.device_get(x)
    return x


def make_grid_visualization(vis, grid=8, max_bz=8, to_uint8=True):
    assert vis.ndim == 4
    n, h, w, c = vis.shape

    col = grid
    row = min(grid, n // col)
    if n % (col * row) != 0:
        n = col * row * max_bz
        vis = vis[:n]
        n, h, w, c = vis.shape # here, n should be large enough to exceed 512
    assert n % (col * row) == 0

    vis = vis.reshape((-1, col, row * h, w, c))
    vis = jnp.einsum("mlhwc->mhlwc", vis)
    vis = vis.reshape((-1, row * h, col * w, c))

    bz = min(vis.shape[0], max_bz)  # only visualize 64
    vis = vis[:bz]
    if to_uint8:
        return float_to_uint8(vis)
    return jax.device_get(vis)

def visualize_demo(batch_sample, nrow=4):
    n, c, h, w = batch_sample.shape
    assert n % nrow == 0, f'batch size {n} not divisible by nrow {nrow}'
    ncol = n // nrow
    vis = batch_sample.reshape((nrow, ncol, c, h, w))
    vis = jnp.einsum("nrchw->nhrwc", vis)
    vis = vis.reshape((nrow * h, ncol * w, c))
    return float_to_uint8(vis)