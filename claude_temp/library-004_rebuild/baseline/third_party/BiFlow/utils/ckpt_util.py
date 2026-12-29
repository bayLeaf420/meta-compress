import os

import jax
from flax.training import checkpoints

from utils.logging_util import log_for_0


def _resolve_checkpoint_path(path: str) -> str:
    if not path:
        raise ValueError("checkpoint path must be provided")
    if os.path.isdir(path):
        ckpt = checkpoints.latest_checkpoint(path)
        if ckpt is None:
            if os.path.exists(path): return path
            raise RuntimeError(f"no checkpoint found under {path}")
        return ckpt
    raise RuntimeError(f"checkpoint does not exist: {path}")


def restore_checkpoint(state, path: str):
    ckpt_path = _resolve_checkpoint_path(path)
    return checkpoints.restore_checkpoint(ckpt_path, state)


def save_checkpoint(state, workdir: str, keep: int = 2):
    if not workdir:
        raise ValueError("workdir must be provided for checkpointing")
    os.makedirs(workdir, exist_ok=True)
    state = jax.device_get(jax.tree.map(lambda x: x[0], state))
    step = int(state.step)
    log_for_0('Saving checkpoint step %d.', step)
    checkpoints.save_checkpoint_multiprocess(workdir, state, step, keep=keep)