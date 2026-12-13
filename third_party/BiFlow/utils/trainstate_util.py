from typing import Any

import jax
import ml_collections
import optax
from flax.training import train_state
from functools import partial
from jax import lax
import jax.numpy as jnp
from models.biflow import BiFlow
from utils.logging_util import log_for_0
from utils.info_util import print_params
from utils.frozen_util import extract_trainable_parameters

def write_back_params(original_params, updated_params):
    """ Recursively merge updated_params back into original_params. """
    def update(orig, updates):
        if isinstance(orig, dict):
            for key, val in updates.items():
                if key in orig:
                    orig[key] = update(orig[key], val)
        else:
            orig = updates
        return orig

    return update(original_params, updated_params)


class TrainState(train_state.TrainState):
  batch_stats: Any

  def apply_gradients(self, *, grads, params, **kwargs):
    grads_with_opt = grads
    params_with_opt = params

    updates, new_opt_state = self.tx.update(
      grads_with_opt, self.opt_state, params_with_opt
    )
    new_params_with_opt = optax.apply_updates(params_with_opt, updates)

    new_params = write_back_params(self.params, new_params_with_opt)
    assert jax.tree.structure(new_params) == jax.tree.structure(self.params)

    return self.replace(
      step=self.step + 1,
      params=new_params,
      opt_state=new_opt_state,
      **kwargs,
    )

class ForwardTrainState(train_state.TrainState):
    batch_stats: Any
    ema_params: Any

def create_model(*, model_cls, half_precision, num_classes, **kwargs):
    """
    Create a model using the given model class.
    """
    platform = jax.local_devices()[0].platform
    if half_precision:
        if platform == "tpu":
            model_dtype = jnp.bfloat16
        else:
            model_dtype = jnp.float16
    else:
        model_dtype = jnp.float32
    return model_cls(num_classes=num_classes, dtype=model_dtype, **kwargs)

def initialized(key, model: BiFlow):
    """
    Initialize the model, and return the model parameters.
    """
    fake_bz = 2
    input_shape = (fake_bz, 32, 32, 4)
    label_shape = (fake_bz,)

    @jax.jit
    def init(*args, **kwargs):
        return model.init(*args, **kwargs, method="initialize")

    log_for_0("Initializing params...")
    variables = init(
        {"params": key, "gen": key, "dropout": key},
        x=jnp.ones(input_shape, model.dtype),
        y=jnp.ones(label_shape, jnp.int32),
    )
    if "batch_stats" not in variables:
        variables["batch_stats"] = {}
    log_for_0("Initializing params done.")
    return variables["params"], variables["batch_stats"]

def get_trainable(params):
    if 'reverse_model' not in params.keys():
        return params, None

    trainable_prefixes = ['reverse_model/']
    trainable_params, frozen_params = extract_trainable_parameters(params, trainable_prefixes)

    # sanity check
    assert frozenset(frozen_params.keys()) == frozenset(['reverse_model_ema', 'forward_model'])
    assert jax.tree.structure(trainable_params['reverse_model']) == jax.tree.structure(frozen_params['reverse_model_ema'])

    return trainable_params, frozen_params

def create_train_state(
    rng, config: ml_collections.ConfigDict, model, learning_rate_fn = None, forward: bool = False
):
    """
    Create initial training state.
    """

    params, batch_stats = initialized(rng, model)

    # overwrite the ema net initialization
    assert batch_stats == {}  # we don't handle this in ema

    log_for_0("Info of model params:")
    log_for_0(params, logging_fn=print_params)

    if config.just_evaluate:
        state = TrainState(
            step=0,
            apply_fn=model.apply,
            params=params,
            tx=None,
            opt_state=None,
            batch_stats={},
        )
        return state

    if config.training.optimizer == "sgd":
        assert False
    elif config.training.optimizer == "adamw":
        log_for_0(f"Using AdamW with wd {config.training.weight_decay}")
        tx = optax.adamw(
            learning_rate=learning_rate_fn,
            b1=config.training.adam_b1,
            b2=config.training.adam_b2,
            weight_decay=config.training.weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.training.optimizer}")

    if forward:
        ema_params = jax.tree.map(lambda x: jnp.array(x), params)
        state = ForwardTrainState.create(
            apply_fn=model.apply,
            params=params,
            tx=tx,
            batch_stats={},
            ema_params=ema_params,
        )
    else:
        params['reverse_model_ema'] = jax.tree.map(lambda x: jnp.array(x), params['reverse_model'])
        trainable_params, _ = get_trainable(params)
        state = TrainState(
            step=0,
            apply_fn=model.apply,
            params=params,
            tx=tx,
            opt_state=tx.init(trainable_params),
            batch_stats={},
        )
    return state

@partial(jax.pmap, axis_name="x")
def cross_replica_mean(x):
    """
    Compute an average of a variable across workers.
    """
    return lax.pmean(x, "x")

def sync_batch_stats(state: TrainState):
    """Sync the batch statistics across replicas."""
    # Each device has its own version of the running average batch statistics and
    # we sync them before evaluation.
    if state.batch_stats == {} or all(not v for v in state.batch_stats.values()):
        return state
    return state.replace(batch_stats=cross_replica_mean(state.batch_stats))
