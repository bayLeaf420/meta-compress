import ml_collections
import optax

def create_learning_rate_fn(
    training_config: ml_collections.ConfigDict,
    base_learning_rate: float,
    steps_per_epoch: int,
):
    """
    Create learning rate schedule.
    """
    warmup_fn = optax.linear_schedule(
        init_value=1e-6,
        end_value=training_config.learning_rate,
        transition_steps=training_config.warmup_steps,
    )
    if training_config.lr_schedule in ['cosine', 'cos']:
        total_steps = training_config.num_epochs * steps_per_epoch
        cosine_steps = max(total_steps - training_config.warmup_steps, 1)
        schedule_fn = optax.cosine_decay_schedule(
            init_value=training_config.learning_rate,
            decay_steps=cosine_steps,
            alpha=1e-6,
    )
    elif training_config.lr_schedule == "const":
        schedule_fn = optax.constant_schedule(value=training_config.learning_rate)
    else:
        raise NotImplementedError
    schedule_fn = optax.join_schedules(
        schedules=[warmup_fn, schedule_fn],
        boundaries=[training_config.warmup_steps],
    )
    return schedule_fn
