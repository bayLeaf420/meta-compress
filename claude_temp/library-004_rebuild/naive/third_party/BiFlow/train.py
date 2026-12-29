# Copyright 2024 The Flax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from functools import partial

import jax
import jax.numpy as jnp
import ml_collections
import wandb
from flax import jax_utils
from flax.jax_utils import replicate
from jax import lax, random

import input_pipeline
from input_pipeline import prepare_batch_data
import models.biflow as biflow
from models.biflow import BiFlow, generate

from utils.vae_util import LatentManager
from utils.vis_util import make_grid_visualization
from utils.ckpt_util import restore_checkpoint, save_checkpoint
import utils.fid_util as fid_util
import utils.sample_util as sample_util
from utils.trainstate_util import (
    TrainState,
    create_model,
    sync_batch_stats,
    get_trainable,
    create_train_state,
)
from utils.lr_util import create_learning_rate_fn
from utils.logging_util import log_for_0, compute_metrics, GoodLogger, log_for_all
from utils.metric_util import Timer, MyMetrics
from utils.frozen_util import merge_params
from utils.auxloss_util import init_auxloss
from jax.experimental import multihost_utils as mu

# JAX global constants
LDC = jax.local_device_count()
DC = jax.device_count()
PC = jax.process_count()


def train_step_with_vae(
    state: TrainState,
    batch,
    rng_init,
    learning_rate_fn,
    ema_scales_fn,
    latent_manager: LatentManager = None,
    aux_fn=None,
):
    """
    Perform a single training step.
    """
    rng_step = random.fold_in(rng_init, state.step)
    rng_device = random.fold_in(rng_step, lax.axis_index(axis_name="batch"))
    rng_gen, rng_dropout, rng_latent = random.split(rng_device, 3)

    trainable_params, frozen_params = get_trainable(state.params)

    cached = batch["image"]

    latent = latent_manager.cached_encode(cached, rng_latent)

    ema_decay = ema_scales_fn(state.step)

    label = batch["label"]
    aux = batch["aux"]
    aux_image = aux[0] if len(aux) > 0 else None
    assert latent.shape == (label.shape[0], 32, 32, 4), latent.shape

    def loss_fn(wrt):
        """loss function used for training."""
        params = merge_params(wrt, frozen_params)

        outputs, new_model_state = state.apply_fn(
            {"params": params, "batch_stats": state.batch_stats},
            x=latent,
            y=label,
            raw_image=aux_image,
            mutable=["batch_stats"],
            rngs=dict(gen=rng_gen, dropout=rng_dropout),
            aux_fn=aux_fn,
        )
        loss, dict_losses = outputs

        return loss, (new_model_state, dict_losses)

    # compute gradients
    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    aux, grads = grad_fn(trainable_params)
    new_model_state, dict_losses = aux[1]
    grads = lax.pmean(grads, axis_name="batch")

    # apply gradients
    state = state.apply_gradients(
        grads=grads, params=trainable_params, batch_stats=new_model_state["batch_stats"]
    )

    # -------------------------------------------------------
    # handle ema:
    params = state.params
    params["reverse_model_ema"] = jax.tree.map(
        lambda e, p: ema_decay * e + (1 - ema_decay) * p,
        state.params["reverse_model_ema"],
        state.params["reverse_model"],
    )
    state = state.replace(params=params)
    # -------------------------------------------------------

    # for simplicity, we don't all gather images
    lr = learning_rate_fn(state.step)
    metrics = compute_metrics(dict_losses)
    metrics["lr"] = lr
    metrics["ema_decay"] = ema_decay
    # return state, metrics, ret_images
    return state, metrics


def sample_step(
    params, sample_idx, model, rng_init, device_batch_size, guidance, ema=True
):
    """
    Generate samples from the train state.

    sample_idx: each random sampled image corrresponds to a seed
    """
    rng_sample = random.fold_in(rng_init, sample_idx)  # fold in sample_idx

    images = generate(
        params,
        model,
        rng_sample,
        n_sample=device_batch_size,
        guidance=guidance,
        ema=ema,
        sample_idx=sample_idx,
    )
    images = images.transpose((0, 3, 1, 2))  # (B, H, W, C) -> (B, C, H, W)
    assert images.shape == (device_batch_size, 4, 32, 32)
    return images


inception_net = None
stats_ref = None


def run_p_sample_step(
    p_sample_step,
    state: TrainState,
    sample_idx,
    latent_manager,
    guidance=None,
    ema=False,
):
    # redefine the interface
    guidance = replicate(guidance)
    ema = replicate(ema)
    images = p_sample_step(
        params={"params": state.params, "batch_stats": {}},
        sample_idx=sample_idx,
        guidance=guidance,
        ema=ema,
    )
    assert images.shape[2:] == (4, 32, 32), f"images.shape: {images.shape}"
    samples = latent_manager.decode(
        images
    )  # (device_bs * global_device_count, 3, 256, 256)
    assert samples.shape[2:] == (3, 256, 256), f"samples.shape: {samples.shape}"

    samples = samples.transpose((0, 1, 3, 4, 2))  # (B, C, H, W) -> (B, H, W, C)

    jax.random.normal(jax.random.key(0), ()).block_until_ready()
    return samples  # images have been all gathered


def get_fid_evaluater(config, p_sample_step, logger: GoodLogger, latent_manager):
    global inception_net
    global stats_ref
    if inception_net is None:
        log_for_0("Building inception net...")
        inception_net = fid_util.build_jax_inception(
            batch_size=config.fid.inception_device_batch_size
        )
        stats_ref = fid_util.get_reference(config.fid.cache_ref, inception_net)
    run_p_sample_step_inner = partial(run_p_sample_step, latent_manager=latent_manager)

    def eval_fid(state, ema_only=False, guidance=None):
        step = int(jax.device_get(state.step)[0])

        # NOTE: logging for FID should be done inside this function
        if not ema_only:
            mu, sigma, ins_mean, ins_sigma, samples_all = (
                sample_util.generate_samples_and_eval_fid(
                    state,
                    config,
                    p_sample_step,
                    run_p_sample_step_inner,
                    inception_net=inception_net,
                    ema=False,
                    guidance=guidance,
                )
            )
            num = config.fid.num_samples
            kk = num // 1000
            fid_score = fid_util.compute_fid(
                mu, stats_ref["mu"], sigma, stats_ref["sigma"]
            )
            log_for_0(f"w/o ema: FID at {num} samples: {fid_score}")
            guidance_nf = guidance[0]
            guidance_diff = guidance[-1]
            logger.log_dict(
                step + 1,
                {
                    f"FID-{kk}k_guidance_{guidance_nf:.2f}_{guidance_diff:.2f}": fid_score
                },
            )
            log_for_0(f"w/o ema: inception score: {ins_mean} +/- {ins_sigma}")
            logger.log_dict(
                step + 1,
                {f"IS-{kk}k_guidance_{guidance_nf:.2f}_{guidance_diff:.2f}": ins_mean},
            )
            logger.log_dict(
                step + 1,
                {f"IS-{kk}k_std_{guidance_nf:.2f}_{guidance_diff:.2f}": ins_sigma},
            )

            del samples_all

        mu, sigma, ins_mean, ins_sigma, samples_all = (
            sample_util.generate_samples_and_eval_fid(
                state,
                config,
                p_sample_step,
                run_p_sample_step_inner,
                inception_net=inception_net,
                ema=True,
                guidance=guidance,
            )
        )
        num = config.fid.num_samples
        kk = num // 1000
        fid_score_ema = fid_util.compute_fid(
            mu, stats_ref["mu"], sigma, stats_ref["sigma"]
        )

        log_for_0(f"w/ ema: FID at {num} samples: {fid_score_ema}")

        guidance_nf = guidance[0]
        guidance_diff = guidance[-1]
        logger.log_dict(
            step + 1,
            {f"FID-{kk}k_ema_{guidance_nf:.2f}_{guidance_diff:.2f}": fid_score_ema},
        )
        log_for_0(f"w/ ema: inception score: {ins_mean} +/- {ins_sigma}")
        logger.log_dict(
            step + 1, {f"IS-{kk}k_ema_{guidance_nf:.2f}_{guidance_diff:.2f}": ins_mean}
        )
        logger.log_dict(
            step + 1,
            {f"IS-{kk}k_std_ema_{guidance_nf:.2f}_{guidance_diff:.2f}": ins_sigma},
        )

        vis = make_grid_visualization(samples_all, to_uint8=False)
        vis = vis[0]
        logger.log_image(
            step + 1, {f"gen_fid_{guidance_nf:.2f}_{guidance_diff:.2f}": vis}
        )

        del samples_all, vis
        return fid_score_ema

    return eval_fid


def train_and_evaluate(config: ml_collections.ConfigDict, workdir: str) -> TrainState:
    ######################################################################
    #                       Initialize training                          #
    ######################################################################
    assert not config.just_evaluate

    log_for_0(config)
    rank = jax.process_index()
    training_config = config.training

    if rank == 0:
        wandb.init(
            project=config.logging.wandb_project,
            entity=config.logging.wandb_entity if config.logging.wandb_entity else None,
            notes=config.logging.wandb_notes if config.logging.wandb_notes else None,
            tags=config.logging.wandb_tags if config.logging.wandb_tags else None,
            dir="/tmp",  # avoid writing to workdir
            settings=wandb.Settings(_service_wait=60),
        )
        wandb.config.update(config.to_dict())

    logger = GoodLogger(use_wandb=config.training.wandb, workdir=workdir)

    rng = random.key(config.training.seed)

    global_batch_size = training_config.batch_size
    local_batch_size = global_batch_size // PC

    # set fid device_batch_size
    device_batch_size = config.fid.device_batch_size
    log_for_0(f"config.fid.device_batch_size: {config.fid.device_batch_size}")

    ######################################################################
    #                           Create Dataloaders                       #
    ######################################################################

    train_loader, steps_per_epoch = input_pipeline.create_latent_split(
        config.dataset,
        local_batch_size,
        split="train",
    )

    log_for_0("steps_per_epoch: {}".format(steps_per_epoch))

    base_learning_rate = training_config.learning_rate

    learning_rate_fn = create_learning_rate_fn(
        training_config, base_learning_rate, steps_per_epoch
    )

    ######################################################################
    #                       Create Train State                           #
    ######################################################################

    latent_manager = LatentManager(config.dataset.vae, device_batch_size)
    log_for_all("vae loaded")
    mu.sync_global_devices("vae loaded")

    # init perceptual loss model
    aux_fn = init_auxloss(latent_manager, config)
    mu.sync_global_devices("auxloss initialized")

    forward_params = forward_batch_stats = None

    if config.load_forward_from != "":
        forward_model = create_model(
            model_cls=getattr(biflow, config.model.forward_name),
            half_precision=config.training.half_precision,
            num_classes=config.dataset.num_classes,
        )
        log_for_0("Restoring from: {}".format(config.load_forward_from))
        forward_state = restore_checkpoint(None, config.load_forward_from)
        forward_params = forward_state["ema_params"]['0.9999']

        del forward_model, forward_state

    model: BiFlow = create_model(
        model_cls=getattr(biflow, config.model.name),
        half_precision=config.training.half_precision,
        num_classes=config.dataset.num_classes,
        **config.model,
    )

    state = create_train_state(rng, config, model, learning_rate_fn)

    if forward_params is not None:
        state.params["forward_model"] = forward_params
        state.batch_stats["forward_model"] = forward_batch_stats

        del forward_params, forward_batch_stats

    step_offset = int(state.step)
    epoch_offset = step_offset // steps_per_epoch  # sanity check for resuming
    assert (
        epoch_offset * steps_per_epoch == step_offset
    ), "step_offset must be divisible by steps_per_epoch, but get {} vs {}".format(
        step_offset, steps_per_epoch
    )

    state = jax_utils.replicate(state)

    ######################################################################
    #                     Prepare for Training Loop                      #
    ######################################################################
    assert config.training.ema_schedule in ["const"]

    def ema_scales_fn(_):
        return config.training.ema

    p_train_step = jax.pmap(
        partial(
            train_step_with_vae,
            rng_init=rng,
            learning_rate_fn=learning_rate_fn,
            ema_scales_fn=ema_scales_fn,
            latent_manager=latent_manager,
            aux_fn=aux_fn,
        ),
        axis_name="batch",
        donate_argnums=(0, 1),
    )
    p_sample_step = jax.pmap(
        partial(
            sample_step,
            model=model,
            rng_init=jax.random.PRNGKey(0),
            device_batch_size=device_batch_size,
        ),
        axis_name="batch",
    )

    vis_sample_idx = jax.process_index() * jax.local_device_count() + jnp.arange(
        jax.local_device_count()
    )  # for visualization
    log_for_0(f"fixed_sample_idx: {vis_sample_idx}")

    log_for_0("Compiling p_sample_step...")
    timer = Timer()
    guidance = jnp.array(
        [config.fid.guidance] * model.num_blocks + [config.fid.guidance_diff],
        dtype=jnp.float32,
    )
    replicated_guidance = replicate(guidance)
    replicated_ema = jnp.ones((jax.local_device_count(),), dtype=jnp.bool_)

    lowered = p_sample_step.lower(
        params={"params": state.params, "batch_stats": {}},
        sample_idx=vis_sample_idx,
        guidance=replicated_guidance,
        ema=replicated_ema,
    )
    p_sample_step = lowered.compile()
    log_for_0("p_sample_step compiled in {}s".format(timer.elapse_with_reset()))

    # prepare for FID evaluation
    fid_per_epoch = config.fid.per_epoch

    fid_evaluator = get_fid_evaluater(config, p_sample_step, logger, latent_manager)

    log_for_0("Initial compilation, this might take some minutes...")

    ######################################################################
    #                           Training Loop                            #
    ######################################################################
    timer.reset()

    mu.sync_global_devices("start training")
    log_for_0("All devices synced, start training now")

    for epoch in range(epoch_offset, training_config.num_epochs):
        if jax.process_count() > 1:
            train_loader.sampler.set_epoch(epoch)
        log_for_0("epoch {}...".format(epoch))

        step = epoch * steps_per_epoch

        # training
        train_metrics = MyMetrics(reduction="last")
        for n_batch, batch in enumerate(train_loader):
            batch = prepare_batch_data(batch)
            state, metrics = p_train_step(state, batch)
            train_metrics.update(metrics)

            if epoch == epoch_offset and n_batch == 0:
                log_for_0(
                    "p_train_step compiled in {}s".format(timer.elapse_with_reset())
                )
                log_for_0("Initial compilation completed. Reset timer.")

            step = epoch * steps_per_epoch + n_batch
            ep = epoch + n_batch / steps_per_epoch

            if (step + 1) % training_config.log_per_step == 0:
                # compute and log metrics
                summary = train_metrics.compute_and_reset()
                summary["steps_per_second"] = (
                    training_config.log_per_step / timer.elapse_with_reset()
                )
                summary.update({"ep": ep, "step": step})
                logger.log_dict(step + 1, summary)

        # save checkpoint
        if (
            (epoch + 1) % training_config.checkpoint_per_epoch == 0
            or epoch == training_config.num_epochs
        ):
            state = sync_batch_stats(state)
            save_checkpoint(state, workdir)

        if config.fid.on_use and (
            (epoch + 1) % fid_per_epoch == 0
            or (epoch + 1) == training_config.num_epochs
        ):
            fid_score_ema = fid_evaluator(state, guidance=guidance)
            fid_score_ema = fid_evaluator(
                state, guidance=jnp.zeros_like(guidance)
            )  # also eval zero guidance

    # Wait until computations are done before exiting
    jax.random.normal(jax.random.key(0), ()).block_until_ready()
    return state


def just_evaluate(config: ml_collections.ConfigDict, workdir: str):

    log_for_0(config)
    rank = jax.process_index()

    assert config.just_evaluate
    assert config.load_from != ""

    if rank == 0:
        wandb.init(
            project=config.logging.wandb_project,
            entity=config.logging.wandb_entity if config.logging.wandb_entity else None,
            notes=config.logging.wandb_notes if config.logging.wandb_notes else None,
            tags=config.logging.wandb_tags if config.logging.wandb_tags else None,
            dir="/tmp",  # avoid writing to workdir
            settings=wandb.Settings(_service_wait=60),
        )
        wandb.config.update(config.to_dict())

    logger = GoodLogger(use_wandb=config.training.wandb, workdir=workdir)

    rng = random.key(config.training.seed)

    # set fid device_batch_size
    device_batch_size = config.fid.device_batch_size
    log_for_0(f"config.fid.device_batch_size: {config.fid.device_batch_size}")

    model: BiFlow = create_model(
        model_cls=getattr(biflow, config.model.name),
        half_precision=config.training.half_precision,
        num_classes=config.dataset.num_classes,
        just_eval=True,
        **config.model,
    )

    state = create_train_state(rng, config, model)

    log_for_0("Restoring from: {}".format(config.load_from))
    state = restore_checkpoint(state, config.load_from)

    state = jax_utils.replicate(state)

    latent_manager = LatentManager(config.dataset.vae, device_batch_size)

    p_sample_step = jax.pmap(
        partial(
            sample_step,
            model=model,
            rng_init=jax.random.PRNGKey(0),
            device_batch_size=device_batch_size,
        ),
        axis_name="batch",
    )

    vis_sample_idx = jax.process_index() * LDC + jnp.arange(LDC)  # for visualization

    # compile p_sample_step
    log_for_0("Compiling p_sample_step...")
    timer = Timer()
    guidance = jnp.array(
        [config.fid.guidance] * model.num_blocks + [config.fid.guidance_diff],
        dtype=jnp.float32,
    )
    replicated_guidance = replicate(guidance)
    replicated_ema = jnp.ones((LDC,), dtype=jnp.bool_)

    lowered = p_sample_step.lower(
        params={"params": state.params, "batch_stats": {}},
        sample_idx=vis_sample_idx,
        guidance=replicated_guidance,
        ema=replicated_ema,
    )
    p_sample_step = lowered.compile()
    log_for_0("p_sample_step compiled in {}s".format(timer.elapse_with_reset()))

    fid_evaluator = get_fid_evaluater(config, p_sample_step, logger, latent_manager)

    fid_score_ema = fid_evaluator(state, ema_only=True, guidance=guidance)
    log_for_0(f"Guidance {guidance}, FID: {fid_score_ema}")

    return fid_score_ema
