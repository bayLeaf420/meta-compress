import os

from omegaconf import OmegaConf
from tqdm import tqdm

from utils.utils import get_logger, is_logging_process


def lr_for_epoch(schedule, epoch):
    """Learning rate of `epoch` from [n_epochs, lr, patch] rows; the last row holds beyond the end."""
    for n_epochs, lr, _ in schedule:
        if epoch < n_epochs:
            return lr
        epoch -= n_epochs
    return schedule[-1][1]


# No library or reference covers this, because it is this repo's own λ curriculum (low λ first, so the decoder learns to
# generate from a near-empty latent): the upper end rises log-linearly from hi_start to hi_end over ramp_epochs.
# Optional lo_start: the lower end also moves log-linearly, from lo_start to lo (reverse ramp: high λ first).
def lam_range_for_epoch(cur, epoch):
    """(lo, hi) of the λ draw at `epoch` from {lo, [lo_start], hi_start, hi_end, ramp_epochs}; both hold after the ramp."""
    frac = min(epoch / cur["ramp_epochs"], 1.0)
    lo_start = cur.get("lo_start", cur["lo"])
    return lo_start * (cur["lo"] / lo_start) ** frac, cur["hi_start"] * (cur["hi_end"] / cur["hi_start"]) ** frac


def temperature_for_epoch(schedule: list, epoch: int) -> float:
    for n_epochs, T in schedule:
        if epoch < n_epochs:
            return T
        epoch -= n_epochs
    return schedule[-1][1]


def rounding_state_for_epoch(epoch, total_epochs, schedule, hard_epochs) -> tuple[str, float]:
    if epoch >= total_epochs - hard_epochs:
        return ("hard", 0.0)
    else:
        return ("soft", temperature_for_epoch(schedule, epoch))


def train_model(cfg, model, train_loader, writer):
    logger = get_logger(cfg, os.path.basename(__file__))
    model.net.train()

    # adapted from DCVC/train_image.py:56-60: per-epoch lr from the config schedule
    lr = lr_for_epoch(cfg.train.schedule, model.epoch)
    prior_schedule = cfg.train.get("prior_schedule")
    lr_prior = lr_for_epoch(prior_schedule, model.epoch) if prior_schedule is not None else None
    for group in model.optimizer.param_groups:
        group["lr"] = lr_prior if group.get("name") == "prior" and lr_prior is not None else lr

    if writer is not None:
        writer.logging_with_step(lr, model.step, "lr")
    net = model.net.module if hasattr(model.net, "module") else model.net  # unwrap DDP
    cur = OmegaConf.select(cfg, "model.lam_curriculum")
    if cur is not None:  # set TuneableCodec's per-image λ range for this epoch
        net.lam_range = lam_range_for_epoch(cur, model.epoch)
        if writer is not None:
            writer.logging_with_step(net.lam_range[1], model.step, "lam_hi")
    rounding_schedule = OmegaConf.select(cfg, "model.rounding_schedule")
    if rounding_schedule is not None:  # set the rounding state for this epoch
        hard_epochs = OmegaConf.select(cfg, "model.rounding_hard_epochs")
        if hard_epochs is None:
            hard_epochs = 0
        net.rounding_mode, net.temperature = rounding_state_for_epoch(
            model.epoch, cfg.num_epoch + 1, rounding_schedule, hard_epochs
        )
        if writer is not None:
            writer.logging_with_step(net.temperature, model.step, "rounding_temperature")

    if is_logging_process():
        pbar = tqdm(train_loader, postfix=f"loss: {model.log.loss_v:.04f}")
    else:
        pbar = train_loader

    for model_input, model_target in pbar:
        model.optimize_parameters(model_input, model_target)
        loss = model.log.loss_v

        if is_logging_process():
            pbar.postfix = f"loss: {model.log.loss_v:.04f}"

        model.step += 1

        # A NaN loss gives a non-finite grad norm, so Model skips it (as DCVC does).
        # Stop only on a run of skips; checked on every rank so all ranks stop together.
        if model.log.consecutive_skips >= cfg.train.max_consecutive_skips:
            if is_logging_process():
                logger.error("%d consecutive skipped steps at step %d" % (model.log.consecutive_skips, model.step))
            raise Exception("Training diverged")

        if model.step % cfg.log.summary_interval == 0:
            if writer is not None:
                writer.logging_with_step(loss, model.step, "train_loss")
                writer.logging_with_step(model.log.skipped_steps, model.step, "skipped_steps")
                writer.logging_with_step(model.log.grad_norm, model.step, "grad_norm")
                # shared prefix groups the unweighted loss terms in one wandb section, to overlay in one panel
                for name, value in model.log.terms.items():
                    writer.logging_with_step(value, model.step, f"train_terms/{name}")
