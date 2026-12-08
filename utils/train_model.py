import os

from tqdm import tqdm

from utils.utils import get_logger, is_logging_process


def lr_for_epoch(schedule, epoch):
    """Learning rate of `epoch` from [n_epochs, lr, patch] rows; the last row holds beyond the end."""
    for n_epochs, lr, _ in schedule:
        if epoch < n_epochs:
            return lr
        epoch -= n_epochs
    return schedule[-1][1]


def train_model(cfg, model, train_loader, writer):
    logger = get_logger(cfg, os.path.basename(__file__))
    model.net.train()

    # adapted from DCVC/train_image.py:56-60: per-epoch lr from the config schedule
    lr = lr_for_epoch(cfg.train.schedule, model.epoch)
    for group in model.optimizer.param_groups:
        group["lr"] = lr
    if writer is not None:
        writer.logging_with_step(lr, model.step, "lr")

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
