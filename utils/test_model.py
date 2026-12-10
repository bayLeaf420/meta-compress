import os

import numpy as np
import torch

from utils.utils import get_logger, is_logging_process


# No library computes this exact area, so it is numpy.interp + numpy.trapezoid on a fixed bpp grid; BD-PSNR fits a
# cubic in log-rate instead, which needs at least 4 points and extrapolates badly outside them.
def rd_area(bpp, psnr, lo: float = 0.1, hi: float = 2.0, n: int = 256) -> float:
    """Mean PSNR (dB) over bpp in [lo, hi] of the piecewise-linear R-D curve; outside the points it holds flat."""
    order = np.argsort(bpp)
    grid = np.linspace(lo, hi, n)
    curve = np.interp(grid, np.asarray(bpp)[order], np.asarray(psnr)[order])  # [P] points -> [n] on the grid
    return float(np.trapezoid(curve, grid) / (hi - lo))  # area divided by the range width


RD_LAMS = np.logspace(-1, 3, 6)  # λ of the test-time R-D sweep: 0.1 ... 1000, log-spaced


def test_model(cfg, model, test_loader, writer):
    logger = get_logger(cfg, os.path.basename(__file__))
    model.net.eval()
    total_test_loss = 0
    test_loop_len = 0
    net = getattr(model.net, "module", model.net)  # unwrap DDP
    one_step = getattr(net, "one_step", None)  # TuneableCodec only: one-step PSNR and bpp
    totals = {"psnr": 0.0, "bpp": 0.0}
    sweep = np.zeros((len(RD_LAMS), 2))  # [L, (psnr, bpp)] summed over test batches
    # eager: a compiled net would recompile for no_grad/eval at every train<->test switch
    with torch.no_grad(), torch.compiler.set_stance("force_eager"):
        for model_input, model_target in test_loader:
            output = model.inference(model_input)
            loss_v = model.loss_f(output, model_target.to(cfg.device))
            if cfg.dist.gpus > 0:
                # Aggregate loss_v from all GPUs. loss_v is set as the sum of all GPUs' loss_v.
                torch.distributed.all_reduce(loss_v)
                loss_v /= torch.tensor(float(cfg.dist.gpus))
            total_test_loss += loss_v.to("cpu").item()
            if one_step is not None:
                out = one_step(model_input.to(cfg.device))
                for k in totals:
                    v = out[k].mean()  # [B] -> scalar
                    if cfg.dist.gpus > 0:
                        torch.distributed.all_reduce(v)
                        v /= torch.tensor(float(cfg.dist.gpus))
                    totals[k] += v.item()
                for i, lam in enumerate(RD_LAMS):  # one R-D point per λ
                    out = one_step(model_input.to(cfg.device), float(lam))
                    for j, k in enumerate(("psnr", "bpp")):
                        v = out[k].mean()  # [B] -> scalar
                        if cfg.dist.gpus > 0:
                            torch.distributed.all_reduce(v)
                            v /= torch.tensor(float(cfg.dist.gpus))
                        sweep[i, j] += v.item()
            test_loop_len += 1

        total_test_loss /= test_loop_len
        if one_step is not None:  # the test loss is minus the R-D area (mean dB over 0.1-2 bpp), so lower is better
            sweep /= test_loop_len
            area = rd_area(sweep[:, 1], sweep[:, 0])
            total_test_loss = -area
        model.save_best(total_test_loss)

        if writer is not None:
            writer.logging_with_step(total_test_loss, model.step, "test_loss")
            if one_step is not None:
                for k, v in totals.items():
                    writer.logging_with_step(v / test_loop_len, model.step, f"test_one_step_{k}")
                writer.logging_with_step(area, model.step, "test_rd_area")
        if is_logging_process():
            logger.info(
                "Test Loss %.04f at (epoch: %d / step: %d)"
                % (total_test_loss, model.epoch + 1, model.step)
            )
            if one_step is not None:
                psnr, bpp = totals["psnr"] / test_loop_len, totals["bpp"] / test_loop_len
                logger.info("One-step PSNR %.02f dB, bpp %.04f" % (psnr, bpp))
                logger.info("R-D area %.02f dB over 0.1-2 bpp; (bpp, PSNR) per λ: %s"
                            % (area, [(round(b, 3), round(p, 2)) for p, b in sweep]))
