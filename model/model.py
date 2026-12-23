import math
import os
import os.path as osp
from collections import OrderedDict

import torch
from omegaconf import OmegaConf
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_

import wandb
from utils.utils import get_logger, is_logging_process


def rd_loss(output, target):
    """Rate-distortion loss on Net_arch's dict: mean of lambda * mse + bpp. 'target' is unused"""
    return (output["lambdas"] * output["mse"] + output["bpp"]).mean()  # [B] -> scalar


def rd_terms(output):
    """Unweighted rd terms in bpp: rate, and a distortion proxy that is not a model codelength."""
    # Proxy: -log2 of the 8-bit residual under one zero-mean Gaussian with variance = MSE.
    # Differential entropy 0.5*log2(2*pi*e*var) per channel, var in 8-bit units; mse/3 approximates
    # DCVC's 3-channel mix as one per-channel mse. Holds while the residual std is >~1 level.
    mse_c = output["mse"] / 3 * 255**2  # [B] [0,1]^2 summed over channels -> per-channel 8-bit^2
    distortion_bpp = 3 * 0.5 * torch.log2(2 * math.pi * math.e * mse_c)  # [B]
    return {"bpp": output["bpp"].mean(), "distortion_bpp": distortion_bpp.mean()}  # [B] -> scalars


class Model:
    def __init__(self, cfg, net_arch, loss_f, rank=0, terms_f=None):
        self.cfg = cfg
        self.device = self.cfg.device
        self.net = net_arch.to(self.device)
        torch.set_float32_matmul_precision("high")  # fp32 matmuls (attention under bf16, fp32 runs) may use TF32 on CUDA
        if self.cfg.train.compile:
            # nn.Module.compile works in place, so state_dict keys stay unprefixed
            # (torch.compile(net) would add "_orig_mod." and break checkpoint loading)
            # DDPOptimizer splits compiled graphs at DDP bucket boundaries; a split inside torch.func.jvp hands
            # functorch TensorWrappers to the sub-compiler, which fails ("Cannot access storage of TensorWrapper")
            torch._dynamo.config.optimize_ddp = False
            self.net.compile()
        self.rank = rank
        if self.device != "cpu" and self.cfg.dist.gpus != 0:
            self.net = DDP(self.net, device_ids=[self.rank])
        self.step = 0
        self.epoch = -1
        self._logger = get_logger(cfg, os.path.basename(__file__))

        # init optimizer
        optimizer_mode = self.cfg.train.optimizer.mode
        if optimizer_mode == "adam":
            self.reset_optimizer(torch.optim.Adam, "adam")
        elif optimizer_mode == "adamw":
            self.reset_optimizer(torch.optim.AdamW, "adamw")
        else:
            raise ValueError(f"{optimizer_mode} optimizer not supported")

        # init loss
        self.loss_f = loss_f
        self.terms_f = terms_f  # optional: net output -> dict of scalar tensors logged beside the loss
        self.log = OmegaConf.create()
        self.log.loss_v = 0
        self.log.terms = {}
        self.log.skipped_steps = 0  # optimizer steps skipped for a non-finite gradient norm
        self.log.grad_norm = 0.0
        # Same on every rank: DDP all-reduces grads before the norm, so all ranks skip together.
        self.log.consecutive_skips = 0
        self.best = []  # (test_loss, path) of kept best checkpoints, lowest first

    def reset_optimizer(self, optimizer, optimizer_mode):
        raw_net = self.net.module if isinstance(self.net, DDP) else self.net
        prior_schedule = OmegaConf.select(self.cfg, "train.prior_schedule")
        prior_params = (
            list(raw_net.prior_parameters())
            if prior_schedule is not None and hasattr(raw_net, "prior_parameters")
            else []
        )
        if prior_params:
            prior_ids = {id(p) for p in prior_params}
            base_params = [p for p in raw_net.parameters() if id(p) not in prior_ids]
            param_groups = [
                {"params": base_params, "name": "base"},
                {"params": prior_params, "name": "prior"},
            ]
        else:
            param_groups = raw_net.parameters()
        self.optimizer = optimizer(param_groups, **(self.cfg.train.optimizer[optimizer_mode]))

    def optimize_parameters(self, model_input, model_target):
        self.net.train()
        self.optimizer.zero_grad()
        output = self.run_network(model_input)
        loss_v = self.loss_f(output, model_target.to(self.device))
        loss_v.backward()
        # adapted from DCVC/train_image.py:78-85: clip, and skip the step on a non-finite norm
        total_norm = clip_grad_norm_(self.net.parameters(), max_norm=self.cfg.train.clip_norm, error_if_nonfinite=False)
        # One host sync for loss and pre-clip norm (was three). The skip decision has to
        # reach the host before step(), so one sync per step is the floor.
        terms = self.terms_f(output) if self.terms_f is not None else {}
        values = torch.stack([loss_v.detach(), total_norm, *(t.detach() for t in terms.values())]).tolist()
        self.log.loss_v, self.log.grad_norm = values[:2]
        self.log.terms = dict(zip(terms, values[2:]))
        if math.isfinite(self.log.grad_norm):
            self.optimizer.step()
            self.log.consecutive_skips = 0
        else:
            self.log.skipped_steps += 1
            self.log.consecutive_skips += 1

    def save_best(self, test_loss):
        """Keep weights for the cfg.log.keep_best lowest test losses so far; delete the one that drops out."""
        keep = self.cfg.log.keep_best
        if not is_logging_process() or math.isnan(test_loss):
            return
        if len(self.best) == keep and test_loss >= self.best[-1][0]:
            return
        path = osp.join(self.cfg.log.chkpt_dir, f"{self.cfg.name}_best_epoch{self.epoch}.pt")
        torch.save(self.save_network(save_file=False), path)
        self.best = sorted(self.best + [(test_loss, path)])
        if len(self.best) > keep:
            os.remove(self.best.pop()[1])
        self._logger.info(f"Saved best checkpoint {path} (test loss {test_loss:.4f})")

    def inference(self, model_input):
        self.net.eval()
        output = self.run_network(model_input)
        return output

    def run_network(self, model_input):
        model_input = model_input.to(self.device)
        # bf16 autocast if cfg.train.bf16 (default off); bf16 needs no GradScaler. Buffers and params stay fp32.
        bf16 = bool(self.cfg.train.get("bf16", False))
        with torch.autocast(device_type=torch.device(self.device).type, dtype=torch.bfloat16, enabled=bf16):
            output = self.net(model_input)
        return output

    def save_network(self, save_file=True):
        if is_logging_process():
            net = self.net.module if isinstance(self.net, DDP) else self.net
            state_dict = net.state_dict()
            for key, param in state_dict.items():
                state_dict[key] = param.to("cpu")
            if save_file:
                save_filename = f"{self.cfg.name}_{self.step}.pt"
                save_path = osp.join(self.cfg.log.chkpt_dir, save_filename)
                torch.save(state_dict, save_path)
                if is_logging_process():
                    self._logger.info(f"Saved network checkpoint to: {save_path}")
            return state_dict

    def load_network(self, loaded_net=None):
        add_log = False
        if loaded_net is None:
            add_log = True
            if self.cfg.load.wandb_load_path is not None:
                self.cfg.load.network_chkpt_path = wandb.restore(
                    self.cfg.load.network_chkpt_path, run_path=self.cfg.load.wandb_load_path
                ).name  # type: ignore
            loaded_net = torch.load(self.cfg.load.network_chkpt_path, map_location=torch.device(self.device))
        loaded_clean_net = OrderedDict()  # remove unnecessary 'module.'
        for k, v in loaded_net.items():
            if k.startswith("module."):
                loaded_clean_net[k[7:]] = v
            else:
                loaded_clean_net[k] = v

        # Load into the unwrapped net, as save_network saves it: a DDP wrapper expects
        # "module."-prefixed keys, so with strict=False it would silently load nothing.
        net = self.net.module if isinstance(self.net, DDP) else self.net
        net.load_state_dict(loaded_clean_net, strict=self.cfg.load.strict_load)
        if is_logging_process() and add_log:
            self._logger.info(f"Checkpoint {self.cfg.load.network_chkpt_path} is loaded")

    def save_training_state(self):
        if is_logging_process():
            save_filename = f"{self.cfg.name}_{self.step}.state"
            save_path = osp.join(self.cfg.log.chkpt_dir, save_filename)
            net_state_dict = self.save_network(False)
            state = {"model": net_state_dict, "optimizer": self.optimizer.state_dict(), "step": self.step, "epoch": self.epoch}
            torch.save(state, save_path)
            # adapted from DCVC/src/utils/common.py save_status: resuming only needs the
            # newest state, so drop this run's older ones (written first, then deleted)
            for f in os.listdir(self.cfg.log.chkpt_dir):
                old_path = osp.join(self.cfg.log.chkpt_dir, f)
                if f.startswith(self.cfg.name + "_") and f.endswith(".state") and old_path != save_path:
                    os.remove(old_path)
            if is_logging_process():
                self._logger.info(f"Saved training state to: {save_path}")

    def load_training_state(self):
        if self.cfg.load.wandb_load_path is not None:
            self.cfg.load.resume_state_path = wandb.restore(
                self.cfg.load.resume_state_path, run_path=self.cfg.load.wandb_load_path
            ).name  # type: ignore
        resume_state = torch.load(self.cfg.load.resume_state_path, map_location=torch.device(self.device))

        self.load_network(loaded_net=resume_state["model"])
        self.optimizer.load_state_dict(resume_state["optimizer"])
        self.step = resume_state["step"]
        self.epoch = resume_state["epoch"]
        if is_logging_process():
            self._logger.info(f"Resuming from training state: {self.cfg.load.resume_state_path}")
