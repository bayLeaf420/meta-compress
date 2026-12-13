import argparse
import datetime
import itertools
import os
import random
import traceback

# Provides interface with stack(LIFO) traces. Contains subroutine state info.
import hydra
import torch
import torch.distributed as dist
import yaml
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, open_dict, DictConfig
from torch.utils.data.distributed import DistributedSampler
from torch.multiprocessing.spawn import spawn

from dataset.dataloader import DataloaderMode, create_dataloader
from model.model import Model, rd_loss, rd_terms
from model.model_arch import Net_arch
from model.tuneable.losses import tuneable_loss, tuneable_terms
from model.tuneable.net import TuneableCodec
from utils.test_model import test_model
from utils.train_model import train_model
from utils.utils import get_logger, is_logging_process, set_random_seed
from utils.writer import Writer


def build_net(cfg):
    """(net, loss_f, terms_f): TuneableCodec if cfg.model.kind == "tuneable", else the DMCI Net_arch."""
    if cfg.model is not None and cfg.model.get("kind") == "tuneable":
        kwargs = OmegaConf.to_container(cfg.model.tuneable, resolve=True)  # plain dict, so dec_net is a dict
        return TuneableCodec(**kwargs), tuneable_loss, tuneable_terms
    return Net_arch(cfg), rd_loss, rd_terms


def setup(cfg, rank):
    # Define Pytorch DDP env vars.
    os.environ["MASTER_ADDR"] = cfg.dist.master_addr  # IP/hostname of machine running rank=0(main) process.
    os.environ["MASTER_PORT"] = cfg.dist.master_port  # Open TCP port, handles initiation of communication setup.
    timeout_sec = 1800
    if cfg.dist.timeout is not None:
        os.environ["NCCL_BLOCKING_WAIT"] = "1"
        timeout_sec = cfg.dist.timeout
    timeout = datetime.timedelta(seconds=timeout_sec)

    # initialize the process group
    dist.init_process_group(cfg.dist.mode, rank=rank, world_size=cfg.dist.gpus, timeout=timeout)


def cleanup():
    dist.destroy_process_group()


def distributed_run(fn, cfg):
    spawn(fn, args=(cfg,), nprocs=cfg.dist.gpus, join=True) # 'spawn' creates 'nprocs' number of proceses that run function 'fn' with 'args'


def train_loop(rank, cfg):
    logger = get_logger(cfg, os.path.basename(__file__))
    if cfg.device == "cuda" and cfg.dist.gpus != 0:
        cfg.device = rank # turn off background generator when distributed run is on
        cfg.data.use_background_generator = False
        setup(cfg, rank)
        torch.cuda.set_device(cfg.device)
    # adapted from DCVC/src/utils/common.py init_train: inputs are always 256x256, so
    # letting cuDNN benchmark and cache the fastest conv algorithms pays off
    torch.backends.cudnn.benchmark = True

    # setup writer (rank 0 only; other ranks pass None, which train/test_model skip)
    writer = None
    if is_logging_process():
        os.makedirs(cfg.log.chkpt_dir, exist_ok=True) # set log/checkpoint dir
        writer = Writer(cfg, "wandb") # set writer (tensorboard / wandb)
        cfg_str = OmegaConf.to_yaml(cfg)

    else:
        logger.disabled = True
        cfg_str = ""

    logger.info("Config:\n" + cfg_str)
    if cfg.data.manifest == "" or cfg.data.root == "":
        logger.error("data manifest or root cannot be empty.")
        raise Exception("Please specify data.manifest and data.root")
    logger.info("Set up train process")
    logger.info("BackgroundGenerator is turned off when Distributed running is on")

    # make dataloader
    logger.info("Making train dataloader...")
    train_loader = create_dataloader(cfg, DataloaderMode.train, rank)
    logger.info("Making test dataloader...")
    test_loader = create_dataloader(cfg, DataloaderMode.test, rank)

    # init Model
    net_arch, loss_f, terms_f = build_net(cfg)
    model = Model(cfg, net_arch, loss_f, rank, terms_f=terms_f)

    # load training state / network checkpoint
    if cfg.load.resume_state_path is not None:
        model.load_training_state()
    elif cfg.load.network_chkpt_path is not None:
        model.load_network()
    else:
        logger.info("Starting new training run.")

    try:
        if cfg.dist.gpus == 0 or cfg.data.divide_dataset_per_gpu:
            epoch_step = 1
        else:
            epoch_step = cfg.dist.gpus
        for model.epoch in itertools.count(model.epoch + 1, epoch_step):
            if model.epoch > cfg.num_epoch:
                break
            if isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(model.epoch)  # new shuffle per epoch
            train_model(cfg, model, train_loader, writer)
            if model.epoch % cfg.log.chkpt_interval == 0:
                model.save_network()
                model.save_training_state()
            if model.epoch % cfg.test.interval == 0:
                test_model(cfg, model, test_loader, writer)
        logger.info("End of Train")

    except Exception as e:
        logger.error(traceback.format_exc())
        traceback.print_exc()
        raise

    finally:
        if cfg.dist.gpus != 0:
            cleanup()


@hydra.main(version_base="1.2", config_path="config", config_name="default")
def main(hydra_cfg):
    hydra_cfg.device = hydra_cfg.device.lower()
    with open_dict(hydra_cfg):
        hydra_cfg.job_logging_cfg = HydraConfig.get().job_logging
    # random seed
    if hydra_cfg.random_seed is None:
        hydra_cfg.random_seed = random.randint(1, 10000)
    set_random_seed(hydra_cfg.random_seed)

    if hydra_cfg.dist.gpus < 0:
        hydra_cfg.dist.gpus = torch.cuda.device_count()
    if hydra_cfg.device == "cpu" or hydra_cfg.dist.gpus == 0:
        hydra_cfg.dist.gpus = 0
        train_loop(0, hydra_cfg)
    else:
        distributed_run(train_loop, hydra_cfg)


if __name__ == "__main__":
    main()
