import logging
import logging.config
import random

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_logging_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def get_logger(cfg, name=None):
    # log_file_path is used when unit testing
    logging.config.dictConfig(OmegaConf.to_container(cfg.job_logging_cfg, resolve=True))  # type: ignore
    return logging.getLogger(name)
