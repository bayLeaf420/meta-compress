import torch
import torch.nn as nn
import torch.nn.functional as F

from third_party.DCVC.src.models.image_model import DMCI
from third_party.DCVC.src.utils.common import get_training_lambdas
from third_party.DCVC.src.utils.transforms import rgb2ycbcr


class Net_arch(DMCI):
    # Network architecture
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # non-persistent: kept out of state_dict so DCVC checkpoints still load strictly
        lambdas = get_training_lambdas(cfg.train.lambdas, self.qp_num())
        self.register_buffer("lambdas", torch.as_tensor(lambdas, dtype=torch.float32), persistent=False)

        # This is example code. You should change this part as you need
        # self.lrelu = nn.LeakyReLU()
        # self.conv1 = nn.Sequential(nn.Conv2d(1, 4, 3, 2, 1), self.lrelu)
        # self.conv2 = nn.Sequential(nn.Conv2d(4, 4, 3, 2, 1), self.lrelu)
        # self.fc = nn.Linear(7 * 7 * 4, 10)

    def forward(self, x):
        """RGB patches in [0, 1] -> dict of per-sample mse, bpp and the lambda each was drawn with."""
        B = x.size(0)
        if self.training:
            qp = torch.randint(0, self.qp_num(), (B,), device=x.device)  # random rate per sample
        else:
            qp = torch.arange(B, device=x.device) % self.qp_num()  # fixed, so eval is repeatable
        x = rgb2ycbcr(x) - 0.5  # [B, 3, H, W] RGB [0, 1] -> YCbCr [-0.5, 0.5]
        out = self.forward_one_frame(x, qp)  # dict: x_hat [B,3,H,W], mse [B], bpp [B], bits_y, bits_z
        out["lambdas"] = self.lambdas[qp]  # [B]
        return out
