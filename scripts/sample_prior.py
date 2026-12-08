"""Ancestral samples from DMCI's entropy model: z prior -> 4-step y prior -> decoder."""
import torch

from third_party.DCVC.src.layers.layers import bit_estimator_z_prob
from third_party.DCVC.src.models.entropy_models import MAX_ENTROPY_CODING_VALUE
from third_party.DCVC.src.models.image_model import DMCI, g_ch_y, g_ch_z


@torch.no_grad()
def sample_patch(net: DMCI, qp: int, size: int = 256) -> torch.Tensor:
    """Draw one patch [1, 3, size, size] (DMCI output range, YCbCr - 0.5) from the model's priors; size a multiple of 64."""
    device = net.q_scale_dec.device
    qp_t = torch.tensor([qp], device=device)
    zH, yH = size // 64, size // 16

    # z: independent draws per element from its channel's learned pmf, on the coder's integer range
    R = MAX_ENTROPY_CODING_VALUE
    k = torch.arange(-R, R + 1, device=device, dtype=torch.float32)  # [2R+1] integer symbols
    grid = k.expand(1, g_ch_z, 1, 2 * R + 1)  # [2R+1] -> [1, C_z, 1, 2R+1]
    h, b, a = net.bit_estimator_z.get_hba(qp)  # each [1, C_z, layers]
    pmf = bit_estimator_z_prob(grid + 0.5, h, b, a) - bit_estimator_z_prob(grid - 0.5, h, b, a)  # mass = c(k+½) - c(k-½)
    idx = torch.multinomial(pmf[0, :, 0], zH * zH, replacement=True)  # [C_z, 2R+1] -> [C_z, zH*zH]; renormalizes
    z_hat = k[idx].view(1, g_ch_z, zH, zH)  # [C_z, zH*zH] -> [1, C_z, zH, zH]

    # adapted from DCVC/src/models/image_model.py forward_one_frame (hyper path) and
    # DCVC/src/models/common_model.py forward_prior_4x: at each mask the y residual is drawn from
    # N(0, scale) and rounded, instead of quantizing the encoder's y; q_enc is unused (no encoder y).
    params = net.y_prior_fusion(net.hyper_dec(z_hat))[:, :, :yH, :yH]  # [1, C_z, zH, zH] -> [1, 2*C_y, yH, yH]
    scales, means = net.separate_prior_image(params)  # each [1, C_y, yH, yH]
    common_params = net.y_spatial_prior_reduction(params)  # [1, 2*C_y, yH, yH] -> [1, C_y, yH, yH]
    adaptors = [net.y_spatial_prior_adaptor_1, net.y_spatial_prior_adaptor_2, net.y_spatial_prior_adaptor_3]
    y_hat = torch.zeros(1, g_ch_y, yH, yH, device=device)
    for step, mask in enumerate(net.get_mask_4x(1, g_ch_y, yH, yH, device)):
        if step > 0:
            ctx = torch.cat((y_hat, common_params), dim=1)  # [1, 2*C_y, yH, yH]
            scales, means = net.y_spatial_prior(adaptors[step - 1](ctx)).chunk(2, 1)
        y_q = torch.round(scales.clamp_min(0.11) * torch.randn_like(scales))  # 0.11 floor as GaussianEncoder.get_prob_train
        y_hat = y_hat + (y_q + means) * mask  # fill this step's quarter of positions
    y_hat = y_hat * net.index_select_dim0(net.q_scale_y_dec, qp_t)
    return net.dec(y_hat, net.index_select_dim0(net.q_scale_dec, qp_t))  # [1, C_y, yH, yH] -> [1, 3, size, size]
