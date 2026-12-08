import torch.nn.functional as F
from torch import Tensor, nn

from model.tuneable.backbone import Backbone


# adapted from previous-code/prev-code-1/model/vae.py:87-153 (Encoder, Decoder) and model/model.py:166-168 (softplus).
# Changed: kept only the net construction and pred. The net is a Backbone (raw [B, 2C, H, W] output) instead of JiT,
# so pred splits it into (mu, softplus(raw)) here, as FinalLayer did; pred also takes dt, and lam / mode are optional.
# Left out: steppers, integrate, encode/decode, pred_single, t_eps and P_mean/P_std (step piece / training side).
class Encoder(nn.Module):
    """Endpoint predictor for the image -> latent flow along z_r = r * x + (1 - r) * eps (eps at time 0, x at time 1)."""

    endpoint_time = 0.0  # the latent: the encoder steps down in time, from r to r - dt

    def __init__(self, net: dict):
        super().__init__()
        self.net = Backbone(**net)

    def pred(self, z_r: Tensor, r: Tensor, dt: Tensor, lam: Tensor | None = None,
             mode: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Given the state z_r at time r, return the latent endpoint's (mu, b) (notes: eps_theta), each [B, C, H, W]."""
        mu, b = self.net(z_r, r, dt, lam, mode).chunk(2, dim=1)  # [B, 2C, H, W] -> 2 x [B, C, H, W]
        return mu, F.softplus(b)


class Decoder(nn.Module):
    """Endpoint predictor for the latent -> image flow along zeta_t = t * x + (1 - t) * eps_hat (x at time 1)."""

    endpoint_time = 1.0  # the image: the decoder steps up in time, from t to t + dt

    def __init__(self, net: dict):
        super().__init__()
        self.net = Backbone(**net)

    def pred(self, zeta_t: Tensor, t: Tensor, dt: Tensor, lam: Tensor | None = None,
             mode: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Given the state zeta_t at time t, return the image endpoint's (mu, b), each [B, C, H, W], b > 0."""
        mu, b = self.net(zeta_t, t, dt, lam, mode).chunk(2, dim=1)  # [B, 2C, H, W] -> 2 x [B, C, H, W]
        return mu, F.softplus(b)


# adapted from previous-code/prev-code-1/model/vae.py:37-45 (euler_step). Changed: renamed to jump, since with an average
# velocity one step is the exact jump, not an Euler approximation; takes the step size dt instead of
# t_next, since the network is conditioned on dt, and passes dt and the optional lam / mode to pred; steps towards the
# predicted mean mu instead of a Laplace sample (sample_e is training-side); t -> t_in, per sample [B] instead of a scalar;
# t_eps is an argument instead of a flow attribute; the divisor is the time left to the endpoint, |endpoint_time - t_in|
# (r for the Encoder, 1 - t for the Decoder), instead of 1 - t for both.
def jump(flow: nn.Module, state: Tensor, t_in: Tensor, dt: Tensor, lam: Tensor | None = None,
         mode: Tensor | None = None, t_eps: float = 1e-8) -> tuple[Tensor, Tensor]:
    """One step of an Encoder or Decoder from state at time t_in by dt towards its endpoint; returns (next state, b)."""
    mu, b = flow.pred(state, t_in, dt, lam, mode)  # 2 x [B, C, H, W]
    left = (flow.endpoint_time - t_in).abs().clamp_min(t_eps)  # [B] time left to the endpoint
    v_pred = (mu - state) / left.view(-1, 1, 1, 1)  # [B] -> [B, 1, 1, 1], broadcast over C, H, W
    return state + dt.view(-1, 1, 1, 1) * v_pred, b
