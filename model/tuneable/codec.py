import torch.nn.functional as F
from torch import Tensor, nn

from model.tuneable.backbone import Backbone


# adapted from previous-code/prev-code-1/model/vae.py:87-153 (Encoder, Decoder) and model/model.py:166-168 (softplus).
# Changed: kept only the net construction and pred. The net is a Backbone (raw [B, 2C, H, W] output) instead of JiT,
# so pred splits it into (mu, softplus(raw)) here, as FinalLayer did; pred also takes both times (r, t), and lam / mode
# are optional.
# Left out: steppers, integrate, encode/decode, pred_single, t_eps and P_mean/P_std (step piece / training side).
class Encoder(nn.Module):
    """Endpoint predictor for the image -> latent flow along zeta_r = r * eps + (1 - r) * x (x at time 0, eps at time 1)."""

    endpoint_time = 1.0  # the latent: the encoder steps forward in time, from r to t

    def __init__(self, net: dict):
        super().__init__()
        self.net = Backbone(**net)

    def pred(self, zeta_r: Tensor, r: Tensor, t: Tensor, lam: Tensor | None = None,
             mode: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Given zeta_r at time r and the jump's end time t >= r, return the latent endpoint's (mu, b) (notes: eps_theta)."""
        mu, b = self.net(zeta_r, r, t, lam, mode).chunk(2, dim=1)  # [B, 2C, H, W] -> 2 x [B, C, H, W]
        return mu, F.softplus(b)


class MassEncoder(nn.Module):
    """Endpoint predictor for image -> latent flow along state = r * eps + (1 - r) * x (x at time 0, eps at time 1)"""
    endpoint_time = 1.0

    def __init__(self, net: dict):
        super().__init__()
        # new_net = {
        #         k: v for k, v in net.items() if k != "out_chans"
        #         }
        # new_net["out_chans"] = net["in_chans"]
        new_net = {**net, "out_chans": net["in_chans"]}
        self.net = Backbone(**new_net)

    def pred(self, z_t: Tensor, r: Tensor, t: Tensor, lam: Tensor | None, mode: Tensor | None = None) -> Tensor:
        y = self.net(z_t, r, t, lam, mode)
        return y


class Decoder(nn.Module):
    """Endpoint predictor for the latent -> image flow along z_t = t * eps_hat + (1 - t) * x (x at time 0)."""

    endpoint_time = 0.0  # the image: the decoder steps back in time, from t to r

    def __init__(self, net: dict):
        super().__init__()
        self.net = Backbone(**net)

    def pred(self, z_t: Tensor, r: Tensor, t: Tensor, lam: Tensor | None = None,
             mode: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Given z_t at time t and the jump's end time r <= t, return the image endpoint's (mu, b) (notes: x_phi), b > 0."""
        mu, b = self.net(z_t, r, t, lam, mode).chunk(2, dim=1)  # [B, 2C, H, W] -> 2 x [B, C, H, W]
        return mu, F.softplus(b)


# adapted from previous-code/prev-code-1/model/vae.py:37-45 (euler_step). Changed: renamed to jump, since with an average
# velocity one step is the exact jump, not an Euler approximation; takes both times r <= t instead of t and t_next, and
# passes them and the optional lam / mode to pred; the Encoder jumps from r to t, the Decoder from t to r; steps towards
# the predicted mean mu instead of a Laplace sample (sample_e is training-side); times are per sample [B] instead of
# scalars; t_eps is an argument instead of a flow attribute; the state moves the share |t - r| / |endpoint_time - t_in|
# of the way to the predicted endpoint ((t - r)/(1 - r) for the Encoder, (t - r)/t for the Decoder), instead of
# (t_next - t)/(1 - t) for both.
def jump(flow: nn.Module, state: Tensor, r: Tensor, t: Tensor, lam: Tensor | None = None,
         mode: Tensor | None = None, t_eps: float = 1e-8) -> tuple[Tensor, Tensor]:
    """Jump an Encoder (r -> t) or Decoder (t -> r) along a straight line towards its endpoint; returns (state, b)."""
    t_in, t_out = (r, t) if flow.endpoint_time == 1.0 else (t, r)  # [B] each
    mu, b = flow.pred(state, r, t, lam, mode)  # 2 x [B, C, H, W]
    left = (flow.endpoint_time - t_in).abs().clamp_min(t_eps)  # [B] time left to the endpoint
    frac = ((t_out - t_in).abs() / left).view(-1, 1, 1, 1)  # [B] -> [B, 1, 1, 1] share of the way to the endpoint
    return state + frac * (mu - state), b
