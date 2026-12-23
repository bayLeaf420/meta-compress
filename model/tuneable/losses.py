import math

import torch
from torch import Tensor
from torch.distributions import Normal, kl_divergence
from torch.func import jvp
from torch.nn.attention import SDPBackend, sdpa_kernel


def kl_codelength(mu: Tensor, sigma: Tensor, mu_p: float | Tensor = 0.0, sigma_p: float | Tensor = 1.0) -> Tensor:
    """Bits per image of KL(N(mu, sigma^2) || N(mu_p, sigma_p^2)), summed over elements (training.typ Codelength)."""
    # as_tensor keeps the graph of a learnable prior (a Tensor already on mu's device and dtype)
    prior = Normal(torch.as_tensor(mu_p, dtype=mu.dtype, device=mu.device),
                   torch.as_tensor(sigma_p, dtype=mu.dtype, device=mu.device))
    kl = kl_divergence(Normal(mu, sigma), prior)  # [B, C, H, W] nats per element
    return kl.flatten(1).sum(1) / math.log(2)  # [B, C, H, W] -> [B] bits


def _col(s: Tensor) -> Tensor:
    """[B] -> [B, 1, 1, 1], to broadcast a per-sample time over C, H, W."""
    return s.view(-1, 1, 1, 1)


JVP_SG = True  # stop-gradient on du/dr and du/dt in V; False also trains through the JVP (second-order backward)


# adapted from third_party/pMF/pmf.py:411-431 (u_fn, jax.jvp, V, loss_u). Changed: JAX -> torch.func.jvp; encoder side
# of training.typ: the input zeta_r = r eps + (1 - r) x slides with r (tangent (eps - x, 1), t fixed), u is the
# endpoint form (eps_hat - zeta_r) / (1 - r) with eps_hat = mu + sigma * xi, and V = u - (t - r) sg(du/dr); the target
# eps - x is not detached (it carries the adapter's gradient); no adaptive weight, no auxiliary v-head, no 0.05 clip.
def encoder_distortion(enc, x: Tensor, eps: Tensor, r: Tensor, t: Tensor, noise: Tensor, lam: Tensor | None = None,
                       mode: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return (per-image ||V_theta - v_enc||^2 [B], mu, sigma, eps_hat), the last three [B, C, H, W] at the primal."""

    def u_fn(zeta_r: Tensor, r_: Tensor):
        mu, sigma = enc.pred(zeta_r, r_, t, lam, mode)  # 2 x [B, C, H, W]
        eps_hat = mu + sigma * noise  # reparameterised endpoint
        return (eps_hat - zeta_r) / (1 - _col(r_)), (mu, sigma, eps_hat)

    v_enc = eps - x  # [B, C, H, W] target velocity, also the tangent of zeta_r in r
    zeta_r = _col(r) * eps + (1 - _col(r)) * x

    # the flash / efficient SDPA kernels have no forward-mode AD.
    # MATH backend does attention with regular matrix ops, materializing the full N by N matrix.
    # No need to make this train-only, eventually inference will not have the need to compute loss, this is
    # just to get encoder distortion loss. Test loss does not have encoder distortion loss in it anyways.
    with sdpa_kernel(SDPBackend.MATH):
        u, du_dr, (mu, sigma, eps_hat) = jvp(u_fn, (zeta_r, r), (v_enc, torch.ones_like(r)), has_aux=True)
    V = u - _col(t - r) * (du_dr.detach() if JVP_SG else du_dr)  # [B, C, H, W]
    return (V - v_enc).pow(2).flatten(1).sum(1), mu, sigma, eps_hat  # [B, C, H, W] -> [B]


# adapted from encoder_distortion above. Changed: the input is the rollout state with a given tangent (not zeta_r with
# eps - x); the JVP carries u's mean and std parts separately, so V = a + B * xi is returned as (a, B) (training.typ,
# A KL codelength on the velocity); the tangents are stop-gradient (case S), and no distortion is computed.
def encoder_velocity(enc, state: Tensor, tangent: Tensor, r: Tensor, t: Tensor, lam: Tensor | None = None,
                     mode: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return (a, B, mu, sigma), each [B, C, H, W]: V = u - (t - r) du/dr = a + B * xi along the given tangent."""

    def u_parts(state_: Tensor, r_: Tensor):
        mu, sigma = enc.pred(state_, r_, t, lam, mode)  # 2 x [B, C, H, W]
        # mu, sigma as aux, not outputs: a discarded output tangent gets a ZeroTensor grad, which the compiled
        # backward writes into with out= ("ZeroTensors are immutable")
        return ((mu - state_) / (1 - _col(r_)), sigma / (1 - _col(r_))), (mu, sigma)  # (mean, std) of u, aux

    # case S, two passes: the tangents are constants, so the JVP runs without a graph on the MATH kernel (the flash /
    # efficient SDPA kernels have no forward-mode AD), and only the primal pass below keeps a graph, on any kernel
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        _, (dm_u, ds_u), _ = jvp(u_parts, (state, r), (tangent, torch.ones_like(r)), has_aux=True)
    (m_u, s_u), (mu, sigma) = u_parts(state, r)  # primal with graph, default SDPA kernel selection
    a = m_u - _col(t - r) * dm_u  # [B, C, H, W] mean of V
    B = s_u - _col(t - r) * ds_u  # [B, C, H, W] std of V, up to sign
    return a, B, mu, sigma


def encoder_velocity_single(enc, state: Tensor, tangent: Tensor, r: Tensor, t: Tensor, lam: Tensor | None = None, mode: Tensor | None = None) -> tuple[Tensor, Tensor]:

    def u_parts(state_: Tensor, r_: Tensor):
        y = enc.pred(state_, r_, t, lam, mode) # [B, C, H, W]
        return ((y - state_) / (1.0 - _col(r_))), y

    # Case S
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        _, du, _ = jvp(u_parts, (state, r), (tangent, torch.ones_like(r)), has_aux=True)
    u, y = u_parts(state ,r)
    V = u - _col(t - r) * du
    return V


def velocity_kl(a: Tensor, B: Tensor, x: Tensor, mu_p: float | Tensor = 0.0, sigma_p: float | Tensor = 1.0,
                delta: float = 1e-5) -> Tensor:
    """Bits per image of KL(N(a, B^2 + delta^2) || N(mu_p - x, sigma_p^2)) over V (training.typ, velocity KL)."""
    scale = (B.square() + delta ** 2).sqrt()  # smooth variance floor: finite KL and nonzero grad at B = 0
    return kl_codelength(a + x, scale, mu_p, sigma_p)  # unit-Jacobian shift V -> V + x moves the prior to N(mu_p, .)


# adapted from third_party/pMF/pmf.py:411-431 (u_fn, jax.jvp, V, loss_u). Changed: JAX -> torch.func.jvp; decoder side
# of training.typ: the input z_t = t eps_hat + (1 - t) x slides with t (tangent (eps_hat - x, 1), r fixed), u is pMF's
# endpoint form (z_t - x_phi) / t with x_phi the decoder mean, and V = u + (t - r) sg(du/dt); the target eps_hat - x is
# not detached (it carries the encoder's gradient); no adaptive weight, no auxiliary v-head, no 0.05 clip on t.
# alpha (not in pMF) weights the derivative correction: (1 - alpha) ||u - v||^2 + alpha ||V - v||^2, i.e. the plain
# flow-matching error plus alpha times the change the (t - r) du/dt term makes; alpha = 1 is pMF's loss.
def decoder_distortion(dec, x: Tensor, eps_hat: Tensor, r: Tensor, t: Tensor, lam: Tensor | None = None,
                       mode: Tensor | None = None, alpha: float = 1.0) -> tuple[Tensor, Tensor, Tensor]:
    """Return (per-image (1 - alpha)||u - v||^2 + alpha ||V - v||^2 [B], x_phi [B, C, H, W], ||V - v||^2 [B])."""

    def u_fn(z_t: Tensor, t_: Tensor):
        x_phi, _ = dec.pred(z_t, r, t_, lam, mode)  # [B, C, H, W]; the scale b is unused by the MSE kernel
        return (z_t - x_phi) / _col(t_), x_phi

    v_dec = eps_hat - x  # [B, C, H, W] target velocity, also the tangent of z_t in t
    z_t = _col(t) * eps_hat + (1 - _col(t)) * x
    # case S, two passes as in encoder_velocity: the tangent du/dt is a constant from a graph-free JVP on the MATH kernel,
    # and only the primal pass keeps a graph, on any kernel
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        _, du_dt, _ = jvp(u_fn, (z_t, t), (v_dec, torch.ones_like(t)), has_aux=True)
    u, x_phi = u_fn(z_t, t)  # primal with graph, default SDPA kernel selection
    V = u + _col(t - r) * du_dt  # [B, C, H, W]
    plain = (u - v_dec).pow(2).flatten(1).sum(1)  # [B, C, H, W] -> [B], no derivative term
    full = (V - v_dec).pow(2).flatten(1).sum(1)  # [B, C, H, W] -> [B]
    return (1 - alpha) * plain + alpha * full, x_phi, full


# adapted from model/model.py:15-17 (rd_loss): same (output, target) signature for Model, 'target' unused, per-sample
# weighting then batch mean. Changed: the terms are TuneableCodec's; the weighting is training.typ's full loss, times
# 1 / (1 + lam) per image so that no end of a wide lam range dominates the batch gradient.
def tuneable_loss(output: dict[str, Tensor], target: Tensor) -> Tensor:
    """Batch mean of (codelength + lam * (dec_dist + beta * enc_dist)) / (1 + lam). 'target' is unused."""
    o = output
    per_image = o["codelength"] + o["lam"] * (o["dec_dist"] + o["beta"] * o["enc_dist"])  # [B]
    return (per_image / (1 + o["lam"])).mean()  # [B] -> scalar; the minimiser at each fixed lam is unchanged


def tuneable_terms(output: dict[str, Tensor]) -> dict[str, Tensor]:
    """Batch means of TuneableCodec's logging terms (KLs in bpp, decoder PSNRs), for Model's terms_f."""
    return {k: output[k].mean() for k in ("kl_target_bpp", "kl_velocity_bpp", "x_psnr", "v_psnr")}
