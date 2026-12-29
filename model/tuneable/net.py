import math

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from model.tuneable.codec import Decoder, Encoder, MassEncoder
from model.tuneable.prior import LatentPrior
from model.tuneable.losses import (
    decoder_distortion,
    encoder_velocity,
    encoder_velocity_single,
    kl_codelength,
    velocity_kl,
)
from model.tuneable.masses import mass_codelength, rounding_regularizer
from model.tuneable.rounding import quantize_latent
from model.tuneable.sampling import sample_rt


def _checkpointed_encoder_velocity(enc, state, tangent, r, t, lam, mode, jvp_mode):
    return checkpoint(encoder_velocity, enc, state, tangent, r, t, lam, mode, jvp_mode, use_reentrant=False)


def _checkpointed_encoder_velocity_single(enc, state, tangent, r, t, lam, mode, jvp_mode):
    return checkpoint(encoder_velocity_single, enc, state, tangent, r, t, lam, mode, jvp_mode, use_reentrant=False)


def _checkpointed_decoder_distortion(dec, x, y, r, t, lam, mode, alpha, jvp_mode):
    return checkpoint(decoder_distortion, dec, x, y, r, t, lam, mode, alpha, jvp_mode, use_reentrant=False)


# No library or reference covers this, because it only joins this repo's pieces as training_instructions.md section 2
# item 5 specifies: the encoder mirrors the decoder (reversed layer_types, separate weights); its target endpoint eps
# is a sample of the prior N(mu_p, sigma_p^2), independent of x (no teacher, no adapter).
class TuneableCodec(nn.Module):
    """Encoder and Decoder; forward returns the per-image loss terms of one train step."""

    def __init__(
        self,
        dec_net: dict,
        lam: float,
        beta: float,
        mu_p: float = 0.0,
        sigma_p: float = 1.0,
        P_mean: float = -0.4,
        P_std: float = 1.0,
        data_proportion: float = 0.5,
        uniform_rt: bool = False,
        alpha: float = 1.0,
        gamma: float = 1.0,
        grad_steps: int | None = None,
        min_gap: float = 0.0,
        lam_range: tuple[float, float] | None = None,
        n_min: int = 1,
        n_max: int = 1,
        mass: bool = False,
        prior_K: int = 1,
        rounding_mode: str = "soft",
        temperature: float = 1.0,
        checkpoint: bool = False,
        jvp_mode: str = "stop_gradient",
    ):
        super().__init__()
        self.dec = Decoder(dec_net)
        self.mass = mass
        if mass:
            self.enc = MassEncoder({**dec_net, "layer_types": list(reversed(dec_net["layer_types"]))})
            self.prior = LatentPrior(prior_K, patch_size=dec_net["patch_size"], in_chans=dec_net["in_chans"])
        else:
            self.enc = Encoder({**dec_net, "layer_types": list(reversed(dec_net["layer_types"]))})
            self.mu_p = nn.Parameter(torch.tensor(float(mu_p)))  # learnable prior mean, shared by all elements
            self.log_sigma_p = nn.Parameter(torch.tensor(math.log(sigma_p)))  # learnable prior std, as a log so it stays > 0
        self.lam, self.beta = lam, beta
        self.rounding_mode, self.temperature = rounding_mode, temperature
        self.checkpoint = checkpoint
        self.jvp_mode = jvp_mode
        self.lam_range = lam_range  # (lo, hi): forward draws lam per image log-uniformly on it; None: lam for all; eval: lam
        self.rt = dict(P_mean=P_mean, P_std=P_std, data_proportion=data_proportion, uniform=uniform_rt)  # decoder (r, t)
        # weights on the derivative corrections: decoder (1 - alpha) ||u - v||^2 + alpha ||V - v||^2, rate
        # (1 - gamma) KL_eps(mu, sigma) + gamma KL_V; 1, 1 is the full velocity loss, 0, 0 the plain Gaussian one
        self.alpha, self.gamma = alpha, gamma
        # rollout steps that carry the loss and its graph; the rest run without grad (None: all, full backprop)
        self.grad_steps = grad_steps
        # floor on the encoder's 1 - r (interior times in (0, 1 - min_gap)) and the decoder's t: the losses scale as
        # 1 / (1 - r)^2 and 1 / t^2, so near-0 gaps dominate the batch (logs/2026-12-14_*_check_time_spikes.log)
        self.min_gap = min_gap
        self.n_min, self.n_max = n_min, n_max  # encoder rollout steps per train batch, drawn uniformly in [n_min, n_max]
        self._compiled: dict = {}  # per-step loss functions set by compile(); empty means eager

    def prior_parameters(self):
        if self.mass:
            return self.prior.parameters()
        else:
            return [self.mu_p, self.log_sigma_p]

    def _maybe_checkpoint(self, fn, *args):
        if self.checkpoint and not self._compiled and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    @property
    def sigma_p(self) -> Tensor:
        """Prior standard deviation, exp of the learned log."""
        return self.log_sigma_p.exp()

    def compile(self, *args, **kwargs) -> None:
        """Compile the per-step functions (each JVP inside its region), not the whole rollout, so n never recompiles."""
        # jvp over an already-compiled enc.pred / dec.pred is not traced; compiling the functions that call jvp is.
        # The modules stay uncompiled, so state_dict keys and one_step are unchanged.
        if self.checkpoint:  # keep checkpoint inside the compiled function to avoid leaking a forward-AD level
            enc_fn = _checkpointed_encoder_velocity_single if self.mass else _checkpointed_encoder_velocity
            dec_fn = _checkpointed_decoder_distortion
        else:
            enc_fn = encoder_velocity_single if self.mass else encoder_velocity
            dec_fn = decoder_distortion
        self._compiled = {
            "enc": torch.compile(enc_fn, *args, **kwargs),
            "dec": torch.compile(dec_fn, *args, **kwargs),
        }

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """x [B, 3, H, W] in [0, 1] -> {codelength (bits), dec_dist, enc_dist, lam, beta}, each [B]."""
        B, dev = x.shape[0], x.device
        if self.mass:
            eps = self.prior.sample_like(x)  # [B, 3, H, W] prior sample
        else:
            eps = self.mu_p + self.sigma_p * torch.randn_like(x)  # [B, 3, H, W] prior sample: the encoder's target endpoint
        if self.lam_range is None:
            lam = torch.full((B,), self.lam, device=dev)
        else:
            lo, hi = self.lam_range
            lam = lo * (hi / lo) ** torch.rand(B, device=dev)  # [B] one lam per image, log-uniform on [lo, hi]
        mode = torch.zeros(B, dtype=torch.long, device=dev)  # 0 = lossy
        n = int(torch.randint(self.n_min, self.n_max + 1, ()))  # one step count for the batch, so shapes stay fixed
        inner = (1 - self.min_gap) * torch.rand(B, n - 1, device=dev).sort(dim=1).values  # [B, n-1] in (0, 1 - min_gap)
        s = torch.cat([torch.zeros(B, 1, device=dev), inner, torch.ones(B, 1, device=dev)], dim=1)  # [B, n+1] grid

        state, tangent = x, eps - x  # k = 1 starts at x, tangent along the straight path to eps
        enc_velocity = self._compiled.get("enc", encoder_velocity_single if self.mass else encoder_velocity)
        dec_distortion = self._compiled.get("dec", decoder_distortion)
        codelength = torch.zeros(B, device=dev)
        dec_dist = torch.zeros(B, device=dev)
        reg_total, mass_sum = torch.zeros(B, device=dev), torch.zeros(B, device=dev)
        kl_eps_sum, kl_v_sum, x_mse, v_mse = (torch.zeros(B, device=dev) for _ in range(4))  # [B] each, logging only
        loss_steps = list(range(1, n + 1)) if n == 1 else list(range(2, n + 1))  # step 1 only carries loss for jump (0, 1)
        partial = self.grad_steps is not None and self.grad_steps < len(loss_steps)
        # partial: loss on grad_steps of the loss-carrying steps, scaled to estimate their sum;
        # each enters from a detached state, so no gradient flows through earlier jumps and memory is flat in n
        chosen = (
            set((torch.randperm(len(loss_steps))[: self.grad_steps] + loss_steps[0]).tolist())
            if partial
            else set(loss_steps)
        )
        for k in range(1, n + 1):
            r, t = s[:, k - 1].contiguous(), s[:, k].contiguous()  # [B] each; contiguous so jvp tangents match under compile
            if k not in chosen:  # rollout only: no JVP, no loss, no graph
                with torch.no_grad():
                    if self.mass:
                        eps_hat = self.enc.pred(state, r, t, lam, mode)
                    else:
                        mu, sigma = self.enc.pred(state, r, t, lam, mode)  # 2 x [B, C, H, W]
                        eps_hat = mu + sigma * torch.randn_like(x)
                    tangent = (eps_hat - state) / (1 - r).view(-1, 1, 1, 1) # type: ignore
                    state = state + ((t - r) / (1 - r)).view(-1, 1, 1, 1) * (eps_hat - state) # type: ignore
                continue
            if partial:
                state, tangent = state.detach(), tangent.detach()
            w_rate = (1 - r).square()
            w = w_rate.view(-1, 1, 1, 1)
            if self.mass:
                V, eps_hat = self._maybe_checkpoint(
                    enc_velocity, self.enc, state, tangent, r, t, lam, mode, self.jvp_mode
                )  # (V, the encoder's own endpoint)
                y_hat = V + x
                y = quantize_latent(y_hat, self.rounding_mode, self.temperature)
                rate = mass_codelength(
                    y_hat, self.prior, self.prior.patch_size, self.rounding_mode, self.temperature
                )
                reg_total = reg_total + rounding_regularizer(y_hat, self.rounding_mode, self.temperature)
                mass_sum = mass_sum + rate.detach()  # [B] bits, logging only
            else:
                a, Bv, mu, sigma = self._maybe_checkpoint(
                    enc_velocity, self.enc, state, tangent, r, t, lam, mode, self.jvp_mode
                )
                kl_eps = kl_codelength(mu, sigma, self.mu_p, self.sigma_p)  # [B] bits of this step's latent, no derivatives
                kl_v = velocity_kl(a, Bv, x, self.mu_p, self.sigma_p)  # [B] bits of the velocity, with the JVP terms
                rate = (1 - self.gamma) * kl_eps + self.gamma * kl_v
                xi = torch.randn_like(x)  # [B, C, H, W] fresh noise per step, shared by eps_hat and y
                eps_hat = mu + sigma * xi  # rollout endpoint
                y = a + x + Bv * xi  # [B, C, H, W]
                kl_eps_sum, kl_v_sum = kl_eps_sum + kl_eps.detach(), kl_v_sum + kl_v.detach()  # [B] bits
            # option (d): (1 - r)^2 on the rate, t_d^2 on the decoder (training.typ, the right rescaling); logs unweighted
            codelength = codelength + w_rate * rate  # [B] over steps
            # decoder input y = V_theta + x (mass: the quantized y_hat); option (d): the encoder's gradient through y
            # is scaled by w = (1 - r)^2, the value of y is unchanged
            y = w * y + (1 - w) * y.detach()
            r_d, t_d, _ = sample_rt(B, device=dev, **self.rt)  # fresh decoder times per step
            t_d = t_d.clamp_min(self.min_gap)  # r_d <= t_d still holds; as pMF's 0.05 clip on t
            d, x_phi, v_err = self._maybe_checkpoint(
                dec_distortion, self.dec, x, y, r_d, t_d, lam, mode, self.alpha, self.jvp_mode
            )  # [B], x_phi, [B]
            dec_dist = dec_dist + t_d.square() * d  # [B]
            x_mse = x_mse + (x_phi.detach() - x).pow(2).flatten(1).mean(1)  # [B] per-element MSE of the decoder mean
            v_mse = v_mse + v_err.detach() / x[0].numel()  # [B] per-element ||V - v||^2
            tangent = (eps_hat - state) / (1 - r).view(-1, 1, 1, 1)  # rollout direction, constant along this jump
            state = state + ((t - r) / (1 - r)).view(-1, 1, 1, 1) * (eps_hat - state)  # re-noise r -> t toward eps_hat
        n_loss = 1 if n == 1 else n - 1  # step 1 carries loss only for the single jump (0, 1)
        step_scale = n_loss / len(chosen)
        codelength, dec_dist = codelength * step_scale, dec_dist * step_scale  # [B] each
        if self.mass:
            reg_total, mass_sum = reg_total * step_scale, mass_sum * step_scale  # [B] each
        k, hw = len(chosen), x.shape[-2] * x.shape[-1]
        if self.mass:
            mass_bpp = mass_sum / hw
            terms = {  # [B] each, logging only
                "kl_target_bpp": mass_bpp,
                "kl_velocity_bpp": torch.zeros(B, device=dev),
                "mass_bpp": mass_bpp,
                "x_psnr": 10 * torch.log10(k / x_mse),
                "v_psnr": 10 * torch.log10(k / v_mse),
            }
        else:
            terms = {  # [B] each, logging only: KLs in bpp (scaled to the loss steps), distortions as PSNR averaged over steps
                "kl_target_bpp": kl_eps_sum * step_scale / hw,
                "kl_velocity_bpp": kl_v_sum * step_scale / hw,
                "x_psnr": 10 * torch.log10(k / x_mse),  # decoder mean vs x at the sampled (r, t), not a one-step recon
                "v_psnr": 10 * torch.log10(k / v_mse),  # velocity space, unbounded values: for trends only
            }
        enc_dist = torch.zeros(B, device=dev)  # dropped: the velocity KL replaces the straight-path JVP loss
        out = {
            "codelength": codelength,
            "dec_dist": dec_dist,
            "enc_dist": enc_dist,
            "lam": lam,
            "beta": torch.full((B,), self.beta, device=dev),
            **terms,
        }
        if self.mass:
            out["reg"] = reg_total
        return out

    @torch.no_grad()
    def one_step(self, x: Tensor, lam: float | None = None) -> dict[str, Tensor]:
        """One-step code of x [B, 3, H, W] in [0, 1] at lam (default self.lam): per-image PSNR (dB), rate bpp, x_phi."""
        B, _, H, W = x.shape
        zero, one = torch.zeros(B, device=x.device), torch.ones(B, device=x.device)
        lam = torch.full((B,), self.lam if lam is None else lam, device=x.device)
        mode = torch.zeros(B, dtype=torch.long, device=x.device)
        if self.mass:
            y = self.enc.pred(x, zero, one, lam, mode)  # zeta_0 = x, jump r = 0 -> t = 1 lands on the endpoint
            z = quantize_latent(y, self.rounding_mode, self.temperature)
            x_phi, _ = self.dec.pred(z, zero, one, lam, mode)  # z_1 = quantized endpoint, jump t = 1 -> r = 0
            rate = mass_codelength(y, self.prior, self.prior.patch_size, self.rounding_mode, self.temperature)
        else:
            mu, sigma = self.enc.pred(x, zero, one, lam, mode)  # zeta_0 = x, jump r = 0 -> t = 1 lands on the endpoint
            x_phi, _ = self.dec.pred(mu, zero, one, lam, mode)  # z_1 = eps_hat = mu, jump t = 1 -> r = 0
            rate = kl_codelength(mu, sigma, self.mu_p, self.sigma_p)
        mse = (x_phi.clamp(0, 1) - x).pow(2).flatten(1).mean(1)  # [B, 3, H, W] -> [B]
        bpp = rate / (H * W)  # bits per pixel
        return {"psnr": 10 * torch.log10(1 / mse), "bpp": bpp, "x_phi": x_phi}


if __name__ == "__main__":
    net_dict = {
        "in_chans": 3,
        "out_chans": 6,
        "patch_size": 8,
        "embed_dim": 32,
        "head_dim": 16,
        "layer_types": ["attn", "attn", "conv"],
        "dw_kernel": 3,
        "ffn_ratio": 2.0,
        "ffn_layer": "mlp",
        "n_registers": 2,
        "cond_inputs": ("lam", "mode"),
    }
    mymodel = TuneableCodec(net_dict, 1000.0, 1e-4, lam_range=(0.001, 1048.0))
    myimgs = torch.randn(2, 3, 256, 256)
    losses = mymodel(myimgs)
