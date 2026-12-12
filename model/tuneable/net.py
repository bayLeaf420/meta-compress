import torch
from torch import Tensor, nn

from model.tuneable.codec import Decoder, Encoder
from model.tuneable.losses import decoder_distortion, encoder_distortion, kl_codelength
from model.tuneable.sampling import sample_rt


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
        lam_range: tuple[float, float] | None = None,
    ):
        super().__init__()
        self.dec = Decoder(dec_net)
        self.enc = Encoder({**dec_net, "layer_types": list(reversed(dec_net["layer_types"]))})
        self.lam, self.beta, self.mu_p, self.sigma_p = lam, beta, mu_p, sigma_p
        self.lam_range = lam_range  # (lo, hi): forward draws lam per image uniformly on it; None: lam for all; eval: lam
        self.rt = dict(P_mean=P_mean, P_std=P_std, data_proportion=data_proportion)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """x [B, 3, H, W] in [0, 1] -> {codelength (bits), dec_dist, enc_dist, lam, beta}, each [B]."""
        B, dev = x.shape[0], x.device
        eps = self.mu_p + self.sigma_p * torch.randn_like(x)  # [B, 3, H, W] prior sample: the encoder's target endpoint
        if self.lam_range is None:
            lam = torch.full((B,), self.lam, device=dev)
        else:
            lam = torch.empty(B, device=dev).uniform_(*self.lam_range)  # [B] one lam per image
        mode = torch.zeros(B, dtype=torch.long, device=dev)  # 0 = lossy
        r_e, t_e, _ = sample_rt(B, device=dev, **self.rt)
        r_d, t_d, _ = sample_rt(B, device=dev, **self.rt)  # drawn independently of the encoder's pair
        noise = torch.randn_like(x)
        enc_dist, mu, sigma, eps_hat = encoder_distortion(self.enc, x, eps, r_e, t_e, noise, lam, mode)
        dec_dist, _ = decoder_distortion(self.dec, x, eps_hat, r_d, t_d, lam, mode)
        codelength = kl_codelength(mu, sigma, self.mu_p, self.sigma_p)
        return {
            "codelength": codelength,
            "dec_dist": dec_dist,
            "enc_dist": enc_dist,
            "lam": lam,
            "beta": torch.full((B,), self.beta, device=dev),
        }

    @torch.no_grad()
    def one_step(self, x: Tensor, lam: float | None = None) -> dict[str, Tensor]:
        """One-step code of x [B, 3, H, W] in [0, 1] at lam (default self.lam): per-image PSNR (dB), KL bpp, x_phi."""
        B, _, H, W = x.shape
        zero, one = torch.zeros(B, device=x.device), torch.ones(B, device=x.device)
        lam = torch.full((B,), self.lam if lam is None else lam, device=x.device)
        mode = torch.zeros(B, dtype=torch.long, device=x.device)
        mu, sigma = self.enc.pred(x, zero, one, lam, mode)  # zeta_0 = x, jump r = 0 -> t = 1 lands on the endpoint
        x_phi, _ = self.dec.pred(mu, zero, one, lam, mode)  # z_1 = eps_hat = mu, jump t = 1 -> r = 0
        mse = (x_phi.clamp(0, 1) - x).pow(2).flatten(1).mean(1)  # [B, 3, H, W] -> [B]
        bpp = kl_codelength(mu, sigma, self.mu_p, self.sigma_p) / (H * W)  # bits per pixel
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
