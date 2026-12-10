# Model instructions (P0): tuneable-step codec backbone

This file tells a future session how to write P0, the hand-written backbone network used for both the encoder and the decoder of the tuneable encode/decode-step codec (design from tuneable.pdf). It covers model code only.

## 1. Scope and rules

- Delivers: model code only. Not in scope: losses, training loop, Optuna search code, Hydra config files, changes to `model/model_arch.py` (Net_arch still subclasses DCVC's DMCI; switching it is a later, separate task).
- The model must: run in lossy and lossless mode; condition on the two flow times `r <= t`, rate weight `lam` (lambda), and a `mode` class (0 = lossy, 1 = lossless); stack a per-layer mix of global-attention ViT blocks and ConvNeXt depthwise-conv blocks; expose every architecture knob the NAS searches as a constructor argument (see section 6).
- `AGENTS.md` applies in full: declare CLASS and PIECE first, one piece per turn, at most 1 file and about 60 added lines per turn, smoke-run every piece and give a copy-pasteable CHECK, log runs per the Evidence section. Read `.claude/napkin.md` at the start.
- Sourcing (Code Sourcing case 2): reuse `previous-code/prev-code-2/layers/` (already adapted from DINOv3; keep its license headers) and patterns from `previous-code/prev-code-1/`. When copying from `previous-code/`, add a comment `# adapted from previous-code/<path>` saying what changed and why.
- Do not port model code from `third_party/JiT` or `third_party/pMF`; they are references for the training algorithm and inference only. Never edit anything under `third_party/`.
- The DINOv3 headers in `previous-code/prev-code-2/layers/*.py` point to `third_party/dinov3/LICENSE.md`, which does not exist in this repo. Tell the user; do not add it yourself (a `third_party/` change is a separate task).
- House style: simple type annotations, no jaxtyping (`prev-code-1` uses jaxtyping: strip it when adapting), one-line docstrings, shape comments at the line where a tensor op happens, e.g. `x = self.dwconv(x)  # [B, D, h, w] -> [B, D, h, w] depthwise kxk`.
- No package installs. Everything needed is already present: torch, and scipy (for the DCT basis in `scipy.fft.dct`).
- Laptop smoke runs: CPU only, tiny configs (e.g. embed_dim 64, head_dim 64, patch 8, depth 2, 32x48 input). No heavy runs locally.

## 2. Folder layout

```
model/tuneable/
  __init__.py
  layers/            # copied from previous-code/prev-code-2/layers, imports fixed only
    attention.py     # SelfAttention with factorised spiral RoPE (skips prefix tokens)
    spiral_rope.py   # SpiralRopeTables: precomputed 1-D cos/sin tables, pixel units, no learned weights (section 5)
    ffn_layers.py    # Mlp, SwiGLUFFN
    rms_norm.py      # RMSNorm
  embed.py           # Patchify (DCT), Unpatchify (IDCT), ScalarEmbedding, ClassEmbedding
  conditioning.py    # Conditioner (embeddings -> c), SharedModulation S(c), per-block modulation (s_i, E_i)
  blocks.py          # AttnBlock (global ViT + adaLN), ConvBlock (ConvNeXt + adaLN)
  backbone.py        # Backbone, layer_types_from_genes, count_params
  codec.py           # Encoder / Decoder wrappers: one Backbone each, pred and step integration
```

- Tests mirror the source path: `tests/model/tuneable/test_<file>.py` (a `tests/model/` package already exists). Checks are pytest tests; CHECK is the pytest command; pytest's report-log writes the log to `logs/test_logs/<timestamp>_results.jsonl` automatically (no tee).
- Do not touch: `model/model_arch.py`, `model/model.py`, `trainer.py`, `config/`, `third_party/`.
- Swin code is not carried over: do not copy `SwinBlock` from `previous-code/prev-code-2/layers/block.py` or `previous-code/prev-code-2/layers/swin_layers.py`.

## 3. Interfaces

```python
Backbone(in_chans: int, out_chans: int, patch_size: int, embed_dim: int, head_dim: int, layer_types: list[str], dw_kernel: int, ffn_ratio: float, ffn_layer: str, n_registers: int, cond_inputs: tuple[str, ...], rope_max_period_px: float = 4096.0)

Backbone.forward(x, r, t, lam=None, mode=None) -> Tensor
```

| Argument | Shape / type | Meaning |
|---|---|---|
| x | [B, in_chans, H, W] | input state; H and W divisible by patch_size (assert it); any H, W up to 1024x1024 or more (size-agnostic, no fixed resolution). Callers pad right/bottom to a multiple of patch_size (replicate or reflect, not zeros) and crop outputs back, as DCVC's `get_padding_size` (`third_party/DCVC/src/models/common_model.py:103-108`); `Backbone` itself does not pad |
| r | [B] float in [0, 1] | earlier time of the jump; the encoder's input state is at r |
| t | [B] float in [r, 1] | later time of the jump; the decoder's input state is at t. Encoder t = 1 or decoder r = 0 means jump to the endpoint in one step |
| lam | [B] float > 0, or None | rate-distortion weight; required only when "lam" is in cond_inputs |
| mode | [B] long, or None | 0 lossy, 1 lossless; required only when "mode" is in cond_inputs |
| return | [B, out_chans, H, W] | raw output |

- Encoder: Backbone(in_chans=3, out_chans=6). Split the output: mu_y = out[:, :3], b_y = softplus(out[:, 3:]) (positive scale, as in `previous-code/prev-code-1/model/model.py:140-170` FinalLayer).
- Decoder: Backbone(in_chans=3, out_chans=6), same split into mu_x, b_x.
- Flow state conventions (pMF convention, decided 2026-12-09): one time axis for both networks, image x at time 0 and latent e at time 1, always r <= t, and times are passed as (r, t), never as a gap. Velocities point from image to latent (target v = e - x).
  - Encoder: input zeta_r = r*e + (1-r)*x; predicts e_theta = enc(zeta_r, r, t, lam); u_theta = (e_theta - zeta_r)/(1-r); jumps forward from r to t (`Encoder.endpoint_time = 1`); training uses V_theta = u_theta - (t-r) du_theta/dr.
  - Decoder: input z_t = t*e_hat + (1-t)*x; predicts x_phi = dec(z_t, r, t, lam); u_phi = (z_t - x_phi)/t; jumps back from t to r (`Decoder.endpoint_time = 0`); training uses V_phi = u_phi + (t-r) du_phi/dt.
  - One jump moves the share \|t - r\| / \|endpoint_time - t_in\| of the way from the state to the predicted endpoint, t_in being r (encoder) or t (decoder) (`codec.py` `jump`). How (r, t) are sampled in training is out of scope for P0.
  - `.reports/notes/content/training.typ` derives the losses in this convention; its algebra is checked by `claude_temp/check_loss_expansion.py` and `claude_temp/check_gaussian_sections.py`. The previous convention (e at 0, x at 1, t <= r, step size dt fed to the network) is retired everywhere.

## 4. Conditioning

### Conditioning vector c

- c = sum of embeddings, each [B, D] with D = embed_dim: `ScalarEmbedding(r)` + `ScalarEmbedding(t)` (always), + `ScalarEmbedding(lam)` if "lam" in cond_inputs, + `ClassEmbedding(mode)` if "mode" in cond_inputs. Each input has its own embedder. Source: `previous-code/prev-code-2/layers/embedder.py:78-128`.
- The NAS uses cond_inputs = ("r", "t"); the full model uses ("r", "t", "lam", "mode").
- Input scaling: `ScalarEmbedding` uses sinusoids with max_period 10000, so raw values in [0, 1] only vary its low-frequency features. Feed r*1000 and t*1000 (DiT convention) and log(lam) (lam spans orders of magnitude).
- Lossless samples have no lam: multiply the lam embedding by (mode == 0) so it is zero in lossless mode. Use a placeholder lam (e.g. 1.0) before the log so no NaN appears.
- mode convention: 0 lossy, 1 lossless (as in `previous-code/prev-code-1/model/losses.py` `_sample_lam_mode`). `ClassEmbedding(2, D)` has 3 rows; index 2 is a reserved spare slot, unused.

### Shared modulation S(c) (adaLN-single)

- S(c) = Linear(SiLU(c)), D -> 6D, computed once per forward pass and shared by all blocks. Zero-initialise this Linear's weight and bias.
- Split S(c) into six [B, D] chunks: shift1, scale1, gate1 (attention branch), shift2, scale2, gate2 (FFN branch).
- Precedents: DiT (adaLN-Zero), PixArt-alpha (adaLN-single, one shared modulation MLP).

### Per-block modulation

- Attention block i owns s_i in R^{6D} (init ones) and E_i in R^{6D} (init zeros); its modulation is m_i = s_i * S(c) + E_i (elementwise). Conv block i owns s_i, E_i in R^{3D} and applies them to the FFN slice (shift2, scale2, gate2) only.
- The per-block scale s_i is a project-specific extension of adaLN-single (no published precedent known); s_i = 1 recovers plain adaLN-single.
- modulate(x, shift, scale) = x * (1 + scale) + shift, as `modulate` in `third_party/JiT/model_jit.py:13`. Shift/scale/gate broadcast over tokens as [B, 1, D].
- Norms before modulation have no learned affine: `nn.LayerNorm(D, elementwise_affine=False)` (the affine comes from the modulation).
- At init S(c) = 0 and E_i = 0, so every gate is 0 and every block is the identity (adaLN-Zero behaviour). Tests should assert this.

## 5. Blocks

### AttnBlock (global ViT + adaLN)

- Adapt `SelfAttentionBlock` from `previous-code/prev-code-2/layers/block.py:27-145`: drop the drop_path / sample-drop branch and LayerScale; add the modulation.
- Input x: [B, R + N, D], registers first, then N = (H/p)*(W/p) image tokens.
- Forward: h = modulate(norm1(x), shift1, scale1); h = attn(h, rope=(cos_y, sin_y, cos_x, sin_x)); x = x + gate1 * h; then h = modulate(norm2(x), shift2, scale2); h = ffn(h); x = x + gate2 * h.
- RoPE: **spiral** 2-D RoPE in **pixel units** (replaces the axial DINOv3 version, which normalised coordinates to [-1, 1] per image so "one token apart" changed meaning with image size). Derivations of the precision choices: `.reports/notes/content/rope_rounding.typ`.
  - pair (k, m) of a head is rotated by theta = omega_m,k * (x cos phi_k + y sin phi_k); K = 4 directions phi_k spread over [0, pi), M = head_dim / (2K) frequencies per direction (assert head_dim % (2K) == 0);
  - coordinates = (index + 0.5) * patch_size, in pixels, not centred and never divided by H or W;
  - periods: one geometric ladder of K*M periods from `min_period = 2 * patch_size` (Nyquist on the token grid) to `max_period = rope_max_period_px` (default 4096, about the largest image side); direction k takes every K-th period, so directions are staggered;
  - factorised: theta = theta_y + theta_x, so only 1-D tables cos_y, sin_y [max_tokens, K, M] and cos_x, sin_x [max_tokens, K, M] are stored; `max_tokens = ceil(rope_max_period_px / patch_size)`, sliced to [:h] and [:w] per forward;
  - tables are precomputed once at init: angles in fp64, cos/sin stored as fp32 buffers (`persistent=False`), so no angle is formed at run time; keep the model in fp32 under autocast, since `.to(bf16)` would cast the buffers;
  - `spiral_rope_apply` (`attention.py`) pairs adjacent channels, builds cos/sin(theta_y + theta_x) by broadcasting, and rotates in the tables' dtype (fp32), casting back to q/k's dtype; under `torch.compile` the broadcast products fuse and are not materialised;
  - leave coordinate shift/jitter/rescale off; long-period components are only learned if training shows long offsets, so large-image inference needs a final training stage at large crops (a training-side task, not P0).
- `SelfAttention.apply_rope` leaves the first (sequence length - h*w) tokens un-rotated, so registers get no RoPE automatically.
- Registers pass through the same norm and modulation as image tokens.

### ConvBlock (ConvNeXt + adaLN)

- Works on the token grid [B, D, h, w] with h = H/p, w = W/p.
- Forward: h = depthwise Conv2d(D, D, kernel=dw_kernel, padding=dw_kernel//2, groups=D) on x; permute to [B, h, w, D]; h = modulate(norm(h), shift, scale); h = ffn(h); x = x + gate * h (shift, scale, gate from the block's FFN-slice modulation).
- Same ffn_layer class as the attention blocks.
- Precedent: ConvNeXt block (Liu et al. 2022). The `convnext.py` files in `third_party/pMF/models/` and `third_party/BiFlow/models/` are classifiers used for a perceptual loss: do not copy them.

### Registers

- nn.Parameter of shape [1, R, D], R = n_registers, explicitly initialised with trunc_normal_(std=0.02) (Darcet et al. 2023, "Vision Transformers Need Registers").
- Prepended once, before the first block; carried through attention blocks; dropped when the first ConvBlock is reached and never re-added. If layer_types has no "attn" entries, registers are unused.

### FFN

- ffn_layer "mlp" -> `Mlp`, "swiglu" -> `SwiGLUFFN` from `previous-code/prev-code-2/layers/ffn_layers.py` (the name-to-class dict is in `previous-code/prev-code-2/model/pmf_swin_model.py:10-16`); hidden width = int(D * ffn_ratio).

## 6. Search-exposed configuration

Every searchable value reaches the model as a `Backbone` constructor argument; no knob may need a code edit, and nothing is hard-coded to an input size. The search samples the decoder. The encoder is built with the same arguments except `layer_types = list(reversed(decoder_layer_types))` (mirrored order, separate weights, no sharing); both keep patchify at the start and unpatchify at the end. The adapter (DINOv3 features -> eps) is not part of the search. See `model/training_instructions.md` section 4.

| Knob | Values in the search | Backbone argument | Note |
|---|---|---|---|
| patch_size | 8, 16, 32 | `patch_size` | |
| embed_dim | 384, 512, 768, 1024 | `embed_dim` | |
| head_dim | 64, 128 | `head_dim` | `num_heads = embed_dim // head_dim`; assert divisible |
| depth | 4-24, step 2 | `len(layer_types)` | same for both networks (the encoder mirrors the decoder) |
| block_0 ... block_23 | "attn", "conv" | `layer_types = genes[:depth]` | decoder's order; the encoder uses the reverse. One gene per layer; all-attention and all-conv are both allowed |
| dw_kernel | 3, 5, 7 | `dw_kernel` | unused when no conv blocks |
| ffn_ratio | 2, 3, 4 | `ffn_ratio` | |
| ffn_layer | "mlp", "swiglu" | `ffn_layer` | |
| n_registers | fixed (e.g. 4), not searched | `n_registers` | |
| cond_inputs | ("r", "t") in the search | `cond_inputs` | full model: ("r", "t", "lam", "mode") |

Required helpers in `backbone.py`:

- `layer_types_from_genes(genes: list[str], depth: int) -> list[str]` returns `genes[:depth]`.
- `count_params(module: nn.Module) -> int` returns the number of trainable parameters. The search's 200 M cap applies to encoder + decoder combined; the search builds both on CPU and counts before moving anything to GPU.

## 7. Lossy vs lossless

- One network serves both modes; the mode embedding tells it which. Outputs are always 6 channels split into (mu, b), b = softplus(raw).
- Lossless: the decoder's (mu_x, b_x) parameterise a discretised per-pixel likelihood (the loss is not part of P0; when it is written, its bin width is 1/255 because data is uint8 / 255).
- Lossy: mu_x is the reconstruction; lam is embedded as log(lam).
- The encoder outputs (mu_y, b_y) in both modes.
- Loss reporting (for when the loss is written, not P0): next to its scalar `loss_f`, a loss supplies `terms_f(output) -> dict[str, scalar tensor]`, passed as `Model(..., terms_f=...)`. `train_model` logs each term as `train_terms/<name>`, so the terms share one wandb section; they are overlaid in one panel by hand in the wandb UI. Every term is unweighted (no lam) and in bpp (bits per pixel: divide by H*W, not by H*W*3, so raw 8-bit RGB is 24 bpp). Lossless terms are codelengths already: KL and discretised pixel NLL, each divided by ln 2 * H * W. A lossy MSE term is reported as a distortion proxy in bpp, not a model codelength: -log2 of the 8-bit residual under one zero-mean Gaussian with variance = MSE, `3 * 0.5 * log2(2*pi*e * (mse/3) * 255**2)`, with mse summed over the 3 channels per pixel in [0, 1] units (see `rd_terms` in `model/model.py`), which approximates the term only while the residual std is above about one 8-bit level.
- Output head: a final `nn.LayerNorm(D, elementwise_affine=False)` modulated by the shared S(c) (shift1, scale1 slice) with its own s_f, E_f in R^{2D} (init ones / zeros), then `Unpatchify` (`previous-code/prev-code-2/layers/embedder.py:53-76`: 1x1 conv from D to p^2 * out_chans, then the IDCT as a transposed conv) with out_chans = 6. Input side: `Patchify` (`previous-code/prev-code-2/layers/embedder.py:24-50`: orthonormal DCT conv initialised from `scipy.fft.dct`, identity-at-init gate, near-identity 1x1 projection).
- Tokens [B, N, D] and grid [B, D, h, w] are converted inside `Backbone` wherever the block type changes.

## 8. Known pitfalls from previous-code

- `previous-code/prev-code-2/model/pmf_swin_model.py` creates its prefix tokens with `torch.empty` and never initialises them. Every new `nn.Parameter` (registers, s_i, E_i) must be initialised explicitly.
- `previous-code/prev-code-1/model/losses.py:22` defaults `bin_width` to 1/256 while data is uint8 / 255, and `latent_KL` (`losses.py:138`) defaults its prior mean to 1.0. Neither belongs in P0; do not copy these defaults.
- `pmf_swin_model.py` set shift_size equal to window_size (no cross-window mixing). Irrelevant now that Swin is dropped; do not reintroduce windows.
- Strip jaxtyping annotations when adapting `prev-code-1` code.
- The DINOv3 license file referenced by the copied headers is missing (see section 1).
- `Patchify`'s near-identity init (`init.dirac_` on the 1x1 projection, `previous-code/prev-code-2/layers/embedder.py:14-44`) keeps only the first `embed_dim` DCT channels, and `dct_conv_weight` orders them channel-major (all of R's coefficients, then G's, then B's). Whenever `embed_dim < patch_size**2 * in_chans` (most search configs, e.g. patch 16 gives 768 channels against embed_dim 384 or 512), whole colour channels start at zero: at patch 16 and embed_dim 512, B is dropped entirely. Verified with `init.dirac_` on a [512, 768, 1, 1] weight: input channels 0-511 kept.
  **Fix (decided): order the DCT output channels frequency-first.** Sort coefficients by the key (u + v, u, channel), i.e. zigzag over frequency with R, G, B interleaved at each frequency. Apply the same permutation to the `dct_conv_weight` used by `Unpatchify`, so its transposed conv stays the exact inverse. `dirac_` then keeps the lowest frequencies of all three channels (patch 16, embed_dim 512: about 170 of each channel's 256 coefficients). State this change in `embed.py`'s `# adapted from` comment.

## 9. Piece order

One piece per turn, in this order, each with its pytest in `tests/model/tuneable/`; the CHECK is that pytest command.

| # | Piece | Test asserts |
|---|---|---|
| 1 | Copy `attention.py`, `ffn_layers.py`, `rms_norm.py` into `model/tuneable/layers/` (imports fixed only) and `rope.py` with the pixel-unit mode from section 5. Four files exceed the 1-file rule: ask the user to approve this as one turn | imports work; `SelfAttention` with RoPE on [2, R + N, D] keeps the shape; the RoPE angle difference between horizontally adjacent tokens is identical on a 4x4 and a 64x64 grid (size-agnostic) |
| 2 | `embed.py` | Patchify then Unpatchify is close to identity at init when `embed_dim >= patch_size**2 * in_chans` (e.g. patch 4, in_chans 3, embed_dim 64); shapes for non-square input (see the `Patchify` pitfall in section 8) |
| 3 | `conditioning.py` | c is [B, D]; S(c) is [B, 6D] and zero at init; the lam embedding is zero when mode == 1 |
| 4 | `AttnBlock` in `blocks.py` | output equals input at init; shape kept with registers present |
| 5 | `ConvBlock` in `blocks.py` | output equals input at init; shape kept |
| 6 | `Backbone` in `backbone.py` | output [B, 6, H, W] for all-attn, all-conv and mixed layer_types, on a non-square input (e.g. 32x48) |
| 7 | `layer_types_from_genes`, `count_params` | exact parameter count for a tiny config, computed by hand in the test |
| 8 | `codec.py` Encoder / Decoder | output shapes; b > 0 |

- After piece 8, stop and report; wiring into `Net_arch`, losses, and the Optuna objective are separate tasks.
- Status (2026-12-08): pieces 1-8b are done and the 40 tests in `tests/model/tuneable` pass. After piece 8 the axial RoPE was replaced by factorised spiral RoPE (section 5; `rope.py` deleted, `spiral_rope.py` added, `rope_max_period_px` default 4096). Rows of the table above that mention `rope.py` describe what piece 1 originally did.
- Status (2026-12-09): switched to the pMF time convention above (x at 0, e at 1, r <= t) and replaced the `dt` input by the second time `r` in `Conditioner`, `Backbone.forward`, `Encoder/Decoder.pred` and `jump`; the 40 tests pass (latest run after the codec.py docstring update: `logs/2026-12-09_18-14-50_p0_tests.log`).
