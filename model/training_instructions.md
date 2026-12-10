# Training instructions: tuneable-step codec

This file tells a future session how to train the P0 networks (`model/model_instructions.md`). The losses are derived in `.reports/notes/content/training.typ`, and the time convention is that file's: image x at time 0, latent eps at time 1, r <= t.

## 1. Scope and rules

- `AGENTS.md` applies in full (CLASS/PIECE, one piece per turn, at most 1 file and about 60 lines, smoke-run with a logged CHECK). Read `.claude/napkin.md` first.
- No heavy runs on the laptop: CPU smoke runs only, on tiny configs. Real runs go to the GPU server (`.helpful/terminal_commands_server.md`, napkin "Training server" entry); write them for the server and say they were not run locally.
- Reuse the existing loop: `trainer.py`, `model/model.py` `Model` (optimizer, grad clip, skip on a non-finite grad, checkpoints), `utils/train_model.py`, `PatchDataset`. `Model` calls `loss_f(net(x), target)`, so the new net returns a dict of loss terms and `loss_f` sums them, as `rd_loss` does now.

## 2. Code needed before any run (each item is one or more pieces)

1. **Adapter** `A`: DINOv3 tokens [B, N16, D_dino] -> Linear D_dino -> C*16*16 per token -> pixel-shuffle unpatchify at DINOv3's fixed patch 16 -> shallow per-pixel MLP (1 hidden layer) -> eps [B, C, H, W]. It does not depend on the codec's patch size.
2. **Teacher**: frozen DINOv3 from `third_party/dinov3` (`hubconf.py`), smallest ViT/16, run under `torch.no_grad`. Its weights are not in the repo: ask the user for the file path, and do not download anything.
3. **(r, t) sampler**: per sample, two logit-normal draws sorted so r <= t (pMF practice); a fraction of samples get r = t (flow-matching samples). Encoder and decoder draw their pairs independently.
4. **Loss terms**: the Gaussian-encoder form of `training.typ` ("Gaussian encoder with a KL codelength"), because its KL rate needs no quantiser or prior PMF. V_theta = u - (t-r) sg(du/dr) and V_phi = u + (t-r) sg(du/dt), each JVP by `torch.func.jvp` with tangent (dr = 1, dzeta = eps - x) or (dt = 1, dz = eps_hat - x). Check each term against `claude_temp/check_loss_expansion.py` and `check_gaussian_sections.py` on a toy input before training.
5. **Net wrapper**: an `nn.Module` holding Encoder, Decoder and A (teacher outside the optimizer) whose forward returns the dict {codelength, dec_dist, enc_dist, lam, beta}. `loss_f` = codelength + lam * (dec_dist + beta * enc_dist). `Net_arch` (DMCI) stays untouched; `trainer.py` picks the net by a config flag.
6. **Eval**: one-step decode, eps_hat = mu_theta from the encoder at r = 0 with t = 1, then the decoder at t = 1 with r = 0; report PSNR and the KL rate in bpp on the fixed test crops.

## 3. Sanity train run

Goal: show that the model learns, not that it is good. Run in two stages and stop at the first failure.

**Stage A, overfit one batch** (laptop, CPU, tiny config from `model_instructions.md`): 8 crops of 64x64, 300 steps, Adam lr 1e-3. Pass: every loss term falls by more than 10x and no step is skipped.

**Stage B, small-data run** (server, 1 GPU):

| Setting | Value | Why |
|---|---|---|
| Data | a 2,000-image manifest from `inputs/manifest.jsonl` (image-level 90/10 split, as now) | small enough to finish in about an hour |
| Crops | 256x256, batch 32 | the current pipeline's patch size |
| Encoder and decoder | patch 16, embed_dim 384, head_dim 64, depth 8, decoder blocks [attn, conv] x 4, encoder the mirror (`model_instructions.md` section 6), ffn mlp x2 | the smallest search point that has both block types |
| Optimizer | AdamW lr 1e-4, 500 warmup steps, then constant; clip_norm 1.0; bf16 autocast | conservative; the DMCI peak of 3e-4 diverged once (napkin) |
| Steps | 10,000, test every 1,000 | |
| lam, beta | one fixed lam (mode 0, lossy); beta = 0.1 | the notes ask for a small beta |
| r = t fraction | 0.75 for both networks | mostly flow matching, so the JVP terms stay small early on |

Pass criteria:
- Train loss and each term fall; no run of skipped steps.
- One-step test PSNR clearly above the PSNR of decoding a constant (the mean image).
- The KL rate is finite and below its value at step 0, and sigma_theta does not collapse to 0 everywhere.
- Decoding from eps_hat of the wrong image gives a lower PSNR, so the decoder uses the latent.

Log every run through `get_logger` / `Writer`. Record the outcome in the napkin, and in a log file under `logs/`.

## 4. Architecture search (NAS)

The search samples the **decoder**. The encoder is derived from it, and the adapter is fixed.

**Search space.** The knobs of `model_instructions.md` section 6 (patch_size, embed_dim, head_dim, depth, block genes, dw_kernel, ffn_ratio, ffn_layer), sampled with Optuna (installed: 5.1.0). They set the decoder's `Backbone` arguments, with `layer_types = layer_types_from_genes(genes, depth)`.

**Encoder = mirrored decoder, no weight sharing.**
- Build a second `Backbone` with the same arguments, except `layer_types = list(reversed(decoder_layer_types))`. Its parameters are separate; nothing is tied to the decoder.
- Example: decoder patchify -> attn -> attn -> conv -> unpatchify gives encoder patchify -> conv -> attn -> attn -> unpatchify. Both ends stay patchify/unpatchify, because both networks map an image-sized state to an image-sized endpoint (C, H, W).
- Registers follow from the existing rule (only if `layer_types[0] == "attn"`), so the encoder has registers when the decoder's last block is attention.

**Adapter, not searched.** As in section 2: DINOv3 tokens -> Linear D_dino -> C*16*16 -> unpatchify at patch 16 -> per-pixel MLP (1 hidden layer, fixed width) -> eps. It does not depend on the sampled patch_size, so every trial uses the same adapter.

**Constraint.** Before allocating anything on the GPU, build encoder + decoder on CPU and prune the trial if `count_params(encoder) + count_params(decoder)` is above 200 M (the existing cap). The adapter is not counted.

**One trial** is a short version of the Stage B run in section 3: same data, crops, optimizer and fixed lam, beta; its own budget of steps, tested at fixed intervals.
- Objective: test loss at the fixed lam, codelength + lam * dec_dist, on the fixed test crops after one-step decoding. enc_dist is left out, because beta only shapes training.
- Report the test loss at each interval to Optuna and use a median pruner, so poor trials stop early.
- Record decoder parameter count and one-step decode time as trial attributes, to read the size-quality trade-off afterwards.

**Running it.** One trial per GPU, 8 workers on the server sharing one Optuna storage file under `/tmp/mlc` (journal storage, which several processes can write). Do not run trials on the laptop. A CPU smoke test builds 3 sampled architectures, checks the encoder's layer list is the reverse of the decoder's, and runs one forward pass of each on a tiny input.
