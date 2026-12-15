"""Plot W&B history of run xw610pjx and print per-phase summary numbers for the report."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = ".reports/run_xw610pjx/figures"
df = pd.read_parquet("wandb_run_data.parquet")
STEPS_PER_EPOCH = 58
tr = df.dropna(subset=["train_loss"]).copy()
tr["epoch"] = tr["_step"] / STEPS_PER_EPOCH
te = df.dropna(subset=["test_rd_area"]).copy()
te["epoch"] = te["_step"] / STEPS_PER_EPOCH
lr = df.dropna(subset=["lr"]).copy()
lr["epoch"] = lr["_step"] / STEPS_PER_EPOCH
ep = tr.groupby(tr["epoch"].astype(int)).median(numeric_only=True)  # per-epoch median of logged train steps

panels = [("train_loss", True), ("train_terms/kl_target_bpp", True), ("train_terms/kl_velocity_bpp", True),
          ("train_terms/x_psnr", False), ("train_terms/v_psnr", False), ("grad_norm", True)]
fig, axes = plt.subplots(3, 2, figsize=(10, 9), sharex=True)
for ax, (k, logy) in zip(axes.flat, panels):
    ax.plot(tr["epoch"], tr[k], lw=0.3, alpha=0.35, color="tab:gray")
    ax.plot(ep.index, ep[k], lw=1.2, color="tab:blue")
    ax.set_yscale("log" if logy else "linear"); ax.set_title(k)
    for x in (50, 250): ax.axvline(x, ls="--", color="k", lw=0.6)
for ax in axes[-1]: ax.set_xlabel("epoch")
fig.tight_layout(); fig.savefig(f"{OUT}/train_terms.png", dpi=150)

fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
axes[0].plot(lr["epoch"], lr["lr"]); axes[0].set_ylabel("lr")
axes[1].plot(te["epoch"], te["test_rd_area"], "o-", ms=3); axes[1].set_ylabel("test_rd_area")
axes[2].plot(te["epoch"], te["test_one_step_bpp"], "o-", ms=3, color="tab:orange"); axes[2].set_ylabel("test one-step bpp")
a2 = axes[2].twinx(); a2.plot(te["epoch"], te["test_one_step_psnr"], "s-", ms=3, color="tab:green"); a2.set_ylabel("test one-step PSNR")
for ax in axes:
    for x in (50, 250): ax.axvline(x, ls="--", color="k", lw=0.6)
axes[-1].set_xlabel("epoch"); fig.tight_layout(); fig.savefig(f"{OUT}/test_lr.png", dpi=150)

pd.set_option("display.width", 200)
phase = pd.cut(tr["epoch"], [0, 50, 250, 400, 450, 501], right=False)
keys = [k for k, _ in panels]
print("per-phase median of train terms:\n", tr.groupby(phase, observed=True)[keys].median().to_string())
print("per-phase p99 / median of train_loss:\n", (tr.groupby(phase, observed=True)["train_loss"].quantile(0.99)
      / tr.groupby(phase, observed=True)["train_loss"].median()).to_string())
print("test evals:\n", te[["epoch", "test_rd_area", "test_one_step_psnr", "test_one_step_bpp"]].to_string())
print("best test_rd_area:", te.loc[te["test_rd_area"].idxmax(), ["epoch", "test_rd_area"]].to_dict())
print("final lr:", lr["lr"].iloc[-1], "skipped_steps max:", tr["skipped_steps"].max(), file=sys.stdout)
