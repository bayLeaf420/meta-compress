#!/usr/bin/env bash
# Writer passes the full resolved config to wandb (offline run, no network).
# Expected: config_nonempty=True batch_size=2 lambdas=[10, 2048] schedule_rows=8 name=dmci_intra
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p claude_temp/wandb_check

WANDB_MODE=offline WANDB_DIR=claude_temp/wandb_check WANDB_SILENT=true .venv/bin/python - <<'EOF'
import wandb
from hydra import compose, initialize
from utils.writer import Writer

with initialize(version_base="1.2", config_path="config"):
    c = compose("default", overrides=["working_dir=.", "log.use_wandb=true"])
Writer(c, "unused")
cfg = dict(wandb.run.config)
print(f"config_nonempty={bool(cfg)} batch_size={cfg['train']['batch_size']} "
      f"lambdas={cfg['train']['lambdas']} schedule_rows={len(cfg['train']['schedule'])} "
      f"name={cfg['log']['wandb_init_conf']['name']}")
wandb.finish()
EOF
