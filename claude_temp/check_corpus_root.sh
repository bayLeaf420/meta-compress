#!/usr/bin/env bash
# Light check: the three corpus-root defaults agree, download.sh still parses, and how many
# manifest paths resolve under the configured data.root.
# Expected before you move the corpus: root defaults all inputs/data, bash_syntax=ok, resolved=0/80132
# Expected after moving the corpus into inputs/data/: same, but resolved=80132/80132
set -euo pipefail
cd "$(dirname "$0")/.."
bash -n dataset/download.sh && echo "bash_syntax=ok"
grep -o 'ROOT:-[^}]*' dataset/download.sh
.venv/bin/python - <<'PY'
import json, os
from omegaconf import OmegaConf
cfg = OmegaConf.load("config/job/train.yaml")
src = open("dataset/build_manifest.py").read()
print("train.yaml data.root =", cfg.data.root)
print("build_manifest --root default:", 'default="inputs/data"' in src)
rows = [json.loads(l) for l in open(cfg.data.manifest)]
ok = sum(os.path.exists(os.path.join(cfg.data.root, r["path"])) for r in rows)
print(f"resolved={ok}/{len(rows)}")
PY
