#!/usr/bin/env bash
# Install pinned server dependencies with pip; torch +cu128 builds come from the PyTorch index.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
pip install -r requirements-server.txt --extra-index-url https://download.pytorch.org/whl/cu128
