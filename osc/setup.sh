#!/bin/bash
# One-time setup on an OSC login node (run from the repo root after copying or cloning Sphota there):
#     bash osc/setup.sh
# Installs uv if missing, builds .venv from the lockfile, then swaps in the CUDA build of JAX.
# torch from PyPI already ships with CUDA on Linux.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

mkdir -p logs                          # the Slurm job writes its log here
uv sync
# JAX with GPU support: try the CUDA 13 wheels, fall back to CUDA 12 if the node's driver is older.
uv pip install --python .venv/bin/python -U "jax[cuda13]" || uv pip install --python .venv/bin/python -U "jax[cuda12]"
.venv/bin/python -c "import jax; print('jax', jax.__version__)"   # fails loudly here if JAX is missing

# fetch the dataset now (compute nodes may not have internet)
.venv/bin/python -c "from sphota.main import load_text; print(len(load_text()), 'chars')"
.venv/bin/python -c "from sphota.main import data_stream; data_stream('enwik8')"
echo "setup done; submit with: bash osc/submit.sh osc/<job>.slurm"
