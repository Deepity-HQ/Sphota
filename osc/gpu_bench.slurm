#!/bin/bash
# First GPU job: does everything run on the A100, and how fast is each model there?
# Not the real race yet: these models are tiny and our recurrence steps through time one token at a time,
# so this measures where we stand before writing a parallel-scan version.
#
# Edit the account line, then from the repo root:   sbatch osc/gpu_bench.slurm
# (A100s are on Ascend: submit from an Ascend login node, or add --cluster=ascend to sbatch.)
#SBATCH --job-name=sphota-gpu-bench
#SBATCH --account=PAS0000
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --output=logs/osc_bench_%j.log

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export XLA_PYTHON_CLIENT_PREALLOCATE=false     # let JAX and torch share the GPU between steps
PY=.venv/bin/python
NEW="--arm dkp --layers 4 --width 312 --no-read --inter-fb kp --zero-init V,U --wd-out 0 --wd 0.1 --wd-u 0 --echo 4"

echo "== GPU"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "== frameworks see the GPU? (stop here if not, so no GPU time is wasted)"
$PY -c "import jax; d = jax.devices(); print('jax', jax.__version__, d); assert d[0].platform == 'gpu', 'JAX has no GPU'" || exit 1
$PY -c "import torch; print('torch', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))" || exit 1

echo "== gradient checks on GPU"
$PY -m sphota.hippo --arm dkp --check --echo 1 --layers 2 --width 64 --no-read | tail -1
$PY -m sphota.hippo --arm dkp --check --layers 2 --width 128 | tail -1

# 5 minutes each, one after another (same GPU, no sharing)
echo "== transformer, 4 layers, batch 16 (the CPU race setting)"
$PY -m sphota.transformer_baseline --device cuda --seconds 300 --eval-every 300 --batch 16
echo "== transformer, 4 layers, batch 256"
$PY -m sphota.transformer_baseline --device cuda --seconds 300 --eval-every 300 --batch 256 --lr 3e-3
echo "== DKP recipe, batch 64 (the CPU race setting)"
$PY -m sphota.hippo $NEW --seconds 300 --batch 64
echo "== DKP recipe, batch 1024"
$PY -m sphota.hippo $NEW --seconds 300 --batch 1024
echo "== done"
