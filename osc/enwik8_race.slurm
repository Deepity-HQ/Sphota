#!/bin/bash
# The GPU race: our non-backprop recipe vs the transformer on enwik8 (100M bytes, byte-level, vocab 256),
# each with 15 minutes of training on the same A100, one after another. Held-out = the last 20000 bytes.
# Big data so nothing gets memorised (Tiny Shakespeare is used up in seconds on an A100).
#
# Edit the account line, run `bash osc/setup.sh` once, then from the repo root:  sbatch osc/enwik8_race.slurm
#SBATCH --job-name=sphota-enwik8
#SBATCH --account=PAS0000
#SBATCH --time=01:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --output=logs/osc_enwik8_%j.log

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=.venv/bin/python
S=900                                            # training seconds per model
NEW="--arm dkp --layers 4 --width 312 --no-read --inter-fb kp --zero-init V,U --wd-out 0 --wd 0.1 --wd-u 0 --echo 4"

echo "== GPU"; nvidia-smi --query-gpu=name,memory.total --format=csv
echo "== setup check (stops here, within seconds, if anything is missing)"
$PY -c "import jax; d = jax.devices(); print('jax', jax.__version__, d); assert d[0].platform == 'gpu', 'JAX has no GPU'" || exit 1
$PY -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))" || exit 1
[ -f enwik8 ] || { echo "enwik8 missing: run bash osc/setup.sh on a login node first"; exit 1; }
$PY -m sphota.hippo --arm dkp --check --echo 1 --layers 2 --width 64 --no-read | tail -1

echo "== transformer, 4 layers, batch 64"
$PY -m sphota.transformer_baseline --data enwik8 --device cuda --seconds $S --eval-every $S --batch 64
echo "== transformer, 4 layers, batch 256, lr 2e-3"
$PY -m sphota.transformer_baseline --data enwik8 --device cuda --seconds $S --eval-every $S --batch 256 --lr 2e-3
echo "== DKP recipe (no backprop), batch 256"
$PY -m sphota.hippo --data enwik8 $NEW --seconds $S --batch 256
echo "== done"
