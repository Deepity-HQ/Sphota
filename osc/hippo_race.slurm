#!/bin/bash
# Hippocampal memory on the A100: our non-backprop recipe + a large content-addressed store vs the transformer,
# on enwik8, 15 minutes of training each (same as osc/enwik8_race.slurm, whose transformer ctx 128 batch 256
# scored 68.63% / 1.571 bpc and whose recipe without memory scored 62.51% / 1.876).
# The transformer here gets a 4x longer context (512), so its memory is not the handicap.
# Its 15-minute, equal-time result is already known (job 9406817: 68.38% / 1.590 bpc); this job runs it
# at equal tokens, capped at however many tokens the memory model reaches in its 15 minutes.
#
# Edit the account line, then from the repo root:  sbatch osc/hippo_race.slurm
#SBATCH --job-name=sphota-hippo
#SBATCH --account=PAS0000
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --output=logs/osc_hippo_%j.log

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=.venv/bin/python
S=900
NEW="--data enwik8 --arm dkp --layers 4 --width 312 --no-read --inter-fb kp --wd-out 0 --wd 0.1 --wd-u 0 --echo 4"
MEM="--zero-init V,U,q --query-credit mirror --recall 32"

echo "== GPU"; nvidia-smi --query-gpu=name,memory.total --format=csv
echo "== setup check (stops here, within seconds, if anything is missing)"
$PY -c "import jax; d = jax.devices(); print('jax', jax.__version__, d); assert d[0].platform == 'gpu', 'JAX has no GPU'" || exit 1
$PY -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))" || exit 1
[ -f enwik8 ] || { echo "enwik8 missing: run bash osc/setup.sh on a login node first"; exit 1; }
$PY -m sphota.hippo --data enwik8 --arm dkp --check --echo 4 --hippo 256 --recall 32 --layers 2 --width 64 --no-read --query-credit mirror | tail -1
$PY -m sphota.hippo --data enwik8 --arm dkp --check --echo 4 --hippo 256 --recall 32 --layers 2 --width 64 --no-read --query-credit mirror --topk-groups 64 | tail -1

echo "== DKP recipe + hippocampal store 4096 (grouped retrieval), batch 256"
$PY -m sphota.hippo $NEW $MEM --hippo 4096 --topk-groups 256 --seconds $S --batch 256 | tee logs/osc_hippo_run1.tmp
NTOK=$(grep -o 'tokens= *[0-9]*' logs/osc_hippo_run1.tmp | tail -1 | grep -o '[0-9]*$'); rm -f logs/osc_hippo_run1.tmp
echo "== transformer, 4 layers, context 512, batch 64, lr 2e-3, capped at the same $NTOK tokens (equal data)"
[ -n "$NTOK" ] && $PY -m sphota.transformer_baseline --data enwik8 --device cuda --tokens $NTOK --ctx 512 --batch 64 --lr 2e-3
echo "== DKP recipe + hippocampal store 16384 (grouped retrieval), batch 256 (last: the 1-hour limit may cut it)"
$PY -m sphota.hippo $NEW $MEM --hippo 16384 --topk-groups 512 --seconds $S --batch 256
echo "== done"
