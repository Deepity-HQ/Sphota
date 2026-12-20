#!/bin/bash
#SBATCH --job-name=DKPfl
#SBATCH --time=06:00:00
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=nextgen
#SBATCH --gres=gpu:a100:1
#SBATCH --account=PAS0350
#SBATCH --output=/users/PAS0350/rubaolee2008/Jack_rose1775/Sphota/logs/DKPfl.log

module load cuda/13.2.1
module load cudnn/9.21.1.3-13
source .venv/bin/activate
export PYTHONUNBUFFERED=1

# Run on CPU, one thread per run. Sphota trains at batch size 1, where the GPU only adds launch and
# copy overhead: the 1-layer DKP run did 55 tok/s on the A100 (11 runs sharing it) vs ~730 tok/s on CPU.
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

L=/users/PAS0350/rubaolee2008/Jack_rose1775/Sphota/logs
M=/users/PAS0350/rubaolee2008/Jack_rose1775/Sphota/models
mkdir -p "$M"
B="--tokens 1100000 --embed-lr 1e-4 --log-every 100000 --seed 0"

# run <name> <extra args...>: one background run, log in $L/<name>.log, model saved to $M/<name>
run() {
  name=$1; shift
  uv run python -m sphota.main $B "$@" --save "$M/$name" > "$L/$name.log" 2>&1 &
}

# The deep DKP runs so far used feedback rate 3e-4 (lowered back when ReLU nets diverged) and lagged
# backprop by ~10 points at every depth. Locally (200k tokens, window 4) the rate was the cause:
#   2 layers: 3e-4 35.10%, 1e-3 41.42%, 3e-3 43.81% (1 layer at 1e-3: 42.24%)
#   4 layers + residual: 3e-4 36.51%, 1e-3 40.01%, 3e-3 41.98%
#   8 layers + residual: 3e-4 36.62%, 1e-3 38.98%, 3e-3 39.26%
# psi_decay is dropped: 1 layer without it scored 46.25% vs 43.66% with it (DKPablate).
# Backprop references (1.1M): window 4 49.29% (1 layer) .. 50.03% (4); window 32 40.50% (1), 42.78% (4).
R="--model-type pcn --pcn-train-steps 1 --pcn-optimizer SGD --psi-optimizer SGD --lr 1e-3
   --pcn-lmbda 1e-5 --pcn-activation tanh --pcn-init-std 0.01"
DKP="$R --pcn-class dkp --dkp-cross-entropy"
RES="$R --pcn-class full --pcn-residual"

# Window 4
run fl_w4_L1_3e-3  --window 4 $DKP --hidden-layers 1 --pcn-feedback-rate 3e-3
run fl_w4_L1_1e-2  --window 4 $DKP --hidden-layers 1 --pcn-feedback-rate 1e-2
run fl_w4_L2_3e-3  --window 4 $DKP --hidden-layers 2 --pcn-feedback-rate 3e-3
run fl_w4_L2_1e-2  --window 4 $DKP --hidden-layers 2 --pcn-feedback-rate 1e-2
run fl_w4_L4_3e-3  --window 4 $RES --hidden-layers 4 --pcn-feedback-rate 3e-3
run fl_w4_L4_1e-2  --window 4 $RES --hidden-layers 4 --pcn-feedback-rate 1e-2
run fl_w4_L8_3e-3  --window 4 $RES --hidden-layers 8 --pcn-feedback-rate 3e-3
run fl_w4_L8_1e-2  --window 4 $RES --hidden-layers 8 --pcn-feedback-rate 1e-2

# Window 32 (depth helps backprop here: 40.50% at 1 layer, 42.78% at 4)
run fl_w32_L1_3e-3 --window 32 $DKP --hidden-layers 1 --pcn-feedback-rate 3e-3
run fl_w32_L2_3e-3 --window 32 $DKP --hidden-layers 2 --pcn-feedback-rate 3e-3
run fl_w32_L4_3e-3 --window 32 $RES --hidden-layers 4 --pcn-feedback-rate 3e-3
run fl_w32_L4_1e-2 --window 32 $RES --hidden-layers 4 --pcn-feedback-rate 1e-2
run fl_w32_L8_3e-3 --window 32 $RES --hidden-layers 8 --pcn-feedback-rate 3e-3
run fl_w32_L8_1e-2 --window 32 $RES --hidden-layers 8 --pcn-feedback-rate 1e-2

wait
