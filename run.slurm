#!/bin/bash
#SBATCH --job-name=DKPdeep
#SBATCH --time=16:00:00
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --partition=nextgen
#SBATCH --gres=gpu:a100:1
#SBATCH --account=PAS0350
#SBATCH --output=/users/PAS0350/rubaolee2008/Jack_rose1775/Sphota/logs/DKPdeep.log

module load cuda/13.2.1
module load cudnn/9.21.1.3-13
source .venv/bin/activate
export PYTHONUNBUFFERED=1

L=/users/PAS0350/rubaolee2008/Jack_rose1775/Sphota/logs
M=/users/PAS0350/rubaolee2008/Jack_rose1775/Sphota/models
mkdir -p "$M"
B="--tokens 1100000 --window 4 --embed-lr 1e-4 --log-every 100000 --seed 0"

# run <name> <extra args...>: one background run, log in $L/<name>.log, model saved to $M/<name>
run() {
  name=$1; shift
  uv run python -m sphota.main $B "$@" --save "$M/$name" > "$L/$name.log" 2>&1 &
}

# Does DKP accuracy hold up with depth once there are residual connections? pydeepity >= 0.1.0a9.
# Shared recipe: tanh, SGD on W and Psi, lr 1e-3, weight decay 1e-5, init sd 0.01, 1 settling step,
# softmax cross-entropy output.
R="--model-type pcn --pcn-train-steps 1 --pcn-optimizer SGD --psi-optimizer SGD --lr 1e-3
   --pcn-lmbda 1e-5 --pcn-activation tanh --pcn-init-std 0.01"

# 1 layer: DKPPCN with Psi decay, the best recipe so far (locally over 1.1M: network alone 43.65%,
# 2.897 bits/char; adaptive 56.50%, 2.125).
run dkp_L1 $R --pcn-class dkp --dkp-cross-entropy --pcn-psi-decay 1e-5 --hidden-layers 1 --pcn-feedback-rate 1e-3

# Deeper: FullPCN (= DKPPCN's DKP feedback plus extras; it always uses cross-entropy here) with a skip
# connection on every middle hidden layer. Locally at 200k tokens, plain DKP fell from 42.4% (1 layer)
# to 30.7% (4) and 26.6% (8); with residuals it held at 36.5% (4) and 36.6% (8).
run res_L2  $R --pcn-class full --pcn-residual --hidden-layers 2  --pcn-feedback-rate 3e-4
run res_L4  $R --pcn-class full --pcn-residual --hidden-layers 4  --pcn-feedback-rate 3e-4
run res_L8  $R --pcn-class full --pcn-residual --hidden-layers 8  --pcn-feedback-rate 3e-4
run res_L16 $R --pcn-class full --pcn-residual --hidden-layers 16 --pcn-feedback-rate 3e-4
run res_L32 $R --pcn-class full --pcn-residual --hidden-layers 32 --pcn-feedback-rate 3e-4

# Backprop control at each depth (ReLU MLP, Adam, cross-entropy), same window and embeddings, with the
# same skip connections as the DKP runs so depth is compared like for like.
run bp_L1  --model-type mlp --lr 1e-4 --hidden-layers 1
run bp_L2  --model-type mlp --lr 1e-4 --mlp-residual --hidden-layers 2
run bp_L4  --model-type mlp --lr 1e-4 --mlp-residual --hidden-layers 4
run bp_L8  --model-type mlp --lr 1e-4 --mlp-residual --hidden-layers 8
run bp_L16 --model-type mlp --lr 1e-4 --mlp-residual --hidden-layers 16

wait
