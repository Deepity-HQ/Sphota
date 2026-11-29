#!/bin/bash
#SBATCH --job-name=DKPdecay
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=nextgen
#SBATCH --gres=gpu:a100:1
#SBATCH --account=PAS0350
#SBATCH --output=/users/PAS0350/rubaolee2008/Jack_rose1775/Sphota/logs/DKPdecay.log

module load cuda/13.2.1
module load cudnn/9.21.1.3-13
source .venv/bin/activate
export PYTHONUNBUFFERED=1

L=/users/PAS0350/rubaolee2008/Jack_rose1775/Sphota/logs
B="--tokens 300000 --window 4 --lr 1e-4 --embed-lr 1e-4 --model-type pcn --log-every 50000"

# run <log name> <extra args...>: one background run, output in $L/<name>.log
run() {
  name=$1; shift
  uv run python -m sphota.main $B "$@" > "$L/$name.log" 2>&1 &
}

# Weight decay for one-step DKP. Every diverged DKP run so far had --pcn-lmbda 0: Psi and W aligned,
# then grew together until the output overflowed (1 layer: |W| 1.1 -> 108 by 850k, NaN by 900k).
# Note: in pydeepity 0.1.0a8, under SGD lmbda decays W only, not Psi (Kolen-Pollack decays both).
# Decay on Psi (--pcn-psi-decay) needs the next pydeepity release; these runs test W decay alone.
# References with no decay: 1 layer 46.16% at 300k (3 seeds) but diverged by 900k;
# 2 layers fl 3e-4 40.6% at 300k; 3 layers diverged at fl 1e-3 and 3e-4.
D="--pcn-class dkp --pcn-train-steps 1 --pcn-init-std 0.01 --pcn-optimizer SGD --psi-optimizer SGD --lr 1e-3 --seed 0"

for lm in 1e-5 1e-4 1e-3; do
  # One hidden layer on the full 1.1M stream: does decay stop the runaway?
  run w_L1_lmb$lm  $D --hidden-layers 1 --pcn-feedback-rate 1e-3 --pcn-lmbda $lm --tokens 1100000
  # Two and three hidden layers at 300k, at the feedback rate that kept 2 layers stable.
  run w_L2_lmb$lm  $D --hidden-layers 2 --pcn-feedback-rate 3e-4 --pcn-lmbda $lm
  run w_L3_lmb$lm  $D --hidden-layers 3 --pcn-feedback-rate 3e-4 --pcn-lmbda $lm
done

wait
