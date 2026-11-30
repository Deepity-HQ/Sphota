#!/bin/bash
#SBATCH --job-name=DKPtanh
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=nextgen
#SBATCH --gres=gpu:a100:1
#SBATCH --account=PAS0350
#SBATCH --output=/users/PAS0350/rubaolee2008/Jack_rose1775/Sphota/logs/DKPtanh.log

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

# Tanh hidden layers for one-step DKP.
# The ReLU 3-layer runs diverged suddenly, not slowly: locally the output layer's |W| jumped 1.7 -> 60
# within 200 tokens at ~93.5k, right after the last hidden layer's activity grew from ~0.5 to ~8.
# That matches the per-sample squared-error readout overshooting once lr * |z|^2 > 2. Tanh bounds
# |z| (<= 1 per unit), and locally (160k tokens) 3 tanh layers ran stably: 31.9% vs 14.8% feedback off.
# Weight decay 1e-5 kept 1 ReLU layer stable over the full 1.1M stream (42.71%), so it stays on.
D="--pcn-class dkp --pcn-train-steps 1 --pcn-optimizer SGD --psi-optimizer SGD --lr 1e-3 --pcn-lmbda 1e-5 --pcn-activation tanh"

# 1. Full 1.1M stream, init sd 0.01: stable at every depth? (3 layers twice)
run x_L1_s0      $D --pcn-init-std 0.01 --hidden-layers 1 --pcn-feedback-rate 1e-3 --seed 0 --tokens 1100000
run x_L2_s0      $D --pcn-init-std 0.01 --hidden-layers 2 --pcn-feedback-rate 3e-4 --seed 0 --tokens 1100000
run x_L3_s0      $D --pcn-init-std 0.01 --hidden-layers 3 --pcn-feedback-rate 3e-4 --seed 0 --tokens 1100000
run x_L3_s1      $D --pcn-init-std 0.01 --hidden-layers 3 --pcn-feedback-rate 3e-4 --seed 1 --tokens 1100000

# 2. 3 layers at 300k: with sd 0.01 the top hidden layer's activity is tiny (max |z| ~0.2),
#    so try larger inits; plus the feedback-off control.
run x_L3_sd03    $D --pcn-init-std 0.03 --hidden-layers 3 --pcn-feedback-rate 3e-4
run x_L3_sddef   $D                     --hidden-layers 3 --pcn-feedback-rate 3e-4
run x_L3_off     $D --pcn-init-std 0.01 --hidden-layers 3 --pcn-feedback-rate 0

wait
