#!/bin/bash
#SBATCH --job-name=DKPdepth
#SBATCH --time=08:00:00
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=nextgen
#SBATCH --gres=gpu:a100:1
#SBATCH --account=PAS0350
#SBATCH --output=/users/PAS0350/rubaolee2008/Jack_rose1775/Sphota/logs/DKPdepth.log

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

# Does one-step DKP hold with depth? SGD on W and Psi, lr = fl = 1e-3, forward init sd 0.01,
# linear head, 1 settling step, no decay.
# Reference (1 hidden layer, 300k, 3 seeds): 46.16% feedback on, 31.19% off.
# The [psi] line covers the output layer only; lower layers have no single W^T to compare with.
D="--pcn-class dkp --pcn-train-steps 1 --pcn-lmbda 0 --pcn-init-std 0.01 --pcn-optimizer SGD --psi-optimizer SGD --lr 1e-3"

# 1. Two and three hidden layers, two seeds each: feedback at 1e-3, at 3e-4, and off.
#    Local 30k-token checks: fl 1e-3 went non-finite on 2 of 4 deep runs (2 layers seed 0,
#    3 layers seed 1); fl 3e-4 was stable on the one run tried, so both rates are here.
for s in 0 1; do
  for h in 2 3; do
    run e_L${h}_on_s$s    $D --hidden-layers $h --seed $s --pcn-feedback-rate 1e-3
    run e_L${h}_on3e4_s$s $D --hidden-layers $h --seed $s --pcn-feedback-rate 3e-4
    run e_L${h}_off_s$s   $D --hidden-layers $h --seed $s --pcn-feedback-rate 0
  done
done

# 2. One hidden layer on the full 1.1M stream: does |W| keep creeping up (1.1 -> 1.9 over 250k)?
run e_L1_on_full  $D --hidden-layers 1 --seed 0 --pcn-feedback-rate 1e-3 --tokens 1100000

wait
