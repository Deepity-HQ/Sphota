#!/bin/bash
#SBATCH --job-name=DKPablate
#SBATCH --time=06:00:00
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --partition=nextgen
#SBATCH --gres=gpu:a100:1
#SBATCH --account=PAS0350
#SBATCH --output=/users/PAS0350/rubaolee2008/Jack_rose1775/Sphota/logs/DKPablate.log

module load cuda/13.2.1
module load cudnn/9.21.1.3-13
source .venv/bin/activate
export PYTHONUNBUFFERED=1

# Run on CPU, one thread per run. Sphota trains at batch size 1, where the GPU only adds launch and
# copy overhead: the 1-layer DKP run did 55 tok/s on the A100 (11 runs sharing it) vs ~1,330 tok/s on
# a laptop CPU. The GPU pays off once training is batched over many streams.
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

# Follow-up to DKPdeep (job 9175848). There the DKP-vs-backprop gap on the network alone went from
# 5.6 points at 1 layer (DKPPCN, CE, psi_decay: 43.66%) to ~10.5 at 2-16 layers (FullPCN + residuals,
# no psi_decay: 39.60% at 2), while backprop with residuals stayed at ~49.3-50.0% at every depth.
R="--model-type pcn --pcn-train-steps 1 --pcn-optimizer SGD --psi-optimizer SGD
   --pcn-lmbda 1e-5 --pcn-activation tanh --pcn-init-std 0.01"
DKP="$R --pcn-class dkp --dkp-cross-entropy"
RES="$R --pcn-class full --pcn-residual"

# 1. Ablation, window 4 (no new features). Compare with dkp_L1 (43.66%) and res_L2 (39.60%).
run ab_dkp_L1_nopd --window 4 $DKP --lr 1e-3 --hidden-layers 1 --pcn-feedback-rate 1e-3                     # psi_decay alone
run ab_dkp_L2_pd   --window 4 $DKP --lr 1e-3 --hidden-layers 2 --pcn-feedback-rate 3e-4 --pcn-psi-decay 1e-5 # DKPPCN at 2 layers
run ab_full_L2     --window 4 $R --pcn-class full --lr 1e-3 --hidden-layers 2 --pcn-feedback-rate 3e-4      # FullPCN, no residual

# 2. Step size grows with depth? Residual runs with lr scaled by 1/L (DKPdeep used 1e-3 at every depth:
#    res_L4 39.33%, res_L8 39.03%). Locally at 30k tokens 1/L starts slower (25.7% vs 28.8%).
run lr_res_L4 --window 4 $RES --lr 2.5e-4  --hidden-layers 4 --pcn-feedback-rate 3e-4
run lr_res_L8 --window 4 $RES --lr 1.25e-4 --hidden-layers 8 --pcn-feedback-rate 3e-4

# 3. A task where depth can help: 32-token window instead of 4.
run w32_dkp_L1 --window 32 $DKP --lr 1e-3 --hidden-layers 1 --pcn-feedback-rate 1e-3 --pcn-psi-decay 1e-5
run w32_res_L4 --window 32 $RES --lr 1e-3 --hidden-layers 4 --pcn-feedback-rate 3e-4
run w32_res_L8 --window 32 $RES --lr 1e-3 --hidden-layers 8 --pcn-feedback-rate 3e-4
run w32_bp_L1  --window 32 --model-type mlp --lr 1e-4 --hidden-layers 1
run w32_bp_L4  --window 32 --model-type mlp --lr 1e-4 --mlp-residual --hidden-layers 4
run w32_bp_L8  --window 32 --model-type mlp --lr 1e-4 --mlp-residual --hidden-layers 8

wait
