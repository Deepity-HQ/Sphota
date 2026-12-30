#!/bin/bash
# Check everything on the login node (seconds), and only then queue the job, so a broken setup
# never costs a wait in the queue.
#     bash osc/submit.sh osc/hippo_race.slurm              (goes to debug-nextgen: short jobs start sooner)
#     bash osc/submit.sh osc/hippo_race.slurm nextgen      (or name another partition)
set -uo pipefail
cd "$(dirname "$0")/.."
JOB=${1:?usage: bash osc/submit.sh <job.slurm> [partition]}
PART=${2:-debug-nextgen}
fail() { echo "NOT SUBMITTED: $*"; exit 1; }

echo "repo: $(pwd)"
[ -f "$JOB" ] || fail "no job file $JOB"
[ -x .venv/bin/python ] || fail "no .venv here; run: bash osc/setup.sh   (in $(pwd))"
.venv/bin/python -c "import jax, torch, sphota.hippo" 2>/dev/null || fail "jax/torch/sphota missing from .venv; run: bash osc/setup.sh"
[ -f enwik8 ] || fail "enwik8 missing; run: bash osc/setup.sh"
grep -q -- "--account=PAS0000" "$JOB" && fail "set the account line in $JOB (e.g. sed -i 's/PAS0000/PAS0350/' $JOB)"
mkdir -p logs
echo "checks passed; submitting to $PART"
sbatch -p "$PART" "$JOB"
