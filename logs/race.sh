#!/bin/bash
cd /home/rose0/Projects/Sphota
J=".venv/bin/python -m sphota.jax_rnn --seconds 1200 --eval-every 240"
M="--psi-rule mirror --wd 1 --psi-init 0.01"
timeout 1700 taskset -c 0  $J --arm dkp --memory          > logs/race_dkp_mem.log 2>&1 &
timeout 1700 taskset -c 2  $J --arm dkp $M                > logs/race_dkpmirror.log 2>&1 &
timeout 1700 taskset -c 4  $J --arm dkp $M --memory       > logs/race_dkpmirror_mem.log 2>&1 &
timeout 1700 taskset -c 6  $J --arm dkp $M --memory --mem-bits 13 > logs/race_dkpmirror_mem13.log 2>&1 &
timeout 1700 taskset -c 8  $J --arm bptt --memory         > logs/race_bptt_mem.log 2>&1 &
timeout 1700 taskset -c 10 .venv/bin/python -m sphota.transformer_baseline > logs/race_tf.log 2>&1 &
wait
for f in logs/race_*.log; do echo "== $f"; grep -v ^Loaded $f | head -1; tail -1 $f; done
