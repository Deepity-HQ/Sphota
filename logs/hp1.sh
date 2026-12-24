#!/bin/bash
cd /home/rose0/Projects/Sphota
J=".venv/bin/python -m sphota.hippo --tokens 3000000"
timeout 1500 taskset -c 0  $J --arm dkp                    > logs/hp1_dkp.log 2>&1 &
timeout 1500 taskset -c 2  $J --arm dkp --feedback exact   > logs/hp1_dkp_exact.log 2>&1 &
timeout 1500 taskset -c 4  $J --arm dkp --no-read          > logs/hp1_dkp_noread.log 2>&1 &
timeout 1500 taskset -c 6  $J --arm bptt                   > logs/hp1_bptt.log 2>&1 &
timeout 1500 taskset -c 8  $J --arm bptt --no-read         > logs/hp1_bptt_noread.log 2>&1 &
timeout 1500 taskset -c 10 .venv/bin/python -m sphota.transformer_baseline --tokens 3000000 > logs/hp1_tf.log 2>&1 &
wait
for f in logs/hp1_*.log; do echo "== $f"; grep held-out $f | tail -3; done
