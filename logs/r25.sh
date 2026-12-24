#!/bin/bash
cd /home/rose0/Projects/Sphota
J=".venv/bin/python -m sphota.jax_rnn --seconds 1500 --eval-every 300"
M="--arm dkp --lr 2e-3 --psi-rule mirror --wd 1 --psi-init 0"
timeout 1750 taskset -c 0  $J $M --width 1024                     > logs/r25_dkp_1024.log 2>&1 &
timeout 1750 taskset -c 2  $J $M --width 512                      > logs/r25_dkp_512.log 2>&1 &
timeout 1750 taskset -c 4  $J --arm bptt --width 256 --lr 2e-3    > logs/r25_bptt_256.log 2>&1 &
timeout 1750 taskset -c 6  $J --arm bptt --width 512 --lr 2e-3    > logs/r25_bptt_512_2e-3.log 2>&1 &
timeout 1750 taskset -c 8  $J --arm bptt --width 512 --lr 1e-3    > logs/r25_bptt_512_1e-3.log 2>&1 &
timeout 1750 taskset -c 10 .venv/bin/python -m sphota.transformer_baseline --seconds 1500 --eval-every 300 > logs/r25_tf.log 2>&1 &
wait
for f in logs/r25_*.log; do echo "== $f"; grep held-out $f; done
