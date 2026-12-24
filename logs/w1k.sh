#!/bin/bash
cd /home/rose0/Projects/Sphota
J=".venv/bin/python -m sphota.jax_rnn --seconds 600 --eval-every 150 --width 1024"
M="--arm dkp --lr 2e-3 --psi-rule mirror --wd 1"
timeout 1000 taskset -c 0  $J --arm bptt --lr 1e-3                 > logs/w1k_bptt_1e-3.log 2>&1 &
timeout 1000 taskset -c 2  $J --arm bptt --lr 2e-3                 > logs/w1k_bptt_2e-3.log 2>&1 &
timeout 1000 taskset -c 4  $J --arm dkp --lr 2e-3 --feedback exact > logs/w1k_exact.log 2>&1 &
timeout 1000 taskset -c 6  $J $M --psi-init 0.01                   > logs/w1k_mirror_i01.log 2>&1 &
timeout 1000 taskset -c 8  $J $M --psi-init 0.001                  > logs/w1k_mirror_i001.log 2>&1 &
timeout 1000 taskset -c 10 $J $M --psi-init 0                      > logs/w1k_mirror_i0.log 2>&1 &
wait
for f in logs/w1k_*.log; do echo "== $f"; grep held-out $f; done
