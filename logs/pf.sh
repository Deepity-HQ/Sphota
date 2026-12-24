#!/bin/bash
cd /home/rose0/Projects/Sphota
J=".venv/bin/python -m sphota.jax_rnn --arm dkp --seconds 600 --eval-every 150 --width 1024 --lr 2e-3"
timeout 1000 taskset -c 0  $J --psi-rule mirror               > logs/pf_mirror.log 2>&1 &
timeout 1000 taskset -c 2  $J --psi-rule mirror --wd 0.1      > logs/pf_mirror_wd0.1.log 2>&1 &
timeout 1000 taskset -c 4  $J --psi-rule mirror --wd 1        > logs/pf_mirror_wd1.log 2>&1 &
timeout 1000 taskset -c 6  $J --psi-rule mirror --wd 1 --psi-init 0.01 > logs/pf_mirror_wd1_i01.log 2>&1 &
timeout 1000 taskset -c 8  $J --psi-rule kp --wd 1            > logs/pf_kp_wd1.log 2>&1 &
timeout 1000 taskset -c 10 $J --psi-rule kp --psi-init 0.01   > logs/pf_kp_i01.log 2>&1 &
wait
for f in logs/pf_*.log; do echo "== $f"; head -1 $f; tail -2 $f; done
