#!/bin/bash
cd /home/rose0/Projects/Sphota
J=".venv/bin/python -m sphota.jax_rnn --seconds 300 --eval-every 75"
timeout 700 taskset -c 0  $J --arm dkp                                    > logs/ah_dkp.log 2>&1 &
timeout 700 taskset -c 2  $J --arm dkp --ahead 2,4,8 --ahead-weight 0.5   > logs/ah_dkp_248_05.log 2>&1 &
timeout 700 taskset -c 4  $J --arm dkp --ahead 2,4,8 --ahead-weight 1     > logs/ah_dkp_248_1.log 2>&1 &
timeout 700 taskset -c 6  $J --arm dkp --ahead 2,4,8,16 --ahead-weight 0.5 > logs/ah_dkp_24816_05.log 2>&1 &
timeout 700 taskset -c 8  $J --arm bptt                                   > logs/ah_bptt.log 2>&1 &
timeout 700 taskset -c 10 $J --arm bptt --ahead 2,4,8 --ahead-weight 0.5  > logs/ah_bptt_248_05.log 2>&1 &
wait
for f in logs/ah_*.log; do echo "== $f"; grep held-out $f; done
