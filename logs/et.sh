#!/bin/bash
cd /home/rose0/Projects/Sphota
J=".venv/bin/python -m sphota.jax_rnn --seconds 600 --eval-every 150"
timeout 1000 taskset -c 0  $J --arm bptt                                   > logs/et_bptt.log 2>&1 &
timeout 1000 taskset -c 2  $J --arm bptt --leak 0.5                        > logs/et_bptt_leak.log 2>&1 &
timeout 1000 taskset -c 4  $J --arm dkp --feedback exact --leak 0.5 --trace 0.5 > logs/et_exact_leak_trace.log 2>&1 &
timeout 1000 taskset -c 6  $J --arm dkp --feedback exact --leak 0.5        > logs/et_exact_leak.log 2>&1 &
timeout 1000 taskset -c 8  $J --arm dkp                                    > logs/et_psi.log 2>&1 &
timeout 1000 taskset -c 10 $J --arm dkp --fl 1e-2                          > logs/et_psi_fl1e-2.log 2>&1 &
wait
for f in logs/et_*.log; do echo "== $f"; tail -1 $f; done
