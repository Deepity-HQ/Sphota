#!/bin/bash
cd /home/rose0/Projects/Sphota
J=".venv/bin/python -m sphota.jax_rnn --seconds 300 --eval-every 75"
i=0
for arm in dkp bptt; do for w in 1 16 32; do
  timeout 700 taskset -c $i $J --arm $arm --window $w > logs/win_${arm}_${w}.log 2>&1 &
  i=$((i+2))
done; done
wait
for f in logs/win_*.log; do echo "== $f"; grep held-out $f; done
