#!/bin/bash
cd /home/rose0/Projects/Sphota
H=".venv/bin/python -m sphota.hippo --zero-init V --tokens 3000000 --layers 4 --width 312 --no-read"
timeout 1780 taskset -c 0 $H --arm bptt               > logs/bvd_bptt.log 2>&1 &
timeout 1780 taskset -c 2 $H --arm dkp --inter-fb kp  > logs/bvd_dkp.log 2>&1 &
wait
for f in logs/bvd_*.log; do echo "== $f"; grep -E "held-out" $f | tail -1; done
