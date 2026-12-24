#!/bin/bash
cd /home/rose0/Projects/Sphota
H=".venv/bin/python -m sphota.hippo --arm dkp --no-read --zero-init V --tokens 5000000 --inter-fb kp"
timeout 1780 taskset -c 0 $H --layers 3 --width 228 > logs/dep_3L_228_kp.log 2>&1 &
timeout 1780 taskset -c 2 $H --layers 4 --width 192 > logs/dep_4L_192_kp.log 2>&1 &
wait
for f in logs/dep_*.log; do echo "== $f"; grep -E "held-out" $f | tail -1; done
