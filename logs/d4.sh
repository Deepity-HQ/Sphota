#!/bin/bash
cd /home/rose0/Projects/Sphota
H=".venv/bin/python -m sphota.hippo --arm dkp --zero-init V --tokens 10000000 --inter-fb kp --layers 4 --width 312"
timeout 1780 taskset -c 0 $H --no-read                         > logs/d4_noread.log 2>&1 &
timeout 1780 taskset -c 2 $H --buffer 32 --query-credit mirror > logs/d4_read32.log 2>&1 &
wait
for f in logs/d4_*.log; do echo "== $f"; grep -E "hippo\]|held-out" $f | tail -2; done
