#!/bin/bash
cd /home/rose0/Projects/Sphota
H=".venv/bin/python -m sphota.hippo --arm dkp --zero-init V --tokens 3000000 --layers 4 --width 312 --no-read --inter-fb kp --wd-out 0"
timeout 1780 taskset -c 0 $H --wd 1   > logs/wd2_kp_wd1.log 2>&1 &
timeout 1780 taskset -c 2 $H --wd 0.1 > logs/wd2_kp_wd01.log 2>&1 &
wait
for f in logs/wd2_*.log logs/wdt_exact_wd0.log; do echo "== $f"; grep -E "hippo\]|held-out|Error" $f | tail -2; done
