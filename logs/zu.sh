#!/bin/bash
cd /home/rose0/Projects/Sphota
H=".venv/bin/python -m sphota.hippo --arm dkp --tokens 3000000 --layers 4 --width 312 --no-read --wd-out 0 --wd 0.1 --echo 4 --inter-fb kp"
timeout 1780 taskset -c 0 $H --zero-init V,U --wd-u 0 > logs/zu_zeroU.log 2>&1 &
timeout 1780 taskset -c 2 $H --zero-init V --wd-u 1   > logs/zu_wdu1.log 2>&1 &
wait
for f in logs/zu_*.log; do echo "== $f"; grep -E "held-out|Error" $f | tail -1; done
