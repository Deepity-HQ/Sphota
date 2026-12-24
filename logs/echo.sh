#!/bin/bash
cd /home/rose0/Projects/Sphota
H=".venv/bin/python -m sphota.hippo --arm dkp --zero-init V --tokens 3000000 --layers 4 --width 312 --no-read --wd-out 0 --wd 0.1"
timeout 1780 taskset -c 0 $H --echo 2 --inter-fb kp    > logs/echo_2_kp.log 2>&1 &
timeout 1780 taskset -c 2 $H --echo 4 --inter-fb kp    > logs/echo_4_kp.log 2>&1 &
timeout 1780 taskset -c 4 $H --echo 4 --inter-fb exact > logs/echo_4_exact.log 2>&1 &
wait
for f in logs/echo_*.log; do echo "== $f"; grep -E "held-out|Error" $f | tail -1; done
