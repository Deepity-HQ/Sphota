#!/bin/bash
cd /home/rose0/Projects/Sphota
H=".venv/bin/python -m sphota.hippo --arm dkp --no-read --zero-init V --tokens 5000000"
timeout 1780 taskset -c 0 $H --layers 1 --width 512                 > logs/dep_1L_512.log 2>&1 &
timeout 1780 taskset -c 2 $H --layers 2 --width 296 --inter-fb exact > logs/dep_2L_296_exact.log 2>&1 &
timeout 1780 taskset -c 4 $H --layers 2 --width 296 --inter-fb kp    > logs/dep_2L_296_kp.log 2>&1 &
wait
for f in logs/dep_*.log; do echo "== $f"; grep -E "hippo\]|held-out" $f | tail -2; done
