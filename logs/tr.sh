#!/bin/bash
cd /home/rose0/Projects/Sphota
H=".venv/bin/python -m sphota.hippo --arm bptt --zero-init V --tokens 3000000 --layers 4 --width 312 --no-read"
timeout 1780 taskset -c 0 $H --trunc 1 > logs/tr_1.log 2>&1 &
timeout 1780 taskset -c 2 $H --trunc 2 > logs/tr_2.log 2>&1 &
timeout 1780 taskset -c 4 $H --trunc 4 > logs/tr_4.log 2>&1 &
wait
for f in logs/tr_*.log logs/bvd_*.log; do echo "== $f"; grep -E "held-out|Error" $f | tail -1; done
