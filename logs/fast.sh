#!/bin/bash
cd /home/rose0/Projects/Sphota
R=".venv/bin/python -m sphota.hippo --data enwik8 --tokens 1000000 --arm dkp --layers 4 --width 312 --no-read --inter-fb kp --wd-out 0 --wd 0.1 --wd-u 0 --echo 4 --zero-init V,U,q --query-credit mirror --recall 32 --hippo 4096"
timeout 1780 taskset -c 0,2,4 $R --topk-groups 0   > logs/fast_exact.log 2>&1 &
timeout 1780 taskset -c 6,8,10 $R --topk-groups 256 > logs/fast_g256.log 2>&1 &
wait
for f in logs/fast_*.log; do echo "== $f"; grep -E "held-out|Error" $f | tail -1; done
