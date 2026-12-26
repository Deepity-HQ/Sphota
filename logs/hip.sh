#!/bin/bash
cd /home/rose0/Projects/Sphota
R=".venv/bin/python -m sphota.hippo --data enwik8 --tokens 3000000 --arm dkp --layers 4 --width 312 --no-read --inter-fb kp --wd-out 0 --wd 0.1 --wd-u 0 --echo 4"
M="--zero-init V,U,q --query-credit mirror --recall 32"
timeout 1780 taskset -c 0 $R --zero-init V,U         > logs/hip_none.log 2>&1 &
timeout 1780 taskset -c 2 $R $M --hippo 32           > logs/hip_32.log 2>&1 &
timeout 1780 taskset -c 4 $R $M --hippo 4096         > logs/hip_4096.log 2>&1 &
timeout 1780 taskset -c 6 .venv/bin/python -m sphota.transformer_baseline --data enwik8 --tokens 3000000 > logs/hip_tf.log 2>&1 &
wait
for f in logs/hip_*.log; do echo "== $f"; grep -E "held-out|Error" $f | tail -1; done
