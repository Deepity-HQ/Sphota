#!/bin/bash
cd /home/rose0/Projects/Sphota
H=".venv/bin/python -m sphota.hippo --arm dkp --zero-init V --seconds 1500 --inter-fb kp --layers 4 --width 312"
timeout 1780 taskset -c 0 $H --no-read                         > logs/race4_dkp_noread.log 2>&1 &
timeout 1780 taskset -c 2 $H --buffer 32 --query-credit mirror > logs/race4_dkp_read32.log 2>&1 &
timeout 1780 taskset -c 4 .venv/bin/python -m sphota.transformer_baseline --seconds 1500 --eval-every 1500 > logs/race4_tf.log 2>&1 &
wait
for f in logs/race4_*.log; do echo "== $f"; grep -E "held-out" $f | tail -1; done
