#!/bin/bash
cd /home/rose0/Projects/Sphota
H=".venv/bin/python -m sphota.hippo --arm dkp --seconds 1500 --layers 4 --width 312 --no-read --inter-fb kp"
timeout 1780 taskset -c 0 $H --zero-init V,U --wd-out 0 --wd 0.1 --wd-u 0 --echo 4 > logs/race5_new.log 2>&1 &
timeout 1780 taskset -c 2 $H --zero-init V                                        > logs/race5_old.log 2>&1 &
timeout 1780 taskset -c 4 .venv/bin/python -m sphota.transformer_baseline --seconds 1500 --eval-every 1500 > logs/race5_tf.log 2>&1 &
wait
for f in logs/race5_*.log; do echo "== $f"; grep -E "held-out|Error" $f | tail -1; done
