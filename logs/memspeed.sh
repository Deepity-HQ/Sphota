#!/bin/bash
cd /home/rose0/Projects/Sphota
timeout 600 taskset -c 0 .venv/bin/python -m sphota.hippo --data enwik8 --arm dkp --check --echo 4 --hippo 256 --recall 32 --layers 2 --width 64 --no-read --query-credit mirror 2>&1 | grep -E "store holds|PASS|FAIL|Error"
R=".venv/bin/python -m sphota.hippo --arm dkp --layers 4 --width 312 --no-read --inter-fb kp --zero-init V,U --wd-out 0 --wd 0.1 --wd-u 0 --echo 4 --data enwik8 --tokens 300000"
timeout 900 taskset -c 4 $R --hippo 4096 --query-credit mirror    > logs/memspeed_4096.log 2>&1 &
timeout 900 taskset -c 6 $R --hippo 1024 --query-credit mirror    > logs/memspeed_1024.log 2>&1 &
wait
for f in logs/memspeed_*.log; do echo "== $f"; grep -E "held-out|Error" $f | tail -1; done
