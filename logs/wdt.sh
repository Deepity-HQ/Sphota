#!/bin/bash
cd /home/rose0/Projects/Sphota
H=".venv/bin/python -m sphota.hippo --arm dkp --zero-init V --tokens 3000000 --layers 4 --width 312 --no-read --inter-fb exact"
timeout 1780 taskset -c 0 $H --wd 0 > logs/wdt_exact_wd0.log 2>&1 &
timeout 1780 taskset -c 2 $H --wd 1 > logs/wdt_exact_wd1.log 2>&1 &
wait
for f in logs/wdt_*.log logs/tr_1.log logs/bvd_dkp.log; do echo "== $f"; grep -E "held-out" $f | tail -1; done
