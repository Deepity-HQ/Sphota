#!/bin/bash
cd /home/rose0/Projects/Sphota
T=".venv/bin/python -m sphota.transformer_baseline --tokens 10000000"
timeout 1780 taskset -c 0 $T --layers 1 > logs/tfl_1.log 2>&1 &
timeout 1780 taskset -c 2 $T --layers 2 > logs/tfl_2.log 2>&1 &
wait
for f in logs/tfl_*.log; do echo "== $f"; grep -v ^Loaded $f; done
