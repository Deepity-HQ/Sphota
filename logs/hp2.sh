#!/bin/bash
cd /home/rose0/Projects/Sphota
J=".venv/bin/python -m sphota.hippo --tokens 3000000 --arm bptt"
timeout 1750 taskset -c 0  $J --cut rec              > logs/hp2_cut_rec.log 2>&1 &
timeout 1750 taskset -c 2  $J --cut store            > logs/hp2_cut_store.log 2>&1 &
timeout 1750 taskset -c 4  $J --cut query            > logs/hp2_cut_query.log 2>&1 &
timeout 1750 taskset -c 6  $J --cut rec,query        > logs/hp2_only_store.log 2>&1 &
timeout 1750 taskset -c 8  $J --cut rec,store        > logs/hp2_only_query.log 2>&1 &
timeout 1750 taskset -c 10 $J --cut rec,query,store  > logs/hp2_cut_all.log 2>&1 &
wait
for f in logs/hp2_*.log; do echo "== $f"; grep held-out $f | tail -1; done
