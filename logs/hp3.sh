#!/bin/bash
cd /home/rose0/Projects/Sphota
J=".venv/bin/python -m sphota.hippo --tokens 3000000"
timeout 1750 taskset -c 0  $J --arm dkp --query-credit exact     > logs/hp3_dkp_qexact.log 2>&1 &
timeout 1750 taskset -c 2  $J --arm dkp --query-credit mirror    > logs/hp3_dkp_qmirror.log 2>&1 &
timeout 1750 taskset -c 4  $J --arm dkp --query-credit mirror --feedback exact > logs/hp3_dkp_qmirror_fbexact.log 2>&1 &
timeout 1750 taskset -c 6  $J --arm bptt --cut store             > logs/hp3_bptt_cut_store.log 2>&1 &
timeout 1750 taskset -c 8  $J --arm bptt --cut rec,store         > logs/hp3_bptt_only_query.log 2>&1 &
timeout 1750 taskset -c 10 $J --arm dkp                          > logs/hp3_dkp.log 2>&1 &
wait
for f in logs/hp3_*.log; do echo "== $f"; grep held-out $f | tail -1; done
