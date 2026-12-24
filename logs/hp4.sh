#!/bin/bash
cd /home/rose0/Projects/Sphota
J=".venv/bin/python -m sphota.hippo --tokens 3000000"
timeout 1750 taskset -c 0  $J --arm dkp --zero-init V,q --query-credit mirror         > logs/hp4_dkp_z_Vq_qm.log 2>&1 &
timeout 1750 taskset -c 2  $J --arm dkp --zero-init V,q --query-credit mirror --wd 0  > logs/hp4_dkp_z_Vq_qm_wd0.log 2>&1 &
timeout 1750 taskset -c 4  $J --arm dkp --zero-init V --query-credit mirror           > logs/hp4_dkp_z_V_qm.log 2>&1 &
timeout 1750 taskset -c 6  $J --arm dkp --zero-init V                                 > logs/hp4_dkp_z_V.log 2>&1 &
timeout 1750 taskset -c 8  $J --arm bptt --zero-init V,q                              > logs/hp4_bptt_z_Vq.log 2>&1 &
timeout 1750 taskset -c 10 $J --arm bptt                                              > logs/hp4_bptt.log 2>&1 &
wait
for f in logs/hp4_*.log; do echo "== $f"; grep held-out $f | tail -1; done
