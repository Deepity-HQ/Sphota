#!/bin/bash
cd /home/rose0/Projects/Sphota
H=".venv/bin/python -m sphota.hippo --seconds 1500"
D="--arm dkp --zero-init V --query-credit mirror"
timeout 1780 taskset -c 0  $H $D --width 512 --buffer 64          > logs/hrace_dkp_512_64.log 2>&1 &
timeout 1780 taskset -c 2  $H $D --width 512 --buffer 32          > logs/hrace_dkp_512_32.log 2>&1 &
timeout 1780 taskset -c 4  $H $D --width 256 --buffer 64          > logs/hrace_dkp_256_64.log 2>&1 &
timeout 1780 taskset -c 6  $H --arm bptt --width 512 --buffer 64  > logs/hrace_bptt_512_64.log 2>&1 &
timeout 1780 taskset -c 8  .venv/bin/python -m sphota.jax_rnn --seconds 1500 --eval-every 1500 --arm dkp --lr 2e-3 --psi-rule mirror --wd 1 --psi-init 0 --width 1024 > logs/hrace_plain_dkp_1024.log 2>&1 &
timeout 1780 taskset -c 10 .venv/bin/python -m sphota.transformer_baseline --seconds 1500 --eval-every 1500 > logs/hrace_tf.log 2>&1 &
wait
for f in logs/hrace_*.log; do echo "== $f"; grep held-out $f | tail -1; done
