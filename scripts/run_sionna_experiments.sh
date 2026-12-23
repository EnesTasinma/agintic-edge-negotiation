#!/bin/sh
# E5: the agentnet experiments over 5G NR links simulated with NVIDIA Sionna.
# Traces come from `python -m sionna_sim traces` (already committed in traces/).
set -e
C="--tasks-per-client 15 --interval-ms 500 --arrival bursty --seeds 1 2 3"
P="local edge cloud heuristic heuristic+ml negotiate negotiate+ml"
for s in near edge drive; do
  python3 -m agentnet experiment --policies $P --clients-list 8 16 $C \
     --up-trace traces/Sionna-UMi-$s.up --down-trace traces/Sionna-UMi-$s.down \
     --out results/e5 --tag sionna-$s
done
python3 scripts/make_sionna_figures.py results figures
