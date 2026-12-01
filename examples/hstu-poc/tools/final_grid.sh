#!/bin/bash
# Final plain-run campaign (docs/results.md §4): every result on one GPU/NIC pair (GPU 0 / NIC 0 of node A, store on
# node B), one allocation, results/p2final.
#   1. Comparison, full grid (S, M, L; history 0.5k-32k; B = 1-32): recompute; basic CPU verbs with the local hit in
#      the same process; the fastest implementation of each mechanism (CPU verbs and raw GDAKI per-tile with every
#      option, GIN-GDAKI per-tile and fused, GIN-Proxy fused) and the fused wait of CPU verbs and raw GDAKI.
#   2. Options and wait variants, small grid (history 0.5k-4k; B = 1-8): the remaining implementations.
#   tools/final_grid.sh JOB
# Modes: tools/p2t_grid.sh. Per-tile levels: t4s = split posting + the progress word stored into GPU memory through
# GDRCopy, read with a system-scope acquire (CPU verbs); t4 = the same read with a gpu-scope acquire; t2 = split posting
# + one-read relay instead of the GPU-memory word; pl = exclusive posting, publisher warp, post graph (raw GDAKI).
set -u
J=$1
D=/lustre/fsw/coreai_devtech_all/junyiq
G=$D/hstu-kv-rdma/repos/recsys-examples/examples/hstu-poc/tools/p2t_grid.sh
export P2T_OUT=${P2T_OUT:-$D/hstu-kv-rdma/results/p2final} P2T_RECOMPUTE_GPU=0 P2T_PAIR_LOCAL="verbs.b.5a"
FIRST="recompute verbs.b.5a verbs.t4s.tile raw.pl.tile"
SECOND="gdaki.t.tile gdaki.t.fused proxy.t.fused verbs.t.fused raw.t.fused"
REST="verbs.b2.5a verbs.spin.5a verbs.t.5a verbs.t.pdl verbs.t.pdl_early verbs.t.tile verbs.t2.tile verbs.t4.tile
      raw.b.5a raw.zc.5a raw.t.5a raw.t.pdl raw.t.pdl_early raw.t.tile raw.t2.tile
      gdaki.b.5a gdaki.ac.5a gdaki.t.5a gdaki.t.pdl gdaki.t.pdl_early
      proxy.b.5a proxy.t.5a proxy.t.pdl proxy.t.pdl_early proxy.t.tile"
for M in "$FIRST" "$SECOND"; do
  bash $G $J small "$M"
  bash $G $J full "$M"
done
bash $G $J small "$(echo $REST)"
echo "== final_grid done $(date +%T)"
