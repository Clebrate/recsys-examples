#!/bin/bash
# Correctness of CPU verbs per-tile v4 (verbs.t4: the worker stores its progress words into GPU memory through a
# GDRCopy mapping, the attention polls them there; no relay kernel), against v2 (verbs.t2, the relay) as a control.
#  1. Slow producer (bench/p4_check.py as tools/p4f_check.sh): posting delayed 2 ms, KV rows zeroed before each
#     request; the per-tile output must equal the per-layer wait's bit for bit, 'nowait' must differ.
#  2. No delay, many requests: each request is posted and consumed as in the measurements (layer 0 before the graph
#     launch, the rest right after it), KV rows zeroed before each; every output must equal the reference bit for bit.
#     A progress word that ever reached the GPU before the data it reports would show up as a difference.
#   tools/p4g_check.sh JOB > logs/p4g_check_v20.log      (P4G_CELLS / P4G_STRESS_CELLS: config:B:L ..., P4G_TRIALS)
set -u
J=$1
D=/lustre/fsw/coreai_devtech_all/junyiq
POC=$D/hstu-kv-rdma/repos/recsys-examples/examples/hstu-poc
S=$POC/scripts/srun2.sh
cd "$POC"
# builds as tools/p2t_grid.sh (logs/p4g_check.log ran ext_v19 / attn_v7, where t4s used mode 6: mode 4's code)
export HPOC_BUILD_DIR=${HPOC_BUILD_DIR:-$POC/build/ext_v20}
AB=${HPOC_ATTN_BUILD_DIR:-$POC/build/attn_v6}
F='NCCL INFO|UserWarning|warn|UMEM|umem|DMABUF'
CELLS=${P4G_CELLS:-"M:2:4096 S:1:1024 L:1:512"}
STRESS=${P4G_STRESS_CELLS:-"S:1:1024 L:1:512 M:2:4096 L:8:4096"}
TRIALS=${P4G_TRIALS:-2000}   # 2000 x 2 variants of L:8:4096 take ~3 min; keep each cell under ~15 min (p4_check.py)
RUNS=(   # t4: attention wait mode 5 (gpu-scope acquire); t4s: mode 4 (system-scope acquire)
  "verbs.t2  HPOC_SPLIT_POST=1,HPOC_RELAY=2"
  "verbs.t4  HPOC_SPLIT_POST=1,HPOC_GDR=1"
  "verbs.t4s HPOC_SPLIT_POST=1,HPOC_GDR=2"
)
check() {   # name opts cell variants slow_ms trials
  local NAME=$1 OPT=$2 cell=$3 VARS=$4 SLOW=$5 N=$6 kv C B L
  local -a E=() KV=()
  IFS=, read -r -a KV <<< "$OPT"; for kv in "${KV[@]}"; do E+=(-e "$kv"); done
  IFS=: read -r C B L <<< "$cell"
  echo "== $NAME ($OPT) $C B=$B L=$L slow ${SLOW} ms, $N requests $(date +%T)"
  timeout 1800 $S -j $J -n 1 -e NCCL_RMA_DISABLE=1 -e OMP_NUM_THREADS=16 -e HPOC_ATTN_BUILD_DIR=$AB "${E[@]}" -- \
    python bench/p4_check.py --transport verbs --tuned --config $C --B $B --L $L --variants $VARS \
    --slow-ms $SLOW --trials $N 2>&1 | grep -v -E "$F" | grep -E 'PASS|FAIL|slow-producer|rror'
}
for run in "${RUNS[@]}"; do
  read -r NAME OPT <<< "$run"
  for cell in $CELLS; do check $NAME $OPT $cell 5a,tile,nowait 2 3; done
done
for run in "${RUNS[@]}"; do
  read -r NAME OPT <<< "$run"
  N=$TRIALS; [ $NAME = verbs.t2 ] && N=$((TRIALS / 4))   # the relay: a shorter control of the harness
  for cell in $STRESS; do check $NAME $OPT $cell 5a,tile 0 $N; done
done
echo "== p4g check done $(date +%T)"
