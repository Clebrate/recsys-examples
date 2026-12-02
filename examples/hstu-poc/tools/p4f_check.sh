#!/bin/bash
# Slow-producer correctness check (bench/p4_check.py) of the implementations of the final plain-run campaign
# (results/p2final) and of the per-tile options of the timeline session (results/tlfinal), with their builds
# (ext_v20 / attn_v6, logs/p4f_check_final.log), and of the raw GDAKI single-stream levels (ext_v26 / attn_v9 at 680222a; ext_v27 / attn_v9, the default
# now, logs/p4f_check_final_ss.log). Posting is delayed by 2 ms and the KV rows are zeroed before each request: every variant must
# give the output of the wait kernel without delay bit for bit; 'nowait' (no wait at all) must differ.
# (logs/p4f_check.log: the same check of the previous campaign's implementations, builds ext_v18 / attn_v6.)
#   tools/p4f_check.sh JOB > logs/p4f_check_final.log        (P4F_CELLS overrides the cells: config:B:L ...;
#   P4F_RUNS="raw.ss raw.pl" runs only those levels)
set -u
J=$1
D=/lustre/fsw/coreai_devtech_all/junyiq
POC=$D/hstu-kv-rdma/repos/recsys-examples/examples/hstu-poc
S=$POC/scripts/srun2.sh
cd "$POC"
# ext_v27 / attn_v9 by default (single-stream levels); logs/p4f_check_final.log ran ext_v20 / attn_v6
export HPOC_BUILD_DIR=${HPOC_BUILD_DIR:-$POC/build/ext_v27}
AB=${HPOC_ATTN_BUILD_DIR:-$POC/build/attn_v9}
F='NCCL INFO|UserWarning|warn|UMEM|umem|DMABUF'
CELLS=${P4F_CELLS:-"M:2:4096 S:1:1024 L:1:512"}
# level name (modes of tools/p2t_grid.sh and tools/tl_grid.sh), transport, options beyond --tuned, variants
RUNS=(
  "verbs.t    verbs -                                                  5a,fused,tile,nowait"
  "verbs.sp   verbs HPOC_SPLIT_POST=1                                  5a,tile"
  "verbs.rl   verbs HPOC_RELAY=2                                       5a,tile"
  "verbs.t2   verbs HPOC_SPLIT_POST=1,HPOC_RELAY=2                     5a,tile"
  "verbs.t3   verbs HPOC_SPLIT_POST=1,HPOC_DIRECT=1                    5a,tile"
  "verbs.t4   verbs HPOC_SPLIT_POST=1,HPOC_GDR=1                       5a,tile"
  "verbs.t4s  verbs HPOC_SPLIT_POST=1,HPOC_GDR=2                       5a,tile,nowait"
  "verbs.g4s  verbs HPOC_GDR=2                                         5a,tile"
  "verbs.t4sr verbs HPOC_SPLIT_POST=1,HPOC_GDR=2,HPOC_TILE_RELOAD=1    5a,tile"
  "raw.t      raw   -                                                  5a,fused,tile,nowait"
  "raw.t2     raw   HPOC_RAW_POST=2                                    5a,tile"
  "raw.pl     raw   HPOC_RAW_POST=2,HPOC_RAW_PRELAUNCH=1               5a,tile"
  "raw.ss     raw   HPOC_RAW_POST=2,HPOC_RAW_PRELAUNCH=2               5a,tile"
  "raw.ssg    raw   HPOC_RAW_POST=2,HPOC_RAW_PRELAUNCH=2,HPOC_RAW_GDRIDX=1  5a,tile"
  "raw.plg    raw   HPOC_RAW_POST=2,HPOC_RAW_PRELAUNCH=1,HPOC_RAW_GDRIDX=1  5a,tile"
  "raw.sf     raw   HPOC_RAW_POST=2,HPOC_RAW_PRELAUNCH=3               5a,tile,nowait"
  "raw.sfg    raw   HPOC_RAW_POST=2,HPOC_RAW_PRELAUNCH=3,HPOC_RAW_GDRIDX=1  5a,tile"
  "raw.sk     raw   HPOC_RAW_POST=2,HPOC_RAW_PRELAUNCH=3,HPOC_RAW_GDRIDX=1,HPOC_RAW_SF_PRE=1  5a,tile"
  "gdaki.t    gin   NCCL_GIN_TYPE=3                                    5a,fused,tile,nowait"
  "proxy.t    gin   NCCL_GIN_TYPE=2                                    5a,fused,tile"
)
for run in "${RUNS[@]}"; do
  read -r NAME TR OPT VARS <<< "$run"
  if [ -n "${P4F_RUNS:-}" ]; then case " $P4F_RUNS " in *" $NAME "*) ;; *) continue ;; esac; fi
  E=()
  if [ "$OPT" != - ]; then IFS=, read -r -a KV <<< "$OPT"; for kv in "${KV[@]}"; do E+=(-e "$kv"); done; fi
  for cell in $CELLS; do
    IFS=: read -r C B L <<< "$cell"
    echo "== $NAME ($OPT) $C B=$B L=$L $(date +%T)"
    timeout 900 $S -j $J -n 1 -e NCCL_RMA_DISABLE=1 -e OMP_NUM_THREADS=16 -e HPOC_ATTN_BUILD_DIR=$AB "${E[@]}" -- \
      python bench/p4_check.py --transport $TR --tuned --config $C --B $B --L $L --variants $VARS \
      2>&1 | grep -v -E "$F" | grep -E 'PASS|FAIL|slow-producer|rror'
  done
done
echo "== p4f check done $(date +%T)"
