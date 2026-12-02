#!/bin/bash
# P2t: best plain-run latency of every RDMA mechanism x wait variant x latency option, against recompute and the
# basic implementation. Host clock (request issued -> output seen), isolated requests, one CUDA graph per cell.
#   tools/p2t_grid.sh JOB small|full "verbs.b.5a raw.t.fused ..."     (one process per mode on GPU 0 / NIC 0)
#   tools/p2t_grid.sh JOB small|full recompute                        (recompute + local on GPU 7 of node A)
# P2T_OUT: output directory (default results/p2t); P2T_RECOMPUTE_GPU: node A's GPU for recompute (default 7);
# P2T_PAIR_LOCAL="mode ...": these modes also measure the local hit in their process, per cell before the mode.
# mode = transport.level.variant: transport verbs|raw|gdaki|proxy; level b (basic), b2 (basic again: run-to-run
# noise), t (--tuned: every option), zc (GDAKI zero-copy descriptor only), spin (verbs spinning worker only),
# ac (GIN adaptive contexts only); variant 5a|pdl|pdl_early|fused|tile (P4 wait variants; tile = per-tile waits on
# every mechanism). Builds: ext_v27 / attn_v9 (default since the single-stream levels ss, sf, sfg, sk); ext_v20 / attn_v6 (the
# final campaign, levels t4s and pl: docs/results.md Appendix C); ext_v13 / attn_v2 (raw GDAKI
# per-tile); ext_v12 (GIN per-tile); earlier P2t runs used ext_v8 / attn and ext_v9 / attn_v2 (CPU verbs per-tile).
set -u
J=$1; GRIDN=$2; MODES=$3
D=/lustre/fsw/coreai_devtech_all/junyiq
POC=$D/hstu-kv-rdma/repos/recsys-examples/examples/hstu-poc
R=${P2T_OUT:-$D/hstu-kv-rdma/results/p2t}   # P2T_OUT: e.g. results/p2t_ctl for same-allocation controls
S=$POC/scripts/srun2.sh
mkdir -p $R
cd "$POC"
# ext_v20 / attn_v6 (the default before the single-stream levels): the builds of the report's final campaign (results/p2final, results/tlfinal): the
# attention sources unchanged since 1196d77 and the extension with GDRCopy progress words (levels t4, t4s). Earlier
# campaigns ran ext_v18 / attn_v6 (results/p2f, tl7) and ext_v19 / attn_v7 (results/p2g, tl8; 9ecd29f). A build directory rebuilds in place when its sources
# change: a new source state gets a new directory
# ext_v27 / attn_v9 (default since the raw GDAKI single-stream levels ss, sf, sfg, sk: post_plan kernel, attention wait
# mode 6); the final campaign builds ext_v20 / attn_v6 stay as they are (pass HPOC_BUILD_DIR / HPOC_ATTN_BUILD_DIR)
export HPOC_BUILD_DIR=${HPOC_BUILD_DIR:-$POC/build/ext_v27}
AB=${HPOC_ATTN_BUILD_DIR:-$POC/build/attn_v9}
case $GRIDN in
  small) CELLS=("--configs S,M,L --L 512,1024,1536,2048,3072,4096 --B 1,2,4,8 --budget-s 1.0 --min-iters 50 --max-iters 1000") ;;
  full)  CELLS=("--configs S,M,L --L 6144,8192,12288,16384,24576,32768 --B 1,2,4,8,16,32 --budget-s 1.0 --min-iters 10 --max-iters 300"
               "--configs S,M,L --L 512,1024,1536,2048,3072,4096 --B 16,32 --budget-s 1.0 --min-iters 10 --max-iters 300") ;;
esac
COMMON="--C 256 --isolated --clock host"
POOL="--pool-gb 40 --local-gb 40"
F='NCCL INFO|UserWarning|warn|UMEM|umem|DMABUF'
run() { echo "== $* $(date +%T)"; timeout 5400 "$@" 2>&1 | grep -v -E "$F" | grep -E '^P2|rror|SKIP|check [1-9]' ; }
for m in $MODES; do
  for c in "${CELLS[@]}"; do
    if [ "$m" = recompute ]; then
      run $S -j $J -1 -e HPOC_LOCAL_OFFSET=${P2T_RECOMPUTE_GPU:-7} -e OMP_NUM_THREADS=16 -e HPOC_ATTN_BUILD_DIR=$AB -- python bench/grid.py --modes recompute,local \
          $c $COMMON --mem-gb 76 --out $R/${GRIDN}_recompute --tag p2t-$GRIDN
      continue
    fi
    IFS=. read -r T LV V <<< "$m"
    E=(); TR="--transport $T --nqp 4"
    case $T in gdaki) E=(-e NCCL_GIN_TYPE=3); TR="--transport gin" ;; proxy) E=(-e NCCL_GIN_TYPE=2); TR="--transport gin" ;; esac
    X=()   # t2: per-tile v2 (CPU verbs split posting + relay v2; raw GDAKI post kernel v2), see tools/tl_grid.sh
    case $LV in t) O="--tuned" ;; zc) O="--zc" ;; spin) O="--spin" ;; ac) O="--adapt-ctx" ;;
      t2) O="--tuned"; X=(-e HPOC_SPLIT_POST=1 -e HPOC_RELAY=2 -e HPOC_RAW_POST=2) ;;
      t4) O="--tuned"; X=(-e HPOC_SPLIT_POST=1 -e HPOC_GDR=1 -e HPOC_RAW_POST=2) ;;   # CPU verbs: GDRCopy progress, no relay (mode 5)
      t4s) O="--tuned"; X=(-e HPOC_SPLIT_POST=1 -e HPOC_GDR=2 -e HPOC_RAW_POST=2) ;;  # the same, system-scope acquire (mode 4)
      g4s) O="--tuned"; X=(-e HPOC_GDR=2 -e HPOC_RAW_POST=2) ;;   # the GPU-memory word (system scope) without split posting
      t4sr) O="--tuned"; X=(-e HPOC_SPLIT_POST=1 -e HPOC_GDR=2 -e HPOC_RAW_POST=2 -e HPOC_TILE_RELOAD=1) ;;   # t4s, progress reloaded at every tile
      pl) O="--tuned"; X=(-e HPOC_RAW_POST=2 -e HPOC_RAW_PRELAUNCH=1) ;;   # pl: raw GDAKI v3 (post graph on its own stream)
      ss) O="--tuned"; X=(-e HPOC_RAW_POST=2 -e HPOC_RAW_PRELAUNCH=2) ;;   # ss: raw GDAKI single stream (post kernel + PDL bridge)
      ssg) O="--tuned"; X=(-e HPOC_RAW_POST=2 -e HPOC_RAW_PRELAUNCH=2 -e HPOC_RAW_GDRIDX=1) ;;   # ss + table index in GPU memory (GDRCopy)
      plg) O="--tuned"; X=(-e HPOC_RAW_POST=2 -e HPOC_RAW_PRELAUNCH=1 -e HPOC_RAW_GDRIDX=1) ;;   # pl + table index in GPU memory
      sf) O="--tuned"; X=(-e HPOC_RAW_POST=2 -e HPOC_RAW_PRELAUNCH=3) ;;   # single stream, no publisher: the attention checks the CQEs (mode 6)
      sfg) O="--tuned"; X=(-e HPOC_RAW_POST=2 -e HPOC_RAW_PRELAUNCH=3 -e HPOC_RAW_GDRIDX=1) ;;   # sf + table index via GDRCopy
      sk) O="--tuned"; X=(-e HPOC_RAW_POST=2 -e HPOC_RAW_PRELAUNCH=3 -e HPOC_RAW_GDRIDX=1 -e HPOC_RAW_SF_PRE=1) ;;   # sfg, post kernel launched before the graph (same stream)
      *) O="" ;; esac
    MD=$m; case " ${P2T_PAIR_LOCAL:-} " in *" $m "*) MD=local,$m ;; esac
    run $S -j $J -n 1 -e NCCL_RMA_DISABLE=1 -e OMP_NUM_THREADS=16 -e HPOC_ATTN_BUILD_DIR=$AB "${E[@]}" "${X[@]}" -- python bench/p2.py $TR --label $m \
        --modes $MD --p4 $V $O $c $COMMON $POOL --out $R/${GRIDN}_$m --tag p2t-$GRIDN
  done
done
echo "== p2t $GRIDN done: $MODES $(date +%T)"
