#!/bin/bash
# P4b: wait variants on a regular grid: configs S/M x L 1k/2k/4k/8k/16k x B 1/2/4/8, C = 256.
#   5a (wait kernel, CUDA graph) | 5a eager | pdl (attention launched with PDL after the wait kernel) | fused (i)
#   tools/p4_grid2.sh JOB "gdaki raw verbs proxy"
set -u
J=$1; TRS=${2:-"raw gdaki verbs proxy"}
D=/lustre/fsw/coreai_devtech_all/junyiq
POC=$D/hstu-kv-rdma/repos/recsys-examples/examples/hstu-poc
R=$D/hstu-kv-rdma/results/p4b
S=$POC/scripts/srun2.sh
mkdir -p $R
cd "$POC"
export HPOC_BUILD_DIR=$POC/build/ext_v5
CELLS="--configs S,M --L 1024,2048,4096,8192,16384 --B 1,2,4,8 --C 256 --isolated --budget-s 1 --min-iters 10 --max-iters 300 --pool-gb 40 --local-gb 40"
F='NCCL INFO|UserWarning|warn|UMEM|umem|DMABUF'
for T in $TRS; do
  case $T in
    gdaki) TR="--transport gin --label gdaki"; E=(-e NCCL_GIN_TYPE=3); VS=("5a" "5a --eager" "pdl" "fused") ;;
    proxy) TR="--transport gin --label proxy"; E=(-e NCCL_GIN_TYPE=2); VS=("5a" "pdl") ;;
    raw)   TR="--transport raw --nqp 4 --label raw"; E=(); VS=("5a" "5a --eager" "pdl" "fused") ;;
    verbs) TR="--transport verbs --nqp 4 --label verbs"; E=(); VS=("5a" "fused") ;;
  esac
  for V in "${VS[@]}"; do
    set -- $V
    echo "== $T $V $(date +%T)"
    timeout 2400 $S -j $J -n 1 -e NCCL_RMA_DISABLE=1 -e OMP_NUM_THREADS=8 "${E[@]}" -- python bench/p2.py $TR --p4 $1 ${2:-} \
      --modes ${T} $CELLS --out $R/${T}_$1${2:+_eager} --tag p4b-$1${2:+-eager} 2>&1 | grep -v -E "$F" | grep -E '^\[r0\]|rror'
  done
done
echo "== p4b done $(date +%T)"
