#!/usr/bin/env bash
# Launch only inside an existing two-node allocation; never allocate resources.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
poc=$(cd "$here/../.." && pwd -P)
usage() {
  cat <<'EOF'
Usage:
  bash run-eos.sh build
  bash run-eos.sh run NEW_OUTPUT_DIRECTORY [transport_compare.py options]

Run requires a new shared output directory. The committed run1/ data cannot be
used as an output target. This launcher does not allocate Slurm resources.
EOF
}
mode=${1:-help}
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  help|-h|--help) usage; exit 0 ;;
  build) [[ $# -eq 0 ]] || { usage >&2; exit 2; } ;;
  run)
    [[ $# -ge 1 ]] || { usage >&2; exit 2; }
    out_arg=$1
    shift
    for arg in "$@"; do
      case "$arg" in
        --o|--o=*|--ou|--ou=*|--out|--out=*) echo 'Do not override --out; supply a new output directory instead' >&2; exit 2 ;;
      esac
    done
    ;;
  *) usage >&2; exit 2 ;;
esac
: "${SLURM_JOB_ID:?Run inside an existing two-node Slurm allocation}"
: "${SLURM_JOB_NODELIST:?Slurm node list is required}"
: "${HPOC_CONTAINER_IMAGE:?Set the PyTorch container image}"
: "${HPOC_NCCL_HOME:?Set the source-built NCCL directory}"
: "${HPOC_CUTLASS:?Set the CUTLASS directory}"
: "${HPOC_DOCA_LIB:?Set the built DOCA wrapper directory}"
: "${HPOC_FBGEMM_HSTU:?Set FBGEMM/fbgemm_gpu/experimental/hstu}"
mapfile -t hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
[[ ${#hosts[@]} -ge 2 ]] || { echo 'Two nodes are required' >&2; exit 2; }
export MASTER_ADDR=${hosts[0]} HPOC_MASTER_PORT=${HPOC_MASTER_PORT:-29761}
export HPOC_TCP_PORT=${HPOC_TCP_PORT:-29860}
export PYTHONPATH="$here:$poc:$HPOC_FBGEMM_HSTU${PYTHONPATH:+:$PYTHONPATH}"
export HPOC_ATTN_BUILD_DIR=${HPOC_ATTN_BUILD_DIR:-$poc/build/attn}
export LD_LIBRARY_PATH="$HPOC_NCCL_HOME/lib:$HPOC_DOCA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NCCL_NET_PLUGIN=none NCCL_NET=IB NCCL_RMA_DISABLE=1 OMPI_MCA_coll=^ucc
# The versioned main program explicitly sets torch.set_num_threads(1).
export OMP_NUM_THREADS=16 MAX_JOBS=${MAX_JOBS:-8}
if [[ "$mode" == build ]]; then
  command=(python3 -c 'from runtime import native; from hstu_poc.attn_ext import attn_ext; native(verbose=True); attn_ext(verbose=True)')
else
  out=$(realpath -m -- "$out_arg")
  case "$out" in
    "$here/run1"|"$here/run1/"*|"$here/data"|"$here/data/"*)
      echo 'Committed measurement data are read-only; choose a fresh output directory' >&2
      exit 2
      ;;
  esac
  [[ ! -e "$out" ]] || { echo 'Output directory already exists; choose a new directory' >&2; exit 2; }
  mkdir -p -- "$(dirname "$out")"
  mkdir -- "$out"
  command=(python3 "$here/transport_compare.py" "$@" --out "$out/transport.jsonl")
fi
exec srun --jobid="$SLURM_JOB_ID" --overlap --nodes=2 --ntasks=2 --ntasks-per-node=1 \
  --nodelist="${hosts[0]},${hosts[1]}" --cpu-bind=none --kill-on-bad-exit=1 \
  --container-image="$HPOC_CONTAINER_IMAGE" \
  --container-mounts="${HPOC_CONTAINER_MOUNTS:-/lustre:/lustre}" \
  --container-workdir="$poc" --export=ALL "${command[@]}"
