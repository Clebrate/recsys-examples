#!/usr/bin/env bash
# Launch inside an existing two-node Eos allocation. Does not allocate nodes.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
poc=$(cd "$here/../.." && pwd)
kind=${1:?Usage: bash run-eos.sh build|multinic|mixed|mixed-v1|mixed-v2 OUTPUT_DIR}
out=${2:?Supply a new output directory on shared storage}
mkdir -p "$out"
out=$(cd "$out" && pwd)
: "${SLURM_JOB_ID:?Run inside a two-node Slurm allocation}"
: "${HPOC_CONTAINER_IMAGE:?Set the PyTorch container image}"
: "${HPOC_NCCL_HOME:?Set the source-built NCCL directory}"
: "${HPOC_CUTLASS:?Set the CUTLASS directory}"
: "${HPOC_DOCA_LIB:?Set the built DOCA wrapper directory}"
: "${HPOC_FBGEMM_HSTU:?Set FBGEMM/fbgemm_gpu/experimental/hstu}"
mapfile -t hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
[[ ${#hosts[@]} -ge 2 ]] || { echo 'Two nodes required' >&2; exit 2; }
export MASTER_ADDR=${hosts[0]} HPOC_MASTER_PORT=${HPOC_MASTER_PORT:-29761}
export PYTHONPATH="$poc:$HPOC_FBGEMM_HSTU${PYTHONPATH:+:$PYTHONPATH}"
export HPOC_ATTN_BUILD_DIR=${HPOC_ATTN_BUILD_DIR:-$poc/build/attn}
export LD_LIBRARY_PATH="$HPOC_NCCL_HOME/lib:$HPOC_DOCA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NCCL_NET_PLUGIN=none NCCL_NET=IB NCCL_RMA_DISABLE=1 OMPI_MCA_coll=^ucc
export OMP_NUM_THREADS=16 MAX_JOBS=8
case "$kind" in
  build) command=(python3 -c 'from runtime import native; from hstu_poc.attn_ext import attn_ext; native(verbose=True); attn_ext(verbose=True)') ;;
  multinic) command=(python3 "$here/multinic.py" --out "$out/multinic_final.jsonl") ;;
  mixed) command=(python3 "$here/mixed_serving_v3.py" --out "$out/mixed_priority.jsonl") ;;
  mixed-v1) command=(python3 "$here/mixed_serving.py" --out "$out/mixed.jsonl") ;;
  mixed-v2) command=(python3 "$here/mixed_serving_v2.py" --out "$out/mixed_reserved.jsonl") ;;
  *) echo "Unknown experiment: $kind" >&2; exit 2 ;;
esac
if [[ "$kind" != build && -e "${command[-1]}" ]]; then
  echo 'Output already exists; choose a fresh output directory' >&2
  exit 2
fi
[[ "$kind" != build ]] || export PYTHONPATH="$here:$PYTHONPATH"
exec srun --jobid="$SLURM_JOB_ID" --overlap --nodes=2 --ntasks=2 --ntasks-per-node=1 \
  --nodelist="${hosts[0]},${hosts[1]}" --cpu-bind=none --kill-on-bad-exit=1 \
  --container-image="$HPOC_CONTAINER_IMAGE" \
  --container-mounts="${HPOC_CONTAINER_MOUNTS:-/lustre:/lustre}" \
  --container-workdir="$poc" --export=ALL "${command[@]}"
