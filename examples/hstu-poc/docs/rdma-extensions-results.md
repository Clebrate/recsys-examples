# Remote KV cache for HSTU: topology-aware multi-NIC fetch and mixed-request scheduling

Follow-up measurements, 3 December 2026; report prepared 5 December 2026.
Base: Junyi Qiu's `hstu-kv-rdma-poc`, commit `818c92565f68b0f7251e165f57da7c8443125bc9`.
Read alongside [the original results](results.md). Code and committed evidence:
[`experiments/rdma_extensions`](../experiments/rdma_extensions/).

## Summary

Queue-order references below use first-in, first-out (FIFO).

Two extensions were implemented with real remote CPU-memory RDMA reads and real HSTU candidate inference.
Neither introduces a local CPU KV cache, reduces precision, skips history, or changes candidate computation.

- **Topology-aware two-NIC fetch reduces per-request latency by 39.2–48.7%** against the already optimized
  single-NIC per-tile implementation over six M configurations. At B = 8, L = 16384, latency is
  86.7662 → 44.5547 ms (1.947×). Each NIC writes its nearby GPU; the neighboring GPU forwards its portion
  over NVLink. Transfer-only effective bandwidth, including submission, waits and forwarding, is
  94.3–97.5 GB/s. Both NICs writing directly to GPU 0 is slower than one NIC on the captured topology.
- **Short-priority transfer reduces short P99** from 126.270 to 4.585 ms at 90% nominal load. All-request
  P99 falls 127.901 → 117.444 ms, but long P99 rises 133.656 → 171.647 ms (+28.4%). Completed rate is
  unchanged at about 640.8 requests/s. This changes waiting time, not network capacity.
- **Resource rules differ.** Two-NIC fetch adds an active NIC, CPU worker and neighboring GPU memory/copy
  resources, outside the original report's one-NIC/no-NVLink scope. Scheduling keeps one GPU/NIC and the
  same 16-slot, 12 GiB receive region across policies.
- **Negative results are retained:** chunk round-robin worsens overall P99; reserving slots alone does not
  fix FIFO blocking. Short-priority compute adds almost no benefit over short-priority transfer.
- All 72 multi-NIC measurements passed full history-byte and model-output checks. Scheduling passed 1040
  independent correctness checks and 6840 timed samples; all 21 policy groups have identical input traces
  and byte counts. These short synthetic runs do not establish production capacity or full-node scaling.
  The two extensions have not been combined.

## 1. Goal, rules and expectations

The original study shows that large fetches already approach one 400 Gb/s NIC's capacity. Notification
refinements cannot remove the byte-transfer lower bound. This follow-up asks:

1. With another NIC and neighboring GPU available, can the model GPU use the second network path without
   paying for a poor direct PCIe route?
2. At fixed GPU/NIC capacity, can short requests avoid waiting behind a long user's KV transfer, and what
   happens to long requests and overall latency?

History K/V remain in a remote node's host memory. Every request fetches its history again. The seeded
pool is an always-hit synthetic KV store: no production key lookup, miss handling or hit-rate model.
Locally generated reference data are used only for untimed correctness checks.

The original [results §1](results.md#1-goal-rules-and-expectations) excludes more than one NIC per GPU and
NVLink transfer paths. Multi-NIC is therefore an extension of the resource budget, not an improvement
under those original rules. No new fetch-versus-recompute break-even is claimed.

## 2. Setup

### 2.1 Platform and allocations

Two Eos DGX H100 nodes per job; H100 80 GB, ConnectX-7 400 Gb/s InfiniBand, driver 535.129.03,
PyTorch 2.13.0a0+9186a08b2c.nv26.07, CUDA 13.3, original source-built NCCL/DOCA and FBGEMM Hopper attention
dependencies. Inference is rank 0; rank 1 provides host-memory KV.

| Job | Nodes | Experiment | Elapsed | Final state |
|---|---|---|---|---|
| 6742420 | eos0425, eos0444 | Multi-NIC and initial scheduling | 13:21 | COMPLETED, 0:0 |
| 6742480 | eos0425, eos0444 | Slot reservation | 05:38 | COMPLETED, 0:0 |
| 6742494 | eos0178, eos0189 | Final short-priority policies | 05:00 | COMPLETED, 0:0 |

GPU 0 uses `mlx5_0`; GPU 1 uses `mlx5_3`. In the captured first-job topology, GPU 0 ↔ mlx5_0 and
GPU 1 ↔ mlx5_3 are `PXB`, GPU 0 ↔ mlx5_3 is `SYS`, GPU 0 ↔ GPU 1 is `NV18`.
See the [two-node topology capture](../experiments/rdma_extensions/data/run1/topology.log).
NIC numbering is machine-specific; reruns must check the mapping.

### 2.2 Model and workload

M: 8 layers, width 1024, 4 heads × 256 dimensions, BF16, 256 candidates. All-layer history K/V use
32768 bytes/token/user. Weights and inputs are synthetic, not production-trained recommendation data.

| Experiment | Histories | Batch / request | Resources |
|---|---|---|---|
| Multi-NIC | 4096, 16384, 32768 | B = 1, 8 | GPU 0; relay also GPU 1 and second NIC |
| Mixed serving | 90% L = 512, 10% L = 16384 | B = 1 | One GPU, one NIC, 16 slots |

Multi-NIC engines have 12 GiB registered regions. Remote registrations share **one** CPU allocation;
the relay has a separate GPU 1 region. Scheduling has a 12 GiB receive region and an 8 GiB remote CPU
pool with 12 seeded user versions. Slots hold temporary in-flight data, not reusable local cache hits.

### 2.3 Timing and statistics

Multi-NIC: three repeats, randomized mode order per case, two untimed warmups then 12 timed requests per
point. Tables are the **median of three repeat means**, not pooled-request medians. A host timer includes
posting, graph launch and waiting for the final GPU event. Transfer-only timing includes forwarding and
waits but omits model computation. Effective GB/s uses original history bytes and decimal GB.

Serving: identical Poisson arrivals, lengths, user versions, candidates and total bytes within each policy
group; three repeats. Each run has 1 s warmup, 8 s measured arrivals, then drains all requests. Latency is
scheduled arrival through GPU completion, including admission and queueing. P99 is calculated per run;
tables show three-run medians, not pooled percentiles or confidence intervals. Completed rate includes
all requests and wall time including warmup/drain. There is no dynamic compute batching; the model GPU
executes one request at a time.

```text
average_history_bytes = (0.9 × 512 + 0.1 × 16384) × 32768
nominal_requests_per_second = 49.4e9 / average_history_bytes
offered_rate = load_fraction × nominal_requests_per_second
```

70%/90% refer to this estimated single-NIC capacity, not measured utilization or a proven stable limit.

## 3. Implementations and code changes

### 3.1 Multi-NIC: split, fetch near each NIC, forward per layer

`plans.batch_segments` divides each layer's historical sequence into disjoint halves, keeping the K/V
layout and candidate gaps. NIC 0 fetches the newer half into GPU 0; NIC 3 fetches the older half into
GPU 1. Before a layer's attention, GPU 0 waits for both completion sequence flags, copies the older K/V
ranges from GPU 1, then computes. Later layers can continue arriving. Copies run in GPU 0's current
stream, captured with the forward graph. No custom NVLink kernel or new attention arithmetic is added.

```mermaid
flowchart LR
    R["Remote CPU: one KV allocation"] --> N0["NIC mlx5_0"]
    R --> N1["NIC mlx5_3"]
    N0 --> G0["GPU 0: newer half"]
    N1 --> G1["GPU 1: older half"]
    G1 -->|"NVLink: each ready layer"| G0
    G0 --> C["Candidate attention on GPU 0"]
```

| Raw mode | Behavior |
|---|---|
| `single_layer` | One NIC, completion wait before each layer |
| `single_tile` | One NIC, original per-tile attention waits, GDRCopy progress, split posting |
| `dual_direct` | Two NICs fetch disjoint halves directly into GPU 0; layer waits |
| `dual_relay` | Each NIC writes its nearby GPU; layer waits and peer forwarding |

The headline baseline is `single_tile`, not basic CPU verbs. The relay is a layer pipeline; it does not
extend the single-NIC per-tile waits across two NICs. This measures the combined data path, not isolated
ablations of layer overlap or submission splitting.

Native changes touch three existing files:

- `csrc/verbs_kv.h`, `csrc/verbs_kv.cpp`: optional `external_buffer` in `VerbsKV`; register existing memory
  with another NIC, and guard deallocation with `owns_buffer`. Destroy borrowers before the owner.
  This experimental raw-pointer API leaves size, lifetime and device validation to the caller.
  Mapped host progress allocations add `cudaHostAllocPortable` for cross-GPU completion access.
- `csrc/bindings.cpp`: expose the constructor argument and add `enable_peer` and `peer_copy`. With peer
  access enabled and the engines' `cudaMalloc` allocations, copying uses `cudaMemcpyAsync` with
  device-to-device kind in the current stream. `cudaMemcpyPeerAsync` failed graph capture on the tested
  stack; the initial failed attempt is excluded from all reported measurements.

Default callers still allocate their own buffers. Per-tile waits and GDRCopy notification are reused
from Junyi's implementation, not introduced by this follow-up.

### 3.2 Scheduling: bounded posting, protected admission, short-priority chunks

`mixed_segments` maps remote history into a temporary slot. `chunks` preserves all bytes exactly once
while grouping reads into bounded work items. The existing CPU verbs worker performs RDMA; Python
chooses a work item before posting. Already-posted reads cannot be cancelled or preempted.

The final policy, `short_network_reserved`, combines:

1. **Protected receive capacity:** at most 12 of 16 slots hold long requests. Pending short requests can
   bypass blocked long admissions. Protection allocates no additional memory.
2. **Short-priority transfer:** choose a short request at each posting opportunity; long requests retain
   arrival order. Classification is the explicit L = 512 synthetic class, not a general size predictor.
3. **Bounded advance posting:** 16 MiB work items, at most two queued, keeping about 32 MiB of chunked
   work outstanding. Each item is split over four reliable-connected queue pairs.

Earlier variants used 4 MiB × 8 work items: a similar 32 MiB window with more control work. These are
phase-level comparisons, not a factorial ablation of every parameter. Each phase remeasures its own
FIFO baseline. Whole-request FIFO items cover entire requests; its two-item window is not 32 MiB.

The GPU begins computation after the request's full history arrives. `short_network_reserved` leaves
the compute-ready queue in completion order. `short_first_reserved` additionally prioritizes short
ready computations, without preempting a running GPU request.

Code is in `plans.py` and `mixed_serving_v3.py`; v1 and v2 preserve the preceding executed experiments.
These are separate experimental entry points. They do not replace production serving or `serving2.py`.

## 4. Plain-run multi-NIC results

Three-repeat medians of request mean times, ms:

| B | L | Single NIC, per-tile | Two NICs direct | Two NICs via neighbor | Speedup | Latency reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4096 | 2.7680 | 3.1404 | 1.6845 | 1.643× | 39.15% |
| 1 | 16384 | 10.9005 | 12.4309 | 5.9532 | 1.831× | 45.39% |
| 1 | 32768 | 21.7353 | 24.8147 | 11.8039 | 1.841× | 45.69% |
| 8 | 4096 | 21.7591 | 24.2374 | 11.2742 | 1.930× | 48.19% |
| 8 | 16384 | 86.7662 | 96.7196 | 44.5547 | 1.947× | 48.65% |
| 8 | 32768 | 173.4421 | 193.3945 | 88.9102 | 1.951× | 48.74% |

B = 8, L = 16384 transfers 4,294,967,296 bytes. Even ideal 50 GB/s single-NIC payload needs 85.899 ms.
Two paths change that capacity bound. Results are consistent with the captured topology: the second
NIC's direct GPU 0 route is poor; fetching to GPU 1 and forwarding enables nearly both links' payload
rates. The route-level cause has not been isolated using PCIe performance counters.

| B | L | Single-NIC transfer ms | Relay transfer ms | Relay effective GB/s |
|---:|---:|---:|---:|---:|
| 1 | 4096 | 2.7298 | 1.4234 | 94.30 |
| 1 | 16384 | 10.8630 | 5.5517 | 96.70 |
| 1 | 32768 | 21.6939 | 11.0537 | 97.14 |
| 8 | 4096 | 21.6934 | 11.1086 | 96.66 |
| 8 | 16384 | 86.6744 | 44.1217 | 97.34 |
| 8 | 32768 | 173.3378 | 88.1263 | 97.47 |

The donor GPU runs no concurrent model. This is target-GPU latency, not proof of 1.95× full-node
throughput when all eight GPUs/NICs are busy. Borrowing a NIC may slow its own serving workload.

## 5. Mixed-request serving results

Final phase, one GPU/NIC; P99 in ms. Earlier phases and admission delay are in the generated
[complete tables](../experiments/rdma_extensions/MEASUREMENTS.md).

| Nominal load | Policy | Short P99 | Long P99 | All P99 | Completed requests/s |
|---:|---|---:|---:|---:|---:|
| 70% | Whole-request FIFO | 64.163 | 68.769 | 64.372 | 506.60 |
| 70% | Chunk round-robin, protected slots | 7.843 | 134.258 | 76.860 | 506.65 |
| 70% | Short-priority transfer, protected slots | 4.485 | 87.145 | 48.625 | 506.65 |
| 70% | Short-priority transfer and compute, protected slots | 4.461 | 87.340 | 48.627 | 506.65 |
| 90% | Whole-request FIFO | 126.270 | 133.656 | 127.901 | 640.79 |
| 90% | Chunk round-robin, protected slots | 25.882 | 229.877 | 175.245 | 640.75 |
| 90% | Short-priority transfer, protected slots | 4.585 | 171.647 | 117.444 | 640.75 |
| 90% | Short-priority transfer and compute, protected slots | 4.590 | 171.689 | 117.477 | 640.75 |

Short-priority transfer reduces short P99 by 93.0% / 96.4% at 70% / 90% nominal load; all P99 falls
24.5% / 8.2%, while long P99 grows 26.7% / 28.4%. Overall P99 is computed over all requests, not by
averaging class percentiles. Adoption depends on class-specific latency requirements.

### 5.1 What did not work

- Initial 4 MiB chunk FIFO adds control work without fixing blocking: at 90%, all P99 is 219.037 ms
  versus 128.276 ms for whole FIFO.
- Initial round-robin helps short requests at moderate load but stretches long completion: at 70%,
  short P99 is 14.651 versus 64.364 ms, but all P99 worsens 64.602 → 103.662 ms. At 90% even short
  P99 is worse than whole FIFO.
- Reservation alone leaves transfer FIFO intact and barely helps. With round-robin at 90% in phase 2,
  reservation lowers short P99 141.849 → 59.141 ms, but all P99 remains worse than FIFO.
- The measured 50 ms age rule does not recover FIFO's all-request P99; it is not a proven wait bound.
  Final short priority also has no hard long-request starvation bound under arbitrary short arrivals.
- Short-priority compute adds no material gain once transfer is prioritized.

## 6. Correctness and audit

All methods preserve BF16 history bytes and use the same locally generated reference computation.
The host pool contains seeded finite values rather than uninitialized memory.

- Multi-NIC: poison receive regions for correctness runs; check every historical destination byte and
  exact model-output equality. Check again after timing and check bytes after transfer-only timing.
  All 72 records pass.
- Scheduling: 80 separately poisoned correctness requests per policy; compare every model output and
  check edge regions of each history segment. Timed runs sample every 64th request: 1040 independent
  correctness checks and 6840 timing samples pass. This is not full byte validation of every timed request.
- The analyzer reads all 103 gzip request traces and audits 21 repeat/load groups: identical arrival
  times, IDs, lengths, counts and total bytes across policies, and no dropped requests. User and candidate
  selection are deterministic and common across policies in the source.
- Five CPU tests cover exact two-path byte coverage, chunk size/range preservation, the earlier age
  rule, protected admission and short priority keeping FIFO among long requests.

The original 109-file text snapshot was checked against Git blob hashes. Packaging moves the measured
native changes into `csrc`; all nine compiled native files match the successful measured extension
byte-for-byte. Workload/planner scripts are unchanged. `runtime.py` only changes source/build directory
resolution; `analyze.py` changes data/output paths, adds evidence hash checks and updates explanatory text. The new portable launcher is
syntax-checked but has not been rerun on GPUs. No new hardware measurements were made for this PR.

## 7. Limits and next measurements

Scope is M only, synthetic always-hit KV, short runs, one target GPU. There is no statistical
significance test, production recommendation-quality or revenue result, all-GPU concurrency run,
real key-service integration, long-term stability check, or combined multi-NIC/scheduler measurement.

Next material measurements: full-node throughput under donor GPU/NIC contention, including donor
latency and CPU cost; and longer scheduling runs with realistic length distributions and a long-request
wait bound. These are follow-up questions, not results of this branch.

## Appendix A. Reproduction

The original [README](../README.md) describes build dependencies. CPU-only validation needs no PyTorch:

```bash
cd examples/hstu-poc/experiments/rdma_extensions
python3 -m unittest -v test_plans.py
python3 analyze.py
```

GPU reruns need a shared checkout and an existing two-node DGX H100 allocation. Set paths visible inside
the container; the tested image was NGC PyTorch 26.07, with the original source-built dependencies.

```bash
export HPOC_CONTAINER_IMAGE=/shared/images/pytorch-26.07.sqsh
export HPOC_NCCL_HOME=/shared/nccl/build
export HPOC_CUTLASS=/shared/cutlass
export HPOC_DOCA_LIB=/shared/recsys-examples/examples/hstu-poc/build/doca
export HPOC_FBGEMM_HSTU=/shared/FBGEMM/fbgemm_gpu/experimental/hstu
export HPOC_CONTAINER_MOUNTS=/shared:/shared
# Eos uses /lustre: substitute the corresponding paths and mount.
bash run-eos.sh build runs/prebuild
bash run-eos.sh multinic runs/new-multinic
bash run-eos.sh mixed-v1 runs/new-phase1
bash run-eos.sh mixed-v2 runs/new-phase2
bash run-eos.sh mixed runs/new-phase3
```

The launcher requests no allocation. GPU/NIC identities and inference worker cores (48, 50, 52) match
the measured Eos setup; inspect and adapt them elsewhere. Port defaults to 29761 via `HPOC_MASTER_PORT`.
Do not run steps concurrently on the same GPUs/port. Prebuild before timing. A fresh output path is
required because underlying result writers append.

To analyze a new complete campaign, use a separate copy of this experiment directory and replace
`data/run1..3` with the new JSONL/traces using the expected filenames. Add `COMPLETE` only after
successful jobs. The analyzer validates the full default campaign, not arbitrary subsets. Keep the
committed evidence unchanged; new runs belong in ignored `runs/` directories.

## Appendix B. Evidence and provenance

Paths below are relative to `experiments/rdma_extensions/`.

| Path | Contents |
|---|---|
| `data/run1/multinic_final.jsonl` | 72 successful multi-NIC measurements |
| `data/run1/mixed.jsonl` | 4 correctness + 36 timed initial-scheduler records |
| `data/run2/mixed_reserved.jsonl` | 5 correctness + 30 timed slot-protection records |
| `data/run3/mixed_priority.jsonl` | 4 correctness + 24 timed final-policy records |
| `data/run*/*.requests.jsonl.gz` | All 103 original per-request traces |
| `data/run1/topology.log` | Both initial-job nodes' captured topology |
| `data-manifest.json` | SHA-256, byte size and path for every evidence file |
| `measured-source-manifest.json` | Hashes of unchanged executed scripts and all compiled native sources |
| `MEASUREMENTS.md` | Generated complete tables, including negative results |

Aggregates retain policy names, seeds, bytes, CPU/wall time, counts, checks, P99 and completion rate.
Later phases add admission delay, peak long occupancy and compute queue delay. Per-request traces
retain IDs, lengths, scheduled arrivals and completion data. The first failed graph-capture attempt
is not part of these successful datasets; its diagnostic logs remain in the original study workspace.
