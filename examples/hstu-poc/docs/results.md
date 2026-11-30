# Remote KV cache for HSTU inference over RDMA: results

Study report, 30 November 2026. Plan and design: `docs/hstu-kv-rdma-study.md` in the study folder (Appendix C).
Code: `examples/hstu-poc` in recsys-examples, branch `hstu-kv-rdma-poc`. Data, scripts and reproduction: Appendix C.
How an RDMA read works and which step each mechanism does: [rdma-101.md](rdma-101.md).

## Summary

The study asked whether an HSTU ranking request should fetch its user's cached history K/V from a remote host-memory
store over RDMA (one 400 Gb/s NIC per H100) or recompute them, and how fast the RDMA path can be made, for one
request at a time (plain-run latency) and for a server under load (throughput). S, M and L are the model
configurations of §2.2 (3 layers of width 512, 8 of width 1024 and 8 of width 2048; M is the main one), and B is the
number of users in one request (§2.5).

- **Fastest RDMA implementation: per-tile waits.** The history is posted in chunks of 128 rows (more on large batched
  requests) from its end and the attention waits per K tile, so each layer computes while its history is still
  arriving. With a CPU core per GPU, CPU verbs posts the reads (a spinning worker, inline posting split around the
  graph launch, a one-read relay of the progress to the GPU); without one, raw GDAKI posts them from the GPU
  (exclusive warp-parallel posting, a publisher warp, and a post kernel launched just before the request's graph).
  Measured over the whole grid on one GPU/NIC pair:
  - CPU verbs per-tile is the fastest or within noise of it at 209 of the 214 points: at 67 of the 72 small-grid
    points, where all 30 implementations ran, and at all 142 others, where basic CPU verbs and the fastest
    implementations of each mechanism ran. Raw GDAKI per-tile is faster at five of the smallest, compute-bound
    requests (S at 0.5–1k and M, L at 0.5k with one user, S at 0.5k with two: by up to 6%), ties at 188 points and
    trails at 21 by at most 2.7% (S), 1.1% (M) and 0.5% (L).
  - GIN-GDAKI pays a flush per chunk step. From four users per request its per-tile waits are never slower than its
    fused wait; with one or two users they are slower on S (up to 2×) and on M with one user up to 16k (by 12–32%),
    and up to 3.2% faster on most other M and L requests.
  - The fastest is up to 10.7% (S), 4.4% (M) and 4.0% (L) faster per request than basic CPU verbs, most for single
    users. Above ~1 ms per request every mechanism transfers at line rate with a wait per layer, and CPU verbs and raw
    GDAKI do with per-tile waits as well.
- **Per-request break-even: ~13–14k history tokens for M and ~9k for L** (S: 10–13k). It is lowest for single users
  (M 12.7k, L 8.4k, S 10.4k) and comes within 0.3k of the throughput break-even from B = 8 (M 14.3k, L 9.5k,
  S 12.7k). The RDMA optimizations lower the single-user break-even by 0.4–5k tokens, to within 0.4k of what a
  zero-overhead RDMA at line rate would give, except for S with 1–2 users.
- **Small requests stay above the ideal bound** (perfect overlap of transfer and compute): the fastest implementation
  is a median 13% above it for requests under 30 MB (e.g. S up to ~4k for one user) and 6.5% at 30–100 MB, against
  0.1–1.4% beyond 100 MB. The bound ignores the compute that must wait for the first chunk or follow the last one.
- **Serving: overlapping requests takes fetch to its NIC limit, not beyond.** The serving break-even is ~16k (M) and
  ~12k (L) at a 100 ms p99 target, and ~15k / ~10k when the target is relaxed up to the highest sustained load. Above
  it, fetch serves 1.6–2.2× the users of recompute at 32k (M); at 1k–8k, 0.6–0.8×. The per-request options measured
  in serving (up to the fused wait; per-tile waits were not built into the serving ring) do not change serving
  capacity: the NIC is the bottleneck.
- **RDMA frees the GPU, and fetch and recompute add up on one GPU.** Batched, a fetched request needs 3.6× (1k) to
  36× (16k) less GPU time than a recomputed one (M); at capacity the fetch server, whose batches hold 1.0–1.14
  requests, keeps the GPU busy 40% of the time at 4k and 21% at 16k (86% at 1k). Next to a recompute job that
  saturates the GPU, a fetch server still serves 90% of its NIC limit within the 100 ms target at a 2–4% cost to that
  job (~1.55× the users, M 4k). Confining the other job to a green context that leaves 8 SMs free restores the fetch
  server's latency at 16k and most of it at 4k.
- **Speed of light** ([sol.md](sol.md)):
  - With every operation at hardware peak and the transfer at the NIC's payload rate, the break-even would be ~33k
    history tokens for M (~35k S, ~28k L): the measured recompute runs 1.7–13× above its SoL, while fetch is within
    0–4% of its SoL above ~2 ms per request (4–7% at four S points of 2–4 ms with 8–32 users), and fetch serving sits
    at the limit of an ideal queue at the NIC ceiling (within the resolution of the load steps).
  - Per-request timelines put the RDMA path's remaining cost on compute-bound small requests (S 0.5–1k and M 0.5k
    with one user) at 17–37 µs with CPU verbs per-tile and 7–17 µs with raw GDAKI per-tile. The rest of the gap to
    SoL is the candidates' compute (M: 8 attention work tiles on 132 SMs with one user, 105 kernels per request),
    which is not RDMA work.
- **What would move the break-even further is outside the rules**: more bandwidth per GPU (a 1.5× faster NIC: ~4–5k
  for M from four users per request, estimate), fewer bytes per user (FP8 K/V), or a hybrid server that uses both the
  NIC and the GPU.

## 1. Goal, rules and expectations

**The request.** HSTU (Hierarchical Sequential Transduction Units, a generative-recommendation architecture) ranks C
candidate items for one user from the user's history of L tokens. Each layer projects every token into U, V, Q and K
and runs causal attention; the output is 8 task scores per candidate (here C = 256 candidates).
Without a cache, every request recomputes the history through all layers: the dense work grows with L, the attention
with L². With a KV cache, the history's K and V for every layer are kept from an earlier request, and a request
computes only its candidates, which attend to the cached history.

**The question.** If the cache lives in a remote store (host memory of another node), is fetching a user's K/V over
RDMA faster than recomputing them, and what is the best RDMA implementation? Two targets: the latency of one request
(plain run) and the throughput of a server under a latency target. Two baselines: recompute (no cache), and the
basic RDMA implementation (CPU verbs, a wait kernel before each layer).
- Fetching costs NIC time: the user's KV bytes ÷ NIC bandwidth (49.4 GB/s per GPU here), plus computing the
  candidates.
- Recomputing costs GPU time: the history's FLOPs ÷ (η × 989 TFLOPS), where η is the achieved fraction of BF16 peak.

**What may be optimized.** Input and output are fixed; the K/V live in host memory of a remote node and are needed in
the local GPU. Only the remote-fetch path is optimized: how transfers are posted, ordered, waited for and scheduled.
Anything that would also speed up recompute (CUDA graphs, batching, serving overlap) is applied to both strategies.
Excluded: other transfer paths (local or remote GPU memory, NVLink, host memory of the same node), fewer bytes (FP8 or
compressed K/V change the output), more than one NIC per GPU, and recomputing part of the history (a hybrid
server).

**Pre-analysis** (study plan §4, for config M of §2.2). Fetching takes 0.68 ms per 1k history tokens. Recomputing takes
0.5–0.8 ms per 1k tokens at η = 30–50% up to ~8k tokens, and more beyond (attention is quadratic). The predicted
break-even was **6.9k tokens at η = 30% to 14.8k at η = 50%**, with fetching ahead by a growing margin above it. For
MB-sized transfers the RDMA mechanism was not expected to change the transfer time; mechanisms were expected to differ
in per-request overhead, CPU cost and behaviour on a busy GPU.

**What was measured**
1. Plain-run latency of recompute, a local hit, basic CPU verbs and the fastest implementations of each RDMA
   mechanism over history length × batch size × model configuration, and of every mechanism with every option on
   small requests (§4).
2. Serving capacity from a 100 ms p99 target up to the highest sustained load, each strategy on its own with
   consecutive requests overlapped (§5.1–5.4), and on a GPU shared with another job (§5.5).
3. CPU cost and node scale of the mechanisms (§6) and writing new K/V back to the store (§7).

## 2. Setup

### 2.1 Platform

Eos: two DGX H100 nodes, each with 8 × H100 80 GB and 8 × ConnectX-7 NDR 400 Gb/s NICs (GPU k uses NIC k); driver
535.129.03 with CUDA 13.3 forward compatibility, NGC PyTorch 26.07, NCCL 2.32.7 built from source, FBGEMM's HSTU
attention (Hopper kernel, BF16). Node A runs inference; node B holds the KV store in host memory (its GPUs are idle).
Unless stated otherwise, one GPU, its NIC and one store process are used. One NIC delivers 49.4 GB/s of RDMA reads.

### 2.2 Model configurations

| Config | Layers | Hidden | Heads × head dim | Parameters (layers) | Dense FLOPs per token | KV bytes per token (all layers) |
|---|---|---|---|---|---|---|
| S | 3 | 512 | 4 × 128 | 4 M | 8 M | 6 KiB |
| M | 8 | 1024 | 4 × 256 | 42 M | 84 M | 32 KiB |
| L | 8 | 2048 | 8 × 256 | 168 M | 336 M | 64 KiB |

M is the main configuration. L is M at twice the width: 4× the dense compute per token but only 2× the KV bytes. S is
a small reference. All runs use 256 candidates per user, BF16 and random weights (timing does not depend on the
weights).

![HSTU model of the POC](figs/hstu-model.png)

*The model as run by the POC (`hstu_poc/model.py`): a request is a jagged batch of B users; pre-processing embeds
every token computed now (recompute: history and candidates; fetch: candidates only); each HSTU layer projects to U,
V, Q, K with one GEMM, writes K and V into the layer's KV buffer (fetch: after the history rows that arrive over
RDMA), runs the SiLU attention (no softmax; causal on the history, each candidate attends to the history and itself),
and projects back with a residual; the head scores the candidates.*

### 2.3 Strategies and RDMA mechanisms

- **Recompute** (the baseline): no cache; the request processes the history and the candidates.
- **Remote fetch**: the history's K/V are read from the store over RDMA (remote direct memory access: the NIC reads
  the other node's registered memory without that node's CPU) into GPU memory, then only the candidates are computed.
  Each read is a work queue entry (WQE) in the send queue of a queue pair (one end of a connection); a write to the
  NIC's doorbell announces new WQEs, and the NIC reports finished reads in a completion queue, where a waiter watches
  for the entry it needs, its ticket ([rdma-101.md](rdma-101.md) §1). GDAKI (GPUDirect Async Kernel-Initiated
  networking) lets GPU threads write the WQEs and ring the doorbell, here through NVIDIA's DOCA GPUNetIO library; GIN
  (GPU-Initiated Networking) is NCCL's device API for the same, with a GDAKI and a CPU-proxy backend. Four
  mechanisms:

| Mechanism | Who posts the RDMA reads | Who sees completion | CPU use | Needs an SM to start a transfer |
|---|---|---|---|---|
| CPU verbs (RDMA baseline) | a CPU worker thread (ibverbs) | the worker polls the completion queue and sets per-layer flags in host memory | one core while transfers run | no |
| raw GDAKI | a GPU kernel (DOCA GPUNetIO) rings the NIC doorbell | a GPU kernel polls the completion queue | none | yes |
| GIN-GDAKI | a GPU kernel (NCCL device API) | a GPU kernel | none | yes |
| GIN-Proxy | a GPU kernel hands requests to NCCL's proxy thread, which posts them | the proxy thread | one core at all times | yes |

- **Local hit** (reference only): the K/V are already in GPU memory. This is the cost of the candidates alone, a lower
  bound, not a competitor.

### 2.4 How a remote fetch proceeds

The fetch is posted all at once and consumed layer by layer. When a request starts, the reads of every layer's
history K/V are posted in layer order, spread over 4 queue pairs, so the NIC streams while the GPU computes. Each
request is one CUDA graph (raw GDAKI per-tile adds a two-node post graph launched just before it). Before layer l's
attention uses its K/V, the request waits for them. The three basic ways to wait (§3 also measures two PDL variants of
the wait kernel) differ in how much of the layer must have landed and in which kernel waits:
- **Wait kernel (basic):** a 1-thread kernel before each layer's attention spins until the whole layer has landed;
  the attention is launched after it.
- **Fused wait:** no separate kernel. The attention kernel is launched at once and its load warp spins until the whole
  layer has landed, so the attention's launch and setup overlap the wait.
- **Per-tile wait:** the history is sent in chunks of 128 rows (more on large batched requests) from its end, the
  order in which the attention reads it; chunk step k of a layer is the k-th chunk from the end of every K and V
  segment of the layer. The attention waits before each key tile only for the steps that tile needs, so a layer's
  attention runs while the layer is still arriving.

![Wait variants over time](figs/fetch-timeline.png)

*Schematic, not to scale: one request of three layers. (a) Long history, the transfer dominates: with a wait per
layer (basic or fused) each attention starts only once its whole layer has landed, so the request ends about one
layer's attention after the last byte; with per-tile waits it ends shortly after it. (b) Short history, the compute
dominates: the data are in GPU memory before the compute needs them; the basic variant still pays a wait kernel and a
launch per layer, which the fused wait removes, and per-tile waits have nothing left to overlap (tracking the chunks
can only cost: CPU verbs per-tile is up to 2.5% slower than its fused wait there).*

Who posts the reads and who tells the GPU what has landed depends on the mechanism. The figure below compares the two
mechanisms that §4.2 finds fastest; their options are listed in §3. GIN-GDAKI works like raw GDAKI through NCCL's device API: a `get` per read, and a flush ticket per layer or
chunk step in place of completion tickets. GIN-Proxy hands each request to NCCL's CPU proxy thread, which posts it
(§2.3).

![Who posts and who reports progress](figs/fetch-who.png)

*CPU verbs: the CPU posts the reads, a CPU worker reports progress, and with the fused or per-tile wait a 1-thread
relay kernel copies it into GPU memory. Raw GDAKI: the GPU posts and the GPU reports progress. With per-tile waits its post kernel runs in its
own graph, launched just before the request's graph, and a publisher warp inside it reports each layer's progress:
a separate polling kernel could be starved of SMs by attention blocks spinning on its progress.*

### 2.5 Batch size and the two measurement modes

- **Plain run** (§4) measures the latency of one forward pass. A request is a batch of B users processed together,
  each with history L and 256 candidates. A grid point fixes B and L and replays that request 10–1000 times, one at
  a time, with nothing else running. Latency is measured on the host from the moment the request is issued (before
  any posting or launch) until the output is seen complete; the result is the mean (mean and median differ by less
  than 0.2% at 95% of the fetch points, and by up to 2.7% for recompute and the local hit). The **cost per user is latency ÷ B**. B stands for how many users a server has
  batched: batching helps recompute (the GPU fills up) but not fetching (the bytes grow with B).
- **Serving** (§5) measures throughput. Requests are single users arriving as an open-loop Poisson stream at a fixed
  rate; the server forms its own batches (B varies from batch to batch) and overlaps consecutive requests. Latency
  runs from arrival to output, queueing included. **Capacity** at a p99 target X is the highest offered load whose
  p99 latency is at most X (≥ 99% of requests within X) with correct data and ≥ 90% of the offered rate achieved.
  Targets: 100 ms (about 10× one M request at 16k), 200 ms, 500 ms and 1 s, plus **sustained**: the highest load the
  server keeps up with (≥ 97% of the offered rate achieved, p99 ≤ 2 s). Beyond it the queue grows without bound and
  every request eventually times out.
- **Batching in serving** is dynamic in both servers. It can matter only for recompute, whose GPU fills up with
  larger batches; fetch serving is bound by the NIC (measured batch sizes and gains: §5.1).

## 3. RDMA optimizations

| Level | Optimization | What it does | Applies to |
|---|---|---|---|
| Mechanism | transport | CPU verbs (baseline), raw GDAKI, GIN-GDAKI, GIN-Proxy | – |
| Posting | spinning worker | the CPU worker busy-polls for new requests instead of sleeping on a condition variable (no wake-up delay; one core always busy) | CPU verbs |
| Posting | inline posting | the request thread posts the reads itself when no request is in flight (no hand-off to the worker) | CPU verbs |
| Posting | zero-copy descriptor | the post kernel reads the request's segment-table index from pinned host memory written by the CPU, instead of a per-request device copy of the table | raw GDAKI, GIN |
| Posting | side-branch posting | the post kernel runs on a parallel branch of the request's graph, so the candidates' compute starts at once; the main branch joins it before the first wait | raw GDAKI, GIN |
| Posting | adaptive contexts | a request uses only as many GIN contexts as a layer has data segments (no flush and wait on empty contexts) | GIN |
| Waiting | wait kernel (basic) | a 1-thread kernel before each layer's attention spins until the layer has landed | all |
| Waiting | PDL | the attention is launched with programmatic dependent launch behind the wait kernel, which triggers it on entry; the attention's launch and prologue overlap the wait | all |
| Waiting | PDL, early release | the first kernel only triggers the dependent launch and exits (its CTA and SM are free at once); the PDL-launched attention takes over the data dependency and spins on the layer's ready word before its first K/V load | all |
| Waiting | fused wait | no per-layer kernel: a 1-thread poller on a side branch publishes per-layer ready words and the attention kernel spins on its layer's word before its first K/V load | all |
| Waiting | per-tile wait | the history is posted in chunks of 128 rows (more on large batched requests) from its end backwards (the attention consumes key blocks last to first); per layer, the number of chunk steps landed is published to a device word, and the attention's load warp waits before each K tile only for the steps that tile needs: a layer's attention runs while the layer is still arriving. CPU verbs: the worker counts completions, a 1-thread relay copies the count to the GPU. Raw GDAKI: a completion ticket per chunk step and queue pair; a publisher warp of the post kernel waits for them in order and publishes the count from the first posted layer on. GIN: a flush ticket per step and context; once everything is posted, the post kernel waits for the tickets in order and publishes the count | all |
| Posting | batched, warp-parallel WQE posting | for per-tile waits on raw GDAKI: per layer and queue pair, the queue pair's warp reserves the slots of all the layer's chunk reads at once, writes the WQEs in parallel (one per lane), marks them ready and rings one doorbell, instead of one DOCA `get` (slot reservation, ready mark, doorbell) per chunk | raw GDAKI |
| Posting | exclusive queue pairs, publisher warp | each queue pair belongs to one warp for the whole request, so DOCA's posting calls run in EXCLUSIVE mode (plain stores instead of a lock, CAS and atomics; no slot availability check), and a separate warp publishes each layer's progress as soon as that layer is posted, not after the whole request | raw GDAKI |
| Posting | split posting | only layer 0 is posted before the graph launch, so the launch does not wait until every layer is posted; the request thread posts the other layers right after the launch, while the worker already polls | CPU verbs |
| Waiting | one-read relay | the worker marks a complete layer in its progress word, so the relay kernel reads one word per poll instead of a flag and a word | CPU verbs |
| Posting | post graph before the request graph | the post kernel runs in its own two-node graph (bump a request counter, post), launched from C++ on its own stream right before the request's graph, so the first reads leave before the request graph starts; it publishes sequence-tagged progress words that the request graph never resets | raw GDAKI |
| Serving | overlapped requests | a request's transfer is posted on arrival into a ring of per-request KV slots; batches are formed from landed requests; one graph per batch size, re-pointed per batch; two batches queued on the GPU | all |
| Serving | fused wait, spinning worker | as above, inside every batch graph | all |

Every option and wait variant was checked with a slow producer (posting delayed by 2 ms, KV rows zeroed before each
request; `bench/p4_check.py`, Appendix C): outputs are bit-identical to the wait kernel without delay on every
mechanism (the final implementations and each of their options at M with two users at 4k, S with one user at 1k and
L with one user at 0.5k), and a variant without any wait produces different outputs. Every grid point and every 8th served batch compares fetched rows with the store's data
pattern: 0 mismatches.

Not part of the final implementations:
- **Stream memory-operation waits** (`cuStreamWaitValue32` instead of a wait kernel): still launches the attention only
  after the wait; the fused wait already removes the per-layer kernels and has the attention resident.
- **RDMA writes pushed by the store's CPU**: the same bytes over the same link; reads already reach line rate.
- **Queue-pair and chunk tuning**: from ~1 ms per request every mechanism already runs at line rate with a wait per
  layer, and CPU verbs and raw GDAKI with per-tile waits as well; below that, the cost is posting and waiting, which
  the optimizations above address.
- **Aggregating GIN's chunk reads** (`ncclGinOptFlagsAggregateRequests`, so that only each step's flush submits): a
  flush does not submit aggregated reads, so a request posted this way never completes, and with one user each step
  has a single read per context to aggregate anyway. NCCL's GIN API has no completion counter for reads, so per-step progress on GIN
  costs a flush per step.

## 4. Plain-run latency

The plain-run grid comes from one campaign on one GPU/NIC pair (Appendix C): recompute, the local hit, basic CPU
verbs, the fused-wait implementation of every mechanism and the per-tile implementations of CPU verbs, raw GDAKI and
GIN-GDAKI over the whole grid (S, M and L; history 0.5k–32k; B = 1–32: 216 points, 214 for fetch, since L with 32
users at 24k and 32k does not fit in memory), and all 30 implementations on the small grid (history 0.5k–4k,
B = 1–8: 72 points). Basic CPU verbs, run twice on the small grid, differs from itself by a median 0.05% and by 0.35%
at the 95th percentile: "within noise" and "tie" below mean a difference within 0.35%. §4.2 also uses three other
measurements, each named where it is used: the posting variants of raw GDAKI per-tile (separate campaigns on the same
pair), the single options of the two per-tile implementations (the timeline session of [sol.md](sol.md) §7) and the
eager-launch comparison (`results/p4b`). The first two count differences within 0.95% as ties, the threshold of
their comparison tools.

### 4.1 Recompute vs remote fetch

![Cost per user](figs/cost-per-user.png)

*Per-user cost (request latency ÷ B) of single-user requests (solid) and of batches of 16 (dashed). Remote fetch
uses the fastest implementation at each point (§4.2). Local hit (grey, batches of 16, per user) is the candidates'
compute alone, for reference.*

- **Fetch cost is set by the NIC and does not fall with batching**: 0.68 ms per 1k history tokens for M and 1.36 ms
  for L, at any B.
- **Recompute gets cheaper per user with batching** as the GPU fills up: M at 1k costs 0.78 ms for one user but
  0.44 ms per user in a batch of 16. Its efficiency rises with history length (attention's share) from 18% of BF16
  peak (M, 1k, B = 1) to 51–58% at 16k–32k.
- **The two cross where attention dominates recompute**:

![Break-even](figs/breakeven.png)

*Recompute latency ÷ fetch latency per (L, B), fetch by its fastest implementation: red, recompute is faster; blue,
fetch is faster. Dots: latency break-even per batch size. Dashed line: throughput break-even, where fetch's ceiling
(NIC rate ÷ KV bytes per user) equals recompute's ceiling (its best batch size).*

| Config | Latency break-even (B = 1 … 32) | Throughput break-even |
|---|---|---|
| S | 10.4k – 12.7k | 12.7k |
| M | 12.7k – 14.3k | 14.3k |
| L | 8.4k – 9.5k | 9.5k |

- **The break-even rises with B and comes within 0.3k of the throughput break-even from B = 8.** Single users break
  even earliest because per-tile waits (§4.2) hide most of their compute behind the transfer, while batched recompute
  is more efficient per user.
- **Most of the shortest single-user requests favour fetch as well.** Up to ~2k history for S, ~1k for M and 0.5k
  for L they are bound by the candidates' compute: the transfer largely hides under it, while recompute adds the
  history's compute. Recompute takes 1.01–1.11× the fetch latency for S at 1–2k and M at 0.5–1k, and 1.21× for L at
  0.5k (S at 0.5k: 0.97×, recompute is faster); the latency break-even is the crossing above these.
- **M lands near the upper end of the pre-analysis** (14.8k predicted at η = 50%; measured η is 46–52% at 12k–16k).
- **L breaks even ~4–5k tokens earlier than M**: its dense compute per token is 4× M's, its KV bytes only 2×.
  Recompute does not become 4× slower because L's larger GEMMs run more efficiently (η = 35% vs 18% at 1k, B = 1).
- **Above the break-even, fetch's lead grows with the history length**: at 32k and B = 1, fetch is 1.7× faster for M (21.8 vs
  36.6 ms) and 1.85× for L (43.4 vs 80.3 ms).
- **The break-even is very sensitive to bandwidth per GPU.** Below it, fetch and recompute cost about the same per
  token (M: 0.68 vs 0.4–0.8 ms per 1k tokens). Scaling only the transfer part of the measurements, a NIC 1.5× faster
  (~600 Gb/s) would move the break-even to ~4–5k for M (B ≥ 4) and to 0.5k or below for L; 2× (800 Gb/s) to 0.5k or
  below for all three (estimate).

### 4.2 The fastest RDMA implementation

**How to read the percentages.** Figures and tables in this section give the latency of an implementation relative to
a reference (basic CPU verbs unless stated): **negative = lower latency (faster)**, positive = slower. The text says
"faster" or "slower" instead of a sign.

![Fastest implementation](figs/best-impl.png)

*Per grid point, the fastest implementation (left) and the fastest that needs no CPU core (right: raw GDAKI or
GIN-GDAKI), with its latency relative to basic CPU verbs (negative = faster); '≈ basic' = within noise. Candidates at
every point: basic CPU verbs, and the fused-wait and per-tile implementations of every mechanism with every option
(GIN-Proxy: the fused wait).*

![Optimizations](figs/opt-ablation.png)

*All 30 implementations on the smallest requests (0.5k history, one user), where the options matter most: latency
relative to basic CPU verbs (negative = faster). "All options" = every posting option of the mechanism (§3); the
per-tile rows marked "without" leave out the named options of the mechanism's per-tile implementation.*

- **Per-tile waits are the fastest wait on CPU verbs and raw GDAKI.** CPU verbs per-tile is the fastest or within
  noise of the fastest at 67 of the 72 small-grid points and at all 142 points beyond (history ≥ 6k or B ≥ 16). It
  is faster than basic CPU verbs by up to 10.7% for S, 4.2% for M and 3.3% for L on single-user requests, less with
  larger batches (B = 8: up to 2.8% for S, 0.8% for M, 0.5% for L; B ≥ 16: up to 1.4%). Unlike the other options,
  per-tile waits keep their gain at long histories: against the fused wait they cut 8.6–9.3% (raw GDAKI per-tile:
  8.4–9.5%) from single-user S requests of 4k–32k, 3.0–3.2% for M and 1.6% for L. Only on the smallest compute-bound
  requests is the fused wait slightly faster on CPU verbs (S 0.5–1k and M 0.5k with one user: by up to 2.5%); with
  8–32 users the two mostly tie (71 points).
- **Raw GDAKI per-tile is the fastest on five of the smallest requests and ties CPU verbs per-tile almost everywhere
  else.**
  It is faster than CPU verbs per-tile at S 0.5k and 1k with one user (4.7%, 6.0%), S 0.5k with two (5.5%), and M and
  L 0.5k with one (3.5%, 0.8%): these requests are bound by the candidates' compute, and raw GDAKI delays it less.
  Its first attention starts 9–12 µs earlier (nothing is posted on the CPU before the graph launch, and the request
  graph is smaller), and its publisher slows the compute between attentions less (S 0.5–1k and M 0.5k: by up to
  0.9 µs per layer instead of 1.8 µs; L 0.5k: 1.4 instead of 3.4 µs; [sol.md](sol.md) §6.2). It ties at 188 of the
  214 points and trails at 21, by up to 2.7% for S (one user, 1.5–4k), 1.1% for M and 0.5% for L.
- **GIN-GDAKI per-tile ties CPU verbs per-tile from four users per request** (125 of 142 points; the other 17, all
  at 0.5–4k, are slower: by up to 5.8% on S and 1.2% on M and L). With one or two users each chunk step has a single read per context, and GIN, whose API has no
  completion counter for reads, pays a flush per step and context: an S request of one user at 4k takes 2.4× its
  line-rate transfer time. Against its own fused wait, GIN-GDAKI per-tile is never slower from four users (faster at
  80 of 142 points, by up to 2.7%); with one or two users it is slower on S (by up to 2×), on M with one user up to
  16k (by 12–32%) and at 0.5k on M with two users and L with one (by 6% and 13%), and 0.8–3.2% faster at the other
  36 of these 72 points (M and L). GIN-Proxy per-tile is slower still (a median 16.6% behind CPU verbs per-tile
  on the small grid): its proxy thread handles every read and every flush.

| One GPU/NIC pair; first vs second | Points | Median | Range | First faster / tie / slower |
|---|---|---|---|---|
| raw GDAKI per-tile vs CPU verbs per-tile | 214 | 0.0% | −6.0% (S, 1 user, 1k) … +2.7% (S, 1 user, 2k) | 5 / 188 / 21 |
| GIN-GDAKI per-tile vs CPU verbs per-tile | 214 | +0.1% | 0.0% … +126% (S, 1 user, 32k) | 0 / 148 / 66 |
| GIN-Proxy per-tile vs CPU verbs per-tile (small grid) | 72 | +16.6% | +0.1% … +212% (S, 1 user, 4k) | 0 / 6 / 66 |
| CPU verbs per-tile vs its fused wait | 214 | −0.7% | −9.3% (S, 1 user, 24k) … +2.5% (S, 1 user, 1k) | 140 / 71 / 3 |
| raw GDAKI per-tile vs its fused wait | 214 | −0.8% | −9.5% (S, 1 user, 32k) … 0.0% | 154 / 60 / 0 |
| GIN-GDAKI per-tile vs its fused wait | 214 | −0.4% | −3.2% (M, 1 user, 24k) … +104% (S, 1 user, 32k) | 116 / 62 / 36 |
| CPU verbs per-tile vs basic CPU verbs | 214 | −0.9% | −10.7% (S, 1 user, 2k) … −0.1% | 164 / 50 / 0 |
| raw GDAKI per-tile vs basic CPU verbs | 214 | −0.9% | −9.4% (S, 1 user, 24k) … −0.1% | 169 / 45 / 0 |

*Latency of the first implementation relative to the second (negative = first faster); tie = within noise (0.35%).
Small grid: history 0.5k–4k, B = 1–8.*

- **The options of the two per-tile implementations each remove a few microseconds per request**, at its start or,
  for the one-read relay, at each progress hop, so each pays only on the smallest requests and is never slower (small
  grid, 72 points):

| Option (§3) | Faster / tie / slower | Largest gain |
|---|---|---|
| CPU verbs: split posting and one-read relay | 5 / 67 / 0 | 2.8% (S, 1 user, 0.5k) |
| raw GDAKI: exclusive queue pairs and publisher warp | 14 / 58 / 0 | 1.7% (M, 1 user, 0.5k) |
| raw GDAKI: post graph before the request graph | 12 / 60 / 0 | 2.3% (L, 1 user, 0.5k) |
| raw GDAKI: both | 27 / 45 / 0 | 3.3% (M, 1 user, 0.5k) |

  Per-request timelines show what each option removes ([sol.md](sol.md) §7). Split posting lets the request graph
  launch 3–19 µs earlier with one user up to 4k (up to 107 µs at 16k). The one-read relay shortens the hop from the
  worker's last completion to the device progress word from 4–8 µs to 2–4 µs; alone it changes latency by −0.1 …
  +0.7%, within that session's noise. Exclusive queue pairs cut posting a layer on the GPU from 6.7–8.5 µs to
  2.7–2.9 µs with one user up to 4k (from 8–17 µs to 2.6–6.5 µs with eight users or at 16k), and the publisher warp
  publishes the first step of a single-user M request at 49 µs instead of 82 µs. The post graph rings the first doorbell 6–8 µs
  earlier.
- **Measured without gain**: reloading the progress at every tile instead of keeping the last observed value in a
  register (as both per-tile implementations do) changes CPU verbs per-tile by at most 0.7%; letting the attention
  read the worker's host progress word over PCIe instead of a relay (direct progress) is slower, by up to 10.6% (L,
  one user, 0.5k) and 9.1% (S, 8 users, 0.5k): its system-scope acquire loads make each attention up to 13 µs longer
  even when it never waits ([sol.md](sol.md) §7).
- **Posting is on raw GDAKI's critical path**: the NIC starts on a layer only once its reads are written and the
  doorbell rung. One slot reservation, ready mark and doorbell per layer and queue pair, instead of one DOCA `get` per
  chunk, saves up to 17% (S, one user, 1.5k), 6–12% on S with one user at 6k–32k and 7–8% on M with one user at
  0.5–1k, is neutral on M and L beyond that and costs 1.0–1.8% on S with 2–32 users. Writing each batch with the
  queue pair's 32 lanes instead of one thread saves up to 1% more (S, one user, 4k; within noise elsewhere). Other
  posting variants of raw GDAKI per-tile, measured in separate campaigns on the same pair (S, M, L with 1 and 8 users,
  0.5k–4k; Appendix C): a doorbell every 4 reads instead of one per layer was up to 2.5% faster in a variant with a
  slower posting loop (S, 8 users) and was not measured with warp-parallel posting; a publisher that tests the step
  tickets without blocking and fences once per pass gains nothing (within ±1%); placing the chunks round-robin over
  the queue pairs, as CPU verbs does, changes latency by at most 1.1% (no gain).
- **The options matter most for the mechanisms that are slow without them.** On single-user requests at 0.5k, basic
  GIN-Proxy is 17–26% slower than basic CPU verbs and basic GIN-GDAKI 6–18%. With every option and the fused wait,
  GIN-Proxy is within 1.4% of basic CPU verbs and GIN-GDAKI up to 3.6% faster. For GIN-GDAKI the gain comes from
  adaptive contexts (M, L), the zero-copy descriptor and side-branch posting (S, M) and removing the per-layer wait
  kernel; for GIN-Proxy mostly from removing the wait kernel; for raw GDAKI (+4.7% → −1.0% on M with the wait
  kernel), from side-branch posting.
- **Wait variants**, every other option on, change vs the wait kernel:

| Mechanism | PDL | PDL, early release | Fused wait | Per-tile wait |
|---|---|---|---|---|
| CPU verbs | −0.2 … +1.2% | −1.0 … +2.4% | −3.4 … 0.0% | −9.2 … −0.2% (median −1.4%) |
| raw GDAKI | 0.0 … +1.4% | −0.3 … +3.4% | −2.5 … +0.3% | −8.3 … −0.3% (median −1.6%) |
| GIN-GDAKI | −0.5 … +1.8% | −4.2 … +0.6% | −6.5 … +0.9% | −2.6 … +88% (median −0.4%) |
| GIN-Proxy | −0.4 … +1.7% | −15.3 … +0.4% | −16.8 … +0.4% | −3.0 … +174% (median +12.8%) |

  *Small grid (history ≤ 4k, B ≤ 8), S/M/L; the per-tile column is each mechanism's per-tile implementation. The
  medians of PDL, early release and the fused wait are within ±0.1%: their gains are on requests under ~1 ms.*

  - **PDL gains nothing**: it overlaps the attention's launch with a wait kernel that does no work, and costs up to
    1.2–1.8%, depending on the mechanism, on the smallest single- or two-user requests.
  - **Early release helps mainly where the wait itself is slow** (GIN; CPU verbs gains at most 1.0%): the trigger
    kernel exits at once and the attention takes over the wait. Where the wait kernel is cheap (raw GDAKI) the extra kernel can cost up to 3.4%.
  - **The fused wait removes the per-layer kernels**, which pays on requests under ~1 ms.
  - **Per-tile waits change what can overlap**: a layer's attention runs while the layer is still arriving, so only
    the compute after the last tile remains exposed. This pays wherever a layer's compute is not negligible against
    its transfer, at every history length, as long as tracking the chunks costs little (not on GIN with few users).
- **CUDA graphs are essential for small requests**: launching every kernel from the CPU adds up to 0.4 ms per request
  (+162% for raw GDAKI at S, 1k, one user; a separate campaign with the wait kernel, `results/p4b`: S and M, history
  1k–16k, B = 1–8).

### 4.3 How close to the bound

![Distance to the bound](figs/rdma-vs-bound.png)

*Plain-run latency of basic CPU verbs and of the fastest implementation per point (§4.2's candidates), relative to the
ideal bound: the larger of the measured local-hit latency (the measured compute alone, all data already local) and the
request's bytes at the measured line rate (49.5 GB/s, the median of this campaign's transfers of at least 4 GB), i.e.
perfect overlap of the measured compute with the transfer. It is an empirical bound, not a hardware one: the hardware limit
is the speed of light of [sol.md](sol.md), which also bounds the compute at hardware peak.*

- **With a wait per layer, nothing is left.** A layer's compute cannot start before all of the layer has landed, so a
  request takes about max(transfer + one layer's compute, one layer's transfer + all compute), with one layer's
  compute estimated as the local-hit latency ÷ layers. The fastest per-layer implementation (the fused wait) is at
  most 1.4% above this estimate at every grid point and a median 0.3% below it (up to 10% below on S at 0.5–1.5k with
  one or two users: an estimate, not a strict bound).
- **Per-tile waits go below it, toward the ideal bound, and the gap shrinks as requests grow.** The fastest
  implementation is a median 0.1% above the ideal bound from 1 GB per request (at most 2.0%), 1.4% at 0.1–1 GB (at most
  7.9%), 6.5% at 30–100 MB (at most 10.7%) and 13% under 30 MB (at most 27%, S at 0.5k with B = 4). What remains is
  compute that no transfer can overlap: the candidates' projections before the first tile lands, the last layer's
  output and the head after the last one. It weighs most on S (3 layers, so each layer's share is large) and on
  requests whose transfer and compute take about equally long (M at 1k with one user and at 0.5k with two: 10.3%
  and 10.7%).
- **Against a full speed-of-light model** ([sol.md](sol.md)), which also bounds the compute at hardware peak, the
  fastest implementation is within 0–4% of its SoL above ~2 ms per request, except four S points of 2–4 ms with
  8–32 users (4–7%). With one user up to 4k, the last byte of CPU verbs per-tile lands 5–24 µs after the SoL transfer
  end (raw GDAKI per-tile: 21–36 µs), and on transfer-bound requests 46–64 µs of compute follow it against 2–6 µs at SoL. What
  remains on small requests is the candidates' compute: the local hit runs 5–22× its SoL with one user. That is not
  RDMA work.
- **The break-even is close to that of an ideal RDMA.** With fetch at exactly the ideal bound (a zero-overhead RDMA at
  line rate), the break-even would be 12.3k for M and 8.2k for L at B = 1 (measured 12.7k and 8.4k), within 0.1k of
  the measured one from two users up for M and L, and within 0.3k from four users up for S. The exception is S with
  1–2 users (7.2k and 11.4k ideal vs 10.4k and 12.0k measured), whose 3-layer, sub-millisecond requests are dominated
  by compute that cannot overlap the transfer. For the break-even, the remaining limit is NIC bandwidth against GPU
  compute.

## 5. Serving throughput

### 5.1 Servers and ceilings

**How each server overlaps requests** (details in Appendix A):
- *Fetch*: a request's transfer is posted as soon as the request arrives, into a ring of per-request KV slots in GPU
  memory, so the NIC streams requests back to back while the GPU computes earlier ones. The GPU runs batches of the
  requests whose data have landed; when it is idle, the oldest request starts at once and its per-layer waits overlap
  its own transfer. Measured with basic CPU verbs (§5.2) and with the fused wait (raw GDAKI, and CPU
  verbs with the spinning worker; §5.3–5.4); per-tile waits were not built into the serving ring (§5.4).
- *Recompute*: dynamic batching (the largest power-of-two batch whose compute fits in a cap: 50 ms for the 100 ms
  target, 500 ms for the relaxed ones) or one request at a time, whichever serves more.
- Both keep up to two batches queued on the GPU, so the GPU does not wait for the CPU between batches.
- *Batching* matters for recompute only: at M, 1k its best batch size doubles the compute ceiling (1,299 → 2,527
  users/s) and requests are served in batches of 26 on average at capacity; by 4k the gain is 1.3×, and from ~12k one
  request at a time serves as much or more within 100 ms. Fetch serving is NIC-bound: a single request's compute is
  shorter than its transfer, batches average 1.0–1.14 requests at capacity, and batching changes fetch capacity by at
  most ~1% (M, 1k).

**What overlap can and cannot do.** No schedule serves more than a strategy's ceiling: for fetch, NIC bandwidth ÷ KV
bytes per user (at 49.4 GB/s, M: 1,472 users/s at 1k, 92 at 16k; at the link's 49.68 GB/s payload limit, sol.md §4:
1,481 and 93); for recompute, its compute rate at the best batch size (M: 2,415 users/s at
1k and 87 at 16k in the plain run; the servers' start-up replays, which set the ceilings drawn in §5.2–5.3, give 2,527
and 94). Overlap only brings a server close to its ceiling, so the throughput break-even, where the
two ceilings cross (§4.1), is the best any schedule can reach.

### 5.2 Capacity within a 100 ms p99 target

![Capacity](figs/capacity.png)

*Users/s per GPU within p99 ≤ 100 ms per history length (fetch: basic CPU verbs); dashed lines: the ceilings. Raw
GDAKI and GIN-GDAKI served exactly the capacity of CPU verbs at every point where they were measured (Appendix C).*

- **Fetch runs at its NIC ceiling up to medium histories**: 96–100% of it at 1k–4k for M and 1k–2k for L. The compute
  of earlier requests is hidden behind later transfers.
- **Recompute serves more users up to ~16k for M and ~12k for L.** Capacity of fetch ÷ recompute:

| History | 1k | 2k | 4k | 8k | 12k | 16k | 24k | 32k |
|---|---|---|---|---|---|---|---|---|
| M | 0.58 | 0.60 | 0.66 | 0.78 | 0.93 | 0.99 | 1.49 | 2.19 |
| L | 0.83 | 0.80 | 0.74 | 0.84 | 0.95 | 1.37 | – | – |

- **At long histories the latency target, not the ceiling, limits both servers.** A request then occupies the NIC or
  the GPU for 8–36 ms, and with random arrivals the p99 exceeds 100 ms well below the ceiling. Both servers sit on the
  limit of an ideal first-come-first-served queue with the same time per request (figure below): about 80% of the
  ceiling at 8 ms per request, 50% at 22 ms and 30% at 36 ms. No schedule can do much better without shorter
  requests.
- **Around the break-even the two strategies are within 7% of each other** (M 12k–16k, L 12k): about one load step,
  the resolution of these capacities (6% of the ceiling). The crossings, ~16k for M and ~12k for L, are therefore
  uncertain by a few thousand tokens. Beyond them fetch's shorter requests add to its higher ceiling: at 32k, fetching
  serves 2.2× the users of recompute (M: 22 vs 10 users/s).

![Queueing limit](figs/queueing.png)

*Capacity within p99 ≤ 100 ms as a share of the ceiling, for every (config, strategy, history length), against the
time one request occupies the bottleneck (1 ÷ ceiling). Dashed: the same share for an ideal first-come-first-served
queue with Poisson arrivals and a fixed time per request (M/D/1, simulated). Recompute ceilings come from three
replays at server start, which run up to 10% faster than under sustained load at 12k–32k, so recompute's points sit
slightly low and left. Points slightly above the curve are sampling noise.*

- **Fetch needs far less GPU time per user when its compute is batched**: 0.11–0.49 ms vs 0.40–36 ms for recompute
  (M, 1k–32k, both at their best batch size), i.e. 3.6× less at 1k, 11× at 4k and 36× at 16k (L: 4.1× to 42×). At
  capacity the fetch server computes about one request at a time (batches of 1.0–1.14) and keeps the GPU busy 86% of
  the time at M 1k, 62% at 2k, 40% at 4k and 21% at 16k (L: 61%, 34% and 21% at 1k, 2k and 4k); §5.5 uses that idle
  time.
- **Correctness**: every 8th fetched batch's newest request was compared with the store's data pattern (0
  mismatches), and the ring's re-pointed graphs are bit-identical to a plain forward.

![Latency curves](figs/latency-curves.png)

*p99 latency against offered load at 4k and 16k. Each point is one Poisson sample of 5–45 s (a few hundred to
12,000 requests), so near saturation the p99 of neighbouring points can differ by tens of ms.*

### 5.3 Relaxed latency targets and sustained throughput

There is no fixed latency budget for this workload, so capacity was also measured at relaxed p99 targets and up to the
highest load each server sustains before its queue, and with it every request's latency, grows without bound.

![Serving vs latency target](figs/slo-breakeven.png)

*Capacity of remote fetch ÷ capacity of recompute per history length, for each latency target. 100 ms: the campaign
of §5.2 (fetch with basic CPU verbs). Relaxed targets: a second campaign that sweeps every load up to saturation
(fetch with raw GDAKI and the fused wait; recompute may batch up to 500 ms of compute or run one request at a time,
the better of the two), with identical load steps and durations for both strategies.*

| Target | Break-even, M | Break-even, L | Fetch ÷ recompute at 32k, M |
|---|---|---|---|
| p99 ≤ 100 ms | ~16k | ~12k | 2.2 |
| p99 ≤ 200 ms | ~16k | 12k–16k (within 5%) | 1.6 |
| p99 ≤ 500 ms | ~14k | ~9k | 2.2 |
| p99 ≤ 1 s | ~14k | ~9k | 1.7 |
| sustained | ~15k | ~10k | 1.6 |

- **Relaxing the target lets both servers approach their ceilings.** Sustained, fetch delivers 98–100% of the NIC
  ceiling (97–99% of the payload limit of sol.md) at 1k–32k for M and 1k–24k for L (M, 1k: 1,464 of 1,472
  users/s), and recompute 84–100% of its compute rate. Near saturation the 97% criterion is within the Poisson noise
  of a 5–40 s run, so single points can fall short: at L, 32k the sweep stopped at 87% of the ceiling after two
  steps achieved 95% of the offered load, so its sustained load is not resolved.
- **The break-even then sits where the ceilings cross**: ~15k for M and ~10k for L, the throughput break-even of §4.1
  (14.3k, 9.5k). Between 12k and 16k (M) the two strategies are within ~15% of each other at every target, and for L
  the ratio passes 1 between 8k and 16k at every target, so the crossing moves by a few thousand tokens with the target but never below ~14k (M) and ~9k (L).
- **Below the break-even the target does not matter**: at 1k–8k fetch serves 0.6–0.8× of recompute's users for M and
  0.74–0.97× for L at every target. The strict target only widens fetch's lead above the break-even, where
  recompute's requests are the longer ones.

### 5.4 Optimized vs basic fetch in serving

Basic CPU verbs, CPU verbs with the spinning worker and the fused wait, and raw GDAKI with the fused wait serve the
same capacity at every target where all were measured (M, sustained: 1,456 / 1,457 / 1,464 users/s at 1k, 362 at
4k, 90 at 16k; L: 728 / 731 at 1k, 184 at 4k, 46 at 16k). In serving the NIC is the bottleneck at short histories and
the transfer dominates at long ones; the microseconds the optimizations save per request disappear in the NIC's
queue. The choice of mechanism for serving is therefore one of CPU cost (§6), not speed. Per-tile waits were not
built into the serving ring (each request would need its own progress words). They shorten only the compute exposed
after a request's last chunk lands (about 3% of a single-user M request, §4.2); in the ring that compute overlaps the
next requests' transfers, which keep the NIC busy, so per-tile waits would shorten each request's latency but not
raise the NIC-bound capacity (not measured).

### 5.5 Sharing the GPU

At its capacity the fetch server leaves most of the GPU idle at 4k and 16k (§5.2). This experiment fills that idle
time with another job and measures what each side loses. A co-located recompute job (M, 4k, batches of 8 users,
13.5 ms of compute per batch; back to back 70 batches/s, i.e. 560 users/s alone) runs on its own stream. Next to it, the fetch server (M, 4k or 16k, basic) serves
50%, 75% and 90% of its ceiling. Four conditions: alone; shared; shared with the fetch server on high-priority
streams; and shared with the co-located job confined to a green context of 124 SMs, which leaves 8 SMs to the fetch
server.

![Shared GPU](figs/contention.png)

*p99 latency of the fetch server against its offered load; CPU verbs (blue) and raw GDAKI (green) overlap in every
condition.*

- **The two jobs add up.** At 4k the fetch server still serves 90% of its NIC ceiling (331 users/s) within the 100 ms
  target, while the co-located job keeps 96–98% of its throughput. The GPU and its NIC then serve ~1.55× the users of
  the recompute job alone.
- **The fetch server's latency rises because of compute, not posting.** Sharing raises its p50 at 4k from 3 to 38 ms
  (p99 at 50% load: 11 → 54 ms). At 16k it meets the target at 50% load but no longer at 75% (p99 112 ms). Its
  kernels wait for SMs held by the other job's kernels; the transfers are not affected. CPU verbs, which needs no SM
  to post, behaves exactly like raw GDAKI.
- **Stream priority does not help** (identical results): priority orders thread blocks that wait to launch but does
  not preempt running ones.
- **Partitioning the SMs does.** With the co-located job in a 124-SM green context, the fetch server's latency at 16k
  equals its unshared latency, and at 4k it is close (raw GDAKI: p99 17 / 28 / 56 ms at 50 / 75 / 90% load, vs
  11 / 20 / 47 alone and 54 / 62 / 88 shared). The co-located job runs 3% slower in its partition and keeps 96–99% of that rate while
  sharing.

## 6. RDMA mechanisms: CPU cost, node scale and choice

**CPU cost.** The GDAKI mechanisms use no CPU core (GIN-GDAKI with `NCCL_RMA_DISABLE=1`; otherwise NCCL's host-RMA
progress thread spins a core). Basic CPU verbs keeps its worker busy while transfers are in flight: 0.5–1.0 core per
GPU at serving capacity, in proportion to NIC utilization; with the spinning worker, one core always. GIN-Proxy's
proxy thread keeps a core busy at any load.

**Node scale (8 GPUs at once).** With all eight GPU–NIC pairs fetching from one store node, CPU verbs and raw GDAKI
reach 394 GB/s per node (line rate on every pair). Served by the batch-at-a-time server (whole batches fetched into
two alternating regions, Appendix A), they reached 2,587 / 357 users/s per node at 4k / 16k (M), 7.2× / 7.9× that server's one-GPU capacity. On Eos, GIN-GDAKI
and GIN-Proxy reach only ~230 GB/s per node (962 / 123 users/s). The cause is page placement, not GIN: the driver
puts every `cuMemCreate(HOST_NUMA)` allocation, which NCCL requires for host-memory windows, on NUMA node 0, so the
four NICs of socket 1 read across the inter-socket link. Raw GDAKI with its store forced onto node 0 reproduces the
same ~229 GB/s, and GIN windows in GPU memory reach line rate.

**Choice of mechanism**

| Target | Implementation |
|---|---|
| Lowest latency, a CPU core per GPU available | CPU verbs: spinning worker, inline posting split around the graph launch, per-tile waits with the one-read relay (raw GDAKI per-tile is up to 6% faster on five of the smallest requests: S 0.5–1k and M, L 0.5k with one user, S 0.5k with two) |
| Lowest latency, no CPU core | raw GDAKI: zero-copy descriptor, exclusive warp-parallel posting with a publisher warp, post graph launched before the request graph, per-tile waits; from four users per request GIN-GDAKI per-tile is equivalent except on small S requests |
| Throughput | any mechanism (all NIC-bound and identical); raw GDAKI needs no CPU |
| Integration with NCCL | GIN-GDAKI with adaptive contexts (`NCCL_RMA_DISABLE=1`): the fused wait for S and for M with one user, per-tile waits otherwise (always from four users per request); host-memory windows need correct NUMA placement at node scale |
| – | GIN-Proxy only with the fused wait (otherwise up to 26% slower on small requests, per-tile waits more), and it keeps a core busy |

## 7. Writing new K/V back

A request whose user has a cached prefix of P tokens computes N new history tokens plus the candidates and writes the
new tokens' K/V to the store. Each layer's new rows are written as soon as the layer has produced them (GIN-GDAKI and
GIN-Proxy: GPU-initiated puts on a side stream; CPU verbs: the CPU worker, when the GPU flags the layer). **Durable
time** runs from the request's start until a write-then-read fence on every queue pair has returned. Grid: M,
B = 1/2/4/8 × P = 0–16k × N = 256–8k; every written range was read back and compared (0 mismatched bytes).

![Writes](figs/writes.png)

*How long the writes stay in flight after the output is ready (durable time − latency), GIN-GDAKI writes, M, per
batch size B, new tokens per user N and cached prefix P.*

- **Writes add little latency**: with and without them, latency differs by −5.6% … +4.5% (median +0.45%; +1.0% with
  one or two users, −0.7% with eight). The campaign has one baseline run per cell, so its run-to-run noise is not
  known.
- **They complete after the output, by an amount that grows with the bytes written and shrinks with the prefix**
  (more attention per new token to hide behind): at most 0.1 ms for N = 256 at any B and P; at most 0.7 ms at B = 1;
  at B = 8 and N = 8k, 10.8 ms for a new user and 4.3 ms with a 16k prefix.
- **Large writes run at NIC speed**: 2 GiB are durable after 46 ms (46.5–47.1 GB/s).
- GIN-GDAKI, GIN-Proxy and CPU verbs tie within ~3%. GPU-initiated writes cost 0.04–0.35 ms of CPU per request; CPU verbs and GIN-Proxy
  keep a core busy while writing.
- A design that must make the new K/V durable before returning the output (so that the user's next request can read
  them at once) pays the durable time instead of the latency.

## 8. Conclusions

1. **Plain-run latency.** The fastest RDMA path uses per-tile waits: CPU verbs with the spinning worker, inline
   posting split around the graph launch and the one-read relay; without a CPU core, raw GDAKI with the zero-copy
   descriptor, exclusive warp-parallel posting with a publisher warp, and its post kernel launched just before the
   request's graph, which is also the fastest of all on five of the smallest, compute-bound requests (S 0.5–1k and
   M, L 0.5k with one user; S 0.5k with two).
   The gains over basic CPU verbs are where per-request overhead or the per-layer pipeline matter: single users and
   small batches (up to 10.7% for S, 4.4% for M, 4.0% for L). Against the ideal bound (perfect overlap of transfer and
   compute), the fastest implementation is a median 0.1% above it from 1 GB per request, 1.4% at 0.1–1 GB and 13%
   under 30 MB (§4.3).
2. **Break-even.** Fetching beats recomputing above ~13–14k history tokens for M and ~9k for L (S: 10–13k); single
   users cross earliest. The RDMA optimizations lower the single-user break-even by 0.4–5k tokens, to within 0.4k of
   an ideal RDMA (except S with 1–2 users). The batched break-even, equal to the throughput break-even, is fixed by NIC
   bandwidth against batched recompute.
3. **Serving.** Cross-request overlap is necessary, since it takes fetch to its NIC ceiling, but cannot lower the
   break-even. At a 100 ms p99 target both servers sit at the queueing limit of a first-come-first-served server; with
   relaxed targets they approach their ceilings and the break-even moves to where the ceilings cross (~15k for M,
   ~10k for L). The mechanism and the per-request options measured in serving (up to the fused wait) do not change
   serving capacity.
4. **Below the break-even, the value of RDMA is the GPU time it frees.** Fetch and recompute are limited by different
   resources, and on one GPU their capacities add up (~1.55× the users at M, 4k). The case for RDMA below the
   break-even is therefore a hybrid server that fetches as many users as the NIC carries and recomputes the rest, not
   fetching instead of recomputing.
5. **A GPU shared with other work needs SM isolation to keep the fetch server's latency** (a green context: the
   unshared latency at 16k, close to it at 4k), with CPU verbs and raw GDAKI alike.
6. **Mechanism.** For lowest latency, CPU verbs with every option and per-tile waits if a CPU core per GPU is free;
   otherwise raw GDAKI with every option and per-tile waits (within noise of CPU verbs at 188 of 214 points, at most
   2.7% behind on small S requests and ahead on five of the smallest). For throughput, any mechanism (choose by CPU
   cost). For NCCL integration, GIN-GDAKI with adaptive contexts: the fused wait where GIN's per-step flushes cost
   more than the overlap gains (S, and M with one user), per-tile waits otherwise. GIN-Proxy only with the fused
   wait.
7. **Writing back.** Writing new K/V back adds little latency (median +0.45%); a design that needs the new K/V
   durable before returning the output pays the durable time instead (up to 10.8 ms after the output at B = 8 with
   8k new tokens per user, M; §7).
8. **Within the rules of §1, the break-even and serving capacity are at their limits.** The break-even is within 0.4k
   tokens of an ideal RDMA (except S with 1–2 users) and serving sits at the NIC ceiling or the queueing limit; moving
   either needs more bandwidth per GPU, fewer bytes per user or the hybrid server. Small requests (below ~30 MB) stay
   a median 13% above the ideal bound: compute that cannot overlap the transfer (before the first chunk lands and
   after the last byte; not RDMA work) plus, on compute-bound requests, 7–17 µs (raw GDAKI per-tile) to 17–37 µs
   (CPU verbs per-tile) of RDMA-path overhead ([sol.md](sol.md) §6). Apart from raw GDAKI's later first doorbell, the
   RDMA-side ideas left are each estimated at 1–3 µs per request ([sol.md](sol.md) §8).

## 9. Next steps

- **What is left within the rules of §1** ([sol.md](sol.md) §6–8). Per-request timelines against a speed-of-light
  model show the NIC at 99.8% of its payload rate during long transfers and, with one user up to 4k, the last byte of
  CPU verbs per-tile landing 5–24 µs after the SoL transfer end. The rest of the gap is the compute after the last byte (46–64 µs
  with one user and 61–145 µs with eight, against 2–6 and 5–23 µs at SoL) and, on compute-bound requests, the
  compute itself. That is not RDMA work, and it would also speed up recompute. On compute-bound requests the RDMA
  path adds 7–17 µs (raw GDAKI per-tile) to 17–37 µs (CPU verbs per-tile) to the local hit. Remaining RDMA-side
  candidates (the first targets raw GDAKI's 11–17 µs lag behind CPU verbs per-tile; the others are each estimated at
  1–3 µs per request):
  1. *An earlier first doorbell on raw GDAKI*: it rings 11–14 µs after the request is issued (the post graph's
     launch, then layer 0 posted on the GPU), and its last byte lands 11–17 µs after that of CPU verbs per-tile on
     single-user requests of 1–4k. A kernel that stays resident across requests is not usable here: PyTorch
     synchronizes the whole device when it captures a graph and when its caching allocator frees memory, which never
     completes while such a kernel runs.
  2. *Sequence-tagged progress words for CPU verbs*, as raw GDAKI's are: no per-request reset node in the graph.
  3. *Progress written into GPU memory by the CPU (GDRCopy)*: no relay kernel. Letting the attention read the
     worker's host progress word over PCIe instead is slower (system-scope acquire loads in the load warp: up to
     +13 µs per layer).
  4. *Each chunk step spread over all queue pairs* when a step has fewer chunks than queue pairs (one user).
  5. *Fewer completions*: one per step and queue pair instead of one per read.
  6. *Launching the graph before posting anything* on compute-bound requests (CPU verbs).

  Measured without gain: a non-blocking publisher, round-robin chunk placement on raw GDAKI, reloading the progress at
  every tile instead of caching it, direct progress reads over PCIe (slower); aggregated GIN reads never complete
  (§3).
- **Faster candidates' compute (both strategies)**: an attention that splits the keys across CTAs when there are few
  queries (M: fetch's attention runs 8 work tiles on 132 SMs with one user, ~19× its roofline), fused GEMM prologues and
  epilogues, fewer kernels. By the rules of §1 this is a general optimization to apply to recompute as well, where it
  moves the break-even toward the SoL break-even of ~33k for M.
- **Hybrid server (study-plan phase P7):** one scheduler that sends each request, or each layer, to fetch or recompute by history
  length and load, to turn the additive capacity of §5.5 into a serving result; M and L with more layers.
- **Fewer bytes per user:** FP8 or otherwise compressed K/V (half the bytes acts like a 2× faster NIC on transfer).
- **More bandwidth per GPU:** two NICs per GPU (e.g. borrowing a neighbour's idle NIC) or 800 Gb/s NICs.
- **Paged KV and realistic traffic** (mixed history lengths, cache misses; study-plan phase P8) and a remote GPU-memory store (phase P9).

## Appendix A. Implementation

The POC is `examples/hstu-poc` in recsys-examples (branch `hstu-kv-rdma-poc`); its README lists every file.

- **Model** (`hstu_poc/model.py`): the repository's HSTU layer math with random weights and FBGEMM's Hopper attention
  kernel. `forward_full` recomputes; `forward_cached` takes the history's K/V, computes the candidates and calls a
  per-layer hook before each attention (the wait for fetched data), or hands the attention to the source (the fused,
  early-release and per-tile variants use a copy of FBGEMM's kernel with an in-kernel wait,
  `attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`).
- **Per-tile waits** split every K/V segment into chunks posted from the segment's end backwards, step by step
  (step k = the k-th chunk from the end of every segment), all signaled. Chunk rows: 128, or more when needed to keep a
  request at ≤ 2,048 reads. Per layer, a progress word holds the number of steps landed; in the attention kernel's
  load warp, before each K tile, the elected thread waits until the steps covering that tile's history rows have
  landed (acquire load, then a proxy fence before the TMA load). Who posts and who publishes the steps:
  - *CPU verbs* (`post_reads_tiled`; options `HPOC_SPLIT_POST=1`, `HPOC_RELAY=2`): the request thread posts layer 0's
    chunks before the graph launch and the other layers right after it (graph replays only: an eager forward can block
    the host before a later layer's launch). The worker counts completions per (layer, step) and publishes
    `seq << 32 | steps` in host-mapped memory, marking a complete layer in the same word; a 1-thread relay kernel on a
    side branch of the request graph reads that one word per poll and copies the count into a device word, which the
    graph zeroes at the request's start (wait mode 3).
  - *Raw GDAKI* (`post_gets_tiled`; options `HPOC_RAW_POST=2`, `HPOC_RAW_PRELAUNCH=1`): the post kernel runs in its
    own two-node graph (bump a request counter, post), launched with `cudaGraphLaunch` on its own stream right before
    the request's graph (a `CUDAGraph.replay()` from Python would run on the current stream, behind the request graph
    that waits for it). One warp per queue pair owns that queue pair for the whole request (DOCA's EXCLUSIVE mode:
    plain stores, no slot availability check); chunk (segment j, step k) goes to queue pair (j + k) mod 4. Per layer,
    lane 0 reserves the slots of all the layer's chunk reads, the 32 lanes write the WQEs in parallel (one per lane, in
    step order), and lane 0 marks them ready and rings one doorbell; the WQE index of each step's last read on a queue
    pair is that step's ticket. A publisher warp waits for the tickets in step order from the first posted layer on
    and publishes `seq << 32 | steps` in device memory; the attention compares the tag with the request's sequence
    number (wait mode 5), so nothing is reset between requests.
  - *GIN* (`post_gets_tiled`, one warp per context): the warp's lanes issue a step's chunk reads with one `get` each,
    then lane 0 takes a flush ticket for the step; once everything is posted, the post kernel waits for the tickets in
    step order and publishes the count.
  - A publisher has to be resident before the attention: as a separate kernel launched after the posts, it can be
    starved of SMs by attention CTAs that spin on its progress once the attention fills the GPU (a deadlock at
    B = 32). The code walkthrough, with links: `examples/hstu-poc/docs/per-tile-walkthrough.md`; the RDMA flow and the
    synchronization it needs: `examples/hstu-poc/docs/rdma-101.md`.
  - Graph side branches use streams from PyTorch's high-priority pool: a default-priority side stream can be the
    capturing stream itself after 32 stream allocations, which captures the branch inline (a spinning publisher then
    runs before the compute).
- **Transports** (`csrc/`): CPU verbs (RC queue pairs, a worker thread, per-layer host-mapped flags; optional
  spinning worker and inline posting); raw GDAKI (DOCA GPUNetIO from NCCL's bundled copy, GPU-side queue pairs,
  tickets per layer and queue pair; optional zero-copy descriptor); GIN-GDAKI and GIN-Proxy (NCCL 2.32.7 device API,
  4 read contexts, `NCCL_RMA_DISABLE=1`; optional zero-copy descriptor). The store is plain host memory bound to the
  NIC's NUMA node (CPU verbs, raw GDAKI) or an NCCL host-memory window (GIN). The per-request options and wait variants
  live in `hstu_poc/kvsource.py`.
- **Serving** (`hstu_poc/serving2.py`, driver `bench/p5s.py`):
  - *Remote fetch*: a ring of per-request KV slots in GPU memory. A request's transfer (all layers, each K and V block
    split over the four queue pairs) is posted as soon as the request gets a slot, so the NIC serves requests in
    arrival order while earlier ones compute. A compute batch takes the oldest posted requests whose data have landed
    or will have by the time the GPU starts them (a first-in, first-out model of the NIC); with the GPU idle, the
    oldest request starts at once and its per-layer waits overlap its own transfer. One CUDA graph per batch size
    serves any run of consecutive slots: the attention's K/V tensor is the whole ring, and the batch's
    `cu_seqlens_k`, the candidates' row indices and the request to wait for are rewritten in device memory before
    each replay. A self-test checks that the output is bit-identical to a plain forward. Completion is in order per
    queue pair, so waiting for the batch's newest request covers the older ones. With the fused wait, each batch
    graph has a 1-thread poller on a side branch. Posting per request matters at long histories: the batch-at-a-time
    server used for node scale (§6), which fetches whole batches into two alternating regions, reaches 45–60 users/s
    at M, 16k.
  - *Recompute*: dynamic batching to the largest power-of-two batch whose compute fits the cap, or strictly one
    request at a time; the better policy is reported per history length and target.
  - *Both*: up to two batches queued on the GPU, the next one formed just before the GPU frees up; every graph is
    replayed once before serving; every 8th fetched batch's newest request is compared with the store's data pattern
    on a side stream.
- **Plain-run grid** (`bench/grid.py`, `bench/p2.py`): one CUDA graph per grid point, requests replayed one at a
  time, host-clock and GPU-event timing, fetched rows compared with the store's pattern after each point.

## Appendix B. Platform notes (Eos)

- NCCL's host-RMA progress thread spins a CPU core unless `NCCL_RMA_DISABLE=1`; with it, GIN-GDAKI uses no CPU.
- NCCL 2.32.7 requires GIN windows of identical size on every rank.
- GIN reads need at least 4 contexts (queue pairs) for line rate when several large reads queue per context; one
  context caps RDMA reads at ~42 GB/s.
- `cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA, id = 1)` allocates on node 0 with driver 535.129.03 + CUDA 13.3
  forward compatibility (memory policy and CPU affinity do not change it); `mmap` + `mbind` and `cudaHostAlloc` place
  pages correctly. Probe: `tools/numa_check.cu`.
- No dma-buf on Eos; DOCA falls back to `nvidia_peermem` (the `Failed to create UMEM with DMABUF` lines are harmless).
- Green contexts work, with 8-SM partition granularity on H100. A CUDA graph runs in the context it was captured in:
  to confine a job, capture its graphs on the green context's stream.
- One server's CUDA graphs must stay alive while another server in the same process captures graphs: freeing them
  during a capture (for example from Python's cycle collector) makes a later first launch fault (Xid 31). The
  benchmarks therefore close servers explicitly, replay every graph once before serving and build one server per
  process.
- Processes that share an allocation need distinct rendezvous ports (`HPOC_MASTER_PORT`; enroot's PyTorch hook
  overrides `MASTER_PORT`).
- The kernel log is root-only on compute nodes; GPU core dumps (`tools/gpu_core_wrap3.sh`) are the debugging route.

## Appendix C. Data and reproduction

All paths are in the study folder on Eos (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma`); the analysis
scripts are also in the POC's `tools/`.

| What | Result rows | Campaign script | Figure / table script |
|---|---|---|---|
| Plain-run latency (§4): recompute, local hit and every mechanism × option × wait variant (S, M, L), one GPU/NIC pair | `results/p2f/` (`full_*`: the whole grid for recompute, the local hit, basic CPU verbs, every mechanism's fused-wait implementation and the per-tile implementations of CPU verbs, raw GDAKI and GIN-GDAKI; `small_*`: all 30 implementations at history ≤ 4k, B ≤ 8; `small_verbs.b2.5a`: basic CPU verbs repeated, for the noise level) | `tools/final_grid.sh` (runs `tools/p2t_grid.sh`) | `tools/p2f_prep.py`, then `tools/p2t_report.py`; `tools/p2t_to_p2c.py` + `tools/report_figs.py`, `tools/p2c_breakeven.py` |
| Raw GDAKI per-tile posting variants (§4.2), one GPU/NIC pair each | `results/p2t_tile_ext11/` vs `results/p2t_tile_v1/` (batched posting vs one `get` per chunk), `results/p2t_post/` (warp-parallel vs one thread; doorbell batching, publisher and placement variants) | `tools/p2t_grid.sh` (`P2T_OUT`) | `tools/p2t_ctl.py` (batched vs one `get` per chunk, warp-parallel vs one thread); the doorbell, publisher and placement variants (`results/p2t_post/variants/`) compared file against file (host-clock means per cell) |
| Serving within 100 ms, each strategy alone | `results/p5s/` (`fine_*`: fine load grid at 12k+) | `tools/p5s_runs.sh`, `p5s_runs2.sh`, `p5s_fine.sh` | `tools/p5s_report.py` |
| Serving at relaxed targets and up to saturation | `results/p5x/` | `tools/p5x_runs.sh` | `tools/p5x_report.py` |
| Serving on a shared GPU | `results/p6s/` | `tools/p6s_runs.sh`, `p6s_prio.sh`, `p6s_green4k.sh` | `tools/p6s_report.py` |
| Writes | `results/p3b/` | `tools/p3_grid2.sh` | `tools/p3_report.py` |
| Node scale | `results/p2/eight_*`, `results/p5b/eight_*` | `tools/p5_runs.sh` | `tools/p5_eight.py` |
| Micro-benchmarks (bandwidth, latency) | `logs/p0/` | `tools/p0.sh` | – |
| Per-request timelines and speed of light ([sol.md](sol.md)) | `results/tl7/` (one session: recompute, local hit, both per-tile implementations and each of their options; `*.timeline.rank0.jsonl`), `results/sol_lat/` (RDMA and PCIe latencies, kernel breakdown, SoL tables) | `tools/tl_grid.sh`; `tools/pcie_pingpong.cu`, `ib_read_lat` | `tools/sol.py`, `tools/tl_report.py`, `tools/tl_compare.py`, `tools/sol_figs.py`, `tools/model_diagram.py` |
| Eager launches (§4.2) | `results/p4b/` (`*_5a_eager` vs `*_5a`; GPU-event timing) | `tools/p4_grid2.sh` | `tools/p4_report.py` |
| Slow-producer correctness check (§3) | `logs/p4f_check.log` (every final implementation and per-tile option), `logs/p4c_grid.log` and `logs/p2t_v5_A.log` (wait variants) | `tools/p4f_check.sh`, `tools/p4c_grid.sh` (`bench/p4_check.py`) | – |

`tools/make_figs.sh` regenerates every figure from the rows inside the PyTorch container (matplotlib).
`p2t_report.py`, `p2c_breakeven.py`, `p5s_report.py`, `p5x_report.py`, `p6s_report.py`, `p3_report.py` and
`p5_eight.py` print their tables with `--md`; `tl_report.py`, `tl_compare.py`, `sol.py` and `p2t_ctl.py` print
markdown tables without it. The implementations also measured in other allocations, on other GPU/NIC pairs
(`results/p2t/`: all except `verbs.t2.tile`, `raw.t2.tile` and `raw.pl.tile`, the per-tile implementations with their
final options), agree with `results/p2f/` within a median 0.3% per implementation (at most 4.6% at single small
points), and grids timed with GPU events instead of the host clock (`results/p2c/`, `results/p4b/`, `results/p4c/`)
agree within 1–2%.

**Serving capacity of every mechanism (basic implementations, 100 ms target, coarse load grid; users/s, 1 GPU)**

| Config | Mechanism | 1k | 2k | 4k | 8k | 12k | 16k |
|---|---|---|---|---|---|---|---|
| M | CPU verbs | 1,413 | 736 | 353 | 155 | 103 | 66 |
| M | raw GDAKI | 1,413 | 736 | 353 | 155 | 103 | 66 |
| M | GIN-GDAKI | 1,413 | 736 | 353 | 155 | 103 | 66 |
| L | CPU verbs | 736 | 353 | 155 | 66 | 40 | 18 |
| L | raw GDAKI | 736 | 353 | 155 | 66 | 40 | 18 |
| L | GIN-GDAKI | 736 | 353 | 155 | 66 | 40 | 18 |

The coarse grid (load steps of 3–15% of the ceiling, 5–15 s per point) compares the mechanisms. At 12k and longer
the main text uses a finer grid (6% steps, up to 45 s per point) for CPU verbs and recompute, which gives L 33 / 22
users/s at 12k / 16k instead of 40 / 18.
