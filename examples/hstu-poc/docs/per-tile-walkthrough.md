# Per-tile waits: a code walkthrough

How a request's history K/V travels from the remote store into the attention with per-tile waits, for the two fastest
mechanisms (CPU verbs and raw GDAKI) and, briefly, GIN. File and line links are to this POC (`examples/hstu-poc`).
Results are in [results.md](results.md) (§4.2) and [sol.md](sol.md) (timelines and the effect of each option). How an
RDMA read works in general (post, doorbell, completion) and the syncing a consumer needs: [rdma-101.md](rdma-101.md).

## 1. The idea in one paragraph

Without per-tile waits, layer l's attention starts only once all of layer l's history has landed. With them, the
history of every layer is read in **chunks of `tile_rows` rows (128 by default) from the history's end backwards**,
and the attention kernel, which consumes key blocks last to first, checks before each K tile load whether the chunks
covering that tile have landed. A layer's attention therefore runs while its history is still arriving, and only the
work on the last chunk remains after the last byte. Everything below is about three questions: who posts the chunk
reads, who learns that a step of chunks has landed, and how the attention learns it.

```mermaid
sequenceDiagram
    participant H as Host (request thread)
    participant W as CPU verbs worker
    participant N as NIC (RDMA reads)
    participant R as GPU publisher (relay or post kernel)
    participant A as Attention (producer/load warp)
    H->>N: post layer 0 chunks (CPU verbs) / graph launch: post kernel posts (raw GDAKI)
    H->>H: launch the request's CUDA graph
    H->>N: post layers 1..n-1 (CPU verbs, split posting)
    N-->>W: completion per chunk (CPU verbs)
    W-->>R: prog_host[l] = seq<<32 | steps (host memory)
    N-->>R: completions (raw GDAKI: GPU-side CQ)
    R-->>A: progress word of layer l = steps landed (device memory)
    A->>A: before K tile: wait until the word covers the steps needed
```

Rendered sequence diagrams of one request, at the level of kernels and calls with file:line references:
[CPU verbs](figs/per-tile-verbs.png) (§4) and [raw GDAKI](figs/per-tile-raw.png) (§5).

## 2. The plan: segments, chunks and steps

- [`RemoteKV.setup`](../hstu_poc/kvsource.py#L252) builds, per request variant, the **segment table**: per layer, per
  user, one K and one V segment `[remote offset, local offset, bytes, user]` ([line 279](../hstu_poc/kvsource.py#L279)).
  User u's history of layer l is two contiguous byte ranges, locally rows `[k_off[u], k_off[u] + L_u)` of the layer's
  K and V buffers, remotely the user's slot in the store.
- [`RemoteKV._tile_setup`](../hstu_poc/kvsource.py#L304) picks the chunk size: `tile_rows` = max(128, enough rows that
  the request posts at most `max_tile_wrs = 2048` reads), rounded up to 64; `tile_bytes = tile_rows × H × d × 2`;
  `tile_steps = ceil(max L / tile_rows)`.
- **Step k of layer l** is chunk k of every segment of the layer, counted from the segment's end: bytes
  `[len − (k+1)·tile_bytes, len − k·tile_bytes)`. Step k therefore holds history rows
  `[L − (k+1)·tile_rows, L − k·tile_rows)` of every user, K and V. Progress is published per layer as "steps 0 … s−1
  have landed on every queue pair", one word per layer: `tsteps[l]` for CPU verbs (0x7fffffff once the layer is
  complete), a sequence-tagged `prog[l]` for raw GDAKI (§5).

## 3. The attention side (common to every mechanism)

- [`P4._p4_attn`](../hstu_poc/kvsource.py#L166) launches the copied FBGEMM Hopper kernel
  ([attn_ext.hstu_fwd](../hstu_poc/attn_ext.py)) with `kv_ready = &tsteps[l]` and
  `mode = 3 | tile_rows << 8`; raw GDAKI passes `&prog[l]` and mode 5, which also checks the word's sequence tag (§5).
- In the kernel's producer warp (the load warp of results.md),
  [`tile_wait`](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L509) runs before each key block's K and V
  loads ([call](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L652); with BF16 and head_dim 128 or 256 the kernel is
  compiled without its intra-warpgroup overlap branch,
  [`IntraWGOverlap`](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L211) = false). For a key block starting at row `start`
  of the user's sequence ([mode 3](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L550)):
  - rows at or past `kv_hist_len` are the candidates' own keys, written by this request: no wait;
  - otherwise `need = ceil((L_u − start) / tile_rows)`: the steps that cover rows `[start, L_u)`. Because key blocks
    are consumed last to first, a block needs every step up to the one holding its first row;
  - the elected lane spins on `ld.acquire.gpu` of `tsteps[l]` until it is at least `need`, then issues
    `fence.proxy.async.global` so the TMA (async proxy) loads that follow see the landed bytes. The value it saw is
    kept in a register, so later tiles it already covers skip the load and the fence.
- V tiles are loaded after the K tile of the same block, so the K tile's wait covers them.
- The kernel is launched at once, like the fused wait: launch and prologue overlap the transfer, and CTAs whose query
  rows only see landed tiles never wait.

## 4. CPU verbs

![CPU verbs, one request: request thread, NIC, worker thread, relay kernel and main stream, in step order](figs/per-tile-verbs.png)

*One request with CPU verbs as run (split posting, one-read relay): who runs what, in order, each step with its
file:line; the bottom box is the attention's per-tile wait (§3). Schematic, not to scale.*

**Posting** (request thread, before and right after the graph launch):
- [`VerbsKVSource.pre_replay`](../hstu_poc/kvsource.py#L458) bumps the request's sequence number and calls
  [`_post_now`](../hstu_poc/kvsource.py#L492) →
  [`VerbsKV::post_reads_tiled`](../csrc/verbs_kv.cpp#L712).
- [`plan_tiled`](../csrc/verbs_kv.cpp#L159) computes, for every layer, the number of steps and the number of chunks per
  step (what the worker will count). [`post_tiled_layers`](../csrc/verbs_kv.cpp#L178) builds one RDMA READ per chunk,
  in step order, `wr_id = layer << 32 | step`, every read signaled, chunks spread round-robin over the 4 queue pairs,
  and posts one chained `ibv_post_send` per layer and queue pair.
- **Inline posting** (`--tuned`): when the worker is idle, the request thread posts itself (no hand-off).
- **Split posting** (`HPOC_SPLIT_POST=1`, as run): only layer 0 is posted before the graph launch; the job is handed to
  the worker, which starts polling at once; after `g.replay()` the caller's hook
  [`post_replay`](../hstu_poc/kvsource.py#L485) → [`VerbsKV::post_rest`](../csrc/verbs_kv.cpp#L746) posts layers
  1…n−1 from the request thread ([grid.py](../bench/grid.py#L273)). Only for graph replays: an eager forward can block
  the host before a later layer's launch, so eager runs post everything up front
  ([`eager`](../bench/grid.py#L241)).

**Completion** (the worker thread, spinning on its own core):
- [`poll_tiled`](../csrc/verbs_kv.cpp#L244) polls the CQ (64 completions per call), counts completions per
  (layer, step), and whenever the contiguous prefix of complete steps of a layer grows, stores
  `prog_host[l] = seq << 32 | steps` into pinned, GPU-mapped host memory; a complete layer is stored as 0x7fffffff
  ([line 256](../csrc/verbs_kv.cpp#L256)) and its basic flag `flags[l] = seq` is set as well
  ([line 274](../csrc/verbs_kv.cpp#L274)).

**GPU side of the graph** ([`VerbsKVSource.start`](../hstu_poc/kvsource.py#L499)):
- `seq_inc` ([kernel](../csrc/kvutil.cu#L92)) bumps the device copy of the sequence number;
- `tsteps.zero_()` resets the device progress words;
- on a side branch ([`p4_fork`](../hstu_poc/kvsource.py#L216), stream from
  [`side_stream`](../hstu_poc/kvsource.py#L18)), a 1-thread relay kernel copies the host progress into `tsteps[l]`. As run
  (`HPOC_RELAY=2`), the **one-read relay** [`relay_tiles2_kernel`](../csrc/kvutil.cu#L158) reads only the
  progress word, which marks a complete layer; the default relay
  [`relay_tiles_kernel`](../csrc/kvutil.cu#L131) reads the layer's flag and its progress word (two
  PCIe reads per poll). On each new value: `__threadfence_system()`, then `st.release.gpu` of `tsteps[l]`;
- the main branch runs the forward; each layer's attention spins in `tile_wait` (§3); `end()` joins the side branch.

## 5. Raw GDAKI (DOCA GPUNetIO, no CPU)

**Posting and completion in one kernel**, [`raw_post_tiled2_kernel`](../csrc/raw_gdaki.cu#L360)
(`HPOC_RAW_POST=2`, as run), whose body is
[`raw_tiled_request`](../csrc/raw_gdaki.cu#L256): one CTA with a warp per queue pair and
a publisher warp.
- **Posting.** Per layer, each queue-pair warp counts its chunks (chunk of segment j at step k goes to QP
  `(j + k) mod 4`), lane 0 reserves that many WQE slots, the 32 lanes write the WQEs in step order
  ([line 307](../csrc/raw_gdaki.cu#L307)), and each step's ticket (its last WQE on
  this QP + 1) is recorded with a plain store; lane 0 marks the WQEs ready and rings one doorbell per layer and QP.
  DOCA's **EXCLUSIVE** sharing mode lets each QP be owned by one warp for the whole request, so reserve, mark-ready
  and submit use plain loads and stores instead of the shared mode's lock, CAS and atomics
  ([reserve](../csrc/raw_gdaki.cu#L284), [mark ready](../csrc/raw_gdaki.cu#L320)), and the slot availability check
  is skipped (the previous request's reads were completed and polled first). Posting a layer takes 2.7–2.9 µs, against
  6.7–8.5 µs in the shared mode (one user, up to 4k).
- **Publishing.** The publisher warp starts on layer l as soon as every QP warp has posted it (a per-layer counter in
  shared memory, [increment](../csrc/raw_gdaki.cu#L328), [wait](../csrc/raw_gdaki.cu#L336)), waits for the
  step tickets and publishes ([publish](../csrc/raw_gdaki.cu#L350)). The publisher lives in the post
  kernel, which starts with the request, on purpose: a separate polling kernel launched after the posts can find
  every SM occupied by attention CTAs spinning on its progress (B = 32) and never run.
- **Launch** (`HPOC_RAW_PRELAUNCH=1`, as run). The kernel sits in its own two-node graph (bump a request counter,
  post), captured once ([`capture_post`](../hstu_poc/kvsource.py#L589)) and launched from C++ on its own
  high-priority stream right before the request graph
  ([`post_now`](../hstu_poc/kvsource.py#L573),
  [`graph_launch`](../csrc/bindings.cpp#L287)). It reads the request's segment-table index from
  pinned host memory (zero-copy descriptor), so no per-request copy precedes it, and publishes sequence-tagged 64-bit
  progress words (`raw_publish` with `prog`) that the request graph never resets; the attention waits on them with
  [mode 5](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L510).

![Raw GDAKI, one request: request thread, NIC, the post kernel's QP warps and publisher warp, and the main stream, in step order](figs/per-tile-raw.png)

*One request with raw GDAKI as run: the post kernel in its own graph, launched right before the request graph and
publishing sequence-tagged progress (attention mode 5). Schematic, not to scale.*

The two options it is built from, each measured in [sol.md](sol.md) §7:
- Without `HPOC_RAW_PRELAUNCH`, the same kernel runs on a side branch at the start of the request graph
  ([`_gdaki_start`](../hstu_poc/kvsource.py#L326) → [`RawGdakiSource.post`](../hstu_poc/kvsource.py#L611) →
  [`RawGdaki::post_gets_tiled`](../csrc/raw_gdaki.cu#L521)), publishes `tsteps[l]` (attention mode 3) and is
  joined at the end of the graph.
- Without `HPOC_RAW_POST=2`, [`raw_post_tiled_kernel`](../csrc/raw_gdaki.cu#L142) posts the same chunks in
  DOCA's shared mode, and thread 0 publishes only after **all** layers are posted, waiting for the tickets in
  (layer, step, QP) order ([line 226](../csrc/raw_gdaki.cu#L226)).

## 6. GIN (NCCL device API), briefly

[`gin_post_tiled_kernel`](../csrc/gin_kv.cu#L113): a `gin.get` per chunk (context `(j + k) mod n_ctx`), and after each
step a `flushAsync` per context, whose ticket the same kernel waits for before publishing the step. GIN has no
completion counter for reads, so per-step progress costs a flush per step and context: slow with one or two users per
request (§4.2 of results.md).

## 7. Per-request state and design constraints

- **Per request**, outside the graph: the user-set variant (CPU verbs: which segment table to post; GDAKI: the
  zero-copy index) and the sequence number. Inside the request graph, CPU verbs runs `seq_inc`, `tsteps.zero_()`, the
  side-branch relay, the forward and the join; raw GDAKI runs `seq_inc` and the forward (its post kernel has its own
  graph).
- **Side streams come from the high-priority pool.** PyTorch hands out streams round-robin from a pool of 32 per
  priority, and `torch.cuda.graph` captures on a stream of the default-priority pool, so a side stream from that pool
  can be the capturing stream itself. The side branch would then be captured inline: the spinning publisher would run
  before the forward, which would start only after the last byte. [`side_stream`](../hstu_poc/kvsource.py#L18) therefore takes
  streams from the high-priority pool, and `p4_fork` asserts that the side stream is not the current one.
- **Split posting only for graph replays**: an eager forward can block the host before a later layer is launched;
  with split posting the remaining layers would never be posted.
- **The post graph is launched on its own stream**: `CUDAGraph.replay()` ignores the stream the graph was captured
  on, so replaying the post graph from the main stream would queue it behind the request graph, whose attention waits
  for it: a deadlock. The post graph is therefore launched with `cudaGraphLaunch` on its own stream.
- **No resident (persistent) post kernel under PyTorch**: `torch.cuda.graph` synchronizes the whole device on entry
  and the caching allocator's `cudaFree` does too, so a kernel that never exits would hang the process. The post
  kernel is an ordinary kernel, launched per request.
- **Direct progress** (`HPOC_DIRECT=1`, measured in [sol.md](sol.md) §7, not part of the final implementations): the attention reads the worker's host progress word
  over PCIe (`ld.acquire.sys`, mode 4) and the relay kernel is dropped. The attention becomes up to 13 µs per layer
  slower even when it never waits ([sol.md](sol.md) §7).
- **GDRCopy progress** (per-tile v4: `HPOC_GDR=1`, level t4, or `HPOC_GDR=2`, level t4s; after the report's runs,
  not in its tables): the worker also stores the progress word into a GPU page mapped for the CPU with GDRCopy
  ([`enable_gdr_progress`](../csrc/verbs_kv.cpp#L616),
  [store](../csrc/verbs_kv.cpp#L264)), and the attention polls it in GPU memory (mode 5, or
  mode 4 for t4s). There is no relay kernel, no side branch and no per-request reset. The sequence diagram is
  [per-tile-verbs-v4.png](figs/per-tile-verbs-v4.png).

## 8. Correctness checks

- [`bench/p4_check.py`](../bench/p4_check.py): slow producer (posting delayed by 2 ms; with split posting the second
  part 2 ms later still), KV rows zeroed before each request. Every variant must equal the basic implementation bit
  for bit; a variant with no wait must differ. Every per-tile option (both relays, split posting, both raw GDAKI post
  kernels, the post graph, direct progress, the cached progress check) passes on CPU verbs and raw GDAKI (M, 2 users,
  4k; S, 1 user, 1k; L, 1 user, 0.5k; [`tools/p4f_check.sh`](../tools/p4f_check.sh), log in the study folder's
  `logs/p4f_check.log`).
- Every grid point compares the last request's fetched rows with the store's seeded data pattern (0 mismatches).
