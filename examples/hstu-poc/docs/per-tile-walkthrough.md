# Per-tile waits: a code walkthrough

How a request's history K/V travels from the remote KV storage into the attention with per-tile waits, for the two
fastest mechanisms (CPU verbs and raw GDAKI) and, briefly, GIN. File and line links are to this POC
(`examples/hstu-poc`). Results are in [results.md](results.md) (§4.2) and [sol.md](sol.md) (timelines and the effect
of each option). How an RDMA read works in general (post, doorbell, completion) and the syncing a consumer needs:
[rdma-101.md](rdma-101.md).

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
    participant R as GPU publisher (raw GDAKI post kernel)
    participant A as Attention (producer/load warp)
    H->>N: post layer 0 chunks (CPU verbs) / graph launch: post kernel posts (raw GDAKI)
    H->>H: launch the request's CUDA graph
    H->>N: post layers 1..n-1 (CPU verbs, split posting)
    N-->>W: completion per chunk (CPU verbs)
    W-->>A: progress word of layer l = seq<<32 | steps (GPU memory, stored by the CPU)
    N-->>R: completions (raw GDAKI: GPU-side CQ)
    R-->>A: progress word of layer l = seq<<32 | steps (GPU memory)
    A->>A: before K tile: wait until the word carries this request's seq and covers the steps needed
```

Rendered sequence diagrams of one request, at the level of kernels and calls with file:line references:
[CPU verbs](figs/per-tile-verbs.png) (§4), [raw GDAKI](figs/per-tile-raw.png) (§5) and
[CPU verbs with the relay option](figs/per-tile-verbs-relay.png) (§7).

## 2. The plan: segments, chunks and steps

- [`RemoteKV.setup`](../hstu_poc/kvsource.py#L252) builds, per request variant, the **segment table**: per layer, per
  user, one K and one V segment `[remote offset, local offset, bytes, user]` ([line 279](../hstu_poc/kvsource.py#L279)).
  User u's history of layer l is two contiguous byte ranges, locally rows `[k_off[u], k_off[u] + L_u)` of the layer's
  K and V buffers, remotely the user's slot in the KV storage.
- [`RemoteKV._tile_setup`](../hstu_poc/kvsource.py#L304) picks the chunk size: `tile_rows` = max(128, enough rows that
  the request posts at most `max_tile_wrs = 2048` reads), rounded up to 64; `tile_bytes = tile_rows × H × d × 2`;
  `tile_steps = ceil(max L / tile_rows)`.
- **Step k of layer l** is chunk k of every segment of the layer, counted from the segment's end: bytes
  `[len − (k+1)·tile_bytes, len − k·tile_bytes)`. Step k therefore holds history rows
  `[L − (k+1)·tile_rows, L − k·tile_rows)` of every user, K and V. Progress is published per layer as "steps 0 … s−1
  have landed on every queue pair", in one 64-bit word per layer tagged with the request's sequence number,
  `seq << 32 | s` (s = 0x7fffffff once the layer is complete): the worker's word in GPU memory for CPU verbs (§4),
  `prog[l]` for raw GDAKI (§5). GIN and the relay option of CPU verbs (§7) publish an untagged step count, `tsteps[l]`,
  which the request graph resets.

## 3. The attention side (common to every mechanism)

- [`P4._p4_attn`](../hstu_poc/kvsource.py#L166) launches the copied FBGEMM Hopper kernel
  ([attn_ext.hstu_fwd](../hstu_poc/attn_ext.py)) with `kv_ready` = the address of layer l's progress word, `kv_seq` =
  the request's device sequence counter and `mode = m | tile_rows << 8`. CPU verbs passes the worker's word in GPU
  memory, `progress_gdr_ptr() + 8·l`, and mode 4 ([line 179](../hstu_poc/kvsource.py#L179));
  raw GDAKI passes `&prog[l]` and mode 5 (§5); GIN, and CPU verbs with the relay option (§7), pass `&tsteps[l]` and
  mode 3.
- In the kernel's producer warp (the load warp of results.md),
  [`tile_wait`](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L509) runs before each key block's K and V
  loads ([call](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L652); with BF16 and head_dim 128 or 256 the kernel is
  compiled without its intra-warpgroup overlap branch,
  [`IntraWGOverlap`](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L211) = false). For a key block starting at row `start`
  of the user's sequence ([mode 4](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L530)):
  - rows at or past `kv_hist_len` are the candidates' own keys, written by this request: no wait;
  - otherwise `need = ceil((L_u − start) / tile_rows)`: the steps that cover rows `[start, L_u)`. Because key blocks
    are consumed last to first, a block needs every step up to the one holding its first row;
  - the elected lane spins on a 64-bit `ld.acquire.sys` of the word
    ([line 539](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L539)) and counts the word's
    steps only while the tag in its high half is this request's sequence number (`got = p >> 32 == seq ? steps : 0`,
    `seq` read from `kv_seq` once per kernel), until `got` is at least `need`; then it issues
    `fence.proxy.async.global` so the TMA (async proxy) loads that follow see the landed bytes. The value it saw is
    kept in a register, so the tiles it already covers skip the load and the fence.
- Mode 5 ([line 510](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L510)) is the same wait with a GPU-scope acquire,
  `ld.acquire.gpu`; mode 3 ([line 550](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L550)) spins with `ld.acquire.gpu` on
  an untagged 32-bit step count. CPU verbs uses the system scope: it is the scope at which the PTX memory model makes
  a GPU load synchronize with a CPU thread's store (§7 lists the GPU-scope option).
- V tiles are loaded after the K tile of the same block, so the K tile's wait covers them.
- The kernel is launched at once, like the fused wait: launch and prologue overlap the transfer, and CTAs whose query
  rows only see landed tiles never wait.

## 4. CPU verbs

![CPU verbs, one request: request thread, NIC, worker thread and main stream, in step order](figs/per-tile-verbs.png)

*One request with CPU verbs as run (split posting, the worker's progress word in GPU memory, attention wait mode 4):
who runs what, in order, each step with its file:line, after the once-per-engine mapping of the progress page; the
bottom box is the attention's per-tile wait (§3). Schematic, not to scale.*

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

**Progress words in GPU memory** (`HPOC_GDR=2`, as run; set up once per engine):
- The worker writes its progress words into GPU memory through GDRCopy, a library and kernel driver that maps GPU
  memory into a CPU process through BAR1, the GPU's PCIe memory window. The mapping is write-combined: the CPU gathers
  stores to it in a write-combining buffer and sends them to the GPU as PCIe writes, in no fixed order with other
  stores until a fence such as `sfence` (the x86 store fence) drains the buffer.
- [`VerbsKV::enable_gdr_progress`](../csrc/verbs_kv.cpp#L616) allocates 128 KiB of GPU memory and takes the
  64 KiB page aligned inside it (`gdr_map` needs a 64 KiB-aligned start), sets `CU_POINTER_ATTRIBUTE_SYNC_MEMOPS` on
  the page so that CUDA's memory operations on it synchronize with accesses through BAR1
  ([line 647](../csrc/verbs_kv.cpp#L647)), zeroes it, pins it ([`gdr_pin_buffer`](../csrc/verbs_kv.cpp#L655)) and maps it for the CPU
  ([`gdr_map`](../csrc/verbs_kv.cpp#L657)). Every `VerbsKVSource` with `HPOC_GDR` calls it when it is created
  ([line 444](../hstu_poc/kvsource.py#L444)); the engine's first call does the work and the others return at once
  ([line 617](../csrc/verbs_kv.cpp#L617)). Layer l's word sits at byte 8·l of the page: the worker stores through
  the CPU mapping, the attention reads the device address (`progress_gdr_ptr()`).

**Completion** (the worker thread, spinning on its own core):
- [`poll_tiled`](../csrc/verbs_kv.cpp#L244) polls the CQ (64 completions per call), counts completions per
  (layer, step), and whenever the contiguous prefix of complete steps of a layer grows, forms the layer's progress
  word `w = seq << 32 | steps`, with steps = 0x7fffffff once the layer is complete
  ([line 256](../csrc/verbs_kv.cpp#L256)).
- It stores `w` into the layer's word in GPU memory: a release fence, one aligned 8-byte store through the
  write-combined mapping ([line 264](../csrc/verbs_kv.cpp#L264)) and an `sfence`
  ([line 265](../csrc/verbs_kv.cpp#L265)), which sends the write at once instead of whenever the buffer is
  next drained. The 8-byte store reaches the GPU as one PCIe write, so the sequence number in the high half never
  shows ahead of its steps.
- It also stores `w` into pinned, GPU-mapped host memory, `prog_host[l]`
  ([line 269](../csrc/verbs_kv.cpp#L269)), and sets a complete layer's basic flag
  `flags[l] = seq` ([line 274](../csrc/verbs_kv.cpp#L274)): the per-tile wait as
  run reads neither; the per-layer waits, the relays and the host-word option (§7) do.
- Two orderings make the word safe to act on; both are tested rather than documented guarantees (§8): the NIC's data
  reach GPU memory before the worker's store of the word lands (the worker stores a word only after it has seen the
  completions of the chunks it reports), and the 8-byte store never shows the sequence number of one request with the
  steps of the request before it.

**GPU side of the graph** ([`VerbsKVSource.start`](../hstu_poc/kvsource.py#L499)):
- `seq_inc` ([kernel](../csrc/kvutil.cu#L92)) bumps the device copy of the sequence number, and `start`
  returns ([line 501](../hstu_poc/kvsource.py#L501)): the request graph has no relay kernel, no side
  branch and no join, and it resets no progress word, because the sequence tag tells requests apart (requests
  therefore must not overlap, §7);
- the main stream runs the forward; each layer's attention spins in `tile_wait` (§3) on the worker's word, and
  `end()` has no branch to join.

The options of CPU verbs per-tile, each measured against this implementation, are in §7.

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

## 7. Per-request state, design constraints and the options of CPU verbs

- **Per request**, outside the graph: the user-set variant (CPU verbs: which segment table to post; GDAKI: the
  zero-copy index) and the sequence number. Inside the request graph, CPU verbs and raw GDAKI run only `seq_inc` and
  the forward (raw GDAKI's post kernel has its own graph).
- **Requests do not overlap.** CPU verbs and raw GDAKI publish one sequence-tagged progress word per layer and never
  reset it, and an attention counts a word's steps only while the word carries its request's tag. If request i+1's
  transfer started before request i's attention had finished, it would overwrite the words request i waits on, and
  request i would wait forever. The benchmark therefore starts request i+1 only after request i's output event
  (`--isolated`, [line 265](../bench/grid.py#L265)), and `grid.py` refuses per-tile runs on tagged words
  without it ([line 201](../bench/grid.py#L201)).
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

**The options of CPU verbs per-tile.** Each is measured against the implementation of §4 (level t4s of the
measurements, `verbs.t4s.tile`: `--tuned`, `HPOC_SPLIT_POST=1`, `HPOC_GDR=2`) in [sol.md](sol.md) §7, and each is
checked under a slow producer (§8):
- **The GPU-scope acquire** (level t4: `HPOC_GDR=1`): the attention polls the same word in GPU memory with
  `ld.acquire.gpu`, wait mode 5, the instructions of raw GDAKI's wait ([line 180](../hstu_poc/kvsource.py#L180)). The
  PTX memory model does not specify that a GPU-scope acquire synchronizes with a CPU thread's store, so this option
  rests on the tests of §8. Latency change: a tie at all 24 cells (from 0.9% faster at S, one user, 1k to 0.6% slower
  at L, one user, 0.5k).
- **No split posting** (level g4s: `HPOC_GDR=2` without `HPOC_SPLIT_POST`): every layer is posted before the graph
  launch, which delays the launch by 2–84 µs. Latency change: slower at 2 of the 24 cells (S, one user, 0.5k: 1.6%,
  3.2 µs; M, one user, 0.5k: 1.1%, 6.5 µs) and a tie at the other 22 (within 0.5%).
- **The one-read relay instead of the GPU-memory word** (level t2: `HPOC_SPLIT_POST=1`, `HPOC_RELAY=2`, no `HPOC_GDR`;
  diagram below). The worker writes its progress word only to host memory (`prog_host[l]`), and the request graph
  relays it to the GPU: [`VerbsKVSource.start`](../hstu_poc/kvsource.py#L499) resets the device words with
  `tsteps.zero_()` ([line 504](../hstu_poc/kvsource.py#L504)) every request and forks a side branch
  ([`p4_fork`](../hstu_poc/kvsource.py#L216), stream from [`side_stream`](../hstu_poc/kvsource.py#L18)), on which the 1-thread relay kernel
  [`relay_tiles2_kernel`](../csrc/kvutil.cu#L158) polls the host word over PCIe, one read per poll (the word
  itself marks a complete layer). Whenever the steps under this request's tag grow, the relay issues
  `__threadfence_system()`, then an `st.release.gpu` of `tsteps[l]`, which the attention polls in mode 3 (§3);
  `end()` joins the side branch at the end of the graph. Latency change: CPU verbs per-tile is faster at 4 of the 24
  cells, by 2.2–2.9% (S 0.5k and 1k, M and L 0.5k, one user; up to 22 µs, L, one user, 0.5k), and ties at the other
  20; the last layer's attention ends 7–11 µs (4–9 µs with the word in GPU memory; one user, transfer-bound
  requests) after the last byte.
- **The flag-and-word relay** (levels sp with split posting and t without; `HPOC_RELAY` unset):
  [`relay_tiles_kernel`](../csrc/kvutil.cu#L131) reads the layer's flag and its progress word on every poll (two
  PCIe reads per poll). Latency change: CPU verbs per-tile is faster at 4 of the 24 cells than this relay with split
  posting (level sp: by 2.3–3.3%) and without it (level t: by 2.8–4.0%), at S 0.5k and 1k and M and L 0.5k with one
  user (up to 25 and 30 µs, L, one user, 0.5k), and ties at the other 20.
- **The one-read relay without split posting** (level rl: `HPOC_RELAY=2`). Latency change: CPU verbs per-tile is
  faster at 4 of the 24 cells, by 3.2–4.1% (S 0.5k and 1k, M and L 0.5k, one user; up to 32 µs, L, one user, 0.5k),
  and ties at the other 20.
- **The attention reading the host word** (level t3: `HPOC_SPLIT_POST=1`, `HPOC_DIRECT=1`): no relay kernel and no
  word in GPU memory; the attention polls the worker's host word `prog_host[l]` directly over PCIe, wait mode 4 on the
  host word ([line 181](../hstu_poc/kvsource.py#L181)), so every poll of its load warp is a PCIe read. A layer's
  attention takes up to 14 µs longer than with the word in GPU memory even where it never waits for data (L, one user,
  0.5k: 38 against 24 µs; 3.5–4.6 µs at S 0.5–1k and M 0.5k with one user). Latency change: slower at 14 of the 24
  cells, by up to 14.3% (L, one user, 0.5k: 108 µs) and 9.6% (S, eight users, 0.5k), and a tie at the other 10
  (within 0.4%).
- **Progress reloaded at every tile** (level t4sr: `HPOC_TILE_RELOAD=1`): the tile check loads the word and fences
  before every K tile instead of skipping the tiles its cached value covers (mode bit 0x80,
  [line 504](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L504)). Latency change: a tie at all 24 cells
  (from 0.3% faster at S, eight users, 0.5k to 0.5% slower at S, one user, 0.5k).

![CPU verbs with the relay option, one request: request thread, NIC, worker thread, relay kernel and main stream, in step order](figs/per-tile-verbs-relay.png)

*One request with CPU verbs and the one-read relay (level t2): the relay kernel on a side branch of the request graph
copies the worker's host word into `tsteps[l]`, which the attention polls in mode 3; each step with its file:line.
Schematic, not to scale.*

## 8. Correctness checks

- [`bench/p4_check.py`](../bench/p4_check.py): slow producer (posting delayed by 2 ms; with split posting the second
  part another 2 ms after the first), KV rows zeroed before each request. Every variant must equal the output of the
  per-layer wait kernel without delay bit for bit; a variant with no wait must differ. The check runs the final
  implementations and every per-tile option of §5 and §7 (CPU verbs: the word in GPU memory with system- and
  GPU-scope acquire, with and without split posting and with the progress reloaded at every tile, both relays with
  and without split posting, the attention reading the host word; raw GDAKI: both post kernels and the post graph;
  GIN) on M, 2 users, 4k; S, 1 user, 1k; L, 1 user, 0.5k ([`tools/p4f_check.sh`](../tools/p4f_check.sh), log in the
  study folder's `logs/p4f_check_final.log`): 108 checks pass and none fails (42 runs; the 12 no-wait controls, whose
  outputs must differ, included).
- [`tools/p4g_check.sh`](../tools/p4g_check.sh) tests the two orderings that the word in GPU memory relies on and
  that no document guarantees (§4): the NIC's data reach GPU memory before the worker's store of the word lands, and
  the 8-byte store never shows the sequence number of one request with the steps of the request before it.
  Without delay, each request posted and consumed as in the measurements and the KV rows zeroed before each, 2,000
  requests per cell in 4 cells (S, 1 user, 1k; L, 1 user, 0.5k; M, 2 users, 4k; L, 8 users, 4k) give the reference
  output bit for bit, with the system- and with the GPU-scope acquire (log in the study folder's
  `logs/p4g_check_v20.log`). A word that showed ahead of its data, or a tag ahead of its steps, would let the
  attention compute on zeroed rows.
- Every grid point compares the last request's fetched rows with the KV storage's seeded data pattern (0 mismatches).
