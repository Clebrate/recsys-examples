# RDMA 101: a remote read from post to consumer

What happens when this GPU needs bytes that sit in another node's host memory and reads them with RDMA (remote direct
memory access: the NIC moves the bytes by DMA, direct memory access, with no CPU on the remote side): the steps of one
RDMA read (§1), the syncing a GPU kernel needs before it may use the bytes (§2), who does each step in the POC's two
fastest mechanisms ([results.md](results.md) §4.2), CPU verbs (a CPU thread posts the reads) and raw GDAKI (a GPU thread posts them; GDAKI: §4.1) (§3), and where the
GPU-initiated RDMA libraries NVSHMEM, UCX and NIXL fit (§4). Code links are to this POC (`examples/hstu-poc`). The
per-tile flow in detail: [per-tile-walkthrough.md](per-tile-walkthrough.md); results: [results.md](results.md) and
[sol.md](sol.md).

## 1. One RDMA read, step by step

**Terms.** A *queue pair* (QP) is one end of a connection. The poster uses its *send queue* (SQ), a ring of 64-byte
slots in memory; each request to the NIC is a *work queue entry* (WQE) in that ring, and the count of WQEs written so
far is the SQ's *producer index*. The NIC reports finished requests as *completion queue entries* (CQEs) in a
*completion queue* (CQ), another ring in memory. A WQE is *signaled* if the NIC must report it with a CQE; the count
of CQEs the poller has read is the CQ's *consumer index*. The *doorbell* tells the NIC that new WQEs are waiting: the
poster stores the producer index in the *doorbell record* (DBR), a word in memory, and writes 8 bytes to the NIC's
*doorbell page* (its UAR, user access region: a page of the NIC's PCIe space mapped into the poster's address space),
an MMIO (memory-mapped I/O) write. Memory the NIC may access is *registered*. It has a local key (`lkey`), which its
owner's WQEs quote, and a remote key (`rkey`), which a peer must quote to reach it.

```mermaid
sequenceDiagram
    participant P as Poster (CPU thread or GPU warp)
    participant S as Send queue and DBR
    participant N as Local NIC
    participant R as Remote NIC
    participant D as Remote host memory
    participant G as Local GPU memory
    participant C as Completion queue
    participant W as Poller (CPU thread or GPU warp)
    P->>S: 1. write the WQEs
    P->>S: 2. DBR = producer index
    P->>N: 2. doorbell (MMIO write)
    N->>S: 3. fetch the new WQEs (DMA)
    N->>R: one read request per WQE
    R->>D: check the rkey, DMA-read (no remote CPU)
    R-->>N: data, up to 4 KiB per packet
    N-->>G: DMA-write into GPU memory (GPUDirect RDMA)
    N-->>C: 4. one CQE per signaled WQE, in order per QP
    W->>C: 5. poll the next CQE
```

**0. Setup, once.** The KV storage registers its host memory for remote reads (`ibv_reg_mr` pins the pages and gives
the NIC their address translation) and sends the requester the address and `rkey`. The requester registers its landing
buffer, which is GPU memory. The NIC reaches it through *GPUDirect RDMA* (the NIC reads and writes GPU memory directly
over PCIe), via the `nvidia_peermem` kernel module, since Eos (driver 535, kernel 5.15) offers no dma-buf path
([CPU verbs](../csrc/verbs_kv.cpp#L527),
[raw GDAKI](../csrc/raw_gdaki.cu#L396)). Each side creates a CQ and a
reliable-connected (RC) QP and moves it through the states RESET → INIT → RTR (ready to receive) → RTS (ready to send),
after exchanging QP numbers and port addresses out of band (the POC starts both packet sequence numbers at 0). Two QP
attributes cap the reads in flight per QP, `max_rd_atomic` on the requester and `max_dest_rd_atomic` on the responder:
16 in both paths (CPU verbs [line 585](../csrc/verbs_kv.cpp#L585) and
[line 604](../csrc/verbs_kv.cpp#L604), raw GDAKI
[line 481](../csrc/raw_gdaki.cu#L481) and
[line 487](../csrc/raw_gdaki.cu#L487)), which is one reason to use several
QPs. After setup the KV storage's CPU does nothing per read.

**1. Post.** The poster writes one WQE per read into the next free SQ slot: a control segment (opcode RDMA READ, the
WQE's index, the QP number, and whether the WQE is signaled), the remote address and `rkey`, and the local address,
`lkey` and length. A one-buffer read fills 48 of the slot's 64 bytes.

**2. Doorbell.** The NIC must not see the doorbell before the WQEs it announces, so a barrier (on the GPU, a release
fence) separates the WQE writes from the doorbell. rdma-core's mlx5 provider (the code behind `ibv_post_send` on the
CPU) then makes two writes, in this order: the new producer index into the DBR, and the last WQE's first 8 control
bytes to the *doorbell register* in the doorbell page. The DBR is the copy the NIC can re-read, so it can recover if a
doorbell write is lost. With *BlueFlame* the poster writes the whole WQE into the doorbell page and the NIC need not
fetch it; the provider does this only when an `ibv_post_send` call posts a single WQE. A chain of WQEs posted in one
call gets one doorbell. GPU posters write a doorbell word made of the QP number and the new producer index instead of
the WQE's control bytes. DOCA GPUNetIO's GPU poster, which raw GDAKI uses (§3), also orders the writes differently: it
rings once right away, before any fence, "to push WQEs to the NIC ASAP" (its comment), then writes the DBR, then rings
again after a release fence, which "will cover for correctness" if the NIC takes its recovery path. NVSHMEM's IBGDA
code (§4.2) writes the DBR first, as the CPU provider does.

**3. The NIC executes.** It DMA-reads the new WQEs (from host memory for CPU verbs, from GPU memory for raw GDAKI) and
sends one read request per WQE. The remote NIC checks the `rkey` and DMA-reads the remote memory itself: nothing runs
on the remote CPU and nothing notifies it. The data come back in packets of up to 4 KiB of payload plus 26 bytes of
headers (30 on a read response's first and last packets), hence the link's 49.68 GB/s payload ceiling
([sol.md](sol.md) §1). The local NIC DMA-writes them into the GPU buffer, not necessarily in order.

**4. Completion.** When a signaled WQE has finished, the NIC writes a 64-byte CQE into the CQ: the WQE's index, the
QP number, the byte count and an *owner* bit (on an error, an error code). On one RC QP, WQEs complete in the order
they were posted, so a CQE for WQE n means that every earlier WQE of that QP has finished and its data are in place.
Nothing orders the completions of different QPs. An unsignaled WQE produces no CQE unless it fails, and its SQ slot
is free again once a later CQE of the same QP has been seen.

**5. Poll.** The poller reads the next CQE slot until its owner bit shows a new entry, then advances its consumer
index; rdma-core also writes the index to the CQ's doorbell record so that the NIC may reuse the slots (the one-entry
GPU CQs of NVSHMEM's IBGDA and UCX ignore overrun instead). `ibv_poll_cq` maps the WQE index back to the caller's
`wr_id`, the 64-bit tag given at posting (the POC's CPU verbs path uses `layer << 32 | step`,
[line 213](../csrc/verbs_kv.cpp#L213)). GPU-side code waits for the CQE of the WQE index
it needs (its *ticket*): raw GDAKI signals every WQE, so DOCA goes straight to the CQ slot that the ticket names and
waits for its owner bit.

The data are now in GPU memory. The attention still has to learn that, and see them.

## 2. The syncing a consumer needs

CUDA's stream and event dependencies do not see NIC writes into GPU memory. For a kernel to use RDMA-written data
safely, six things must hold:

1. **Wait for the completion, not for the data.** Only a completion guarantees that the data are in place; polling
   the last byte is not enough, since a read's bytes land in any order. With several QPs, a step of chunks (one chunk per segment at the same distance
   from the segment's end; [per-tile-walkthrough.md](per-tile-walkthrough.md) §2) is done when every QP that carries part of it has completed its last WQE of the step.
2. **The data must be visible to the consuming kernel.** CUDA reports per GPU whether its own kernels, once they have
   learned of a completion, also see the data the NIC wrote before it:
   `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING`. On Eos it is `OWNER` (100): the owning GPU's kernels do, so
   nothing is flushed. With `NONE`, a flush (`cuFlushGPUDirectRDMAWrites`, or a read-back by the NIC, as NVSHMEM's
   IBGDA transport does after gets) must come between the completion and the progress-word write (item 3). `OWNER`
   covers only kernels on the owning GPU, not the CPU or other GPUs. In CPU verbs the consuming kernel learns of the
   completion from a word that the CPU stores into GPU memory once it has seen the CQE (§3): the data come from the
   NIC and the word from the CPU, and that the data are in GPU memory before the word lands is tested rather than
   documented ([per-tile-walkthrough.md](per-tile-walkthrough.md) §8).
3. **A progress word, written with release and read with acquire.** Whoever sees the completion writes a word after
   it with release semantics (`st.release` on the GPU; on the CPU `__atomic_store_n(…, __ATOMIC_RELEASE)`, or a
   release fence before a plain store); the consumer reads the word with `ld.acquire` before it reads the data. The
   scope must contain both writer and reader: `.gpu` when both run on this GPU, `.sys` when the CPU (or another GPU)
   writes or reads the word. The word carries the request's tag (`seq << 32 | steps landed`), or it is reset for each
   request, so that a request never acts on its predecessor's progress. A tagged word must never show the sequence
   number of one request with the steps of the request before it. CPU verbs writes its word in GPU memory with one
   8-byte store from the CPU (§3); that this store never shows such a mix is, like the ordering of item 2, tested
   rather than documented.
4. **A proxy fence before TMA.** The attention loads K/V tiles with TMA (the Tensor Memory Accelerator, Hopper's
   bulk-copy unit). TMA reads memory through the *async proxy*, which the acquire alone does not order, so after the
   acquire the thread that issues the load runs `fence.proxy.async.global`.
5. **Buffer reuse.** The next request may overwrite the landing buffer and the progress words only once this
   request's attention has read them. Plain runs (one request at a time, [results.md](results.md) §2.5) wait on the
   host between requests (`--isolated`, [line 265](../bench/grid.py#L265)); the
   serving ring ([results.md](results.md) §5) gives every request in flight its own KV slot.
6. **Errors.** A failed read always produces an error CQE, and the QP then fails every later WQE. A consumer that
   spins on a progress word needs a way out, and the POC has none. In CPU verbs the worker stops at the error CQE, and
   the attention spins forever (with the relay option of §3, the relay kernel too). Raw GDAKI publishes the failed
   step as landed, because DOCA's wait discards the error, so only the data check at the end of a grid point catches
   it; DOCA then stops advancing that CQ's consumer index, so raw GDAKI also hangs once a later read on that QP is a
   full CQ ring (4096 entries) past the failed one. A production path must handle errors.

Without a spinning consumer there are two other ways: the host waits for the completion and then launches the work
that uses the data (the only ordering the GPUDirect RDMA guide documents for every GPU), or a stream waits on a
memory word (`cuStreamWaitValue32/64`, or a memory-operation node in a CUDA graph). Both order whole kernels, so they
serve waits per layer, not waits per tile inside a running attention kernel.

## 3. Who does each step in CPU verbs and raw GDAKI

Both paths with per-tile waits, as run in the report (their options: [results.md](results.md) Appendix A). Sequence
diagrams of one request: [CPU verbs](figs/per-tile-verbs.png), [raw GDAKI](figs/per-tile-raw.png).

| Step | CPU verbs, per-tile | Raw GDAKI, per-tile |
|---|---|---|
| Queues | libibverbs: RC QPs (4 in the runs) sharing one CQ ([line 499](../csrc/verbs_kv.cpp#L499)); rings and doorbell records in host memory | DOCA GPUNetIO (NVIDIA's GPU-callable verbs; the copy bundled with NCCL): per QP an SQ, a CQ and a DBR in GPU memory; the NIC's doorbell page mapped into the GPU |
| Post and doorbell | CPU request thread, inside `ibv_post_send`: one chained call, and so one doorbell, per layer and QP ([line 229](../csrc/verbs_kv.cpp#L229)). With split posting, as run, layer 0 goes before the graph launch ([`pre_replay`](../hstu_poc/kvsource.py#L458)) and layers 1 to n−1 right after it ([`post_replay`](../hstu_poc/kvsource.py#L485) → [`post_rest`](../csrc/verbs_kv.cpp#L746)). The request thread posts only while the worker thread is idle; otherwise the worker posts every layer when it takes the job | GPU post kernel, one warp per QP: [reserve](../csrc/raw_gdaki.cu#L284) SQ slots, [write](../csrc/raw_gdaki.cu#L307) the WQEs, then lane 0 marks them ready and [submits](../csrc/raw_gdaki.cu#L321): an early doorbell (relaxed MMIO store, no fence), the DBR (relaxed system-scope store), then `fence.release.gpu` and the doorbell again |
| Completion | CPU worker thread: `ibv_poll_cq` on the host CQ, counting CQEs per layer and step ([line 278](../csrc/verbs_kv.cpp#L278)) | Publisher (lane 0 of the post kernel's last warp): once every QP warp has posted layer l, waits on each QP's ticket for the step in the GPU-memory CQ ([line 345](../csrc/raw_gdaki.cu#L345)) |
| Publish | Worker: `prog_gdr[l] = seq << 32 \| steps` in GPU memory, through a GDRCopy mapping (below): a release fence, one aligned 8-byte store ([line 264](../csrc/verbs_kv.cpp#L264)), then an `sfence`, the x86 store fence ([line 265](../csrc/verbs_kv.cpp#L265)) | Publisher: `prog[l] = seq << 32 \| steps` in GPU memory with `st.release.gpu` ([line 249](../csrc/raw_gdaki.cu#L249)) |
| Consume, per K tile | Attention: `ld.acquire.sys` of that word and a tag check (mode 4, [line 539](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L539)), proxy fence, TMA load; the acquire and the fence are skipped when an earlier check already covers the tile | Attention: `ld.acquire.gpu` of `prog[l]` and a tag check (mode 5, [line 519](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L519)), proxy fence, TMA load; skipped likewise |
| Between requests | Nothing: the tag tells requests apart; the request graph runs only [`seq_inc`](../csrc/kvutil.cu#L92) before the forward ([line 501](../hstu_poc/kvsource.py#L501)) | Nothing: the tag tells requests apart |

**Raw GDAKI runs a GPU helper kernel, CPU verbs runs none:** in raw GDAKI the helper does all of the RDMA work; in CPU
verbs the CPU does all of it, down to writing the progress word into GPU memory.
- In **raw GDAKI** the helper *is* the RDMA engine: the post kernel posts, rings the doorbells, polls the completions
  and publishes. It runs in its own two-node graph on its own high-priority stream, launched from C++ just before the
  request graph ([line 578](../hstu_poc/kvsource.py#L578)), so the
  first reads leave before the request graph starts.
- In **CPU verbs** the completions arrive in a host-memory CQ that a CPU thread polls, and that thread, the worker,
  also writes the progress word into GPU memory. It does so through *GDRCopy*, a library and kernel driver that maps
  GPU memory into a CPU process through *BAR1*, the GPU's PCIe memory window. The mapping is *write-combined*: the CPU
  gathers stores to it in a write-combining buffer and sends them to the GPU as PCIe writes, in no fixed order with
  its other stores, until a fence such as `sfence` drains the buffer, so the worker's `sfence` sends each word at
  once. Once per engine, [`VerbsKV::enable_gdr_progress`](../csrc/verbs_kv.cpp#L616)
  allocates a 64 KiB GPU page, aligned as `gdr_map` needs, sets `CU_POINTER_ATTRIBUTE_SYNC_MEMOPS` on it (CUDA's
  memory operations on the page then synchronize with accesses through BAR1), zeroes it, pins it (`gdr_pin_buffer`)
  and maps it for the CPU (`gdr_map`); layer l's word sits at byte 8·l. Acting on the word relies on the two
  orderings of §2 (items 2 and 3) that are tested rather than documented.
- **Options of CPU verbs' progress path** (the full list: [per-tile-walkthrough.md](per-tile-walkthrough.md) §7),
  each measured in [sol.md](sol.md) §7 against the implementation above (level t4s there):
  - **The one-read relay** (level t2): the worker writes its word only to pinned host memory, `prog_host[l]`. A
    one-thread relay kernel on a side branch of the request graph reads that word over PCIe (volatile load, then
    `__threadfence_system()`) and writes `tsteps[l]` in GPU memory with `st.release.gpu`
    ([line 171](../csrc/kvutil.cu#L171)); the attention polls
    `tsteps[l]` with `ld.acquire.gpu` (mode 3,
    [line 558](../attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L558)). A graph
    node zeroes `tsteps` every request ([line 504](../hstu_poc/kvsource.py#L504)),
    and the graph joins the side branch at its end (sequence diagram:
    [CPU verbs with the relay option](figs/per-tile-verbs-relay.png)). Latency change: CPU verbs per-tile is faster
    at 4 of the 24 cells, by 2.2–2.9% (S 0.5k and 1k, M and L 0.5k, one user; up to 22 µs, L, one user, 0.5k), and
    ties at the other 20.
  - **The attention reading the host word** (level t3): the worker writes only `prog_host[l]`, and the attention
    polls it directly, without a relay, so every poll of its load warp is a PCIe read. Latency change: slower at 14
    of the 24 cells, by up to 14.3% (L, one user, 0.5k: 108 µs) and 9.6% (S, eight users, 0.5k), and a tie at the
    other 10 (within 0.4%).
  - **The GPU-scope acquire** (level t4): the attention reads the same word in GPU memory with `ld.acquire.gpu`
    (mode 5, raw GDAKI's wait). The PTX memory model does not specify that a GPU-scope acquire synchronizes with a CPU
    thread's store (§2, item 3), so this option rests on the tests. Latency change: a tie at all 24 cells (from 0.9%
    faster at S, one user, 1k to 0.6% slower at L, one user, 0.5k).
- **`post_replay` posts layers 1 to n−1.** It is the second half of the posting: `ibv_post_send` writes the WQEs
  and rings the doorbell itself. The posting is split so that the graph launch does not wait until every layer has
  been posted: posting every layer before the launch (level g4s) delays the launch by 2–84 µs; latency change: slower
  at 2 of the 24 cells (S, one user, 0.5k: 1.6%, 3.2 µs; M, one user, 0.5k: 1.1%, 6.5 µs) and a tie at the other 22
  (within 0.5%) ([sol.md](sol.md) §7).
- **Who rings raw GDAKI's doorbell** is chosen by DOCA when the QPs are created. The POC asks for `AUTO`
  ([line 411](../csrc/raw_gdaki.cu#L411)), which picks
  GPU-rung doorbells if the NIC's doorbell page can be mapped into the GPU, and a CPU proxy otherwise. A CPU proxy
  needs a thread that drives it, which the POC never starts. On Eos `AUTO` picks GPU-rung doorbells: raw GDAKI's
  reads complete although no proxy thread runs. Forcing them in NCCL GIN (GPU-Initiated Networking, NCCL's device
  API; `NCCL_GIN_GDAKI_NIC_HANDLER=2`) also ran at full bandwidth.

## 4. GPU-initiated RDMA libraries

### 4.1 One mechanism, several wrappers

Letting GPU threads post, ring the doorbell and poll (the poster's and the poller's steps 1, 2 and 5 of §1; the NIC
still does 3 and 4), with the SQ, CQ and DBR in GPU memory and the NIC's doorbell page mapped into the GPU, is called
**GDAKI** (GPUDirect Async Kernel-Initiated). NVSHMEM implements it twice: its original **IBGDA** transport
(InfiniBand GPUDirect Async, NVSHMEM's own mlx5 code) and, since 3.7, a **gpunetio** transport on DOCA GPUNetIO.
Every option in which GPU threads post the WQEs drives the NIC this way:

```mermaid
flowchart TB
    RAW["Raw GDAKI (this POC)"] --> DOCA
    GIN["NCCL GIN, GDAKI backend"] --> DOCA
    NVG["NVSHMEM gpunetio transport (3.7+)"] --> DOCA
    UCXD["UCX device API: rc_gda transport (1.20+)"] --> DOCA
    NIXLD["NIXL device API"] --> UCXD
    NIXLG["NIXL GPUNetIO plugin"] --> DOCA
    NVI["NVSHMEM IBGDA transport"] --> DEVX
    DOCA["DOCA GPUNetIO device verbs (NCCL, NVSHMEM and UCX 1.21+ bundle copies, NIXL's plugin uses the DOCA SDK)"] --> NIC
    DEVX["NVSHMEM's own mlx5 code"] --> NIC
    NIC["ConnectX NIC: SQ, CQ and DBR in GPU memory, doorbell page mapped into the GPU"]
```

Options that are GPU-triggered but post from a CPU thread, like CPU verbs, do not: NCCL's GIN-Proxy backend,
NVSHMEM's IBRC transport and NIXL's proxy mode. CPU-assisted modes (DOCA's `CPU_PROXY` handler, the `cpu` NIC handler
of NVSHMEM's IBGDA) leave only the doorbell to a CPU thread.

The options differ in what surrounds the mechanism: who the peers are, how remote memory is named and how completion
is reported. Raw GDAKI: any RC peer, a raw address and `rkey`, a ticket per QP. NCCL GIN: the ranks of a
communicator, a collectively registered window and an offset, a flush ticket per context. NVSHMEM: the PEs of one
job, a symmetric address and a PE number, `quiet`. UCX device API: endpoints and memory lists built by the host,
completion per request.

### 4.2 NVSHMEM and IBGDA

**NVSHMEM** is NVIDIA's OpenSHMEM library for GPU clusters (current release 3.8.0, September 2026).
- A job is a fixed set of processes, *PEs* (processing elements), started and initialized together; each PE uses
  exactly one GPU (normally its own; several PEs may share one GPU, with limits).
- All PEs allocate the same buffers together from a *symmetric heap* in GPU memory (`nvshmem_malloc`), so a remote
  location is named by a local pointer plus a PE number, and the library supplies the remote address and key.
- CUDA kernels call `nvshmem_get` and `nvshmem_put` (blocking, or non-blocking `_nbi`; per thread, warp or block),
  `put_signal` with `signal_wait_until`, atomics, `fence` (orders, does not wait) and `quiet` (waits until everything
  this PE issued is complete).
- A *remote transport* carries operations between nodes. In **IBRC** (InfiniBand reliable connection), the default, a
  CPU proxy thread builds the WQEs and polls a host CQ: the CPU verbs scheme, triggered from the GPU through a
  host-memory queue. **IBGDA** (since 2.6, enabled with `NVSHMEM_IB_ENABLE_IBGDA=1`) is GDAKI in NVSHMEM's own code:
  the GPU thread that calls `nvshmem_get` reserves SQ slots, writes an RDMA READ WQE, rings the doorbell (at once when
  no other thread is posting to the QP, otherwise at the latest every 32 requests by default) and later polls a
  one-entry CQ in GPU memory inside `quiet` or the blocking get. Since 3.7 the **gpunetio** transport
  (`NVSHMEM_REMOTE_TRANSPORT=gpunetio` with `NVSHMEM_GPUNETIO_ENABLE_GDAKI=1`) does the same through DOCA GPUNetIO.
  Our raw GDAKI is this scheme written by hand.

**Fit for this workload**
- **GPU-free KV storage cannot take part.** The remote side of a get must be a symmetric address of a PE, and every PE
  needs a GPU; no call takes a raw address and `rkey`.
- With GPUs on the KV storage node, the only documented way for its host memory to join is
  `nvshmemx_buffer_register_symmetric`, a collective call with the same size on every PE, so every requester must
  back an equally large buffer. It is documented for GPU memory and Grace's extended GPU memory; ordinary x86 host
  memory goes through the same code but is undocumented. The 3.8.0 source also has a hidden
  `NVSHMEM_HEAP_KIND=SYSMEM` host heap: undocumented, untested with IBGDA, and still one GPU per PE.
- **Completion is coarser than our tickets.** A non-blocking get completes at the next `quiet`, which waits for
  everything posted on the QPs it covers (`nvshmemx_qp_quiet`, since 3.5.19, narrows it to chosen QPs); there is no
  get with a signal. Per-step progress would take blocking per-warp gets, or one QP per step in flight.
- **The NIC work is the same.** IBGDA gets reach 49.1 GB/s on ConnectX-7 NDR in the Demystifying NVSHMEM paper
  (NVSHMEM 3.8.0, B200; 64 CTAs of 1024 threads, 64 RC QPs per PE), line rate like ours. In the NCCL GIN paper's Eos
  measurements (put with signal, ping-pong, 4–128 B; NVSHMEM 3.4.5, NCCL 2.28), IBGDA had the slowest small-message
  round trip: 24.3 µs, against 16.0 µs for IBRC and 16.7 µs for GIN's GDAKI backend. NVSHMEM's performance guide notes
  that a GPU thread fills in a WQE more slowly than a CPU thread, yet GIN's GDAKI backend, which also builds its WQEs
  on the GPU, came within 0.7 µs of IBRC. DeepEP ran on IBGDA and has since moved to NCCL GIN.

### 4.3 UCX and its GPU device API

**UCX** is an open-source communication library: UCP is the API (endpoints, memory registration, remote memory access,
atomics, active messages), UCT the transports beneath it (InfiniBand RC and UD over mlx5 or verbs, DC over mlx5,
shared memory, CUDA copy and IPC, GDRCopy, TCP).
- **Host API.** Create a context, a worker (the progress engine) and an endpoint per peer; register memory
  (`ucp_mem_map`) and send the peer its packed key; then call `ucp_get_nbx` or `ucp_put_nbx` and drive
  `ucp_worker_progress` until the request completes. A `ucp_get_nbx` into GPU memory becomes a CPU-posted RDMA read
  that lands in GPU memory: the CPU verbs scheme plus UCX's connection management, multi-rail and protocol selection.
- **GPU device API** (UCX 1.20, reworked in 1.21; 1.23.0 is current, November 2026). The host builds *memory lists*
  in GPU memory (local buffers; remote address, key and endpoint), and a kernel calls `ucp_device_put` (an RDMA
  write), `ucp_device_counter_inc` (a remote 64-bit atomic add, used as the signal) and `ucp_device_progress_req`
  (completion of one request), per thread, warp, block or grid. A `ucp_device_flush` over a whole *channel* (one
  GPU-side connection to a peer, backed by one RC QP) is on the master branch after 1.23.0. **There is no device-side
  get in any release:** `ucp_device_get` is an open pull request
  ([openucx/ucx#12466](https://github.com/openucx/ucx/pull/12466), opened 2026-11-25).
- Between nodes over InfiniBand the device calls run on the UCT transport **rc_gda**, built on DOCA GPUNetIO device
  verbs (in UCX's own tree since 1.21): one RC QP per channel, its SQ and a one-entry CQ in GPU memory, the doorbell
  rung by the posting GPU thread. That is GDAKI. NVLink peers use `cuda_ipc` instead, and 1.23 also has a proxy lane,
  D2P, without READ.
- **Fit:** besides the missing get, UCX opens rc_gda only on a NIC that it pairs with a local GPU, and rc_gda must run
  at both ends of a channel, so GPU-free KV storage cannot be the peer (read from the code, not tested).

### 4.4 NIXL

**NIXL** (NVIDIA Inference Xfer Library) moves data for inference serving between *agents* that can join and leave
at run time, through pluggable backends (UCX by default; also DOCA GPUNetIO, libfabric, Mooncake, GPUDirect Storage,
object stores). Memory is registered by type, DRAM or VRAM for network transfers (FILE, BLK or OBJ for the storage
backends); transfers are READs or WRITEs.
- **Host API:** a READ from a remote agent's DRAM into local VRAM over the UCX backend is supported today
  (`ucp_get_nbx`, posted and completed by the CPU; not run in this POC). The KV storage runs a NIXL agent with the UCX
  backend and, from the code, needs no GPU. Through the GPUNetIO backend the same host-API READ is posted by a CUDA
  kernel that the backend launches, and every agent appears to need a GPU.
- **Device API** (`nixl::gpu::put`, `atomicAdd`, `getPtr`, `flush`, and on the main branch `get`; release 1.5.2 has
  no `get`): in UCX-direct mode each call maps to the UCX device API (`flush` needs UCX master); in proxy mode GPU
  threads queue commands that CPU threads post through UCX's host API, as in GIN-Proxy. `get` is a placeholder that
  returns `NIXL_ERR_NOT_SUPPORTED` in both modes. Open pull requests add it in UCX-direct mode
  ([ai-dynamo/nixl#2771](https://github.com/ai-dynamo/nixl/pull/2771), which needs the UCX get) and as a DOCA
  GPUNetIO get from "registered pinned Host or VRAM into local VRAM"
  ([ai-dynamo/nixl#2587](https://github.com/ai-dynamo/nixl/pull/2587)): exactly our access pattern, but that backend
  appears to need a GPU on every agent.

### 4.5 Recommendation

| Option | GPU-initiated read today | GPU-free KV storage | Completion |
|---|---|---|---|
| Raw GDAKI (this POC) | yes | yes | a ticket per QP, any step |
| NCCL GIN, GDAKI backend | yes | no: the KV storage must be a GPU rank | a flush ticket per context and step |
| NVSHMEM, IBGDA or gpunetio | yes | no: every PE needs a GPU | `quiet` over whole QPs, or a blocking get |
| UCX device API | no: get is an open pull request | no: the peer must run rc_gda (from the code) | per request (channel flush on master only) |
| NIXL device API | no: get is a placeholder | UCX-direct: no (the peer must run rc_gda); proxy mode: possibly, since CPU threads post through UCX's host API, but it has no get | per transfer |
| NIXL host API (UCX backend) or UCX host API | no: the CPU posts | yes | per request, to the CPU |
| NIXL host API, GPUNetIO backend | no: the CPU calls `postXfer`, and a kernel the backend launches posts the READ | apparently no: every agent loads the backend on a GPU (from the code) | per transfer, to the CPU |

- **Not for speed.** The GPU-initiated libraries drive the NIC the way raw GDAKI does (GPU-written WQEs and
  doorbells). The transfer already runs at 99.8% of the link's payload rate ([sol.md](sol.md) §6.1), and sustained
  serving at 97–99% of the NIC's payload ceiling ([sol.md](sol.md) §4, [results.md](results.md) §5). None of the
  libraries was measured here; what a library changes is per-request overhead (dispatch, default doorbell batching,
  extra fences, NVSHMEM's read-back), in either direction.
- **Not possible for this topology today.** None of them reads from GPU-free KV storage on the GPU's initiative:
  NVSHMEM needs a PE with a GPU at the remote end, and the UCX and NIXL device APIs have no get yet and need a GPU at
  the remote end.
- **Worth watching for production: NIXL**, the integration point for inference serving. Its host-API READ supports
  GPU-free KV storage today (from the code; not run here); it is CPU-posted, so it belongs with CPU verbs, and
  per-tile waits would need a CPU thread that turns its completions into progress words in GPU memory, as the CPU
  verbs worker does (§3). Once the UCX and NIXL get pull requests land, a NIXL GPU-side get would be a maintained
  version of raw GDAKI, for KV storage that has GPUs. A cheap check of the host path is `nixlbench --op_type READ
  --initiator_seg_type VRAM --target_seg_type DRAM`, run on both nodes with `--runtime_type ASIO --asio_address
  <target-ip> --asio_port <port>` (or against an etcd server).

## Sources

Checked on 2026-11-26 and 2026-11-27.
- rdma-core master (67.0 in development; v66.0, the latest release, has the same `qp.c` and `cq.c` code, but its
  `ibv_reg_mr(3)` lacks the ordering-semantics section): `providers/mlx5/qp.c` (barrier, doorbell record, doorbell,
  BlueFlame), `providers/mlx5/cq.c` (owner bit, WQE index, consumer index), man pages `ibv_reg_mr(3)` (ordering
  semantics) and `ibv_modify_qp(3)` — [github.com/linux-rdma/rdma-core](https://github.com/linux-rdma/rdma-core).
- CUDA 13.5: [GPUDirect RDMA guide](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html) §3.7;
  `CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING` in the driver API; PTX ISA 9.5 (memory scopes, async proxy).
- DOCA GPUNetIO as bundled in NCCL 2.32.7 (`src/transport/net_ib/gdaki/doca-gpunetio`): `doca_gpunetio_dev_verbs_qp.cuh`
  (submit, doorbell), `doca_gpunetio_dev_verbs_cq.cuh` (poll), `doca_gpunetio_high_level.cpp` (the `AUTO` handler
  choice).
- NVSHMEM 3.8.0: [documentation](https://docs.nvidia.com/nvshmem/api/latest/),
  [performance guide](https://docs.nvidia.com/nvshmem/release-notes-install-guide/best-practice-guide/performance.html),
  source tag [v3.8.0-0](https://github.com/NVIDIA/nvshmem/tree/v3.8.0-0) (`ibgda.cpp`, `ibgda_device.cuh`,
  `gdaki_device.cuh`, `env_defs.h`);
  [IBGDA blog](https://developer.nvidia.com/blog/improving-network-performance-of-hpc-systems-using-nvidia-magnum-io-nvshmem-and-gpudirect-async/)
  (2022); [GDA-KI blog](https://developer.nvidia.com/blog/doca-gpunetio-gda-ki-unified-gpu-networking/) (October 2026).
- Papers: NCCL GIN, [arXiv 2511.15076](https://arxiv.org/abs/2511.15076) (Eos measurements); Demystifying NVSHMEM,
  [arXiv 2606.05951v2](https://arxiv.org/abs/2606.05951v2) (18 November 2026).
- UCX 1.23.0 and master ([github.com/openucx/ucx](https://github.com/openucx/ucx)): `NEWS`, `src/ucp/api/device/`,
  `src/uct/ib/mlx5/gdaki/`, `src/ucp/core/ucp_context.c` (transport aliases).
- NIXL main and release 1.5.2 ([github.com/ai-dynamo/nixl](https://github.com/ai-dynamo/nixl)): `src/api/device/gpu/`,
  `src/api/cpp/nixl_types.h`, `src/plugins/ucx/`, `src/plugins/gpunetio/`, `benchmark/nixlbench/`.
