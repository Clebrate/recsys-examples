# Raw GDAKI per-tile on a single stream

A record of one implementation measured in its own campaign: raw GDAKI per-tile waits with every kernel on the request
graph's one stream. It is not yet part of the campaign behind [results.md](results.md), where raw GDAKI per-tile is the
post graph on its own stream (`raw.pl.tile`).

## Goal

Raw GDAKI per-tile with **no side stream**: no second stream and no second graph launch per request. The target is a
lower plain-run latency than `raw.pl.tile`, whose post kernel runs in a two-node graph launched on its own stream
just before the request graph.

## Design (`raw.sfg.tile`)

1. **A short post kernel is the request graph's first node.** It posts every layer's chunk reads from a posting plan
   built at setup (each user set's reads per queue pair, in posting order), rings each queue pair once and exits. It
   reads the request's user set from a word in GPU memory that the host writes through GDRCopy.
2. **The forward's first kernel overlaps it.** The post kernel triggers programmatic dependent launch (PDL: a kernel
   lets the next kernel start before it finishes) on entry. After capture, the graph edge from the post kernel to the
   forward's first kernel is rewritten into a programmatic edge (one that fires on the trigger, not on completion).
   Setting that edge during the capture fails, because PyTorch's own capture queries cannot express it.
3. **The attention checks the completions itself.** The post kernel writes, per layer, chunk step and queue pair, which
   completion queue entry (CQE, the NIC's record that a read finished) to watch. Before each K tile the attention loads
   those entries' owner bytes. There is no publisher kernel, and nothing stays resident beside the forward.

On H100 with CUDA 13.3, a kernel never starts before the kernel two launches back has completed. The forward's second
kernel therefore waits for the post kernel, which is why the post kernel is kept short: 3–5 µs from its start to its
last write with one user.

## Results

One campaign on one GPU/NIC pair, the same grid as [results.md](results.md) §4; host-clock means, isolated requests.
Faster or slower means beyond 0.46%.

| Comparison (214 points: small and full grid) | Faster / tie / slower | Range |
|---|---|---|
| `raw.sfg.tile` vs `raw.pl.tile` | 24 / 190 / 0 | −2.8% (S, 1 user, 1.5k) to +0.0% |
| `raw.sfg.tile` vs CPU verbs per-tile (`verbs.t4s.tile`) | 3 / 192 / 19 | −3.0% to +2.5% |
| `raw.pl.tile` vs CPU verbs per-tile, for reference | 2 / 177 / 35 | −1.4% to +5.5% |

Options, against `raw.sfg.tile` (small grid, 72 points):

| Option | Faster / tie / slower | Range |
|---|---|---|
| user-set index in pinned host memory instead of GPU memory (`raw.sf.tile`) | 0 / 69 / 3 | up to +1.1% |
| the same post kernel launched on the main stream before the request graph, no programmatic edge (`raw.sk.tile`) | 0 / 67 / 5 | up to +2.5% |
| the post kernel with its publisher warp kept running beside the forward, followed by a PDL-launched bridge kernel (`raw.ss.tile`) | 0 / 0 / 72 | +6.1% to +85.7% (median +27.7%) |

The last option is what PDL alone gives on one stream. The kernels after the bridge start only when the post kernel
has completed, so the forward waits for the whole transfer.

Where the gain comes from (traced timelines; one user, S, M and L at 0.5k, 1k and 4k):

- **Launch:** the request graph's launch returns 4.0–4.3 µs after the request is issued, against 6.2–6.7 µs for
  `raw.pl.tile` (local hit: 3.4–3.7 µs), because there is no second graph launch.
- **First doorbell:** 2.1–4.1 µs after the post kernel starts, against 4.3–5.4 µs.
- **First attention:** up to 1.3 µs earlier than with `raw.pl.tile`. At 0.5k with one user it starts at 46.4 / 59.3 /
  75.5 µs on S / M / L, against 47.6 / 59.9 / 76.1 µs with `raw.pl.tile`, 51.3 / 64.4 / 80.2 µs with CPU verbs
  per-tile and 43.4 / 56.0 / 71.0 µs for the local hit. The traced graph places the tracer's two nodes in front of the
  post kernel. The plain graph does not.
- **Between attentions:** 0.1–0.5 µs per layer shorter at 8 of these 9 cells and 0.2 µs longer at S 4k, with no
  publisher running beside the compute.

CPU verbs per-tile still leads at 19 points, transfer-bound requests with few users (S with one to eight users up to
8k, M 1–2k with one user and 0.5k with two, L 0.5k with one), by at most 2.5%. There the CPU starts posting 2–3 µs after
the request is issued, before the request graph is launched. A GPU-initiated read can start only once the graph's first
kernel runs.

## Correctness

- **Slow producer** (`bench/p4_check.py`; posting delayed by 2 ms, KV rows zeroed before each request): the per-tile
  output equals the per-layer wait kernel's bit for bit, for `raw.sfg`, `raw.sf`, `raw.sk`, `raw.ss` and `raw.pl`.
- **Negative control:** an attention that never waits, inside the single-stream graph, gives a different output. The
  forward therefore runs ahead of the transfer.
- **Data checks:** every plain-run cell checks the last request's history rows against the KV storage's pattern, and
  all of them pass.
- **Not stated by any CUDA document:** the CQE watch words carry no request tag. They are correct because the
  attentions start long after the post kernel has completed, which holds on this stack by the ordering above. A tag
  checked against a sequence number would remove that reliance. As in every raw GDAKI level, an error completion
  counts as landed.

## Reproduction

- **Code:** POC commits `680222a` and `86373db`.
  - `hstu_poc/kvsource.py` `RawGdakiSource`, levels `HPOC_RAW_PRELAUNCH=3` with `HPOC_RAW_GDRIDX=1`; options
    `HPOC_RAW_SF_PRE=1` and `HPOC_RAW_PRELAUNCH=2`.
  - `csrc/raw_gdaki.cu` `raw_post_plan_kernel`; `csrc/bindings.cpp` `graph_programmatic_after_post`.
  - The attention's wait mode 6 in `attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`.
- **Builds:** `ext_v27` / `attn_v9`, the run scripts' defaults. The campaign ran `ext_v26`; `ext_v27` matches it within
  0.31% at every small-grid point.
- **Runs:**
  - `tools/ss_campaign.sh` → `results/p2ss` (grids) and `results/tlss` (timelines);
  - `tools/p4f_check.sh` → `logs/p4f_check_final_ss2.log`;
  - summaries with `tools/tl_compare.py` and `tools/ss_timeline.py`.
- **Levels in the run scripts:** `raw.sfg.tile`, `raw.sf.tile`, `raw.sk.tile`, `raw.ss.tile`.

## Next step, not built: CPU posting with the completion queue in GPU memory

This combines the early posting of CPU verbs per-tile (`verbs.t4s.tile`) with this level's completion checks in the
attention. Nothing below is built or measured; the effects are estimates from the measured timelines.

- **Posting:** the CPU posts each request's reads, as `verbs.t4s.tile` does: 2–3 µs after the request is issued,
  before the graph launch, or right after it. There is no GPU post kernel and no polling worker thread.
- **Completions:** the NIC writes completion entries into a completion queue in GPU memory, and the attention checks
  them as in this level (wait mode 6). CPU verbs per-tile's relay, which ends 0.4–0.7 µs after the last completion,
  goes away.
- **How to build it:**
  - Standard ibverbs cannot put a completion queue in GPU memory. mlx5 direct verbs (DEVX) can. The queue pair would
    have its send queue in host memory and its completion queue in GPU memory registered as a user memory region, the
    way DOCA GPUNetIO places its queues.
  - The CPU then writes the work requests, the doorbell record and the doorbell itself, as libmlx5 does inside
    `ibv_post_send`.
  - Posting from the CPU into raw GDAKI's DOCA queue pairs instead, whose send queues are in GPU memory, needs a
    read-back from the GPU's memory window before every doorbell. PCIe does not order the CPU's writes to the GPU
    against its doorbell write to the NIC.
- **Watch words:** the CPU writes them through GDRCopy, since it knows every work request's index. When it posts after
  the graph launch, the words need the request's sequence tag, because the attention may already be running.
- **Expected effect:**
  - On small transfer-bound requests, the early transfer start of CPU verbs. There this level trails CPU verbs per-tile
    by up to 2.5%.
  - With the graph launched before posting, this level's early forward start on the smallest compute-bound requests.
    There it leads CPU verbs per-tile by up to 3%.
  - The attention's two-load check stays. Without a polling worker, no CPU core spins.
- **Cost:** mlx5-specific posting code instead of portable ibverbs, and the CPU no longer sees completions. Isolated
  requests do not need them: a request's end shows that all its reads have completed. Back-to-back serving would need
  send-queue slot tracking. About one to two days of work.
