# Speed of light of a remote-KV HSTU request, and where the RDMA path stands

Study note, 30 November 2026. Companion of [results.md](results.md) (setup in §2 there). Model, calculator and
figures: `tools/sol.py`, `tools/sol_figs.py`; per-request timelines: `bench/grid.py --timeline`, `tools/tl_report.py`;
data: `results/tlfinal`, `results/p2final`, `results/sol_lat` (Appendix).

## Summary

- **Speed of light (SoL)** here means the latency of one request if every operation ran at the peak of the hardware
  resource it needs (tensor cores, HBM, SFU, NIC, PCIe) and operations were arranged as tightly as their data
  dependencies allow. It is computed per grid point for recompute and for remote fetch (§1–3).
- **At SoL, recompute is much faster than measured, and fetch is not.** Recompute's SoL is 1.7–13× below its
  measured latency (it runs at 4–59% of tensor peak); fetch's SoL is the NIC transfer, which the measurements reach
  within 0–7% from ~2 ms per request (below that, the candidates' compute keeps fetch above it, §5).
  At SoL the **break-even moves to ~35k (S), ~33k (M) and ~28k (L) history tokens**, against 10–14k (S, M) and 8–10k
  (L) measured: the measured break-even owes much to recompute's inefficiency (§3).
- **Serving at SoL**: the fetch ceiling is the NIC's payload rate (M, 1k: 1,481 users/s). Measured sustained 1,464/s
  (99%); within a 100 ms p99 target the server reaches 92–105% of an ideal M/D/1 queue with the SoL service time at
  1k–16k for M and 1k–4k for L, i.e. the queue's limit within the resolution of the load steps (§4). Recompute serves
  1/1.7–1/3 of its SoL ceiling.
- **Measured against SoL (plain run)**: over the whole grid, with the fastest implementation per point, fetch runs at
  1.00–1.07× its SoL from 2 ms per request (1.00–1.04× at 176 of the 179 points), 1.04–1.13× at 0.5–2 ms and
  1.1–2.9× below 0.5 ms, where the GPU compute of the candidates bounds the request (§5).
- **Per-request timelines** (§6) split each request into start (issue → first chunk landed), transfer and tail (last
  byte → output seen):
  - during long transfers the NIC runs at 99.8% of its payload SoL;
  - with one user up to 4k the last byte lands 6–24 µs after the SoL transfer end with CPU verbs per-tile (raw GDAKI
    per-tile: 21–36 µs);
  - what remains is **the compute after the last byte** (44–60 µs with one user and 56–140 µs with eight, against
    2–6 and 5–23 µs at SoL), plus, on compute-bound requests, the compute itself (the local hit runs 5–22× its SoL
    with one user).
- **RDMA-attributable time left** (vs the local hit, compute-bound requests S 0.5–1k and M 0.5k with one user):
  12–23 µs per request with CPU verbs and 7–19 µs with raw GDAKI (L 0.5k, whose transfer is only 7% shorter than
  its compute: 28 and 45 µs). It comes mostly from a later first attention (CPU verbs: posting layer 0 before the
  launch, which returns 6–8 µs after the local hit's, and 2–3 µs more from the launch to the graph's first kernel,
  +10–12 µs; raw GDAKI: the post graph's launch, +4–5 µs) and from slightly slower compute between attentions
  (0.1–0.8 µs per layer with CPU verbs, which runs no GPU publisher beside it; 0.1–1.0 µs with raw GDAKI's post
  kernel) (§6.2).
- **The options of the two per-tile implementations** (§7), each checked bit-exact under a slow producer, remove
  2–30 µs per request on single-user requests at 0.5–1k (ties elsewhere), mostly at its start (CPU verbs' progress
  word in GPU memory also beside the compute and at its end):
  - CPU verbs, split posting (layer 0 posted before the graph launch, the other layers right after it): the request
    graph launches 2–20 µs earlier, up to 1.6% faster on single-user requests at 0.5k;
  - CPU verbs, the progress word in GPU memory: the worker thread that polls the completions stores each layer's
    progress into GPU memory itself, through GDRCopy (a driver and library that map a page of GPU memory into a CPU
    process); against a relay kernel (a 1-thread kernel beside the compute that polls the worker's progress word in
    host memory and copies it into GPU memory): 2.2–2.9% faster at S 0.5–1k and M, L 0.5k with one user (up to 3.8%
    on the plain-run small grid); both options, against a relay that also reads a per-layer flag on every poll,
    without split posting: 2.8–4.0% faster (up to 5.3% on the plain-run small grid);
  - raw GDAKI, exclusive queue pairs and a publisher warp: posting a layer 6.7–8.5 → 2.7–3.0 µs, the first published
    step 82–83 → 49–50 µs (M), up to 1.8% faster; the post graph launched before the request graph: the first
    doorbell 6–8 µs earlier, up to 2.1% faster.
- **Measured without gain** (§7): reloading the progress at every tile instead of caching it (ties); a GPU-scope
  instead of the system-scope acquire of the word in GPU memory (ties; an acquire load lets the attention see the K/V
  written before the word, and in the PTX memory model, the GPU's ordering rules, only system scope covers a writer
  outside the GPU, such as the worker thread, GPU scope covering the GPU's own threads); the attention reading the
  worker's progress word in host memory over PCIe instead of the word in GPU memory (slower, by up to 14.3%).
- **What is left is mostly not RDMA**: the attention runs with 8 work tiles on 132 SMs for one user, plus 105
  kernels per request (M), and the 44–60 µs tail after the last byte (one user, CPU verbs) is 34–48 µs of output
  GEMM, LayerNorm and head. These would also speed up recompute, so by the rules they belong to a general compute
  optimization of both strategies (§8). On the RDMA side, two measured gaps remain, raw GDAKI's 12–16 µs later last
  byte and CPU verbs' later start on compute-bound requests (its graph launch returns 6–8 µs after the local hit's);
  the other ideas left are each estimated at 1–3 µs per request (§8).

## 1. Hardware limits

| Resource | Peak used for the SoL | Source |
|---|---|---|
| Tensor cores, BF16 dense | 989.4 TFLOPS | H100 SXM5 spec (132 SMs, 4,096 FLOP/clk/SM, 1.83 GHz) |
| HBM3 | 3.35 TB/s | spec |
| SFU (exp2, rcp, tanh …) | 3.87 Tops/s | 16 per clk per SM |
| FP32 instructions | 33.5 T/s | 128 lanes per SM, 1.98 GHz |
| NIC, RDMA read payload | 49.68 GB/s | 400 Gb/s NDR, 4 KiB MTU, 26 B of headers per packet (measured on long transfers: 49.6) |
| PCIe Gen5 x16 (NIC → GPU) | 63 GB/s | above the NIC rate, never the bottleneck |
| Host → GPU notification | 1.2 µs | measured: host–GPU–host round trip through mapped memory 2.4–2.6 µs (median) |
| GPU → host notification | 1.2 µs | same path |
| First byte of an RDMA read | 3.35 µs | measured: `ib_read_lat`, 2–64 B, typical (128 KiB: 9.0 µs) |
| CUDA graph, 1 kernel, launch → event seen | 6.4 µs | measured (software path, not used as SoL) |

## 2. The least operations, and their roofline

With full fusion a request is: the embedding; per layer one projection GEMM (LayerNorm prologue, bias + SiLU
epilogue, K/V written straight into the KV buffer), one attention (SiLU scores, no softmax) and one output GEMM
(LayerNorm(A) ⊙ U prologue, bias + residual epilogue); the candidates' head. Fetch adds the history's K/V transfer.
T tokens are computed: recompute T = B(L + C), fetch T = B·C (C = 256); h is the hidden size, H the number of heads
of dimension d (hd = H·d) and n the number of layers (results.md §2.2).

| Operation | Tensor FLOPs | HBM bytes (read once) | SFU ops |
|---|---|---|---|
| embedding | 2·T·128·h | gathers T·(128·a + h)·2 (a = 2 for history tokens: item and action rows; 1 for candidates) + weights 128·h·2 + output T·h·2 | – |
| projection GEMM | 2·T·h·4hd | T·h·2 + h·4hd·2 + T·4hd·2 | T·4hd |
| attention, recompute | 4·hd·B·(L(L+1)/2 + C(L+1)) | Q, K, V, O of T tokens | H·pairs |
| attention, fetch: history keys | 4·hd·B·C·L | B·L·2hd·2 (the fetched K/V) | H·B·C·L |
| attention, fetch: candidates' own keys | 4·hd·B·C | Q, K, V, O of B·C tokens | H·B·C |
| output GEMM | 2·T·hd·h | 2·T·hd·2 + hd·h·2 + 2·T·h·2 | – |
| head (LN, MLP 512 → 8) | 2·B·C·(h·512 + 512·8) | B·C·h·2 + weights | – |
| RDMA transfer (fetch) | – | B·L·n·2hd·2 over the NIC | – |

Each operation's time is the largest of its FLOPs ÷ 989.4 T, bytes ÷ 3.35 TB/s, SFU ops ÷ 3.87 T and FP32
instructions ÷ 33.5 T. Two examples (`tools/sol.py ops M B L`):

| M, one user, 1k history | per layer, recompute (1,280 tokens) | per layer, fetch (256 tokens) |
|---|---|---|
| projection GEMM | 10.7 GFLOP, 21.5 MB → 10.9 µs, tensor-bound | 2.15 GFLOP, 11.0 MB → 3.3 µs, HBM-bound (weights) |
| attention | 3.2 GFLOP, 10.5 MB → 3.3 µs, tensor-bound | 1.07 GFLOP, 4.2 MB of K/V → 1.3 µs, HBM-bound; candidates' own keys 0.6 µs |
| output GEMM | 2.7 GFLOP, 12.6 MB → 3.8 µs, HBM-bound | 0.54 GFLOP, 4.2 MB → 1.3 µs, HBM-bound |
| whole request (8 layers, embedding, head) | 148 µs (78% of it tensor-bound) | compute 55 µs; transfer 33.5 MB → 679 µs |

| M, 8 users, 16k | recompute | fetch |
|---|---|---|
| whole request | 48.5 ms (94% tensor-bound: attention 4.6 ms per layer) | compute 1.5 ms; transfer 4.3 GB → 86.5 ms |

Fetch's attention over cached K/V has arithmetic intensity C = 256 FLOP/byte, just below H100's ridge
(989 / 3.35 = 295): with 256 candidates it is bound by reading the fetched K/V from HBM, not by the tensor cores.

## 3. SoL of one request (plain run)

**Recompute**: the operations form one dependency chain (each layer needs the previous one), so
SoL = t_in + Σ operations + t_out, where t_in and t_out (1.2 µs each) are the host → GPU and GPU → host
notifications of §1.

**Fetch**: two resources work in parallel, the NIC (the transfer) and the GPU (the candidates' compute), linked by
data dependencies. The transfer starts at t_rdma (3.35 µs: post + first read's round trip, no GPU involved) and
streams layer after layer at 49.68 GB/s, each layer's history from its end. The GPU starts at t_in, embeds the
candidates and runs the layer chain; the history part of layer l's attention is split into the streamed tiles, and
tile k can run only once it has landed (the order the attention consumes them). The SoL is the end of this schedule
plus t_out (`sol.sol_fetch`). With per-layer waits (a layer's attention waits for the whole layer) the same schedule
gives a per-layer SoL (`sol.sol_fetch(..., per_layer=True)`); the per-layer estimate of results.md §4.3 has the same
structure but uses the measured local-hit compute and line rate instead of the peaks.

| Config | Users | History | Recompute SoL | Fetch SoL | Recompute ÷ fetch at SoL | Measured (§5) |
|---|---|---|---|---|---|---|
| M | 1 | 1k | 0.148 ms | 0.682 ms | 0.22 | 1.04 |
| M | 1 | 16k | 6.07 ms | 10.81 ms | 0.56 | 1.08 |
| M | 8 | 4k | 5.60 ms | 21.62 ms | 0.26 | 0.65 |
| L | 1 | 16k | 14.86 ms | 21.62 ms | 0.69 | 1.24 |

**Break-even at SoL** (history where fetch SoL = recompute SoL): **S 35.0k, M 33.1k, L 28.2k**, the same for every
batch size (at SoL recompute's cost per user does not fall with batching; it already runs at peak), and equal to the
throughput break-even. Measured: S 10.0–12.8k, M 12.6–14.2k, L 8.3–9.5k (results.md §4.1). Fetch's cost per token
is the NIC's (M: 32 KiB per token → 0.66 µs); recompute's at SoL is 0.085 µs (dense) + 1.7·10⁻⁵ µs × L (attention),
which reaches 0.66 µs only at ~33k.

## 4. SoL of serving

- **Ceilings**: fetch = min(NIC payload rate ÷ KV bytes per user, GPU rate for the candidates' compute at SoL);
  recompute = 1 ÷ its SoL time per user in a large batch (weights amortized). The NIC bound is 11–62× below fetch's
  GPU bound, so fetch serving is NIC-bound everywhere.
- **Latency under stable serving**: with Poisson arrivals and a fixed service time S (the ceiling's inverse), the best
  any single-server schedule can do is an M/D/1 queue: at 90% load the mean sojourn is 5.5·S and the p99 about
  23·S. The highest load with p99 ≤ 100 ms (the study's target) follows from the queue (`sol.md1_capacity`).

| Config | History | NIC ceiling | GPU ceiling (fetch) | Recompute SoL ceiling | Fetch at p99 ≤ 100 ms, SoL (M/D/1) | Fetch latency at 90% load, mean / p99 | Measured fetch: sustained / p99 ≤ 100 ms | Recompute SoL ÷ measured |
|---|---|---|---|---|---|---|---|---|
| M | 1k | 1,481 /s | 26,311 /s | 7,144 /s | 1,465 /s | 3.7 / 15 ms | 1,464 / 1,458 /s | 3.0× |
| M | 4k | 370 /s | 14,694 /s | 1,430 /s | 346 /s | 14.9 / 62 ms | 362 / 364 /s | 2.5× |
| M | 16k | 93 /s | 5,312 /s | 165 /s | 68 /s | 59 / 246 ms | 90 / 64 /s | 1.9× |
| M | 32k | 46 /s | 2,869 /s | 48 /s | 24 /s | 119 / 493 ms | 46 / 18 /s | 1.7× |
| L | 1k | 740 /s | 8,470 /s | 2,040 /s | 721 /s | 7.4 / 31 ms | 731 / 729 /s | 2.4× |
| L | 4k | 185 /s | 5,613 /s | 473 /s | 160 /s | 30 / 123 ms | 184 / 147 /s | 2.5× |
| L | 16k | 46 /s | 2,389 /s | 67 /s | 24 /s | 119 / 493 ms | 46 / 18 /s | 1.8× |
| L | 32k | 23 /s | 1,353 /s | 21 /s | 4 /s | 238 / 985 ms | 16 / – /s | 1.8× |

*Measured: the relaxed-target campaign (results.md §5.3; fetch with raw GDAKI and the fused wait). "p99 ≤ 100 ms" =
the highest offered load whose p99 is within 100 ms with ≥ 90% of it achieved; sustained = the highest
min(offered, achieved) among load steps with ≥ 97% achieved; recompute: its sustained capacity, the better of
batching and one request at a time. The load steps are 2% of the ceiling apart from 95% up and 3–15% apart below,
so "p99 ≤ 100 ms" capacities are resolved to about one step (M 32k: 18 of 24/s). Latencies at 90% load: mean 5.5·S
(Pollaczek–Khinchine), p99 22.8·S (simulated, median of five runs of 2 million requests). Generated by
`tools/sol.py serving_md` (results/sol_lat/serving_sol.md).*

- **Fetch serving is at its SoL.** Sustained, it delivers 97–99% of the NIC's payload ceiling at M 1k–32k and
  L 1k–16k (98–100% of the 49.4 GB/s ceiling of results.md); at L 32k the load steps stop at 87% of the ceiling and
  the two highest achieve only 95% of the offered load, so its sustained 16/s (70% of the ceiling) is a lower bound. Within the 100 ms target it reaches 92–105% of the M/D/1 limit at 1k–16k for M
  and 1k–4k for L: a run near saturation can end before its queue has built up, so a single step can land slightly
  above the stationary limit. At 32k (M) and 16k (L) the next load step (55% of the ceiling) already exceeds the
  queue's limit (52%), so the measured 40% step is the best the grid could show; at L 32k the queue's limit (17% of the ceiling) lies below
  the lowest step (40%), so no step meets the target. No schedule can beat that queue
  without shorter service times, i.e. more bandwidth or fewer bytes (outside the rules).
- **Recompute serving is 1.7–3× below its SoL** (tensor efficiency 33–58%): this, not RDMA, is where serving
  capacity could still grow, and it moves the break-even the wrong way for fetch.

## 5. Measured latency against SoL (plain run)

![Measured latency over SoL](figs/sol-ratio.png)

*Latency ÷ SoL, one user (solid) and eight (dashed), over the whole grid of the plain-run campaign (results/p2final,
one GPU/NIC pair). Fetch: the fastest implementation per point (results.md §4.2's candidates). Local hit: the
candidates' compute alone, against the fetch compute SoL.*

One session, one GPU/NIC pair (results/tlfinal), both per-tile implementations:

| Config | Users | History | Recompute: SoL / measured | Local hit: SoL / measured | Fetch SoL | CPU verbs per-tile (÷ SoL) | Raw GDAKI per-tile (÷ SoL) |
|---|---|---|---|---|---|---|---|
| S | 1 | 0.5k | 0.015 / 0.190 ms | 0.009 / 0.189 ms | 0.069 ms | 0.201 ms (2.93) | 0.196 ms (2.86) |
| S | 1 | 4k | 0.109 / 0.502 ms | 0.016 / 0.350 ms | 0.512 ms | 0.572 ms (1.12) | 0.583 ms (1.14) |
| S | 1 | 16k | 1.04 / 2.32 ms | 0.038 / 0.847 ms | 2.03 ms | 2.11 ms (1.04) | 2.11 ms (1.04) |
| M | 1 | 0.5k | 0.091 / 0.593 ms | 0.050 / 0.571 ms | 0.344 ms | 0.593 ms (1.73) | 0.589 ms (1.71) |
| M | 1 | 1k | 0.148 / 0.780 ms | 0.055 / 0.660 ms | 0.682 ms | 0.746 ms (1.10) | 0.758 ms (1.11) |
| M | 1 | 4k | 0.707 / 2.13 ms | 0.085 / 1.19 ms | 2.71 ms | 2.78 ms (1.03) | 2.79 ms (1.03) |
| M | 1 | 16k | 6.07 / 11.76 ms | 0.205 / 3.31 ms | 10.81 ms | 10.92 ms (1.01) | 10.92 ms (1.01) |
| M | 8 | 0.5k | 0.675 / 2.08 ms | 0.271 / 1.04 ms | 2.71 ms | 2.81 ms (1.03) | 2.81 ms (1.04) |
| M | 8 | 16k | 48.5 / 92.5 ms | 1.51 / 3.76 ms | 86.5 ms | 86.8 ms (1.00) | 86.8 ms (1.00) |
| L | 1 | 0.5k | 0.296 / 0.938 ms | 0.147 / 0.729 ms | 0.685 ms | 0.757 ms (1.11) | 0.774 ms (1.13) |
| L | 1 | 4k | 2.12 / 4.98 ms | 0.217 / 1.34 ms | 5.41 ms | 5.50 ms (1.02) | 5.51 ms (1.02) |
| L | 8 | 16k | 118.8 / 214.7 ms | 3.35 / 6.03 ms | 172.9 ms | 173.5 ms (1.00) | 173.5 ms (1.00) |

All 24 points of the session: `results/sol_lat/sol_vs_measured.md`.

- **Fetch is within 0–4% of its SoL once the transfer exceeds ~2 ms**, and within 5–15% from ~0.5 ms (the 24 points
  of the session; over the whole plain-run grid, at most 7% and 13%).
- **Below that the candidates' compute dominates**, and it is far from its own SoL: over the whole plain-run grid the
  local hit takes 5–22× its SoL with one user (1.7–7× with eight), so fetch requests of S at 0.5–1k and M at 0.5k sit
  1.7–2.9× above their SoL with the fastest implementation (the same with the faster of the two per-tile
  implementations in the session). Recompute is 1.7–13× above its SoL (1.8–13× at the session's 24 points).

## 6. Where a fetched request's time goes: per-request timelines

`bench/grid.py --timeline N` runs N more isolated requests with a traced copy of the request's graph and records
(globaltimer, mapped to the host clock by a 200-sample calibration, ±0.5 µs):
- graph start and end;
- per layer, the attention's earliest CTA entry, latest CTA exit and last data wait that had to spin;
- every progress step as its publisher recorded it (raw GDAKI: the post kernel's publisher warp, on the GPU clock;
  CPU verbs: the worker thread, on the host clock, and with a relay option also the relay kernel's copies);
- the host's posting, launch and completion times; raw GDAKI's doorbell times.

Timeline tables and figures give per-piece medians of the 20 traced requests per point; the latency tables of §5 give
untraced means. Traced requests differ from the untraced latency by −4.5 … +1.1% (median traced request against the
untraced mean, every mode and point of the session; the two per-tile implementations −3.5 … 0%: traced requests run
slightly faster, since the host waits for the worker to go idle between them; one stamp kernel at each end of the
graph). In runs longer than ~20 ms the GPU-to-host clock mapping drifts, by up to ~16 µs for the two per-tile
implementations and ~18 µs among all modes of the session (L, eight users, 16k: 173 ms), which shifts the split of
their tail by as much.

![Request timelines](figs/sol-timeline.png)

*Median request of 20; M, one user; the local hit and both per-tile implementations from one session
(results/tlfinal). Left: 0.5k history, compute-bound: the data land long before the attention needs them (bars below
each row: each layer's history landing). Middle and right: 4k, transfer-bound: start and end.*

![Time split against SoL](figs/sol-gaps.png)

*Each request split into start (issue → first chunk step landed), transfer (→ last byte landed) and tail (→ output
seen by the host), measured (upper bar: the median traced request, e.g. 198 µs for S 0.5k against the untraced mean of 0.201 ms in §5)
and at SoL (lower bar), in units of the SoL latency. CPU verbs per-tile, one
user.*

### 6.1 Transfer-bound requests (transfer longer than the local hit: S from 4k, M and L from 1k with one user; every point with eight users)

| Piece | Measured (CPU verbs per-tile) | SoL | What it is |
|---|---|---|---|
| start | first chunk step seen landed after 18–51 µs (one user, ≤ 4k) | 8.6–24.5 µs (3.35 µs + the first step's bytes) | the request thread starts posting 2–3 µs after the issue and has posted layer 0 at 6–13 µs; 4 queue pairs share the NIC; the worker's view of the completion (it sees step 0 complete alone and step 1 5–16 µs later) |
| transfer | 49.6 GB/s on transfers of 10 ms or more | 49.68 GB/s | 99.8% of the payload SoL (the metric starts at the first observed step, so it reads high, up to 53 GB/s, on sub-millisecond transfers) |
| last byte | 6–24 µs after the SoL transfer end (one user, ≤ 4k: 6–10 µs for S, 6–15 µs for M, 7–24 µs for L); 0.3–0.5% of the transfer time on transfers of 10 ms or more | – | the start offset, and the transfer at 99.8% of the payload SoL |
| tail | 44–60 µs (one user), 56–140 µs (eight) | 2–6 µs (one user), 5–23 µs (eight) | 4–9 µs with one user and 5–15 µs with eight (34–47 µs at M and L with eight users at 16k, whose steps are 1,024 rows, including the clock drift) until the last layer's attention has consumed the last tile (its last wait for data ends 0.4–0.7 µs after the worker recorded the last completion, 1.1–1.9 µs in the 11–22 ms runs of M and L at 16k, where the mapping of the GPU clock to the host clock drifts; then 4–6 µs of the tile's compute), then the output GEMM, LayerNorms and head (34–48 µs with one user, 46–103 µs with eight; 10+ kernels), then ~4 µs until the host sees the event |

Raw GDAKI starts its transfer later: its first doorbell rings 11–14 µs after the issue (the post graph's launch, then
layer 0 written on the GPU), so with one user up to 4k its first step lands 28–63 µs in and its last byte 21–36 µs
after the SoL transfer end, 12–16 µs after CPU verbs' at 1–4k. Its last layer's attention ends 3–6 µs after the last
byte (CPU verbs per-tile: 4–9 µs; the two last-byte stamps come from different observers, raw GDAKI's publisher warp
on the GPU and CPU verbs' worker thread on the host), and its tail is 42–59 µs with one user.

### 6.2 Compute-bound requests (S 0.5–1k, M 0.5k, one user)

The data land before the attention needs them (no spinning data waits, except layer 0 with raw GDAKI at S 1k, whose
attention spins until 16–19 µs after its start); the request is the candidates' compute plus what the RDMA path adds
to it: 12–23 µs with CPU verbs and 7–19 µs with raw GDAKI. L at 0.5k with one user is compute-bound too, but its
transfer is only 7% shorter than its compute, and the attentions of both implementations spin for data at 7 of the 8
layers (layer 0's last wait for data ends 96 µs after the issue with CPU verbs, 112 µs with raw GDAKI; the ops between
attentions take 0.9 and 1.3 µs per layer longer than the local hit's): +28 and +45 µs. M, one user, 0.5k: local hit
0.571 ms, CPU verbs per-tile 0.593 ms, raw GDAKI per-tile 0.589 ms.

| Where the extra time goes (M, one user, 0.5k; traced medians) | CPU verbs per-tile | Raw GDAKI per-tile |
|---|---|---|
| first attention starts later than in the local hit (56 µs) | +10 µs: posting layer 0 before the launch (the launch returns at 10.0 µs instead of 3.6 µs), then 2.5 µs more from the launch to the graph's first kernel (7.3 vs 4.8 µs; the same without split posting and with a relay kernel; cause not identified) | +4 µs: the post graph's launch before the request graph (the request graph's launch returns at 6.5 µs) |
| each attention | +0.3 µs (23.4 vs 23.1 µs) | +0.3 µs |
| ops between attentions | +0.8 µs per layer (42.2 vs 41.5 µs), with no GPU publisher beside them (as much after the last byte as before it; cause not identified) | +0.9 µs per layer: 1.1 µs while the post kernel's publisher runs (during the transfer), 0.5 µs after it |
| after the last attention | +0.8 µs | +1.0 µs |
| total, traced | +18 µs | +14 µs |

The compute itself (Nsight Systems profile of the local hit, M, one user, 0.5k; compute SoL 0.050 ms):

| Kernels per request | Count | GPU time | Against SoL |
|---|---|---|---|
| attention (FBGEMM Hopper) | 8 | 187 µs | 23 µs each; 8 work tiles (1 user × 4 heads × 2 query blocks) on 132 SMs; SoL 1.25 µs each (HBM-bound) |
| GEMMs (cuBLAS) | 19 | 108 µs | 256-row GEMMs, ~3× their roofline (37 µs at SoL) |
| LayerNorm, element-wise, gather/scatter | 78 | 209 µs | fused away at SoL |
| gaps between kernels | – | 69 µs, 12% of the span | graph launch per kernel |

## 7. The options of the per-tile implementations

Each option of the two per-tile implementations (results.md §3) was measured in one timeline session (results/tlfinal:
S, M, L with 1 and 8 users at 0.5k, 1k, 4k and 16k) and checked bit-exact under a slow producer
(`logs/p4f_check_final.log`). Latency change: the implementation against the variant without the option or with an
alternative in its place (negative = faster; the largest changes listed). Changes within ±0.95%, the tie threshold of
`tools/tl_compare.py`, are ties or marked "noise" (the session has no repeated mode; basic CPU verbs measured twice in
the plain-run campaign differs from itself by at most 0.97%). "Plain-run grid" compares the same two variants on the
small grid of the plain-run campaign (results.md §4.2; tie within 0.46%):

| Option | Mechanism | What it changes in the request (one user, ≤ 4k unless stated) | Latency change |
|---|---|---|---|
| **Split posting**: post layer 0, launch the graph, post the rest | CPU verbs | the graph launch returns 2–20 µs earlier (up to 84 µs at M, one user, 16k) | −1.6% (S, one user, 0.5k) and −1.1% (M, one user, 0.5k); ties elsewhere (within 0.5%) |
| **Progress word in GPU memory** (GDRCopy): the worker stores each layer's progress, tagged with the request's sequence number, into a page of GPU memory mapped into its process, with one aligned 8-byte write-combined store and an `sfence` (stores to the mapping gather in the CPU's write-combining buffer and leave as PCIe writes; the store fence sends them at once); against the one-read relay: a 1-thread relay kernel on a side branch of the request graph copies the worker's progress word from host memory into a device word that the graph resets per request | CPU verbs | no relay hop: the last layer's last data wait ends 0.4–0.7 µs after the worker's last completion instead of 3.1–3.6 µs, and the last attention ends 1.7–3.6 µs sooner after the last byte (transfer-bound requests, up to 16k); no reset node or side branch: the first attention starts 3–6 µs earlier on compute-bound requests (S 0.5–1k, M and L 0.5k); no kernel beside the compute: the ops between attentions take 0.1–0.8 µs per layer longer than the local hit's instead of 0.7–1.7 µs (S 0.5–1k, M 0.5k; L 0.5k: 0.9 instead of 3.5 µs) | −2.9% (L 0.5k), −2.8% (S 0.5k), −2.3% (M 0.5k) and −2.2% (S 1k) with one user; ties elsewhere (within 0.6%); against the flag-and-word relay with split posting (the relay reads a per-layer flag and the word on every poll), −2.3 to −3.3% at the same four. Plain-run grid: faster at 16 of 72 small points, by up to 3.8%, never slower |
| **One-read relay**, an option of the relay: the worker marks a complete layer in its progress word, so the relay reads one word per poll instead of a flag and a word | CPU verbs with a relay kernel | the relay's last publication 2–4 µs after the worker's last completion instead of 5–7 µs; the attention's last data wait ends 3.0–3.7 µs after that completion with either relay | ties at every point (0.0 … +0.4% without split posting, −0.5 … 0.0% with it) |
| split posting and the word in GPU memory: **CPU verbs per-tile**, against the flag-and-word relay without split posting | CPU verbs | – | −4.0% (S 0.5k), −3.8% (L 0.5k), −3.6% (M 0.5k) and −2.8% (S 1k) with one user; ties elsewhere (within 0.4%); against the one-read relay without split posting, −3.2 to −4.1% at the same four. Plain-run grid: faster at 18 of 72 small points, by up to 5.3% |
| **System-scope acquire** of the word (`ld.acquire.sys`, wait mode 4, as run), against a GPU-scope acquire of the same word (`ld.acquire.gpu`, wait mode 5, level t4). The PTX memory model covers a CPU writer only with the system scope; the GPU scope rests on tests ([per-tile-walkthrough.md](per-tile-walkthrough.md) §8) | CPU verbs | nothing measurable: each attention within 0.3 µs on compute-bound requests; the last data wait ends 0.4–0.7 µs after the worker's last completion (GPU scope: 0.4–0.9 µs) | ties at all 24 points (−0.6 … +0.9%). Plain-run grid: faster at 2 of 72 small points (by up to 1.2%, S, one user, 0.5k), slower at 1 (by 1.0%, S, two users, 2k) |
| **Exclusive queue pairs and a publisher warp**: DOCA EXCLUSIVE mode per queue pair (no locks or atomics), no slot availability check, a warp that publishes each layer as soon as it is posted | raw GDAKI | posting a layer: 2.7–3.0 µs instead of 6.7–8.5 µs; first step published at 49–50 µs instead of 82–83 µs (M), 34–38 instead of 38–42 µs (S), 70–71 instead of 88 µs (L) | −1.8% (M, one user, 0.5k) and −1.0% (S, one user, 1k); −0.4 to −0.7% (noise) at S 4k, M 1k and L 0.5k with one user and S 0.5k and 1k with eight; ties elsewhere |
| **Post graph**: the post kernel in its own two-node graph (bump a request counter, post), launched with `cudaGraphLaunch` from C++ on its own stream just before the request graph; sequence-tagged progress words, nothing reset by the request graph | raw GDAKI | first doorbell at 11–14 µs instead of 17–21 µs; first step 6–10 µs earlier | −2.1% (L 0.5k) and −1.3% (M 0.5k) with one user; −0.6 to −0.8% (noise) at S 0.5k and 1k; ties elsewhere, never slower |
| both: **raw GDAKI per-tile** | raw GDAKI | – | −3.1% (M 0.5k), −2.5% (L 0.5k) and −1.8% (S 1k) with one user; ties elsewhere, never slower. Plain-run grid: faster at 23 of 72 small points, by up to 3.4% |
| Cached progress in the attention's tile check (skip the load and fence for covered tiles; part of both implementations), against reloading it at every tile | CPU verbs (measured) | – | ties everywhere (within 0.5%) |
| **Direct progress**: the attention polls the worker's progress word in host memory over PCIe with the same wait (wait mode 4, system-scope acquire) instead of the word in GPU memory; no relay kernel | CPU verbs | each attention 3.5–4.6 µs longer at S 0.5–1k and M 0.5k with one user and 14 µs longer at L 0.5k (38 vs 24 µs), where none of its attentions waits for data (with the word in GPU memory, an attention takes as long as the local hit's there, within 0.5 µs): every load of the word crosses PCIe to host memory | direct progress is slower at 14 of 24 points, by up to 14.3% (L, one user, 0.5k) and 9.6% (S, 8 users, 0.5k). Not used |
| The post kernel launched from Python before the request graph, instead of the post graph launched from C++ | raw GDAKI | the Python launch (stream context, argument checks) takes 12–15 µs, as long as the graph launch it stands in for | no gain (+2.9% to −1.3% against the post kernel inside the request graph; results/tl5) |
| A resident (persistent) post kernel | raw GDAKI | – | not usable here: graph capture and the caching allocator's releases synchronize the whole device, which never completes while a kernel stays resident |

**The two per-tile implementations compared** (same session): raw GDAKI per-tile is faster than CPU verbs per-tile
at S 0.5k and 1k with one user (by 2.2% and 2.5%), slower at L 0.5k, S 4k and M 1k with one user and at S 0.5k with
eight (by 2.3%, 1.9%, 1.6% and 1.0%), and within ±0.9% at the other 18 points (M 0.5k with one user: 0.7% faster).
On the plain-run grid (results.md §4.2): faster at 4 of 214 points (by up to 2.5%, S, two users, 0.5k), tie at 181,
slower at 29 (by up to 4.5%, S, one user, 1.5k).

## 8. What is left

**RDMA side** (the first two items are measured gaps; the others are each estimated at 1–3 µs per request, so ≤ 1%
beyond ~0.3 ms):
- raw GDAKI's first doorbell rings 11–14 µs after the issue (the post graph's launch and posting layer 0 on the
  GPU), while CPU verbs starts posting at 2–3 µs: raw GDAKI's last byte lands 12–16 µs after CPU verbs' on
  single-user requests of 1–4k, up to 4.5% of their latency (S at 1.5–4k);
- for compute-bound requests, launching the graph before posting anything (CPU verbs): with layer 0 posted first,
  CPU verbs per-tile's graph launch returns 6–8 µs after the local hit's (S 0.5–1k, M and L 0.5k with one user;
  3.5–5 µs of it posting layer 0), and the graph's first kernel follows the launch 2–3 µs later than the local hit's
  (also without split posting; cause not identified);
- fewer completions: one per step and queue pair instead of one per read;
- spreading each step over all queue pairs when a step has fewer chunks than queue pairs (one user): the first step
  and the last ones would land half a step earlier.

**Not RDMA** (would also speed up recompute, so they belong to a general optimization of both strategies):
- an attention kernel that splits the keys across CTAs when there are few queries (decode-style): fetch's attention
  runs 8 work tiles on 132 SMs with one user and is ~19× its roofline (M, 0.5k);
- fused GEMM prologues and epilogues (the 78 LayerNorm, element-wise and gather kernels: ~37% of the local hit);
- fewer, larger kernels for the 44–140 µs tail after the last byte.

For the break-even and serving capacity the limit is NIC bandwidth against compute: at SoL fetch only wins beyond
~33k history (M), and recompute's distance from its SoL, not RDMA, is what separates the measured break-even from
that point.

## Appendix: data and reproduction

| Data | Content |
|---|---|
| `results/tlfinal` | one timeline session (extension and attention builds `build/ext_v20` and `build/attn_v6`; in the allocation and on the GPU/NIC pair of the plain-run campaign): recompute and local hit, the two per-tile implementations (CPU verbs `verbs.t4s.tile`, raw GDAKI `raw.pl.tile`) and each of their options (`verbs.t4.tile` with the GPU-scope acquire, `verbs.g4s.tile` without split posting, `verbs.t2.tile` and `verbs.sp.tile` with the one-read or the flag-and-word relay kernel instead of the word in GPU memory, `verbs.rl.tile` and `verbs.t.tile` the same without split posting, `verbs.t3.tile` with direct progress, `verbs.t4sr.tile` with the progress reloaded at every tile, `raw.t.tile` without exclusive queue pairs, publisher warp and post graph, `raw.t2.tile` without the post graph) |
| `results/tl5` | the post kernel launched from Python before the request graph (mode `raw.pl.tile` there, a different implementation from results/tlfinal's; compared with that session's `raw.t2.tile`) |
| `logs/p4f_check_final.log` | the slow-producer check of both per-tile implementations and of every option of §7 (`tools/p4f_check.sh`; 42 runs, 108 checks, all passing) |
| `logs/p4g_check_v20.log` | CPU verbs per-tile with the system- and with the GPU-scope acquire, without posting delay: 2,000 requests per cell at four cells, outputs bit-identical (`tools/p4g_check.sh`) |
| `results/p2final` | the plain-run campaign of results.md §4 (whole grid, one GPU/NIC pair; the SoL-ratio figure) |
| `results/sol_lat` | `ib_read_lat`, host–GPU ping-pong and graph launch latency, Nsight Systems kernel breakdown, SoL tables (`sol_vs_measured.md`, `serving_sol.md`) |

```bash
# from the study folder; TL_OUT must be absolute (tl_grid.sh changes to the POC directory). tools/final_campaign.sh
# runs the session and the slow-producer check in the allocation and on the GPU/NIC pair of the plain-run campaign
TL_OUT=$PWD/results/tlfinal tools/tl_grid.sh JOB "recompute verbs.t4s.tile raw.pl.tile verbs.t4.tile verbs.g4s.tile verbs.t2.tile verbs.t3.tile verbs.t4sr.tile verbs.t.tile verbs.sp.tile verbs.rl.tile raw.t.tile raw.t2.tile"
tools/p4f_check.sh JOB > logs/p4f_check_final.log                          # slow-producer check
tools/p4g_check.sh JOB > logs/p4g_check_v20.log                            # CPU verbs per-tile without posting delay
python3 tools/tl_report.py results/tlfinal                                 # per-request split vs SoL
python3 tools/tl_compare.py results/tlfinal verbs.t4s.tile:verbs.g4s.tile verbs.t4s.tile:verbs.t2.tile verbs.t4s.tile:verbs.sp.tile verbs.t4s.tile:verbs.t.tile verbs.t4s.tile:verbs.rl.tile verbs.t4s.tile:verbs.t4.tile verbs.t4s.tile:verbs.t4sr.tile verbs.t3.tile:verbs.t4s.tile verbs.t2.tile:verbs.t.tile verbs.sp.tile:verbs.t.tile verbs.rl.tile:verbs.t.tile raw.t2.tile:raw.t.tile raw.pl.tile:raw.t2.tile raw.pl.tile:raw.t.tile raw.pl.tile:verbs.t4s.tile   # §7
python3 tools/tl_compare.py results/tl5 raw.pl.tile:raw.t2.tile           # post kernel launched from Python
python3 tools/sol.py vs results/tlfinal verbs.t4s.tile,raw.pl.tile         # results/sol_lat/sol_vs_measured.md
python3 tools/sol.py serving_md results/p5x                                # results/sol_lat/serving_sol.md
python3 tools/p2f_prep.py results/p2final work/p2final                     # views read by sol.py grid and sol_figs.py
python3 tools/sol.py ops M 1 1024; python3 tools/sol.py grid work/p2final/compare; python3 tools/sol.py serving   # SoL model
python tools/sol_figs.py docs/figs work/p2final/compare                    # figures (container)
```

Mode names are `transport.level.variant` as in `tools/p2t_grid.sh` and `tools/tl_grid.sh` (levels `sp`, `rl` and `t3`
exist only in `tl_grid.sh`): level `t` = every option of results.md §3 that is not specific to the final per-tile
implementations (spinning worker and inline posting; zero-copy descriptor and side-branch posting; adaptive contexts;
on raw GDAKI per-tile, batched warp-parallel WQE posting), with the flag-and-word relay on CPU verbs per-tile; `t4s` =
`t` plus split posting and the progress word in GPU memory, read with a system-scope acquire (CPU verbs per-tile);
`t4` = `t4s` with a GPU-scope acquire; `g4s` = `t4s` without split posting; `t4sr` = `t4s` with the progress reloaded
at every tile; `t2` = `t` plus split posting and the one-read relay (CPU verbs) or exclusive queue pairs and the
publisher warp (raw GDAKI); `pl` = raw GDAKI's `t2` plus the post graph; `sp` and `rl` = `t` plus split posting or the
one-read relay alone; `t3` = `t` plus split posting with direct progress.
