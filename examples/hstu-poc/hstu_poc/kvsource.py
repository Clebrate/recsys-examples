"""Where a request's cached history K/V comes from. Every source exposes the same hooks, called by the model
inside one CUDA graph per cell:
    setup(batch)      allocate / plan for this batch shape (outside the graph)
    kv(layer)         (K, V) views [>= total_k, heads, head_dim] of the local GPU buffers
    start()           at request start: begin moving every layer's history (post gets, issue copies, ...)
    before_attn(l)    right before layer l's attention: wait until layer l's history has arrived
    end()             after the last layer (join side streams, ...)
Local GPU buffer layout: [layer][K|V][total_k][heads][head_dim]; user u's history occupies rows
[k_off[u], k_off[u] + L_u) of each block, so one user's history in one layer is two contiguous ranges.
"""
import os

import torch

from .model import Batch, Config


def side_stream(device=None):
    """A stream for a graph's side branch. PyTorch hands out streams round-robin from a pool of 32 per priority, and
    torch.cuda.graph captures on one stream of the default-priority pool: a side stream from that pool can be the
    capturing stream itself after enough allocations, which captures the side branch inline (a spinning publisher then
    runs before the compute instead of beside it). The high-priority pool never holds the capturing stream."""
    return torch.cuda.Stream(device=device, priority=-1)


class LocalKV:
    """Local GPU-memory hit: the history is already in GPU memory (moves nothing)."""
    name = "local"

    def __init__(self, cfg: Config, device="cuda", local_buf=None):
        self.cfg, self.dev = cfg, torch.device(device)
        self.local_buf = local_buf      # carve buffers from here when given (a transport's registered window)

    def alloc(self, nbytes):
        if self.local_buf is not None:
            if nbytes > self.local_buf.numel():
                raise torch.cuda.OutOfMemoryError(f"local window {self.local_buf.numel() / 1e9:.1f} GB < {nbytes / 1e9:.1f} GB")
            return self.local_buf[:nbytes]
        return torch.empty(nbytes, dtype=torch.uint8, device=self.dev)

    def setup(self, b: Batch):
        cfg = self.cfg
        self.b = b
        self.blk = b.total_k * cfg.hd * 2                     # bytes of one K (or V) block
        self.buf = self.alloc(cfg.layers * 2 * self.blk)
        self.views = []
        for l in range(cfg.layers):
            k = self.buf[(2 * l) * self.blk:(2 * l + 1) * self.blk].view(cfg.dtype).view(b.total_k, cfg.heads, cfg.head_dim)
            v = self.buf[(2 * l + 1) * self.blk:(2 * l + 2) * self.blk].view(cfg.dtype).view(b.total_k, cfg.heads, cfg.head_dim)
            self.views.append((k, v))
        self.views[0][0].normal_(0, 0.5)
        for l in range(cfg.layers):        # any finite values will do for timing
            for t in self.views[l]:
                t.copy_(self.views[0][0])

    def kv(self, l):
        return self.views[l]

    def start(self):
        pass

    def before_attn(self, l):
        pass

    def end(self):
        pass

    def bytes_moved(self):
        return 0

    def release(self):
        self.views, self.buf = None, None


class H2DKV(LocalKV):
    """Local host memory -> GPU with copy engines: per user and layer, 2 cudaMemcpyAsync (K, V) on a copy stream
    issued at request start, one event per layer; the compute stream waits on layer l's event."""
    name = "h2d"

    def setup(self, b: Batch):
        super().setup(b)
        cfg = self.cfg
        tok = cfg.hd * 2
        # host store: per user a slot [layer][K|V][L_u] tokens (users at distinct offsets, like distinct users)
        self.slot = [cfg.layers * 2 * L * tok for L in b.hist]
        self.host = torch.empty(sum(self.slot), dtype=torch.uint8, pin_memory=True)
        self.host.view(cfg.dtype)[: min(self.host.numel() // 2, 1 << 24)].normal_(0, 0.5)
        self.copy_stream = side_stream(self.dev)
        self.events = [torch.cuda.Event() for _ in range(cfg.layers)]
        self.plan = []                     # per layer: list of (dst view, src view)
        base = 0
        offs = []
        for s in self.slot:
            offs.append(base)
            base += s
        for l in range(cfg.layers):
            ops = []
            for u, L in enumerate(b.hist):
                if L == 0:
                    continue
                for kv in range(2):
                    src = self.host[offs[u] + (2 * l + kv) * L * tok: offs[u] + (2 * l + kv + 1) * L * tok]
                    dst = self.buf[(2 * l + kv) * self.blk + b.k_off[u] * tok:(2 * l + kv) * self.blk + (b.k_off[u] + L) * tok]
                    ops.append((dst, src))
            self.plan.append(ops)

    def start(self):
        main = torch.cuda.current_stream()
        self.copy_stream.wait_stream(main)
        with torch.cuda.stream(self.copy_stream):
            for l, ops in enumerate(self.plan):
                for dst, src in ops:
                    dst.copy_(src, non_blocking=True)
                self.events[l].record(self.copy_stream)

    def before_attn(self, l):
        torch.cuda.current_stream().wait_event(self.events[l])

    def end(self):
        torch.cuda.current_stream().wait_stream(self.copy_stream)

    def bytes_moved(self):
        return sum(self.b.hist) * self.cfg.layers * self.cfg.kv_tok_bytes

    def release(self):
        super().release()
        self.host, self.plan = None, None


class P4:
    """P4 wait variants for the remote sources (study doc §5.4):
      5a     stock FBGEMM kernel; a 1-thread wait kernel before each layer's attention (the default)
      copy   the copied kernel (attn/hstu_hopper) with the same 5'a waits: shows the copy itself costs nothing
      pdl    copied kernel launched with programmatic dependent launch right after the wait kernel, which triggers
             it on entry: the attention prologue overlaps the wait; griddepcontrol.wait before the first K/V load
      fused  no wait kernels: a 1-thread poller on a side stream publishes per-layer ready words (GIN/raw: waits on
             the tickets; CPU verbs: relays the CPU's host flags); the copied kernel's producer warp spins on its
             layer's word before the first K/V load (variant (i))
      pdl_early  early CTA release: a 1-thread kernel triggers the dependent launch and exits at once (its CTA and SM
             are free immediately); the copied kernel, launched with PDL, needs no griddepcontrol.wait (everything it
             reads from earlier kernels completed before the trigger kernel started) and takes the data dependency
             itself, spinning on its layer's ready word like fused
    slow_ns > 0 delays posting (a slow producer) to prove that the waits really wait."""
    p4 = "5a"
    slow_ns = 0
    attn_fn = None

    def p4_init(self, mode="5a", slow_ns=0):
        self.p4, self.slow_ns = mode, slow_ns
        self.ready = torch.zeros(self.cfg.layers, dtype=torch.int32, device=self.dev)
        if not hasattr(self, "seq_dev"):
            self.seq_dev = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self.p4_side = side_stream(self.dev)
        self.attn_fn = None if mode == "5a" else self._p4_attn
        if mode == "tile":        # per-tile waits: chunks landed per layer, zeroed at each request's start
            self.tsteps = torch.zeros(self.cfg.layers, dtype=torch.int32, device=self.dev)
        if mode == "pdl_early":   # a flag word that is always set: the trigger kernel passes its check and exits
            self._sat = torch.full((self.cfg.layers,), 2**31 - 1, dtype=torch.int32, device=self.dev)
            self._sat_seq = torch.zeros(1, dtype=torch.int32, device=self.dev)
        return self

    @property
    def fused_like(self):
        return self.p4 in ("fused", "pdl_early", "tile")

    def _p4_attn(self, l, q, K, V, b, model):
        from .attn_ext import hstu_fwd
        args = (q, K, V, b.cu_q, b.cu_k, b.max_q, b.max_k, model.cfg.max_len, b.num_targets, model.alpha)
        tr = model.attn_trace.data_ptr() + 32 * l if model.attn_trace is not None else 0
        if self.p4 == "fused":
            return hstu_fwd(*args, kv_ready=self.ready.data_ptr() + 4 * l, kv_seq=self.seq_dev.data_ptr(), mode=1, trace=tr)
        if self.p4 == "tile":
            # HPOC_TILE_RELOAD=1: reload the progress word before every K tile (before attn_v4: no cached progress)
            reload = 0x80 if os.environ.get("HPOC_TILE_RELOAD", "0") == "1" else 0
            if getattr(self, "pre_launch", 0) == 3:   # raw GDAKI single stream: the attention checks the CQEs itself
                nq = self.r.nqp()                     # kv_ready: this layer's CQE watch words [steps][nqp]
                return hstu_fwd(*args, kv_ready=self.tickets_t.data_ptr() + 8 * l * self.tile_steps * nq,
                                mode=6 | reload | (self.tile_rows << 8) | (nq << 24), trace=tr)
            if getattr(self, "pre_launch", 0):      # raw GDAKI v3: sequence-tagged progress in device memory
                return hstu_fwd(*args, kv_ready=self.prog.data_ptr() + 8 * l, kv_seq=self.seq_dev.data_ptr(),
                                mode=5 | reload | (self.tile_rows << 8), trace=tr)
            if getattr(self, "gdr", 0):             # CPU verbs v4: the worker's progress word in GPU memory (GDRCopy)
                return hstu_fwd(*args, kv_ready=self.v.progress_gdr_ptr() + 8 * l, kv_seq=self.seq_dev.data_ptr(),
                                mode=(4 if self.gdr == 2 else 5) | reload | (self.tile_rows << 8), trace=tr)
            if getattr(self, "direct", 0):          # CPU verbs v3: the worker's host-mapped progress word
                return hstu_fwd(*args, kv_ready=self.v.progress_ptr() + 8 * l, kv_seq=self.seq_dev.data_ptr(),
                                mode=4 | reload | (self.tile_rows << 8), trace=tr)
            return hstu_fwd(*args, kv_ready=self.tsteps.data_ptr() + 4 * l, kv_seq=self.seq_dev.data_ptr(),
                            mode=3 | reload | (self.tile_rows << 8), trace=tr)
        if self.p4 == "pdl_early":
            self.E.wait_flags_seq(self._sat.data_ptr(), 0, self._sat_seq)    # trigger dependents, exit at once
            return hstu_fwd(*args, kv_ready=self.ready.data_ptr() + 4 * l, kv_seq=self.seq_dev.data_ptr(), mode=1,
                            pdl=True, trace=tr)
        self.before_attn(l)
        if self.p4 == "pdl":
            return hstu_fwd(*args, mode=2, pdl=True, trace=tr)
        return hstu_fwd(*args, trace=tr)

    # timeline (optional, bench/grid.py --timeline): publisher trace (kvutil.h layout) and per-layer wait-kernel stamps
    trace = False
    tr_pub = None
    tr_wait = None

    def trace_on(self, E):
        self.trace = True
        self.tr_pub = torch.zeros(int(E.trace_words()), dtype=torch.int64, device=self.dev)
        self.tr_wait = torch.zeros(self.cfg.layers, dtype=torch.int64, device=self.dev)

    def trace_reset(self):
        if self.trace and not getattr(self, "_pre", False):   # a pre-launched post kernel resets its own header
            self.tr_pub[:130].zero_()
            self.tr_wait.zero_()

    def _tr(self):
        return self.tr_pub if self.trace else None

    def _tw(self):
        return self.tr_wait if self.trace else None

    def p4_fork(self, launch):
        main = torch.cuda.current_stream()
        assert self.p4_side != main, "side branch on the capturing stream: it would run inline"
        self.p4_side.wait_stream(main)
        with torch.cuda.stream(self.p4_side):
            launch()

    def p4_join(self):
        if self.fused_like or getattr(self, "side_post", False):
            torch.cuda.current_stream().wait_stream(self.p4_side)


class RemoteKV(LocalKV, P4):
    """History in a remote store's memory (one slot per user: [layer][K|V][slot_len][heads][head_dim]).
    Subclasses move it with a transport; this class builds the transfer plan. Users are distinct per request
    and rotate over `variants` user sets between requests (production-like scattered reads)."""
    variants = 8

    base = 0               # byte offset of this source's buffers inside the transport window (P5 regions)
    post_outside = False   # P5: the transfer is posted by post() outside the compute graph (fetch at admission)
    # GDAKI latency options (no effect for CPU verbs):
    zc = False             # zero-copy request descriptor: the post kernel reads the request's table index from pinned
                           # host memory written by the CPU (no per-request device copy of the segment table)
    side_post = False      # the post kernel runs on a side branch of the graph, so the compute starts at once; the
                           # main stream joins it before layer 0's wait (5a/pdl) or only at the end (fused-like)

    def __init__(self, cfg, local_buf, pool_bytes, device="cuda", seed=7):
        super().__init__(cfg, device, local_buf)
        self.pool_bytes = pool_bytes
        self.rng = __import__("numpy").random.default_rng(seed)

    def alloc(self, nbytes):
        if self.base + nbytes > self.local_buf.numel():
            raise torch.cuda.OutOfMemoryError(f"local window {self.local_buf.numel() / 1e9:.1f} GB < {(self.base + nbytes) / 1e9:.1f} GB")
        return self.local_buf[self.base:self.base + nbytes]

    def setup(self, b: Batch):
        cfg = self.cfg
        self.b = b
        self.blk = b.total_k * cfg.hd * 2
        self.buf = self.alloc(cfg.layers * 2 * self.blk)
        self.views = []
        for l in range(cfg.layers):
            k = self.buf[(2 * l) * self.blk:(2 * l + 1) * self.blk].view(cfg.dtype).view(b.total_k, cfg.heads, cfg.head_dim)
            v = self.buf[(2 * l + 1) * self.blk:(2 * l + 2) * self.blk].view(cfg.dtype).view(b.total_k, cfg.heads, cfg.head_dim)
            self.views.append((k, v))
        tok = cfg.hd * 2
        slot_len = max(b.hist)
        slot = cfg.layers * 2 * slot_len * tok
        n_users = self.pool_bytes // max(slot, 1)
        if n_users < b.B:
            raise torch.cuda.OutOfMemoryError(f"store pool holds {n_users} users of {slot / 2**20:.0f} MiB < B={b.B}")
        self.tables, self.checks = [], []
        for _ in range(self.variants):
            users = self.rng.choice(n_users, size=b.B, replace=False)
            segs, rows, lp = [], [], [0]
            for l in range(cfg.layers):
                for u, L in enumerate(b.hist):
                    if L == 0:
                        continue
                    for kv in range(2):
                        remote = int(users[u]) * slot + (2 * l + kv) * slot_len * tok
                        local = self.base + (2 * l + kv) * self.blk + b.k_off[u] * tok
                        segs.append([remote, local, L * tok, int(users[u])])
                        rows.append([local, L * tok, 0, remote // 8])     # store pattern is by word offset
                lp.append(len(segs))
            self.tables.append(torch.tensor(segs, dtype=torch.int64))
            self.checks.append(torch.tensor(rows, dtype=torch.int64))
        self.layer_ptr_cpu = torch.tensor(lp, dtype=torch.int32)
        self.cur = 0
        # P5 sampled data check: per variant, the last layer's rows (it lands last) of up to 8 of its segments,
        # first 256 KiB of each
        nl = lp[-1] - lp[-2]
        self._samples = []
        for rows in self.checks:
            last = rows[len(rows) - nl:]
            idx = torch.linspace(0, len(last) - 1, steps=min(8, len(last))).round().long()
            t = last[idx].clone()
            t[:, 1] = torch.clamp(t[:, 1], max=256 << 10)
            self._samples.append(t.to(self.dev))

    def sample_rows(self):
        """Rows for a sampled data check of the current request (see setup)."""
        return self._samples[self.cur]

    tile_rows = 0
    max_tile_wrs = 2048   # per request: keeps the reads within the send and completion queues

    def _tile_setup(self, b):
        """Per-tile waits: chunk rows (>= 128, sized so a request posts at most max_tile_wrs reads) and steps."""
        L = max(b.hist)
        rows = max(int(os.environ.get("HPOC_TILE_ROWS", 128)), -(-self.cfg.layers * 2 * b.B * L // self.max_tile_wrs))
        self.tile_rows = -(-rows // 64) * 64
        self.tile_bytes = self.tile_rows * self.cfg.hd * 2
        self.tile_steps = -(-L // self.tile_rows)

    def _zc_setup(self):
        self.nseg = int(self.tables[0].shape[0])
        self.segs_all = torch.cat([t.to(self.dev) for t in self.tables]).contiguous()
        self.var_host = torch.zeros(1, dtype=torch.int32).pin_memory()
        self.var_np = self.var_host.numpy()

    def _select(self, i):
        """Per request (outside the graph): pick the user set; zero-copy = one store into pinned memory."""
        self.cur = i % self.variants
        if self.zc:
            self.var_np[0] = self.cur
        else:
            self.segs.copy_(self.dev_tables[self.cur], non_blocking=True)

    def _gdaki_start(self):
        """start() of the GDAKI sources (raw, GIN): post every get, plus the fused-like poller. Per-tile waits: the
        post kernel itself publishes the chunks landed (it polls until the request has landed), so it always runs on
        a side branch."""
        side_post = self.side_post or self.p4 == "tile"
        if self.slow_ns and not side_post:
            self.E.spin(self.slow_ns)
        if self.fused_like:
            self.E.seq_inc(self.seq_dev)
        if self.p4 == "tile":
            self.tsteps.zero_()          # chunks landed per layer, published by the post kernel
        if self.post_outside:
            assert self.p4 != "tile", "per-tile waits are not supported with posting outside the graph (serving)"
            if self.fused_like:
                self.p4_fork(self._poll)
            return
        if side_post:
            def side():
                if self.slow_ns:
                    self.E.spin(self.slow_ns)   # a slow producer delays the post only; the compute runs ahead
                self.post()
                if self.fused_like:
                    self._poll()
                else:
                    self._post_ev.record()
            self.p4_fork(side)
        else:
            self.post()
            if self.fused_like:
                self.p4_fork(self._poll)

    def _side_join(self, l):
        if self.side_post and l == 0 and not self.fused_like and not self.post_outside:
            torch.cuda.current_stream().wait_event(self._post_ev)   # tickets exist before the first wait reads them

    def bytes_moved(self):
        return sum(self.b.hist) * self.cfg.layers * self.cfg.kv_tok_bytes

    def check(self, ext, seed):
        """Data check of the last request's history rows against the store pattern (mismatched words)."""
        rows = self.checks[self.cur].to(self.dev)
        bad = torch.zeros(1, dtype=torch.int64, device=self.dev)
        ext.check_pattern_gpu(self.local_buf, rows, seed, bad)
        return int(bad.item())

    def release(self):
        self.views, self.buf, self.tables, self.checks = None, None, None, None


class GinKVSource(RemoteKV):
    """GIN (GDAKI or Proxy, by NCCL_GIN_TYPE), 5'a: a post kernel at request start issues every get and stores
    per-layer tickets; a 1-thread wait kernel before each layer's attention."""
    name = "gin"

    adapt_ctx = False   # use only as many contexts as a layer has segments (no flush/wait on empty contexts)

    def __init__(self, cfg, gin, ext, peer, pool_bytes, n_ctx=2, device="cuda"):
        super().__init__(cfg, gin.local(), pool_bytes, device)
        self.g, self.E, self.peer, self.n_ctx = gin, ext, peer, n_ctx

    def setup(self, b):
        super().setup(b)
        self.segs = self.tables[0].to(self.dev)
        self.dev_tables = [t.to(self.dev) for t in self.tables]
        self.lp = self.layer_ptr_cpu.to(self.dev)
        self.tickets = torch.zeros(self.cfg.layers * self.n_ctx, 2, dtype=torch.int64, device=self.dev)
        per_layer = int(self.layer_ptr_cpu[1] - self.layer_ptr_cpu[0])
        self.nc = min(self.n_ctx, max(per_layer, 1)) if self.adapt_ctx else self.n_ctx
        self._post_ev = torch.cuda.Event()
        if self.zc:
            self._zc_setup()
        if self.p4 == "tile":
            self._tile_setup(b)
            self.tickets_t = torch.zeros(self.cfg.layers * self.tile_steps * self.nc, 2, dtype=torch.int64,
                                         device=self.dev)

    def pre_replay(self, i):
        self._select(i)

    def start(self):
        self._gdaki_start()

    def _poll(self):
        if self.p4 != "tile":   # tile: the post kernel itself publishes the progress
            self.g.poll(self.tickets, self.cfg.layers, 0, self.nc, self.seq_dev, self.ready)

    def post(self):
        if self.p4 == "tile":
            kw = dict(var=self.var_host, var_stride=self.nseg) if self.zc else {}
            self.g.post_gets_tiled(self.segs_all if self.zc else self.segs, self.lp, self.tickets_t, self.peer, 0,
                                   self.nc, self.tile_steps, self.tile_bytes, self.tsteps, **kw)
        elif self.zc:
            self.g.post_gets(self.segs_all, self.lp, self.tickets, self.peer, ctx0=0, n_ctx=self.nc,
                             var=self.var_host, var_stride=self.nseg)
        else:
            self.g.post_gets(self.segs, self.lp, self.tickets, self.peer, ctx0=0, n_ctx=self.nc)

    def before_attn(self, l):
        self._side_join(l)
        self.g.wait_layer(self.tickets, l, 0, self.nc)

    def end(self):
        self.p4_join()


class VerbsKVSource(RemoteKV):
    """CPU verbs, 5' for CPU verbs: the CPU posts every read before the request's graph launches; its worker
    thread polls the CQ and stores seq into flags[l] per completed layer; the graph's first kernel increments
    the device-side seq and each layer's attention waits for flags[l] >= seq (1-thread spin kernel)."""
    name = "verbs"

    def __init__(self, cfg, verbs, ext, pool_bytes, device="cuda"):
        super().__init__(cfg, verbs.local(), pool_bytes, device)
        self.v, self.E = verbs, ext
        self.seq_dev = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self.seq = 0
        self.flags = verbs.flags_ptr()
        if self.gdr:
            verbs.enable_gdr_progress()     # once per engine: maps its GPU progress page for the worker

    _engine_seq = {}   # id(engine) -> last seq posted: the worker's flags hold the last finished seq of ANY source

    def setup(self, b):
        super().setup(b)
        self.v.wait_idle()
        if self.p4 == "tile":
            self._tile_setup(b)
        # continue the engine's sequence, so this source's waits (flags[l] >= seq) cannot pass on an earlier
        # source's larger flags (that let a new cell's first requests run before their data had landed)
        self.seq = VerbsKVSource._engine_seq.get(id(self.v), 0)
        self.seq_dev.fill_(self.seq)

    def pre_replay(self, i):
        self.cur = i % self.variants
        self.seq += 1
        VerbsKVSource._engine_seq[id(self.v)] = self.seq
        if not self.post_after_launch:
            self._post_now()

    post_after_launch = False   # slow-producer check: the caller launches the graph, then calls post_now()
    # per-tile options (HPOC_SPLIT_POST=n: post the first n layers before the graph launch, the rest right after it
    # (post_replay); HPOC_RELAY=2: relay kernel v2, one PCIe read per poll)
    split_post = int(os.environ.get("HPOC_SPLIT_POST", 0))
    relay_v = int(os.environ.get("HPOC_RELAY", 1))
    # HPOC_DIRECT=1 (per-tile v3): the attention reads the worker's progress word (host-mapped, seq-tagged) directly:
    # no relay kernel, no side branch, no per-request reset of the device progress words (attention wait mode 4)
    direct = int(os.environ.get("HPOC_DIRECT", 0))
    # HPOC_GDR=1 (per-tile v4): the worker also stores the same seq-tagged progress words into GPU memory through a
    # GDRCopy mapping (VerbsKV.enable_gdr_progress) and the attention polls them there (wait mode 5, gpu-scope acquire,
    # as raw GDAKI v3): no relay kernel, no side branch, no per-request reset. HPOC_GDR=2: the same word read with a
    # system-scope acquire, the scope the PTX memory model gives a CPU writer: wait mode 4, whose code (the direct
    # wait's ld.acquire.sys of a 64-bit seq-tagged word) does not depend on where the word lives. Neither needs an
    # attention kernel change
    gdr = int(os.environ.get("HPOC_GDR", 0))
    # split posting only for graph replays: an eager forward can block the host inside (a host sync before a later
    # layer's launch) before post_replay() posts that layer, so eager runs (warm-up) post everything up front. The
    # caller sets eager = False once the request's graph is captured.
    eager = True

    def post_replay(self, i):
        if self.p4 == "tile" and self.split_post:
            self.v.post_rest()

    def post_now(self):
        self._post_now()

    def _post_now(self):
        if self.p4 == "tile":
            self.v.post_reads_tiled(self.tables[self.cur], self.layer_ptr_cpu, self.seq, self.tile_bytes,
                                    first_layers=0 if self.eager else self.split_post)
        else:
            self.v.post_reads(self.tables[self.cur], self.layer_ptr_cpu, self.seq)

    def start(self):
        self.E.seq_inc(self.seq_dev)
        if self.p4 == "tile" and (self.direct or self.gdr):
            return
        if self.p4 == "tile":
            self.tsteps.zero_()
            self.p4_fork(lambda: self.E.relay_tiles(self.v.progress_ptr(), self.flags, self.cfg.layers, self.seq_dev,
                                                    self.tsteps, trace=self._tr(), version=self.relay_v))
        elif self.fused_like:
            self.p4_fork(lambda: self.E.relay_flags(self.flags, self.cfg.layers, self.seq_dev, self.ready,
                                                    trace=self._tr()))

    def before_attn(self, l):
        self.E.wait_flags_seq(self.flags, l, self.seq_dev, stamp=self._tw())

    def end(self):
        if not (self.p4 == "tile" and (self.direct or self.gdr)):
            self.p4_join()

    def release(self):
        self.v.wait_idle()
        super().release()


class RawGdakiSource(RemoteKV):
    # per-tile post kernel version (HPOC_RAW_POST=2: exclusive QP ownership + publisher warp, raw_post_tiled2_kernel)
    raw_post_v = int(os.environ.get("HPOC_RAW_POST", 1))
    # per-tile v3 (HPOC_RAW_PRELAUNCH=1): the v2 post kernel is launched by the host right before the graph launch, on
    # its own stream (no graph launch before the first doorbell), and publishes sequence-tagged 64-bit progress words
    # that the graph never resets (attention wait mode 5)
    # HPOC_RAW_PRELAUNCH=2 (single stream): the same request (posting warps + publisher warp, sequence-tagged words) as
    # the request graph's first node, on the graph's one stream. The post kernel triggers the programmatic dependent
    # launch on entry; the next node is a 1-thread bridge launched with programmatic stream serialization that bumps the
    # attention's request counter and never waits, and the forward's kernels depend on the bridge only, so they run
    # while the post kernel keeps posting and publishing. No side stream, no second graph launch. (Measured: the GPU
    # starts the kernel after the bridge only once the post kernel has completed, so the forward waits for the transfer.)
    # HPOC_RAW_PRELAUNCH=3 (single stream, no publisher): a short post kernel as the graph's first node posts every layer
    # from a plan built at setup (_sf_plan: each user set's reads per QP in posting order) and rings each QP once; after
    # capture, graph_fixup() gives the forward's first kernel a programmatic edge from it, so that kernel runs while the
    # post kernel posts (the forward's second kernel starts once the post kernel has completed). The post kernel writes,
    # per (layer, step, QP), the completion entry to watch, and the attention checks the NIC's completion entries itself
    # (wait mode 6). No kernel stays resident beside the forward. Best with HPOC_RAW_GDRIDX=1 (level sfg).
    pre_launch = int(os.environ.get("HPOC_RAW_PRELAUNCH", 0))
    assert pre_launch in (0, 1, 2, 3), "HPOC_RAW_PRELAUNCH must be 0, 1, 2 or 3"
    # HPOC_RAW_GDRIDX=1 (pre-launch modes): the request's table index in GPU memory, stored by the host through a
    # GDRCopy mapping, instead of pinned host memory that the post kernel reads over PCIe
    gdr_idx = int(os.environ.get("HPOC_RAW_GDRIDX", 0))
    # HPOC_RAW_SF_PRE=1 (HPOC_RAW_PRELAUNCH=3): the same post kernel launched on the main stream right before the request
    # graph (a plain kernel launch from pre_replay) instead of as the graph's first node; the graph starts after it
    # completes (stream order), with no programmatic edge
    sf_pre = int(os.environ.get("HPOC_RAW_SF_PRE", 0))
    # HPOC_RAW_PUB_NS=n (single stream): the publisher sleeps n ns between completion checks (0: DOCA's busy poll)
    pub_ns = int(os.environ.get("HPOC_RAW_PUB_NS", 0))
    post_after_launch = False     # slow-producer check: launch the graph first, then post_now()

    """Raw GDAKI (DOCA GPUNetIO, no NCCL), 5'a like GIN: a post kernel issues every get (spread over the QPs) and
    keeps one ticket per (layer, QP); a 1-thread wait kernel per layer. The store is a GPU-less verbs pool."""
    name = "raw"

    def __init__(self, cfg, raw, ext, pool_bytes, device="cuda"):
        super().__init__(cfg, raw.local(), pool_bytes, device)
        self.r, self.E = raw, ext

    def setup(self, b):
        super().setup(b)
        self.dev_tables = [t.to(self.dev) for t in self.tables]
        self.segs = self.dev_tables[0].clone()
        self.lp = self.layer_ptr_cpu.to(self.dev)
        self.tickets = torch.zeros(self.cfg.layers * self.r.nqp(), dtype=torch.int64, device=self.dev)
        self._post_ev = torch.cuda.Event()
        if self.zc:
            self._zc_setup()
        if self.p4 == "tile":
            self._tile_setup(b)
            self.tickets_t = torch.zeros(self.cfg.layers * self.tile_steps * self.r.nqp(), dtype=torch.int64,
                                         device=self.dev)
            if self.pre_launch:
                if not self.zc:
                    self._zc_setup()
                if self.pre_launch >= 2:
                    self.zc = True    # _select stores each request's table index, which the post kernel reads
                if self.pre_launch == 3:
                    assert self.r.nqp() <= 4, "wait mode 6 checks at most 4 queue pairs"
                    self._sf_plan()
                self.var_dev = self.r.enable_gdr_index() if self.gdr_idx else 0
                self.prog = torch.zeros(self.cfg.layers, dtype=torch.int64, device=self.dev)
                self.pseq = int(self.seq_dev.item())
                self.pseq_dev = self.seq_dev.clone()          # the post kernel's own request counter
                if self.pre_launch == 1:
                    self.pstream = side_stream(self.dev)
                self.pgraph = None

    @property
    def _pre(self):
        return self.pre_launch and self.p4 == "tile"

    @property
    def _ss(self):
        return self.pre_launch == 2 and self.p4 == "tile"

    @property
    def _sf(self):
        return self.pre_launch == 3 and self.p4 == "tile"

    def _select(self, i):
        if getattr(self, "var_dev", 0):           # HPOC_RAW_GDRIDX: one store into GPU memory through GDRCopy
            self.cur = i % self.variants
            self.r.set_index(self.cur)
            return
        super()._select(i)

    def pre_replay(self, i):
        self._select(i)
        if self._sf and self.sf_pre:
            self._post_plan()
        if self._pre and self.pre_launch == 1:
            self.pseq += 1
            if not self.post_after_launch:
                self.post_now()

    def post_now(self):
        """v3: start this request's post kernel (outside the request graph): replay its own 2-node graph (bump the
        post counter, post), which reads the table index from pinned memory (zero-copy) and its sequence number from
        the counter. Eager runs (warm-up) launch the same two kernels directly."""
        if self.pgraph is not None:              # launched from C++ on the posting stream (no Python stream context;
            self.E.graph_launch(self.pexec, self.pstream_ptr)   # never behind the request graph, which waits for it)
            return
        with torch.cuda.stream(self.pstream):
            self._post_kernels()

    def _post_kernels(self):
        self.E.seq_inc(self.pseq_dev)
        self.r.post_gets_tiled(self.segs_all, self.lp, self.tickets_t, self.tile_steps, self.tile_bytes, self.tsteps,
                               var=self.var_host, var_stride=self.nseg, trace=self._tr(), version=2, prog=self.prog,
                               seq_dev=self.pseq_dev, var_ptr=self.var_dev)

    def capture_post(self):
        """Capture the post kernels into their own graph (call after the warm-up, before timing)."""
        if not self._pre or self.pre_launch != 1 or self.pgraph is not None:
            return
        self.pstream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=self.pstream):
            self._post_kernels()
        self.pgraph = g
        self.pexec = int(g.raw_cuda_graph_exec())
        self.pstream_ptr = int(self.pstream.cuda_stream)

    def start(self):
        if self._sf:
            # the request graph's first node: posts every layer from the user set's plan (one doorbell per QP), writes the
            # CQE watch words for the attention's own completion checks (wait mode 6) and exits; graph_fixup() gives the
            # forward's first kernel a programmatic edge from it, so that kernel starts at the post kernel's trigger. A
            # slow producer (check) spins inside it after the trigger. HPOC_RAW_SF_PRE: launched by pre_replay instead
            if not self.sf_pre:
                self._post_plan()
            return
        if self._ss:
            # the request graph's first node: posts every layer and publishes the progress; it triggers the dependent
            # launch on entry and the bridge (the attention's request counter) starts at that trigger. Measured: the
            # kernel after the bridge starts only once the post kernel has completed (the whole transfer). A slow
            # producer (check) spins inside it, after the trigger
            self.r.post_gets_tiled(self.segs_all, self.lp, self.tickets_t, self.tile_steps, self.tile_bytes, self.tsteps,
                                   var=self.var_host, var_stride=self.nseg, trace=self._tr(), version=3, prog=self.prog,
                                   seq_dev=self.pseq_dev, slow_ns=self.slow_ns, pub_ns=self.pub_ns,
                                   var_ptr=self.var_dev)
            self.E.seq_inc_pdl(self.seq_dev)
            return
        if self._pre:
            self.E.seq_inc(self.seq_dev)            # = pseq: the attention waits for this request's tag
            return
        self._gdaki_start()

    def _sf_plan(self):
        """Posting plan of each user set for the single-stream post kernel (post_plan): per QP the reads in posting
        order (layer, step, segment; chunk (segment j, step k) of a layer goes to QP (j + k) % nqp, posted from the
        segment's end backwards) as (remote offset, local offset, bytes), and per (layer, step, QP) the count of that QP's
        reads in the request up to that step when the layer has one on that QP by then, else 0."""
        nq, L, S, tb = self.r.nqp(), self.cfg.layers, self.tile_steps, self.tile_bytes
        lp = self.layer_ptr_cpu.tolist()
        plans, woffs = [], []
        for tab in self.tables:
            segs = tab.tolist()
            reads = [[] for _ in range(nq)]
            woff = [[[0] * nq for _ in range(S)] for _ in range(L)]
            for l in range(L):
                s0, n = lp[l], lp[l + 1] - lp[l]
                first = [len(r) for r in reads]
                for k in range(S):
                    done = k * tb
                    for jl in range(n):
                        rem, loc, nb, _u = segs[s0 + jl]
                        if nb > done:
                            ln = min(tb, nb - done)
                            off = nb - done - ln
                            reads[(jl + k) % nq].append((rem + off, loc + off, ln))
                    for q in range(nq):
                        if len(reads[q]) > first[q]:
                            woff[l][k][q] = len(reads[q])
            plans.append(reads)
            woffs.append(woff)
        V = len(plans)
        rmax = max(1, max(len(r) for reads in plans for r in reads))
        # a QP's reads of one request must fit its send queue and completion queue (4096 entries, bench/p2.py), or the
        # kernel would overwrite its own WQEs and a watched CQE slot could be rewritten a lap later
        assert rmax <= 4096, f"{rmax} reads on one queue pair exceed the 4096-entry send queue"
        desc = torch.zeros(V, nq, rmax, 3, dtype=torch.int64)
        tot = torch.zeros(V, nq, dtype=torch.int32)
        for v, reads in enumerate(plans):
            for q in range(nq):
                if reads[q]:
                    desc[v, q, :len(reads[q])] = torch.tensor(reads[q], dtype=torch.int64)
                tot[v, q] = len(reads[q])
        self.sf_desc = desc.to(self.dev)
        self.sf_woff = torch.tensor(woffs, dtype=torch.int32).view(V, L * S * nq).to(self.dev)
        self.sf_tot = tot.to(self.dev)

    def _post_plan(self):
        self.r.post_plan(self.sf_desc, self.sf_woff, self.sf_tot, self.tickets_t, var=self.var_host,
                         var_ptr=self.var_dev, trace=self._tr(), slow_ns=self.slow_ns)

    @property
    def keep_graph(self):
        """The request graph needs graph_fixup() between capture and instantiation (CUDAGraph(keep_graph=True))."""
        return self._sf and not self.sf_pre

    def graph_fixup(self, g):
        """Single stream, no publisher: after capture, the post kernel's edge to the forward's first kernel becomes a
        programmatic edge, then the graph is instantiated."""
        n = self.E.graph_programmatic_after_post(g.raw_cuda_graph())
        assert n == 1, f"expected one edge after the post kernel, changed {n}"
        g.instantiate()

    def _poll(self):
        if self.p4 != "tile":   # tile: the post kernel itself publishes the progress
            self.r.poll(self.tickets, self.cfg.layers, self.seq_dev, self.ready, trace=self._tr())

    def post(self):
        if self.p4 == "tile":
            kw = dict(var=self.var_host, var_stride=self.nseg) if self.zc else {}
            self.r.post_gets_tiled(self.segs_all if self.zc else self.segs, self.lp, self.tickets_t, self.tile_steps,
                                   self.tile_bytes, self.tsteps, trace=self._tr(), version=self.raw_post_v, **kw)
        elif self.zc:
            self.r.post_gets(self.segs_all, self.lp, self.tickets, var=self.var_host, var_stride=self.nseg)
        else:
            self.r.post_gets(self.segs, self.lp, self.tickets)

    def before_attn(self, l):
        self._side_join(l)
        self.r.wait_layer(self.tickets, l, t_done=self._tw())

    def end(self):
        if not self._pre:
            self.p4_join()

    def release(self):
        if getattr(self, "pstream", None) is not None:
            self.pstream.synchronize()
            self.pgraph = None
        super().release()
