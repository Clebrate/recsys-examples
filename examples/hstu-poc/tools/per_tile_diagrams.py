#!/usr/bin/env python3
"""Sequence diagrams of the per-tile fetch, for docs/per-tile-walkthrough.md and docs/rdma-101.md (schematic, not measured):
  per-tile-verbs.png        CPU verbs: split posting, progress words stored into GPU memory through GDRCopy, no relay
                            kernel (HPOC_SPLIT_POST=1, HPOC_GDR=2: level t4s; HPOC_GDR=1: t4, the GPU-scope option)
  per-tile-raw.png          raw GDAKI: post kernel in its own graph (HPOC_RAW_POST=2, HPOC_RAW_PRELAUNCH=1)
  per-tile-verbs-relay.png  CPU verbs, relay option: split posting (HPOC_SPLIT_POST=1), one-read relay (HPOC_RELAY=2)
One column per thing that runs code, time flowing down (not to scale), numbered boxes in step order with each step's
call or kernel, key lines and file:line in examples/hstu-poc. The line numbers are looked up in the source when the
figure is drawn (patterns as in doc_anchors.py: "pattern" or "after>>pattern"), and the drawing is checked for text
that leaves its box or overlaps a box, a label or an arrow. Palette and look of fetch_diagrams.py.
    tools/per_tile_diagrams.py docs/figs     write the three PNGs (needs matplotlib: PyTorch container)
    tools/per_tile_diagrams.py --refs        print every reference with its source line (no matplotlib needed)"""
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"grid.py": "bench/grid.py", "kvsource.py": "hstu_poc/kvsource.py", "model.py": "hstu_poc/model.py",
         "verbs_kv.cpp": "csrc/verbs_kv.cpp", "kvutil.cu": "csrc/kvutil.cu", "raw_gdaki.cu": "csrc/raw_gdaki.cu",
         "bindings.cpp": "csrc/bindings.cpp",
         "mainloop_fwd_sm90_tma_gmma_ws.hpp": "attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp"}
MAINLOOP = "mainloop_fwd_sm90_tma_gmma_ws.hpp"

DPI = 140
SANS, MONO = "DejaVu Sans", "DejaVu Sans Mono"
FS_T, FS_C, FS_R, FS_L, FS_N = 8.0, 7.0, 6.4, 6.6, 6.9   # box title, code, file:line, arrow label, note (pt)
LH_T, LH_C, LH_R, LH_N = 0.18, 0.128, 0.108, 0.122       # row pitches (in)
PADX, PADY, GAP_R, BADGE = 0.1, 0.07, 0.04, 0.165
MARGIN, GAP, NIC_W, BAR_W = 0.28, 0.3, 0.95, 0.09
HEAD_T, HEAD_H = 0.92, 0.46        # lane headers: top and height (t = inches from the figure's top)
SEQ0 = HEAD_T + HEAD_H + 0.22      # top of the sequence area


# ---------------------------------------------------------------- source references
def poc_root():
    """examples/hstu-poc: this file's repository (POC copy of tools/) or the task folder's checkout."""
    for d in (os.path.join(HERE, ".."), os.path.join(HERE, "..", "repos/recsys-examples/examples/hstu-poc")):
        if os.path.isfile(os.path.join(d, "hstu_poc", "kvsource.py")):
            return os.path.abspath(d)
    raise SystemExit("examples/hstu-poc not found next to tools/")


_SRC = {}


def src_lines(file):
    if file not in _SRC:
        _SRC[file] = open(os.path.join(poc_root(), FILES[file])).read().splitlines()
    return _SRC[file]


def line_of(file, spec):
    """1-based line of spec in file: the first line containing "pattern", or the first one at or after the first
    line containing "after" for "after>>pattern"."""
    ls = src_lines(file)
    after, pat = spec.split(">>", 1) if ">>" in spec else (None, spec)
    i0 = 0
    if after is not None:
        i0 = next((i for i, s in enumerate(ls) if after in s), None)
        if i0 is None:
            raise SystemExit(f"{file}: not found: {after!r}")
    for i in range(i0, len(ls)):
        if pat in ls[i]:
            return i + 1
    raise SystemExit(f"{file}: not found: {spec!r}")


def fill(s, marks):
    """Replace @name by the line number of marks[name] = (file, spec)."""
    return re.sub(r"@(\w+)", lambda m: str(line_of(*marks[m.group(1)])), s)


def ref_text(refs):
    """[(file, [spec...])] -> ["file:l1, l2", ...] in the order given."""
    return [f"{f}:" + ", ".join(str(line_of(f, s)) for s in specs) for f, specs in refs]


def _s(c):
    return c if isinstance(c, str) else c[0]


# ---------------------------------------------------------------- content model
class Box:
    """One step: lane (column), title (the call or kernel), code lines (str, or (str, "hl" | "mute")), file:line refs.
    at: placement constraints on its top (see Seq.t); it also stays below the previous step and its lane's last box."""

    def __init__(self, n, lane, title, code, refs, at=()):
        self.n, self.lane, self.title, self.code, self.refs, self.at = n, lane, title, list(code), refs, list(at)
        self.kind, self.top, self.x0, self.x1, self.ref_lines = None, 0.0, 0.0, 0.0, []

    def off(self, key):
        for i, c in enumerate(self.code):
            if key in _s(c):
                return PADY + LH_T + (i + 0.5) * LH_C
        raise KeyError(f"box {self.n}: no code line contains {key!r}")

    def line_t(self, key):
        return self.top + self.off(key)

    @property
    def h(self):
        return PADY + LH_T + len(self.code) * LH_C + GAP_R + len(self.ref_lines) * LH_R + PADY

    @property
    def bot(self):
        return self.top + self.h

    @property
    def rect_t(self):
        return self.x0, self.top, self.x1, self.bot


class Seq:
    def __init__(self, title, sub, lanes, groups, marks):
        self.title, self.sub, self.lanes, self.groups, self.marks = title, sub, lanes, groups, marks
        self.boxes, self.arrows, self.bars, self.notes, self.named = {}, [], [], [], {}
        self.bottom = None

    def box(self, *a, **k):
        b = Box(*a, **k)
        b.kind = self.lanes[b.lane][2]
        self.boxes[b.n] = b

    def arrow(self, name, a, b, label, dashed=False, lab=(0.5, 0.0, 0.0, "center", "center")):
        """a, b: ("box", n, key) = the edge of box n facing the other end, at its code line containing key;
        ("life", lane) = that lane's lifeline at the other end's height, or ("life", lane, tspec).
        lab: (fraction along the arrow, dx, dt (down), ha, va) of the label."""
        self.arrows.append(dict(name=name, a=a, b=b, label=label, dashed=dashed, lab=lab))

    def bar(self, lane, t0, t1, spin=False):
        self.bars.append((lane, t0, t1, spin))

    def t(self, spec, box=None):
        """Heights (inches from the figure's top): ("abs", t) from the sequence area's top, ("top"|"bot", n, d),
        ("line", n, key, d), ("arr", name, "a"|"b", d), ("align", key, spec, d) = the top that puts this box's
        line containing key at spec + d."""
        k = spec[0]
        if k == "abs":
            return SEQ0 + spec[1]
        if k == "top":
            return self.boxes[spec[1]].top + spec[2]
        if k == "bot":
            return self.boxes[spec[1]].bot + spec[2]
        if k == "line":
            return self.boxes[spec[1]].line_t(spec[2]) + spec[3]
        if k == "arr":
            return self.named[spec[1]]["t" + spec[2]] + spec[3]
        if k == "align":
            return self.t(spec[2]) + spec[3] - box.off(spec[1])
        raise ValueError(spec)

    def refs(self):
        out = [(f, s) for b in self.boxes.values() for f, ss in b.refs for s in ss]
        return out + list(self.marks.values())


# ---------------------------------------------------------------- the two figures
# the per-tile wait's call site in the producer loop that is compiled: with BF16 and head_dim 128 or 256,
# IntraWGOverlap is false, so the non-overlapping load_step(n_valid_block, masking_step) runs
WAIT_CALL = "(int n_valid_block, int masking_step)>>tile_wait(n_block);"


def bottom_box(mode, steps_box):
    """The per-tile wait inside hstu_fwd (every figure; bottom_box_gdr adapts it to modes 5 and 4); mode: 3 or 5."""
    h3, h5 = ("hl", "mute") if mode == 3 else ("mute", "hl")
    return dict(
        title=f"Per-tile wait inside hstu_fwd (this figure: mode {mode}): one elected lane of each CTA's producer "
              "warp, before each K tile's TMA load",
        refs="attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp: tile_wait :@tw, mode 5 :@m5, mode 3 :@m3, "
             "seq :@sq; called at :@c1 before every key block (BF16, head_dim 128/256: IntraWGOverlap = false, :@ov)",
        cols=[["tile_wait(nb):                                   // :@tw",
               "  start = nb * kBlockN       // first row of key block nb",
               "  if start >= L_hist: return    // the candidates' rows",
               "  need = ceil((L_hist - start) / kv_tile_rows)",
               "  if kv_got >= need: return     // an earlier wait saw it",
               "  do",
               ("    mode 3 (:@m3): got = ld.acquire.gpu.s32 tsteps[l]", h3),
               ("    mode 5 (:@m5): p = ld.acquire.gpu.u64 prog[l]", h5),
               ("                 got = p>>32 == seq ? (p & 0xffffffff) : 0", h5),
               "  while got < need",
               "  fence.proxy.async.global     // TMA reads after the acquire",
               "  kv_got = got"],
              ["producer warp, after the Q tile's TMA load,",
               "key blocks last to first:",
               "  for nb = n_block_max-1 down to n_block_min:  // :@lp",
               "    tile_wait(nb)                             // :@c1",
               "    TMA load K[nb]",
               "    TMA load V[nb]   // the same block: covered",
               "                     // by the same wait"]],
        note="Chunk k of a user's K or V holds rows [L_hist − (k+1)·r, L_hist − k·r), r = kv_tile_rows (the mode's "
             "bits 8+; 128 rows, more when a request would post over 2,048 reads, kvsource.py:@tr): the history "
             "arrives from its end, the order in which these loads read it. The progress word "
             "counts steps (step k = chunk k of every user), so key block nb waits for steps 0 … need − 1. "
             "L_hist: the user's history rows (kv_hist_len); kBlockN: key rows per block; seq = *kv_seq, read once "
             f"(:@sq). The candidates' own K/V rows were written by index_copy_ before the launch (box {steps_box}).",
        marks=dict(tw=(MAINLOOP, "auto tile_wait = [&](int nb) {"), m5=(MAINLOOP, "if (kv_tile_mode == 5) {"),
                   m3=(MAINLOOP, "if (kv_tile_mode == 3) {"), sq=(MAINLOOP, "const uint32_t kv_want ="),
                   c1=(MAINLOOP, WAIT_CALL), lp=(MAINLOOP, "(int n_valid_block, int masking_step)>>n_block >= n_block_min;"),
                   ov=(MAINLOOP, "static constexpr bool IntraWGOverlap ="), tr=("kvsource.py", "def _tile_setup(")))


EMBED = ("grid.py", ["x = model.embed(items, None, b.pos_q)"])
GRAPH_REPLAY = ("grid.py", ["pre(i + 3)>>g.replay()"])
NOTE_REFS = ("Not to scale. file:line in examples/hstu-poc: kvsource.py and model.py in hstu_poc/, grid.py in bench/, "
             ".cpp and .cu files in csrc/, the attention kernel in attn/hstu_hopper/.")


def verbs():
    lanes = [("Request thread", "CPU · bench/grid.py loop", "cpu"), ("NIC", "RDMA READs", "nic"),
             ("Worker thread", "CPU, spinning · VerbsKV", "cpu"), ("GPU side stream", "relay kernel", "gpu"),
             ("GPU main stream", "embedding, layers, head", "gpu")]
    groups = [(3, 4, [("request CUDA graph: captured once, ", SANS), ("g.replay()", MONO), (" per request", SANS)])]
    marks = dict(inl=("verbs_kv.cpp", "void VerbsKV::post_reads_tiled(>>if (p_->inline_post"),
                 rj=("verbs_kv.cpp", "if (!j.posted) post_job(p, j);"),
                 r1=("kvutil.cu", "__global__ void relay_tiles_kernel("))
    S = Seq("CPU verbs per-tile, relay option: a relay kernel copies the worker's progress word into GPU memory",
            "Split posting (HPOC_SPLIT_POST=1) and the one-read relay (HPOC_RELAY=2); a spinning worker and inline "
            "posting* (--tuned); 4 QPs (--nqp 4)", lanes, groups, marks)
    S.box(1, 0, "pre_replay(i) → _post_now()", [
        "cur = i % 8; seq += 1     # user set, tag",
        "v.post_reads_tiled(…, first_layers=1)",
        "→ VerbsKV::post_reads_tiled  # inline*",
        "  plan_tiled(j)  # steps, chunks per step",
        "  post_tiled_layers(layer 0):",
        "    one signaled RDMA READ per chunk,",
        "    history's end first, in step order;",
        "    wr_id = layer<<32 | step, QP rr++ % 4",
        "    ibv_post_send: one chain per QP",
        "  submit(job)     # to the worker"],
        [("kvsource.py", ["class VerbsKVSource>>def pre_replay", "class VerbsKVSource>>self.v.post_reads_tiled("]),
         ("verbs_kv.cpp", ["void VerbsKV::post_reads_tiled(", "static void plan_tiled(",
                           "static void post_tiled_layers(", "w.wr_id = ((uint64_t)l << 32)",
                           "ibv_post_send(p->qps[q], wrs[q].data()",
                           "void VerbsKV::post_reads_tiled(>>submit(p_, std::move(j));"])],
        at=[("abs", 0.0)])
    S.box(2, 0, "g.replay()", ["launch the request graph: boxes 5 to 9"], [GRAPH_REPLAY])
    S.box(3, 2, "run_job → poll_tiled", [
        "spins on pending, takes the job at once:",
        "polls during g.replay() and post_rest()",
        "until every layer is complete:",
        "  n = ibv_poll_cq(cq, 64, wc)",
        "  got[l][step] += 1 per CQE (wr_id)",
        "  d = leading steps of l fully landed",
        "  if d grew: prog_host[l] = seq<<32 | d",
        "    # release; all steps landed: 0x7fffffff",
        "  layer done: flags_host[l] = seq",
        "done++    # idle again: inline posting*"],
        [("verbs_kv.cpp", ["static void worker_main(", "static void worker_main(>>while (p->pending.load(",
                           "static void run_job(", "static void poll_tiled(",
                           "static void poll_tiled(>>ibv_poll_cq(p->cq, 64, wc)", "got[wc[k].wr_id >> 32]",
                           "__atomic_store_n(&p->prog_host[l], w,",
                           "static void poll_tiled(>>__atomic_store_n(&p->flags_host[next], j.seq",
                           "static void worker_main(>>p->done++;"])],
        at=[("bot", 2, 0.16)])
    S.box(4, 0, "post_replay(i) → post_rest()", [
        "post_tiled_layers(layers 1..n-1)",
        "  ibv_post_send: a chain per layer, QP"],
        [("kvsource.py", ["class VerbsKVSource>>def post_replay", "self.v.post_rest()"]),
         ("verbs_kv.cpp", ["void VerbsKV::post_rest()", "void VerbsKV::post_rest()>>post_tiled_layers("])],
        at=[("top", 3, 0.2)])
    S.box(5, 4, "start(): the graph's first nodes", [
        "E.seq_inc(seq_dev)    # device tag = seq",
        "tsteps.zero_()        # progress per layer",
        "p4_fork(relay_tiles)  # side branch"],
        [("kvsource.py", ["class VerbsKVSource>>def start(self):", "class VerbsKVSource>>self.tsteps.zero_()",
                          "class VerbsKVSource>>self.p4_fork(lambda: self.E.relay_tiles(", "def p4_fork("]),
         ("kvutil.cu", ["__global__ void seq_inc_kernel"])],
        at=[("top", 4, 0.2)])
    S.box(6, 3, "relay_tiles2_kernel<<<1, 1>>>", [
        "for each layer l:",
        "  until last == 0x7fffffff:",
        "    p = prog_host[l]     # one PCIe read",
        "    if p>>32 == seq and steps(p) > last:",
        "      last = steps(p)",
        "      __threadfence_system()",
        "      st.release.gpu tsteps[l] = last"],
        [("kvutil.cu", ["__global__ void relay_tiles2_kernel(",
                        "__global__ void relay_tiles2_kernel(>>st.release.gpu.global.s32",
                        "relay_tiles2_kernel<<<1, 1, 0, s>>>"])],
        at=[("line", 5, "p4_fork", 0.2), ("align", "p = prog_host", ("line", 3, "prog_host[l] =", 0.0), 0.3)])
    S.box(7, 4, "embed → per layer l: forward_cached", [
        "x = embed(candidates' tokens)",
        "u, v, q, k = uvqk(l, x)  # LN, GEMM, SiLU",
        "K/V.index_copy_(q_dst, k/v)  # candidates",
        "hstu_fwd(mode 3, kv_ready=&tsteps[l])"],
        [EMBED, ("model.py", ["def forward_cached(", "def forward_cached(>>self.uvqk(i, x)",
                              "K.index_copy_(0, b.q_dst, k)", "a = attn_fn(i, q, K, V, b, self)"]),
         ("kvsource.py", ["def _p4_attn(", "return hstu_fwd(*args, kv_ready=self.tsteps.data_ptr()"])])
    S.box(8, 4, "hstu_fwd: per-tile wait (box below)", [
        "producer warp of each CTA, per K tile:",
        "spin until tsteps[l] covers its chunks,",
        "then TMA loads of the block's K and V"],
        [(MAINLOOP, ["if (kv_tile_mode == 3) {", WAIT_CALL])],
        at=[("align", "TMA load", ("bot", 6, 0.0), 0.16)])
    S.box(9, 4, "finish → next layer → head → end()", [
        "x = finish(l, a, u, x)  # u·LN(a), GEMM, +x",
        "next layer: uvqk … finish again",
        "head(x[cand_in_q]); p4_join()  # join"],
        [("model.py", ["def forward_cached(>>x = self.finish(i, a, u, x)", "return self.head(x[b.cand_in_q])"]),
         ("kvsource.py", ["class VerbsKVSource>>def end(self):", "def p4_join("])])
    S.arrow("db0", ("box", 1, "ibv_post_send"), ("life", 1), "doorbells", lab=(0.5, 0.0, -0.045, "center", "bottom"))
    S.arrow("sub", ("box", 1, "submit(job)"), ("life", 2), "submit(job)", lab=(0.75, 0.0, 0.045, "center", "top"))
    S.arrow("launch", ("box", 2, "launch"), ("life", 4), "cudaGraphLaunch", lab=(0.5, 0.0, -0.045, "center", "bottom"))
    S.arrow("db1", ("box", 4, "ibv_post_send"), ("life", 1), "doorbells",
            lab=(0.5, 0.0, -0.045, "center", "bottom"))
    S.arrow("cqe", ("life", 1), ("box", 3, "ibv_poll_cq"), "CQE per chunk", lab=(0.5, 0.0, -0.045, "center", "bottom"))
    S.arrow("prog", ("box", 3, "prog_host[l] ="), ("box", 6, "p = prog_host"), "prog_host[l]\npinned host memory",
            dashed=True, lab=(1.0, -0.06, 0.32, "right", "center"))
    S.arrow("fork", ("box", 5, "p4_fork"), ("life", 3), "fork (graph branch)", lab=(0.5, 0.0, -0.045, "center", "bottom"))
    S.arrow("tst", ("box", 6, "st.release.gpu"), ("box", 8, "spin until"), "tsteps[l]\nGPU memory", dashed=True,
            lab=(1.0, -0.25, -0.31, "right", "center"))
    S.arrow("bytes", ("life", 1), ("box", 8, "TMA load"), "chunk bytes → local K/V buffer", dashed=True,
            lab=(0.5, 0.0, 0.0, "center", "center"))
    S.arrow("join", ("life", 3, ("line", 9, "p4_join", 0.0)), ("box", 9, "p4_join"), "join (graph edge; relay done)",
            lab=(0.5, 0.0, -0.045, "center", "bottom"))
    S.bar(0, ("top", 1, 0.0), ("bot", 4, 0.0))
    S.bar(1, ("arr", "db0", "b", 0.0), ("arr", "bytes", "a", 0.12))
    S.bar(2, ("arr", "sub", "b", 0.0), ("arr", "bytes", "a", 0.24), spin=True)
    S.bar(3, ("arr", "fork", "b", 0.0), ("arr", "bytes", "a", 0.3), spin=True)
    S.bar(4, ("arr", "launch", "b", 0.0), ("bot", 9, 0.0))
    S.bottom = bottom_box(3, 7)
    S.notes = ["* Inline posting: the request thread posts only while the worker is idle (verbs_kv.cpp:@inl); "
               "otherwise the worker posts the whole job in run_job (:@rj).",
               "Without split posting every layer is posted before the launch (first_layers = 0); the default relay "
               "(relay_tiles_kernel, kvutil.cu:@r1) also reads the worker's per-layer flags.",
               NOTE_REFS]
    return S


def raw():
    lanes = [("Request thread", "CPU · bench/grid.py loop", "cpu"), ("NIC", "RDMA READs", "nic"),
             ("QP warps 0–3", "warp w owns QP w", "gpu"), ("Publisher warp 4", "lane 0", "gpu"),
             ("GPU main stream", "the request CUDA graph", "gpu")]
    groups = [(2, 3, [("raw_post_tiled2_kernel<<<1, 32×5>>>", MONO), (": its own 2-node graph, on its own high-priority stream",
                                                                       SANS)])]
    marks = dict(gs=("kvsource.py", "def _gdaki_start("), gf=("kvsource.py", "def _gdaki_start(>>self.p4_fork(side)"))
    S = Seq("Raw GDAKI: how one request's history K/V is fetched with per-tile waits",
            "The post kernel HPOC_RAW_POST=2, launched in its own graph before the request graph "
            "(HPOC_RAW_PRELAUNCH=1); zero-copy request descriptor (--tuned); sequence-tagged progress words", lanes,
            groups, marks)
    S.box(1, 0, "pre_replay(i)", [
        "_select(i): var_np[0] = i % 8",
        "  # zero-copy descriptor: the user set,",
        "  # in pinned host memory",
        "pseq += 1     # host mirror; no kernel reads it",
        "post_now():",
        "  E.graph_launch(pexec, pstream_ptr)",
        "  # C++ cudaGraphLaunch of the post graph:",
        "  # seq_inc(pseq_dev), then the post kernel"],
        [("kvsource.py", ["class RawGdakiSource>>def pre_replay", "def _select(", "self.var_np[0] = self.cur",
                          "self.pseq += 1", "class RawGdakiSource>>def post_now", "self.E.graph_launch(self.pexec",
                          "def _post_kernels("]),
         ("bindings.cpp", ['m.def("graph_launch"'])],
        at=[("abs", 0.0)])
    S.box(2, 0, "g.replay()", ["launch the request graph: boxes 4, 6, 7"], [GRAPH_REPLAY])
    S.box(3, 2, "QP warps: DOCA EXCLUSIVE mode", [
        "thread 0 first: s_off = *var * stride,",
        "                s_seq = *pseq_dev",
        "per layer l (warp w owns QP w: plain stores,",
        "  no lock, CAS or atomics):",
        "  lane 0: reserve_wq_slots(qp, cnt)",
        "    # no slot availability check",
        "  32 lanes: wqe_prepare_read per chunk",
        "    (segment j, step k: (j+k) % 4 == w),",
        "    in step order; tickets tk[l][k][w]",
        "  lane 0: mark_wqes_ready, submit",
        "  lane 0: atomicAdd(&s_posted[l], 1)"],
        [("raw_gdaki.cu", ["__global__ void raw_post_tiled2_kernel(", "__global__ void raw_post_tiled2_kernel(>>s_off =",
                           "s_seq = seq_ptr ?", "void raw_tiled_request(",
                           "DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_AVAILABILITY_CHECK", "reserve_wq_slots<RAW_EXCL",
                           "void raw_tiled_request(>>const int j = ((w - k)",
                           "void raw_tiled_request(>>doca_gpu_dev_verbs_wqe_prepare_read(",
                           "void raw_tiled_request(>>tk[(long long)k * nqp] = my + 1", "mark_wqes_ready<RAW_EXCL>",
                           "doca_gpu_dev_verbs_submit<RAW_EXCL", "atomicAdd(&s_posted[l], 1)",
                           "raw_post_tiled2_kernel<<<1, 32 * (nq + 1)"])],
        at=[("bot", 2, 0.16)])
    S.box(4, 4, "start() → embed → per layer l", [
        "E.seq_inc(seq_dev)   # the tag (= pseq_dev)",
        "x = embed(candidates' tokens)",
        "u, v, q, k = uvqk(l, x); K/V.index_copy_",
        "hstu_fwd(mode 5, kv_ready=&prog[l],",
        "         kv_seq=&seq_dev)"],
        [("kvsource.py", ["class RawGdakiSource>>def start(self):", "class RawGdakiSource>>self.E.seq_inc(self.seq_dev)",
                          "kv_ready=self.prog.data_ptr() + 8 * l"]), EMBED,
         ("model.py", ["def forward_cached(>>self.uvqk(i, x)", "K.index_copy_(0, b.q_dst, k)",
                       "a = attn_fn(i, q, K, V, b, self)"])],
        at=[("top", 3, 0.2)])
    S.box(5, 3, "publisher: warp 4, lane 0", [
        "per layer l:",
        "  spin until s_posted[l] == 4",
        "  per step k, each QP q with a ticket:",
        "    doca_gpu_dev_verbs_wait(qp, tk[l][k][q] - 1)",
        "      # polls that QP's CQ",
        "    st.release.gpu prog[l] = seq<<32 | k+1",
        "  prog[l] = seq<<32 | 0x7fffffff"],
        [("raw_gdaki.cu", ["while (*(volatile int*)&s_posted[l] < nqp)", "doca_gpu_dev_verbs_wait<RAW_EXCL>",
                           "raw_publish(tsteps, prog, seq, l, k + 1)", "void raw_publish(>>st.release.gpu.global.u64",
                           "raw_publish(tsteps, prog, seq, l, 0x7fffffff)"])],
        at=[("align", "doca_gpu_dev_verbs_wait", ("bot", 3, 0.0), 0.42)])
    S.box(6, 4, "hstu_fwd: per-tile wait (box below)", [
        "producer warp of each CTA, per K tile:",
        "spin until prog[l], tagged seq, covers it,",
        "then TMA loads of the block's K and V"],
        [(MAINLOOP, ["if (kv_tile_mode == 5) {", WAIT_CALL])],
        at=[("align", "TMA load", ("bot", 5, 0.0), 0.46)])
    S.box(7, 4, "finish → next layer → head", [
        "x = finish(l, a, u, x)  # u·LN(a), GEMM, +x",
        "next layer: uvqk … finish again",
        "head(x[cand_in_q])",
        "end(): no join, the post kernel is",
        "  outside this graph"],
        [("model.py", ["def forward_cached(>>x = self.finish(i, a, u, x)", "return self.head(x[b.cand_in_q])"]),
         ("kvsource.py", ["class RawGdakiSource>>def end(self):"])])
    S.arrow("plaunch", ("box", 1, "graph_launch"), ("life", 2), "cudaGraphLaunch (pstream)",
            lab=(0.5, 0.0, -0.045, "center", "bottom"))
    S.arrow("launch", ("box", 2, "launch"), ("life", 4), "cudaGraphLaunch", lab=(0.5, 0.0, -0.045, "center", "bottom"))
    S.arrow("db", ("box", 3, "submit"), ("life", 1), "doorbell", lab=(0.5, 0.0, -0.045, "center", "bottom"))
    S.arrow("var", ("box", 1, "var_np[0]"), ("box", 3, "s_off = *var"), "var: user-set index\npinned host memory",
            dashed=True, lab=(0.5, 0.0, 0.0, "center", "center"))
    S.arrow("posted", ("box", 3, "atomicAdd"), ("box", 5, "s_posted[l] == 4"), "s_posted[l]\nshared memory",
            dashed=True, lab=(1.0, -0.36, 0.05, "right", "center"))
    S.arrow("cqe", ("life", 1), ("box", 5, "doca_gpu_dev_verbs_wait"), "CQE per chunk (CQ in GPU memory)",
            lab=(0.4, 0.0, -0.045, "center", "bottom"))
    S.arrow("prog", ("box", 5, "st.release.gpu"), ("box", 6, "spin until"), "prog[l]\nGPU memory", dashed=True,
            lab=(1.0, -0.35, -0.06, "right", "center"))
    S.arrow("bytes", ("life", 1), ("box", 6, "TMA load"), "chunk bytes → local K/V buffer", dashed=True,
            lab=(0.5, 0.0, 0.0, "center", "center"))
    S.bar(0, ("top", 1, 0.0), ("bot", 2, 0.0))
    S.bar(1, ("arr", "db", "b", 0.0), ("arr", "bytes", "a", 0.12))
    S.bar(2, ("arr", "plaunch", "b", 0.0), ("bot", 3, 0.0))
    S.bar(3, ("arr", "plaunch", "b", 0.0), ("arr", "bytes", "a", 0.24), spin=True)
    S.bar(4, ("arr", "launch", "b", 0.0), ("bot", 7, 0.0))
    S.bottom = bottom_box(5, 4)
    S.notes = ["Without HPOC_RAW_PRELAUNCH the same kernel runs as a side branch inside the request graph (_gdaki_start, kvsource.py:@gs, "
               "fork at :@gf), publishes int32 tsteps[l] (attention mode 3) and is joined at the end (p4_join).",
               NOTE_REFS]
    return S


def bottom_box_gdr(steps_box):
    """The per-tile wait of CPU verbs: mode 4 (t4s) or mode 5 (t4) on the worker's word in GPU memory."""
    b = bottom_box(5, steps_box)
    b["title"] = ("Per-tile wait inside hstu_fwd (t4s: mode 4; option t4: mode 5): one elected lane of each CTA's producer "
                  "warp, before each K tile's TMA load")
    b["refs"] = ("attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp: tile_wait :@tw, mode 5 :@m5, mode 4 :@m4, "
                 "seq :@sq; called at :@c1 before every key block (BF16, head_dim 128/256: IntraWGOverlap = false, :@ov)")
    b["cols"][0] = [
        "tile_wait(nb):                                   // :@tw",
        "  start = nb * kBlockN       // first row of key block nb",
        "  if start >= L_hist: return    // the candidates' rows",
        "  need = ceil((L_hist - start) / kv_tile_rows)",
        "  if kv_got >= need: return     // an earlier wait saw it",
        "  do",
        ("    t4,  mode 5 (:@m5): p = ld.acquire.gpu.u64 [kv_ready]", "hl"),
        ("    t4s, mode 4 (:@m4): p = ld.acquire.sys.u64 [kv_ready]", "hl"),
        ("    got = p>>32 == seq ? (p & 0xffffffff) : 0", "hl"),
        "  while got < need",
        "  fence.proxy.async.global     // TMA reads after the acquire",
        "  kv_got = got"]
    b["note"] = ("kv_ready = prog_gdr_dev + 8·l, the worker's word in this GPU's own memory (box 3 stores it through "
                 "the BAR1 mapping), so the poll is a load from GPU memory: no PCIe read, no relay kernel. t4 and t4s "
                 "differ only in the acquire's scope: system scope (t4s) is the one the PTX memory model gives a CPU "
                 "writer; the GPU-scope acquire (t4) is not specified to synchronize with the worker's store and rests "
                 "on the tests (tools/p4g_check.sh). " + b["note"])
    b["marks"]["m4"] = (MAINLOOP, "if (kv_tile_mode == 4) {")
    del b["marks"]["m3"]
    return b


def verbs_gdr():
    lanes = [("Request thread", "CPU · bench/grid.py loop", "cpu"), ("NIC", "RDMA READs", "nic"),
             ("Worker thread", "CPU, spinning · VerbsKV", "cpu"),
             ("GPU main stream", "request CUDA graph: captured once, g.replay() per request", "gpu")]
    marks = dict(inl=("verbs_kv.cpp", "void VerbsKV::post_reads_tiled(>>if (p_->inline_post"),
                 rj=("verbs_kv.cpp", "if (!j.posted) post_job(p, j);"),
                 hw=("verbs_kv.cpp", "__atomic_store_n(&p->prog_host[l], w,"),
                 pr=("verbs_kv.cpp", "void VerbsKV::post_rest()>>if (!q.active) return;"),
                 ea=("kvsource.py", "first_layers=0 if self.eager else self.split_post"),
                 iso=("grid.py", "if args.isolated and prev is not None:"),
                 wc=("verbs_kv.cpp", "static void poll_tiled(>>one aligned 8-byte store"))
    S = Seq("CPU verbs: how one request's history K/V is fetched with per-tile waits (progress word in GPU memory)",
            "Split posting (HPOC_SPLIT_POST=1), GDRCopy progress words (HPOC_GDR=2: mode 4, t4s; option =1: mode 5, t4), "
            "spinning worker + inline posting* (--tuned), 4 QPs, isolated requests",
            lanes, [], marks)
    S.box(0, 0, "once per engine: enable_gdr_progress()", [
        "VerbsKVSource(…) calls it if HPOC_GDR;",
        "  the engine's first call does the work:",
        "wait_idle()   # no request in flight",
        "gdr_open(); cudaMalloc(2 × 64 KiB)",
        "d = its 64 KiB-aligned page",
        "cuPointerSetAttribute(SYNC_MEMOPS, d)",
        "zero the page (private stream)",
        "gdr_pin_buffer(d, 64 KiB); gdr_map(…)",
        "prog_gdr_dev = d    # device address",
        "prog_gdr = map + (d - info.va)  # CPU, WC"],
        [("kvsource.py", ["verbs.enable_gdr_progress()"]),
         ("verbs_kv.cpp", ["void VerbsKV::enable_gdr_progress()", "void VerbsKV::enable_gdr_progress()>>if (p_->prog_gdr) return;",
                           "void VerbsKV::enable_gdr_progress()>>wait_idle();", "gdr_t g = gdr_open();", "cudaMalloc(&raw, 2 * page)",
                           "const CUdeviceptr d = ((CUdeviceptr)raw + page - 1)", "CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, d)",
                           "cudaMemsetAsync((void*)d, 0, page, zs)", "gdr_pin_buffer(g, d, page",
                           "gdr_map(g, mh, &map, page)", "p_->prog_gdr_dev = (uint64_t*)d;",
                           "p_->prog_gdr = (volatile uint64_t*)((char*)map + (d - info.va));"])],
        at=[("abs", 0.0)])
    S.box(1, 0, "pre_replay(i) → _post_now()", [
        "cur = i % 8; seq += 1     # user set, tag",
        "v.post_reads_tiled(…, first_layers=1)",
        "→ VerbsKV::post_reads_tiled  # inline*",
        "  plan_tiled(j)  # steps, chunks per step",
        "  post_tiled_layers(layer 0):",
        "    one signaled RDMA READ per chunk,",
        "    history's end first, in step order;",
        "    wr_id = layer<<32 | step, QP rr++ % 4",
        "    ibv_post_send: one chain per QP",
        "  submit(job)     # to the worker"],
        [("kvsource.py", ["class VerbsKVSource>>def pre_replay", "class VerbsKVSource>>self.v.post_reads_tiled("]),
         ("verbs_kv.cpp", ["void VerbsKV::post_reads_tiled(", "static void plan_tiled(",
                           "static void post_tiled_layers(", "w.wr_id = ((uint64_t)l << 32)",
                           "ibv_post_send(p->qps[q], wrs[q].data()",
                           "void VerbsKV::post_reads_tiled(>>submit(p_, std::move(j));"])])
    S.box(2, 0, "g.replay()", ["launch the request graph: boxes 5 to 8"], [GRAPH_REPLAY])
    S.box(3, 2, "run_job → poll_tiled", [
        "spins on pending, takes the job at once:",
        "polls during g.replay() and post_rest()",
        "until every layer is complete:",
        "  n = ibv_poll_cq(cq, 64, wc)",
        "  got[l][step] += 1 per CQE (wr_id)",
        "  d = leading steps of l fully landed",
        "  if d grew: w = seq<<32 | d",
        "    # all steps landed: 0x7fffffff for d",
        ("    release fence; prog_gdr[l] = w", "hl"),
        ("    sfence  # push the WC buffer out now", "hl"),
        ("    # one 8-byte store, one PCIe write:", "hl"),
        ("    # seq never shows ahead of its steps", "hl"),
        "    prog_host[l] = w   # the host word too",
        "  layers done in order: flags_host[l] = seq",
        "done++    # idle again: inline posting*"],
        [("verbs_kv.cpp", ["static void worker_main(", "static void worker_main(>>while (p->pending.load(",
                           "static void run_job(", "static void poll_tiled(",
                           "static void poll_tiled(>>ibv_poll_cq(p->cq, 64, wc)", "got[wc[k].wr_id >> 32]",
                           "const uint64_t w = ((uint64_t)j.seq << 32) | v;",
                           "static void poll_tiled(>>std::atomic_thread_fence(std::memory_order_release);",
                           "p->prog_gdr[l] = w;", "static void poll_tiled(>>_mm_sfence();",
                           "__atomic_store_n(&p->prog_host[l], w,",
                           "static void poll_tiled(>>__atomic_store_n(&p->flags_host[next], j.seq",
                           "static void worker_main(>>p->done++;"])],
        at=[("bot", 2, 0.16)])
    S.box(4, 0, "post_replay(i) → post_rest()", [
        "post_tiled_layers(layers 1..n-1)",
        "  ibv_post_send: a chain per layer, QP"],
        [("kvsource.py", ["class VerbsKVSource>>def post_replay", "self.v.post_rest()"]),
         ("verbs_kv.cpp", ["void VerbsKV::post_rest()", "void VerbsKV::post_rest()>>post_tiled_layers("])],
        at=[("top", 3, 0.2)])
    S.box(5, 3, "start(): the graph's first node", [
        "E.seq_inc(seq_dev)    # device tag = seq",
        "then return: no progress-word reset (the",
        "  tag tells requests apart), no relay",
        "  kernel, no side branch"],
        [("kvsource.py", ["class VerbsKVSource>>def start(self):", "class VerbsKVSource>>self.E.seq_inc(self.seq_dev)",
                          'class VerbsKVSource>>if self.p4 == "tile" and (self.direct or self.gdr):']),
         ("kvutil.cu", ["__global__ void seq_inc_kernel"])],
        at=[("top", 4, 0.2)])
    S.box(6, 3, "embed → per layer l: forward_cached", [
        "x = embed(candidates' tokens)",
        "u, v, q, k = uvqk(l, x)  # LN, GEMM, SiLU",
        "K/V.index_copy_(q_dst, k/v)  # candidates",
        "hstu_fwd(mode 5 or 4, kv_seq=&seq_dev,",
        "         kv_ready=&prog_gdr_dev[l])"],
        [EMBED, ("model.py", ["def forward_cached(", "def forward_cached(>>self.uvqk(i, x)",
                              "K.index_copy_(0, b.q_dst, k)", "a = attn_fn(i, q, K, V, b, self)"]),
         ("kvsource.py", ["def _p4_attn(", "return hstu_fwd(*args, kv_ready=self.v.progress_gdr_ptr() + 8 * l",
                          "mode=(4 if self.gdr == 2 else 5)"])])
    S.box(7, 3, "hstu_fwd: per-tile wait (box below)", [
        "producer warp of each CTA, per K tile:",
        "spin until the word at kv_ready, tagged",
        "  seq, covers it (a load from GPU memory),",
        "then TMA loads of the block's K and V"],
        [(MAINLOOP, ["if (kv_tile_mode == 5) {", "if (kv_tile_mode == 4) {", WAIT_CALL])],
        at=[("align", "TMA load", ("bot", 3, 0.0), 0.5)])
    S.box(8, 3, "finish → next layer → head → end()", [
        "x = finish(l, a, u, x)  # u·LN(a), GEMM, +x",
        "next layer: uvqk … finish again",
        "head(x[cand_in_q])",
        "end(): no join (there is no side branch)"],
        [("model.py", ["def forward_cached(>>x = self.finish(i, a, u, x)", "return self.head(x[b.cand_in_q])"]),
         ("kvsource.py", ["class VerbsKVSource>>def end(self):",
                          'class VerbsKVSource>>if not (self.p4 == "tile" and (self.direct or self.gdr)):'])])
    S.arrow("db0", ("box", 1, "ibv_post_send"), ("life", 1), "doorbells", lab=(0.5, 0.0, -0.045, "center", "bottom"))
    S.arrow("sub", ("box", 1, "submit(job)"), ("life", 2), "submit(job)", lab=(0.75, 0.0, 0.045, "center", "top"))
    S.arrow("launch", ("box", 2, "launch"), ("life", 3), "cudaGraphLaunch", lab=(0.82, 0.0, -0.045, "center", "bottom"))
    S.arrow("db1", ("box", 4, "ibv_post_send"), ("life", 1), "doorbells",
            lab=(0.5, 0.0, -0.045, "center", "bottom"))
    S.arrow("cqe", ("life", 1), ("box", 3, "ibv_poll_cq"), "CQE per chunk", lab=(0.5, 0.0, -0.045, "center", "bottom"))
    S.arrow("prog", ("box", 3, "prog_gdr[l] = w"), ("box", 7, "spin until"), "progress word l\nGPU memory",
            dashed=True, lab=(1.0, -0.1, -0.19, "right", "center"))
    S.arrow("bytes", ("life", 1), ("box", 7, "TMA load"), "chunk bytes → local K/V buffer", dashed=True,
            lab=(0.28, 0.0, 0.0, "center", "center"))
    S.bar(0, ("top", 1, 0.0), ("bot", 4, 0.0))
    S.bar(1, ("arr", "db0", "b", 0.0), ("arr", "bytes", "a", 0.12))
    S.bar(2, ("arr", "sub", "b", 0.0), ("arr", "bytes", "a", 0.24), spin=True)
    S.bar(3, ("arr", "launch", "b", 0.0), ("bot", 8, 0.0))
    S.bottom = bottom_box_gdr(6)
    S.notes = ["* Inline posting: the request thread posts only while the worker is idle (verbs_kv.cpp:@inl); "
               "otherwise the worker posts the whole job in run_job (:@rj) and post_rest() returns at once (:@pr).",
               "Boxes 1–8 run per request, for graph replays (the two eager warm-up requests post every layer up "
               "front, kvsource.py:@ea). There is one tagged word per layer and engine, never reset: request i+1 "
               "starts only after request i's output event (--isolated, grid.py:@iso; grid.py refuses such per-tile "
               "runs without it), or its transfer would overwrite a word that request i still waits on.",
               "The worker also still stores the host word prog_host[l] (:@hw) and the per-layer flags, so relay "
               "(mode 3) and direct (mode 4 on the host word) sources on the same engine keep working; t4 and t4s "
               "read neither. Two orderings are tested, not documented guarantees: the NIC's data reach GPU memory "
               "before the worker's later store of the word, and that store never shows the new seq with the "
               "previous request's steps (verbs_kv.cpp:@wc). tools/p4g_check.sh: no difference in 2,000 requests "
               "per cell, bit for bit.",
               NOTE_REFS]
    return S


# ---------------------------------------------------------------- drawing
def _mods():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import lines, patches
    sys.path.insert(0, HERE)
    import fetch_diagrams as fd   # one palette for the schematic figures
    return plt, patches, lines, fd


def _wrap(text, width, size, tw, family=SANS):
    """Greedy word wrap to width inches (measured)."""
    out, cur = [], ""
    for w in text.split(" "):
        cand = w if not cur else cur + " " + w
        if tw(cand, size, family) <= width or not cur:
            cur = cand
        else:
            out.append(cur)
            cur = w
    return out + ([cur] if cur else [])


def _wrap_refs(groups, width, tw):
    """Join "file:l1, l2" groups with " · ", breaking between groups (or inside a too-long group's list)."""
    out, cur = [], ""
    for g in groups:
        cand = g if not cur else cur + "  ·  " + g
        if tw(cand, FS_R) <= width:
            cur = cand
            continue
        if cur:
            out.append(cur)
        cur = ""
        if tw(g, FS_R) <= width:
            cur = g
            continue
        head, nums = g.split(":", 1)
        parts = nums.split(", ")
        cur = head + ":" + parts[0]
        for p in parts[1:]:
            if tw(cur + ", " + p, FS_R) <= width:
                cur += ", " + p
            else:
                out.append(cur + ",")
                cur = "    " + p
    return out + ([cur] if cur else [])


def render(S, out):
    plt, P, Lm, fd = _mods()
    BOXC, INK, INK2, MUTED, SURFACE = fd.BOX, fd.INK, fd.INK2, fd.MUTED, fd.SURFACE
    meas = plt.figure(dpi=DPI)
    rnd = meas.canvas.get_renderer()
    cache = {}

    def tw(s, size, family=SANS, weight="normal"):
        k = (s, size, family, weight)
        if k not in cache:
            t = meas.text(0, 0, s, fontsize=size, family=family, fontweight=weight)
            cache[k] = t.get_window_extent(rnd).width / DPI
            t.remove()
        return cache[k]

    CW = tw("0" * 40, FS_C, MONO) / 40
    # ---- columns: as wide as their widest box (or header)
    widths = []
    for i, (name, sub, kind) in enumerate(S.lanes):
        need = max(tw(name, 8.2, SANS, "bold"), tw(sub, 6.8)) + 0.24
        bs = [b for b in S.boxes.values() if b.lane == i]
        for b in bs:
            need = max(need, 2 * PADX + BADGE + 0.07 + tw(b.title, FS_T, SANS, "bold"),
                       2 * PADX + max(len(_s(c)) for c in b.code) * CW)
        widths.append(need if bs else max(need, NIC_W))
    lanes, x = [], MARGIN
    for w in widths:
        lanes.append((x, x + w))
        x += w + GAP
    W = x - GAP + MARGIN
    cx = [(a + b) / 2 for a, b in lanes]
    # ---- boxes: refs wrapped to the column, then placed top-down in step order
    for b in S.boxes.values():
        b.x0, b.x1 = lanes[b.lane]
        b.ref_lines = _wrap_refs(ref_text(b.refs), b.x1 - b.x0 - 2 * PADX, tw)
    prev, lane_bot = None, {}
    for n in sorted(S.boxes):
        b = S.boxes[n]
        cand = [SEQ0] + [S.t(c, b) for c in b.at]
        if prev is not None:
            cand.append(prev.top + 0.1)
        if b.lane in lane_bot:
            cand.append(lane_bot[b.lane] + 0.16)
        b.top = max(cand)
        lane_bot[b.lane] = b.bot
        prev = b
    # ---- arrows and activation bars
    def approx_x(e):
        return (S.boxes[e[1]].x0 + S.boxes[e[1]].x1) / 2 if e[0] == "box" else cx[e[1]]

    def end(e, other_x):
        if e[0] == "box":
            b = S.boxes[e[1]]
            return (b.x1 if other_x > (b.x0 + b.x1) / 2 else b.x0), b.line_t(e[2])
        xl = cx[e[1]] + (BAR_W / 2 if other_x > cx[e[1]] else -BAR_W / 2)
        return xl, (S.t(e[2]) if len(e) > 2 else None)

    for a in S.arrows:
        xa, ta = end(a["a"], approx_x(a["b"]))
        xb, tb = end(a["b"], approx_x(a["a"]))
        a.update(xa=xa, ta=ta if ta is not None else tb, xb=xb, tb=tb if tb is not None else ta)
        S.named[a["name"]] = a
    bars = [(lane, S.t(t0), S.t(t1), spin) for lane, t0, t1, spin in S.bars]
    seq_end = max([b.bot for b in S.boxes.values()] + [max(a["ta"], a["tb"]) for a in S.arrows] +
                  [t1 for _, _, t1, _ in bars]) + 0.22
    # ---- bottom box, legend, notes
    bb = S.bottom
    marks = dict(S.marks, **bb["marks"])
    cols = [[(fill(_s(c), marks), None if isinstance(c, str) else c[1]) for c in col] for col in bb["cols"]]
    col_w = [max(len(s) for s, _ in col) * CW for col in cols]
    bx0, bx1 = MARGIN, W - MARGIN
    note_x = bx0 + PADX + sum(col_w) + 0.4 * len(col_w)
    note_lines = _wrap(fill(bb["note"], marks), bx1 - PADX - note_x, FS_N, tw)
    b_top = seq_end + 0.1
    b_body = b_top + PADY + LH_T + LH_R + 0.07
    b_bot = b_body + max(max(len(c) for c in cols) * LH_C, len(note_lines) * LH_N) + PADY
    t_leg = b_bot + 0.16
    notes = [ln for n in S.notes for ln in _wrap(fill(n, S.marks), W - 2 * MARGIN, FS_N, tw)]
    t_notes = t_leg + 0.44
    H = t_notes + len(notes) * 0.15 + 0.16
    plt.close(meas)

    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=SURFACE)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def Y(t):
        return H - t

    rects, owned, labels, arrows_xy = {}, [], [], []
    ax.text(MARGIN, Y(0.26), S.title, ha="left", va="center", fontsize=10.5, fontweight="bold", color=INK)
    t_sub = ax.text(MARGIN, Y(0.5), S.sub, ha="left", va="center", fontsize=7.6, color=INK2)
    free = [t_sub]
    for a, b, segs in S.groups:                  # bracket over grouped columns
        x0, x1 = lanes[a][0], lanes[b][1]
        tb = HEAD_T - 0.09
        ax.plot([x0, x0, x1, x1], [Y(HEAD_T - 0.03), Y(tb), Y(tb), Y(HEAD_T - 0.03)], color=INK2, lw=0.8)
        total = sum(tw(s, 7.4, f) for s, f in segs)
        xs = (x0 + x1) / 2 - total / 2
        for s, f in segs:
            free.append(ax.text(xs, Y(tb - 0.09), s, ha="left", va="center_baseline", fontsize=7.4, family=f,
                                color=INK2))
            xs += tw(s, 7.4, f)
    for i, (name, sub, kind) in enumerate(S.lanes):   # headers and lifelines
        fc, ec, tc, bc = BOXC[kind]
        x0, x1 = lanes[i]
        ax.add_patch(P.FancyBboxPatch((x0, Y(HEAD_T + HEAD_H)), x1 - x0, HEAD_H, boxstyle="round,pad=0,rounding_size=0.06",
                                      facecolor=fc, edgecolor=ec, lw=0.8, zorder=3))
        rects[f"header {i}"] = (x0, Y(HEAD_T + HEAD_H), x1, Y(HEAD_T))
        owned.append((f"header {i}", ax.text(cx[i], Y(HEAD_T + 0.165), name, ha="center", va="center", fontsize=8.2,
                                             fontweight="bold", color=tc, zorder=4)))
        owned.append((f"header {i}", ax.text(cx[i], Y(HEAD_T + 0.335), sub, ha="center", va="center", fontsize=6.8,
                                             color=bc, zorder=4)))
        ax.plot([cx[i], cx[i]], [Y(HEAD_T + HEAD_H), Y(seq_end)], color=MUTED, lw=0.7, ls=(0, (3, 3)), alpha=0.8,
                zorder=1)
    bar_rects = []
    for lane, t0, t1, spin in bars:              # activation bars
        fc, ec = BOXC[S.lanes[lane][2]][:2]
        ax.add_patch(P.Rectangle((cx[lane] - BAR_W / 2, Y(t1)), BAR_W, t1 - t0, facecolor=fc, edgecolor=ec, lw=0.7,
                                 hatch="/////" if spin else None, zorder=2))
        bar_rects.append((f"bar {lane}", (cx[lane] - BAR_W / 2, Y(t1), cx[lane] + BAR_W / 2, Y(t0))))

    def code_line(x, y, c, style, tc, bc, owner):
        s = c
        k = s.find("  # ")
        if k < 0:
            k = s.find("  // ")
        code, com = (s, "") if k < 0 else (s[:k], s[k:])
        if code.strip():
            owned.append((owner, ax.text(x, y, code, ha="left", va="center_baseline", fontsize=FS_C, family=MONO,
                                         color=MUTED if style == "mute" else tc,
                                         fontweight="bold" if style == "hl" else "normal", zorder=5)))
        if com:
            owned.append((owner, ax.text(x + len(code) * CW, y, com, ha="left", va="center_baseline", fontsize=FS_C,
                                         family=MONO, fontstyle="italic", color=MUTED if style == "mute" else bc,
                                         zorder=5)))

    for b in S.boxes.values():                   # step boxes
        fc, ec, tc, bc = BOXC[b.kind]
        name = f"box {b.n}"
        ax.add_patch(P.FancyBboxPatch((b.x0, Y(b.bot)), b.x1 - b.x0, b.h, boxstyle="round,pad=0,rounding_size=0.06",
                                      facecolor=fc, edgecolor=ec, lw=0.8, zorder=3))
        rects[name] = (b.x0, Y(b.bot), b.x1, Y(b.top))
        ty = Y(b.top + PADY + LH_T / 2)
        ax.add_patch(P.Circle((b.x0 + PADX + BADGE / 2, ty), BADGE / 2, facecolor=tc, edgecolor="none", zorder=4))
        ax.text(b.x0 + PADX + BADGE / 2, ty, str(b.n), ha="center", va="center", fontsize=7, fontweight="bold",
                color="white", zorder=5)
        owned.append((name, ax.text(b.x0 + PADX + BADGE + 0.07, ty, b.title, ha="left", va="center", fontsize=FS_T,
                                    fontweight="bold", color=tc, zorder=5)))
        for i, c in enumerate(b.code):
            code_line(b.x0 + PADX, Y(b.top + PADY + LH_T + (i + 0.5) * LH_C), _s(c),
                      None if isinstance(c, str) else c[1], tc, bc, name)
        for j, rl in enumerate(b.ref_lines):
            owned.append((name, ax.text(b.x0 + PADX, Y(b.top + PADY + LH_T + len(b.code) * LH_C + GAP_R + (j + 0.5) * LH_R),
                                        rl, ha="left", va="center", fontsize=FS_R, color=INK2, zorder=5)))
    for a in S.arrows:                           # arrows and their labels
        p0, p1 = (a["xa"], Y(a["ta"])), (a["xb"], Y(a["tb"]))
        kw = dict(color=INK2, lw=0.9, shrinkA=0, shrinkB=0, zorder=6)
        if a["dashed"]:                          # dashed shaft, solid head
            d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            q = (p1[0] - (p1[0] - p0[0]) / d * 0.09, p1[1] - (p1[1] - p0[1]) / d * 0.09)
            ax.add_patch(P.FancyArrowPatch(p0, q, arrowstyle="-", linestyle=(0, (3.2, 2.2)), **kw))
            ax.add_patch(P.FancyArrowPatch(q, p1, arrowstyle="-|>", mutation_scale=9, **kw))
        else:
            ax.add_patch(P.FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, **kw))
        f, dx, dt, ha, va = a["lab"]
        lx, ly = p0[0] + f * (p1[0] - p0[0]) + dx, p0[1] + f * (p1[1] - p0[1]) - dt
        if a["dashed"]:
            fc, ec, tc, _ = BOXC["mem"]
            box_kw = dict(boxstyle="round,pad=0.25,rounding_size=0.4", facecolor=fc, edgecolor=ec, lw=0.6)
        else:
            tc, box_kw = INK2, dict(boxstyle="square,pad=0.12", facecolor=SURFACE, edgecolor="none")
        labels.append((a["name"], ax.text(lx, ly, a["label"], ha=ha, va=va, fontsize=FS_L, color=tc, zorder=8,
                                          multialignment="center",
                                          bbox=box_kw)))
        src = f"box {a['a'][1]}" if a["a"][0] == "box" else None
        dst = f"box {a['b'][1]}" if a["b"][0] == "box" else None
        arrows_xy.append((a["name"], p0, p1, src, dst))
    # ---- the per-tile wait (bottom box)
    fc, ec, tc, bc = BOXC["gpu"]
    ax.add_patch(P.FancyBboxPatch((bx0, Y(b_bot)), bx1 - bx0, b_bot - b_top, boxstyle="round,pad=0,rounding_size=0.07",
                                  facecolor=fc, edgecolor=ec, lw=0.8, zorder=3))
    rects["bottom"] = (bx0, Y(b_bot), bx1, Y(b_top))
    owned.append(("bottom", ax.text(bx0 + PADX, Y(b_top + PADY + LH_T / 2), bb["title"], ha="left", va="center",
                                    fontsize=FS_T, fontweight="bold", color=tc, zorder=5)))
    owned.append(("bottom", ax.text(bx0 + PADX, Y(b_top + PADY + LH_T + LH_R / 2), fill(bb["refs"], marks), ha="left",
                                    va="center", fontsize=FS_R, color=INK2, zorder=5)))
    xc = bx0 + PADX
    for col, w in zip(cols, col_w):
        for i, (s, style) in enumerate(col):
            code_line(xc, Y(b_body + (i + 0.5) * LH_C), s, style, tc, bc, "bottom")
        xc += w + 0.4
    for i, s in enumerate(note_lines):
        owned.append(("bottom", ax.text(note_x, Y(b_body + (i + 0.5) * LH_N), s, ha="left", va="center",
                                        fontsize=FS_N, color=bc, zorder=5)))
    # ---- legend and notes
    handles = [P.Patch(facecolor=BOXC[k][0], edgecolor=BOXC[k][1], label=lab) for k, lab in
               (("cpu", "CPU thread"), ("gpu", "GPU kernel or stream"), ("nic", "NIC"),
                ("mem", "memory word (dashed arrow)"))]
    handles += [Lm.Line2D([], [], color=INK2, lw=0.9, label="call, launch, doorbell or completion"),
                Lm.Line2D([], [], color=INK2, lw=0.9, ls=(0, (3.2, 2.2)),
                          label="a value in memory that another column reads"),
                P.Patch(facecolor=BOXC["gpu"][0], edgecolor=BOXC["gpu"][1], label="activation: running"),
                P.Patch(facecolor=BOXC["gpu"][0], edgecolor=BOXC["gpu"][1], hatch="/////",
                        label="activation: spinning or polling")]
    leg = fig.legend(handles=handles, loc="upper left", ncol=4, frameon=False, fontsize=7.2, labelcolor=INK,
                     bbox_to_anchor=(MARGIN / W - 0.004, 1 - t_leg / H), handlelength=2.2, columnspacing=1.8,
                     borderaxespad=0)
    for i, s in enumerate(notes):
        free.append(ax.text(MARGIN, Y(t_notes + (i + 0.5) * 0.15), s, ha="left", va="center", fontsize=FS_N,
                            color=INK2))
    n_bad = check(fig, rects, owned, labels, arrows_xy, bar_rects, free, leg, W, H)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}  ({W:.2f} x {H:.2f} in, {n_bad} layout problems)")
    return n_bad


def check(fig, rects, owned, labels, arrows_xy, bar_rects, free, leg, W, H):
    """Print text outside its box, overlapping boxes, labels on boxes / bars / other labels / other arrows, arrows
    through boxes other than their ends, and anything outside the figure. Returns the number of problems."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()

    def ext(artist):
        p = artist.get_bbox_patch() if hasattr(artist, "get_bbox_patch") else None
        e = (p if p is not None else artist).get_window_extent(r)
        return e.x0 / DPI, e.y0 / DPI, e.x1 / DPI, e.y1 / DPI

    def inside(a, b, tol=0.012):
        return a[0] >= b[0] - tol and a[1] >= b[1] - tol and a[2] <= b[2] + tol and a[3] <= b[3] + tol

    def overlap(a, b, tol=0.0):
        return a[0] < b[2] - tol and b[0] < a[2] - tol and a[1] < b[3] - tol and b[1] < a[3] - tol

    bad = []
    for owner, t in owned:
        if not inside(ext(t), rects[owner]):
            bad.append(f"text leaves {owner}: {t.get_text()!r}")
    names = list(rects)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if overlap(rects[names[i]], rects[names[j]], 0.005):
                bad.append(f"{names[i]} overlaps {names[j]}")
    lab_ext = [(n, ext(t)) for n, t in labels]
    for n, e in lab_ext:
        for rn, rc in list(rects.items()) + bar_rects:
            if overlap(e, rc, 0.005):
                bad.append(f"label of {n} overlaps {rn}")
        for n2, e2 in lab_ext:
            if n2 > n and overlap(e, e2, 0.005):
                bad.append(f"labels of {n} and {n2} overlap")
    for n, p0, p1, src, dst in arrows_xy:
        d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        hit = set()
        for k in range(1, int(d / 0.01)):
            f = k * 0.01 / d
            if f * d < 0.03 or (1 - f) * d < 0.03:
                continue
            x, y = p0[0] + f * (p1[0] - p0[0]), p0[1] + f * (p1[1] - p0[1])
            for rn, (a, b, c, e) in rects.items():
                if rn not in (src, dst) and a + 0.015 < x < c - 0.015 and b + 0.015 < y < e - 0.015:
                    hit.add(rn)
            for n2, (a, b, c, e) in lab_ext:
                if n2 != n and a < x < c and b < y < e:
                    hit.add(f"label of {n2}")
        bad += [f"arrow {n} crosses {h}" for h in sorted(hit)]
    for t in [t for _, t in owned] + [t for _, t in labels] + free + [leg]:
        e = ext(t)
        if e[0] < 0.02 or e[1] < 0.02 or e[2] > W - 0.02 or e[3] > H - 0.02:
            bad.append(f"outside the figure: {getattr(t, 'get_text', lambda: 'legend')()!r}")
    le = ext(leg)
    for rn, rc in rects.items():
        if overlap(le, rc):
            bad.append(f"legend overlaps {rn}")
    for t in free:
        for rn, rc in rects.items():
            if overlap(ext(t), rc):
                bad.append(f"{t.get_text()!r} overlaps {rn}")
        if overlap(ext(t), le):
            bad.append(f"legend overlaps {t.get_text()!r}")
    for b in bad:
        print("  LAYOUT:", b)
    return len(bad)


def print_refs():
    for S in (verbs(), raw(), verbs_gdr()):
        print("==", S.title)
        for f, spec in S.refs() + list(S.bottom["marks"].values()):
            n = line_of(f, spec)
            print(f"  {f}:{n:<5} {src_lines(f)[n - 1].strip()[:96]}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--refs"]:
        print_refs()
        sys.exit(0)
    d = sys.argv[1] if len(sys.argv) > 1 else "docs/figs"
    bad = (render(verbs_gdr(), f"{d}/per-tile-verbs.png") + render(raw(), f"{d}/per-tile-raw.png") +
           render(verbs(), f"{d}/per-tile-verbs-relay.png"))
    sys.exit(1 if bad else 0)
