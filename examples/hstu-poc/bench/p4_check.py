"""P4 correctness under a slow producer (study doc §5.4): each wait variant must produce the same output as
the 5'a reference even when posting is delayed and the local KV rows are zeroed before the request (a variant that
does not really wait computes on zeros). Negative control: 'nowait' (copied kernel, no wait at all) must differ.
Runs on 2 nodes like p2.py:  scripts/srun2.sh -j J -n 1 -- python bench/p4_check.py --transport raw|gin|verbs"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2 import NICS, WORKER_CORES, fill_pool  # noqa: E402

from hstu_poc import dist as hd  # noqa: E402
from hstu_poc.ext import ext  # noqa: E402
from hstu_poc.kvsource import GinKVSource, RawGdakiSource, RemoteKV, VerbsKVSource  # noqa: E402
from hstu_poc.model import CONFIGS, HSTU, Batch  # noqa: E402


class NoWait:
    """Negative control: copied kernel, no wait kernel, no in-kernel wait."""
    def __init__(self, src):
        self.src = src

    def __call__(self, l, q, K, V, b, model):
        from hstu_poc.attn_ext import hstu_fwd
        return hstu_fwd(q, K, V, b.cu_q, b.cu_k, b.max_q, b.max_k, model.cfg.max_len, b.num_targets, model.alpha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transport", required=True, choices=["gin", "verbs", "raw"])
    ap.add_argument("--config", default="M")
    ap.add_argument("--B", type=int, default=2)
    ap.add_argument("--L", type=int, default=4096)
    ap.add_argument("--C", type=int, default=256)
    ap.add_argument("--slow-ms", type=float, default=2.0)
    ap.add_argument("--pool-gb", type=float, default=16)
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--variants", default="5a,copy,pdl,fused,pdl_early,tile,nowait", help="5a first: the reference")
    ap.add_argument("--trials", type=int, default=3, help="requests per variant (data check without a slow producer: "
                    "--slow-ms 0 --trials 2000 --variants 5a,tile). Keep a run under ~15 min: the store rank waits "
                    "for the end in one gloo barrier")
    ap.add_argument("--tuned", action="store_true", help="latency options on (GDAKI: zero-copy descriptor, side-branch "
                    "post; GIN: adaptive contexts; CPU verbs: spinning worker, inline posting)")
    a = ap.parse_args()
    assert a.variants.split(",")[0] == "5a", "the first variant must be 5a (the reference output)"
    rank, world, local = hd.init()
    n = world // 2
    infer = rank < n
    peer = rank + n if infer else rank - n
    E = ext()

    def tune(src):
        src.zc = src.side_post = src.adapt_ctx = a.tuned
        return src
    RemoteKV.variants = 1                     # the same users for every request: identical data across variants
    pool = int(a.pool_gb) * 2**30
    if a.transport == "gin":
        uid = hd.bcast(E.gin_unique_id() if rank == 0 else None)
        tr = E.GinKV(uid, rank, world, pool, not infer, n_ctx=6, queue_depth=2048, strong_signals=True, n_signals=4)
        make = lambda cfg: tune(GinKVSource(cfg, tr, E, peer, pool, n_ctx=4))  # noqa: E731
    elif a.transport == "raw":
        tr = E.RawGdaki(NICS[local], pool, 4, 4096) if infer else E.VerbsKV(NICS[local], pool, False, 4, 64, 0, -1)
        infos = hd.gather(tr.local_info())
        tr.connect(infos[peer])
        make = lambda cfg: tune(RawGdakiSource(cfg, tr, E, pool))  # noqa: E731
    else:
        tr = E.VerbsKV(NICS[local], pool, infer, 4, 64, 0, WORKER_CORES[local])
        infos = hd.gather(tr.local_info())
        tr.connect(infos[peer])
        if infer and a.tuned:
            tr.set_spin(True)
            tr.set_inline_post(True)
        make = lambda cfg: VerbsKVSource(cfg, tr, E, pool)  # noqa: E731
    if not infer:
        fill_pool(E, tr.local(), a.seed)
    hd.barrier()
    if infer:
        cfg = CONFIGS[a.config]
        model = HSTU(cfg)
        b = Batch([a.L] * a.B, [a.C] * a.B)
        items = torch.randint(0, cfg.n_items, (b.total_q,), device="cuda", generator=torch.Generator("cuda").manual_seed(5))
        out, ref = {}, None
        with torch.inference_mode():
            for variant in a.variants.split(","):
                slow = 0 if variant == "5a" else int(a.slow_ms * 1e6)
                # nowait: the copied kernel without any wait; for the raw GDAKI single-stream levels (HPOC_RAW_PRELAUNCH
                # >= 2) inside their own graph (tile setup, post kernel first). With level 3 it shows the forward runs
                # ahead of the transfer; level 2 runs the forward only after the whole transfer, so there it cannot differ
                single = variant == "nowait" and int(os.environ.get("HPOC_RAW_PRELAUNCH", 0)) >= 2 and a.transport == "raw"
                src = make(cfg).p4_init("tile" if single else ("copy" if variant == "nowait" else variant), slow_ns=slow)
                if variant == "nowait":
                    src.attn_fn = NoWait(src)
                src.setup(b)
                # posting outside the request graph (CPU verbs, raw GDAKI post graph): launch, sleep, then post; the raw GDAKI
                # single-stream post kernel is inside the graph and spins slow_ns after its trigger instead
                verbs = isinstance(src, VerbsKVSource) or (getattr(src, "pre_launch", 0) == 1 and src.p4 == "tile")
                res = {}

                def fwd():
                    src.start()
                    x = model.embed(items, None, b.pos_q)
                    res["y"] = model.forward_cached(x, b, src.kv, before_attn=src.before_attn, attn_fn=src.attn_fn)
                    src.end()

                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):      # warm-up (also builds the copied kernel on first use)
                    src.pre_replay(0)
                    fwd()
                    if hasattr(src, "post_replay"):
                        src.post_replay(0)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                keep = bool(getattr(src, "keep_graph", False))   # raw GDAKI single stream: edge added after capture
                g = torch.cuda.CUDAGraph(keep_graph=keep)
                with torch.cuda.graph(g):
                    fwd()
                if keep:
                    src.graph_fixup(g)
                src.eager = False                   # graph replays: split posting allowed
                if hasattr(src, "capture_post"):
                    src.capture_post()
                for trial in range(a.trials):
                    torch.cuda.synchronize()
                    src.buf.zero_()                 # history rows must come from this request's transfer
                    torch.cuda.synchronize()
                    if verbs and slow:              # slow producer on the CPU side: launch first, post later
                        src.post_after_launch = True
                        src.pre_replay(0)
                        g.replay()
                        time.sleep(a.slow_ms / 1e3)
                        src.post_now()
                        if getattr(src, "split_post", 0) and src.p4 == "tile":
                            time.sleep(a.slow_ms / 1e3)     # split posting: the second part later still
                            src.post_replay(0)
                        src.post_after_launch = False
                    else:
                        src.pre_replay(0)
                        g.replay()
                        if hasattr(src, "post_replay"):
                            src.post_replay(0)
                    torch.cuda.synchronize()
                    y = res["y"].float()
                    if ref is None:                 # the first request of 5a is the reference output
                        ref = y.clone()
                    out.setdefault(variant, []).append(float((y - ref).abs().max()))
                del g
                src.release()
        mech = ""
        if a.transport == "verbs":   # which per-tile progress path the 'tile' variant used
            V = VerbsKVSource
            mech = (f"; per-tile progress: GPU word stored through GDRCopy at {tr.progress_gdr_ptr():#x}, wait mode "
                    f"{'4 (system-scope acquire)' if V.gdr == 2 else '5 (gpu-scope acquire)'}" if V.gdr else
                    "; per-tile progress: host word read by the attention "
                    "(mode 4)" if V.direct else f"; per-tile progress: host word + relay v{V.relay_v} (mode 3)")
        print(f"P4 slow-producer check, {a.transport}, {a.config} B={a.B} L={a.L} C={a.C}, posting delayed "
              f"{a.slow_ms} ms, KV rows zeroed before each request, {a.trials} requests per variant{mech}:")
        for v, diffs in out.items():
            expect_equal = v != "nowait"
            ok = all(d == 0.0 for d in diffs) if expect_equal else all(d > 0.0 for d in diffs)
            nan = sum(d != d for d in diffs)
            shown = (', '.join(f'{d:.3g}' for d in diffs) if len(diffs) <= 5 else
                     f"non-zero in {sum(d != 0.0 for d in diffs)} of {len(diffs)} (NaN in {nan}), largest "
                     f"{max((d for d in diffs if d == d), default=0.0):.3g}")
            print(f"  {v:7s} max |output - 5a| per trial: {shown}  ->  "
                  f"{'PASS' if ok else 'FAIL'} ({'must equal' if expect_equal else 'must differ'})", flush=True)
    hd.barrier()
    tr.destroy()


if __name__ == "__main__":
    main()
