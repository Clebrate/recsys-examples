#!/usr/bin/env python3
"""Start-up and overlap timings of the raw GDAKI per-tile modes from traced requests (bench/grid.py --timeline).
    tools/ss_timeline.py results/<dir> [mode ...]        (default modes: every *.timeline.rank0.jsonl in the directory)
Per (mode, config, B, L), medians over the traced requests, in microseconds from the request's issue on the host:
  ret    the request graph's launch returned (host)
  g0     the graph's start stamp (first traced kernel)
  post   the post kernel started (raw GDAKI)
  db0    first doorbell rung
  pub1   first chunk step published
  a0     first attention started
  pubN   last progress word published (the post kernel's publisher is done; it exits right after)
  aN     last attention ended
  end    the host saw the request's output event
  pend   last doorbell stamp (raw_post_plan_kernel, level 3: the stamp after its watch words, about its end; level 3
         has no publisher, so pub1, pubN and ovl are empty: compare a0 with pend)
  att    attention duration: mean over layers of (attention end - attention start)
  gap    ops between attentions: mean over layers of (attention l+1 start - attention l end)
  ovl    a0 < pubN: the forward ran while the post kernel was still running (share of requests)
Single-stream mode (HPOC_RAW_PRELAUNCH=2): the forward's kernels can only overlap the post kernel through the PDL bridge,
so ovl = 0 with pubN well after a0 in the other modes would mean the overlap did not happen."""
import glob
import json
import os
import statistics
import sys


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) / 1e3 if xs else float("nan")


def main():
    d = sys.argv[1]
    modes = sys.argv[2:]
    files = sorted(glob.glob(os.path.join(d, "*.timeline.rank0.jsonl")))
    rows = {}
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if modes and r["mode"] not in modes:
                continue
            rows.setdefault((r["mode"], r["config"], int(r["B"]), int(r["L"])), []).append(r)
    hdr = f"{'mode':16s} {'cell':10s} {'ret':>6s} {'g0':>6s} {'post':>6s} {'db0':>6s} {'pub1':>7s} {'a0':>7s} {'pubN':>8s} {'aN':>8s} {'end':>8s} {'pend':>6s} {'att':>6s} {'gap':>6s} {'ovl':>5s}"
    print(hdr)
    for (m, c, B, L), rs in sorted(rows.items(), key=lambda kv: (kv[0][0], "SML".index(kv[0][1]), kv[0][2], kv[0][3])):
        def col(fn):
            out = []
            for r in rs:
                try:
                    out.append(fn(r))
                except (KeyError, IndexError, TypeError, ValueError):
                    out.append(None)
            return out
        ret = col(lambda r: r["host"][2])
        end = col(lambda r: r["host"][3])
        g0 = col(lambda r: r["g0"])
        post = col(lambda r: r.get("pub_start"))
        db0 = col(lambda r: min(x for x in r["pub_db"] if x is not None))
        pub1 = col(lambda r: min(t for l_, v, t in r["pub_ev"] if t is not None))
        pubn = col(lambda r: max(t for l_, v, t in r["pub_ev"] if t is not None))
        a0 = col(lambda r: r["attn"][0][0])
        an = col(lambda r: max(a[1] for a in r["attn"] if a[1] is not None))
        def gap(r):
            a = r["attn"]
            g = [a[i + 1][0] - a[i][1] for i in range(len(a) - 1) if a[i + 1][0] is not None and a[i][1] is not None]
            return sum(g) / len(g) if g else None
        gp = col(gap)
        pend = col(lambda r: max(x for x in r["pub_db"] if x is not None))
        att = col(lambda r: sum(a[1] - a[0] for a in r["attn"]) / len(r["attn"]))
        ov = [x < y for x, y in zip(a0, pubn) if x is not None and y is not None]
        ovl = f"{sum(ov) / len(ov):.2f}" if ov else "-"
        cell = f"{c}{B}x{L / 1024:g}k"
        print(f"{m:16s} {cell:10s} {med(ret):6.1f} {med(g0):6.1f} {med(post):6.1f} {med(db0):6.1f} {med(pub1):7.1f} "
              f"{med(a0):7.1f} {med(pubn):8.1f} {med(an):8.1f} {med(end):8.1f} {med(pend):6.1f} {med(att):6.2f} {med(gp):6.2f} {ovl:>5s}")


if __name__ == "__main__":
    main()
