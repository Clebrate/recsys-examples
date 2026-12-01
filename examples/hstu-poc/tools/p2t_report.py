#!/usr/bin/env python3
"""P2t report: the fastest RDMA implementation per request size (plain-run latency, host clock), from results/p2t.
    tools/p2t_report.py results/p2t --best docs/figs/best-impl.png --ablation docs/figs/opt-ablation.png \
        --bound docs/figs/rdma-vs-bound.png [--md]
Modes: transport.level.variant (transport verbs|raw|gdaki|proxy; level b = basic implementation, t = every latency
option, zc / spin / ac = one option alone, b2 = basic again for run-to-run noise; variant 5a|pdl|pdl_early|fused|tile),
plus recompute and local. Latency = host-clock mean (request issued -> output seen complete)."""
import argparse
import glob
import json
import math
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
TNAME = {"verbs": "CPU verbs", "raw": "raw GDAKI", "gdaki": "GIN-GDAKI", "proxy": "GIN-Proxy"}
TSHORT = {"verbs": "verbs", "raw": "raw", "gdaki": "GIN-G", "proxy": "GIN-P"}
VNAME = {"5a": "wait kernel", "pdl": "PDL", "pdl_early": "PDL early release", "fused": "fused wait", "tile": "per-tile wait"}
VSHORT = {"5a": "wait", "pdl": "pdl", "pdl_early": "early", "fused": "fused", "tile": "tile"}
TCOL = {"verbs": "#2a78d6", "raw": "#1baf7a", "gdaki": "#6250d6", "proxy": "#eda100"}
KV = {"S": 6 * 1024, "M": 32 * 1024, "L": 64 * 1024}
LAYERS = {"S": 3, "M": 8, "L": 8}
BASE = "verbs.b.5a"
# each mechanism's per-tile wait with every option (CPU verbs: + split posting and the progress word stored into GPU
# memory through GDRCopy, read with a system-scope acquire; raw GDAKI: + exclusive queue pairs, publisher warp and
# post graph); the other CPU verbs and raw GDAKI per-tile rows are options of these (ablations)
FINAL_TILE = {"verbs": "verbs.t4s.tile", "raw": "raw.pl.tile", "gdaki": "gdaki.t.tile", "proxy": "proxy.t.tile"}
ABLATED_TILE = {"verbs.t.tile": "all options, per-tile wait with a relay kernel, no split posting",
                "verbs.t2.tile": "all options, per-tile wait with the one-read relay kernel",
                "verbs.t4.tile": "all options, per-tile wait, gpu-scope acquire of the progress",
                "raw.t.tile": "all options, per-tile wait without exclusive queue pairs, publisher warp and post graph",
                "raw.t2.tile": "all options, per-tile wait without post graph"}
PAIRS = [("raw.pl.tile", "verbs.t4s.tile", "raw GDAKI per-tile vs CPU verbs per-tile"),
         ("gdaki.t.tile", "verbs.t4s.tile", "GIN-GDAKI per-tile vs CPU verbs per-tile"),
         ("proxy.t.tile", "verbs.t4s.tile", "GIN-Proxy per-tile vs CPU verbs per-tile"),
         ("verbs.t4s.tile", "verbs.t.fused", "CPU verbs per-tile vs its fused wait"),
         ("raw.pl.tile", "raw.t.fused", "raw GDAKI per-tile vs its fused wait"),
         ("gdaki.t.tile", "gdaki.t.fused", "GIN-GDAKI per-tile vs its fused wait"),
         ("proxy.t.tile", "proxy.t.fused", "GIN-Proxy per-tile vs its fused wait"),
         ("verbs.t4s.tile", "verbs.t2.tile", "CPU verbs per-tile: GPU-memory progress word vs one-read relay kernel"),
         ("verbs.t4s.tile", "verbs.t4.tile", "CPU verbs per-tile: system-scope vs gpu-scope acquire of the progress"),
         ("verbs.t4s.tile", "verbs.t.tile", "CPU verbs per-tile: with vs without split posting and GPU-memory progress"),
         ("verbs.t2.tile", "verbs.t.tile", "CPU verbs per-tile with a relay kernel: with vs without split posting and one-read relay"),
         ("raw.t2.tile", "raw.t.tile", "raw GDAKI per-tile: with vs without exclusive queue pairs and publisher warp"),
         ("raw.pl.tile", "raw.t2.tile", "raw GDAKI per-tile: with vs without post graph"),
         ("raw.pl.tile", "raw.t.tile", "raw GDAKI per-tile: with vs without post graph, exclusive queue pairs and publisher warp"),
         ("verbs.t4s.tile", BASE, "CPU verbs per-tile vs basic CPU verbs"),
         ("raw.pl.tile", BASE, "raw GDAKI per-tile vs basic CPU verbs")]


def load(d):
    rows = []
    for f in glob.glob(f"{d}/*.jsonl"):
        rows += [json.loads(x) for x in open(f) if x.strip()]
    lat, bad = {}, 0
    for r in rows:
        if "skipped" in r or "host_mean_ms" not in r:
            continue
        lat[(r["mode"], r["config"], int(r["B"]), int(r["L"]))] = r["host_mean_ms"]
        bad += int(r.get("check_bad_words") or 0)
    return lat, bad


def rdma_modes(lat):
    return sorted({k[0] for k in lat if k[0].count(".") == 2 and not k[0].split(".")[1] == "b2"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--best", required=True)
    ap.add_argument("--ablation", required=True)
    ap.add_argument("--bound", required=True)
    ap.add_argument("--md", action="store_true")
    ap.add_argument("--compare", default=None,
                    help="comma list of the implementations that compete for 'fastest' at every point (default: all)")
    a = ap.parse_args()
    lat, bad = load(a.dir)
    modes = rdma_modes(lat)
    cmp_modes = [m for m in modes if not a.compare or m in a.compare.split(",")]
    cells = sorted({k[1:] for k in lat if k[0] == BASE})
    # run-to-run noise: the basic CPU-verbs run repeated (b2) on the small grid
    rep = [abs(lat[("verbs.b2.5a",) + c] / lat[(BASE,) + c] - 1) for c in cells if ("verbs.b2.5a",) + c in lat]
    noise = float(np.percentile(rep, 95)) if rep else 0.01
    # best RDMA per cell, over the comparison set
    best = {}
    for c in cells:
        cand = [(lat[(m,) + c], m) for m in cmp_modes if (m,) + c in lat]
        if cand:
            best[c] = min(cand)
    cfgs = [c for c in ("S", "M", "L") if any(x[0] == c for x in cells)]

    # ---- figure 1: fastest implementation per request, overall and without a CPU core, over the whole grid ----
    small = [c for c in cells if sum(1 for m in modes if (m,) + c in lat) >= 20]   # every implementation measured
    nocpu = lambda m: m.split(".")[0] in ("raw", "gdaki")  # noqa: E731   (GIN-Proxy's proxy thread holds a core)

    def best_of(c, sel):
        cand = [(lat[(m,) + c], m) for m in cmp_modes if (m,) + c in lat and sel(m)]
        return min(cand) if cand else None

    def tile_name(m):
        t = m.split(".")[0]
        return ABLATED_TILE[m] if m in ABLATED_TILE and FINAL_TILE[t] in modes else None

    panels = (("fastest", lambda m: True), ("fastest without a CPU core (raw GDAKI, GIN-GDAKI)", nocpu))
    fig, axes = plt.subplots(len(cfgs), 2, figsize=(15, 2.75 * len(cfgs)), dpi=140, facecolor=SURFACE, squeeze=False)
    for row, cf in zip(axes, cfgs):
        Ls = sorted({c[2] for c in cells if c[0] == cf})
        Bs = sorted({c[1] for c in cells if c[0] == cf})
        for ax, (title, sel) in zip(row, panels):
            ax.set_facecolor(SURFACE)
            M = np.full((len(Bs), len(Ls)), np.nan)
            for i, B in enumerate(Bs):
                for j, L in enumerate(Ls):
                    c = (cf, B, L)
                    b = best_of(c, sel) if (BASE,) + c in lat else None
                    if b is None:
                        continue
                    g = 1 - b[0] / lat[(BASE,) + c]
                    M[i, j] = 100 * g
                    t, lv, v = b[1].split(".")
                    chg = f"{-100 * g:+.1f}%".replace("-", "\u2212")   # latency change: negative = faster
                    ax.text(j, i, f"{TSHORT[t]}\n{VSHORT[v]}\n{chg}" if abs(g) > noise else "≈\nbasic",
                            ha="center", va="center", fontsize=5.6, color=INK if 100 * g < 6 else SURFACE)
            ax.imshow(M, cmap="Greens", vmin=0, vmax=10, aspect="auto", origin="lower")
            ax.set_xticks(range(len(Ls)))
            ax.set_xticklabels([f"{L / 1024:g}k" for L in Ls], fontsize=7.5, color=INK2)
            ax.set_yticks(range(len(Bs)))
            ax.set_yticklabels(Bs, fontsize=7.5, color=INK2)
            ax.set_title(f"config {cf}: {title}", color=INK, fontsize=9.5, loc="left")
            for sp in ax.spines.values():
                sp.set_color(GRID)
        row[0].set_ylabel("batch size B (users)", color=INK2, fontsize=8.5)
    for ax in axes[-1]:
        ax.set_xlabel("history length (tokens)", color=INK2, fontsize=8.5)
    def cand_desc():
        order = ["5a", "pdl", "pdl_early", "fused", "tile"]
        parts = []
        for t in ("verbs", "raw", "gdaki", "proxy"):
            vs = sorted({m.split(".")[2] for m in cmp_modes if m.split(".")[0] == t and m != BASE}, key=order.index)
            if vs:
                parts.append(f"{TNAME[t]} " + " and ".join(VNAME[v] for v in vs))
        return "Candidates at every point: basic CPU verbs; " + "; ".join(parts) + " (each with every option)"
    cand_txt = (cand_desc() if a.compare else
                f"History ≤ 4k with B ≤ 8: all {len(modes)} implementations measured; elsewhere the basic, fused-wait "
                f"and per-tile implementations of every mechanism")
    fig.suptitle(f"Fastest RDMA implementation per request and its latency vs basic CPU verbs (negative = faster; "
                 f"'≈ basic': within run-to-run noise, {100 * noise:.2f}%)\n{cand_txt}",
                 color=INK, fontsize=9.5, y=1.0, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(a.best, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", a.best)

    # ---- figure 2: ablation on the smallest requests (0.5k history, one user), where the options matter ----
    reps = [c for c in (("S", 1, 512), ("M", 1, 512), ("L", 1, 512)) if (BASE,) + c in lat]
    trs = [t for t in ("verbs", "raw", "gdaki", "proxy") if any(m.startswith(t + ".") for m in modes)]
    order = ["b.5a", "zc.5a", "spin.5a", "ac.5a", "t.5a", "t.pdl", "t.pdl_early", "t.fused", "t.tile", "t2.tile",
             "t4.tile", "t4s.tile", "pl.tile"]
    oname = {"b.5a": "basic", "zc.5a": "zero-copy descriptor only", "spin.5a": "spinning worker only",
             "ac.5a": "adaptive contexts only", "t.5a": "all options, wait kernel", "t.pdl": "all options, PDL",
             "t.pdl_early": "all options, PDL early release", "t.fused": "all options, fused wait",
             "t.tile": "all options, per-tile wait", "t2.tile": "all options, per-tile wait",
             "t4.tile": "all options, per-tile wait", "t4s.tile": "all options, per-tile wait",
             "pl.tile": "all options, per-tile wait"}
    rowsx = [(t, o) for t in trs for o in order if any((f"{t}.{o}",) + c in lat for c in reps)]
    fig, axes = plt.subplots(1, len(reps), figsize=(3.3 * len(reps) + 1.8, 0.24 * len(rowsx) + 1.2), dpi=140,
                             facecolor=SURFACE, squeeze=False, sharey=True)
    ys = np.arange(len(rowsx))[::-1]
    for ax, c in zip(axes[0], reps):
        ax.set_facecolor(SURFACE)
        base = lat[(BASE,) + c]
        for y, (t, o) in zip(ys, rowsx):
            m = f"{t}.{o}"
            if (m,) + c not in lat:
                continue
            v = 100 * (lat[(m,) + c] / base - 1)
            ax.barh(y, v, height=0.72, color=TCOL[t], alpha=0.45 if o == "b.5a" else 1.0, zorder=3)
            ax.text(v + (0.4 if v >= 0 else -0.4), y, f"{v:+.1f}".replace("-", "\u2212"), va="center",
                    ha="left" if v >= 0 else "right",
                    fontsize=6.5, color=INK2)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.axvspan(-100 * noise, 100 * noise, color=GRID, alpha=0.7, zorder=1)
        ax.set_title(f"config {c[0]}  (basic CPU verbs {base * 1e3:.0f} µs)", color=INK, fontsize=9, loc="left")
        ax.set_xlabel("latency vs basic CPU verbs (%), negative = faster", color=INK2, fontsize=8)
        ax.grid(True, axis="x", color=GRID, lw=0.6, zorder=0)
        ax.tick_params(colors=INK2, labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        lo, hi = ax.get_xlim()
        ax.set_xlim(min(lo, -9.5) - 2.5, hi + 3)
    axes[0][0].set_yticks(ys)
    axes[0][0].set_yticklabels([f"{TNAME[t]}: {tile_name(f'{t}.{o}') or oname[o]}" for t, o in rowsx], fontsize=7.5,
                               color=INK)
    fig.suptitle("Options and wait variants on the smallest requests (0.5k history, one user): latency vs "
                 "basic CPU verbs, negative = faster; grey band = run-to-run noise", color=INK, fontsize=9.5, y=1.0, x=0.01, ha="left")
    fig.savefig(a.ablation, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", a.ablation)

    # ---- figure 3: distance to the lower bound, basic vs best ----
    big = [c[1] * c[2] * KV[c[0]] / (best[c][0] / 1e3) for c in cells if c in best and c[1] * c[2] * KV[c[0]] >= 4e9]
    bw = float(np.median(big)) if big else 49.4e9          # measured line rate (largest requests)
    print(f"measured line rate (median over requests >= 4 GB): {bw / 1e9:.2f} GB/s")
    fig, ax = plt.subplots(figsize=(6.6, 3.6), dpi=140, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for lab, fn, col, mk in (("basic CPU verbs", lambda c: lat.get((BASE,) + c), MUTED, "o"),
                             ("fastest implementation", lambda c: best.get(c, (None,))[0], "#1baf7a", "^")):
        xs, ys = [], []
        for c in cells:
            v, loc = fn(c), lat.get(("local",) + c)
            if v is None or loc is None:
                continue
            cf, B, L = c
            lb = max(loc, B * L * KV[cf] / bw * 1e3)
            xs.append(B * L * KV[cf])
            ys.append(100 * (v / lb - 1))
        ax.scatter(xs, ys, s=9, color=col, marker=mk, alpha=0.8, lw=0, label=lab, zorder=3)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("bytes fetched per request", color=INK2, fontsize=8.5)
    ax.set_ylabel("latency above the ideal bound (%)", color=INK2, fontsize=8.5)
    ax.grid(True, which="both", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(colors=INK2, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.legend(loc="upper right", frameon=False, fontsize=8, labelcolor=INK)
    ax.set_title(f"Remote fetch above the ideal bound max(local-hit latency, bytes ÷ {bw / 1e9:.1f} GB/s)", color=INK,
                 fontsize=9.5, loc="left")
    fig.savefig(a.bound, bbox_inches="tight", facecolor=SURFACE)
    print("wrote", a.bound)

    if not a.md:
        return
    print(f"\nData checks: {bad} mismatched words. Run-to-run noise (basic CPU verbs repeated): median "
          f"{100 * np.median(rep):.2f}%, 95th percentile {100 * noise:.2f}%, max {100 * max(rep):.2f}% over {len(rep)} cells")
    # gains of the best implementation over basic verbs, and of each transport's best over its basic
    print("\n**Gain over basic CPU verbs: fastest implementation ; fastest without a CPU core ('·' = within noise)**\n")
    for cf in cfgs:
        Ls = sorted({c[2] for c in cells if c[0] == cf})
        Bs = sorted({c[1] for c in cells if c[0] == cf})
        print(f"\n{cf}: | B \\ L | " + " | ".join(f"{L / 1024:g}k" for L in Ls) + " |")
        print("|---|" + "---|" * len(Ls))
        for B in Bs:
            cellstr = []
            for L in Ls:
                c = (cf, B, L)
                if (BASE,) + c not in lat:
                    cellstr.append("–")
                    continue
                out = []
                for sel in (lambda m: True, nocpu):
                    b = best_of(c, sel)
                    g = 1 - b[0] / lat[(BASE,) + c]
                    t, lv, v = b[1].split(".")
                    out.append(f"{100 * g:+.1f}% {TSHORT[t]}/{VSHORT[v]}" if abs(g) > noise else "·")
                cellstr.append(" ; ".join(out))
            print(f"| {B} | " + " | ".join(cellstr) + " |")
    print("\n**How often each combination is the fastest or within noise of it, cells with only basic / fused / "
          "per-tile measured (history ≥ 6k or B ≥ 16)**\n")
    big_cells = [c for c in cells if c not in small and c in best]
    score = defaultdict(int)
    for c in big_cells:
        for m in modes:
            if (m,) + c in lat and lat[(m,) + c] <= best[c][0] * (1 + noise):
                score[m] += 1
    for m, n in sorted(score.items(), key=lambda x: -x[1])[:12]:
        print(f"- {m}: {n} of {len(big_cells)}")
    print("\n**Per transport: tuned (best wait variant) vs its own basic implementation, small grid**\n")
    print("| Transport | median gain | max gain (where) | best variant most often |")
    print("|---|---|---|---|")
    for t in trs:
        gains, wins = [], defaultdict(int)
        for c in small:
            if (f"{t}.b.5a",) + c not in lat:
                continue
            tmodes = {v: (FINAL_TILE[t] if v == "tile" and FINAL_TILE[t] in modes else f"{t}.t.{v}") for v in VSHORT}
            tv = [(lat[(tm,) + c], v) for v, tm in tmodes.items() if (tm,) + c in lat]
            if not tv:
                continue
            bt, bv = min(tv)
            gains.append((1 - bt / lat[(f"{t}.b.5a",) + c], c))
            wins[bv] += 1
        if gains:
            g = sorted(gains)
            print(f"| {TNAME[t]} | {100 * np.median([x[0] for x in g]):+.1f}% | {100 * g[-1][0]:+.1f}% "
                  f"({g[-1][1][0]}, B={g[-1][1][1]}, L={g[-1][1][2]}) | {max(wins, key=wins.get)} "
                  f"({dict(wins)}) |")
    print("\n**Wait variants (all options on): change vs the wait kernel, per transport (small grid)**\n")
    print("| Transport | PDL | PDL early release | fused wait | per-tile wait |")
    print("|---|---|---|---|---|")
    for t in trs:
        cols = []
        for v in ("pdl", "pdl_early", "fused", "tile"):
            vm = FINAL_TILE[t] if v == "tile" and FINAL_TILE[t] in modes else f"{t}.t.{v}"
            ch = [lat[(vm,) + c] / lat[(f"{t}.t.5a",) + c] - 1 for c in small
                  if (vm,) + c in lat and (f"{t}.t.5a",) + c in lat]
            cols.append(f"{100 * min(ch):+.1f} … {100 * max(ch):+.1f}% (median {100 * np.median(ch):+.1f}%)" if ch else "–")
        print(f"| {TNAME[t]} | " + " | ".join(cols) + " |")
    # overall ranking of combinations: how often each is fastest or within noise of the fastest
    print("\n**How often each combination is the fastest or within noise of it (small grid cells)**\n")
    score = defaultdict(int)
    for c in small:
        bt = best[c][0]
        for m in modes:
            if (m,) + c in lat and lat[(m,) + c] <= bt * (1 + noise):
                score[m] += 1
    for m, n in sorted(score.items(), key=lambda x: -x[1])[:12]:
        print(f"- {m}: {n} of {len(small)}")
    # distance to the bounds: T = bytes ÷ line rate, local = local-hit latency (the compute alone), n = layers
    ideal_lat = {}
    dist_i, dist_l = [], []
    for c in cells:
        loc = lat.get(("local",) + c)
        if loc is None or c not in best:
            continue
        cf, B, L = c
        nb = B * L * KV[cf]
        T = nb / bw * 1e3
        ideal_lat[c] = max(loc, T)
        dist_i.append((best[c][0] / ideal_lat[c] - 1, nb, c, best[c][1]))
        per_layer = [lat[(m,) + c] for m in cmp_modes if (m,) + c in lat and not m.endswith(".tile")]
        if per_layer:   # a wait per layer: layer l's compute starts only after all of layer l has landed
            dist_l.append((min(per_layer) / max(T + loc / LAYERS[cf], T / LAYERS[cf] + loc) - 1, nb, c))
    q = lambda xs: f"median {100 * np.median(xs):+.1f}%, min {100 * min(xs):+.1f}%, max {100 * max(xs):+.1f}%"  # noqa: E731
    print("\n**Distance to the bounds** (line rate", f"{bw / 1e9:.2f} GB/s)\n")
    print(f"- fastest per-layer implementation vs max(T + local/n, T/n + local): {q([x[0] for x in dist_l])} "
          f"over {len(dist_l)} cells")
    for lab, sel in (("≥ 30 MB", lambda x: x[1] >= 30e6), ("< 30 MB", lambda x: x[1] < 30e6)):
        xs = sorted((x for x in dist_i if sel(x)), key=lambda x: -x[0])
        print(f"- fastest implementation vs the ideal bound max(T, local), requests {lab}: "
              f"{q([x[0] for x in xs])} over {len(xs)} cells; largest: " +
              ", ".join(f"{x[2][0]} B={x[2][1]} {x[2][2] / 1024:g}k {100 * x[0]:+.1f}% ({x[3]})" for x in xs[:5]))
    # break-even with the best RDMA vs recompute, per config and B (every cell measured with both)
    print("\n**Latency break-even vs recompute: basic CPU verbs / best RDMA / ideal RDMA (fetch = max(T, local))**\n")
    for cf in cfgs:
        for B in sorted({c[1] for c in cells if c[0] == cf}):
            Ls = sorted({c[2] for c in cells if c[0] == cf and c[1] == B})
            out = []
            for fn in (lambda c: lat.get((BASE,) + c), lambda c: best.get(c, (None,))[0], lambda c: ideal_lat.get(c)):
                pts = [(L, lat[("recompute", cf, B, L)] / fn((cf, B, L))) for L in Ls
                       if ("recompute", cf, B, L) in lat and fn((cf, B, L))]
                be = None
                for (l0, r0), (l1, r1) in zip(pts, pts[1:]):
                    if r0 < 1 <= r1:
                        be = math.exp(math.log(l0) + (0 - math.log(r0)) * (math.log(l1) - math.log(l0)) /
                                      (math.log(r1) - math.log(r0)))
                out.append(f"{be / 1024:.1f}k" if be else "–")
            print(f"- {cf} B={B}: {out[0]} / {out[1]} / {out[2]}")
    # comparisons on this pair, per pair of implementations: over the small grid and over every point measured with both
    where = lambda c: f"{c[0]}, {c[1]} user{'s' if c[1] > 1 else ''}, {c[2] / 1024:g}k"  # noqa: E731
    print(f"\n**Comparisons on this pair: first vs second (negative = first faster; tie = within {100 * noise:.2f}%)**\n")
    print("| Comparison | points | median | range | faster / tie / slower |")
    print("|---|---|---|---|---|")
    for m1, m2, lab in PAIRS:
        seen = None
        for scope, cs in (("history ≤ 4k, B ≤ 8", small), ("every point", cells)):
            ch = sorted((lat[(m1,) + c] / lat[(m2,) + c] - 1, c) for c in cs if (m1,) + c in lat and (m2,) + c in lat)
            if not ch or len(ch) == seen:
                continue
            seen = len(ch)
            f_, s_ = sum(x < -noise for x, _ in ch), sum(x > noise for x, _ in ch)
            print(f"| {lab} ({scope}) | {len(ch)} | {100 * np.median([x for x, _ in ch]):+.1f}% | "
                  f"{100 * ch[0][0]:+.1f}% ({where(ch[0][1])}) … {100 * ch[-1][0]:+.1f}% ({where(ch[-1][1])}) | "
                  f"{f_} / {len(ch) - f_ - s_} / {s_} |")
    # the fastest implementation's gain over basic CPU verbs, per config and B (largest gain and where)
    print("\n**Fastest implementation vs basic CPU verbs: largest gain per config and B (latency change)**\n")
    for cf in cfgs:
        for B in sorted({c[1] for c in cells if c[0] == cf}):
            g = sorted((best[c][0] / lat[(BASE,) + c] - 1, c, best[c][1]) for c in cells
                       if c[0] == cf and c[1] == B and c in best and (BASE,) + c in lat)
            if g:
                print(f"- {cf} B={B}: {100 * g[0][0]:+.1f}% ({g[0][1][2] / 1024:g}k, {g[0][2]}); "
                      f"median {100 * np.median([x[0] for x in g]):+.1f}%")


if __name__ == "__main__":
    main()
