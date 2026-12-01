#!/usr/bin/env python3
"""Final plain-run campaign (results/p2final, tools/final_grid.sh) -> the two views the report scripts read:
  OUT/all      every mode, with one local-hit row per cell: the one measured in the basic CPU verbs process (same
               process and transport window as the fetch modes; the recompute process's local rows are dropped)
  OUT/compare  recompute, the local hit and the comparison set measured at every grid point: basic CPU verbs and the
               fastest implementations of each mechanism (per-tile with every option, fused wait)
    tools/p2f_prep.py results/p2final work/p2final"""
import glob
import json
import os
import sys

COMPARE = {"verbs.b.5a", "verbs.t.fused", "verbs.t4s.tile", "raw.t.fused", "raw.pl.tile", "gdaki.t.fused",
           "gdaki.t.tile", "proxy.t.fused"}


def main(src, out):
    n = {"all": 0, "compare": 0}
    for sub in n:
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    for f in sorted(glob.glob(os.path.join(src, "*.jsonl"))):
        name = os.path.basename(f)
        rows = [json.loads(x) for x in open(f) if x.strip()]
        if "recompute" in name:
            rows = [r for r in rows if r.get("mode") != "local"]
        views = {"all": rows, "compare": [r for r in rows if r.get("mode") in COMPARE | {"recompute", "local"}]}
        for sub, keep in views.items():
            if keep:
                with open(os.path.join(out, sub, name), "w") as o:
                    for r in keep:
                        o.write(json.dumps(r) + "\n")
                n[sub] += len(keep)
    print(f"wrote {n['all']} rows to {out}/all and {n['compare']} rows to {out}/compare")


if __name__ == "__main__":
    main(*sys.argv[1:3])
