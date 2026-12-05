# Remote KV transfer extensions

Follow-up to Junyi Qiu's `hstu-kv-rdma-poc` at
`818c92565f68b0f7251e165f57da7c8443125bc9`.

- [Full report](../../docs/rdma-extensions-results.md): scope, mechanisms, results,
  negative results, correctness, resource cost and reproduction commands.
- [All measured tables](MEASUREMENTS.md): generated from the committed measurements.
- `multinic.py`: single-NIC layer/tile baselines, two NICs writing one GPU, and two
  NICs writing nearby GPUs followed by a peer copy to the model GPU.
- `mixed_serving.py`, `mixed_serving_v2.py`, `mixed_serving_v3.py`: three executed
  stages of the mixed-length scheduling experiment; v3 is the final policy set.
- `plans.py`: byte-range partitioning, chunking and request selection.
- `runtime.py`: common initialization and correctness helpers; uses `../../csrc`
  with an isolated `build_ext/` build directory.
- `data/`: original JSONL aggregates, all 103 compressed per-request traces and
  the captured two-node topology. `data-manifest.json` records their hashes.

The native changes live in `../../csrc`, rather than copying the native extension
into this directory. All nine native source files are byte-identical to the
successful measured extension. Script relocation changes only source/data/build
paths; `multinic.py`, the three serving versions, `plans.py` and `test_plans.py`
are unchanged from the executed experiment.

CPU-only checks and table generation, from this directory:

```bash
python3 -m unittest -v test_plans.py
python3 analyze.py
```

The analyzer verifies the same arrival times, request IDs, lengths, request counts
and total bytes across policies before writing `MEASUREMENTS.md`. Hardware runs
need two DGX H100 nodes, RDMA, the original project's software dependencies and
the GPU/NIC topology described in the report. `run-eos.sh` launches inside an
existing allocation. New measurements belong in `runs/`, not the committed data.
