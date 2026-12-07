"""Common bootstrap for the new real-RDMA experiments."""
from pathlib import Path
import os
import json
import time

import torch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
SEED = 99


def native(verbose=False):
    import hstu_poc.ext as loader
    loader.CSRC = str(HERE / 'native')
    loader.BUILD = str(HERE / 'build_ext')
    return loader.ext(verbose=verbose)


def bootstrap():
    from hstu_poc import dist as hd
    rank, world, _ = hd.init()
    if world != 2:
        raise ValueError('Exactly one inference rank and one CPU-store rank are required')
    return hd, rank, native()


def fill_store(E, tensor):
    for off in range(0, tensor.numel(), 1 << 30):
        E.fill_pattern_host(tensor[off:off + (1 << 30)], 0, 0, off // 8, SEED)


def rows_tensor(segs, device='cuda:0', sample=False):
    rows = []
    for remote, local, size, _ in segs:
        if sample and size > 512:
            rows.extend([[local, 256, 0, remote // 8],
                         [local + size - 256, 256, 0, (remote + size - 256) // 8]])
        else:
            rows.append([local, size, 0, remote // 8])
    return torch.tensor(rows, dtype=torch.int64, device=device)


def check(E, window, rows):
    bad = torch.zeros(1, dtype=torch.int64, device=window.device)
    with torch.cuda.device(window.device):
        E.check_pattern_gpu(window, rows, SEED, bad)
    result = int(bad.item())
    if result:
        raise RuntimeError(f'{result} mismatched KV words')
    return result


def append(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)
