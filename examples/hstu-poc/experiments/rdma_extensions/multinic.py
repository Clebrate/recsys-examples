"""One NIC, two NICs to one GPU, and two NICs with a neighbouring GPU relay."""
import argparse
import gc
import math
from pathlib import Path
import random
import statistics
import time

import torch

from runtime import append, bootstrap, check, fill_store, rows_tensor, SEED
from plans import batch_segments
from hstu_poc.model import CONFIGS, HSTU, Batch
from hstu_poc.attn_ext import hstu_fwd


class Links:
    def __init__(self, hd, rank, E, gib=12):
        self.E, self.rank, self.seq = E, rank, 0
        n = int(gib * 2**30)
        self.links = []
        with torch.cuda.device(0):
            a = E.VerbsKV('mlx5_0', n, rank == 0, 4, 64, 0, 48 if rank == 0 else -1)
            self.links.append(a)
            self.main = a.local()
            b = E.VerbsKV('mlx5_3', n, rank == 0, 4, 64, 0, 50 if rank == 0 else -1,
                          self.main.data_ptr())
            self.links.append(b)
        with torch.cuda.device(1 if rank == 0 else 0):
            c = E.VerbsKV('mlx5_3', n, rank == 0, 4, 64, 0, 52 if rank == 0 else -1,
                          0 if rank == 0 else self.main.data_ptr())
            self.links.append(c)
            self.relay = c.local() if rank == 0 else None
        infos = hd.gather([x.local_info() for x in self.links])
        for i, x in enumerate(self.links):
            x.connect(infos[1 - rank][i])
        if rank == 1:
            fill_store(E, self.main)  # the SAME CPU bytes are registered with both NICs
        else:
            with torch.cuda.device(0):
                a.enable_gdr_progress()
        hd.barrier()

    def select(self, mode):
        self.active = [self.links[0]]
        if mode == 'dual_direct': self.active.append(self.links[1])
        if mode == 'dual_relay': self.active.append(self.links[2])
        for x in self.links:
            x.wait_idle()
            x.set_spin(x in self.active)
            x.set_inline_post(True)

    def close(self):
        for i in (2, 1, 0):
            with torch.cuda.device(1 if self.rank == 0 and i == 2 else 0):
                self.links[i].destroy()


class Cell:
    def __init__(self, links, model, B, L, mode):
        self.t, self.model, self.mode = links, model, mode
        self.E, self.B, self.L = links.E, B, L
        self.cfg, self.C = model.cfg, 256
        self.row = self.cfg.hd * 2
        self.b = Batch([L] * B, [self.C] * B)
        self.items = torch.randint(0, self.cfg.n_items, (B * self.C,), device='cuda:0',
                                   generator=torch.Generator('cuda:0').manual_seed(B + L))
        self.seq_dev = torch.zeros(1, dtype=torch.int32, device='cuda:0')
        self.full, self.lp, self.cut = batch_segments(B, L, self.C, self.cfg.layers, self.row)
        self.full_rows = rows_tensor(self.full)
        self.views = self.view(links.main)
        self.temp_views = self.view(links.relay) if mode == 'dual_relay' else None
        self.plans = []
        for lane in range(2 if mode.startswith('dual') else 1):
            seg, lp, _ = batch_segments(B, L, self.C, self.cfg.layers, self.row,
                                        lane if mode.startswith('dual') else None,
                                        1 if mode == 'single_tile' else 4)
            self.plans.append((torch.tensor(seg, dtype=torch.int64), torch.tensor(lp, dtype=torch.int32)))
        reads_at_128 = self.cfg.layers * B * 2 * math.ceil(L / 128)
        self.tile_rows = max(128, math.ceil(128 * reads_at_128 / 2048 / 64) * 64)
        self.t.select(mode)
        # Fill expected bytes locally only for the untimed reference calculation.
        self.E.fill_pattern_gpu(self.t.main, self.full_rows, SEED)
        self.reference = self.forward(reference=True).clone()
        torch.cuda.synchronize()
        self.post(split=False)
        for x in self.t.active: x.wait_idle()
        self.seq_dev.fill_(self.t.seq)
        self.forward()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self.forward()
        torch.cuda.synchronize()
        self.transfer_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.transfer_graph):
            for layer in range(self.cfg.layers): self.before(layer)
        torch.cuda.synchronize()

    def view(self, window):
        rows = self.B * (self.L + self.C)
        blk = rows * self.row
        return [(window[(2*l)*blk:(2*l+1)*blk].view(torch.bfloat16).view(rows, self.cfg.heads, self.cfg.head_dim),
                 window[(2*l+1)*blk:(2*l+2)*blk].view(torch.bfloat16).view(rows, self.cfg.heads, self.cfg.head_dim))
                for l in range(self.cfg.layers)]

    def before(self, layer):
        for tr in self.t.active:
            self.E.wait_flags_seq(tr.flags_ptr(), layer, self.seq_dev)
        if self.mode == 'dual_relay':
            for dst, src in zip(self.views[layer], self.temp_views[layer]):
                for u in range(self.B):
                    a = u * (self.L + self.C)
                    self.E.peer_copy(dst[a:a+self.cut], src[a:a+self.cut])

    def attention(self, l, q, K, V, b, model):
        return hstu_fwd(q, K, V, b.cu_q, b.cu_k, b.max_q, b.max_k, model.cfg.max_len,
                        b.num_targets, model.alpha, kv_ready=self.t.links[0].progress_gdr_ptr() + 8*l,
                        kv_seq=self.seq_dev.data_ptr(), mode=4 | (self.tile_rows << 8))

    def forward(self, reference=False):
        x = self.model.embed(self.items, None, self.b.pos_q)
        return self.model.forward_cached(x, self.b, lambda l: self.views[l],
            before_attn=None if reference or self.mode == 'single_tile' else self.before,
            attn_fn=self.attention if not reference and self.mode == 'single_tile' else None)

    def post(self, split=True):
        self.t.seq += 1
        for tr, (seg, lp) in zip(self.t.active, self.plans):
            if self.mode == 'single_tile':
                tr.post_reads_tiled(seg, lp, self.t.seq, self.tile_rows * self.row, 1 if split else 0)
            else:
                tr.post_reads(seg, lp, self.t.seq)

    def once(self, transfer=False):
        t0 = time.perf_counter()
        self.post()
        self.seq_dev.fill_(self.t.seq)
        (self.transfer_graph if transfer else self.graph).replay()
        if self.mode == 'single_tile': self.t.links[0].post_rest()
        self.done.record()
        while not self.done.query(): pass
        return (time.perf_counter() - t0) * 1000

    def correctness(self):
        self.t.main.zero_()
        if self.temp_views is not None:
            with torch.cuda.device(1): self.t.relay.zero_()
            torch.cuda.synchronize(1)
        torch.cuda.synchronize(0)
        self.done = torch.cuda.Event()
        self.once()
        for tr in self.t.active: tr.wait_idle()
        check(self.E, self.t.main, self.full_rows)
        if not torch.equal(self.output, self.reference):
            raise RuntimeError('Model output differs from the locally filled reference')

    def measure(self, iterations):
        self.done = torch.cuda.Event()
        for _ in range(2): self.once()
        ms = [self.once() for _ in range(iterations)]
        check(self.E, self.t.main, self.full_rows)
        if not torch.equal(self.output, self.reference): raise RuntimeError('Output mismatch after timing')
        tx = [self.once(transfer=True) for _ in range(max(3, iterations//2))]
        for tr in self.t.active: tr.wait_idle()
        check(self.E, self.t.main, self.full_rows)
        return dict(mean_ms=statistics.mean(ms), median_ms=statistics.median(ms),
                    min_ms=min(ms), max_ms=max(ms), transfer_mean_ms=statistics.mean(tx),
                    bytes=self.cfg.layers * 2 * self.B * self.L * self.row,
                    model_output_equal=True, bad_words=0, iterations=iterations)

    def close(self):
        torch.cuda.synchronize(0)
        for tr in self.t.active: tr.wait_idle()
        self.graph.reset(); self.transfer_graph.reset()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--iterations', type=int, default=12)
    ap.add_argument('--cases', default='1x4096,1x16384,1x32768,8x4096,8x16384,8x32768')
    ap.add_argument('--modes', default='single_layer,single_tile,dual_direct,dual_relay')
    a = ap.parse_args()
    hd, rank, E = bootstrap()
    links = Links(hd, rank, E)
    if rank == 0:
        if not torch.cuda.can_device_access_peer(0, 1): raise RuntimeError('GPU peer access unavailable')
        with torch.cuda.device(0): E.enable_peer(1)
        with torch.cuda.device(1): E.enable_peer(0)
        torch.cuda.set_device(0)
        with torch.inference_mode():
            model = HSTU(CONFIGS['M'])
            for rep in range(a.repeats):
                for B, L in (tuple(map(int,c.split('x'))) for c in a.cases.split(',')):
                    modes = a.modes.split(',')
                    random.Random(1000 + rep*10 + B + L).shuffle(modes)
                    for mode in modes:
                        cell = Cell(links, model, B, L, mode)
                        try:
                            cell.correctness()
                            append(a.out, dict(experiment='multinic', repeat=rep, B=B, L=L, mode=mode,
                                              **cell.measure(a.iterations)))
                        finally:
                            cell.close()
                            del cell
                            gc.collect()
    hd.barrier()
    links.close()


if __name__ == '__main__':
    main()
