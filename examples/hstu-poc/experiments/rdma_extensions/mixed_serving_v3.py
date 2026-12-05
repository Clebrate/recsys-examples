"""Real HSTU serving with identical mixed arrivals and alternative RDMA chunk schedules.

All policies use one GPU, one NIC, the same KV pool/slots/compute graphs and identical
arrival times, lengths, user versions and candidates. The CPU verbs worker executes
real RDMA reads. This is not a queue simulation and it does not use local KV hits.
"""
import argparse
from collections import deque
import gc
import gzip
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from runtime import append, bootstrap, check, fill_store, rows_tensor, SEED
from plans import chunks, mixed_segments, split_segment, choose_request, admit_request
from hstu_poc.model import CONFIGS, HSTU, Batch


class Exec:
    def __init__(self, model, views, L):
        self.model, self.views, self.L = model, views, L
        self.b = Batch([L], [256])
        # Logical candidates depend on length, never on slot or scheduling policy.
        self.items = torch.randint(0, model.cfg.n_items, (256,), device='cuda',
                                   generator=torch.Generator('cuda').manual_seed(L + 9))
        def fwd():
            return model.forward_cached(model.embed(self.items, None, self.b.pos_q), self.b,
                                        lambda layer: self.views[layer])
        self.fwd = fwd
        fwd(); torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph): self.out = fwd()
        torch.cuda.synchronize()
        self.done = torch.cuda.Event()

    def launch(self):
        self.graph.replay()
        self.done.record()


class Server:
    def __init__(self, E, tr, out, slots=16, quantum=4 << 20, window=8, age_ms=50):
        self.E, self.tr, self.out = E, tr, Path(out)
        self.cfg, self.max_L, self.C = CONFIGS['M'], 16384, 256
        self.slots, self.quantum, self.window, self.age_s = slots, quantum, window, age_ms/1000
        self.row = self.cfg.hd * 2
        self.win = tr.local()
        self.stride = self.max_L + self.C
        self.blk = slots * self.stride * self.row
        if self.cfg.layers * 2 * self.blk > self.win.numel(): raise ValueError('Insufficient GPU ring')
        self.users = 12
        self.model = HSTU(self.cfg)
        self.plans, self.checks, self.expected, self.execs = {}, {}, {}, {}
        lp_whole = torch.tensor([0, self.cfg.layers * 2 * 4], dtype=torch.int32)
        self.lp_whole = lp_whole
        for slot in range(slots):
            for L in (512, self.max_L):
                views = []
                for layer in range(self.cfg.layers):
                    pair = []
                    for kv in range(2):
                        start = (2*layer+kv)*self.blk + slot*self.stride*self.row
                        pair.append(self.win[start:start+(L+self.C)*self.row].view(torch.bfloat16).view(
                            L+self.C, self.cfg.heads, self.cfg.head_dim))
                    views.append(tuple(pair))
                ex = Exec(self.model, views, L)
                self.execs[slot,L] = ex
                for user in range(self.users):
                    seg = mixed_segments(slot,user,L,self.max_L,self.C,self.cfg.layers,self.row,slots)
                    allseg = [p for r,l,n,_ in seg for p in split_segment(r,l,n,4)]
                    jobs = chunks(seg, quantum)
                    self.plans[slot,L,user] = (
                        [(torch.tensor(allseg,dtype=torch.int64), self.lp_whole)],
                        [(torch.tensor(job,dtype=torch.int64), torch.tensor([0,len(job)],dtype=torch.int32))
                         for job in jobs])
                    self.checks[slot,L,user] = rows_tensor(seg, sample=True)
                    if slot == 0:
                        full = rows_tensor(seg)
                        E.fill_pattern_gpu(self.win, full, SEED)
                        ex.launch(); torch.cuda.synchronize()
                        self.expected[L,user] = ex.out.clone()
        torch.cuda.synchronize()
        self.seq = 0
        self.tr.set_spin(True)
        self.tr.set_inline_post(False)  # the same worker owns every job for all policies

    def one(self, policy, arrivals, lengths, warmup, seed, label, verify_all=False):
        self.tr.wait_idle()
        torch.cuda.synchronize()
        start_done = self.tr.requests_done()
        submitted = completed = 0
        pending, active, jobs, ready = deque(), deque(), deque(), deque()
        free = deque(range(self.slots))
        inflight = None
        records = []
        i, checked = 0, 0
        cpu0, t0 = time.process_time(), time.perf_counter()
        total_bytes = 0
        dispatch_policy = policy.removesuffix('_reserved')
        reserve = 4 if policy.endswith('_reserved') else 0
        long_live = long_peak = 0
        deadline = t0 + float(arrivals[-1]) + 45
        while i < len(arrivals) or pending or active or jobs or ready or inflight:
            if time.perf_counter() > deadline: raise TimeoutError('Serving queue failed to drain within 45 seconds')
            now = time.perf_counter() - t0
            while i < len(arrivals) and arrivals[i] <= now:
                pending.append(dict(id=i, arrival=float(arrivals[i]), L=int(lengths[i]),
                                    user=i % self.users, next=0, done=0))
                i += 1
            if inflight is not None and inflight['ex'].done.query():
                req = inflight
                finish = time.perf_counter() - t0
                if verify_all or req['id'] % 64 == 0:
                    check(self.E,self.win,self.checks[req['slot'],req['L'],req['user']])
                    if not torch.equal(req['ex'].out,self.expected[req['L'],req['user']]):
                        raise RuntimeError(f'Output mismatch for {policy} request {req["id"]}')
                    checked += 1
                records.append(dict(id=req['id'], L=req['L'], arrival=req['arrival'], finish=finish,
                                    latency_ms=(finish-req['arrival'])*1000,
                                    fetch_ms=(req['landed']-req['arrival'])*1000,
                                    admission_ms=(req['admitted']-req['arrival'])*1000,
                                    transfer_service_ms=(req['landed']-req['admitted'])*1000,
                                    compute_queue_ms=(req['compute_started']-req['landed'])*1000))
                free.append(req['slot'])
                if req['L'] != 512: long_live -= 1
                inflight = None
            done_now = self.tr.requests_done() - start_done
            while completed < done_now:
                req = jobs.popleft()
                req['done'] += 1
                completed += 1
                if req['done'] == len(req['plan']):
                    req['landed'] = time.perf_counter() - t0
                    ready.append(req)
            while pending and free:
                req = admit_request(pending,len(free),long_live,self.slots-reserve)
                if req is None: break
                req['slot'] = free.popleft()
                req['admitted'] = time.perf_counter()-t0
                if req['L'] != 512:
                    long_live += 1
                    long_peak = max(long_peak,long_live)
                req['plan'] = self.plans[req['slot'],req['L'],req['user']][0 if dispatch_policy=='whole_fifo' else 1]
                if verify_all:
                    for K,V in self.execs[req['slot'],req['L']].views:
                        K.zero_(); V.zero_()
                    torch.cuda.synchronize()
                active.append(req)
                total_bytes += self.cfg.layers*2*req['L']*self.row
            while active and len(jobs) < self.window:
                req = choose_request(active,dispatch_policy,now,self.age_s)
                seg,lp = req['plan'][req['next']]
                self.seq += 1
                self.tr.post_reads(seg,lp,self.seq)
                submitted += 1
                jobs.append(req)
                req['next'] += 1
                if req['next'] == len(req['plan']): active.remove(req)
                elif dispatch_policy in ('round_robin','aged_round_robin'):
                    active.remove(req); active.append(req)
            if inflight is None and ready:
                if dispatch_policy == 'short_first':
                    req = min(ready,key=lambda r:(r['L']!=512,r['arrival']))
                    ready.remove(req)
                else:
                    req = ready.popleft()
                req['ex'] = self.execs[req['slot'],req['L']]
                req['compute_started'] = time.perf_counter()-t0
                req['ex'].launch()
                inflight = req
        self.tr.wait_idle()
        wall = time.perf_counter() - t0
        cpu = time.process_time() - cpu0
        if submitted != completed: raise RuntimeError('Incomplete RDMA jobs')
        kept = [r for r in records if r['arrival'] >= warmup]
        result = dict(experiment='mixed_serving',label=label,policy=policy,seed=seed,
                      quantum_bytes=self.quantum,window_jobs=self.window,slots=self.slots,
                      n=len(kept),n_all=len(records),checks=checked,bad_words=0,total_bytes=total_bytes,
                      cpu_s=cpu,wall_s=wall,submitted_jobs=submitted,
                      reserved_short_slots=reserve,peak_live_long=long_peak,
                      achieved=len(kept)/max(max(r['finish'] for r in kept)-warmup,1e-9))
        for kind in ('all','short','long'):
            xs=[r for r in kept if kind=='all' or (r['L']==512)==(kind=='short')]
            result[kind]=dict(n=len(xs),mean_ms=float(np.mean([r['latency_ms'] for r in xs])),
                              p50_ms=float(np.percentile([r['latency_ms'] for r in xs],50)),
                              p99_ms=float(np.percentile([r['latency_ms'] for r in xs],99)),
                              admission_p99_ms=float(np.percentile([r['admission_ms'] for r in xs],99)),
                              compute_queue_p99_ms=float(np.percentile([r['compute_queue_ms'] for r in xs],99)),
                              fetch_p99_ms=float(np.percentile([r['fetch_ms'] for r in xs],99)))
        mid = len(kept)//2
        result['p99_first_half_ms'] = float(np.percentile([r['latency_ms'] for r in kept[:mid]],99))
        result['p99_second_half_ms'] = float(np.percentile([r['latency_ms'] for r in kept[mid:]],99))
        trace=self.out.parent/(label+'_'+policy+'.requests.jsonl.gz')
        with gzip.open(trace,'wt') as f:
            for r in sorted(records,key=lambda r:r['id']): f.write(json.dumps(r)+'\n')
        append(self.out,result)
        return result

    def close(self):
        torch.cuda.synchronize()
        self.tr.wait_idle()
        for ex in self.execs.values(): ex.graph.reset()
        self.execs.clear()
        gc.collect()


def traffic(rate,duration,warmup,seed):
    rng=np.random.default_rng(seed)
    arr=np.cumsum(rng.exponential(1/rate,int(rate*(duration+warmup)*1.3)+128))
    arr=arr[arr<duration+warmup]
    lengths=np.where(rng.random(len(arr))<0.1,16384,512)
    return arr,lengths


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True)
    ap.add_argument('--duration',type=float,default=8)
    ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--loads',default='0.7,0.9')
    ap.add_argument('--policies',default='whole_fifo,round_robin_reserved,short_network_reserved,short_first_reserved')
    ap.add_argument('--quantum-mib',type=int,default=16)
    ap.add_argument('--window',type=int,default=2)
    a=ap.parse_args()
    hd,rank,E=bootstrap()
    tr=E.VerbsKV('mlx5_0',int((12 if rank==0 else 8)*2**30),rank==0,4,64,0,48 if rank==0 else -1)
    infos=hd.gather(tr.local_info()); tr.connect(infos[1-rank])
    if rank==1: fill_store(E,tr.local())
    hd.barrier()
    if rank==0:
        with torch.inference_mode():
            srv=Server(E,tr,a.out,quantum=a.quantum_mib<<20,window=a.window)
            try:
                policies=a.policies.split(',')
                # A separately poisoned, low-load correctness run checks every model output.
                arr=np.arange(80,dtype=float)*0.005
                lens=np.where(np.arange(80)%5==0,16384,512)
                for policy in policies:
                    srv.one(policy,arr,lens,0,0,'correctness',verify_all=True)
                average_bytes=(0.9*512+0.1*16384)*srv.cfg.layers*2*srv.row
                nominal=49.4e9/average_bytes
                for rep in range(a.repeats):
                    for load in map(float,a.loads.split(',')):
                        seed=491+rep*100+int(load*10)
                        arr,lens=traffic(load*nominal,a.duration,1,seed)
                        order=policies[:]; random.Random(seed).shuffle(order)
                        for policy in order:
                            result=srv.one(policy,arr,lens,1,seed,f'repeat{rep}_load{load}')
                            if result['n_all']!=len(arr): raise RuntimeError('Dropped requests')
            finally: srv.close()
    hd.barrier(); tr.destroy()


if __name__=='__main__': main()
