"""Measured TCP/host-RDMA/GPU-RDMA transport comparison with identical real HSTU work."""
import argparse
import gc
import fcntl
import struct
import json
import math
import os
from pathlib import Path
import random
import socket
import statistics
import subprocess
import sys
import threading
import time

import torch
from runtime import bootstrap, fill_store, rows_tensor, check, append, SEED
from tcp_transport import TcpClient, TcpServer
sys.path.append(str(Path(__file__).resolve().parent.parent/'extensions'))
from plans import batch_segments
from hstu_poc.model import CONFIGS, HSTU, Batch

BENCHMARK_VERSION = "autotune-intraop1-v1"


def command(args):
    try:
        p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=8)
        return p.stdout.strip()
    except (OSError,subprocess.TimeoutExpired) as e:return str(e)


def route(peer):
    value=command(['ip','route','get',peer])
    if not value.startswith('[Errno'):return value
    target=struct.unpack('<I',socket.inet_aton(peer))[0]
    candidates=[]
    for line in Path('/proc/net/route').read_text().splitlines()[1:]:
        fields=line.split();mask=int(fields[7],16);destination=int(fields[1],16)
        if int(fields[3],16)&1 and target&mask==destination:
            candidates.append((mask.bit_count(),fields[0]))
    if candidates:return 'proc_route '+peer+' dev '+max(candidates)[1]
    return value


def interfaces_fallback():
    result=[]
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        for path in Path('/sys/class/net').iterdir():
            if not path.is_dir():continue
            entry=dict(ifname=path.name,addr_info=[],mtu=int((path/'mtu').read_text()),
                       link_type='infiniband' if (path/'type').read_text().strip()=='32' else 'ether')
            try:
                value=fcntl.ioctl(sock.fileno(),0x8915,struct.pack('256s',path.name.encode()[:15]))
                entry['addr_info'].append(dict(family='inet',scope='global',local=socket.inet_ntoa(value[20:24])))
            except OSError:pass
            result.append(entry)
    return result


def network():
    raw=command(['ip','-j','addr','show'])
    try:interfaces=json.loads(raw)
    except ValueError:interfaces=interfaces_fallback()
    names=[p.name for p in Path('/sys/class/infiniband/mlx5_0/device/net').glob('*')]
    ib_root=Path('/sys/class/infiniband/mlx5_0').resolve()
    for interface in interfaces:
        path=Path('/sys/class/net')/interface['ifname']/'device'
        if path.exists() and (path.resolve() in (ib_root,ib_root.parent)
                              or (path/'infiniband/mlx5_0').exists()):
            names.append(interface['ifname'])
    for path in Path('/sys/class/infiniband/mlx5_0/ports/1/gid_attrs/ndevs').glob('*'):
        try:
            value=path.read_text().strip()
            if value:names.append(value)
        except OSError:pass
    names=sorted(set(names))
    selected=None
    for interface in interfaces:
        if interface.get('ifname') in names:
            for a in interface.get('addr_info',[]):
                if a.get('family')=='inet' and a.get('scope')=='global':selected=a['local'];break
        if selected:break
    method='mlx5_0_ip' if selected else 'hostname_fallback'
    if not selected:selected=socket.gethostbyname(socket.gethostname())
    return dict(host=socket.gethostname(),tcp_ip=selected,address_selection=method,
                nic_netdevices=names,interfaces=interfaces,ibdev2netdev=command(['ibdev2netdev']),
                topology=command(['nvidia-smi','topo','-m']),
                gpu=command(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader']),
                affinity=sorted(os.sched_getaffinity(0)),torch=torch.__version__,cuda=torch.version.cuda,
                intraop_threads=torch.get_num_threads(),omp_num_threads_env=os.environ.get('OMP_NUM_THREADS'),
                tcp_sysctls={name:(Path('/proc/sys/net/ipv4')/name).read_text().strip() for name in ('tcp_rmem','tcp_wmem','tcp_window_scaling','tcp_moderate_rcvbuf','tcp_congestion_control')})


class Connections:
    def __init__(self,hd,rank,E,gib=12):
        self.E,self.rank,self.seq=E,rank,0
        self.n=gib*2**30
        # Original GPU transport remains unchanged; host reader opts into mapped progress flags.
        self.gpu=E.VerbsKV('mlx5_0',self.n,rank==0,4,64,0,48 if rank==0 else -1)
        self.main=self.gpu.local()
        if rank==0:
            self.host=torch.empty(self.n,dtype=torch.uint8,pin_memory=True)
            self.staged=E.VerbsKV('mlx5_0',self.n,False,4,64,0,48,self.host.data_ptr(),True)
        else:
            self.host=self.main
            self.staged=E.VerbsKV('mlx5_0',self.n,False,4,64,0,-1,self.main.data_ptr())
            fill_store(E,self.main)
        if rank==0:
            assert self.host.is_pinned() and not self.staged.local().is_cuda
            assert self.main.is_cuda
        infos=hd.gather([self.gpu.local_info(),self.staged.local_info()])
        self.gpu.connect(infos[1-rank][0]);self.staged.connect(infos[1-rank][1])
        for tr in (self.gpu,self.staged):tr.set_inline_post(True)
        self.net=hd.gather(network())
        self.net[rank]['route_to_peer']=route(self.net[1-rank]['tcp_ip'])
        self.servers=[];self.threads=[];self.clients={};self.errors=[]
        base=int(os.environ.get('HPOC_TCP_PORT','29860'))
        if rank==1:
            for streams in (1,4):
                server=TcpServer(memoryview(self.host.numpy()),self.net[1]['tcp_ip'],base+streams,
                                 streams=streams,buffer_bytes=0,worker_cores=[48,50,52,54][:streams])
                self.servers.append(server)
                def serve(s=server):
                    try:s.serve_until_shutdown()
                    except Exception as e:self.errors.append(repr(e));raise
                thread=threading.Thread(target=serve,daemon=True);thread.start();self.threads.append(thread)
        hd.barrier()
        if rank==0:
            for streams in (1,4):
                self.clients[streams]=TcpClient(memoryview(self.host.numpy()),self.net[1]['tcp_ip'],base+streams,
                                               streams=streams,buffer_bytes=0,worker_cores=[48,50,52,54][:streams])
        self.net=hd.gather(self.net[rank])

    def select(self,mode):
        for tr in (self.gpu,self.staged):tr.wait_idle()
        self.gpu.set_spin(mode=='rdma_gpu');self.staged.set_spin(mode=='rdma_host')

    def close(self):
        for c in self.clients.values():c.close()
        for t in self.threads:t.join(timeout=10)
        if self.errors:raise RuntimeError(str(self.errors))
        self.staged.destroy();self.gpu.destroy()


class Case:
    def __init__(self,links,model,B,L):
        self.t,self.E,self.model=links,links.E,model
        self.B,self.L,self.C=B,L,256
        self.cfg=model.cfg;self.row=self.cfg.hd*2
        self.b=Batch([L]*B,[self.C]*B)
        self.items=torch.randint(0,self.cfg.n_items,(B*self.C,),device='cuda',
                                 generator=torch.Generator('cuda').manual_seed(B+L))
        self.segs,self.lp,_=batch_segments(B,L,self.C,self.cfg.layers,self.row)
        self.reads,self.layer_ptr,_=batch_segments(B,L,self.C,self.cfg.layers,self.row,pieces=4)
        self.seg=torch.tensor(self.reads,dtype=torch.int64)
        self.ptr=torch.tensor(self.layer_ptr,dtype=torch.int32)
        self.full_rows=rows_tensor(self.segs)
        self.layers=[[tuple(s[:3]) for s in self.segs[self.lp[l]:self.lp[l+1]]]
                     for l in range(self.cfg.layers)]
        self.bytes=sum(s[2] for s in self.segs)
        self.copies=[[ (self.t.main[local:local+n],self.t.host[local:local+n])
                       for remote,local,n in layer] for layer in self.layers]
        rows=B*(L+self.C);blk=rows*self.row
        self.views=[tuple(self.t.main[(2*l+kv)*blk:(2*l+kv+1)*blk].view(torch.bfloat16).view(
                    rows,self.cfg.heads,self.cfg.head_dim) for kv in range(2)) for l in range(self.cfg.layers)]
        self.seq_dev=torch.zeros(1,dtype=torch.int32,device='cuda')
        self.copy_stream=torch.cuda.Stream()
        self.events=[torch.cuda.Event() for _ in self.layers]
        self.done=torch.cuda.Event()
        self.E.fill_pattern_gpu(self.t.main,self.full_rows,SEED)
        self.reference=self.forward().clone();torch.cuda.synchronize()
        for c in self.t.clients.values():c.configure(self.layers)
        self.graph=None;self.transfer_graph=None

    def forward(self,before=None):
        return self.model.forward_cached(self.model.embed(self.items,None,self.b.pos_q),self.b,
                                         lambda l:self.views[l],before_attn=before)

    def fetch_start(self):
        self.t.seq+=1;seq=self.t.seq
        self.seq_dev.fill_(seq)
        if self.mode.startswith('tcp'):
            self.client.start(seq,callback=lambda l:self.t.staged.publish_layer(l,seq))
        else:self.engine.post_reads(self.seg,self.ptr,seq)

    def copies_and_waits(self):
        if self.policy=='whole':self.E.wait_flags_seq(self.engine.flags_ptr(),self.cfg.layers-1,self.seq_dev)
        for layer in range(self.cfg.layers):
            if self.policy=='layer':self.E.wait_flags_seq(self.engine.flags_ptr(),layer,self.seq_dev)
            if self.mode!='rdma_gpu':
                for dst,src in self.copies[layer]:dst.copy_(src,non_blocking=True)
            self.events[layer].record(self.copy_stream)

    def body(self,transfer=False):
        main=torch.cuda.current_stream()
        self.copy_stream.wait_stream(main)
        with torch.cuda.stream(self.copy_stream):self.copies_and_waits()
        if transfer:
            main.wait_stream(self.copy_stream)
            return
        if self.policy=='whole':
            main.wait_stream(self.copy_stream)
            return self.forward()
        result=self.forward(lambda l:main.wait_event(self.events[l]))
        main.wait_stream(self.copy_stream)
        return result

    def prepare(self,mode,policy):
        self.close_graphs()
        self.mode,self.policy=mode,policy
        self.t.select(mode)
        self.engine=self.t.gpu if mode=='rdma_gpu' else self.t.staged
        self.client=self.t.clients[int(mode[3:])] if mode.startswith('tcp') else None
        # Untimed materialization makes every warmup/capture wait condition true.
        self.fetch_start()
        self.body();self.network_done();torch.cuda.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.output=self.body()
        self.transfer_graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.transfer_graph):self.body(transfer=True)
        torch.cuda.synchronize()

    def network_done(self):
        try:
            if self.client:self.client.wait()
            else:self.engine.wait_idle()
        except Exception:
            # Error-only release: abort network workers, unblock the captured GPU
            # waits, drain invalid work, then fail without recording a measurement.
            if self.client:self.client.close()
            for layer in range(self.cfg.layers):self.engine.publish_layer(layer,self.t.seq)
            torch.cuda.synchronize()
            raise

    def once(self,transfer=False):
        start_cpu=time.process_time();start=time.perf_counter()
        self.fetch_start()
        (self.transfer_graph if transfer else self.graph).replay()
        self.done.record();self.network_done();self.done.synchronize()
        return (time.perf_counter()-start)*1000,(time.process_time()-start_cpu)*1000

    def correctness(self):
        for layer in self.copies:
            for dst,src in layer:dst.zero_();src.zero_()
        torch.cuda.synchronize()
        self.once()
        check(self.E,self.t.main,self.full_rows)
        if not torch.equal(self.output,self.reference):raise RuntimeError('Model output mismatch')

    def measure(self,max_iterations,seconds):
        self.correctness()
        warm,_=self.once()
        count=max(3,min(max_iterations,math.ceil(seconds*1000/max(warm,.001))))
        samples=[self.once() for _ in range(count)]
        check(self.E,self.t.main,self.full_rows)
        if not torch.equal(self.output,self.reference):raise RuntimeError('Model output mismatch after timing')
        tx=[self.once(transfer=True)[0] for _ in range(max(3,count//2))]
        check(self.E,self.t.main,self.full_rows)
        return dict(mean_ms=statistics.mean(s[0] for s in samples),median_ms=statistics.median(s[0] for s in samples),
                    min_ms=min(s[0] for s in samples),max_ms=max(s[0] for s in samples),
                    cpu_ms=statistics.mean(s[1] for s in samples),transfer_mean_ms=statistics.mean(tx),
                    effective_gbps=self.bytes/statistics.mean(tx)/1e6,
                    samples_ms=[s[0] for s in samples],transfer_samples_ms=tx,iterations=count,
                    bytes=self.bytes,model_output_equal=True,bad_words=0)

    def references(self,max_iterations,seconds):
        self.close_graphs()
        self.E.fill_pattern_gpu(self.t.main,self.full_rows,SEED)
        result=[]
        for mode in ('local_gpu','recompute'):
            if mode=='local_gpu':fwd=self.forward
            else:
                b=Batch([0]*self.B,[self.C]*self.B,new=[self.L]*self.B)
                gen=torch.Generator('cuda').manual_seed(self.B+self.L)
                items=torch.randint(0,self.cfg.n_items,(b.total_k,),device='cuda',generator=gen)
                acts=torch.randint(0,self.cfg.n_actions,(b.total_k,),device='cuda',generator=gen)
                def fwd():return self.model.forward_full(self.model.embed(items,acts,b.pos_full),b)
            fwd();torch.cuda.synchronize()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):out=fwd()
            def once():
                t=time.perf_counter();g.replay();self.done.record();self.done.synchronize()
                return (time.perf_counter()-t)*1000
            warm=once();count=max(3,min(max_iterations,math.ceil(seconds*1000/max(warm,.001))))
            vals=[once() for _ in range(count)]
            if not torch.isfinite(out).all():raise RuntimeError('Nonfinite reference output')
            result.append(dict(mode=mode,policy='reference',bytes=0,mean_ms=statistics.mean(vals),
                               median_ms=statistics.median(vals),samples_ms=vals,iterations=count))
            g.reset();del g,out;gc.collect();torch.cuda.empty_cache()
        return result

    def close_graphs(self):
        torch.cuda.synchronize()
        for g in (self.graph,self.transfer_graph):
            if g is not None:g.reset()
        self.graph=None;self.transfer_graph=None
        gc.collect()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True)
    ap.add_argument('--cases',default='1x512,1x4096,1x16384,1x32768,8x512,8x4096,8x16384,8x32768')
    ap.add_argument('--modes',default='tcp1,tcp4,rdma_host,rdma_gpu')
    ap.add_argument('--policies',default='whole,layer')
    ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--iterations',type=int,default=12)
    ap.add_argument('--seconds',type=float,default=1.0)
    ap.add_argument('--resume',action='store_true')
    a=ap.parse_args()
    torch.set_num_threads(1)
    hd,rank,E=bootstrap()
    os.sched_setaffinity(0,{46})
    links=Connections(hd,rank,E)
    completed_cases=set();previous=[]
    if rank==0 and a.resume and Path(a.out).exists():
        oldmeta=Path(a.out).with_suffix('.metadata.json')
        if oldmeta.exists():
            old=json.loads(oldmeta.read_text());previous=old.pop('previous_runs',[])+[old]
            previous=[m for m in previous if m.get('benchmark_version')==BENCHMARK_VERSION]
        records=[json.loads(x) for x in Path(a.out).read_text().splitlines() if x.strip()]
        needed={(m,p) for m in a.modes.split(',') for p in a.policies.split(',')}
        needed|={('local_gpu','reference'),('recompute','reference')}
        groups={}
        for r in records:
            if r.get('benchmark_version')==BENCHMARK_VERSION:groups.setdefault((r['repeat'],r['B'],r['L']),[]).append(r)
        completed_cases={key for key,rs in groups.items() if len(rs)==len(needed) and {(r['mode'],r['policy']) for r in rs}==needed}
        retained=[r for r in records if (r['repeat'],r['B'],r['L']) in completed_cases]
        backup=Path(a.out).with_name(Path(a.out).stem+'.before_resume.'+str(os.environ.get('SLURM_JOB_ID','local'))+'.jsonl')
        backup.write_bytes(Path(a.out).read_bytes())
        for r in retained:
            r.setdefault('job',previous[-1].get('job','unknown') if previous else 'unknown')
            r.setdefault('nodes',[n['host'] for n in previous[-1]['nodes']] if previous else [])
        Path(a.out).write_text(''.join(json.dumps(r)+'\n' for r in retained))
        print('RESUME_RETAINED',len(retained),'COMPLETE_CASES',len(completed_cases),flush=True)
    if rank==0:
        meta=dict(nodes=links.net,connections={str(k):v.metadata() for k,v in links.clients.items()},
                  argv=sys.argv,job=os.environ.get('SLURM_JOB_ID'),seed=SEED,previous_runs=previous,benchmark_version=BENCHMARK_VERSION,intraop_threads=torch.get_num_threads())
        Path(a.out).with_suffix('.metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
        print('NETWORK',json.dumps(meta),flush=True)
        torch.manual_seed(20261207)
        with torch.inference_mode():
            model=HSTU(CONFIGS['M'])
            for rep in range(a.repeats):
                for B,L in (tuple(map(int,x.split('x'))) for x in a.cases.split(',')):
                    if (rep,B,L) in completed_cases:continue
                    cell=Case(links,model,B,L)
                    try:
                        for ref in cell.references(a.iterations,a.seconds):
                            append(a.out,dict(experiment='transport',benchmark_version=BENCHMARK_VERSION,repeat=rep,B=B,L=L,job=os.environ.get('SLURM_JOB_ID'),nodes=[n['host'] for n in links.net],**ref))
                        order=[(m,p) for m in a.modes.split(',') for p in a.policies.split(',')]
                        random.Random(1000+rep*10+B+L).shuffle(order)
                        for mode,policy in order:
                            print('START_CELL',rep,B,L,mode,policy,flush=True)
                            cell.prepare(mode,policy)
                            stats=cell.measure(a.iterations,a.seconds)
                            if cell.client:stats["tcp_socket_metadata"]=cell.client.metadata()
                            append(a.out,dict(experiment='transport',benchmark_version=BENCHMARK_VERSION,repeat=rep,B=B,L=L,mode=mode,policy=policy,job=os.environ.get('SLURM_JOB_ID'),nodes=[n['host'] for n in links.net],**stats))
                    finally:cell.close_graphs();del cell;gc.collect();torch.cuda.empty_cache()
        meta['connections_after']={str(k):v.metadata() for k,v in links.clients.items()}
        Path(a.out).with_suffix('.metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    final_tcp=hd.gather(dict(servers=[v.metadata() for v in links.servers],clients={str(k):v.metadata() for k,v in links.clients.items()}))
    if rank==0:
        meta['tcp_final']=final_tcp
        Path(a.out).with_suffix('.metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    hd.barrier();links.close()


if __name__=='__main__':main()
