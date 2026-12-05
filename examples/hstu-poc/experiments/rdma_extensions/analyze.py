"""Summarize repeated real measurements and audit identical serving inputs."""
import collections
import gzip
import hashlib
import json
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
RUN=DATA/'run1'


def load_records(name):
    return [json.loads(l) for l in (RUN/name).read_text().splitlines()]


def supplement(lines,folder,filename,labels,title,description):
    directory=DATA/folder
    if not (directory/'COMPLETE').exists(): return
    rows=[json.loads(l) for l in (directory/filename).read_text().splitlines()]
    correct=[r for r in rows if r['label']=='correctness']
    timed=[r for r in rows if r['label']!='correctness']
    assert len(correct)==len(labels)
    assert len(timed)==6*len(labels)
    assert all(r['bad_words']==0 for r in rows)
    by_input=collections.defaultdict(list)
    for r in timed: by_input[r['label']].append(r)
    for label,rs in by_input.items():
        assert len(rs)==len(labels)
        assert len({r['total_bytes'] for r in rs})==1
        assert len({r['n_all'] for r in rs})==1
        reference=None
        for r in rs:
            with gzip.open(directory/(label+'_'+r['policy']+'.requests.jsonl.gz'),'rt') as f:
                records=[json.loads(x) for x in f]
            inputs=[(x['id'],x['L'],x['arrival']) for x in records]
            assert [x[0] for x in inputs]==list(range(r['n_all']))
            if reference is None: reference=inputs
            else: assert inputs==reference
    lines+=['','## '+title,'',description,'',
            '| 负载 | 策略 | 短 P99 ms | 长 P99 ms | 全部 P99 ms | 用户/s | 短请求入场等待 P99 ms |',
            '|---:|---|---:|---:|---:|---:|---:|']
    groups=collections.defaultdict(list)
    for r in timed: groups[float(r['label'].split('_load')[1]),r['policy']].append(r)
    for load in (0.7,0.9):
        for policy,text in labels.items():
            rs=groups[load,policy]
            assert len(rs)==3
            vals=[statistics.median(r[k]['p99_ms'] for r in rs) for k in ('short','long','all')]
            rate=statistics.median(r['achieved'] for r in rs)
            admit=statistics.median(r['short']['admission_p99_ms'] for r in rs)
            lines.append(f'| {load:.0%} | {text} | {vals[0]:.3f} | {vals[1]:.3f} | {vals[2]:.3f} | {rate:.2f} | {admit:.3f} |')
    lines+=['',f'已审计 {len(by_input)} 组相同输入；正确性运行 {sum(r["checks"] for r in correct)} 次检查，计时运行采样 {sum(r["checks"] for r in timed)} 次，均通过。']


def main():
    manifest=json.loads((HERE/'data-manifest.json').read_text())
    for item in manifest['files']:
        data=(HERE/item['path']).read_bytes()
        assert len(data)==item['bytes'], item['path']
        assert hashlib.sha256(data).hexdigest()==item['sha256'], item['path']
    multi=load_records('multinic_final.jsonl')
    if len(multi)!=72: raise ValueError(f'Expected 72 multicard measurements, got {len(multi)}')
    groups=collections.defaultdict(list)
    for r in multi:
        assert r['bad_words']==0 and r['model_output_equal']
        groups[r['B'],r['L'],r['mode']].append(r)
    med=lambda xs,key:statistics.median(r[key] for r in xs)
    lines=['# 多网卡与混合请求调度：实机结果','',
           '以下为每轮请求均值的三轮中位数。原始结果和逐请求记录保存在 `data/run1/`、`data/run2/`、`data/run3/`。','',
           '多网卡实现将每层 KV 分成两路，分别经目标 GPU 和邻近 GPU 各自的网卡拉取；邻卡数据经 NVLink 转入目标 GPU。当前层完成后即可计算，同时后续层继续传输。远端两张网卡注册同一份 CPU 数据。','',
           '```mermaid','flowchart LR',
           '  R["远端 CPU：同一份 KV"] --> A["第一路 RDMA：网卡 0"] --> G["GPU 0：模型计算"]',
           '  R --> B["第二路 RDMA：网卡 1"] --> H["GPU 1：临时接收区"]',
           '  H -->|"NVLink：按层转发"| G','```','',
           '## 多网卡：以单网卡逐块等待作为基线','',
           '| 用户数 | 历史 | 单网卡逐块 ms | 双网卡直写 ms | 双网卡接力 ms | 接力加速比 | 接力延迟降低 |',
           '|---:|---:|---:|---:|---:|---:|---:|']
    for B,L in sorted({(r['B'],r['L']) for r in multi}):
        base=med(groups[B,L,'single_tile'],'mean_ms')
        direct=med(groups[B,L,'dual_direct'],'mean_ms')
        relay=med(groups[B,L,'dual_relay'],'mean_ms')
        lines.append(f'| {B} | {L} | {base:.4f} | {direct:.4f} | {relay:.4f} | {base/relay:.3f}× | {100*(1-relay/base):.2f}% |')
    lines+=['','取数单独计时（包含提交、等待以及接力拷贝，不包含模型前向）：','',
            '| 用户数 | 历史 | 单网卡取数 ms | 接力取数 ms | 接力有效 GB/s |',
            '|---:|---:|---:|---:|---:|']
    for B,L in sorted({(r['B'],r['L']) for r in multi}):
        base=med(groups[B,L,'single_tile'],'transfer_mean_ms')
        relay=med(groups[B,L,'dual_relay'],'transfer_mean_ms')
        n=groups[B,L,'dual_relay'][0]['bytes']
        lines.append(f'| {B} | {L} | {base:.4f} | {relay:.4f} | {n/relay/1e6:.2f} |')
    rows=load_records('mixed.jsonl')
    correctness=[r for r in rows if r['label']=='correctness']
    timed=[r for r in rows if r['label']!='correctness']
    assert len(correctness)==4 and len(timed)==36,(len(correctness),len(timed))
    assert all(r['bad_words']==0 for r in rows)
    by_input=collections.defaultdict(list)
    for r in timed: by_input[r['label']].append(r)
    audited=0
    for label,rs in by_input.items():
        assert len(rs)==4
        assert len({r['total_bytes'] for r in rs})==1
        assert len({r['n_all'] for r in rs})==1
        reference=None
        for r in rs:
            with gzip.open(RUN/(label+'_'+r['policy']+'.requests.jsonl.gz'),'rt') as f:
                trace=[json.loads(x) for x in f]
            inputs=[(x['id'],x['L'],x['arrival']) for x in trace]
            if reference is None: reference=inputs
            else: assert inputs==reference,(label,r['policy'])
        audited+=1
    lines+=['','## 混合请求：短请求、长请求与总吞吐同时报告','',
            '90% 为 512 历史、10% 为 16384 历史，泊松到达；负载比例相对理论单网卡容量。',
            '同一重复内使用完全相同的到达时间、请求长度、用户版本、模型计算和总字节数。',
            '固定 4 MiB 传输量子、16 个接收槽位、最多 8 个排队传输工作项。',
            '四个策略都使用单请求模型计算，未实现动态计算批处理。','',
            '| 负载 | 策略 | 短请求 P99 ms | 长请求 P99 ms | 全部 P99 ms | 完成用户/s |',
            '|---:|---|---:|---:|---:|---:|']
    labels={'whole_fifo':'整请求先来先服务','chunk_fifo':'分块先来先服务',
            'round_robin':'分块轮转','aged_round_robin':'分块轮转，50 ms 等待保护'}
    mg=collections.defaultdict(list)
    for r in timed: mg[float(r['label'].split('_load')[1]),r['policy']].append(r)
    for load in (0.4,0.7,0.9):
        for policy in labels:
            rs=mg[load,policy]
            values=[statistics.median(r[k]['p99_ms'] for r in rs) for k in ('short','long','all')]
            rate=med(rs,'achieved')
            lines.append(f'| {load:.0%} | {labels[policy]} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} | {rate:.2f} |')
    lines+=['','## 审计与边界','',
            f'- 已审计 {audited} 组相同输入轨迹，每组 4 个策略；每组总字节数、请求数一致。',
            f'- 独立正确性阶段共 {sum(r["checks"] for r in correctness)} 次请求检查；计时阶段采样 {sum(r["checks"] for r in timed)} 次，均通过。',
            '- 多网卡每个计时点都校验全部历史 KV 字节和模型输出；所有结果通过。',
            '- 多网卡接力增加一张活跃网卡、一个 CPU 传输工作线程，以及邻近 GPU 的显存和拷贝资源；实验中邻近 GPU 空闲。不能推断满载整机吞吐也按相同比例增加。',
            '- 混合负载是短时间人工负载：每点预热 1 秒、发流 8 秒，随后排空；不是生产 SLA 证明。',
            '- 总吞吐包含排空阶段。长短请求调度可能改变不同请求的等待时间，应同时检查长请求与全部请求的尾延迟。',
            '- 本表仅使用修正邻卡拷贝计算图捕获问题后完成的测量；首次失败不计入统计。']
    supplement(lines,'run2','mixed_reserved.jsonl',{
        'whole_fifo':'整请求先来先服务',
        'round_robin':'分块轮转',
        'whole_fifo_reserved':'整请求先来先服务，保留短请求槽位',
        'round_robin_reserved':'分块轮转，保留短请求槽位',
        'aged_round_robin_reserved':'带等待时间保护的轮转，保留短请求槽位'},
        '补充实验：为短请求保留接收容量',
        '保持 16 个槽位和相同的 12 GiB 接收区；受保护策略最多允许 12 个长请求占槽，短请求仍可使用任意空槽。传输量子 4 MiB，排队工作项最多 8 个。')
    supplement(lines,'run3','mixed_priority.jsonl',{
        'whole_fifo':'整请求先来先服务',
        'round_robin_reserved':'分块轮转，保留短请求槽位',
        'short_network_reserved':'短请求优先传输，长请求之间先来先服务',
        'short_first_reserved':'短请求优先传输和计算，长请求之间先来先服务'},
        '最后一轮：长请求保持顺序，短请求在分块边界优先通过',
        '同一批次内以整请求先来先服务为基线。分块策略使用 16 MiB 量子和最多 2 个排队工作项，保持约 32 MiB 的分块待传窗口，以减少控制开销。受保护策略仍只使用原有 16 个槽位、12 GiB 接收区。')
    (HERE/'MEASUREMENTS.md').write_text('\n'.join(lines)+'\n')
    print('WROTE',HERE/'MEASUREMENTS.md')


if __name__=='__main__': main()
