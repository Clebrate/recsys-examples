"""Average equivalent reported schemes across A/B/C, without remeasuring or pooling requests."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
# name, short plot label, data route/meaning, family
SPECS={
 'recompute':('完全重算','完全重算','不获取远端KV；GPU重新计算历史与候选，作为同形状计算参考。','reference'),
 'local_gpu':('显存已就绪参考','显存已就绪（参考）','历史KV已在目标GPU，只计算候选；作为计算参考。','reference'),
 'tcp1_whole':('TCP单连接，全量预取','TCP单连接·全量','远端CPU→TCP单连接→本地主机暂存→GPU；全部到GPU后计算。','tcp'),
 'tcp1_layer':('TCP单连接，逐层流水','TCP单连接·逐层','同一路径，当前层到GPU后即可计算，后续层继续搬运。','tcp'),
 'tcp4_whole':('TCP四连接，全量预取','TCP四连接·全量','远端CPU→同网卡上的4条TCP连接→本地主机暂存→GPU；全量到齐再计算。','tcp'),
 'tcp4_layer':('TCP四连接，逐层流水','TCP四连接·逐层','同一路径，按层重叠网络接收、主机到GPU拷贝和计算。','tcp'),
 'rdma_host_whole':('RDMA经CPU暂存，全量预取','RDMA经CPU·全量','远端CPU→RDMA→本地锁页CPU暂存→GPU；全量到齐再计算。','rdma'),
 'rdma_host_layer':('RDMA经CPU暂存，逐层流水','RDMA经CPU·逐层','同一路径，按层重叠网络接收、主机到GPU拷贝和计算；暂存不是可命中缓存。','rdma'),
 'rdma_gpu_whole':('RDMA直达GPU，全量预取','RDMA直达GPU·全量','远端CPU→RDMA网卡→GPU显存；等全部历史到齐后计算。','rdma'),
 'rdma_gpu_layer':('RDMA直达GPU，逐层等待/流水','RDMA直达GPU·逐层','CPU提交RDMA，数据直接进入GPU；按层等待数据再使用。归并提交/事件实现略有不同。','rdma'),
 'rdma_gpu_fused':('RDMA直达GPU，融合等待','RDMA直达GPU·融合等待','CPU持续轮询完成状态，将数据等待融合到attention计算中。','rdma'),
 'rdma_cpu_gdr_tile':('CPU逐块提交，直接发布进度','CPU逐块＋直接进度通知','CPU提交RDMA，数据直达GPU；经GDRCopy直接更新显存进度，attention逐块等待。','rdma'),
 'rdma_gpu_progress_tile':('CPU逐块提交，GPU内核转发通知','CPU逐块＋GPU转发通知','RDMA数据直达GPU；GPU内核把完成进度发布给计算，不是跨GPU转发KV。','rdma'),
 'rdma_gpu_post_tile':('GPU发起，专用线程发布进度','GPU发起＋专用进度发布','GPU线程发起RDMA，由专用GPU线程发布进度，attention逐块消费数据。','rdma'),
 'rdma_gpu_cq_tile':('GPU发起，直接检查完成队列','GPU发起＋直接检查完成','GPU发起RDMA，attention直接检查网卡完成记录，减少独立进度发布。','rdma'),
 'dual_direct':('双网卡都直写GPU0','双网卡都直写GPU0','两张本机网卡各读一半，全部直接写GPU0；每层到齐再计算。','dual'),
 'dual_relay':('双网卡＋邻GPU中转KV（我们的方案）','我们的双网卡＋邻GPU中转','两NIC各写附近GPU，GPU1经NVLink把半份KV转给GPU0；按层汇合计算。','ours'),
}
ORDER=['recompute','tcp1_whole','tcp1_layer','tcp4_whole','tcp4_layer',
       'rdma_host_whole','rdma_host_layer','rdma_gpu_whole','rdma_gpu_layer','rdma_gpu_fused',
       'rdma_cpu_gdr_tile','rdma_gpu_progress_tile','rdma_gpu_post_tile','rdma_gpu_cq_tile',
       'dual_direct','dual_relay','local_gpu']
A={'recompute':'recompute','local':'local_gpu','basic':'rdma_gpu_layer','fused':'rdma_gpu_fused',
   'tile_gdr':'rdma_cpu_gdr_tile','tile_relay':'rdma_gpu_progress_tile',
   'gpu_post':'rdma_gpu_post_tile','gpu_direct_completion':'rdma_gpu_cq_tile'}
B={'single_layer':'rdma_gpu_layer','single_tile':'rdma_cpu_gdr_tile',
   'dual_direct':'dual_direct','dual_relay':'dual_relay'}


def scheme(row):
    stage=row['stage'][0];mode=row['mode']
    if stage=='A':
        if mode.startswith('tile_rows_'):
            count=int(mode.removeprefix('tile_rows_'))
            key=f'tile_rows_{count}'
            SPECS.setdefault(key,(f'逐块直接通知，块大小{count}行',f'块大小{count}行',
                f'单网卡CPU提交＋显存直接进度通知，传输块固定{count}行；仅单轮补充测量。','sweep'))
            return key
        return A[mode]
    if stage=='B':return B[mode]
    if stage=='C':
        if mode in ('recompute','local_gpu'):return mode
        return f"{mode}_{row['policy']}"
    raise ValueError(stage)


def aggregate(path):
    source=list(csv.DictReader(path.open(newline='',encoding='utf-8')))
    assert len(source)==160, f'Expected the complete 160-row source matrix, got {len(source)}'
    grouped=defaultdict(list)
    for row in source:
        assert row['config']=='M' and int(row['C'])==256
        key=(int(row['B']),int(row['L']),scheme(row))
        grouped[key].append(row)
    assert len(grouped)==132, len(grouped)
    output=[]
    for (batch,length,key),rows in sorted(grouped.items()):
        stages=[row['stage'][0] for row in rows]
        assert len(stages)==len(set(stages)), f'Duplicate source inside a batch: {key,stages}'
        values={row['stage'][0]:float(row['latency_ms']) for row in rows}
        name,short,meaning,family=SPECS[key]
        output.append(dict(B=batch,L=length,scheme_id=key,scheme=name,short_label=short,
                           average_latency_ms=statistics.mean(values.values()),
                           source_stages='+'.join(sorted(stages)),source_count=len(rows),
                           source_latencies_ms=json.dumps(values,ensure_ascii=False,sort_keys=True),
                           source_repeats=';'.join(f"{r['stage'][0]}:{r['repeats']}" for r in sorted(rows,key=lambda r:r['stage'])),
                           family=family,nic_count=0 if family=='reference' else (2 if family in ('dual','ours') else 1),
                           helper_gpu=family=='ours',description=meaning))
    lookup={(r['B'],r['L'],r['scheme_id']):r['average_latency_ms'] for r in output}
    for r in output:
        ref=lookup.get((r['B'],r['L'],'recompute'))
        nic=lookup.get((r['B'],r['L'],'rdma_cpu_gdr_tile'))
        r['speedup_vs_recompute']=ref/r['average_latency_ms'] if ref is not None else None
        r['speedup_vs_single_nic_tile']=nic/r['average_latency_ms'] if nic is not None else None
    assert sum(r['source_count'] for r in output)==len(source)
    assert len([r for r in output if (r['B'],r['L'])==(8,16384)])==17
    return source,output


def write_report(source,rows,outdir):
    outdir.mkdir(parents=True,exist_ok=True)
    with (outdir/'averaged_latencies.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    main=sorted((r for r in rows if (r['B'],r['L'])==(8,16384)),key=lambda r:ORDER.index(r['scheme_id']))
    lookup={r['scheme_id']:r for r in main}
    baseline=lookup['recompute']['average_latency_ms'];nic=lookup['rdma_cpu_gdr_tile']['average_latency_ms']
    relay=lookup['dual_relay']
    lines=['# 全方案跨批次平均延迟、加速比和含义','',
           '按用户要求，将 A/B/C 中属于同一高层方案的已报告延迟做等权算术平均；未新增硬件测量。',
           '每批输入沿用原表“每轮主机均值的中位数”，本次再平均出现的批次；不按样本数加权，不把缺失批次补0。',
           'A=2026-12-03最初复现；B=2026-12-03双网卡；C=2026-12-07网络对照。',
           '公式：平均延迟 = 各出现批次延迟之和 / 出现批次数；加速比 = 同形状平均重算延迟 / 方案平均延迟。大于1表示快于重算。','',
           '**归并边界**：重算(A/C)、显存已就绪(A/C)、单网卡GPU直达逐层(A/B/C)、CPU逐块＋直接显存通知(A/B)。其余独立保留。',
           '单网卡逐层是按数据路径和等待粒度归类，具体CPU提交、事件/等待实现略有差异；这是跨批次汇总，不是新的同机配对实验。',
           '全量预取、逐层流水、融合等待、逐块等待不会合并；GPU转发进度通知不与跨GPU转发KV合并。','',
           '## 主配置：M / BF16 / 批量8 / 历史16384 / 每用户256候选','',
           f'平均重算基线：**{baseline:.6f} ms**。平均单网卡逐块直接通知基线：**{nic:.6f} ms**。',
           f'我们的GPU中转：**{relay["average_latency_ms"]:.6f} ms**，相对平均重算 **{relay["speedup_vs_recompute"]:.4f}倍**，相对平均单网卡逐块 **{relay["speedup_vs_single_nic_tile"]:.4f}倍**。','',
           '![所有方案平均延迟及加速比](scheme_latency_speedup.png)','',
           '| 方案 | 平均端到端 ms | 相对平均重算 | 相对单网卡逐块 | 来源 |',
           '|---|---:|---:|---:|---|']
    for r in main:
        name='**'+r['scheme']+'**' if r['scheme_id']=='dual_relay' else r['scheme']
        lines.append(f"| {name} | {r['average_latency_ms']:.3f} | {r['speedup_vs_recompute']:.3f}× | {r['speedup_vs_single_nic_tile']:.3f}× | {r['source_stages']} |")
    lines+=['','## 主配置的逐批均值输入','',
            '| 归并方案 | A ms | B ms | C ms | 等权平均 ms |','|---|---:|---:|---:|---:|']
    for key in ['recompute','local_gpu','rdma_gpu_layer','rdma_cpu_gdr_tile']:
        r=lookup[key];values=json.loads(r['source_latencies_ms'])
        cells=[f'{values[s]:.6f}' if s in values else '—' for s in 'ABC']
        lines.append(f"| {r['scheme']} | "+' | '.join(cells)+f" | {r['average_latency_ms']:.6f} |")
    lines+=['','## 各方案是什么意思','',
            '| 方案 | 数据路径与机制 | 网卡 / 邻GPU资源 |','|---|---|---|']
    for r in main:
        resource='计算参考，无网络' if r['family']=='reference' else (f"{r['nic_count']}张网卡"+('＋GPU1临时接收及NVLink转发' if r['helper_gpu'] else ''))
        lines.append(f"| {r['scheme']} | {r['description']} | {resource} |")
    lines+=['','## 全形状趋势','',
            '仅连接实际已测点；邻GPU中转在历史512未测量，保留缺口。',
            '![各形状的平均延迟和相对重算加速比](shape_trends.png)','',
            '## 完整平均矩阵','',
            f'原160条阶段聚合数据合并为{len(rows)}条“方案/形状”记录；全部记录的来源批次数合计仍为160。','',
            '| B | L | 方案 | 平均 ms | 相对重算 | 来源 | 来源轮数 |','|---:|---:|---|---:|---:|---|---|']
    for r in sorted(rows,key=lambda r:(r['B'],r['L'],ORDER.index(r['scheme_id']) if r['scheme_id'] in ORDER else 1000+int(r['scheme_id'].split('_')[-1]))):
        speed='—' if r['speedup_vs_recompute'] is None else f"{r['speedup_vs_recompute']:.3f}×"
        lines.append(f"| {r['B']} | {r['L']} | {r['scheme']} | {r['average_latency_ms']:.6f} | {speed} | {r['source_stages']} | {r['source_repeats']} |")
    lines+=['','## 解释范围','',
            '- 加速比可跨批次汇总，是用户指定的展示口径；不同节点、实现和资源预算的影响没有被消除。',
            '- 双网卡中转增加一张活跃网卡、一个CPU传输工作线程、GPU1显存和NVLink资源。',
            '- 所有延迟包含模型计算；GPU中转数值不是纯NVLink拷贝耗时。',
            '- 显存已就绪是计算参考，不是能直接替代远端取数的线上方案；重算的合成输入与缓存pattern不一一对应。',
            '- TCP为当前Python持久socket、IPoIB MTU2044与系统配置的结果，不代表所有TCP上限。',
            '- 约86.8～87.2ms的控制机制差异很小，没有显著性检验，不把小数位排序当成明确优劣。',
            '- 单轮分块补点不升级为三轮测量；B1/L1024未测重算，加速比留空。',
            '- 此表不混入服务排队P99。输入和本脚本均保留，CSV含全部来源数值便于复算。','']
    (outdir/'RESULTS.md').write_text('\n'.join(lines))
    return main


def plot(rows,main,outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager,ticker
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    colors={'reference':'#777777','tcp':'#D89000','rdma':'#0072B2','dual':'#8B5AA5','ours':'#00966D','sweep':'#999999'}
    fig,ax=plt.subplots(figsize=(13,11.2));fig.subplots_adjust(left=.46,right=.76,top=.86,bottom=.13)
    values=[r['average_latency_ms'] for r in main]
    low,high=min(values),max(values);ratio=high/low
    ax.set_xscale('log');ax.set_xlim(low/ratio**.12,high*ratio**.12)
    ax.set_ylim(len(main)-.3,-.9)
    ax.set_yticks(range(len(main)),[r['short_label']+' ['+r['source_stages']+']' for r in main],fontsize=13)
    for y,r in enumerate(main):
        ours=r['scheme_id']=='dual_relay'
        if ours:ax.axhspan(y-.43,y+.43,color=colors['ours'],alpha=.09,zorder=0)
        ax.scatter(r['average_latency_ms'],y,s=150 if ours else 58,marker='*' if ours else ('D' if r['family']=='reference' else 'o'),
                   color=colors[r['family']],zorder=3)
        ax.text(1.24,y,f"{r['average_latency_ms']:.2f}",transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=13,
                fontweight='bold' if ours else 'normal')
        ax.text(1.68,y,f"{r['speedup_vs_recompute']:.2f}×",transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=13,
                fontweight='bold' if ours else 'normal')
    baseline=next(r['average_latency_ms'] for r in main if r['scheme_id']=='recompute')
    ax.axvline(baseline,color='#777777',ls='--',lw=1)
    ax.grid(axis='x',which='major',color='#DDDDDD',lw=.7);ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda value,_:f'{value:g}'))
    ax.tick_params(axis='x',labelsize=12);ax.tick_params(axis='y',length=0,pad=12)
    ax.set_xlabel('平均端到端延迟（ms，对数轴；越靠左越快）',fontsize=13,labelpad=11)
    for spine in ['top','left','right']:ax.spines[spine].set_visible(False)
    fig.suptitle('所有方案：跨批次平均延迟与加速比',fontsize=20,y=.975)
    fig.text(.5,.935,'M / BF16 / 批量 8 / 历史 16384 / 256 候选；相同类别按出现批次等权平均',ha='center',fontsize=12)
    fig.text(.832,.895,'平均 ms',ha='right',fontsize=13)
    fig.text(.964,.895,'相对重算',ha='right',fontsize=13)
    fig.text(.5,.065,f'重算基线 {baseline:.3f} ms = 1×；加速比 = 重算平均延迟 ÷ 方案平均延迟',ha='center',fontsize=12)
    fig.text(.5,.037,'绿色星号为我们的 KV 中转；使用额外网卡与邻 GPU。显存已就绪仅为计算参考。',ha='center',fontsize=11,color='#555555')
    fig.text(.5,.014,'A/B/C 来自不同实验批次；这些汇总不是新的同机配对测量，也不是纯 NVLink 拷贝计时。',ha='center',fontsize=10,color='#666666')
    fig.savefig(outdir/'scheme_latency_speedup.png',dpi=180,facecolor='white')
    fig.savefig(outdir/'scheme_latency_speedup.svg',facecolor='white');plt.close(fig)
    selected=['recompute','tcp4_layer','rdma_host_layer','rdma_gpu_layer','rdma_cpu_gdr_tile','dual_relay']
    labels={'recompute':'重算（1×基线）','tcp4_layer':'TCP四连接逐层','rdma_host_layer':'RDMA经CPU逐层',
            'rdma_gpu_layer':'RDMA直达GPU逐层','rdma_cpu_gdr_tile':'单网卡逐块直接通知','dual_relay':'我们的双网卡邻GPU中转'}
    series_colors={'recompute':'#666666','tcp4_layer':'#E69F00','rdma_host_layer':'#CC79A7','rdma_gpu_layer':'#0072B2',
                   'rdma_cpu_gdr_tile':'#009E73','dual_relay':'#C43D3D'}
    fig,axes=plt.subplots(2,2,figsize=(15,10.2));fig.subplots_adjust(left=.08,right=.98,top=.88,bottom=.20,hspace=.38,wspace=.25)
    for i,batch in enumerate((1,8)):
        for key in selected:
            series=sorted([r for r in rows if r['B']==batch and r['scheme_id']==key and r['L'] in (512,4096,16384,32768)],key=lambda r:r['L'])
            x=[r['L'] for r in series]
            for j,metric in enumerate(('average_latency_ms','speedup_vs_recompute')):
                axes[i,j].plot(x,[r[metric] for r in series],marker='*' if key=='dual_relay' else 'o',
                               ms=10 if key=='dual_relay' else 5,color=series_colors[key],label=labels[key],lw=2,
                               linestyle='--' if key=='recompute' else '-')
        for j in (0,1):
            axes[i,j].set_xscale('log',base=2);axes[i,j].set_xticks([512,4096,16384,32768],['512','4K','16K','32K'])
            axes[i,j].set_yscale('log');axes[i,j].grid(which='major',color='#DDDDDD',lw=.6)
            axes[i,j].set_xlabel('历史长度（token）',fontsize=12)
            axes[i,j].set_title(f'批量 {batch}：'+('平均延迟' if j==0 else '相对平均重算的加速比'),fontsize=13)
        axes[i,0].set_ylabel('端到端延迟（ms，对数轴）',fontsize=12)
        axes[i,1].set_ylabel('加速比（对数轴，>1 更快）',fontsize=12)
        axes[i,1].axhline(1,color='#888888',ls=':',lw=1)
    handles,legend_labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='lower center',bbox_to_anchor=(.5,.06),ncol=3,frameon=False,fontsize=12)
    fig.suptitle('各形状下的平均延迟与加速比',fontsize=20,y=.97)
    fig.text(.5,.925,'同一类别按出现批次平均；全图只连接已测点，历史 512 的邻 GPU 中转未测量',ha='center',fontsize=12)
    fig.text(.5,.025,'跨批次汇总，不是新的同机配对实验；双网卡中转使用额外资源。',ha='center',fontsize=11,color='#555555')
    fig.savefig(outdir/'shape_trends.png',dpi=170,facecolor='white');fig.savefig(outdir/'shape_trends.svg',facecolor='white');plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE/'source_latencies.csv')
    parser.add_argument('--output',type=Path,default=HERE)
    args=parser.parse_args()
    source,rows=aggregate(args.input)
    main_rows=write_report(source,rows,args.output)
    plot(rows,main_rows,args.output)
    manifest=dict(aggregation='Arithmetic mean of available stage-reported latencies, each stage equally weighted',
                  input_rows=len(source),output_rows=len(rows),main_scheme_count=len(main_rows),
                  input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                  speedup_baseline='Average recompute for the same B,L; empty if unmeasured')
    (args.output/'aggregation.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('AUDITED',len(source),'source rows ->',len(rows),'scheme/shape means;',len(main_rows),'main schemes')
    for r in main_rows:print(r['scheme_id'],f"{r['average_latency_ms']:.6f}",f"{r['speedup_vs_recompute']:.6f}x",r['source_stages'])


if __name__=='__main__':main()
