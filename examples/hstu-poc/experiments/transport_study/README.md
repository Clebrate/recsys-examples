# 普通 TCP、主机暂存 RDMA 与显存直达 RDMA 对照实验

本目录对同一个 HSTU 候选计算任务，比较三类远端 KV 获取路径，回答“普通网络、RDMA
与 GPU 显存直达分别改变了多少延迟”。它不增加本地 CPU KV 缓存；锁页主机内存只是当前请求的暂存区。

结果入口：

- [中文完整结果与计时边界](RESULTS.md)
- [汇总 CSV](transport_summary.csv)
- [四面板延迟图 PNG](figures/transport_latency.png)、[矢量 SVG](figures/transport_latency.svg)
- [实验设计及实现说明](EXPERIMENT.md)
- [之前的双网卡、中转和混合请求调度结果](../rdma_extensions/MEASUREMENTS.md)

## 比较什么

| 记录中的模式 | 数据路径 | 流/队列与工作线程 |
|---|---|---|
| `tcp1` | 远端 CPU → TCP → 本机锁页 CPU 暂存区 → GPU | 1 条持久 TCP 连接，两端各 1 个收发线程 |
| `tcp4` | 同上，将每段范围分到 4 条连接 | 4 条持久 TCP 连接，两端各 4 个收发线程 |
| `rdma_host` | 远端 CPU → RDMA → 同一主机暂存区 → GPU | 4 个 RDMA 队列对，推理端 1 个传输工作线程 |
| `rdma_gpu` | 远端 CPU → GPUDirect RDMA → GPU 显存 | 4 个 RDMA 队列对，推理端 1 个传输工作线程 |

TCP 服务端直接发送调用者所持有源缓冲区的 `memoryview`，客户端用 `recv_into` 接收到预分配的主机内存，
不将 KV 转成 Python 对象序列化。memoryview 不代表操作系统零拷贝，TCP 仍经过内核协议栈及其正常数据拷贝。连接长期复用；计划只配置一次，每次请求每条连接发送一字节触发。
RDMA 主机暂存与 TCP 使用同一个主机缓冲和相同的 CPU → GPU 拷贝计划；最终模型读取同一个 GPU KV 布局。

所有路径分别测试两种消费策略：

- `whole`：整份 KV 接收并搬到 GPU 后，才开始候选模型计算。
- `layer`：当前层接收完成、必要的 CPU → GPU 拷贝完成后，该层开始计算，后续层继续传输。
  这是层间流水，没有实现同一层的逐 attention 块网络消费。

统一策略使网络路径有可比较的等待和重叠机会。之前报告中的最优逐块 RDMA 等待方案属于另一套实验，
不能直接混入本组作为协议收益的单因素对照。

## 工作负载与正式版本

- 使用真实 RDMA/TCP 数据搬运与实际 HSTU GPU 前向，不是网络带宽估算或队列模拟。
- 模型为 M：8 层、宽度 1024、4 头 × 256 维、BF16，每用户 256 个候选。
- 远端主机内存填充种子为 99 的确定性有限值；所有路径读取同一份历史字节，始终命中。
- 用户数 B 为 1、8；历史长度为 512、4096、16384、32768；共 8 个形状。
- 每个形状重复 3 轮；每轮 4 路径 × 2 策略，外加显存已就绪和完全重算两个计算参考。
  完整数据共 **240 条记录：192 个传输点、48 个计算参考点**。
- 正式版本固定为 `autotune-intraop1-v1`。两端主程序在初始化与张量运算前执行
  `torch.set_num_threads(1)`，元数据验证实际 Torch intra-op 线程数为 1。
  启动脚本仍保留 `OMP_NUM_THREADS=16` 环境，但运行时 Torch 设置覆盖其运算线程数；
  这不限制独立 TCP 收发线程，也不表示整个进程只有一个线程。
- 正式 TCP 不显式设置 socket 发送/接收缓冲：`buffer_bytes_requested=0`，保留 Linux 默认和自动调节。
  初始、逐测量点及结束时均记录实际 socket 缓冲；这里只读取系统配置，没有修改全局 sysctl。
- 早期固定 socket 缓冲或未固定 Torch 线程数的结果仅用于校准、诊断，已单独归档，不参与正式统计。

单次分配超时后可以续跑，但一个 `(repeat, B, L)` 形状组的 10 条记录必须都来自同一作业、同一对节点。
不完整组先备份再整组重跑，不把不同节点上的各路径拼起来比较。三轮可跨同型号 H100 节点，
因此三轮范围包含分配差异，不只是同机计时噪声。元数据保留历史分配，缺失的中断结束快照会如实注明。

## 延迟和正确性如何测量

端到端墙钟计时包含：请求触发/提交、线程唤醒、网络搬运、完成通知与等待、必要的 CPU → GPU 拷贝、
相同的候选模型计算，以及最终 GPU/传输完成。取数计时保留传输、等待及必要拷贝，去掉模型前向。
连接、内存分配与注册、计划配置、编译、计算图捕获和校验不计时。

每点预热后选择 3～12 次端到端样本；每个表格数字为“每轮均值的三轮中位数”，并报告三轮最小～最大值。
不是合并请求后的 P99，也不是置信区间。有效 GB/s 使用原始 KV 字节除以取数耗时，包含路径软件开销。
CPU 时间只统计推理端进程；不代表两端和整个内核/软中断的总 CPU 成本。

每个传输点在计时前清零目标历史区与主机暂存区，检查完整历史 KV 字节和模型输出；计时结束后再次检查，
取数测试后再次检查完整历史字节。并非每个计时样本都单独逐字节校验。分析器拒绝错误、缺失、重复记录，
以及 KV 字节数、原始样本均值、版本、线程数、节点来源不一致的数据。

`local_gpu` 表示 KV 已在显存，只作为候选计算参考。`recompute` 对随机 token 重算整个历史；它与人工
填充的缓存输入/输出不对应，**只作相同模型形状的计算耗时参考**，不要求两者输出相等，不能用其差值
声称隔离了网络协议收益。

## 网络路径与解释范围

TCP 优先选择 `mlx5_0` 对应 IPoIB 地址，并记录两端路由接口、MTU、socket 实际缓冲和 TCP 系统配置。
当前 Eos IPoIB MTU 为 2044 的记录按该配置解释，不将 400 Gb/s RDMA 链路线速当成 TCP 实测带宽。
若不能核对同网卡/fabric，报告会醒目标记，不能把差异全部归因于 RDMA 协议。

即使同一 fabric，TCP 的 Python 收发、IPoIB/TCP 栈、CPU 和软中断分布、MTU、连接数等仍会影响结果。
**本实验是已记录配置下的持久 socket 基线，不是所有 TCP 实现或调优后 IPoIB 的性能上限。**
TCP 四流和 RDMA 单工作线程也不是严格相同的 CPU 资源预算。

这是短时间、单请求、人工常命中数据的模型基准；没有生产 KV 查找、失效更新、长期并发排队或业务收益验证。

## 代码入口

| 文件 | 作用 |
|---|---|
| `transport_compare.py` | 四个传输变体、两种等待策略、模型图与正式数据采集 |
| `tcp_transport.py` | 无 Torch 依赖的持久 TCP 发送、接收、分层完成回调和实时元数据 |
| `native/`、`runtime.py` | 独立编译通信扩展，支持主机 RDMA 接收与 GPU 可见进度；不覆盖之前的构建 |
| `plans.py` | 两端一致的远端/目标字节范围与队列划分 |
| `test_tcp_transport.py` | 五项 CPU 测试：1/4 流多层与两次请求、重配、错误传播、越界拒绝及超过 4 GiB 的范围 |
| `analyze.py` | 正式 240 点、版本、节点和网络路径审计，输出中文表和 CSV |
| `plot.py` | 审计后生成独立 PNG/SVG；需要已有 matplotlib |

## 如何复现

在本目录进行 CPU 检查、审计已完成数据和绘图：

```bash
python3 -m unittest -v test_tcp_transport.py
python3 analyze.py                         # 默认只读 run1/ 的正式测量
python3 plot.py                            # 有 matplotlib 时生成 figures/
```

审计/绘图不会启动网络服务或申请 GPU。图表只能在完整真实数据通过审计后生成。matplotlib 未安装时
绘图脚本明确提示依赖，不自动安装。

GPU 复现需要共享路径上的本仓库、原项目的 CUDA/NCCL/DOCA/FBGEMM/CUTLASS 依赖，以及已经获得的
两节点 DGX H100 Slurm 分配。先根据本机环境设置容器内可见路径：

```bash
export HPOC_CONTAINER_IMAGE=/shared/images/pytorch-26.07.sqsh
export HPOC_NCCL_HOME=/shared/nccl/build
export HPOC_CUTLASS=/shared/cutlass
export HPOC_DOCA_LIB=/shared/recsys-examples/examples/hstu-poc/build/doca
export HPOC_FBGEMM_HSTU=/shared/FBGEMM/fbgemm_gpu/experimental/hstu
export HPOC_CONTAINER_MOUNTS=/shared:/shared
# Eos 使用 /lustre；请替换上述路径及挂载。

bash run-eos.sh build
bash run-eos.sh run runs/new-complete-campaign

# 可选小规模检查，结果与正式数据分开保存：
bash run-eos.sh run runs/new-smoke --cases 1x512 --repeats 1 --iterations 3
```

`run-eos.sh` **只在已有分配里启动每节点一个进程，不申请新资源**。`build` 预编译本目录通信扩展
及原项目 attention；本目录 `build_ext/` 与之前实验隔离。`run` 要求一个全新的输出目录，并禁止覆盖
本目录用于报告的 `run1/`；测量程序自身的追加写入不会接触已提交证据。命令行额外参数不能覆盖 `--out`。

共享 attention 构建可通过 `HPOC_ATTN_BUILD_DIR` 配置。控制端口默认为 29761，TCP 基准端口基数为 29860，
分别可用 `HPOC_MASTER_PORT`、`HPOC_TCP_PORT` 覆盖。硬编码 GPU/NIC 及 CPU 核亲和性对应实测 Eos 拓扑，
换机器前需要核对。不要在同一 GPU/端口上同时运行多个步骤。

审计另一套完整运行可使用 `python3 analyze.py --input runs/new-complete-campaign --output runs/new-complete-campaign/RESULTS.md`；
绘图相应使用 `python3 plot.py --input runs/new-complete-campaign --output-dir runs/new-complete-campaign/figures`。
小规模 smoke 不满足默认分析器的完整 240 点要求。原始 JSONL 保留每轮耗时样本，元数据记录网络和运行配置；
请保留这些文件，而不仅保存最终 Markdown。
