"""Audit the complete real transport campaign and generate Chinese tables.

Reads only transport.jsonl (never smoke data). Values are medians/ranges of the
three per-run means, not pooled request percentiles. No synthetic input is
created by this script; temporary fixtures belong outside the study directory.
"""
import argparse
import collections
import csv
import datetime
import json
import math
import os
from pathlib import Path
import re
import statistics


HERE = Path(__file__).resolve().parent
BENCHMARK_VERSION = "autotune-intraop1-v1"
CASES = tuple((b, length) for b in (1, 8) for length in (512, 4096, 16384, 32768))
MODES = ("tcp1", "tcp4", "rdma_host", "rdma_gpu")
POLICIES = ("whole", "layer")
REFERENCES = ("local_gpu", "recompute")
NAMES = {"tcp1": "普通 TCP，1 流", "tcp4": "普通 TCP，4 流",
         "rdma_host": "RDMA → 本地 CPU → GPU", "rdma_gpu": "RDMA → GPU",
         "local_gpu": "KV 已在显存", "recompute": "完全重算"}
POLICY_NAMES = {"whole": "整份 KV 到 GPU 后计算", "layer": "逐层传输与计算流水"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value, where):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0, f"{where}: expected finite positive value")


def audit(path):
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    expected = {(b, length, mode, policy, repeat)
                for b, length in CASES for mode in MODES for policy in POLICIES
                for repeat in range(3)}
    expected |= {(b, length, mode, "reference", repeat)
                 for b, length in CASES for mode in REFERENCES for repeat in range(3)}
    groups = collections.defaultdict(list)
    case_allocations = collections.defaultdict(set)
    seen = set()
    for record in records:
        require(record.get("experiment") == "transport", "Unexpected experiment identifier")
        require(record.get("benchmark_version") == BENCHMARK_VERSION,
                f"Unexpected or missing benchmark version: {record.get('benchmark_version')!r}")
        key = tuple(record[k] for k in ("B", "L", "mode", "policy", "repeat"))
        require(key in expected, f"Unexpected configuration: {key}")
        require(key not in seen, f"Duplicate configuration: {key}")
        seen.add(key)
        b, length, mode, policy, _repeat = key
        job, nodes = record.get("job"), record.get("nodes")
        require(isinstance(job, str) and job not in ("", "unknown"), f"{key}: missing allocation job ID")
        require(isinstance(nodes, list) and len(nodes) == 2
                and all(isinstance(node, str) and node for node in nodes),
                f"{key}: missing inference/store node provenance")
        case_allocations[_repeat, b, length].add((job, tuple(nodes)))
        positive(record["mean_ms"], f"{key}: mean_ms")
        positive(record["median_ms"], f"{key}: median_ms")
        samples = record["samples_ms"]
        require(isinstance(record["iterations"], int) and record["iterations"] >= 3,
                f"{key}: invalid iteration count")
        require(len(samples) == record["iterations"], f"{key}: sample count mismatch")
        for sample in samples:
            positive(sample, f"{key}: sample")
        require(math.isclose(statistics.mean(samples), record["mean_ms"], rel_tol=1e-8, abs_tol=1e-7),
                f"{key}: declared mean differs from request samples")
        require(math.isclose(statistics.median(samples), record["median_ms"], rel_tol=1e-8, abs_tol=1e-7),
                f"{key}: declared median differs from request samples")
        if mode in MODES:
            require(record["bytes"] == b * length * 32768, f"{key}: wrong KV byte count")
            require(record.get("model_output_equal") is True and record.get("bad_words") == 0,
                    f"{key}: correctness check failed or missing")
            positive(record["transfer_mean_ms"], f"{key}: transfer_mean_ms")
            positive(record["cpu_ms"], f"{key}: cpu_ms")
            tx = record["transfer_samples_ms"]
            require(len(tx) >= 3, f"{key}: missing transfer samples")
            for sample in tx:
                positive(sample, f"{key}: transfer sample")
            require(math.isclose(statistics.mean(tx), record["transfer_mean_ms"], rel_tol=1e-8, abs_tol=1e-7),
                    f"{key}: declared transfer mean differs from samples")
            positive(record["effective_gbps"], f"{key}: effective_gbps")
            require(math.isclose(record["effective_gbps"], record["bytes"] / record["transfer_mean_ms"] / 1e6,
                                 rel_tol=1e-8), f"{key}: inconsistent effective GB/s")
            if mode.startswith("tcp"):
                sockets = record.get("tcp_socket_metadata", {})
                require(sockets.get("buffer_bytes_requested") == 0,
                        f"{key}: final TCP campaign must retain system socket-buffer defaults")
                count = int(mode[3:])
                require(sockets.get("streams") == count and len(sockets.get("connections", [])) == count,
                        f"{key}: missing live TCP socket metadata")
        else:
            require(record["bytes"] == 0, f"{key}: reference should report no fetched bytes")
        groups[b, length, mode, policy].append(record)
    missing = expected - seen
    require(not missing, f"Incomplete campaign: {len(missing)} configurations missing; first: {sorted(missing)[:4]}")
    require(len(records) == 240, f"Expected 240 records, got {len(records)}")
    require(all(len(group) == 3 for group in groups.values()), "Every aggregate requires three repeats")
    require(len(case_allocations) == 24 and all(len(value) == 1 for value in case_allocations.values()),
            "All ten records in each (repeat, B, L) case must use the same job and node pair")
    return records, groups


def metrics(group, key):
    values = [record[key] for record in group]
    return statistics.median(values), min(values), max(values)


def number(groups, b, length, mode, policy, key):
    return metrics(groups[b, length, mode, policy], key)[0]


def fmt(value):
    return f"{value:.3f}"


def table(lines, groups, title, key, policy):
    lines.extend(["", f"**{title}：{POLICY_NAMES[policy]}**", "",
                  "| 用户数 B | 历史长度 L | TCP 1 流 | TCP 4 流 | RDMA → CPU → GPU | RDMA → GPU |",
                  "|---:|---:|---:|---:|---:|---:|"])
    for b, length in CASES:
        values = [fmt(number(groups, b, length, mode, policy, key)) for mode in MODES]
        lines.append(f"| {b} | {length} | " + " | ".join(values) + " |")


def network_audit(metadata):
    nodes = metadata.get("nodes", [])
    require(len(nodes) == 2, "Metadata must describe both nodes")
    evidence = []
    for rank, node in enumerate(nodes):
        devices = node.get("nic_netdevices", [])
        route = node.get("route_to_peer", "")
        match = re.search(r"\bdev\s+(\S+)", route)
        route_device = match.group(1) if match else None
        selected = node.get("address_selection") == "mlx5_0_ip"
        same_nic = selected and route_device in devices
        interface = next((i for i in node.get("interfaces", [])
                          if i.get("ifname") == route_device), {})
        link_type = interface.get("link_type", "unknown")
        kind = interface.get("linkinfo", {}).get("info_kind", "")
        ipoib = link_type == "infiniband" or kind == "ipoib"
        evidence.append(dict(rank=rank, node=node.get("host", "unknown"),
                             ip=node.get("tcp_ip", "unknown"),
                             selection=node.get("address_selection", "unknown"),
                             route=route, route_device=route_device, nic_devices=devices,
                             link_type=link_type, mtu=interface.get("mtu", "unknown"),
                             same_nic=bool(same_nic), ipoib=ipoib,
                             tcp_sysctls=node.get("tcp_sysctls", {})))
    return evidence, all(x["same_nic"] and x["ipoib"] for x in evidence)


def socket_table(lines, clients, label):
    lines.extend(["", f"**{label}：推理端实时 socket 快照**", "",
                  "| 配置 | 流 | 请求缓冲字节 | 本地端点 | 远端端点 | 发送缓冲字节 | 接收缓冲字节 | TCP_NODELAY |",
                  "|---|---:|---:|---|---|---:|---:|---|"])
    for name, client in sorted(clients.items()):
        require(client.get("buffer_bytes_requested") == 0,
                f"{label}: expected untouched system socket-buffer defaults")
        for connection in client.get("connections", []):
            lines.append(f"| TCP {name} 流 | {connection['stream']} | {client['buffer_bytes_requested']} | "
                         f"{connection['local']} | {connection['peer']} | "
                         f"{connection['send_buffer_bytes']} | {connection['receive_buffer_bytes']} | "
                         f"{connection['tcp_nodelay']} |")


def render(records, groups, metadata, source, destination):
    allocations = [*metadata.get("previous_runs", []), metadata]
    inventories = []
    known_allocations = set()
    gpu_models = set()
    all_routes = []
    for index, allocation in enumerate(allocations):
        require(allocation.get("benchmark_version") == BENCHMARK_VERSION,
                f"Allocation metadata has wrong benchmark version: {allocation.get('job')}")
        require(type(allocation.get("intraop_threads")) is int and allocation["intraop_threads"] == 1,
                f"Allocation metadata must confirm Torch intraop_threads=1: {allocation.get('job')}")
        routes, verified_ipoib = network_audit(allocation)
        job = str(allocation.get("job", "unknown"))
        require(job not in ("", "unknown"), "Allocation metadata is missing its job ID")
        nodes = tuple(node["node"] for node in routes)
        known_allocations.add((job, nodes))
        for node in allocation["nodes"]:
            gpu = node.get("gpu", "")
            require(gpu, f"Job {job}: missing GPU model metadata")
            gpu_models.update(line.rsplit(",", 1)[0].strip() for line in gpu.splitlines() if line.strip())
        for route in routes:
            route["job"] = job
        all_routes.extend(routes)
        inventories.append((allocation, routes, verified_ipoib))
    require(len(gpu_models) == 1, f"Cannot aggregate different GPU models: {sorted(gpu_models)}")
    for row in records:
        require((row["job"], tuple(row["nodes"])) in known_allocations,
                f"Result provenance has no matching allocation metadata: {row['job']}, {row['nodes']}")
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    lines = ["# 普通网络、主机暂存 RDMA 与显存直达 RDMA：实机结果", "",
             f"生成时间：{now}；数据源：`{source.name}`；最后分配作业：`{metadata.get('job', 'unknown')}`。", "",
             "本表完整覆盖 8 个形状、3 轮独立重复，共 192 个传输测量点及 48 个计算参考点。",
             "**所有主表数字均为每轮均值的三轮中位数；不是合并请求后的 P99，也不是三轮所有请求的总体均值。**",
             "M 模型：8 层、宽度 1024、BF16、256 候选。每个历史 token 的全层 K/V 为 32768 字节。", "",
             f"**基准版本固定为 `{BENCHMARK_VERSION}`。** 所有结果记录及对应作业的元数据必须具有同一版本，"
             "且元数据必须确认 Torch intra-op 线程数为 1，否则分析器拒绝生成报告。",
             "主程序在 bootstrap 和首次张量操作前，两端统一执行 torch.set_num_threads(1)。"
             "启动脚本的 OMP_NUM_THREADS 环境值仍为 16，但这里以运行时 torch.get_num_threads() = 1 "
             "作为 Torch 运算线程数依据，避免主线程绑定单核时再启动 16 个 Torch 运算线程。"
             "此设置不限制独立 TCP 收发线程，也不表示整个进程只存在一个线程。",
             "此前显式裁剪 socket 缓冲、或未固定 Torch 运算线程数的传输数据只用于校准和诊断，"
             "已归档，不参与本报告任何统计；不能将版本切换前后的数值差异直接当成 RDMA 优化收益。", "",
             "## 分配续跑与节点来源", "",
             "程序支持在多个分配上续跑；"
             f"本次正式记录使用 {len({tuple(row['nodes']) for row in records})} 对节点、{len({row['job'] for row in records})} 个作业。每个 (重复轮次、B、L) 的 10 条完整记录"
             "（8 个传输变体及 2 个计算参考）必须来自同一个作业、同一对节点。中断的不完整形状组先备份后整组重跑，"
             "不会将同一组各路径拼接到不同节点。若三轮使用不同的同型号节点，变化范围也会包含分配/节点差异，"
             "不能只解释为同一台机器上的计时噪声。", "",
             "| 作业 | 推理节点 | 远端 KV 节点 | 采用的完整形状组数 | GPU 型号 | Torch intra-op | 结束快照状态 |",
             "|---|---|---|---:|---|---:|---|"]
    for allocation, routes, _verified in inventories:
        job = str(allocation["job"])
        cases = {(row["repeat"], row["B"], row["L"]) for row in records if row["job"] == job}
        status = "已采集结束快照" if allocation.get("connections_after") and allocation.get("tcp_final") else "中断，部分结束快照未采集"
        lines.append(f"| {job} | {routes[0]['node']} | {routes[1]['node']} | {len(cases)} | "
                     f"{', '.join(sorted(gpu_models))} | {allocation['intraop_threads']} | {status} |")
    lines.extend(["", "逐形状三轮分配（记录中的 repeat 从 0 开始）：", "",
                  "| B | L | 第 0 轮：作业 / 节点 | 第 1 轮：作业 / 节点 | 第 2 轮：作业 / 节点 |",
                  "|---:|---:|---|---|---|"])
    for b, length in CASES:
        provenance = []
        for repeat in range(3):
            row = next(row for row in records if (row["B"], row["L"], row["repeat"]) == (b, length, repeat))
            provenance.append(f"{row['job']} / {' → '.join(row['nodes'])}")
        lines.append(f"| {b} | {length} | " + " | ".join(provenance) + " |")
    lines.extend(["", "## 网络路径核对", ""])
    if all(item[2] for item in inventories):
        lines.append("所有分配的两端记录均显示 TCP 选择 mlx5_0 对应的 IPoIB 地址，且到对端的路由使用该网卡对应接口。"
                     "因此各分配内 TCP 与 RDMA 使用同一 InfiniBand fabric。TCP 仍经过 IPoIB/TCP 软件栈，"
                     "各模式的线程与等待方式也不同，数值不能解释成协议处理单一因素的消融。")
    else:
        lines.append("**至少一个分配不能确认 TCP 与 RDMA 走同一 IPoIB/网卡路径。此处普通 TCP 测试不是 RDMA 协议本身的纯对照。** "
                     "若 TCP 走管理以太网，其网络容量也与 400 Gb/s RDMA 链路不同；结果只能表示已记录的系统路径。")
    lines.extend(["", "| 作业 | 节点角色 | 主机 | TCP 地址 | 地址选择 | 路由接口 | mlx5_0 对应接口 | 接口类型 | MTU | 同网卡 / IPoIB |",
                  "|---|---|---|---|---|---|---|---|---:|---|"])
    for item in all_routes:
        role = "推理端" if item["rank"] == 0 else "远端 KV 存储"
        lines.append(f"| {item['job']} | {role} | {item['node']} | {item['ip']} | {item['selection']} | "
                     f"{item['route_device']} | {', '.join(item['nic_devices'])} | {item['link_type']} | {item['mtu']} | "
                     f"{item['same_nic']} / {item['ipoib']} |")
    for item in all_routes:
        lines.extend(["", f"作业 {item['job']} 节点 {item['rank']} 的实际路由：", "", "```text", item["route"], "```"])
    lines.extend(["", "**采用的 TCP 测量均不显式设置 SO_SNDBUF/SO_RCVBUF：buffer_bytes_requested = 0。** "
                  "这表示保留 Linux 的系统默认及自动调节机制，并不表示实际缓冲大小为零。"
                  "本表不混入早期显式请求缓冲大小后被系统裁剪的测量。",
                  "自动调节可能让实际缓冲随连接运行而增大，以下按分配分别列出初始值与已采集的结束值；"
                  "所有数值由 getsockopt 实时读取。这里只记录现有配置，没有修改全局 sysctl。", "",
                  "| 作业 | 节点 | tcp_rmem | tcp_wmem | tcp_moderate_rcvbuf | tcp_window_scaling | 拥塞控制 |",
                  "|---|---|---|---|---|---|---|"])
    for item in all_routes:
        config = item["tcp_sysctls"]
        lines.append(f"| {item['job']} | {item['node']} | {config.get('tcp_rmem', 'unknown')} | "
                     f"{config.get('tcp_wmem', 'unknown')} | {config.get('tcp_moderate_rcvbuf', 'unknown')} | "
                     f"{config.get('tcp_window_scaling', 'unknown')} | {config.get('tcp_congestion_control', 'unknown')} |")
    for index, (allocation, routes, _verified) in enumerate(inventories):
        is_final = index == len(inventories) - 1
        job = str(allocation["job"])
        initial = allocation.get("connections", {})
        require(set(initial) == {"1", "4"}, f"Job {job}: initial client socket metadata is incomplete")
        socket_table(lines, initial, f"作业 {job} 建立连接后")
        after = allocation.get("connections_after", {})
        if after:
            require(set(after) == {"1", "4"}, f"Job {job}: final client socket metadata is incomplete")
            socket_table(lines, after, f"作业 {job} 测量结束后")
        else:
            require(not is_final, "Final allocation is missing connections_after metadata")
            lines.extend(["", f"作业 {job} 因中断未采集 connections_after；未生成或推断缺失的结束缓冲快照。"])
        final = allocation.get("tcp_final", [])
        if not final:
            require(not is_final, "Final allocation is missing tcp_final metadata")
            lines.extend(["", f"作业 {job} 因中断未采集两端 tcp_final；该分配仍保留每个完整 TCP 测量点的实时快照。"])
            continue
        require(len(final) == 2, f"Job {job}: final TCP metadata must describe both nodes")
        lines.extend(["", f"**作业 {job} 两端最终 socket 汇总（tcp_final）**", "",
                      "推理端提供客户端连接，远端 KV 节点提供发送服务；未建立服务端的节点没有 servers 项目。", "",
                      "| 节点 | 角色 | 流数 | 请求缓冲字节 | 连接数 | 实际发送缓冲字节 | 实际接收缓冲字节 |",
                      "|---|---|---:|---:|---:|---|---|"])
        final_roles = set()
        for rank, node in enumerate(final):
            endpoints = [("client", value) for value in node.get("clients", {}).values()]
            endpoints += [("server", value) for value in node.get("servers", [])]
            for role, endpoint in endpoints:
                require(endpoint.get("buffer_bytes_requested") == 0,
                        f"Job {job}, node {rank} {role}: explicit socket buffers found in final campaign")
                connections = endpoint.get("connections", [])
                require(len(connections) == endpoint.get("streams"), "Incomplete final socket inventory")
                final_roles.add((rank, role, endpoint["streams"]))
                send = ", ".join(str(value["send_buffer_bytes"]) for value in connections)
                receive = ", ".join(str(value["receive_buffer_bytes"]) for value in connections)
                lines.append(f"| {routes[rank]['node']} | {role} | {endpoint['streams']} | 0 | "
                             f"{len(connections)} | {send} | {receive} |")
        require({(0, "client", 1), (0, "client", 4), (1, "server", 1), (1, "server", 4)} <= final_roles,
                f"Job {job}: missing one/four-stream sender or receiver final metadata")
    lines.extend(["", "**每个 TCP 测量点结束时的实时缓冲范围**", "",
                  "原始 JSONL 的 tcp_socket_metadata 保留逐点快照；下面汇总所有分配、所有点及连接的最小～最大字节数。", "",
                  "| 路径 | 测量点数 | 请求缓冲字节 | 每连接发送缓冲范围 | 每连接接收缓冲范围 |",
                  "|---|---:|---:|---|---|"])
    for mode in ("tcp1", "tcp4"):
        points = [row for row in records if row["mode"] == mode]
        connections = [connection for row in points for connection in row["tcp_socket_metadata"]["connections"]]
        send = [connection["send_buffer_bytes"] for connection in connections]
        receive = [connection["receive_buffer_bytes"] for connection in connections]
        lines.append(f"| {NAMES[mode]} | {len(points)} | 0 | {min(send)}～{max(send)} | {min(receive)}～{max(receive)} |")
    mtu_summary = "；".join(f"作业 {item['job']} {item['node']} 的 {item['route_device']} = {item['mtu']}" for item in all_routes)
    lines.extend(["", f"所有分配路由接口记录的实际 MTU：{mtu_summary}。",
                  "**TCP 范围说明：** 这些结果属于各分配当前 IPoIB 接口、上述 MTU、TCP 系统配置和 "
                  "Python 持久 socket 实现。MTU、并发连接数、CPU/软中断分布和具体实现均会影响性能。"
                  "**这不是所有 TCP 实现或调优后 IPoIB 的性能上限。**"])
    lines.extend(["", "## 实现与计时边界", "",
                  "- TCP 使用预建持久连接，计划只配置一次；每次请求每条流发送一个字节触发。"
                  "服务端直接发送源内存视图，客户端 recv_into 预分配的锁页主机缓冲区，不序列化 KV 对象。",
                  "- 最终数据保留 Linux 自动调节，不显式锁定 socket 发送/接收缓冲，"
                  "也未修改全局 sysctl；每个 TCP 结果记录其测量结束时的实际缓冲大小。",
                  "- TCP 1/4 流分别使用 1/4 个收发线程；RDMA 使用 4 个队列对和一个传输工作线程。"
                  "线程数量不同，不能宣称严格相同 CPU 资源预算。",
                  "- RDMA 主机暂存与 TCP 使用相同锁页接收区和相同逐层 CPU → GPU 拷贝；"
                  "显存直达 RDMA 使用同一目标 GPU 缓冲区。三者传输相同远端地址对应的全部历史字节。",
                  "- 整份预取策略等待最后一层到主机/显存，完成全部 CPU → GPU 拷贝后再计算。"
                  "逐层策略等待该层网络完成、执行该层拷贝，再允许模型使用这一层，同时后续层可继续传输。",
                  "- 端到端计时从请求提交前开始，到 GPU 完成事件及本次网络工作结束为止；包含触发、"
                  "线程唤醒、提交、完成等待、必要拷贝和相同模型计算。连接、注册、内存分配、编译、计划配置、"
                  "计算图捕获和正确性检查不计入计时。",
                  "- 取数计时执行相同网络路径、等待和必要 CPU → GPU 拷贝，但不执行模型前向。"
                  "有效 GB/s 按原始 KV 字节 / 取数时间计算，GB 为十进制；它不是网卡硬件计数器。",
                  "- 每点按一次预热耗时选择 3～12 个样本，以避免慢路径运行过久；具体样本数量见末表。"
                  "CPU 时间为推理端进程 time.process_time 的差值，可大于墙钟时间，"
                  "不包含远端进程和整机全部内核/软中断 CPU 成本。"])
    lines.extend(["", "## 端到端请求延迟（ms）"])
    for policy in POLICIES:
        table(lines, groups, "端到端", "mean_ms", policy)
    lines.extend(["", "## 取数延迟：包含必要 CPU → GPU 拷贝（ms）"])
    for policy in POLICIES:
        table(lines, groups, "取数", "transfer_mean_ms", policy)
    lines.extend(["", "## 取数有效带宽（GB/s）"])
    for policy in POLICIES:
        table(lines, groups, "有效带宽", "effective_gbps", policy)
    lines.extend(["", "## 每请求推理进程 CPU 时间（ms）"])
    for policy in POLICIES:
        table(lines, groups, "进程 CPU 时间", "cpu_ms", policy)
    lines.extend(["", "## 本地显存命中与重算参考（ms）", "",
                  "本地命中表示 KV 已在 GPU，不包含网络或 CPU → GPU 拷贝。重算使用随机历史 token，"
                  "与人工填充缓存的输入/输出并不对应，只作为相同模型形状的计算耗时参考；"
                  "不能把两者差值解释成纯网络协议收益。", "",
                  "| 用户数 B | 历史长度 L | KV 已在显存 | 完全重算 |",
                  "|---:|---:|---:|---:|"])
    for b, length in CASES:
        values = [fmt(number(groups, b, length, mode, "reference", "mean_ms")) for mode in REFERENCES]
        lines.append(f"| {b} | {length} | " + " | ".join(values) + " |")
    lines.extend(["", "## 三轮变化范围", "",
                  "以下为三轮均值的中位数和最小～最大；范围不是置信区间，且包含续跑分配/节点差异。样本数为每轮计时请求数。", "",
                  "| B | L | 策略 | 路径 | 端到端中位数 [范围] ms | 取数中位数 [范围] ms | 每轮样本数 |",
                  "|---:|---:|---|---|---|---|---|"])
    for b, length in CASES:
        for policy in POLICIES:
            for mode in MODES:
                group = sorted(groups[b, length, mode, policy], key=lambda row: row["repeat"])
                total = metrics(group, "mean_ms")
                transfer = metrics(group, "transfer_mean_ms")
                span = lambda values: f"{values[0]:.3f} [{values[1]:.3f}～{values[2]:.3f}]"
                lines.append(f"| {b} | {length} | {POLICY_NAMES[policy]} | {NAMES[mode]} | "
                             f"{span(total)} | {span(transfer)} | "
                             f"{', '.join(str(row['iterations']) for row in group)} |")
    fetched = [row for row in records if row["mode"] in MODES]
    lines.extend(["", "## 输入审计、正确性与适用范围", "",
                  f"- 已检查 {len(records)} 条记录完整且不重复，并核对每个 (repeat, B, L) 下 10 条记录的作业/节点完全一致；{len(fetched)} 个传输点全部声明历史 KV 检查零错误、"
                  "模型输出与本地填充参考完全一致。每个形状所有路径均传输 B × L × 32768 字节。",
                  "- 已从每请求原始样本重新计算均值/中位数，并核对每个传输点的取数均值与有效带宽。",
                  "- 每个测量点先清零目标历史区和主机暂存区，进行独立完整历史 KV / 模型输出检查；"
                  "计时后再次检查完整 KV 和输出，取数计时后再次检查完整 KV。"
                  "并非每次计时样本都逐字节校验，检查开销不计入测量。",
                  "- 这是单请求短时间人工基准，远端为固定种子主机内存 KV，始终命中；不包含生产 KV 查找、"
                  "缓存失效/更新、并发排队或推荐质量指标。未进行显著性检验，不能据此承诺生产 P99。",
                  "- 新报告的显存直达 RDMA 使用统一逐层/整份等待进行可控对照；"
                  "不是把之前最优逐块等待实现直接混入协议对比。不同日期/节点的旧结果也不能当作同轮比较。"])
    previous = Path(os.path.relpath(HERE.parent / "rdma_extensions/MEASUREMENTS.md", destination.parent)).as_posix()
    previous_baseline = Path(os.path.relpath(HERE.parents[1] / "docs/rdma-initial-reproduction.zh.md", destination.parent)).as_posix()
    lines.extend(["", "## 之前的全部实验", "",
                  f"- [双网卡、邻卡中转与混合请求调度：完整结果]({previous})。",
                  f"- [最初单网卡优化与重算基线复现]({previous_baseline})。",
                  "- 本次原始聚合数据与逐请求耗时样本在输入目录的 transport.jsonl，每条均保留作业/节点来源；"
                  "各次分配的网络地址、路由、拓扑、已采集的 socket 缓冲及运行命令在 transport.metadata.json "
                  "的 previous_runs 与顶层字段中；中断时缺失的结束快照会如实标明。"])
    return "\n".join(lines) + "\n"


def write_csv(groups, path):
    columns = ["benchmark_version", "B", "L", "mode", "policy", "runs", "jobs", "node_pairs", "latency_ms_median", "latency_ms_min", "latency_ms_max",
               "transfer_ms_median", "transfer_ms_min", "transfer_ms_max", "cpu_ms_median", "cpu_ms_min",
               "cpu_ms_max", "effective_GBps_median", "effective_GBps_min", "effective_GBps_max"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for key, group in sorted(groups.items()):
            row = dict(zip(("B", "L", "mode", "policy"), key), runs=len(group))
            row["benchmark_version"] = BENCHMARK_VERSION
            row["jobs"] = ";".join(sorted({record["job"] for record in group}))
            row["node_pairs"] = ";".join(sorted({" -> ".join(record["nodes"]) for record in group}))
            for field, prefix in (("mean_ms", "latency_ms"), ("transfer_mean_ms", "transfer_ms"),
                                  ("cpu_ms", "cpu_ms"), ("effective_gbps", "effective_GBps")):
                if field in group[0]:
                    for suffix, value in zip(("median", "min", "max"), metrics(group, field)):
                        row[prefix + "_" + suffix] = value
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "run1", help="Complete campaign directory")
    parser.add_argument("--output", type=Path, default=HERE / "RESULTS.md", help="Chinese Markdown output")
    args = parser.parse_args()
    source = args.input / "transport.jsonl"
    metadata_path = args.input / "transport.metadata.json"
    records, groups = audit(source)
    metadata = json.loads(metadata_path.read_text())
    text = render(records, groups, metadata, source, args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text)
    csv_path = args.output.parent / "transport_summary.csv"
    write_csv(groups, csv_path)
    print(f"AUDITED {len(records)} records / {len(groups)} repeated groups")
    print(f"WROTE {args.output}")
    print(f"WROTE {csv_path}")


if __name__ == "__main__":
    main()
