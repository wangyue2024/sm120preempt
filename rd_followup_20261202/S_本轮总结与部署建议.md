# 本轮研发总结与部署建议（2026-12-02 – 12-03，最终版，12-03 10:20 CST 更新）

> 依据：`00_阶段规划与状态.md`、`KNOWLEDGE.md`（K-01…K-112）、阶段报告 A / B / C / D / F / A3、`evidence/`。RTX 5080（共享，经守护运行器：每项前要求 GPU 空闲、运行中出现他人作业即停止）与本地 RTX 5060（带桌面，用户授权）上的实验都只涉及本人测试进程。

## 1. 一页结论

| 原有约束（11-29） | 本轮结果 | 依据 |
|---|---|---|
| DEF-27：跨进程时挂起偶发 Xid 109（约 3×10⁻⁴ / 次） | **挂起路径的 Xid 109 已消除**：CE 控制写入、精确等待任一即可；5080 上新默认约 53.6 万次脉冲 0 失败（单侧 95% 上界约 5.6×10⁻⁶），5060 上 8.1 万次 0 失败 | K-29、K-44、K-85 |
| 陷入期间另一个忙 context 时的**静默损坏**（本轮新发现） | 根因：脉冲紧跟在本 context 被切回之后发出，损坏 cutlass_80 WMMA GEMM 的现场；修复：**心跳门控**（保持内核写心跳，连续驻留 ≥ 50 µs 后在心跳新鲜时发脉冲）。关门控 0 / 1,512 批、`fence` + 外来进程 vLLM 0 / 220 批、微基准两卡全部 0 错 | K-69、K-77、K-78、K-81、K-82 |
| DEF-40：卡上有非 XSched 进程 → Level-3 退回 Level-1 | **驻留栅栏 + 心跳门控**使脉冲只落在本 context：同卡外来计算进程 0 受害；外来进程存在时可继续 Level-3（`XSCHED_SM120_FOREIGN_CTX=fence`） | K-32、K-36、K-81 |
| 桌面 GPU 不发脉冲（OBS-14） | 5060 桌面：空闲时约 4.3 万次脉冲 0 Xid；**持续 GL 负载**下，未加心跳门控时约 1 / 3.9 万次脉冲打到图形进程（Xid 31），加心跳门控后累计约 37 分钟、约 40 万次脉冲 0 Xid（达到规划验收标准） | K-72、K-80、K-82、K-87 |
| DEF-41：两个 Level-3 进程须轮换或 MPS | 无轮换并发：合成内核 18 / 18 次 0 Xid，WMMA 微基准 4 进程 0 错；**两个 vLLM Level-3 进程：`allow` 0 / 1,787 批、默认对等规则 1 / 3,003 批（孤立单提示翻转），0 Xid** | K-33、K-81、K-101、K-104 |
| DEF-34（寄存器文件满时不陷入） | **当前构建下两卡均不复现**，台账与评估文档已加注更正 | K-57、K-83 |
| 对端忙时挂起 P50 约 1.6 ms、恢复 2 ms、复位 4 ms | 控制写入走拷贝引擎，写入同步约 5 µs；每个挂起 / 恢复周期主机侧等待 8.3 → 1.2 ms | K-23、K-43 |
| 无对端挂起 P50 约 250 µs | 约 164–172 µs；心跳门控在无其他忙 context 时零开销 | K-41、K-78 |
| Level-3 显存使 vLLM KV 容量下降（本轮发现） | **延迟提交 arena**（默认开）：vLLM 可用 KV 显存恢复到不用 Level-3 时的水平（7B：0.86 → 1.48 GiB），quick 回归 133 / 133 | K-92、K-94、K-96 |
| 同进程多队列逐个发脉冲 | **批量抢占（12-03 起默认开）**：4 队列组挂起 P50 378 → 216 µs、脉冲约 1/3.5；v39 group / sched p99 0.17 / 0.19 ms | K-45、K-105 |
| 三项待定决定（批量、外来进程默认、同步检查） | **按数据定为默认**：批量开；外来计算进程默认 `fence`；`fence` 下用轮询缓存。v39 quick 139 / 140，唯一失败暴露“同一 MPS 服务器的原生客户端”例外，已修复（K-107），v40 复验通过 | K-105、K-107 |
| 脉冲到底落在哪里（A3） | **非注入 FECS 读取器 + BAR0 PTIMER 时间戳**：两卡默认配置下脉冲 100% 落在自己上下文驻留期间、0 次落在别的上下文上，距别的上下文离开 GR 最少约 36–40 µs | K-108 |
| 多租户时的抢占机制（A3 新发现） | 有外来上下文分时时，挂起主要靠 Entry Guardian 排空：只有挂起开始时本上下文驻留才有 Mode 5 驱逐（5080：单租户 79% 的轮次有驱逐，有受害者时约 15%，与门控及其时长无关，K-112）；同步挂起长尾是 OBS-23 饥饿保护 | K-109 |
| 回归 | **12-03 最终默认（批量开、`fence` 默认、MPS 例外、MPS 下关保持核、按时间计时的保持核）quick 141 / 141**（v42）；此前：最终默认配置（含心跳门控、延迟 arena）quick 133 / 133（K-100）；此前：quick 133 / 133（新默认）、SYN + S7 82 / 82（批量开）、SYN 24 / 24（K-77 修复）、**心跳门控构建 quick 133 / 133 + 9 项专项（共 142 / 142）** | K-39、K-51、K-78、K-86 |
| vLLM 双进程端到端 | 3B / 7B-AWQ 逐位正确，HP 首 token 约 3.0 ms（Level-1 6.9–8.0 ms），LP 约 90–93% 吞吐；**MPS 下 Level-3 同样正确、TTFT 3.2 ms**（不加调度的 MPS HP E2E P50 约 210 ms） | K-47、K-65、K-88 |
| 论文对照基线（E3） | 跨进程时 Mode 5 + 门控（E2E 30.0–30.8 ms、TTFT 3.0–3.4 ms）与论文 TSG 时间片置 0（32.4–32.8 / 3.1–3.5 ms）接近，远好于 Level-1（40 / 8 ms）与原生（67 / 6 ms）；Mode 5 的独有价值在同一 context 内的抢占 | K-93 |

## 2. 最重要的新认识

1. **DEF-27 由“发脉冲的时刻”决定**，与处理程序内容、计算抢占模式无关（K-17、K-20）。旧路径的 Xid 109 来自“cmd 写入等驻留落地 + 约 200 µs 延迟”的时序组合（K-29）。
2. **小线性主机→设备拷贝只在本 context 驻留 GR 时执行**（K-18）：既解释了旧路径的毫秒级延迟，也可当作“驻留栅栏”（K-32）。但栅栏的耗时不能可靠地区分“刚被切回”与“GR 前端忙”（K-82a）。
3. **另一个忙 context 存在时的静默损坏**（K-77）只在真实内核形状（vLLM 解码 GEMM，cutlass_80 WMMA）上出现，`alu` / `smem` / 大方阵 GEMM 等合成内核约 60 万次脉冲都测不出来。验证必须用真实形状（`test_foreign_ctx_p35.py --agg-linear --agg-shapes ...`）。
4. **心跳门控**（K-82b）同时满足两个互相牵制的要求：LP 自身正确（不在切回瞬间陷入）与他人安全（在确认驻留后的微秒内发脉冲）。**A3 在硬件时间线上证实了这一点**（K-108）：两卡上脉冲全部落在自己的上下文上，离别的上下文离开至少约 36–40 µs；关门控时 5080 上 K-77 复现（3 个错误 GEMM），门控开时为 0。
5. **评测方法**：Level-3 在 vLLM 进程中曾多占约 0.64 GiB 显存，使自动 KV 容量变小、批次组成改变，近似平局的提示会确定性地换输出（K-63、K-64）；延迟提交 arena（K-96）后自动 KV 下也与原生一致，但端到端逐位比较仍建议固定 KV 容量。
6. **多租户时 Level-3 主要是“排空式”抢占**（K-109、K-112）：挂起请求多半在本上下文被切出时到达，此时 cmd 武装后切回的上下文里几乎没有可驱逐的在途 CTA，挂起靠 Guardian 排空 + 等自己的时间片（5060 上约 2.1 ms）；加长门控（至 250 µs）不能改变这一点，只增加时延。细粒度驱逐的优势主要在单租户与同进程内抢占；评估多租户时延时不能套用单租户的驱逐时延。
7. **MPS 的故障域是整个服务器**：同一服务器里的原生客户端与我们共享硬件上下文，驻留栅栏保护不了它（K-107）；Level-3 客户端被异常杀死时曾连带其他客户端，原因是保持核（轮询本进程的主机映射内存，进程死后仍在共享上下文里自旋），MPS 客户端默认关保持核后已消除（K-110）。

## 3. 本轮代码改动

| 改动 | 文件 | 默认 |
|---|---|---|
| 精确等待（`WaitAtLeastUs`） | `sm120_trap_engine.cpp` | 开 |
| 拷贝引擎控制写入（`CtrlWriteAsync`，2 行 2D 拷贝 + 32 KB 暂存尾） | `sm120_trap_engine.{h,cpp}` | 开 |
| 驻留栅栏（`ResidencyFence`） | 同上 | 开 |
| 保持内核（`BeginPulseHold` / `EndPulseHold`，PTX `sm120_hold`，现带心跳） | 同上 | 开 |
| **心跳门控**（`WaitResidentStreak`；`XSCHED_SM120_HEARTBEAT_GATE`、`_HEARTBEAT_TIMEOUT_US`；`XSm120HeartbeatStats`）；超时回退为“延迟 50 µs（`XSCHED_SM120_FENCE_SETTLE_US` / `_MIN_US`）+ 一次栅栏复查（`XSCHED_SM120_FENCE_RECHECK`）” | 同上 | 开 |
| 阶段计时（`XSm120StageStats`）、显存统计（`XSm120MemStats`） | 同上 | 常开 |
| **延迟提交的 arena**（VMM 预留地址，挂起武装时提交物理内存；`XSCHED_SM120_ARENA_LAZY`、`_ARENA_RESERVE_GB`） | 同上 | **开** |
| 计算抢占模式读写（`sm120_ctxsw_mode.{h,cpp}`，`XSCHED_SM120_LV3_CTXSW_MODE`） | 新文件 + `cuda_queue.cpp` | 不改 |
| `XSCHED_SM120_FOREIGN_CTX=fence`；同一 MPS 服务器的非 XSched 客户端始终算外来、MPS 客户端保持同步检查（K-107） | `sm120_trap_engine.cpp`（`TenantGuard`） | **`fence`**（12-03 起；`block` / `allow` 可选） |
| 批量抢占（`PreemptBatch`、`batch::*`；preempt 库 `SuspendBatch`；执行器包住多队列挂起） | `sm120_trap_engine.{h,cpp}`、`cuda_queue.cpp`、`preempt/hal/suspend_batch.{h,cpp}`、`executor.cpp` | **开**（`XSCHED_SM120_BATCH_PREEMPT`，12-03 起） |
| MPS 客户端默认不启用保持核（K-110，`TenantGuard::SelfMps()`）；保持核改为按 `%globaltimer` 计时、上限 `XSCHED_SM120_HOLD_MAX_US`（默认 20 ms） | `sm120_trap_engine.cpp` | 开 |
| A3 诊断：脉冲日志（`XSCHED_SM120_PULSE_LOG`，含 BAR0 PTIMER，`FireBar0PulseTimed`）、驱逐统计（`XSCHED_SM120_EVICT_STATS`，`XSm120EvictStats`，逐轮记录）、处理程序洞穴地址日志 | `sm120_trap_engine.cpp`、`sm120_arena.{h,cpp}`、`sm120_bar0_proxy.h` | 关（仅诊断） |
| A3 工具：`probes/fecs_reader_rd.c`（非注入 FECS 读取器）、`probes/gtcal_rd.cu`、`a3_pulse_residency_rd.py`；`test_foreign_ctx_p35.py` 增加同步挂起时延与驱逐统计；`mps_cave_probe_rd.py`、`test_mps_fault_rd.py` | `xsched/test/sm120_v2/eval/` | — |
| 内核名单路由到 Level-1（`XSCHED_SM120_LV1_KERNELS`，路由统计 `lv1_name`） | `cuda_queue.cpp` | 空 |
| 测试开关 `XSCHED_SM120_TEST_NO_INTERRUPT` / `_TEST_NO_PULSE`、导出 `XSm120TestNoopPulse2` | `cuda_queue.cpp`、`sm120_trap_engine.cpp` | 关 / 仅测试 |
| 测试：`test_ctxsw_race_p35.py`、`test_foreign_ctx_p35.py`（施加方自检、`--agg-linear / --agg-shapes / --no-victim`）、`test_multiqueue_lv3_p35.py --preempt group|sched`、`test_rf_threshold_rd.py` + `kernels/rfprobe.cu`、`bench_vllm_mp_p35.py`（`--lp-kv-blocks`、`--foreign-busy`、`--mps`、脉冲 / Xid / KV / 显存统计）；探针 `probes/` | `xsched/test/sm120_v2/eval/` | — |

## 4. 部署建议

| 场景 | 建议配置 | 依据 / 状态 |
|---|---|---|
| 单进程多流 | 默认 | 不变 |
| 多进程，全部受 XSched 管理 | 默认：GLB 就绪门控开启，同卡一个 Level-3 进程（其余 Level-1），或 MPS | 3B / 7B 约 1,150 批 0 错（K-47、K-65）；修复后关门控也 0 / 1,512（K-81），但门控仍建议保持开启 |
| 多个 Level-3 进程、无轮换 | 可用 `XSCHED_SM120_LV3_PEERS=allow`（两个 vLLM Level-3 进程 1,787 批 0 错；HP 自身插桩使其 E2E 约 47 ms，HP 用 Level-1 时约 30 ms） | K-33、K-81、K-101、K-104 |
| 卡上有非 XSched **计算**进程 | 默认（`fence`）即可：受害者 0 影响，LP 自身正确；注意此时挂起主要靠排空，时延约为“等自己的时间片” | K-78、K-81、K-105、K-109 |
| 卡上有**图形**进程（桌面） | 默认 `block`；`allow`（心跳门控构建）在桌面持续 GL 负载下约 37 分钟、40 万次脉冲 0 Xid，可在桌面 GPU 上使用 Level-3 | K-72、K-80、K-82、K-87 |
| MPS 部署 | 默认即可（多个 Level-3 客户端可共处一个 MPS 服务器）：MPS 客户端自动关闭保持核，异常杀死 Level-3 客户端不再连带其他客户端（0 / 40，此前约 12%）；同一服务器里的非 XSched 客户端自动视为外来 | K-88、K-107、K-110 |
| 一个进程有多个忙的 Level-3 队列 | 默认（批量已开） | K-45、K-48、K-51、K-105 |
| 跨进程（非 MPS）、LP 进程只有一个忙流 | 可选 `XSCHED_SM120_L3_MODE=tsg`（论文 TSG 方式，无陷入）：HP 延迟与 Mode 5 相当（E3） | K-93、K-97 |
| Level-3 context 内有不被驱逐的并发流 | 可选 `XSCHED_SM120_LV3_CTXSW_MODE=cta` | K-30；正确性样本不足 |

## 5. 未完成与后续

1. ~~v29 – v38 全部完成~~：全面验证（K-86）、MPS / D5-3 / DEF-34 旧构建 / 浸泡（K-88 – K-91）、论文基线与显存分解（K-93、K-94）、延迟 arena（K-96）、最终签收（K-100）、MPS 故障注入与隔离（K-99、K-102、K-103）、两个 Level-3 进程（K-101、K-104）。
1b. ~~开放缺陷：MPS 下 Level-3 客户端被异常杀死连带其他客户端~~：**已修复（K-110）**。罪魁不是陷阱处理程序，而是保持核（轮询本进程的主机映射内存，进程被杀后仍在 MPS 共享上下文里自旋至多 20 ms）；MPS 客户端默认关保持核后 40 / 40 轮无连带、0 Xid。
2. ~~N2 显存开销~~：延迟提交 arena 已默认（K-96）；进一步可让同一 context 的 4–6 个 Level-3 流共享 arena（需全局槽位分配）。
3. ~~两个 vLLM Level-3 进程（无轮换）的真实负载验证~~（K-104）；`fence` 模式的更长浸泡（目前 vLLM 220 批 + 微基准约 30 万次脉冲 0 错）。
4. ~~阶段 F~~：F5 / F6 已实测，F2–F4 可行性分析完成（`F_覆盖面可行性分析.md`，K-106）；实现属长期项，建议先做 F3(b)“mbarrier 内核只排空不驱逐”。
5. ~~A3~~：完成（`A3_FECS非注入读取器与脉冲时序.md`，K-108、K-109）；未决：时间片切出时在途 CTA 是否被跑完（区分所需的 FE_ACK 标签只对内核特权客户端开放）。
6. ~~待决定~~：三项已按数据定为默认（K-105），含 MPS 例外修复（K-107）。
