# SM120 Level-3 后续研发：新机制原理、实现与知识体系（2026-12-02 – 12-03，含第二轮）

> 仅用于学术用途，不用于商用；本资料为个人整理、尚未公开，仅代表个人观点。
> 硬件：RTX 5060（GB206，30 SM，驱动 595.99.02，带桌面）、RTX 5080（GB203，84 SM，驱动 580.95.05，无显示、多人共享）。分支 `phase3-def20-production-testing`。
> 证据等级：【实测】可复现测量 / 日志；【代码】源码或反汇编直接可见；【接口文档】驱动头文件中的接口说明；【推断】由实测与代码推出；【推测】与现象相符、未验证。
> 条目编号 K-xx 指 [`../rd_followup_20261202/KNOWLEDGE.md`](../rd_followup_20261202/KNOWLEDGE.md)（按时间记录的知识与事实清单）；本文按主题重新组织，是本轮内容的**主参考文档**。

---

## 目录

- [0. 本文定位与阅读顺序](#0-本文定位与阅读顺序)
- [1. 一页总览：本轮改变了什么](#1-一页总览本轮改变了什么)
- [2. 收集到的硬件与驱动知识（按主题）](#2-收集到的硬件与驱动知识按主题)
- [3. 新机制：原理与实现](#3-新机制原理与实现)
- [4. A3 观测工具链：非注入 FECS 读取器与时钟对齐](#4-a3-观测工具链非注入-fecs-读取器与时钟对齐)
- [5. 测试与诊断工具清单](#5-测试与诊断工具清单)
- [6. 环境变量与导出函数参考（本轮新增 / 变更）](#6-环境变量与导出函数参考本轮新增--变更)
- [7. 验证结果汇总](#7-验证结果汇总)
- [8. 部署建议](#8-部署建议)
- [9. 未解决的问题与后续方向](#9-未解决的问题与后续方向)
- [10. 文档与记录索引](#10-文档与记录索引)

---

## 0. 本文定位与阅读顺序

本轮依据 [`../SM120_后续研发方向与详细规划_ZH.md`](../SM120_后续研发方向与详细规划_ZH.md) 执行，目标是放宽 Level-3（Mode 5，非幂等内核的中途抢占与原位恢复）原有的三条部署前提：

1. 卡上所有 GPU 进程都必须由 XSched 管理（否则不发脉冲，退回 Level-1，DEF-40）；
2. 多个 Level-3 进程同时运行需要轮换或 MPS（DEF-27 / DEF-41）；
3. 桌面 GPU 上自动退回 Level-1（OBS-14）。

这三条都源于两个根因：**脉冲不定向**（BAR0 `0x424684` 写入不绑定 context，打中当时驻留在 GR 引擎上的任何 context）和**处理程序窗口与硬件上下文切换相撞**。

| 想了解 | 读本文 | 再读 |
|---|---|---|
| 新机制为什么这样设计、怎样实现 | §2（知识）、§3（机制） | 代码：`xsched/platforms/cuda/hal/src/level3/sm120_trap_engine.cpp` |
| 本轮之前的 Level-3 基础（代码洞、Guardian、Mode 5 保存 / 恢复、控制面 ABI） | — | [`SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md`](SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md)、[`SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md`](SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md) |
| 每个结论的实验过程（含走过的弯路） | — | [`../rd_followup_20261202/KNOWLEDGE.md`](../rd_followup_20261202/KNOWLEDGE.md)、[`JOURNAL.md`](../rd_followup_20261202/JOURNAL.md)、阶段报告 A / B / C / D / F / A3 |
| 能力与适用边界的结论 | §7、§8 | [`SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md`](SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md) |

---

## 1. 一页总览：本轮改变了什么

### 1.1 结论

| 原有约束（11-29） | 本轮结果 | 依据 |
|---|---|---|
| DEF-27：跨进程时挂起偶发 Xid 109（约 3×10⁻⁴ / 次脉冲） | **挂起路径的 Xid 109 已消除**。触发条件是“cmd 写入等本 context 驻留后才落地 + 写入后约 200 µs 才发脉冲”的时序组合；拷贝引擎控制写入、精确等待任一项即可消除。两卡默认配置累计约 58 万次脉冲 0 失败（单侧 95% 上界约 5×10⁻⁶） | K-22、K-24、K-29、K-44、K-91 |
| 另一个忙 context 存在时 LP 的**静默损坏**（本轮新发现，K-77） | 根因：脉冲在本 context **刚被切回**（约 4 µs）时发出，损坏 cutlass_80 WMMA GEMM 的现场。修复：**心跳门控**，保持内核连续驻留 ≥ 50 µs 后才发脉冲。A3 硬件时间线直接证实：关门控时脉冲距切入 p50 3.7 µs、8 个错误 GEMM；开门控时 57.8 µs、0 错 | K-73 – K-82、K-111 |
| DEF-40：卡上有非 XSched 进程时退回 Level-1 | **驻留栅栏 + 心跳门控**使脉冲只落在本 context。外来**计算**进程默认不再阻止 Level-3（`XSCHED_SM120_FOREIGN_CTX` 默认 `fence`）；例外：同一 MPS 服务器里的非 XSched 客户端 | K-32、K-36、K-105、K-107、K-108 |
| OBS-14：桌面 GPU 不发脉冲 | 5060 桌面持续 GL 负载下约 37 分钟、约 40 万次脉冲 0 Xid（`allow` + 心跳门控）；默认仍对图形进程扣住脉冲 | K-72、K-80、K-82、K-87 |
| DEF-41：两个 Level-3 进程须轮换或 MPS | 无轮换并发：两个 vLLM Level-3 进程 `allow` 0 / 1,787 批、默认对等规则 1 / 3,003 批（孤立单提示翻转），0 Xid | K-33、K-81、K-101、K-104 |
| MPS：异常杀死一个 Level-3 客户端会连带其他客户端（本轮发现） | 根因是**保持内核**：它轮询本进程的主机映射内存，进程死后仍在 MPS 共享上下文里自旋。修复：MPS 客户端默认不启用保持内核，修复后 40 / 40 轮无连带 | K-99 – K-103、K-110 |
| Level-3 显存使 vLLM KV 容量下降（本轮发现） | **延迟提交 arena**（VMM 预留地址，武装挂起时才提交物理内存）：vLLM 的 KV 预算恢复到不用 Level-3 时的水平 | K-63、K-64、K-92、K-96 |
| 同进程多队列逐个发脉冲 | **批量抢占**（默认开）：4 队列组挂起 P50 378 → 216 µs，脉冲约 1 / 3.5 | K-45、K-105 |
| 对端忙时挂起 P50 约 1.6 ms；恢复约 2 ms；复位约 4 ms | 控制写入改走拷贝引擎（约 5 µs）；每个挂起 / 恢复周期的主机侧等待 8.3 → 1.2 ms | K-18、K-23、K-43 |
| 无对端时挂起 P50 约 250 µs | 约 164–179 µs（精确等待消除定时器松弛） | K-41、K-86 |
| DEF-34（寄存器文件满时不陷入） | 当前构建与 11-27 的旧构建都**不复现**，台账已更正 | K-54、K-57、K-83、K-90 |
| 驻留情况只能推测 | **A3 非注入 FECS 读取器**：直接看到每个 context 的驻留区间，并与脉冲对齐 | K-108、K-111 |
| — | **新认识**：有外来上下文分时时，挂起主要靠 Entry Guardian 排空而非陷阱驱逐；能否驱逐取决于挂起开始时本 context 是否驻留 | K-109、K-112 |
| mbarrier / TMA 内核只能在 Level-1 边界挂起（第二轮 P1-a） | **只排空**（`cmd = 3`）：没开始的 CTA 在 Guardian 处退出、运行中的不被陷入；自写 mbarrier + TMA 内核同步挂起 12–14 → 1.2 ms，**cuDNN 融合注意力 9.4 → 0.36 ms**，两卡 0 错 | R2-03、R2-07、R2-11 |
| 有外来 context 时每次挂起都要门控 + 脉冲（第二轮 P1-b） | **切出即只排空**：挂起开始时本 context 不驻留就不发脉冲；两卡脉冲 −82 – −100%、时延不变、0 错 | R2-05、R2-06、R2-12 |
| 无对端时挂起 p50 约 164–179 µs（5080 第二轮测得 132 µs） | 曾用短等待降到约 80 µs（R2-30），但会让真实模型 LP 结果出错（二分定位、强制开启可复现），**已回退**；当前约 130 µs | R2-30、R2-37 |
| 只排空 + cluster launch control（第二轮后续发现） | CUTLASS sm120 FP8 GEMM 用 `UGETNEXTWORKID` 动态调度，部分排空 + 重放会留下陈旧 CTA 状态，导致结果错误（5080 3 / 360）；**修复**：这类内核走 Level-1 边界（`lv1_clc`），修复后 0 / 650 错、0 陈旧状态 | R2-25、R2-26 |
| OBS-23 饥饿保护：每第 9 次挂起等完**全部**在途工作（第二轮发现：在途队列深时 p99 0.3–0.5 s） | **按设备端头部内核年龄判定 + 只等头部内核**：同一头部内核 ≥ 8 次挂起且 ≥ 200 ms 未完成才触发，且只让它跑完；5080 空闲对端 p99 319 ms → 156 µs、繁忙 553 → 30 ms、K-109 8.8 → 2.0 ms；LP 活性有保证（病态高频挂起下 LP 吞吐低于旧保护，可调） | R2-19、R2-22 |

最终默认配置的 5080 quick 回归 141 / 141、0 Xid（v42）；第二轮新默认（只排空 + 切出即只排空）quick 回归 + 专项 154 / 154、0 Xid（v45）。新饥饿保护 + arena 空闲释放后 quick 回归 + 专项 144 / 144、0 Xid（v50）。CLC 修复后 quick 回归（含新增 `SYN-fp8-clc-peer` / `SYN-cudnn-drain-peer`）全部通过、0 Xid（v53、v54）。**最终构建的 full 回归（含真实 DNN 训练 S5、真实 LLM S6、生产算子 S7 × 5 轮）291 / 291 全部通过（v56，R2-29）。****最终构建浸泡约 196 万次挂起、181 万次脉冲，0 错、0 Xid（v61，R2-31）；但同一构建的 full 回归中真实模型 LP（S9-ppl）出错，原因是 R2-30，已回退（R2-37）。**

### 1.2 挂起路径的变化（概览）

| 步骤 | 旧路径（11-29） | 新路径（12-03 默认） |
|---|---|---|
| 1 | 外来进程检查（NVML，同步） | 外来 / 对等 / MPS 检查（`TenantGuard`；`fence` 下用缓存，MPS 客户端仍同步） |
| 2 | — | 延迟 arena：提交物理内存 |
| 3 | 读控制头 | 读控制头 |
| 4 | 写 cmd 等（小线性拷贝：要等本 context 驻留才执行） | 写 cmd 等（2 行 2D 拷贝：拷贝引擎，约 5 µs） |
| 5 | `sleep_for(30 µs)` × 2（实际各约 80 µs） | 精确等待（自旋让步） |
| 6 | — | 启动保持内核（MPS 客户端默认不启动） |
| 7 | — | 驻留栅栏（4 B 线性拷贝：等到本 context 驻留） |
| 8 | — | 若栅栏等过 ≥ 20 µs：心跳门控（连续驻留 ≥ 50 µs） |
| 9 | 发脉冲 | 发脉冲 → 释放保持内核 |
| 10 | 等排空 | 等排空（必要时恢复脉冲） |
| 多队列 | 每个队列各自走一遍 | 同一调度操作：全部武装后只发一个脉冲（批量抢占） |

---

## 2. 收集到的硬件与驱动知识（按主题）

### 2.1 驱动接口在哪里、能做什么

- 开源驱动（550.163.01、595.99.02）中 GR、FECS、调试器相关的 RM control 都标记为 `ROUTE_TO_PHYSICAL`（flags `0x48` = `NON_PRIVILEGED | ROUTE_TO_PHYSICAL`），由 GSP 固件执行；CPU 侧只有接口与参数检查，**行为必须实验确认**（K-01）【代码】。
- 原 XSched 的 `cuXtraTriggerTrap(ctx)` = RM control `0x20800122`（EXEC_REG_OPS，全局类型），对 `0x419e84` 带掩码置位后清除 bit31；`ctx` 只用于找设备——**也是全局触发，不是按 context**（K-02）【代码，反汇编】。
- 计算抢占模式可按 channel 查询、按 TSG 设置：`NV2080_CTRL_CMD_GR_GET_CTXSW_MODES 0x20801235`（传 channel 句柄；传 TSG 返回 `0x21`）、`NV2080_CTRL_CMD_GR_SET_CTXSW_PREEMPTION_MODE 0x20801210`（WFI 0 / CTA 1 / CILP 2，传 TSG 成功）（K-03、K-09）。
- `NV2080_CTRL_CMD_GR_GET_CURRENT_RESIDENT_CHANNEL 0x2080121c` 在两卡上无论空闲还是本进程占满都返回 `chID=2`，与本进程 TSG / channel 都不对应，单次约 80–112 µs（GSP 往返）——**不能用于判断“当前驻留的是不是自己”**（K-12）【实测】。公开的 GB20x 寄存器手册中也没有驻留状态寄存器（K-06）。
- 调试器 `NV83DE_CTRL_CMD_DEBUG_SUSPEND_CONTEXT 0x83de0317` 在普通 context 上调用成功但**不暂停内核**（耗时 16.3 ms，之后计数器照常增长，SM 不在 trap / lockdown）；推测需要 cuda-gdb 那样的调试会话准备。作为“只作用于自己 context 的触发器”不可用（K-38）【实测】。
- libcuda 为每个 context 分配 3 个 TSG、16 个 `0xc96f` channel、8 个 `0xcec0` compute 对象和 1 个 `0x83de` 调试器会话对象（K-11）【实测】。
- 用 SM 调试模式做“定向”的设想（C6）不成立：不加载 XSched 的原生进程同样被脉冲打死，而要关闭**他人** context 的调试模式不在本进程控制范围内（K-84）【推断】。
- FECS 上下文切换跟踪（`fecs_event_list.c`、`class/cl90cdfecs.h`）带 pid 与 GPU 时间戳，root 可看全部用户。本轮把它做成了可用的非注入读取器，见 §4（K-05、K-108）。

### 2.2 GR 驻留与“小线性拷贝只在驻留时执行”

**事实**（K-18）【实测，两驱动】：

| 拷贝类型 | 执行者 | 另一个 context 一直忙时 | 单独运行时 |
|---|---|---|---|
| 固定内存的线性主机→设备拷贝，**≤ 16 KB**（同步或异步） | **GR 引擎**：只在本 context 驻留 GR 时执行 | 4 B – 16 KB 写入 + 同步 P50 约 1.56 ms、最长约 1.92 ms（≈ 等到下一个时间片） | 约 4 µs |
| 单行 2D 拷贝 | 同上（当作小线性拷贝） | 同上 | 同上 |
| 线性拷贝 ≥ 32 KB；**行数 ≥ 2 的 2D 拷贝**（行距 128 B – 64 MB 均测过）；小的设备→主机拷贝 | 拷贝引擎（CE） | 约 4–6 µs，与 GR 驻留无关 | 约 4–6 µs |

`cuStreamWriteValue32` 在该环境不可用（`CAN_USE_STREAM_MEM_OPS=0`）。

**两个用途**：

1. **解释旧路径的毫秒级延迟**：对端忙时，`PreemptStream` / `PrepareRestore` 的时间几乎全耗在小写入上——写 cmd 后同步约 1.2 ms、恢复前写入约 2.0 ms、控制块复位约 4.0 ms（K-19）。所以控制写入应改走拷贝引擎（§3.2）。
2. **作为“驻留栅栏”**：反过来利用这一点，在发脉冲前最后一步做一次 4 B 线性拷贝并同步，它完成就说明本 context 此刻正在 GR 上（§3.4）。

### 2.3 计算抢占模式（CILP / CTA / WFI）

- 两卡上 CUDA 新建 context 的**默认计算抢占模式是 CILP**（指令级），即 context 被时间片切出时线程束会经驱动的 trap 处理程序保存（K-08）【实测】。
- 模式可在已运行过内核的 context 上改为 CTA / WFI，调用成功、读回一致、内核正常（K-10）。修改确实改变切换行为：两个进程各跑 400 ms 的 CTA，CILP 下约每 2.14 ms 轮换一次，即在 CTA 中途切走；CTA 模式下 400 ms 的 CTA 一次跑完（K-14、K-15）【实测，nsys `--gpuctxsw`】。
- **CTA 模式的代价**：其他任何 context（包括桌面、新进程的 CUDA 初始化）都要等它当前的 CTA 结束才能用 GPU（2 s 的 CTA 使另一进程初始化等了约 2 s）（K-16）。
- **CTA 模式不能消除 DEF-27**（失败率与 CILP 同量级，K-17），也不能消除 K-77（K-70）。它被证实的唯一作用是：消除“硬件切换经 trap 处理程序”与“刚陷入又返回的线程束”之间的冲突——无操作脉冲在 CILP 下约 1.5–3×10⁻⁵ / 脉冲失败，CTA 模式下 0 / 226,795（K-30）。CTA 模式下曾出现 1 次静默结果错误（16 个进程运行中），与默认 0 / 24 在统计上无法区分（K-34、K-35）。**结论：保持可选（`XSCHED_SM120_LV3_CTXSW_MODE=cta`），不作为默认。**
- 时间片：两卡默认约 2,048 µs；A3 在 5060 上观测到 compute context 之间约 2.1 ms 的交替（§2.7）。

### 2.4 DEF-27 的真正触发条件

本轮通过分解实验把 DEF-27 从“推测机理”变成“已识别的触发条件”：

| 实验 | 结果 | 含义 |
|---|---|---|
| LP 改为 CTA 抢占模式（B2） | 失败率不变（1.4×10⁻⁴ vs 1.2×10⁻⁴） | 不是“CILP 把部分线程束带去驱动保存路径”的机理（K-17） |
| 只发脉冲、陷入后立即返回（无驱逐、无 CTA 级同步）（B6） | 有忙对端时约 1.5×10⁻⁵ / 脉冲，被打中的 context 出现 Xid 43 / 109 | 处理程序内容不是必要条件（K-20） |
| 经正常挂起路径的 Mode 5 / Mode 1（同一构建） | 约 89,000 次脉冲 0 失败 | 挂起路径的时序本身起作用（K-21） |
| 只把精确等待关掉（`PRECISE_WAIT=0`，恢复 `sleep_for`） | 4 / 4 次运行失败，4.1×10⁻⁴ | **失败取决于“发脉冲的时刻”**（K-22） |
| CE 写入 + 精确等待 + 关闭栅栏（脉冲相对驻留随机） | 0 / 61,652 | 不是“随机相位”本身（K-24） |
| CE 写入 + `sleep_for` 时序 + 无栅栏无保持 | 0 / 61,700 | CE 写入单独即可消除（K-29） |

**归因（K-29）**：旧挂起路径的失败需要同时满足：(1) cmd 写入走“只在 LP 驻留时执行”的 GR 路径，因而在 LP 时间片开始时才落地；(2) 写入后到脉冲之间有约 200 µs 的等待（两段 `sleep_for(30 µs)` 实际各约 80 µs，外加循环）。**CE 写入或精确等待任一项即可消除**。修正后的工作假设（H-03′）：致命条件是“脉冲到达时，被打中的 context 正在因变空闲而切出（保存）”——cmd=5 写入后新 CTA 立即被 Guardian 排空，运行中的内核若在间隔内结束，LP 随即空闲、开始让出，间隔越长脉冲越可能落在这次让出中。确切的硬件机理（为何“时间片开始后约 200 µs”的脉冲致命）未直接观察到，只能说触发条件被消除。【实测 + 推断】

残余：经挂起路径发出的脉冲之外，“陷入后立即返回”的线程束（同一 context 中不被驱逐的其他流）仍有约 1.7×10⁻⁵ / 脉冲的 Xid 109 残余风险（K-27）；批量抢占使脉冲数降到约 1 / 3.5，按比例降低暴露（K-45）。

### 2.5 脉冲紧跟“切回”会损坏现场（K-77）

**现象**：`fence` 模式（外来计算进程存在时继续 Level-3）下，vLLM LP 约 4–8% 的批次被静默损坏（乱码 token），而外来进程不受影响、0 Xid（K-69、K-70）。关门控 + 强制 Level-3 时也有约 0.5% 损坏（K-67）。合成 `alu` / `smem` / `mem` 内核约 60 万次脉冲测不出（K-44、K-68）。

**定位**：按内核族路由到 Level-1 二分，损坏来自 **cutlass_80 WMMA bf16 GEMM**（vLLM 解码形状，M = 16，`cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x{1,2}_tn`），少量来自 s16816 tensorop（K-73、K-76）。微基准 `test_foreign_ctx_p35.py --agg-linear --agg-shapes "16,2048,2560;16,11008,2048"` 在两卡上都能复现，且**只在另一个忙 context 存在时出现**（K-75、K-76）。

**必要条件（K-77）**：(1) 发了脉冲；(2) 另一个 context 一直忙，使驻留栅栏总是在本 context **刚被切回**时完成；(3) 脉冲在栅栏完成后**立即**发出。在切回后让本 context 先运行 ≥ 20 µs 再发脉冲即可消除（20 / 50 / 300 µs 全部 0 错）；CTA 模式无效（44 错）。

**A3 的硬件证据（K-111，5080，BAR0 PTIMER 时间戳）**：

| 短 GEMM + 受害者，20 s | 脉冲距本 context 切入 | 落在别的 context 上 | 错误 GEMM |
|---|---|---|---|
| 关门控（`XSCHED_SM120_FENCE_SETTLE_US=0`） | p50 **3.7 µs**（6,289 / 6,345 次 < 20 µs） | 0 | **8** |
| 心跳门控（默认） | p50 **57.8 µs**（< 20 µs 仅 1 次） | 0 | **0** |

两者的脉冲都 100% 落在自己的 context 上，所以损坏不是“打到了别人”，而是“在本 context 恢复刚开始时陷入”。两者距“别的 context 离开 GR”最少都约 35 µs，即上下文切换本身约 32–35 µs。哪一部分硬件状态在切入后的最初几微秒尚未就绪，仍未直接观察到（候选：H-06“共享内存保存循环之前未等待在途 `cp.async`”与 H-07“切回时共享内存 / 异步拷贝状态的恢复尚未完成”，现象更支持后者）。

### 2.6 驻留信号：哪些可靠、哪些不可靠

| 信号 | 结论 | 依据 |
|---|---|---|
| RM `GET_CURRENT_RESIDENT_CHANNEL` | 不可用（总返回 `chID=2`，约 100 µs） | K-12 |
| 小线性拷贝“已完成” | 可靠地说明“完成那一刻本 context 在 GR 上”（栅栏） | K-18、K-32、K-108 |
| 小线性拷贝“等了多久” | **不可靠**：GR 前端繁忙时小拷贝本身也慢；“延迟后复查一次栅栏”几乎每次都超过 20 µs（5080 约 10,030 / 10,030，5060 11,732 / 11,732），使挂起 P50 升到 15–16 ms | K-80、K-82a |
| 保持内核的心跳 | **可靠**：只有本 context 在 GR 上时计数器才前进，主机可直接观察“连续驻留了多久” | K-82b |
| FECS 跟踪（A3） | 精确（GPU 时间戳），但需要 root、只能离线或亚毫秒延迟轮询；不适合作为库内的实时信号 | K-108 |
| 调试器 `SUSPEND_CONTEXT` | 普通 context 上不起作用 | K-38 |

### 2.7 多租户时的实际抢占机制：主要靠排空（K-109、K-112）

用 `XSCHED_SM120_EVICT_STATS=1` 统计每次确认挂起时的 Mode 5 驱逐 / Guardian 排空 / Mode 1 退出 CTA 数，并用 A3 逐轮归因：

| 平台 / 负载 | 无受害者：有驱逐的轮次 | 有受害者（门控开） | 有受害者（关门控） |
|---|---|---|---|
| 5060，短 GEMM | 18% | 0% | — |
| 5060，4096³ GEMM | 45% | 1–2% | — |
| 5080，4096³ GEMM | 79%（76 万个 CTA，挂起 p50 0.10 / p99 0.43 ms） | 15%（p50 0.66 / p99 8.8 ms） | 16%（p50 0.63 / p99 8.9 ms） |

**决定能否驱逐的是“挂起开始（cmd 武装）时本 context 是否驻留”**（K-112，5080，心跳要求 150 µs 的逐轮归因）：

| 挂起开始时 | 脉冲距本 context 切入 | 轮次 | 有驱逐 |
|---|---|---|---|
| 本 context 不驻留 | 100 µs – 1 ms（p50 158 µs） | 4,564 | 11% |
| 本 context 驻留 | < 100 µs / 100 µs – 1 ms / ≥ 1 ms | 36 / 245 / 54 | 100% / 96% / 78% |

把心跳连续驻留要求从 50 µs 加长到 100 / 150 / 250 µs，驱逐轮次基本不变（746 / 693 / 829 / 701，约 5,000 轮中），只让挂起 p50 从 0.67 增加到 0.84 ms；所以**门控时长不是原因，默认保持 50 µs**。K-111 一度推断的“切入后 100 µs 内无可驱逐 CTA”是两类轮次混在一起造成的假象。

**同步挂起的长尾是饥饿保护**（OBS-23，K-109）：4096³ GEMM + 受害者时 p99 约 26 ms（5060）/ 8.8 ms（5080）。A3 时间线显示，最慢的挂起（27 ms）里**一次脉冲都没有**：自己与受害者以约 2.13 ms 的时间片交替，挂起在等 GEMM 跑完。关掉饥饿保护（`XSCHED_SM120_STARVATION_LIMIT=0`）后 p50 1.3 / p99 2.6 ms，但聚合者 10 s 只完成 9 次迭代（开启时 183 次），正是保护要防的活锁。第二轮把保护改为按设备端头部内核年龄判定、触发时只等头部内核（§3.15）：同一场景 p99 2.9 ms（最大 10 ms），聚合者 19 次迭代（活性有保证，吞吐低于旧保护）。

**含义**：

1. 多租户（有外来 context 分时）时，Level-3 的实际表现接近“Guardian 排空 + 在途 CTA 跑完 + 等自己的时间片”；挂起的真实代价约为 p50 1 ms 量级（脉冲只能落在自己的 context 上，必须等自己的时间片）。
2. 细粒度驱逐（Mode 5）的优势主要在**单租户**与**同一进程内**的抢占；评估多租户时延时不能套用单租户的驱逐时延。
3. 跨进程时，HP 进程并不需要等 LP 的同步挂起完成——LP 不驻留时本来就不占 GR；端到端 HP TTFT 比同步挂起的长尾更能代表用户体验。
4. cmd 在本 context 被切出期间武装时，切回后为什么几乎没有可驱逐的在途 CTA：**第二轮已用长 CTA 内核区分（R2-18）**——60 个 40 ms CTA 单波、关闭切出即排空时，繁忙对端下 85.6% 的轮次仍有驱逐，每个有驱逐轮次驱逐 55.7 个 CTA，与单租户的 56.1 个相同。所以切回后恢复的 warp **可以被正常驱逐**；短 CTA 内核“驱逐不到”，是因为挂起时本 context 根本没有在途 CTA：内核还没被派发（在等时间片），或 CTA 已经跑完，新 CTA 都在入口被排空（2 ms 内核、繁忙对端时每轮排空 44 个）。这是驻留性问题，不是硬件不可驱逐。

### 2.8 FECS 跟踪、RM 事件缓冲区与时钟

- **FECS 记录**（`NV_EVENT_BUFFER_FECS_RECORD_V2`，24 B）：`tag`、`seqno`、`context_id`、`pid`、MIG 实例号、`timestamp`（PTIMER ns）。完整标签包括 `CTXSW_REQ_BY_HOST`、`FE_ACK_WFI/GFXP/CTAP/CILP`、`SAVE_END`、`RESTORE_START`、`CONTEXT_START`。
- **权限**：非内核客户端（包括 root 用户态进程）只能得到 SIMPLE 细节级别：`CONTEXT_START → SIMPLE_START (0x06)`、`SAVE_END → SIMPLE_END (0x07)`；`bAllUsers=1` 时 root（`osIsAdministrator`）能看到其他用户的记录且不被打乱（sanitize）；内核自身的记录（pid `0xFFFFFFFF`）对非内核客户端打乱时间戳。【代码】`fecs_event_list.c` `fecsAddBindpoint` / `notifyEventBuffers`。
- **排空**：RM 用 30 Hz 定时器（`NV_FECS_TRACE_CALLBACK_TIME_NS` = 33 ms）把 FECS 的环形缓冲区搬到绑定的事件缓冲区；`NV_EVENT_BUFFER_CTRL_CMD_FLUSH 0x90cd0104` 直接调用 `nvEventBufferFecsCallback`，每次约 4–12 µs，所以可以用 200 µs 轮询得到亚毫秒的观测延迟。
- **context_id 是通道级**：同一进程的多个流（不论优先级相同与否）会以不同的 context_id 出现，它们的区间互不重叠；原生进程只用默认流时 1 个 id，加一个高优先级流或一个同优先级流都变成 2 个。它标识“经由哪个通道切入”，不代表独立的 TSG（K-109 更正）。
- **时钟**：`%globaltimer`、FECS 时间戳、BAR0 `NV_PTIMER_TIME_1/0`（`0x9410` / `0x9400`）是同一个 PTIMER。它与 CLOCK_REALTIME 的偏移在 5060 上约 0.93 s、漂移约 5–9 ppm；在 5080 上一次运行中**跳变约 1.9 ms**（v41），用前后两次校准插值会错误归属。最终方案是在脉冲时经 BAR0 直接读 PTIMER（§3.12），5060 上与校准估计相差 p50 0.0 µs、p99 1.3 µs（K-108、K-111）。
- **nsys 不适用**：`nsys --gpuctxsw` 只给 `RESTORE_START` / `SAVE_END`，不含 FE_ACK 标签；以 `--run-as=root` 注入目标进程时目标以非 root 身份运行、无法写 BAR0，且观测结果受注入影响（K-13、K-25、K-28）。

### 2.9 MPS：共享上下文与故障域

- **共享硬件上下文**：MPS 客户端共享 MPS 服务器的一个硬件上下文，客户端之间没有时间片切换，从结构上消除 DEF-27 / 41。MPS 下 vLLM 双进程 Level-3 逐位正确，HP E2E P50 31.8 ms、TTFT 3.2–3.3 ms（不加调度的 MPS HP E2E P50 约 210 ms）（K-88）；两个 Level-3 MPS 客户端各约 1.07 万次脉冲全部正确（K-89）。
- **每个客户端修补自己的处理程序副本**：洞穴探针显示两个 MPS 客户端各自在不同的主机映射地址、相同的页内偏移（`…5f7060 … …5fd540`）修补处理程序（v39）。
- **同一 MPS 服务器里的原生客户端与我们共享上下文**：驻留栅栏只能证明“我们的上下文在 GR 上”，而原生客户端的 warp 就在这个上下文里，所以栅栏与心跳门控都无法把脉冲与它分开。`fence` 成为默认后，v39 的 `SYN-mps-lv3` 在 MPS 服务器上出现 Xid 109 CTX SWITCH TIMEOUT；修复见 §3.7（K-107）。
- **故障域是整个服务器**：一个客户端引起的 MMU 故障会报告给同一服务器的所有客户端（K-99、K-102、K-110）。
- **保持内核在进程被杀后继续自旋**（K-110）：在 Level-3 客户端 A 的压测阶段对它发 SIGKILL，另一个客户端 B 约 12% 的轮次随后因 Xid 31（`GPCCLIENT_GCC` 读未映射页，页内偏移 `…5f6000`，处理程序所在页段）或 `cuda error 700` 失败；MPS 服务器始终可用。隔离：

| A（被杀）的配置 | B | B 失败 |
|---|---|---|
| 原生 / Level-1 | Level-3 | 0 / 12 |
| Level-3（默认，带保持内核） | Level-3 / Level-1 | 4 / 40、3 / 20 |
| Level-3，只有保持内核、从不陷入（`TEST_NO_PULSE=1`） | Level-1 | **2 / 15** |
| Level-3，有陷入、无保持内核（`PULSE_HOLD=0`） | Level-1 | **0 / 15** |
| **修复后默认（MPS 客户端不启用保持内核）** | Level-1 / Level-3 | **0 / 20、0 / 20** |

  机理：保持内核在 MPS 服务器的共享上下文里轮询本进程的主机映射（pinned）内存，最长自旋 20 ms；进程被杀时这块内存随进程的 RM 客户端一起被拆除，而内核仍在运行，于是在共享上下文里产生 MMU 故障并扩散。非 MPS 时 RM 先停通道、再释放内存，不受影响。

### 2.10 显存：控制块、arena 与 vLLM 的 KV 预算

- **构成**（K-92、K-94）：控制块约 1.1 MiB / 流（至少 65,536 个 CTA 条目）；arena 按“该流见过的最大内核在整卡同时驻留时的现场容量”分配，只增不减（直到空闲裁剪），一个 `sum` 归约内核即可让它从 17 MiB 跳到 103 MiB。vLLM LP 进程有 4–6 个 Level-3 流：3B 控制块 7.8 MiB + arena 约 228 MiB；7B 19.1 + 222 MiB。余量槽位（`max(64, 2 × SM)`）不能随便缩小：槽位不够时处理程序走“安全早退”，该 CTA 不保存现场。
- **评测陷阱**（K-63、K-64）：Level-3 在 vLLM 7B LP 进程中多占约 0.64 GiB，使 vLLM 自动确定的 KV 容量从约 19,000 token 降到约 7,000 token，长文档批次的调度 / 分块随之改变，GEMM 形状与内核选择变化，近似平局的一条提示**确定性地**换了一个同样合理的摘要，曾被误判为 P0 正确性缺陷。判别方法：看差异形态（单条提示、流畅的替代文本 = 数值近似平局）、用 `XSCHED_SM120_TEST_NO_INTERRUPT=1` 看是否为静态影响、比较 vLLM 的 “Available KV cache memory” 日志；端到端逐位比较时用 `--lp-kv-blocks` 固定 KV 容量。
- **延迟提交 arena 之后**（K-96）：vLLM 的可用 KV 显存与不用 Level-3 时相同（3B 2.16 GiB；7B 固定 KV 1.48 vs 1.5 GiB；7B 自动 KV 1.86 GiB、并发 1.75× → 4.75×），7B 在自动 KV 下也与原生逐位一致。

### 2.11 DEF-34 的再认识

台账原记录“寄存器文件分配满（空闲 0）的 SM 不接受 Trap，0 / 61 次驱逐”。本轮用 `test_rf_threshold_rd.py`（`kernels/rfprobe.cu`，`NACC = R − 6` 精确得到 R 个寄存器）扫描：255 寄存器 × 4 线程束 × 每 SM 2 CTA、255 × 8 × 1（vLLM Marlin AWQ GEMM 的形状）在 5080 上 40 / 40、5060 上 35 / 40 与 30 / 40 被快速陷入，结果正确；5060 上的少数慢挂起与空闲寄存器数无关（桌面竞争）。**11-27 的 `60d3caa` 旧构建同样 40 / 40**。所以原始的 0 / 61 更可能来自当时的测量方式，DEF-34 视为未确认的现象；`rf_full` 统计保留，`XSCHED_SM120_RF_FULL=lv1` 不建议默认开启（K-54、K-57、K-83、K-90）。另：寄存器按 SM 的 4 个子分区（各 16,384）分配，线程束数不是 4 的倍数的几何达不到预期占用。

### 2.12 论文对照基线：TSG 时间片置 0

vLLM 3B LP + 0.5B HP，KV 固定 200 块，各 ×2，全部逐位正确、0 Xid（K-93）：

| 方式 | HP E2E P50 / P99（ms） | HP TTFT P50 / P99（ms） | LP 吞吐 |
|---|---|---|---|
| 原生时间片（不用 XSched） | 67.3–67.4 / 67.9–68.0 | 6.1–6.3 / 7.1–7.2 | 90.1–90.5% |
| XSched Level-1 | 40.3–40.8 / 54.3 | 7.9–8.0 / 8.9–9.0 | 91.1% |
| **Mode 5 + 就绪门控（默认）** | **30.0–30.8 / 30.4–34.3** | **3.0–3.4 / 3.5–4.0** | 90.1% |
| Mode 5 + MPS | 31.8 / 32.3–32.4 | 3.2 / 3.5 | 89.4–89.5% |
| 论文 TSG 方式（挂起时时间片置 0，`XSCHED_SM120_L3_MODE=tsg`） | 32.4–32.8 / 33.0–33.3 | 3.1–3.5 / 3.7–4.0 | 90.3–90.4% |
| 硬件 TSG 上下文抢占（`resumable`） | 39.1–40.3 / 53.2–54.3 | 7.8–7.9 / 8.9–9.1 | 91.1% |

**跨进程（两个 context）时 TSG 方式与 Mode 5 接近**，且完全不发脉冲；**Mode 5 的不可替代之处在同一 context 内**（一个进程中的多个队列、MPS 下共享一个 context 的客户端），TSG 方式无从区分要让出的工作（K-93、K-97）。

### 2.13 覆盖面：极大网格与 CUDA 图展平（阶段 F）

- **极大网格**（F5，K-106）：1 GiB 逐元素内核（约 104 万个 CTA，原生 5.81 ms）在挂起下每次挂起约 +2–4 ms：挂起时未开始的 CTA 全部经 Guardian 早退，恢复时整网格重发、已完成的 CTA 在入口早退，两次都按 CTA 数付发射吞吐代价（约每百万 CTA 2 ms）。饥饿保护防止活锁（256 MiB memset + copy 在 1,339 次挂起下正确完成）。
- **CUDA 图展平**（F6）：133 节点的图每次重放 +5.3%（约每节点 4 µs CPU），换来图内可抢占（挂起 P50 0.135 ms，整图约 10 ms）。
- **当前负载中的退化类别**：vLLM（0.5B / 3B / 7B-AWQ）的路由统计里 `lv1_cluster`、`lv1_mbarrier`、`lv1_coop` 均为 0；Cluster / mbarrier / 协作内核的可行性分析见 [`../rd_followup_20261202/F_覆盖面可行性分析.md`](../rd_followup_20261202/F_覆盖面可行性分析.md)。

---

## 3. 新机制：原理与实现

除特别注明，代码都在 `xsched/platforms/cuda/hal/src/level3/sm120_trap_engine.cpp`（声明在 `include/xsched/cuda/hal/level3/sm120_trap_engine.h`）。

### 3.1 挂起路径全景（`Sm120StreamContext::PreemptStream`）

`PreemptStream(mode)` 拆为三段，便于批量抢占复用（§3.9）：

```text
PreemptStream(mode)
├─ 锁（DEF-38，CtxPulseGate 开时）：引擎脉冲互斥 → 主机级 flock（/dev/shm/xsched-sm120/<pci>.pulse）
│    → WaitOtherRestoresLocked（不在其他队列的 Mode 5 恢复波次进行中发脉冲）            stage 1, 2
├─ 流互斥 mu_                                                                            stage 3
├─ ArmPreemptLocked(mode)：一切到脉冲之前的准备
│    ├─ 延迟 arena：EnsureArenaBackedLocked（提交物理内存；失败 → 不发脉冲，Level-1 边界）
│    ├─ TenantGuard::PulseAllowed（外来 / 对等 / MPS 检查；不允许 → 不写 cmd，Level-1 语义）
│    ├─ 读控制头（DtoH + 同步）                                                          stage 31
│    ├─ 若上一轮 Mode 5 恢复仍在进行：等 restored_slots 达标且 trap_inflight = 0（≤ 2 s）  stage 32
│    ├─ 排队控制写入（CtrlWriteAsync：计数清零、cmd = 1 / 5、门控镜像 cmd）              stage 33
│    ├─ 同步 ctrl_op_stream_（拷贝引擎，约 5 µs）                                         stage 4
│    └─ 若刚经历恢复：等 trap_inflight 排空（精确等待 30 µs + 轮询 + 30 µs；R2-30 的短等待会损坏真实模型 LP，默认关闭，R2-37）  stage 5
├─ BeginPulseHold()：启动 1-CTA 保持内核（MPS 客户端默认不启动）                         stage 50
├─ ResidencyFence()：4 B 线性拷贝等到本 context 驻留；若等过 ≥ 20 µs → 心跳门控 / 回退
├─ FireEvictPulse()：BAR0 0x424684 置位 → 读 PTIMER 刷新 → 撤销                          stage 51
├─ EndPulseHold(token)：写释放令牌
└─ ConfirmPreemptLocked()：等流排空（StreamQuery），停滞时有界恢复脉冲（≤ 8 次）            stage 6
```

阶段号由 `SetStage()` 记录，`XSm120StageStats()` 导出各阶段累计耗时，`XSCHED_SM120_WATCHDOG_MS` 用它打印卡住的阶段。无对端时的构成（新默认，均值，K-42）：外来进程同步检查 23–32 µs、读控制头 4–5 µs、排队写入 6–8 µs、写入同步约 4 µs、等待在途陷入 38 µs（仅上一轮恢复未完成时）、栅栏 + 保持约 6 µs、脉冲约 2 µs、GPU 侧驱逐 / 排空约 51 µs。

### 3.2 拷贝引擎控制写入（`CtrlWriteAsync`）

**问题**：控制头的小写入（cmd、计数、门控镜像）原来是 ≤ 16 KB 的线性主机→设备拷贝，由 GR 执行，另一个 context 忙时每次写入要等本 context 的下一个时间片（约 1.5 ms，§2.2）。

**原理**：行数 ≥ 2 的 2D 拷贝总是走拷贝引擎。把一次 `bytes` 字节的写入表达成一个 2 行的 2D 拷贝：第 0 行写目标地址，第 1 行写到控制分配末尾的 32 KB 暂存区（scratch tail），源的第 1 行是暂存槽里紧随其后的 `bytes` 字节（或零页）。

**实现**：

```cpp
CUDA_MEMCPY2D c = {};
c.srcMemoryType = CU_MEMORYTYPE_HOST;  c.srcHost  = slot;        // 固定内存暂存环中的一个 64 B 槽
c.srcPitch      = bytes;                                          // 第 1 行读槽中接下来的 bytes 字节
c.dstMemoryType = CU_MEMORYTYPE_DEVICE; c.dstDevice = dst;
c.dstPitch      = ctrl_scratch_dev_ - dst;                        // 第 1 行落到暂存尾
c.WidthInBytes  = bytes;  c.Height = 2;
cuMemcpy2DAsync_v2(&c, ctrl_op_stream_);
```

- 有效载荷 ≤ 32 B 时复制到 64 个 64 B 槽的固定内存环（`wstage_`）；全零写入（控制块复位）直接用固定的零页，最大到 32 KB。调用方在少量写入后就会同步 `ctrl_op_stream_`，所以环不会被覆盖。
- 超出条件（≥ 32 KB、目标越过暂存尾、未分配暂存区）退回线性拷贝（大拷贝本来就走拷贝引擎）。
- `XSCHED_SM120_CE_2ROW=0` 恢复线性拷贝。

**效果**（K-23、K-43）：对端忙时写 cmd 后同步 1.2 ms → 4.2 µs、恢复前写入 2.0 ms → 5.0 µs、控制块复位 4.0 ms → 5.3 µs；每个挂起 / 恢复周期主机侧等待约 8.3 → 1.2 ms，同样 40 s 内完成的挂起多 70%。它同时消除了 DEF-27 的触发条件之一（§2.4）。

### 3.3 精确等待（`WaitAtLeastUs`）

挂起路径中有几段几十微秒的等待（等上一轮恢复、等 `trap_inflight`）。默认 50 µs 的定时器松弛使 `sleep_for(25..30 µs)` 实际睡约 75–80 µs 以上。`WaitAtLeastUs(us)` 用 `steady_clock` 自旋并 `yield`，保持同样的最短等待、去掉松弛。无对端时挂起 P50 约 255 → 164 µs，差别几乎全在“等待在途陷入排空”（95 → 38 µs）（K-41）；它也单独消除了 DEF-27 的触发时序（K-22）。`XSCHED_SM120_PRECISE_WAIT=0` 恢复 `sleep_for`。

### 3.4 驻留栅栏（`Sm120TrapEngine::ResidencyFence`）

**目的**：让脉冲只在本 context 正在 GR 上执行时发出，因而不打到别的 context（计算或图形）。

**实现**：每个引擎（CUDA context）一个最高优先级的非阻塞私有流 `fence_stream_`、一个 256 B 设备缓冲、一个固定内存的 4 B 计数器；每次脉冲前（含恢复脉冲）计数器加 1，`cuMemcpyHtoDAsync(fence_dev_, fence_host_, 4)` 并同步。**这是一次有意的小线性拷贝**：由 GR 执行，只有本 context 驻留时才会完成。返回值为栅栏耗时（µs），`-1` 表示关闭或失败。`XSCHED_SM120_RESIDENCY_FENCE=0` 关闭。

**效果**：同卡非 XSched 原生计算进程不再被打中（带栅栏 10 次运行、约 10 万次挂起受害者 0 影响；关闭栅栏 2 / 2 受害）（K-32、K-36）；空闲桌面约 4.3 万次脉冲 0 Xid（K-72）。没有其他忙 context 时栅栏约几 µs 完成，不增加可见延迟（K-40）。有忙对端时每次挂起要等本 context 驻留（均值约 1.2 ms），即等待集中到脉冲前（K-43）。

**单独的栅栏还不够**：(1) 栅栏完成正是本 context 刚被切回的时刻，紧接着发脉冲会触发 K-77（§2.5）；(2) 若在栅栏后延迟再发脉冲，延迟期间本 context 可能又被切走，持续图形负载下约 1 / 39,000 次脉冲打到图形进程（Xid 31，K-80）。两者由心跳门控同时解决（§3.6）。

### 3.5 保持内核（`BeginPulseHold` / `EndPulseHold`）

**目的**（H-03′）：在脉冲前后让本 context 有活可干，不会恰在脉冲到达时因空闲而切出；并提供心跳（§3.6）。

**PTX**（`sm120_hold`，在 `LoadHelperModule` 中随辅助模块加载，`ptxas -arch=sm_120` 校验）：

```text
.entry sm120_hold(.param .u64 p_flag, .param .u32 p_token, .param .u64 p_max_ns)
  t0 = %globaltimer
  loop:
    if (*(volatile u32*)p_flag >= p_token) return      // 主机写入释放令牌
    hb += 1; if (tid == 0) *(volatile u64*)(p_flag + 8) = hb   // 心跳（主机映射内存）
    nanosleep 200
    if (%globaltimer - t0 < p_max_ns) goto loop          // 时间上限（默认 20 ms）
```

- 1 个 CTA × 32 线程，在最高优先级的私有流 `hold_stream_` 上发射；标志与心跳位于 `cuMemHostAlloc(DEVICEMAP | PORTABLE)` 的主机映射内存。
- `BeginPulseHold()` 递增令牌、发射内核、置 `hold_active_`，返回令牌；`EndPulseHold(token)` 以 release 语义写入令牌并清 `hold_active_`。
- **时间上限**：原为约 10 万次迭代，现改为按 `%globaltimer` 计时、由主机传入 `p_max_ns`（`XSCHED_SM120_HOLD_MAX_US`，默认 20000）。
- **MPS 客户端默认不启动**（K-110）：`XSCHED_SM120_PULSE_HOLD` 未设置时，若 `TenantGuard::SelfMps()`（本进程在 NVML 的 MPS 客户端列表中）为真则跳过，首次跳过时打印 `MPS client: pulse hold kernel off (K-110)`；显式设置时以其为准。理由：同一 MPS 服务器的客户端之间没有时间片切换，保持内核要防的“空闲让出”在客户端之间不存在；栅栏 + 延迟 + 复查的回退路径仍然保留。
- **不能去掉**（非 MPS）：5060 上关闭保持内核会让我们自己的进程出现 Xid 109（K-77 表中“关保持内核”一行）。

### 3.6 心跳门控（`WaitResidentStreak` 与回退路径）

**问题**：要同时满足“LP 自身正确”（不在切回瞬间陷入，§2.5）和“他人安全”（确认驻留后立即发脉冲，§3.4），而栅栏耗时不能作为驻留信号（§2.6）。

**算法**（`ResidencyFence` 内）：

1. 栅栏等待时间 `waited_us` < `XSCHED_SM120_FENCE_SETTLE_MIN_US`（默认 20 µs）：本 context 本来就在运行（典型：没有其他忙 context），**立即发脉冲**，零额外开销。
2. 否则（刚被切回），若心跳门控开（`XSCHED_SM120_HEARTBEAT_GATE`，默认 1）且有保持内核在运行：`WaitResidentStreak(streak_us = XSCHED_SM120_FENCE_SETTLE_US（默认 50）, timeout = XSCHED_SM120_HEARTBEAT_TIMEOUT_US（默认 3000）)`：
   - 主机忙等读取心跳（`hold_flag + 8`），每次变化记录时间；相邻两次变化间隔 > 4 µs（`kGapUs`）视为被切走，连续计时重新开始；
   - 连续前进满 `streak_us` → 返回 true，**在心跳仍新鲜时立即发脉冲**（计入 `gates`）；
   - 超时（例如保持内核的 CTA 拿不到 SM）→ 计入 `timeouts`，走回退。
3. 回退（K-80）：精确等待 `settle_us`，再做一次栅栏（`XSCHED_SM120_FENCE_RECHECK`，默认 1）。复查栅栏本身就会等到本 context 再次驻留，完成后立即发脉冲；若复查又等了 ≥ 20 µs 计入 `resettles`。

**效果**（K-82、K-86、K-87、K-108、K-111）：5080 微基准约 4.3 万次脉冲中 42,623 次经门控放行、超时 0、0 错；5060 持续图形负载累计约 37 分钟、约 40 万次脉冲 0 Xid（门控前约 1 / 39,000 次 Xid 31）；A3 证实脉冲 100% 落在自己的 context 上、距切入 p50 约 58 µs。无其他忙 context 时零开销，有忙对端时挂起 P50 约 +4%（1,254 → 1,311 µs）。计数：`XSm120HeartbeatStats(&gates, &timeouts)`、`XSm120FenceSettles()`、`XSm120FenceResettles()`。

**门控时长**：50 µs 是最小的安全值附近（20 / 50 / 300 µs 都消除 K-77）；加长到 250 µs 不增加驱逐率、只增加时延（K-112），保持 50 µs。

### 3.7 租户守卫（`TenantGuard`）：外来上下文、对等进程与 MPS 规则

`TenantGuard` 决定一次脉冲是否允许（`PulseAllowed(dev)`），在 `ArmPreemptLocked` 写 cmd 之前调用；不允许时这次挂起不写 cmd、不发脉冲，行为与 Level-1 相同（运行中的内核跑完）。

**登记**（DEF-40 起）：每个 XSched 进程（任何级别的 XQueue）为其 context 安装陷入处理程序，并在 `/dev/shm/xsched-sm120/<pci>.<pid>.<starttime>` 登记为租户（`XSCHED_SM120_TENANT_HANDLER`，默认 1）；运行 Level-2/3 内核的进程另建 `.lv3` 文件，其中 1 个字节表示它的 Level-3 队列是否全部空闲（`'0'` = 全部挂起 / 排空）。进程退出时删除自己的文件。

**检查**（`CheckDevice`）：NVML 列出卡上的计算进程、图形进程与 MPS 客户端（`nvmlDeviceGetMPSComputeRunningProcesses_v3`），逐个分类（每个 pid 的分类缓存 200 ms）：

| 分类 | 判定 | 何时阻止脉冲 |
|---|---|---|
| 自己 | pid = 本进程 | 从不 |
| 本进程所在 MPS 服务器 | 本进程是 MPS 客户端，且对方是 `nvidia-cuda-mps-server` | 从不（它承载我们的共享上下文） |
| 0：XSched 租户 | 有租户文件、无 `.lv3` | 从不 |
| 1：外来进程 | 无租户文件 | `block`：总是；`fence`（默认）：图形进程，或**本进程所在 MPS 服务器的客户端**（K-107）；`allow`：从不 |
| 2：Level-3 对等进程 | 有 `.lv3` 文件 | 本进程也有 Level-3、未设 `XSCHED_SM120_LV3_PEERS=allow`、对方活跃（`.lv3` 字节非 `'0'`），且双方不是同一 MPS 服务器的客户端 |

显示 GPU（`KERNEL_EXEC_TIMEOUT != 0`）上若 NVML 不可用，保守地视为有外来进程。

**模式**（`XSCHED_SM120_FOREIGN_CTX`）：

- 未设置 / `fence`（**12-03 起默认**，需驻留栅栏开）：外来**计算**进程存在时继续发脉冲，依赖驻留栅栏 + 心跳门控（§3.4、§3.6）；外来图形进程与同一 MPS 服务器的非 XSched 客户端仍阻止脉冲。
- `block`：恢复 DEF-40 行为，任何外来进程在卡上就不发脉冲。
- `allow`：图形进程旁也发脉冲（桌面验证用；持续 GL 负载下需心跳门控，K-87）。

**同步检查与轮询**：后台线程每 `XSCHED_SM120_FOREIGN_POLL_MS`（100 ms）轮询一次；是否在每次脉冲前同步查询一次（约 6 µs @ 5080、约 30–50 µs @ 5060）由 `XSCHED_SM120_FOREIGN_SYNC_CHECK` 决定，未设置时：`fence` 模式下用轮询缓存（K-105，外来计算进程由栅栏保护），**但本进程是 MPS 客户端时保持同步检查**（同一服务器的原生客户端与我们共享上下文，新客户端出现的窗口只剩检查到 BAR0 写之间的几微秒）；`block` / `allow` 模式下同步检查。

**MPS 例外的来由**（K-107）：`fence` 成为默认后，v39 的 `SYN-mps-lv3`（两个 Level-3 MPS 客户端 + 一个原生 MPS 客户端）在 MPS 服务器上出现 Xid 109；修复后 v40 2 / 2、v42 通过，0 Xid。

**跨进程脉冲串行化**（DEF-38，原有）：同一 GPU 上所有 XSched 进程的陷入操作经 `/dev/shm/xsched-sm120/<pci>.pulse` 上的 `flock` 串行（`XSCHED_SM120_HOST_PULSE_GATE`、`_MS`）。

### 3.8 延迟提交的 arena（N2，`EnsureArenaPool` / `EnsureArenaBackedLocked`）

**问题**：arena 按流最大需求提前分配（每个 vLLM LP 进程 160–228 MiB），在 vLLM 剖析显存、确定 KV 容量之前就已占用，使 KV 容量变小、批次组成改变（§2.10）。

**原理**：用 CUDA VMM 把“地址”与“物理内存”分开。

1. 第一次需要 arena 时 `cuMemAddressReserve` 预留一段虚拟地址（默认 32 GiB，`XSCHED_SM120_ARENA_RESERVE_GB`），**arena 地址从此不变**——布局、内核到 arena 的映射、陷入处理程序都不用改；只记录所需的最大字节数 `arena_need_`。
2. **挂起被武装时**（`ArmPreemptLocked` 写 cmd 之前）若已映射的字节 < 需求，按分配粒度 `cuMemCreate` → `cuMemMap` → `cuMemSetAccess` 补足（`arena_chunks_` 记录每段句柄）；提交失败则这次挂起不发脉冲、退为 Level-1 边界（安全），最多警告 3 次。
3. 空闲裁剪（MEM-1）改为释放物理内存、保留预留地址；析构时解除映射、释放、`cuMemAddressFree`。
4. **空闲释放**（第二轮 P2-a，**R2-35 起默认关闭**）：设置 `XSCHED_SM120_ARENA_IDLE_RELEASE_MS`（例如 2000）后，流在这段时间内未被武装挂起、也没有在途工作时，释放物理内存（本流同步时，或同一 context 其他流恢复时以 `try_lock` 扫描）。审查发现恢复窗口缺陷，已修复，但长时间挂起后紧接兄弟流挂起的场景仍会出现 Xid 109，所以默认关闭；计数 `XSm120ArenaIdleReleases`。vLLM 中有 arena 的流每次 HP 请求都会被挂起，arena 属于工作集，不受影响（R2-17）。

`XSCHED_SM120_ARENA_LAZY`（**12-03 起默认 1**）；0 恢复提前分配。显存统计 `XSm120MemStats(&ctrl, &arena, &retired, &streams)`。arena 仍会在第一次挂起时提交（约 160–228 MiB），但那已在 vLLM 定好 KV 之后。后续可让同一 context 的流共享 arena（需全局槽位分配）。

### 3.9 批量抢占（D3）

**问题**：调度器一次操作挂起同一 context 的多个 Level-3 队列时，原来每个队列各自走一遍“栅栏 + 脉冲 + 排空”，串行进行。

**原理**：脉冲本来就是全卡广播；同一 context 的多个流若都已武装（cmd 写好），**一个脉冲**就能同时驱逐它们。

**实现**：

- `xsched::preempt::SuspendBatch`（`xsched/preempt/include/xsched/preempt/hal/suspend_batch.h`、`src/hal/suspend_batch.cpp`）：HAL 可注册 `Begin` / `End` 钩子的通用接口，preempt 库不依赖 CUDA。
- 调度执行器（`xsched/preempt/src/sched/executor.cpp`）：一次操作要挂起多个队列（`suspended_cnt > 1`）且不是同步式挂起（`kQueueSuspendFlagSyncHwQueue`，那时每个队列必须先变空闲）时，用 `SuspendBatch::Begin()` / `End()` 包住挂起循环。
- SM120 HAL（`namespace batch`）：线程局部深度 `t_depth`；`Interrupt` / `Deactivate` 中 `batch::Defer(stream, mode)` 把挂起记入全局待办（带线程 id；同一流重复挂起保留最新模式）；`End()` 把本线程的待办**按引擎（CUDA context）分组**，每组调用 `Sm120StreamContext::PreemptBatch`；队列在同步 / 恢复前调用 `batch::FlushIfPending` 先冲刷自己的待办；流销毁时 `batch::Forget`。
- `PreemptBatch`：取引擎脉冲互斥与主机级锁，`WaitOtherRestoresLocked(nullptr)`，逐个 `ArmPreemptLocked`（stage 52 = 已武装、等批量脉冲），然后**一次**保持 + 栅栏 + 脉冲，再逐个 `ConfirmPreemptLocked`。只有一个成员、跨引擎或上下文脉冲门控关闭时退回逐个 `PreemptStream`。
- 开关 `XSCHED_SM120_BATCH_PREEMPT`（**12-03 起默认 1**）；统计 `XSm120BatchStats(&ops, &streams)`；测试用 `XSm120SuspendBatchBegin/End`。

**效果**（K-45）：4 个忙队列组挂起 P50 378 → 216 µs、P99 575 → 239 µs，脉冲约 1 / 3.5；经调度器的 HP 延迟 P50 158 → 136 µs、P99 239 → 182 µs；v39 默认开后 group / sched p99 0.17 / 0.19 ms。vLLM LP 每次挂起只有一个忙流，不触发、无副作用（K-48）。

### 3.10 计算抢占模式控制（`sm120_ctxsw_mode.{h,cpp}`）

`XSm120GetComputePreemptMode(ctx)` / `XSm120SetComputePreemptMode(ctx, mode)`：从 cuxtra 为每个 context 保存的模块（`CudaKernelModule::GetKMod`，布局 `{ctx, ctl_fd, uvm_fd, hClient, hSubdevice, hTsg, hChannel}`，经 `rm_ctx_probe` 在 580 / 595 上核对）取 libcuda 的 RM 句柄，直接对 `/dev/nvidiactl` 发 RM control：`GET_CTXSW_MODES`（channel 句柄）读 `cilpPreemptMode`，`SET_CTXSW_PREEMPTION_MODE`（TSG 句柄）设置 WFI / CTA / CILP。`XSCHED_SM120_LV3_CTXSW_MODE=cta|wfi|cilp` 时 Level-3 队列创建时对其 context 设置一次（`ApplyLv3CtxswModeOnce`），默认不改。用途与限制见 §2.3。

### 3.11 内核名单路由到 Level-1（`XSCHED_SM120_LV1_KERNELS`）

`cuda_queue.cpp` 的 `Lv1NameFiltered(CUfunction)`：逗号分隔的内核名子串，命中者（`cuFuncGetName` 结果包含任一子串，按 `CUfunction` 缓存）走 Level-1 边界（路由统计 `lv1_name`，`kRouteLv1NameFilter`）。用途：对 Level-3 下有问题的内核的逃生开关；按内核族二分定位问题（7B 诊断与 K-77 定位都用它完成，`_` 可匹配全部内核）。

### 3.12 测试开关与诊断

| 开关 / 导出 | 作用 | 用于 |
|---|---|---|
| `XSCHED_SM120_TEST_NO_INTERRUPT=1` | 内核照常插桩、走 Level-3 队列，但挂起从不抢占（等 Level-1 边界） | 区分“插桩的静态影响”与“抢占的影响”（7B 诊断，K-62） |
| `XSCHED_SM120_TEST_NO_PULSE=1` | 写 cmd（新 CTA 在 Guardian 处排空），但不发 BAR0 脉冲 | 区分“陷入”与“排空”（K-62、K-110 隔离） |
| `XSm120TestNoopPulse2(ctx, fenced)` | 不写 cmd 的无操作脉冲（可选栅栏 + 保持） | DEF-27 机理分解（K-20、K-27、K-30） |
| `XSCHED_SM120_PULSE_LOG=<前缀>` | 记录每次脉冲前后的 CLOCK_REALTIME 与**脉冲期间经 BAR0 读到的 GPU PTIMER**（`FireBar0PulseTimed` 读 `NV_PTIMER_TIME_1/0`，经 BAR0 代理时为 0），退出时写 `<前缀>.<pid>`（`before after ptimer`） | A3 对齐（§4） |
| `XSCHED_SM120_EVICT_STATS=1` | 每次确认挂起后多读一次控制头，累计 Mode 5 驱逐 / Guardian 排空 / Mode 1 退出的 CTA 数；与 `PULSE_LOG` 同开时逐轮写 `<前缀>.<pid>.rounds`（`ptimer evicted drained`）；导出 `XSm120EvictStats(&rounds, &evicted, &drained, &mode1, &rounds_with_evictions)` | K-109、K-112 |
| 洞穴地址日志 | `EmitStaticHandler` 后打印 `pid N cave VAs ...`（9 个洞穴的地址） | MPS 下比较各客户端的处理程序（`mps_cave_probe_rd.py`） |
| `XSm120StageStats` | 各挂起阶段累计耗时与次数 | 挂起延迟构成（K-19、K-42） |
| `XSm120FenceSettles` / `XSm120FenceResettles` / `XSm120HeartbeatStats` | 栅栏延迟 / 复查 / 心跳门控放行与超时次数 | 门控验证 |
| `XSm120MemStats` | 控制块 / arena / 已退役 arena 字节与流数 | N2 |
| `XSm120BatchStats` | 批量次数与批量覆盖的流数 | D3 |
| `XSm120Pulses` / `XSm120RecoveryPulses` | 脉冲与恢复脉冲次数 | 通用 |

`FireBar0PulseTimed`（`sm120_bar0_proxy.h`）在置位与撤销之间读 `NV_PTIMER_TIME_0`（原有的非 PRI 刷新读），并在前后各读一次 `NV_PTIMER_TIME_1`，按低位回绕关系拼成 64 位时间；只在脉冲日志开启时使用（多两次非 posted 读），不改变 D10 安全法则（置位期间不读 PGRAPH PRI 寄存器）。


### 3.13 只排空（第二轮 P1-a：硬件 mbarrier / TMA 内核）

**问题**：使用硬件 mbarrier（SASS `SYNCS.*`）的内核——典型是 TMA 批量拷贝流水线（`UBLKCP`）——其在途拷贝与 mbarrier 事务计数无法随 Mode 5 现场保存，原来一律走 Level-1 边界：挂起要等整个内核跑完。本栈上 cuDNN 融合注意力前向（`SDPBackend.CUDNN_ATTENTION`）就是这样的内核（R2-07、R2-10），将来的 FlashAttention-3/4、CUTLASS 3.x 也是。

**关键观察**（R2-01）：Entry Guardian 在 `cmd != 0` 时一律把新 CTA 排空（`state = 2`、`entry_dec = 2`、认领 `active_kernel_idx`），而陷入处理程序的分发器只对 `cmd` 为 6（恢复）、1（Mode 1）、5（Mode 5）动作，其余值一律 NO-OP RTT；恢复波次用 `cmd & 1` 区分恢复与驱逐。所以一个新的奇数命令字 **`cmd = 3`** 天然就是“只排空、不驱逐”：没开始的 CTA 在入口退出，运行中的 warp 即使被别人（同 context 的其他流、其他进程）的脉冲打到也原样返回。

**实现**：

- `Sm120PreemptMode::kDrainOnly`、`kCmdDrainOnly = 3`。`ArmPreemptLocked` 对它不提交 arena、不做租户检查（不发脉冲，碰不到别人），写 `cmd = 3`；`PreemptStream` 不取上下文 / 主机级脉冲锁（只写本流控制头，R2-04），不启动保持内核、不做栅栏、不发脉冲；`ConfirmPreemptLocked` 只等运行中的 CTA 跑完，不发恢复脉冲；`PreemptBatch` 只在批量中有非只排空成员时才发脉冲。恢复由 `PrepareRestore` 写 `cmd = 6`（非 `kEarlyExit` 的模式都映射为 Mode 5 恢复；没有 B 状态时等同重放）：已完成的 CTA（state 0）在入口跳过，排空的 CTA（state 2）重跑并在启动时把自己的状态清零（R2-25 更正：此前写作 Mode 1 重放 `cmd = 2`）。
- Guardian（`sm120_guardian.cpp`）：原来对 mbarrier 内核完全不插桩（R2-02）；只排空开启时照常前置 Guardian（它在内核自身代码之前运行，只用入口寄存器与 0 号屏障，不触碰 mbarrier / TMA 状态），记录仍标 `has_hw_mbarrier`。
- **例外：cluster launch control 内核不走只排空**（R2-25）。内核里有 `UGETNEXTWORKID`（`clusterlaunchcontrol.try_cancel`，低 12 位 `0x3ca`）时，Guardian 不插桩，路由 `lv1_clc` 到 Level-1 边界（`XSCHED_SM120_CLC_DRAIN=1` 恢复只排空，仅供实验）。原因：运行中的 CTA 会取消尚未启动的 CTA、接手它的 tile。重放时被取消的 C 状态 CTA 从不启动，其状态项不会被清零；之后同一流上另一个非幂等内核的重放，会把这些编号上已完成的 CTA 再跑一遍（5080：FP8 rowwise + 对端 3 / 360 错）。这类内核是持久化的，只排空本来也没有时延收益。
  - **防御**（R2-27）：恢复波次结束后，新辅助内核 `sm120_cond_clear_ctas` 在 cmd 仍为 6 / 2 时清零 CTA 状态项，消除任何来源的陈旧项（默认开，5080 回归、时延与 vLLM 不变）。但 CLC 内核走只排空还有另一种与陈旧状态无关的失败（同一进程每次重放都错），所以这类内核仍必须走 Level-1。
  - **直接证据**（R2-26）：新诊断 `XSm120DebugStaleCtaStates` 检查“流空闲时 CTA 状态项全为零”这一不变量。旧行为约 25% 的运行留下陈旧项（最多 2,704 个），伴随 FP8 40 / 40 或对端 61 / 61 全错；修复后，以及 cuDNN 只排空、mbar + Mode 5 混合下都为零。回归项 `SYN-fp8-clc-peer`、`SYN-cudnn-drain-peer`（`--stale-scan`）。
- 队列（`cuda_queue.cpp`）：路由 `lv3_drain`（`kRouteLv3DrainOnly`），命令标志 `CudaKernelCommand::drain_only`；`SelectSm120Mode` 对它返回 `kDrainOnly`，Level-2 的 Deactivate 同样不用 Mode 1。**在途保护**：挂起模式按最后提交的内核选择，但同一流中更早的只排空内核可能仍在运行（流内按序执行）——每次发射只排空内核后记录一个事件，事件未完成时（`DrainOnlyInFlight()`）整个挂起按只排空处理，防止排在其后的普通内核选中 Mode 5 而驱逐仍在运行的 mbarrier 内核。
- 开关 `XSCHED_SM120_MBARRIER_DRAIN`（默认 1；0 = 恢复 Level-1 边界）；计数 `XSm120DrainOnlyRounds()`。

**代价与边界**：挂起时延 = 运行中 CTA 的剩余时间（而不是整个内核）；单 CTA 就跑满整个内核的 persistent 内核得不到好处。Cluster 内核不能直接套用（同一 cluster 的 CTA 可能做出不同决定而挂死，R2-09），仍走 Level-1。

**生产内核**（R2-10、R2-23、R2-25）：本栈用到 mbarrier / TMA 的有 cuDNN 融合注意力（前向，只排空）和 FP8 rowwise `_scaled_mm`（CUTLASS sm120 warp-specialized，用 `setmaxnreg` 与 cluster launch control 的动态持久化内核）。后者只排空时挂起时延约等于内核剩余时间（5060 p50 9.4 → 8.7 ms），并且在对端队列造成部分排空时会出错（R2-25），所以改走 Level-1 边界（`lv1_clc`）。

**效果**（R2-03、R2-07、R2-11）：自写 mbarrier + TMA 非幂等内核（20 ms）同步挂起 p50 12–14 → 1.2 ms（5060 / 5080 一致；32 波时 0.43–0.49 ms）；cuDNN 融合注意力（15 ms）p50 9.4 → 0.36–0.39 ms（约 24–26×）；两卡合计约 700 次挂起（含混合流、被同 context 另一队列的脉冲打中）0 错、0 Xid。

### 3.14 切出即只排空（第二轮 P1-b）

**观察**（K-112）：挂起开始时本 context 不驻留（栅栏要等）的轮次，脉冲几乎驱逐不到 CTA（约 11%）——待发 CTA 本来就会在 Guardian 处排空；这些轮次却要付心跳门控（约 50–60 µs）与一次全卡脉冲的代价与风险。

**实现**：`ResidencyFence(allow_skip = true)` 在栅栏等过 ≥ `XSCHED_SM120_FENCE_SETTLE_MIN_US`（20 µs）时直接返回 `kFenceSkipPulse`，调用方（`PreemptStream`、`PreemptBatch`）跳过门控与脉冲，只靠排空完成挂起（cmd 仍是 1 / 5：运行中的 CTA 若被其他脉冲打到仍按原模式处理）。恢复脉冲路径（`ConfirmPreemptLocked` 停滞时）不跳过。开关 `XSCHED_SM120_SWITCHED_DRAIN`（默认 1）；计数 `XSm120SwitchedSkips()`。

**效果**（R2-05、R2-06、R2-12）：5060 上有受害者时脉冲减少约 93–97%（4096³ GEMM 2,238 → 70、解码形状 GEMM 4,323 → 118、DEF-27 竞态测试 9,826 → 683）；5080 上 4096³ GEMM 5,024 → 905（有驱逐的轮次 773 → 772：省掉的正是不驱逐的脉冲）、解码形状 GEMM 6,359 → 34、竞态测试 10,242 → 0；同步挂起 p50 / p90 / p99 与吞吐不变，0 错、0 Xid。受控跨进程场景（GLB 就绪门控：HP 等 LP 挂起完成才发射）中 LP 挂起时仍驻留，脉冲照常（vLLM 3B 2,922 次），Mode 5 驱逐照常使用。附带好处：有外来 context 时不再有“脉冲紧跟切入”（K-77 窗口），每次脉冲的跨 context 残余风险按同比例下降。无外来 context 时栅栏立即完成，行为不变（单租户仍是 Mode 5 驱逐）。

### 3.15 饥饿保护：按头部内核年龄判定、只等头部内核（第二轮）

**问题**（R2-19）：原 OBS-23 保护在队列的 `Interrupt()` 里统计“挂起时最后提交的内核不变”的连续次数，超过 8 次就让这次挂起不抢占，在 Level-1 边界等待——也就是等完**全部**在途工作。最后提交的内核在在途队列末尾，所以只要在途队列深（8 个 40 ms 内核），即使 Mode 5 一直保存进度、内核在前进，每第 9 次挂起也要等几百毫秒（5060：空闲对端 p99 322 ms，繁忙对端 538 ms）。

**判定**（`Sm120StreamContext::StarvedLocked`，在武装时用刚读到的控制头）：
1. 控制头里是恢复命令（6 / 2）且 `active_kernel_idx` 非零，表示上一轮被抢占的**设备端头部内核**还没完成。恢复后的清零核（排在头部内核重发之后）会把 cmd 和 `active_kernel_idx` 清掉，所以“仍是同一个头部内核”就等于“自首次被抢占以来没完成”。
2. 同一头部内核连续 ≥ `XSCHED_SM120_STARVATION_LIMIT`（8）次挂起、且距首次发现 ≥ `XSCHED_SM120_STARVATION_MS`（200）ms 仍未完成，就触发：这次挂起不写 cmd、不发脉冲（`ArmPreemptLocked` 返回 false），计数 `XSm120StarvationFallbacks`。
3. 不按 CTA 级进展判定，因为它会放过 K-109 的准活锁：每轮都有少量 CTA 完成，但 4096³ GEMM 10 s 只完成 14 次迭代。

**回退**（`CudaQueueLv3Trap::Interrupt`）：恢复时在头部内核和清零核之后记录事件 `head_event_`（`RecordHeadEvent`）。触发后等待该事件（上限 `XSCHED_SM120_STARVATION_HEAD_WAIT_MS`，默认 2000），然后对剩余在途工作照常抢占（再调一次 `PreemptStream`）。所以 HP 只多等头部内核的剩余部分，而不是全部在途工作。该值设为 0 时，回退为旧式的等全部在途；批量挂起（D3）路径触发时也是等全部在途。旧保护保留为 `XSCHED_SM120_STARVATION_LEGACY=1`。

**效果**（5060，`FOREIGN_CTX=allow`，全部逐位正确、0 Xid；完整对照见 `rd_round2_20261203/KNOWLEDGE.md` R2-19）：

| 场景 | 旧保护 | 新保护（默认） |
|---|---|---|
| 40 ms 内核 × 8 在途，空闲对端，30 s | 828 次挂起，p99 322 ms | 11,419 次，p99 22 ms，0 次回退 |
| 同上，繁忙对端 | 619 次，p99 538 ms | 5,447 次，p99 31 ms，35 次回退 |
| K-109：4096³ GEMM + 时间片受害者，10 s | 182 次迭代，p99 27.2 ms | 19 次迭代，p99 2.9 ms，最大 10 ms |
| 强制 Mode 1（每次挂起丢弃 CTA 进度，真饥饿） | — | 每约 200 ms 完成一个头部内核 |

**5080 验证**（v50，R2-22，quick 回归 + 专项 144 / 144、0 Xid）：40 ms × 8 在途空闲对端 p99 319 ms → **156 µs**（58,495 次挂起，0 次回退）；繁忙对端 553 → 29.9 ms；2 ms 繁忙对端 26.5 → 3.0 ms；K-109（`fence` 默认）8.8 → 2.0 ms；OBS-23 测试 26.9 s 通过（旧保护 3.1 s）；vLLM 3B TTFT 3.0 ms 不变。按 CTA 级进展判定的那一版在 5080 上 OBS-23 测试超时（R2-21），已否决。

**保证与取舍**：每个 LP 队列每 T ms 最多让 HP 等一次“头部内核的剩余部分”；LP 在任何挂起节奏下每约 T ms 至少完成一个内核。在病态的高频挂起下（每 1–2 ms 一次、持续不断），LP 吞吐明显低于旧保护，旧保护的高吞吐正是靠频繁让 HP 等完全部在途工作换来的。需要 LP 吞吐的部署可以调小 T，或恢复旧行为。但扫描显示（R2-22，只等头部内核）：T = 100 / 50 ms 只让 LP 吞吐提高 2–3 倍，HP p99 却变差，T = 50 ms 时单租户长内核开始误判。所以饥饿保护只负责 LP 的**活性**，LP 的份额应交给调度策略层。

**长 CTA 的挂起尾延迟**（R2-20）：40 ms 长 CTA 单租户约 1% 的挂起需要约 22 ms，与饥饿保护无关。原因是这一轮脉冲没打到全部 warp（例如 warp 正在 trap 处理程序里恢复现场），补发脉冲要等 15 ms 无进展才发。缩短这个等待能降尾延迟（1 ms 时 p99 7.6 ms），但补发脉冲会占 10% 的轮次，而且 5060 上出现过 1 次 Xid 109，所以默认值不变。5080（无显示）上同一测试 p99 只有 151 µs，所以这条尾巴来自桌面卡上一直在分时的图形 context。

---

## 4. A3 观测工具链：非注入 FECS 读取器与时钟对齐

目的：在硬件时间线上直接回答“每次脉冲落在哪个 context 的驻留期间、离别的 context 离开多久、挂起慢的时候 GR 在做什么”。nsys 会注入并改变陷入行为（§2.8），所以自己写不注入的读取器。

### 4.1 FECS 读取器（`xsched/test/sm120_v2/eval/probes/fecs_reader_rd.c`）

纯 C、裸 RM ioctl，需要 root；不向 GPU 写任何东西，也不触碰其他进程。步骤：

| 步骤 | 调用 | 说明 / 走通前踩过的坑 |
|---|---|---|
| 1 | 打开 `/dev/nvidiactl` 与 `/dev/nvidia<minor>`；`NV_ESC_REGISTER_FD`（201）把设备 fd 关联到控制 fd | |
| 2 | `NV_ESC_RM_ALLOC`（`0x2b`）：根客户端 `NV01_ROOT_CLIENT 0x41` → 设备 `NV01_DEVICE_0 0x80` → 子设备 `NV20_SUBDEVICE_0 0x2080` | 自己的 RM 客户端，与 libcuda 无关 |
| 3 | 两块后备内存：`NV01_MEMORY_SYSTEM 0x3e`（`NV_MEMORY_ALLOCATION_PARAMS`，`attr2 = PROTECTION_USER_READ_ONLY`）：4 KiB 头 + 65,536 × 32 B 记录 | 非内核客户端的事件缓冲区要求后备内存“用户只读”。用户虚拟地址的 OS 描述符内存（`0x71`）**不能**用：经通用 alloc 返回 `NOT_SUPPORTED`，经旧的 `NV_ESC_RM_ALLOC_MEMORY` 可建但 RM 拒绝 CPU 映射（只有 dma-buf 文件句柄类型允许） |
| 4 | `NV_ESC_RM_MAP_MEMORY`（`0x4e`，`nv_ioctl_nvos33_parameters_with_fd`，`ACCESS_READ_ONLY`）+ `mmap(PROT_READ)` | 系统内存的映射上下文属于**控制设备**，必须用新开的 `/dev/nvidiactl` fd，用 GPU 设备 fd 会 `INVALID_ARGUMENT` |
| 5 | `NV_ESC_RM_ALLOC`：事件缓冲区 `NV_EVENT_BUFFER 0x90cd`（父对象为客户端；`recordSize = 32`、`recordCount = 65536`、`hSubDevice`、`hBufferHeader` / `hRecordBuffer`） | RM 以内部客户端把两块内存映射到内核侧供写入 |
| 6 | `NV_ESC_RM_CONTROL`（`0x2a`）：`NV_EVENT_BUFFER_CTRL_CMD_ENABLE_EVENTS 0x90cd0101`（`enable=1`、`KEEP_NEWEST`） | 不使能则 `eventBufferAdd` 直接丢弃 |
| 7 | `NV2080_CTRL_CMD_GR_FECS_BIND_EVTBUF_FOR_UID_V2 0x20801238`（`recordSize = 24`、`levelOfDetail = FULL`、`bAllUsers = 1`） | RM 对非内核客户端降为 SIMPLE；V2 记录带 MIG 实例号 |
| 8 | 循环：`NV_EVENT_BUFFER_CTRL_CMD_FLUSH 0x90cd0104` → 读头部 `recordPut` → 解析 `[cursor, put)` 的记录（8 B 记录头 + 24 B FECS V2 记录）→ 休眠 `--flush-us` | 用 `seqno` 检查丢失；`KEEP_NEWEST` 下自己维护读游标 |
| 9 | 退出：`NV_ESC_RM_FREE` 释放根客户端（连带全部对象） | |

参数：`--seconds`、`--flush-us`（默认 200；0 = 只靠 RM 的 30 Hz 定时器）、`--csv`（`tag,pid,context_id,seqno,gpu_ts_ns,host_rt_ns`）、`--pid`、`--stop-file`（文件出现即停止）、`--minor`。输出每个 (pid, context_id) 的切入 / 切出次数、驻留总时长与时间片分布。实测：flush 每次 4–12 µs；3 s 空闲桌面 464 条记录、0 序号缺口、0 丢失；两卡驱动（580.95.05、595.99.02）均可绑定。

### 4.2 时钟对齐

- `probes/gtcal_rd.cu`：1 线程内核把 `%globaltimer` 持续写到主机映射内存，主机用两次 `clock_gettime(CLOCK_REALTIME)` 夹住每次读取，保留夹逼 < 1.5 µs 的样本，输出偏移中位数与散布（约 2 µs）。用来核实 `%globaltimer` 与 FECS 时间戳是同一时钟。
- **最终方案**：引擎在脉冲时经 BAR0 直接读 PTIMER（§3.12），脉冲时间本身就在 GPU 时钟上；每次脉冲同时给出一个 (REALTIME, PTIMER) 样本，主机侧的其他时间（同步挂起的开始 / 结束）按最近一次脉冲的偏移换算。这样不受 5080 上 PTIMER − REALTIME 偏移跳变的影响。

### 4.3 实验与分析（`xsched/test/sm120_v2/eval/a3_pulse_residency_rd.py`）

流程：gtcal 校准 → 启动读取器（`--flush-us 200 --csv`）→ 运行 `test_foreign_ctx_p35.py`（Level-3 施加方 + 原生受害者；环境 `XSCHED_SM120_PULSE_LOG`、`A3_SUSP_LOG`，可加 `--env K=V`、`--agg-args`）→ 停止读取器 → 再校准 → 分析。`--keep DIR` 保留原始数据，`--analyze DIR` 只重新分析。分析输出：

- 每次脉冲落在：自己的 context 驻留期间 / 别的 context 驻留期间 / 无人驻留；距自己切入、距别的进程 context 离开 GR 的分布；
- 慢挂起（> 2 ms）期间自己 / 其他 context / 空闲所占比例；
- 逐轮驱逐与“挂起开始时是否驻留”“脉冲距切入多久”的交叉表（需 `XSCHED_SM120_EVICT_STATS=1`）。

### 4.4 主要结论（详见 §2.5、§2.7）

| 平台 | 脉冲 | 落在自己 context 上 | 落在别的 context 上 | 距别的 context 离开 GR |
|---|---|---|---|---|
| 5060（桌面 + 受害者，15 s） | 3,974 | 100% | 0 | 最少 40.7 µs、p1 90.9 µs；0 次 < 20 µs |
| 5060（BAR0 PTIMER，10 s） | 2,602 | 100% | 0 | 最少 39.0 µs、p1 88.6 µs |
| 5080（受害者，20 s，v42） | 6,384 | 100% | 0 | 最少 36.4 µs、p1 93.9 µs |

---

## 5. 测试与诊断工具清单

均在 `xsched/test/sm120_v2/eval/`（root 运行的项目在 5080 上经守护运行器 `p3_guarded_run.sh`：每项前要求 GPU 空闲，运行中出现他人作业即停止）。

| 工具 | 验证什么 | 主要参数 |
|---|---|---|
| `test_ctxsw_race_p35.py` + `kernels/ctxsw_race.cu` | DEF-27：LP 高频挂起 / 恢复 + 忙对端，逐位检查 | `--mode alu\|smem\|mem`、`--peer-mode busy`、`--lp-ctxsw-mode`、`--lp-action noop\|noop-fenced\|noop-held`、`--lp-force-mode1`；输出 `LP_STAGES` |
| `test_foreign_ctx_p35.py` | 原生受害者 + Level-3 施加方：受害者是否被打中、**施加方自身是否正确**（K-77）、同步挂起时延、驱逐统计 | `--agg-linear`、`--agg-shapes "M,K,N;..."`、`--no-victim`、`--victim-only`、`--gap-us`、`--hold-us` |
| `test_multiqueue_lv3_p35.py` | 同进程多个 Level-3 队列（非幂等混沌递推，12 个检查点）；批量抢占 A/B；两进程对等 | `--queues`、`--procs`、`--preempt independent\|group\|sched`、`--level 1\|3`；打印 `STRESS_START` |
| `test_mps_lv3_p35.py` | MPS：两个 Level-3 客户端 + 一个原生客户端（回归项 `SYN-mps-lv3`） | `--steps` |
| `test_mps_fault_rd.py` | MPS 故障注入：在 A 的 Level-3 压测阶段 SIGKILL，B 须正确完成、服务器须仍可用 | `--a-kind lv3\|lv1\|native`、`--b-level`、`--rounds`、`--kill-after` |
| `mps_cave_probe_rd.py` | 无 MPS / MPS 下两个客户端修补的洞穴地址、MPS 下保持内核是否关闭 | — |
| `test_rf_threshold_rd.py` + `kernels/rfprobe.cu` | DEF-34：按寄存器数与几何扫描是否被快速陷入 | 几何列表 |
| `bench_vllm_mp_p35.py` | 两个不改代码的 vLLM 进程端到端（HP 0.5B / LP 3B 或 7B-AWQ） | `--tag`、`--lp-kv-blocks`、`--foreign-busy`、`--mps`、`--hp-level 1\|3`；记录脉冲、批量、Xid、KV、显存、错批明细 |
| `a3_pulse_residency_rd.py` | A3 脉冲落点与挂起归因（§4.3） | `--reader`、`--gtcal`、`--env`、`--agg-args`、`--keep`、`--analyze` |
| `probes/fecs_reader_rd.c`、`probes/gtcal_rd.cu` | §4.1、§4.2 | — |
| `probes/rm_ctx_probe.cu` | 本进程 context 的 RM 状态：模式读写、驻留查询、控制写入路径测量、调试器挂起探查（钩住 `ioctl` 记录 libcuda 的 RM 句柄） | 子命令 |
| `probes/ctxsw_timeline.py`、`ctxsw_failure_timeline.py` | 解析 nsys 导出的上下文切换事件（注意 §2.8 的局限） | — |

回归：quick 套件（SYN 24、S1 45、S4 6、S7 58，共 133 项）+ 本轮专项，`regress_p3.py summarize` 汇总。

---

## 6. 环境变量与导出函数参考（本轮新增 / 变更）

本轮之前的变量见 [`SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md`](SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md) §11（已同步本表）。

| 变量 | 默认 | 作用 | 条目 |
|---|---|---|---|
| `XSCHED_SM120_CE_2ROW` | 1 | 小控制写入用 2 行 2D 拷贝，走拷贝引擎；0 = 线性拷贝 | §3.2 |
| `XSCHED_SM120_PRECISE_WAIT` | 1 | 挂起路径的短等待用自旋让步；0 = `sleep_for` | §3.3 |
| `XSCHED_SM120_RESIDENCY_FENCE` | 1 | 每次脉冲前的驻留栅栏；0 关闭（`fence` 模式随之失效） | §3.4 |
| `XSCHED_SM120_PULSE_HOLD` | 未设置 = 开（MPS 客户端默认关） | 保持内核；显式 1 / 0 强制开 / 关 | §3.5 |
| `XSCHED_SM120_HOLD_MAX_US` | 20000 | 保持内核自旋上限（`%globaltimer` 计时） | §3.5 |
| `XSCHED_SM120_HEARTBEAT_GATE` | 1 | 心跳门控 | §3.6 |
| `XSCHED_SM120_HEARTBEAT_TIMEOUT_US` | 3000 | 等不到连续心跳时的超时 | §3.6 |
| `XSCHED_SM120_FENCE_SETTLE_US` | 50 | 心跳连续驻留要求，也是回退路径的延迟；0 = 不门控（测试用，会重现 K-77） | §3.6 |
| `XSCHED_SM120_FENCE_SETTLE_MIN_US` | 20 | 栅栏等待超过此值才视为“刚被切回” | §3.6 |
| `XSCHED_SM120_FENCE_RECHECK` | 1 | 回退路径中延迟后复查一次栅栏 | §3.6 |
| `XSCHED_SM120_FOREIGN_CTX` | **未设置 = `fence`**（原 `block`） | `fence` / `block` / `allow` | §3.7 |
| `XSCHED_SM120_FOREIGN_SYNC_CHECK` | 未设置：`fence` 下用缓存（MPS 客户端仍同步），其他模式同步 | 每次脉冲前同步查询 NVML | §3.7 |
| `XSCHED_SM120_ARENA_LAZY` | **1**（新增） | 延迟提交 arena；0 = 提前分配 | §3.8 |
| `XSCHED_SM120_ARENA_RESERVE_GB` | 32 | arena 预留的虚拟地址大小 | §3.8 |
| `XSCHED_SM120_BATCH_PREEMPT` | **1**（新增） | 批量抢占 | §3.9 |
| `XSCHED_SM120_LV3_CTXSW_MODE` | 未设置（不改） | `cta` / `wfi` / `cilp` | §3.10 |
| `XSCHED_SM120_LV1_KERNELS` | 空 | 内核名子串名单，命中者走 Level-1 边界 | §3.11 |
| `XSCHED_SM120_TEST_NO_INTERRUPT` / `_TEST_NO_PULSE` | 0 | 测试：从不抢占 / 不发脉冲 | §3.12 |
| `XSCHED_SM120_PULSE_LOG` | 未设置 | 脉冲日志（含 BAR0 PTIMER） | §3.12 |
| `XSCHED_SM120_EVICT_STATS` | 0 | 驱逐统计（逐轮记录） | §3.12 |
| `XSCHED_SM120_MBARRIER_DRAIN` | **1**（第二轮） | 硬件 mbarrier / TMA 内核只排空；0 = Level-1 边界 | §3.13 |
| `XSCHED_SM120_RESTORE_CLEAR_CTAS` | 1（第二轮） | 恢复波次后（cmd 仍为 6 / 2 时）清零 CTA 状态项，防止未启动的 C 状态 CTA 留下陈旧项；0 = 关闭 | §3.13 |
| `XSCHED_SM120_SETTLED_RESTORE_GUARD_US` | **-1**（R2-37 起默认关闭） | 单流 context 中上次恢复在读控制头时已完成：挂起前只等这么久 + 一次检查（否则 30 + 轮询 + 30 µs）；< 0 = 关闭 | §3.1 |
| `XSCHED_SM120_CLC_DRAIN` | 0（第二轮） | 1 = cluster launch control（`UGETNEXTWORKID`）内核也走只排空（实验用，会重现 R2-25）；默认走 Level-1 边界（路由 `lv1_clc`） | §3.13 |
| `XSCHED_SM120_ARENA_IDLE_RELEASE_MS` | **0**（R2-35 起默认关闭） | 设为例如 2000 时，空闲流释放 arena 物理内存（可选）；长时间挂起后紧接兄弟流挂起的场景会出现 Xid 109 | §3.8 |
| `XSCHED_SM120_SWITCHED_DRAIN` | **1**（第二轮） | 挂起开始时本 context 不驻留（栅栏等过 ≥ 20 µs）就不发脉冲、只排空；0 = 门控后发脉冲 | §3.14 |
| `XSCHED_SM120_STARVATION_LIMIT` | 8 | 饥饿保护：同一设备端头部内核未完成的最少挂起次数；0 = 关闭（第二轮改义） | §3.15 |
| `XSCHED_SM120_STARVATION_MS` | 200（第二轮） | 饥饿保护：同一头部内核自首次被抢占起的最短时长 | §3.15 |
| `XSCHED_SM120_STARVATION_HEAD_WAIT_MS` | 2000（第二轮） | 触发时等头部内核完成的上限；0 = 旧式等全部在途 | §3.15 |
| `XSCHED_SM120_STARVATION_LEGACY` | 0（第二轮） | 1 = 旧 OBS-23 保护（最后提交的内核连续 8 次挂起 → 等全部在途） | §3.15 |
| `XSCHED_SM120_L3_MODE=tsg` | — | 论文 TSG 方式（原有，本轮作为基线评测） | §2.12 |

新增导出（libhalcuda）：`XSm120GetComputePreemptMode`、`XSm120SetComputePreemptMode`、`XSm120StageStats`、`XSm120TestNoopPulse` / `XSm120TestNoopPulse2`（测试）、`XSm120SuspendBatchBegin` / `End`、`XSm120BatchStats`、`XSm120FenceSettles`、`XSm120FenceResettles`、`XSm120HeartbeatStats`、`XSm120MemStats`、`XSm120EvictStats`；第二轮：`XSm120DrainOnlyRounds`、`XSm120SwitchedSkips`、`XSm120ArenaIdleReleases`、`XSm120StarvationFallbacks`、`XSm120DebugStaleCtaStates` / `XSm120DebugVerifyCode`（诊断）、`XSm120SettledRestoreFast`。libpreempt：`xsched::preempt::SuspendBatch`。

---

## 7. 验证结果汇总

### 7.1 正确性与安全

| 项目 | 结果 | 条目 |
|---|---|---|
| quick 回归（SYN 24、S1 45、S4 6、S7 58）+ 本轮专项，最终默认（v42） | **141 / 141**，0 Xid | — |
| DEF-27 挂起路径（忙对端） | 两卡默认配置累计约 58 万次脉冲 0 失败（单侧 95% 上界约 5×10⁻⁶ / 脉冲；11-29 基线约 2.85×10⁻⁴） | K-44、K-85、K-91 |
| K-77 微基准（WMMA 形状 + 外来忙受害者） | 修复前每 45 s 5–12 个错误 GEMM；修复后 0（5080 约 4.3 万次脉冲、5060 约 12.9 万次） | K-78、K-86 |
| vLLM 3B `fence` + 外来忙进程 | 修复后 0 / 220 批（修复前 2–8% 批次损坏）；外来进程 0 / 约 19 万次 GEMM 错 | K-78、K-81、K-86 |
| vLLM 3B 关就绪门控 + 强制 Level-3 | 修复后 0 / 1,512 批（修复前约 0.5%）；就绪门控仍作为默认保持开启 | K-81 |
| 受害者安全（同卡原生计算进程） | 带栅栏 10 次运行、约 10 万次挂起 0 受害；v39 / v42 外来测试 0 错 | K-32、K-36 |
| 桌面（5060，持续 GL 负载，`allow` + 心跳门控） | 约 37 分钟、约 40 万次脉冲 0 Xid | K-82、K-87 |
| 两个 Level-3 vLLM 进程（无轮换） | `allow` 0 / 1,787 批；默认对等规则 1 / 3,003 批（孤立单提示翻转）；0 Xid | K-101、K-104 |
| MPS：vLLM 双进程、两个 Level-3 客户端、原生客户端 | 逐位正确、0 Xid；`SYN-mps-lv3` 通过（K-107 修复后） | K-88、K-89、K-107 |
| MPS 故障注入（杀死 Level-3 客户端） | 修复后默认 40 / 40 无连带、0 Xid（修复前约 12%） | K-110 |
| 7B-AWQ 自动 KV（延迟 arena） | 与原生逐位一致（KV 预算 1.86 vs 1.87 GiB） | K-96、K-100 |
| DEF-34 几何 | 两卡、新旧构建均快速陷入、结果正确 | K-83、K-90 |
| 第二轮：mbarrier / TMA 内核只排空（自写内核、cuDNN 注意力、混合流、被他人脉冲打中） | 两卡约 700 次挂起 0 错、0 Xid | R2-03、R2-08、R2-11 |
| 第二轮新默认：quick 回归 + 21 项专项（含 vLLM 默认 / 外来忙 / 两个 Level-3 / MPS、MPS 故障注入） | **154 / 154**，0 Xid | R2-13 |
| 第二轮新默认浸泡（两个 Level-3 进程 CTA / 默认、WMMA + 受害者、vLLM 外来忙 800 请求、纯 Mode 5 与混合占空比 4 × 300 s） | 约 120 万次挂起、约 46 万次脉冲 0 错、0 Xid | R2-14、R2-15 |

### 7.2 时延与性能

| 项目 | 结果 | 条目 |
|---|---|---|
| 单 context、无对端挂起 P50 | 约 255 → 164–179 µs → **137–142 µs**（第二轮：`fence` 默认下用缓存的租户检查） | K-41、K-86、R2-15 |
| 对端忙时挂起 P50 | 1,544–1,567 → 1,254（CE 写入 + 栅栏）→ 1,311 µs（心跳门控） | K-41、K-86 |
| 每个挂起 / 恢复周期主机侧等待（对端忙） | 约 8.3 → 1.2 ms；40 s 内完成的挂起 +70% | K-43 |
| 4 队列组挂起（批量） | P50 378 → 216 µs，P99 575 → 239 µs | K-45 |
| vLLM 3B（HP 0.5B Level-1，LP 3B Level-3） | HP TTFT 3.0 ms（Level-1 6.9 ms）、E2E P99 30.2 ms（Level-1 39.9 ms），LP 吞吐约 93% | K-47 |
| vLLM 7B-AWQ | HP TTFT 3.0–3.1 ms（Level-1 8.0、原生 6.2–6.4 ms）、E2E P50 30.1 ms（Level-1 47.4、原生 67.4 ms），LP 吞吐约 90% | K-65、K-100 |
| vLLM 3B + 外来忙进程（`fence` 默认） | HP TTFT p50 6.1 ms、E2E p50 53.2 ms（无外来进程 3.0 / 29.9 ms；差别主要是外来进程的时间片），200 / 200 逐位正确 | v39 |
| 多租户时 Mode 5 驱逐 | 5080：单租户 79% 的轮次、有外来 context 时约 15% | K-109、K-112 |
| mbarrier / TMA 内核同步挂起（第二轮） | 自写内核 12–14 → 1.2 ms；cuDNN 融合注意力 9.4 → 0.36 ms | R2-11 |
| 有外来 context 时的脉冲数（第二轮） | −82 – −100%，时延不变 | R2-12 |

---

## 8. 部署建议

| 场景 | 建议配置 | 依据 |
|---|---|---|
| 单进程多流 | 默认 | — |
| 多进程，全部受 XSched 管理 | 默认：GLB 就绪门控开；一个 Level-3 进程 + 其余 Level-1 最稳；也可以多个 Level-3 进程（`XSCHED_SM120_LV3_PEERS=allow`，HP 自身插桩使其 E2E 约 47 ms，HP 用 Level-1 时约 30 ms） | K-47、K-101、K-104 |
| 卡上有非 XSched **计算**进程 | 默认（`fence`）：受害者 0 影响、LP 自身正确；注意此时挂起主要靠排空，时延约为“等自己的时间片” | K-78、K-105、K-109 |
| 卡上有**图形**进程（桌面） | 默认扣住脉冲（Level-1 语义）；需要时 `allow`（心跳门控下持续 GL 负载 37 分钟 0 Xid） | K-82、K-87 |
| MPS | 默认即可：多个 Level-3 客户端可共处一个服务器；MPS 客户端自动关闭保持内核；同一服务器的非 XSched 客户端自动视为外来 | K-88、K-107、K-110 |
| 一个进程有多个忙的 Level-3 队列 | 默认（批量已开） | K-45 |
| 跨进程（非 MPS）、LP 进程只有一个忙流 | 可选 `XSCHED_SM120_L3_MODE=tsg`（论文 TSG 方式，无陷入），HP 延迟与 Mode 5 相当 | K-93、K-97 |
| Level-3 context 内有不被驱逐的并发流 | 可选 `XSCHED_SM120_LV3_CTXSW_MODE=cta`（正确性样本不足） | K-30、K-35 |
| vLLM 端到端逐位比较（评测） | 用 `--lp-kv-blocks` 固定 KV 容量并在同一容量下生成参考（延迟 arena 默认后自动 KV 也可） | K-63、K-96 |
| 负载含 mbarrier / TMA 内核（如 cuDNN 融合注意力） | 默认（只排空）；若怀疑某内核在只排空下有问题，`XSCHED_SM120_MBARRIER_DRAIN=0` 退回 Level-1 | R2-07、R2-11 |
| 某个内核在 Level-3 下有问题 | `XSCHED_SM120_LV1_KERNELS=<名字子串>` 把它路由到 Level-1 | K-59 |

---

## 9. 未解决的问题与后续方向

| 问题 / 方向 | 现状 | 建议 |
|---|---|---|
| K-77 的确切硬件机理（切入后最初几微秒哪部分状态未就绪） | 条件已识别、已规避，A3 给出时序证据 | 需要 FE_ACK 级 FECS 标签或厂商资料。权限判定只有一行（CPU 侧 RM `fecs_event_list.c` 的 `bSelectLOD = bKernel`，R2-43），自建模块可放开；用户已有条件地授权（可恢复，且 5080 上没有其他用户和任务），方案见第二轮总结 §9.2 |
| cmd 在本 context 切出期间武装时，切回后为何几乎没有可驱逐的在途 CTA | **已解释（R2-18）**：切回后恢复的 warp 可以正常驱逐（长 CTA 时驱逐率与单租户相同）；短 CTA 时是挂起时本 context 没有在途 CTA | 结案 |
| DEF-27 的精确机理（为何“时间片开始后约 200 µs”的脉冲致命） | 触发条件已消除 | 同上 |
| 同一 context 中不被驱逐的流的“陷入后返回”残余风险（约 1.7×10⁻⁵ / 脉冲） | 批量抢占按比例降低暴露；CTA 模式可消除但样本不足 | 更大样本验证 CTA 模式 |
| arena 显存（每流 160–228 MiB） | 延迟提交后不影响 KV 预算 | 同一 context 的流共享 arena（全局槽位分配） |
| mbarrier / TMA、Cluster、协作内核 | **mbarrier / TMA 已改为只排空**（第二轮，§3.13）；cluster launch control 的动态持久化内核（如 FP8 rowwise `_scaled_mm`）不能部分排空（R2-25），走 Level-1 边界；Cluster 不能直接套用（同一 cluster 会分裂而挂死），且调研的约 40 种算子无一使用 cluster；协作内核只排空无收益 | Cluster 需要按 launch 的 CAS 共识 Guardian（约 1–2 周）；持久化内核需要 tile 调度器配合 |
| 极大网格恢复成本（每次挂起 +2–4 ms / 百万 CTA） | 饥饿保护保证活性 | “只重发未完成部分”通用形态不可行：较小网格会改变 gridDim，grid-stride 循环会算错，而 gridDim 是常量 bank 操作数、无法逐点改写；只对不读 gridDim 的一维内核可行（R2-24） |
| 饥饿保护的 HP / LP 取舍 | 第二轮改为按头部内核年龄判定 + 只等头部内核（§3.15）：HP 尾延迟有界，LP 活性有保证；病态高频挂起下 LP 吞吐低于旧保护 | 按工作负载调 `XSCHED_SM120_STARVATION_MS`；可考虑按 LP 实际份额自适应 |
| 恢复波次后未启动的 C 状态 CTA 留下陈旧状态项 | **已加防御**：头部内核重放后由 `sm120_cond_clear_ctas` 有条件地清零（cmd 仍为 6 / 2 时才清，`XSCHED_SM120_RESTORE_CLEAR_CTAS`，默认 1；R2-27） | 结案 |
| CLC 内核只排空时的第二种失败模式（同一进程每次重放都错，与陈旧状态无关） | 默认走 Level-1 已规避；排查排除了对端脉冲、控制头卡死、陈旧状态、代码重叠、常量 bank 冲突、输入被改写、插桩代码被改写、代码布局；失败进程进入持久性的上下文级损坏（销毁 XQueue 后原生重算仍错），根因在用户态检查范围之外（R2-28） | 这类内核只能在内核边界挂起 |
| 驱逐时间（单租户挂起的最大一段） | 约 23 µs 固定 + 约 1.6 µs × 每 SM 驻留 warp 数（R2-34）；我们的保存洞穴已是独立存储序列，统一寄存器保存也已排除（R2-33），每个 warp 的开销最可能在驱动自带的 trap 处理程序序言 / 尾声 | 当前机制下已接近下限 |
| 桌面卡上长 CTA（数毫秒以上）约 1% 挂起的约 22 ms 尾延迟 | 图形 context 分时导致脉冲落空，要等补发的 15 ms 停滞阈值；5080（无显示）上 p99 151 µs；缩短阈值会增加脉冲，桌面卡上出现过 Xid 109（R2-20） | 只对“恢复中被脉冲”的轮次做定向补发 |
| 图展平 CPU 代价（约 5%） | 可接受 | 实例化时插桩（约 2 周），优先级低 |
| 多租户挂起时延（约等于等自己的时间片） | 机制固有；第二轮“切出即只排空”去掉了这类挂起中 82–100% 的脉冲而时延不变 | 跨进程可考虑 TSG 方式 |
| 同 context 共享 arena | 空闲释放已实现但默认关闭（R2-35）；vLLM 中 arena 是工作集（3B 160 MiB），共享可再省约 100 MiB 但与批量抢占冲突，暂缓 | 见 `rd_round2_20261203/P2_分析与取舍.md` |

---

## 10. 文档与记录索引

| 位置 | 内容 |
|---|---|
| 本文 | 本轮主参考：知识、机制、工具、变量、结果、部署 |
| [`../SM120_后续研发方向与详细规划_ZH.md`](../SM120_后续研发方向与详细规划_ZH.md) | 本轮的规划（目标、阶段、验收标准） |
| [`../rd_followup_20261202/README.md`](../rd_followup_20261202/README.md) | 本轮执行记录目录索引 |
| [`../rd_followup_20261202/00_阶段规划与状态.md`](../rd_followup_20261202/00_阶段规划与状态.md) | 每个规划项的状态与结论 |
| [`../rd_followup_20261202/KNOWLEDGE.md`](../rd_followup_20261202/KNOWLEDGE.md) | K-01 – K-112：按时间记录的知识与事实（含撤销 / 更正） |
| [`../rd_followup_20261202/JOURNAL.md`](../rd_followup_20261202/JOURNAL.md) | 按时间的工作日志 |
| `../rd_followup_20261202/{A,B,C,D,F,A3}_*.md` | 阶段报告：观测与基线、DEF-27 机理与修复、只作用于自己 context 的触发、挂起延迟与批量、覆盖面可行性、A3 |
| [`../rd_followup_20261202/S_本轮总结与部署建议.md`](../rd_followup_20261202/S_本轮总结与部署建议.md) | 本轮总结 |
| [`SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md`](SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md) §2.4 后 | 能力评估的 12-03 更新 |
| [`SM120_V2_PHASE3_DEFECT_LEDGER_ZH.md`](SM120_V2_PHASE3_DEFECT_LEDGER_ZH.md) §10.15 | 缺陷台账的本轮条目 |
| [`../rd_round2_20261203/`](../rd_round2_20261203/) | 第二轮记录：规划与状态、知识 R2-01 – R2-xx、日志、P2 分析与取舍 |
| `rd_followup_20261202/evidence/`、`rd_round2_20261203/evidence/` | 原始日志与测量数据（已脱敏；只保存在开发机，不入库，关键数字已转录到上述文档） |
