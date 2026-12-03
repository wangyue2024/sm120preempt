# SM120 Level-3 第二轮技术全记录：问题、机理、设计原理与发现

> **本文是什么**：第二轮研发（2026-12-03 12:50 – 12-04 03:40 CST）的完整技术记录。每个问题都按同一条线索写：它是怎么出现的，背后的硬件或软件机理是什么，试过哪些思路（包括走错的），最后的设计为什么是这个样子，代码怎么实现，用什么数据验证，还剩下什么局限。读完本文，不需要翻原始日志，就能理解第二轮做的每一个决定。
>
> **和其他文档的关系**：
> - `S_第二轮总结与部署建议.md` 是给部署者看的结论版；
> - `KNOWLEDGE.md`（R2-01 – R2-43）是按时间顺序记下的原始知识条目，数据最全；
> - `JOURNAL.md` 是工作日志（开头有真实时间对照表）；
> - 主参考 `../doc/SM120_V2_LEVEL3_RD_FOLLOWUP_MECHANISMS_ZH.md` 按机制组织，覆盖第一轮和第二轮；
> - 本文按**问题**组织，把上述材料串成完整的叙述，并补充设计原理、代码细节和方法论。
>
> **最终代码**：`8830ebd`（之后只改测试与文档，已推送到 `origin/phase3-def20-production-testing`）。
>
> **仅用于学术用途。**

---

## 目录

- 第 0 部分　阅读说明
  - 0.1 证据等级标注
  - 0.2 编号体系
  - 0.3 术语表
  - 0.4 实验平台
- 第 1 部分　背景：Level-3 透明抢占是怎样工作的
  - 1.1 要解决的总问题
  - 1.2 三个抢占层级
  - 1.3 插桩：Entry Guardian 与陷入处理程序
  - 1.4 控制块 ABI：控制头与 CTA 状态项
  - 1.5 命令字与 CTA 状态
  - 1.6 脉冲：BAR0 全卡陷入
  - 1.7 Mode 5 与 Mode 1：一次完整的挂起与恢复
  - 1.8 第一轮建立的挂起路径
  - 1.9 恢复路径与清零核
  - 1.10 arena、批量抢占与租户守卫
  - 1.11 第二轮的起点与规划
- 第 2 部分　问题与解决（14 个专题）
  - 专题 1　只排空：让 TMA / mbarrier 内核可以抢占（P1-a）
  - 专题 2　切出即只排空：多租户时少发脉冲（P1-b）
  - 专题 3　Level-3 arena 显存：共享、空闲释放与一个审查发现的缺陷（P2-a）
  - 专题 4　饥饿保护：从“最后提交的内核”到“设备端头部内核”（P3-b、P3-k）
  - 专题 5　多租户时“切回后驱逐不到 CTA”的机理（P3-a）
  - 专题 6　桌面卡上长 CTA 的挂起尾延迟（P3-c）
  - 专题 7　Blackwell cluster launch control：只排空下的正确性缺陷（P3-f、P3-g、P3-h）
  - 专题 8　挂起时延：分解、一次失败的优化与时延模型（P3-i）
  - 专题 9　源码审查：测试覆盖不到的问题（R2-35、R2-36）
  - 专题 10　实验方法学：无效对照、二分定位与逐位比较（P3-j）
  - 专题 11　覆盖面调研与暂缓项：cluster 内核、超大网格（P2-c、P2-d、P3-e）
  - 专题 12　最终验证：回归、浸泡与跨卡复核
  - 专题 13　内核级 FECS 标签：K-77 / DEF-27 硬件机理的下一步（P3-d）
  - 专题 14　模型架构通用性：已准备的第三轮测试（P4-a）
- 第 3 部分　设计原理与方法论
  - 3.1 设计原则
  - 3.2 方法论
  - 3.3 我们曾经错在哪里：更正记录
- 第 4 部分　现状与参考
  - 4.1 默认配置与环境变量
  - 4.2 诊断接口与计数器
  - 4.3 测试工具
  - 4.4 挂起时延预算
  - 4.5 开放问题
  - 4.6 证据与时间线

---

## 第 0 部分　阅读说明

### 0.1 证据等级标注

本文沿用知识条目的标注，读者可以据此判断一个结论有多可靠：

| 标注 | 含义 | 可靠程度 |
|---|---|---|
| 【实测】 | 在 GPU 上做实验得到的数据 | 最可靠；结论的适用范围以实验条件为限 |
| 【代码】 | 从源码（XSched 或开源驱动）直接读出的事实 | 可靠；行为仍以运行结果为准 |
| 【只读检查】 | 在机器上查询配置得到的事实（不改动任何东西） | 可靠，但只代表检查那一刻 |
| 【审查】 | 源码审查发现的问题 | 需要实测或反向对照确认严重程度 |
| 【推断】 | 由实测和代码推理得出，没有直接观察 | 需要谨慎；本文会说明推理依据 |
| 【分析】 | 可行性或工作量分析 | 只是判断，没有实验 |

### 0.2 编号体系

| 编号 | 含义 | 出处 |
|---|---|---|
| R2-01 – R2-43 | 第二轮知识条目 | `KNOWLEDGE.md` |
| K-xx、H-xx | 第一轮知识条目与工作假设 | `../rd_followup_20261202/KNOWLEDGE.md` |
| DEF-xx、OBS-xx | 缺陷台账与观察项 | `../doc/SM120_V2_PHASE3_DEFECT_LEDGER_ZH.md` |
| P1-a … P4-a | 第二轮规划中的任务 | `00_规划与状态.md` |
| v40 – v72 | 5080 上的一次运行（守护运行器的一个计划） | `evidence/`（本地保存，不入库） |
| stage N | 挂起路径中的阶段号（`SetStage(N)`） | `sm120_trap_engine.cpp` |

### 0.3 术语表

| 术语 | 含义 |
|---|---|
| HP / LP | 高优先级 / 低优先级任务。典型场景：HP 是在线推理请求，LP 是批处理、评测或训练 |
| XQueue | XSched 对一条 CUDA 流的抽象，调度器通过它挂起 / 恢复任务 |
| Level-1 / 2 / 3 | XSched 的抢占层级：在内核边界停止提交 / 可以撤销已提交但未运行的命令 / 在内核执行中途抢占（详见第 1 部分 1.2 节） |
| SM120 | Blackwell 消费卡（RTX 50 系）的计算能力 sm_120 |
| CTA | 线程块（cooperative thread array）；一个内核由很多 CTA 组成，每个 CTA 在一个 SM 上运行 |
| warp | 32 个线程一组，SM 的调度单位 |
| SASS | GPU 的机器指令（PTX 编译后的结果） |
| Entry Guardian（Guardian） | 插在每个内核入口的一段 SASS（80 个 16 字节槽位），CTA 开始执行用户代码之前先读控制头，决定继续、退出还是恢复 |
| 陷入处理程序（trap handler） | 驱动自带的 trap 处理程序；XSched 在其中的 9 个“代码洞”（cave）里写入自己的保存 / 恢复代码 |
| 脉冲（pulse） | 通过 BAR0 寄存器让 GPU 上所有正在运行的 warp 同时陷入（trap）的操作 |
| cmd（命令字） | 控制头里的 32 位字，告诉 Guardian 和处理程序本轮该做什么（详见第 1 部分 1.5 节） |
| 驱逐（evict） | Mode 5：被脉冲打中的 warp 把寄存器、共享内存等现场保存到 arena，然后退出 |
| 排空（drain） | Guardian 让尚未开始的 CTA 在入口直接退出，并记下“需要重跑” |
| 恢复波次（restore wave） | 恢复时重新发射被抢占的内核：已完成的 CTA 在入口跳过，排空的 CTA 重跑，被驱逐的 CTA 从 arena 读回现场继续 |
| arena | 每条流的设备内存区，存放被驱逐 CTA 的现场 |
| 控制头（control header） | 每条流一个的 80 字节控制块，后面跟着 CTA 状态项数组（详见第 1 部分 1.4 节） |
| 头部内核（head kernel） | 流中最早一个尚未完成的内核，也就是 GPU 上正在执行的那一个（流内按序执行） |
| context | CUDA context，一个进程在 GPU 上的执行环境；不同 context 在 GR 引擎上按时间片轮流驻留 |
| 驻留（resident） | 某个 context 此刻占据 GR 引擎、它的 warp 正在 SM 上运行 |
| GR / FECS | GPU 的图形与计算引擎 / 负责上下文切换的前端微控制器 |
| 驻留栅栏（residency fence） | 一次 4 字节的小拷贝，只在本 context 驻留时才会完成，用来确认“本 context 现在在 GR 上” |
| 保持内核（hold kernel） | 1 个 CTA 的小内核，在脉冲前后让本 context 保持忙碌，并写心跳计数 |
| 心跳门控（heartbeat gate） | 主机观察保持内核的心跳，确认本 context 已连续驻留至少 50 µs 才发脉冲 |
| 外来 context | 同一张卡上不受 XSched 管理的进程（例如别人的训练任务、桌面图形进程） |
| GLB | XSched 的全局调度器（`XSCHED_SCHEDULER=GLB`），跨进程调度 |
| MPS | NVIDIA 多进程服务，多个进程共享一个硬件 context |
| CLC | Blackwell 的 cluster launch control：运行中的 CTA 可以取消尚未启动的 CTA 并接手它的工作（详见专题 7） |
| Xid | NVIDIA 驱动报告的 GPU 错误编号。本文常见：Xid 109（上下文切换超时）、Xid 31（MMU 故障）、Xid 43（GPU 停止处理） |
| 逐位正确 | 抢占后的输出与不抢占时的输出完全一致（每一位都相同），是本项目的正确性标准 |

### 0.4 实验平台

| 项目 | RTX 5060（本地） | RTX 5080（共享服务器） |
|---|---|---|
| 芯片 / SM 数 | GB206 / 30 | GB203 / 84 |
| 用途 | 桌面显卡（Wayland），同时驱动显示 | 无显示，多用户共享（NVIDIA 与 IPADS 共有） |
| 驱动 | 595.99.02 | 580.95.05（开源内核模块，DKMS 安装） |
| 运行规程 | 允许单队列测试；不做高频多队列压测（2026-11-27 曾冻结桌面） | 守护运行器 `p3_guarded_run.sh`：每项测试前确认没有其他用户的 GPU 进程，运行中出现则只停止本测试的进程组 |
| 软件栈 | PyTorch 2.11、cuDNN 9.19、CUDA 12.9 | 测试环境 `~/.venv_sm120`（CUDA 12.9）；vLLM 环境为 vLLM 0.34.0 + PyTorch 2.14（cu130） |

所有实验都只涉及本人的测试进程；共享服务器上从未按模式批量终止进程，只按确切 PID 终止自己的进程。

---

## 第 1 部分　背景：Level-3 透明抢占是怎样工作的

这一部分回顾第二轮工作所依赖的机制。第二轮的每一个改动，都是在这些机制的某个环节上做文章；不理解它们，就无法理解为什么“只排空”几乎免费、为什么 CLC 内核会出错、为什么缩短一个 30 µs 的等待会让模型算错。更完整的基础设计见 `../doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md` 与 `../doc/SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md`。

### 1.1 要解决的总问题

一张 GPU 上同时跑高优先级任务（HP，例如在线推理）和低优先级任务（LP，例如批处理）。HP 请求到达时，希望 GPU 立刻为它服务，而不是等 LP 正在运行的内核跑完；LP 被挂起后，之后要能从断点继续，结果与没有被打断时**逐位相同**。整个过程对应用透明：不修改 PyTorch、vLLM 等应用代码，也不需要内核作者配合。

难点在于 GPU 内核一旦开始执行，就没有“暂停”接口：

- 一个大内核可能运行几十毫秒，等它结束（内核边界抢占）意味着 HP 要等几十毫秒；
- 很多内核是**非幂等**的（例如 `x += y`），不能简单地杀掉再从头重跑；
- 消费级显卡上，NVIDIA 没有开放计算抢占（CILP）的可控接口给普通进程用于这一目的。

### 1.2 三个抢占层级

| 层级 | 做法 | 挂起时延 | 适用 |
|---|---|---|---|
| Level-1 | 停止向 GPU 提交新命令，等已提交的命令全部完成 | 已提交工作的总时长（可能几十到几百毫秒） | 所有内核 |
| Level-2 | 在 Level-1 基础上，撤销已提交但还没开始运行的命令 | 当前正在运行的内核的剩余时间 | 所有内核 |
| **Level-3** | 在内核运行中途停下来：没开始的 CTA 不再启动，正在运行的 CTA 保存现场后退出 | 约 0.1 ms（单租户） | 能插桩的内核 |

本项目在 SM120 上实现 Level-3。它的核心是两件事：**每个内核入口的 Entry Guardian**（决定没开始的 CTA 还要不要跑），和**通过脉冲触发的陷入**（让正在运行的 warp 停下来保存现场）。

### 1.3 插桩：Entry Guardian 与陷入处理程序

**Entry Guardian**：XSched 在内核第一次发射前，把内核的 SASS 复制一份，在入口前面加上 80 个槽位（每槽 16 字节）的 Guardian，再把发射入口指向插桩后的副本。每个 CTA 开始执行时，先运行 Guardian：

1. 读本流控制头的 `cmd`；
2. 若 `cmd == 0`（正常运行）：直接进入用户代码；
3. 若 `cmd != 0`（正在挂起）：本 CTA 不执行用户代码，在自己的 CTA 状态项里记下“已排空，需要重跑”（状态 2，Mode 1 时为 1），并以 `active_kernel_idx = my_idx` 认领“本流当前被抢占的内核是我”，然后退出；
4. 若处于恢复波次：按自己 CTA 状态项的值决定——已完成（0）则直接退出，排空过（2）则清零状态后重跑，被驱逐过（5）则进入恢复路径读回现场。

Guardian 在用户代码之前运行，只用入口时的寄存器和 0 号屏障，不碰任何用户状态（共享内存、mbarrier、TMA 都还没被用户代码初始化）。这一点在专题 1 里很关键。【代码】`sm120_guardian.cpp` 槽 12–43、59–79。

**陷入处理程序**：SM120 的 trap 指令会让 warp 跳进驱动自带的 trap 处理程序。XSched 在处理程序的空白区写入 9 个代码洞（cave）。其中 Cave 1 是分发器（`c1_dispatch_guard`）：它读 `cmd`，**只对 6（恢复）、1（Mode 1）、5（Mode 5）这三个值动作**，其余值一律原样返回（NO-OP RTT，即从陷入返回、继续执行用户代码）。Mode 5 下，被打中的 warp 依次保存寄存器（`BuildRegCascadeCave`：按 `SR_REGALLOC` 用 `BRX` 跳进展开的 64 位存储序列，只保存实际分配的寄存器）、统一寄存器、谓词、收敛屏障、共享内存与局部内存到 arena，然后退出。【代码】`sm120_trap_engine.cpp`。

注意：处理程序的**序言和尾声**（每次陷入进出时执行的部分）是驱动自带的，不在 XSched 修补的洞里。专题 8 会看到，这段我们控制不了的代码，正是两件事的关键：时延下限，以及一次失败优化的根因。

### 1.4 控制块 ABI：控制头与 CTA 状态项

每条 Level-3 流有一个控制块（设备内存，主机映射），前 80 字节是控制头，后面是 CTA 状态项数组。【代码】`sm120_trap_engine.h`：

| 偏移 | 字段 | 含义 |
|---|---|---|
| +0x00 | `cmd` | 命令字（第 1 部分 1.5 节） |
| +0x04 | `evicted_slots` | Mode 5 驱逐时原子递增，给每个被驱逐的 CTA 分配 arena 槽号 |
| +0x08 | `active_kernel_idx` | 64 位，被抢占的内核编号（Guardian 认领） |
| +0x10 | `restored_slots` | 恢复完成时递增 |
| +0x14 | `drained_cnt` | 被 Guardian 排空的 CTA 数 |
| +0x18 | `mode1_exit_cnt` | Mode 1 提前退出的数量 |
| +0x1c | `is_restore_wave` | 恢复波次进行中为 1 |
| +0x20 | `arena_va` | arena 设备地址 |
| +0x28 – +0x3f | 槽大小、容量、各区偏移 | arena 布局 |
| +0x40 | `lmem_cap_bytes` | 每线程局部内存容量 |
| +0x44 | `max_ctas` | CTA 状态项容量 |
| +0x48 | `overflow_err` | 槽号越界标志 |
| +0x4c | `trap_inflight` | 当前处在 Cave 1 恢复路径中的 warp 数（cmd == 6 时） |

控制头前 32 字节是“每轮可变状态”，恢复后的清零核用一次 32 字节写入清掉它们。

**CTA 状态项**（每项 16 字节，从控制块 +0x50 开始，按 CTA 编号索引，**按流共享**——同一条流上的不同内核共用这一个数组）：

| 字段 | 含义 |
|---|---|
| `state` | CTA 状态（第 1 部分 1.5 节） |
| `entry_dec` | Guardian 的入口决定 |
| `slot_id` | 被驱逐时的 arena 槽号 |
| `warp_mask` | 驱逐时还活着的 warp（第 w 位为 1 表示 warp w 存活） |

“按流共享、按 CTA 编号索引”这个设计细节，是专题 7 中 CLC 缺陷的根源之一。

### 1.5 命令字与 CTA 状态

| cmd | 名称 | Guardian 对新 CTA | 处理程序对被打中的 warp |
|---|---|---|---|
| 0 | 正常 | 进入用户代码 | NO-OP 返回 |
| 1 | Mode 1 驱逐 | 排空（状态 1） | 提前退出（丢弃进度，之后重跑） |
| 2 | Mode 1 重放 | 按状态：0 跳过，1 / 2 重跑 | NO-OP 返回 |
| **3** | **只排空**（第二轮新增） | 排空（状态 2） | **NO-OP 返回** |
| 5 | Mode 5 驱逐 | 排空（状态 2） | 保存现场到 arena，状态 5，退出 |
| 6 | Mode 5 恢复 | 按状态：0 跳过，2 重跑，5 读回现场 | 恢复路径（Cave 1） |

| 状态值 | 名称 | 含义 |
|---|---|---|
| 0 | A | 已完成（自然结束或已清零） |
| 1 | — | Mode 1 需要重跑 |
| 2 | C | 在入口被排空，还没执行用户代码 |
| 5 | B | 已驱逐，现场保存在 `slot_id` 指向的 arena 槽中 |

恢复波次中，`replay_state_c`（Guardian 槽 69–70）用 `cmd & 1` 区分“恢复”（偶数：6、2）与“驱逐”（奇数：1、5）。【代码】

### 1.6 脉冲：BAR0 全卡陷入

XSched 以 root 身份映射 GPU 的 BAR0 寄存器空间，向 `0x424684` 写入置位、读一次 PTIMER 刷新写入、再撤销——此刻在 SM 上运行的**所有** warp 都会陷入处理程序。

两个根本限制贯穿整个项目：

1. **脉冲不定向**：它不绑定 context，打中的是“此刻驻留在 GR 引擎上的那个 context”的全部 warp。如果此时驻留的是别人的 context，别人的 warp 也会陷入（处理程序发现不是自己的 cmd 会原样返回，但陷入本身在某些时刻会出问题，例如第一轮的 DEF-27、Xid 31）。
2. **处理程序窗口与硬件上下文切换相撞**：warp 处在处理程序中时若发生上下文切换，或在 context 刚被切回的最初几微秒发脉冲，会出问题（第一轮 K-77）。

第一轮的大部分工作（驻留栅栏、保持内核、心跳门控）都是在绕开这两个限制。

### 1.7 Mode 5 与 Mode 1：一次完整的挂起与恢复

**Mode 5（默认）**：

1. 主机把 `cmd` 写成 5；
2. 之后才开始的 CTA 在 Guardian 处被排空（状态 2）；
3. 主机发脉冲，正在运行的 warp 陷入，保存现场到 arena（状态 5），退出；
4. 流变空闲，挂起完成；
5. 恢复时主机把 `cmd` 写成 6，重新发射被抢占的内核：状态 0 的 CTA 跳过，状态 2 的 CTA 清零后从头跑，状态 5 的 CTA 进入 Cave 1 读回现场，从被打断的指令继续（`BPT.TRAP` 原位恢复）；
6. 头部内核重发之后，排一个清零核（`sm120_cond_clear_hdr`）把控制头每轮状态清掉。

**Mode 1（早退 + 重放）**：被打中的 warp 不保存现场，直接退出，之后整个 CTA 重跑。只用于幂等内核，或保存现场不可行的情况。

### 1.8 第一轮建立的挂起路径

`Sm120StreamContext::PreemptStream(mode)` 是挂起的主路径，拆成三段以便批量抢占复用。括号中是 `SetStage` 的阶段号，`XSm120StageStats()` 导出各阶段累计耗时：

```text
PreemptStream(mode)
├─ 锁：引擎脉冲互斥 → 主机级 flock（同卡多进程互斥）→ 等其他队列的恢复完成       stage 1, 2
├─ 流互斥 mu_                                                                    stage 3
├─ ArmPreemptLocked(mode)：脉冲之前的一切准备
│    ├─ 延迟 arena：提交物理内存（失败则不发脉冲，退回 Level-1 边界）
│    ├─ TenantGuard：外来 / 对等 / MPS 检查（不允许则不写 cmd）
│    ├─ 读控制头                                                                 stage 31
│    ├─ 若上一轮 Mode 5 恢复仍在进行：等它完成                                    stage 32
│    ├─ 用拷贝引擎排队控制写入（计数清零、cmd、门控镜像）                          stage 33
│    ├─ 同步控制写入流（约 5 µs）                                                 stage 4
│    └─ 若刚经历恢复：精确等待 30 µs + 轮询 trap_inflight + 30 µs                 stage 5
├─ BeginPulseHold()：启动保持内核                                                stage 50
├─ ResidencyFence()：等本 context 驻留；若等过 ≥ 20 µs，走心跳门控
├─ FireEvictPulse()：发脉冲                                                      stage 51
├─ EndPulseHold(token)：释放保持内核
└─ ConfirmPreemptLocked()：等流排空，停滞时发有界的恢复脉冲（≤ 8 次）              stage 6
```

各环节为什么存在（第一轮结论）：

| 环节 | 解决的问题 | 依据 |
|---|---|---|
| 拷贝引擎控制写入 | 原来的小线性拷贝要等本 context 驻留才执行，cmd 落地时刻不可控，是 DEF-27（Xid 109）的触发条件之一 | K-29 |
| 精确等待 | `sleep_for(30 µs)` 实际约 80 µs（定时器松弛），同样是 DEF-27 的时序条件 | K-22 |
| 保持内核 | 让本 context 在脉冲前后保持忙碌，不在脉冲到达时因空闲而切出；并提供心跳 | H-03′、K-82 |
| 驻留栅栏 | 确认本 context 驻留后再发脉冲，脉冲只落在自己身上 | K-32、K-108 |
| 心跳门控 | 栅栏刚完成时本 context 可能**刚被切回**，此时发脉冲会损坏 WMMA GEMM 现场（K-77）；要求连续驻留 ≥ 50 µs | K-77、K-82、K-111 |

保持内核的 PTX（第二轮 R2-36 修改了其中的比较，见专题 9）：

```text
.entry sm120_hold(p_flag, p_token, p_max_ns)
  t0 = %globaltimer
  loop:
    if ((int32)(*(volatile u32*)p_flag - p_token) >= 0) return   // 主机写入释放令牌
    hb += 1; if (tid == 0) *(volatile u64*)(p_flag + 8) = hb      // 心跳（主机映射内存）
    nanosleep 200
    if (%globaltimer - t0 < p_max_ns) goto loop                   // 时间上限，默认 20 ms
```

### 1.9 恢复路径与清零核

`PrepareRestore` 把 `cmd` 写成 6（所有非 `kEarlyExit` 的模式都映射为 Mode 5 恢复），队列重新发射被抢占的头部内核，之后 `EnqueuePostRestoreClear` 排入清零核。清零核只在 `cmd` 仍为 6 或 2 时才清（如果恢复波次中途又被挂起，cmd 已被改成 1 / 3 / 5，清零就不执行，状态得以保留）。这种“条件清零”的写法，第二轮被复用到 CTA 状态项上（专题 7）。

### 1.10 arena、批量抢占与租户守卫

- **延迟提交的 arena**（第一轮 N2）：用 CUDA VMM 先预留虚拟地址（默认 32 GiB），第一次武装挂起时才提交物理内存。这样 vLLM 在剖析显存、确定 KV 缓存容量时看不到 arena，KV 容量恢复到不用 Level-3 时的水平（7B：0.86 → 1.48 GiB）。
- **批量抢占**（D3）：调度器一次挂起同一 context 的多条流时，先全部武装，再只发一个脉冲。4 队列组挂起 p50 378 → 216 µs。
- **租户守卫**（`TenantGuard`）：检查卡上有没有外来 context、对等的 Level-3 进程、MPS，按规则决定能否发脉冲。默认 `XSCHED_SM120_FOREIGN_CTX=fence`：有外来计算进程时仍可用 Level-3，靠驻留栅栏与心跳门控保证脉冲只落在自己身上。

### 1.11 第二轮的起点与规划

第一轮结束时（12-03 上午）的状态与第二轮的任务：

| 编号 | 第一轮结束时的状态 | 第二轮任务 |
|---|---|---|
| P1-a | 含硬件 mbarrier 的内核（TMA 流水线）完全不插桩，只能在内核边界挂起；cuDNN 融合注意力同步挂起约 9.4 ms | 让这类内核也能中途挂起 |
| P1-b | 有外来 context 时，每次挂起都要走心跳门控并发脉冲，但 A3 观测显示这类挂起大多驱逐不到 CTA | 降低多租户挂起的代价与风险 |
| P2-a | 每条 Level-3 流各自持有 160–228 MiB arena | 降低常驻显存 |
| P2-b | 浸泡样本量有限 | 更长的浸泡、更大的样本 |
| P2-c | cluster 内核只能在内核边界挂起 | 评估 cluster 级排空 |
| P2-d | 极大网格恢复时整网格重发 | 评估只重发未完成部分 |
| P3 | 若干开放问题：切回后驱逐不到 CTA 的机理、饥饿保护的长尾、K-77 的硬件机理…… | 逐个排查 |

第二轮在执行中又发现了规划之外的问题（CLC 缺陷、恢复窗口缺陷、短等待损坏真实模型、实验方法缺陷），本文与规划内的任务一并记录。

---
## 第 2 部分　问题与解决

每个专题的结构：**问题** → **背景与观察** → **探索过程**（含否定的思路）→ **设计与原理** → **实现** → **验证** → **局限与取舍** → **要点**。

---

### 专题 1　只排空：让 TMA / mbarrier 内核可以抢占（P1-a）

#### 1.1 问题

Blackwell / Hopper 时代的高性能内核大量使用**硬件 mbarrier**（SASS `SYNCS.*` 指令）和 **TMA 批量拷贝**（`UBLKCP`、`UTMALDG` 等）：生产者 warp 发起异步的全局内存 → 共享内存拷贝，拷贝完成时由硬件更新 mbarrier 的事务计数（transaction count），消费者 warp 在 mbarrier 上等待相位翻转。

这类内核的现场不能用 Mode 5 保存：

- 在途的 TMA 拷贝是硬件异步操作，陷入时可能还没完成，无法“暂停”再“继续”；
- mbarrier 的相位与事务计数由硬件维护，保存 / 恢复共享内存的字节并不能还原硬件对这些在途事务的记账。

所以原来的代码对含 `SYNCS` 指令的内核**完全不插桩**：`EnsureInstrumented` 直接返回入口不变的记录，并标记 `has_hw_mbarrier = true`，这类内核只能在 Level-1 边界挂起——HP 要等整个内核跑完。【代码】

本栈上这类内核的典型代表是 **cuDNN 融合注意力**（`SDPBackend.CUDNN_ATTENTION`，前向），同步挂起 p50 约 9.4 ms；将来的 FlashAttention-3/4 和 CUTLASS 3.x 内核也都是这种结构。

#### 1.2 关键观察：Guardian 与处理程序的不对称（R2-01）

读 Guardian 和处理程序的代码时发现一个不对称：

| | 对 cmd 的判断 | 动作 |
|---|---|---|
| Entry Guardian | `cmd != 0` | 一律排空新 CTA（状态 2，`cmd == 1` 时状态 1），并认领 `active_kernel_idx` |
| 处理程序分发器（Cave 1） | 只认 6、1、5 | 其余值（包括 2）一律 NO-OP 返回 |

也就是说，只要 `cmd` 是一个**不在 {1, 5, 6} 中的非零值**：

- 还没开始的 CTA 会在入口被排空（因为 `cmd != 0`）；
- 正在运行的 warp 即使被脉冲打到（被同 context 其他流、其他进程的脉冲，或恢复脉冲），处理程序也会让它原样返回（因为 cmd 不是 1 / 5 / 6），不保存、不退出。

这正是“**只排空**”需要的语义：没开始的不再开始，已经在跑的让它跑完。选择 **3** 是因为它是奇数：恢复波次的 `replay_state_c` 用 `cmd & 1` 区分驱逐（奇数）与恢复（偶数），3 会被正确地当作“驱逐类”命令。所以**不需要修改处理程序的任何一条指令**，只需要一个新命令字。【代码】

#### 1.3 第一个坑：只改命令字不够（R2-02）

第一版实现写好 `cmd = 3` 后，挂起时延与 Level-1 完全相同。原因是这类内核根本没插桩：没有 Guardian，`cmd` 没人读。所以必须让 mbarrier 内核也带上 Guardian。

这样做是安全的，理由是 Guardian 的运行时机：它在内核自身代码**之前**运行，只用入口时的寄存器与 0 号屏障。此时用户代码还没初始化任何 mbarrier、还没发起任何 TMA，Guardian 不可能干扰这些状态。插桩后的记录仍标 `has_hw_mbarrier`，供路由使用。【代码 + 实测：未插桩时 cmd = 3 无效果】

#### 1.4 设计：只排空挂起需要什么、不需要什么

只排空的挂起**不发脉冲**，也**不驱逐**任何 warp。由此推出它可以省掉 Mode 5 路径上的大部分步骤：

| Mode 5 路径上的步骤 | 只排空是否需要 | 理由 |
|---|---|---|
| 提交 arena 物理内存 | 不需要 | 没有现场要保存 |
| 租户检查（外来 / 对等 / MPS） | 不需要 | 不发脉冲，碰不到任何人 |
| 引擎脉冲互斥、主机级 flock | 不需要 | 只写本流控制头 |
| 等其他队列的恢复完成 | 不需要 | 同上 |
| 保持内核、驻留栅栏、心跳门控 | 不需要 | 都是为脉冲服务的 |
| 脉冲、恢复脉冲 | 不需要 | — |
| 写 cmd、等流排空 | **需要** | 这就是全部工作 |

去掉锁带来一个附带收益（R2-04）：原来同 context 的多个队列挂起时，一个队列持锁等“运行中的 CTA 跑完”（可能几毫秒），其他队列的挂起要排队。只排空不持锁后，peer 场景 p90 从 11 ms 降到 2.9 ms。【实测】

**恢复**：只排空的轮次恢复时，代码走的是 **cmd 6**（`PrepareRestore` 中所有非 `kEarlyExit` 的模式都映射为 Mode 5 恢复）。因为这一轮没有状态 5 的 CTA，cmd 6 的效果就是：状态 0 的 CTA 在入口跳过，状态 2 的 CTA 清零后重跑——等价于 Mode 1 重放。期间如果有对端脉冲打进来，warp 在 cmd 6 下进入恢复入口，发现自己的状态不是 5，走 NO-OP 复查，同样安全。

> 更正记录：最初的知识条目 R2-01 写的是“恢复走 Mode 1 重放（cmd = 2）”。专题 7 排查 CLC 缺陷时读代码发现实际是 cmd 6（R2-25）。两者在没有状态 5 时行为相同，所以这个错误没有造成问题，但已在所有文档中更正。

#### 1.5 设计：流里还有更早的只排空内核怎么办（在途保护）

挂起模式是按“最后提交的内核”选的：最后一个内核是普通内核就选 Mode 5，是 mbarrier 内核就选只排空。但流内按序执行，GPU 上正在跑的可能是**更早**提交的一个 mbarrier 内核。如果此时按最后一个内核选了 Mode 5、发了脉冲，就会去驱逐正在运行的 mbarrier 内核——这正是不能做的事。

解决办法：每次发射只排空内核后，在流上记录一个事件 `drain_event_`。挂起时如果这个事件还没完成（`DrainOnlyInFlight()`），说明流里还有只排空内核没跑完，**整个挂起按只排空处理**。【代码】`cuda_queue.cpp`：

```cpp
// Round 2 P1-a: the suspension mode is chosen from the last submitted kernel, but an earlier drain-only
// kernel of this stream may still be running (stream order: one kernel at a time, the earliest unfinished).
// Its warps must never be evicted, so while the event recorded after the last drain-only launch is pending
// the whole suspension is drain-only.
bool CudaQueueLv3Trap::DrainOnlyInFlight() const
{
    return drain_event_ != nullptr && Driver::EventQuery(drain_event_) == CUDA_ERROR_NOT_READY;
}
```

这是一个保守的设计：代价是排在 mbarrier 内核之后的普通内核在这段时间里也只能排空，换来的是“永远不会驱逐 mbarrier 内核”的确定保证。

#### 1.6 实现清单

| 位置 | 改动 |
|---|---|
| `sm120_trap_engine.h` | `kCmdDrainOnly = 3`；`Sm120PreemptMode::kDrainOnly` |
| `ArmPreemptLocked` | 只排空时：不更新 `last_arm_us_`、不提交 arena、不做租户检查，写 `cmd = 3`；记 `drain_only_round_` |
| `PreemptStream` | 只排空时不取上下文脉冲互斥和主机级锁，不启动保持内核、不做栅栏、不发脉冲 |
| `ConfirmPreemptLocked` | 只排空时只等运行中的 CTA 跑完，不发恢复脉冲 |
| `PreemptBatch` | 批量中只有存在非只排空成员时才发脉冲 |
| `sm120_guardian.cpp` | `XSCHED_SM120_MBARRIER_DRAIN=1`（默认）时，mbarrier 内核照常插桩 |
| `cuda_queue.cpp` | 路由 `lv3_drain`（`kRouteLv3DrainOnly`）；命令标志 `CudaKernelCommand::drain_only`；`SelectSm120Mode` 对它返回 `kDrainOnly`；Level-2 的 Deactivate 也不用 Mode 1；`DrainOnlyInFlight()` |
| 计数 | `XSm120DrainOnlyRounds()` |

#### 1.7 测试设计

要验证只排空的正确性，测试内核必须同时满足三点：真的用 mbarrier + TMA（否则测的不是目标路径）；**非幂等**（重跑已完成的 CTA 会算错，否则错误重放也能通过）；**多波**（CTA 数远多于 SM 能同时容纳的数量，否则不会有“没开始的 CTA”可排空）。

- `kernels/mbarprobe.cu`：自写内核，SASS 中确认含 `SYNCS.ARRIVE.TRANS64`、`SYNCS.PHASECHK.TRANS64.TRYWAIT`、`UBLKCP.S.G`；每个 CTA 用 TMA 批量拷贝把一段数据搬进共享内存，再非幂等地累加到输出；可调 CTA 时长与波数。
- `test_mbarrier_drain_rd.py`：在 Level-3 队列上反复运行，期间同步挂起 / 恢复，结束后与原生计算逐位比较。选项：
  - `--workload mbar / cudnn-sdpa / fp8-rowwise`：自写内核 / cuDNN 融合注意力 / FP8 rowwise `_scaled_mm`；
  - `--peer`：同一 context 另开一个 Mode 5 队列反复挂起，让它的脉冲打中只排空内核的 warp；
  - `--mixed`：同一条流交替提交 mbarrier 内核和普通非幂等内核；
  - `--unsuspended N`：额外 N 次只被对端脉冲打、自己不挂起的运行；
  - `--stale-scan`：每次挂起 / 恢复并同步后检查 CTA 状态项不变量（专题 7）；
  - 输入快照：开始时把输入与参考答案存到主机，结束时比较，确认输入没被改写；结束时销毁 XQueue 后再原生重算一次。

#### 1.8 验证结果

**5060**（R2-03、R2-07、R2-08）：

| 场景 | Level-1 边界 | 只排空 |
|---|---|---|
| 自写 mbarrier + TMA 内核，20 ms，8 波（CTA 约 2.5 ms） | p50 13–14 ms，max 16–17.5 ms | **p50 1.19 ms**，max 2.67 ms |
| 同上，32 波 | — | p50 0.43 ms，max 0.91 ms |
| 同一流混合普通非幂等内核 | — | p50 1.1 ms |
| cuDNN 融合注意力（bf16，seq 8192，causal，约 15 ms） | p50 9.43 ms，max 12.27 ms | **p50 0.39 ms**，max 0.52 ms（约 24×），30 / 30 逐位一致 |

另外，另一个 Level-3 队列以 Mode 5 脉冲打中只排空内核的 warp，覆盖了三种状态（运行中 cmd 0、只排空中 cmd 3、恢复中 cmd 2），全部 NO-OP 返回。合计 200 次挂起 + 10 次只被打中的运行，0 错、0 Xid。新默认浸泡中 mbarrier 只排空 120 次挂起（含 62 次被同 context 另一队列的脉冲打中）0 错。【实测】

**5080**（R2-11，v45）：

| 场景 | Level-1 边界 | 只排空 |
|---|---|---|
| 自写内核，84 SM，8 波，约 19.6 ms | p50 12.11 ms，max 16.29 ms | **p50 1.25 ms**，max 2.45 ms |
| 32 波 | — | p50 0.49 ms，max 0.65 ms |
| 混合流 | — | p50 1.05 ms |
| cuDNN 融合注意力（15.5 ms） | p50 9.43 ms，max 12.74 ms | **p50 0.364 ms**，max 0.446 ms（约 26×） |

被同 context 另一队列的脉冲打中（99 + 132 次对端挂起、75 + 87 次脉冲）0 错。8 组共 480 次挂起 0 错。peer 组偶有 13–17 ms 的单次最大值（p90 约 2.3 ms），疑为 Python 线程竞争，未细查。【实测】

两卡数据一致：只排空的挂起时延 ≈ **在途 CTA 的剩余时间**，与 CTA 长度成正比（8 波 → 32 波，CTA 变短，时延从约 1.2 ms 降到约 0.45 ms）。

#### 1.9 哪些生产内核受益（R2-10、R2-23）

在 Level-3 队列上运行常见 PyTorch 算子并读路由统计：

- **推理侧**：flash / mem-efficient SDPA、bf16 / fp16 / fp8 GEMM、layer_norm、softmax、sort 都是普通可陷入内核（`lv3_killable`）；**cuDNN 融合注意力前向是 mbarrier / TMA 内核**，现在走只排空。
- **训练侧**：conv2d（3×3 / 1×1、NHWC、bf16 / fp16、前向与反向）、batchnorm2d、linear 前向 + 反向、flash SDPA 前向 + 反向都是可陷入内核（少量 `lv1_short_cta`）；cuDNN SDPA 前向 + 反向中只有前向的 1 个内核是 mbarrier。
- **FP8 rowwise `_scaled_mm`** 也是 TMA / mbarrier 内核，自动走只排空，但它是持久化内核，只排空没有时延收益，后来还发现会出错（专题 7）。

结论：在当前栈（PyTorch 2.11 / cuDNN 9.19 / sm_120）上，只排空的直接受益者是 cuDNN 融合注意力前向；随着 FlashAttention-3/4、CUTLASS 3.x 普及，受益面会扩大。【实测】

#### 1.10 局限

1. **持久化内核没有收益**：每个 CTA 循环处理多个 tile、一直活到内核结束，“等在途 CTA 跑完”就等于等整个内核。FP8 rowwise：p50 只从 9.4 降到 8.7 ms（R2-23）。持久化内核要更细的粒度，需要 tile 调度器在 tile 边界检查 cmd，这需要内核作者配合，不在透明抢占的范围内。
2. **cluster 内核不能直接套用**（R2-09）：同一 cluster 的 CTA 各自在入口读 cmd，主机写 cmd 若落在两次读之间，cluster 会分裂为“运行”与“退出”两部分，运行的 CTA 会在 `barrier.cluster` 上挂死，或访问已退出 CTA 的分布式共享内存。仍走 Level-1（专题 11）。
3. **CLC 内核不能只排空**（专题 7）：现在自动退回 Level-1。

#### 1.11 要点

- 只排空几乎是“免费”得到的：它利用了 Guardian（`cmd != 0` 就排空）与处理程序（只认 1 / 5 / 6）之间已有的不对称，处理程序一条指令都没改。
- **不发脉冲的操作，碰不到任何人**：这一条推出了只排空可以省掉锁、租户检查和 arena，也是专题 2 的思想来源。
- 只排空的价值取决于 CTA 是否**短而独立**。

---

### 专题 2　切出即只排空：多租户时少发脉冲（P1-b）

#### 2.1 问题与观察

第一轮的 A3 观测（K-109、K-112）给出了一个出乎意料的结论：多租户时（卡上还有别的忙 context，GPU 按时间片轮转），**决定能不能驱逐到 CTA 的是“挂起开始时本 context 是否驻留”**（5080，逐轮归因）：

| 挂起开始时 | 轮次 | 有驱逐的轮次 |
|---|---|---|
| 本 context 不驻留 | 4,564 | **11%** |
| 本 context 驻留 | 335 | 78–100% |

不驻留时，cmd 写下去之后，本 context 的待发 CTA 一旦被调度就会在 Guardian 处被排空；等本 context 被切回、心跳门控放行、脉冲发出时，SM 上往往已经没有本 context 的在途 CTA 了。可这些轮次仍然要付出完整的代价：

- 心跳门控约 50–60 µs；
- 一次全卡脉冲，以及它的残余风险（第一轮 K-27：每次脉冲约 1.7×10⁻⁵ 的 Xid 109 残余风险）；
- 脉冲紧跟“切回”的窗口（K-77）。

#### 2.2 设计

驻留栅栏本身就告诉我们“挂起开始时本 context 在不在”：

- 栅栏几乎立即完成（< 20 µs）→ 本 context 本来就在运行 → 照常 Mode 5；
- 栅栏等了 ≥ `XSCHED_SM120_FENCE_SETTLE_MIN_US`（20 µs）→ 本 context 挂起开始时不驻留 → **跳过心跳门控和脉冲，只靠 Guardian 排空完成挂起**。

注意 **cmd 仍是 1 / 5**，不改成 3。理由：如果切回后确实还有在途 CTA，而别的流 / 进程的脉冲恰好打到它，它仍按原模式（Mode 5 驱逐）正确处理；如果没被打到，它就自然跑完。挂起的完成条件（流变空闲）不变。

恢复脉冲路径（`ConfirmPreemptLocked` 发现流停滞时补发的脉冲）**不跳过**：那是在确认挂起已经卡住之后的补救。

#### 2.3 实现

```text
ResidencyFence(allow_skip = true)
  waited_us = 等到 4 B 小拷贝完成的时间
  if waited_us >= FENCE_SETTLE_MIN_US (20) and allow_skip and SWITCHED_DRAIN:
      return kFenceSkipPulse          // 调用方跳过门控与脉冲
  ...（原有的心跳门控 / 回退逻辑）
```

调用方 `PreemptStream` 与 `PreemptBatch` 收到 `kFenceSkipPulse` 后不发脉冲，直接进入 `ConfirmPreemptLocked` 等排空。开关 `XSCHED_SM120_SWITCHED_DRAIN`（默认 1）；计数 `XSm120SwitchedSkips()`。【代码】

#### 2.4 验证

**5060**（R2-05、R2-06，受害者 + 桌面）：

| 负载 | 脉冲 | 同步挂起 p50 / p90 / p99 | 吞吐 |
|---|---|---|---|
| 4096³ GEMM，15 s | 2,238 → **70** | 0.009 / 1.82 / 26.2 → 0.008 / 1.88 / 26.5 ms | 277 → 277 次迭代 |
| 短 GEMM（解码形状），15 s | 4,323 → **118** | 0.51 / 1.70 / 2.16 → 0.71 / 1.66 / 2.11 ms | 844 → 839 |
| DEF-27 竞态测试（`smem` + 忙对端），60 s | 9,826 → **683**（−93%） | p50 1,314 → 1,255 µs，p99 29.0 → 28.8 ms | 13,977 → 14,060 次挂起 |

全部 0 错、受害者 0 错、0 Xid；另有 120 s 版本 27,946 次挂起、1,372 次脉冲、0 错。【实测】

**5080**（R2-12，v45）：

| 负载 | 脉冲 | 有驱逐的轮次 | 同步挂起 |
|---|---|---|---|
| 4096³ GEMM + 受害者 | 5,024 → **905** | 773 → **772** | p50 / p99 0.636 / 8.80 → 0.628 / 8.86 ms |
| 解码形状 GEMM + 受害者 | 6,359 → **34 / 37** | — | p50 / p99 0.726 / 1.80 → 0.69–0.70 / 1.75 ms |
| DEF-27 竞态测试（忙对端），60 s | 10,242 → **0** | — | p50 1,291 → 1,271 µs |

最有说服力的是“有驱逐的轮次 773 → 772”：省掉的 4,119 次脉冲**几乎都是本来就驱逐不到任何 CTA 的**。【实测】

**不受影响的场景**：受控的跨进程场景（GLB 全局调度器 + 就绪门控：HP 要等 LP 挂起完成才发射）中，LP 挂起时本 context 仍驻留，脉冲数不变（vLLM 3B 2,922 次），Mode 5 驱逐照常使用。无外来 context 时栅栏立即完成，行为也不变。

**大样本**（R2-14，v46）：WMMA 微基准 + 受害者 4 × 120 s，约 30.3 万次挂起只发了 255 次脉冲，0 错误 GEMM，受害者 0 错；DEF-27 竞态测试 2 × 300 s 约 14.2 万次挂起，脉冲只剩 37 / 52 次，0 错。【实测】

#### 2.5 附带好处

- 有外来 context 时，“脉冲紧跟切回”（K-77 的窗口）基本不再出现；
- 每次脉冲的跨 context 残余风险按脉冲数同比例下降（5080 上 −82% 到 −100%）。

#### 2.6 要点

- 驻留栅栏的等待时间**不能**作为“连续驻留了多久”的信号（第一轮 K-80：GR 前端繁忙时小拷贝本身也慢），但可以作为“挂起开始那一刻在不在”的信号。前者需要心跳，后者栅栏就够。
- 多租户时，Level-3 的实际机制是“Guardian 排空 + 在途 CTA 跑完 + 等自己的时间片”，Mode 5 的细粒度驱逐主要在单租户和同进程抢占中发挥作用。切出即只排空是承认这一事实后的自然简化。

---

### 专题 3　Level-3 arena 显存：共享、空闲释放与一个审查发现的缺陷（P2-a）

#### 3.1 问题

每条 Level-3 流各自持有一块 arena，存放被驱逐 CTA 的现场。第一轮的延迟提交已经让 vLLM 的 KV 预算不受影响（arena 在 vLLM 定好 KV 之后才提交），剩下的问题是进程常驻显存多出 0.1–0.2 GiB：vLLM LP 进程有 4–6 条 Level-3 流，结束时合计 160–228 MiB（K-94、K-96）。

#### 3.2 方案一：同一 context 的流共享 arena —— 暂缓

直觉上，同一 context 的流不会同时被驱逐（第一轮 DEF-38 让脉冲串行化），可以共享一块 arena。分析（`P2_分析与取舍.md`）发现三个约束：

1. **持有者问题**：arena 里保存的是“已驱逐、尚未恢复”的现场。一个流挂起后、恢复之前，另一个流若也驱逐到同一块 arena，就会覆盖它。共享必须有“持有者”，持有者恢复完成前别的流不能驱逐进来。
2. **地址记录**：控制头的 `arena_va` 在发射时写入，恢复时按 `kernel_arena_map_` 取回发射时的地址；共享要在武装时改写 `arena_va` 并同步更新映射，出错就是“恢复读错地址”的静默错误。
3. **与批量抢占冲突**：批量抢占（默认开）一次武装同一 context 的多条流、一个脉冲同时驱逐，它们正需要**同时**持有现场。共享 arena 时只能有一个成员真正驱逐，其余只能退为只排空，抵消批量的收益。

**结论**：收益约 0.1–0.2 GiB / 进程，风险是恢复地址错配类的静默错误，又与默认开启的批量抢占冲突，在没有显存压力证据前暂缓。若将来要做，可行形态是“context 级共享池 + 持有者令牌 + 拿不到令牌的流本轮只排空”，并只在非批量路径启用。【分析】

#### 3.3 方案二：空闲释放（R2-16）

不与批量抢占冲突的形态：一个流在 `XSCHED_SM120_ARENA_IDLE_RELEASE_MS`（当时默认 2000）内没被武装挂起、且不持有已驱逐现场，就释放 arena 的物理内存（保留虚拟地址），下次武装时再提交。地址不变，所以布局、内核到 arena 的映射、处理程序都不用改。

释放在两处发生：

- 本流同步时（`TrimArenas`）；
- 同一 context 其他流挂起时，对空闲流做 `try_lock` 扫描（空闲流可能再也不同步，需要别人帮它释放）。

测试 `test_arena_idle_release_rd.py`（5060）：三个 Level-3 队列都挂起过（arena 60 MiB），只有一个继续挂起，4 s 后降到 20 MiB（2 次释放）；再挂起空闲队列，重新提交到 60 MiB；24 次链式非幂等结果（含“驱逐 → 释放 → 重新提交”之后的内存）全部正确、0 Xid。5080（v48）：234 → 78 MiB → 重新提交 234 MiB，0 错。【实测】

#### 3.4 vLLM 中的实际作用：arena 是工作集（R2-17）

vLLM 3B（4 条 Level-3 流）：运行结束时 arena 开 / 关空闲释放都是 160 MiB；7B 两者都是 0 MiB（第一轮的窗口裁剪已释放）。原因：vLLM 中有 arena 的 LP 流在每次 HP 请求（约每 300 ms）都会被挂起，**没有一个流空闲超过 2 s**——剩下的 arena 是工作集，只有共享 arena 才能再减（3B 约 160 → 40–60 MiB）。空闲释放只对“偶尔被挂起的流”有效。

> 更正记录（R2-37）：v48 中“关”的 vLLM 运行，环境变量实际没有传到进程（专题 10），两组都是开着的。“vLLM 中 arena 是工作集”的结论仍成立，依据是开着时没有发生任何释放。

#### 3.5 源码审查发现的恢复窗口缺陷（R2-35）

第二轮后期对约 570 行改动做了一次专门的源码审查，在空闲释放里发现了一个**测试从未覆盖**的真实缺陷。

**判断“空闲”的条件**是：`last_arm_us_`（上次武装挂起）已超过 2 s，且 `saved_arena_dev_ == 0`（没有已驱逐的现场）。问题在于 `saved_arena_dev_` 被清零的时刻：

```text
时间 →
流 A：长时间挂起（> 2 s，现场在 arena 里）
      │ 恢复入队：EnqueuePostRestoreClear 把 saved_arena_dev_ 清零   ← 主机侧此刻已认为“没有现场”
      │                    （GPU 还没执行恢复波次！现场仍在 arena 里等着被读回）
流 B（同 context）：紧接着挂起 → 扫描兄弟流 → 流 A 满足“空闲”条件 → 释放 A 的 arena 物理内存
流 A：恢复波次在 GPU 上运行 → 从 arena 读现场 → 读到已解除映射的内存
```

**修复**：

1. `PrepareRestore` 刷新 `last_arm_us_`：恢复也算使用 arena；
2. 释放前要求该流没有在途工作（`StreamQuery(last_stream_)` 空闲），因为恢复波次就在这条流上：

```cpp
size_t Sm120StreamContext::ReleaseIdleArenaLocked(int64_t now_us)
{
    const int64_t idle_ms = ArenaIdleReleaseMs();
    if (idle_ms <= 0 || !arena_lazy_ || arena_mapped_ == 0) return 0;
    if (saved_arena_dev_ != 0 || is_restore_cmd_active_) return 0;      // evicted state may live in it
    // Review fix (R2-35): saved_arena_dev_ is reset when the restore is *enqueued*, before the GPU has run the
    // restore wave that reads the saved frames back. The restore wave runs on this stream, so only release when
    // the stream has no work in flight; a restore also counts as arena use (last_arm_us_ refreshed in
    // PrepareRestore).
    const int64_t last = last_arm_us_.load(std::memory_order_relaxed);
    if (last == 0 || now_us - last < idle_ms * 1000) return 0;
    ScopedCudaCtx guard(ctx_);
    if (last_stream_ != nullptr && Driver::StreamQuery(last_stream_) != CUDA_SUCCESS) return 0;
    ...
}
```

审查同时发现一个**性能问题**：跨流扫描放在 `PreemptStream` 里（持有脉冲锁、武装之前），一旦触发，`cuMemUnmap` / `cuMemRelease`（几十到几百 µs）会直接加到一个不相干的挂起上。修复：移到恢复路径（`Reactivate` → `SweepIdleArenas`）。

#### 3.6 修复之后仍有 Xid 109，于是默认关闭

为这个窗口新写了回归场景（`test_arena_idle_release_rd.py` 第二段）：队列 0 在长链中被 Mode 5 驱逐，挂起 2.5 s（超过空闲阈值）后恢复，紧接着两个兄弟队列连续挂起 / 恢复 12 次，检查队列 0 的结果。

5060 结果：

| 配置 | 结果 |
|---|---|
| 修复 1、2 后，空闲释放**开** | 仍出现 CUDA 719 + **Xid 109**（只影响本测试进程） |
| 空闲释放**关** | 4 轮通过、0 Xid |

推断：只要在同一 context **有 warp 位于 trap 处理程序时**对 arena 做 VMM 解除映射 / 重新映射，就可能出问题。第一轮的延迟提交是在脉冲锁下、等其他流恢复完成之后才做映射，此时没有 warp 在处理程序中；而 R2-35 把扫描移到了恢复路径（不持锁），它的解除映射可能与别的流的脉冲重叠，这可能正是 Xid 109 的原因。【推断】

收益很小（vLLM 中 arena 是工作集），风险是 Xid 109，所以**改为默认关闭**（`XSCHED_SM120_ARENA_IDLE_RELEASE_MS=0`），保留为可选；上述修复对开启的用户仍然有效。延迟提交（首次武装时提交、之后常驻）不变。5080 验证（v63，默认关闭）：新场景 4 轮通过，quick 回归 + 专项 139 / 139。【审查 + 实测】

**如果将来要重新启用**：应在脉冲锁下、确认同 context 其他流的恢复都已完成（没有 warp 在处理程序中）之后再做释放。

#### 3.7 要点

- 主机侧状态（`saved_arena_dev_`）与 GPU 侧状态（恢复波次是否已执行）之间存在**时间差**；凡是根据主机侧状态去回收 GPU 会访问的资源，都要先确认 GPU 侧已经用完（这里用 `StreamQuery`）。
- 内存映射的改动不能与处理程序中的 warp 重叠。这是比“恢复窗口”更深一层的约束，目前只是推断，但足以决定默认值。
- 一个收益小、风险高的功能，默认关闭比修到完美更合理。

---

### 专题 4　饥饿保护：从“最后提交的内核”到“设备端头部内核”（P3-b、P3-k）

#### 4.1 为什么需要饥饿保护

Level-3 让 LP 可以被频繁挂起。如果 HP 请求足够密集，LP 的内核可能永远跑不完：

- **Mode 1**（早退 + 重放）每次挂起都丢弃 CTA 进度，高频挂起下内核**永远不前进**——真饥饿；
- **Mode 5** 保存进度，理论上总在前进，但极大网格内核每次恢复都要整网格重发、已完成的 CTA 在入口早退（每百万 CTA 约 2 ms），挂起足够频繁时也可能几乎不动——**准活锁**（K-109、OBS-23）。

所以需要一个保护：LP 被挂起太多次仍没进展时，让某一次挂起“放它一马”。

#### 4.2 旧保护的误判（R2-19）

旧的 OBS-23 保护在队列的 `Interrupt()` 里统计“挂起时**最后提交的内核**不变”的连续次数，超过 8 次就让这次挂起不抢占，在 Level-1 边界等待——也就是**等完全部在途工作**。

问题出在“最后提交的内核”：它在在途队列的**末尾**。只要在途队列深，即使 Mode 5 一直在保存进度、头部内核在稳定前进，最后提交的那个内核也一直是同一个，于是每第 9 次挂起都被判为“饥饿”，然后等完全部在途内核：

| 场景（5060，8 个 40 ms 内核在途） | 旧保护的挂起 p99 |
|---|---|
| 空闲对端 | **322 ms** |
| 繁忙对端 | **538 ms** |

5080 上同样（v49）：空闲对端 p99 319 ms，繁忙对端 553 ms。这对 HP 来说是灾难性的长尾。【实测】

#### 4.3 探索：三种判定方式

**尝试 1：按 CTA 级进展判定**（未完成 CTA 数是否减少、被驱逐的 CTA 是否已恢复）。

- 去掉了误判：5080 上 40 ms × 8 在途、空闲对端 p99 319 ms → 151 µs；
- 但**放过了准活锁**：K-109 场景（4096³ GEMM + 时间片受害者）中，每轮都有少量 CTA 完成，“有进展”的判定一直成立，聚合者 10 s 只完成 14 次迭代（旧保护 182 次）；
- 5080 上 OBS-23 测试（256 MiB memset + copy，0.4 ms 一次挂起）**超时两次**（rc = 124，R2-21）；
- **否决**。教训：“有进展”太容易满足，必须看是否**完成**。

**尝试 2：按设备端头部内核的年龄判定**（最终方案的判定部分）。

关键是用**设备端的真相**代替主机侧的推测。控制头里的 `active_kernel_idx` 就是上一轮被抢占的内核——也就是 GPU 上的头部内核。恢复后排在头部内核重发之后的清零核会把 `cmd` 和 `active_kernel_idx` 清掉，所以：

> 挂起时读到的控制头若仍是恢复命令（6 / 2）、且 `active_kernel_idx` 与上次相同，就说明**同一个头部内核自首次被抢占以来一直没完成**。

只有“同一头部内核连续 ≥ 8 次挂起、且持续 ≥ 200 ms 仍未完成”才触发。这给出一个可解释的上界：被抢占的内核最多被拖约 200 ms。

**尝试 3：触发后只等头部内核**（最终方案的回退部分）。

触发后如果像旧保护那样等全部在途工作，HP 仍要等几百毫秒（5060 繁忙对端：年龄判定 + 等全部在途 p99 仍有 500 ms）。改为：恢复时在头部内核和清零核之后记录一个事件 `head_event_`；触发时这次挂起先不武装，**等该事件完成**（只等头部内核跑完），然后照常抢占剩余的在途内核。

#### 4.4 实现

判定（`sm120_trap_engine.cpp`，在 `ArmPreemptLocked` 读完控制头后调用）：

```cpp
bool Sm120StreamContext::StarvedLocked(const Sm120ControlHeader &hdr)
{
    // limit = XSCHED_SM120_STARVATION_LIMIT (8), min_us = XSCHED_SM120_STARVATION_MS (200) * 1000,
    // legacy = XSCHED_SM120_STARVATION_LEGACY
    if (limit <= 0 || legacy) return false;
    const bool in_restore = (hdr.cmd == kCmdMode5Restore || hdr.cmd == kCmdMode1Replay);
    const int64_t now = NowUs();
    if (!in_restore || hdr.active_kernel_idx == 0 || hdr.active_kernel_idx != starve_kernel_) {
        starve_kernel_ = in_restore ? hdr.active_kernel_idx : 0;   // first preemption of this head kernel
        starve_since_us_ = now;
        starve_rounds_ = 0;
        return false;
    }
    if (++starve_rounds_ < limit || now - starve_since_us_ < min_us) return false;
    starve_kernel_ = 0;
    starve_rounds_ = 0;
    g_starvation_fallbacks.fetch_add(1, std::memory_order_relaxed);
    starved_.store(true, std::memory_order_relaxed);
    return true;      // ArmPreemptLocked 返回 false：这次不写 cmd、不发脉冲
}
```

回退（`cuda_queue.cpp`，`CudaQueueLv3Trap::Interrupt`）：

```cpp
sm120_stream_->PreemptStream(last_preempt_mode_);
if (sm120_stream_->TakeStarvationFallback()) {
    // nothing was armed. Let only the head kernel finish (a plain Level-1 wait would wait for all
    // in-flight work), then preempt the rest.
    CountRoute(kRouteStarvationLv1);
    // head_wait_us = XSCHED_SM120_STARVATION_HEAD_WAIT_MS (2000) * 1000
    if (head_wait_us > 0 && WaitHeadEvent(head_wait_us) &&
        Driver::StreamQuery(kStream) == CUDA_ERROR_NOT_READY) {
        sm120_stream_->PreemptStream(last_preempt_mode_);
    }
}
```

`RecordHeadEvent()` 在 `Reactivate` 中、`EnqueuePostRestoreClear` 之后调用，所以事件完成 = 头部内核重发 + 清零核都已完成。`WaitHeadEvent` 每 50 µs 查询一次事件。

其他细节：

- `XSCHED_SM120_STARVATION_HEAD_WAIT_MS=0` 时回退为旧式的等全部在途；
- 批量挂起（D3）路径触发时仍是等全部在途（批量路径没有逐队列的事件等待）；
- 旧保护保留为 `XSCHED_SM120_STARVATION_LEGACY=1`；
- 计数 `XSm120StarvationFallbacks`，路由统计 `starvation_lv1`。

#### 4.5 验证

**5060**（R2-19，`FOREIGN_CTX=allow`）：

| 场景 | 旧保护 | 不保护 | 年龄 + 等全部在途 | **年龄 + 只等头部（默认）** |
|---|---|---|---|---|
| 40 ms × 8 在途，空闲对端，30 s | 828 次挂起，p99 322 ms | 11,362 次，p99 22 ms | 11,120 次，p99 22 ms，0 次回退 | **11,419 次，p99 22 ms，0 次回退** |
| 同上，繁忙对端 | 619 次，p99 538 ms | — | 3,867 次，p99 500 ms，42 次回退 | **5,447 次，p99 31 ms，35 次回退** |
| 强制 Mode 1（真饥饿） | — | 不前进 | 58 次回退，p99 0.39 ms | 120 次回退，p99 40 ms |
| K-109：4096³ GEMM + 时间片受害者，10 s | 182 次迭代，p99 27.2 ms | 15 次，p99 2.6 ms | 45 次，p99 2.9 ms | **19 次，p99 2.9 ms，最大 10 ms** |
| OBS-23：256 MiB，0.4 ms 一次挂起 | 5.1 s | 不前进 | 28.9 s | 28.9 s |

**5080**（R2-22，v50，最终版）：

| 场景 | 新保护（默认） | 旧保护 | 不保护 |
|---|---|---|---|
| 40 ms × 8 在途，空闲对端，60 s | 58,495 次挂起，**p99 156 µs**，0 次回退 | 1,669 次，p99 319 ms | — |
| 40 ms，繁忙对端，60 s | 20,654 次，**p99 29.9 ms**，232 次回退 | 1,189 次，p99 553 ms | — |
| 强制 Mode 1，60 s | 256 次回退，p99 71 µs | — | 不前进 |
| 2 ms，繁忙对端，120 s | 54,977 次，p99 3.0 ms，LP 1,048 次调用 | 28,645 次，p99 26.5 ms，LP 20,560 次调用 | — |
| K-109（`fence` 默认），15 s | 26 次迭代，p99 2.0 ms | 474 次，p99 8.8 ms | 6 次，p99 1.8 ms |
| OBS-23 测试 | 通过，26.9 s | 通过，3.1 s | — |
| vLLM 3B 多进程 | TTFT p50 3.0 ms，200 / 200，LP 92.1% | （v50 未跑旧保护；参考 v48：3.0 ms，93.6%） | — |

quick 回归 + 专项 144 / 144，全部逐位正确、0 Xid。【实测】

#### 4.6 取舍：保护只保证活性，不保证份额

新保护的保证：

- **HP**：每个 LP 队列每 T ms（200 ms）最多让 HP 等一次“头部内核的剩余部分”；
- **LP**：在任何挂起节奏下，每约 T ms 至少完成一个内核（**活性**）。

代价：在**病态的高频挂起**下（每 1–2 ms 一次、持续不断），LP 吞吐明显低于旧保护（2 ms 繁忙对端：LP 调用 1,048 对 20,560）。旧保护的高吞吐，正是靠频繁让 HP 等完全部在途工作换来的——这与“HP 优先”相矛盾。

能不能调小 T 来兼顾？5060 扫描（只等头部内核，R2-22）：

| T | K-109 迭代 / p99 | 2 ms 繁忙：LP 调用 / p99 | 40 ms 繁忙：LP 调用 / p99 | 40 ms 空闲：误回退 |
|---|---|---|---|---|
| 200 ms（默认） | 19 / 2.9 ms | 344 / 3.9 ms | 280 / 31 ms | 0 |
| 100 ms | 26 / 6.8 ms | 568 / 7.1 ms | 256 / 88 ms | 0 |
| 50 ms | 46 / 9.1 ms | 992 / 7.5 ms | 320 / 94 ms | **51** |
| 旧保护 | 182 / 27 ms | 4,968 / 28.8 ms | — | — |

减小 T 只能把 LP 吞吐提高 2–3 倍，HP 尾延迟却随之变差，T = 50 ms 时单租户长内核也开始误判（51 次）。所以设计上的结论是：**饥饿保护只负责 LP 的活性；LP 应得的份额（公平性）属于调度策略层**，不应由一个保护机制顺带提供。

#### 4.7 在真实负载上，两者没有可测差别（R2-40）

上面的取舍是在病态负载下测的。为了判断它在实际部署中是否重要，在 5080 上用五种真实多租户负载交替 A / B（默认与 `XSCHED_SM120_STARVATION_LEGACY=1` 各 2 次，环境变量写法已按专题 10 修正）：

| 负载 | 新保护（默认） | 旧保护 |
|---|---|---|
| S8 prefill LP（同进程，request 策略） | TTFT p50 7.76 / 7.27 ms，LP 69.8 / 71.7% | 7.31 / 7.49 ms，71.2 / 70.7% |
| S8 ppl LP（同进程） | TTFT p50 7.89 / 7.86 ms，LP 67.6 / 68.1% | 7.38 / 7.45 ms，68.1 / 67.7% |
| S9 ppl LP（GLB，分进程） | TPOT p50 6.45 / 6.43 ms，LP 66 / 66% | 6.33 / 6.52 ms，67 / 67% |
| S9 ppl LP（request，分进程） | TPOT p50 6.31 / 6.56 ms，LP 68 / 67% | 6.23 / 6.61 ms，68 / 67% |
| vLLM 3B（GLB，固定 KV） | TTFT p50 3.2 / 3.1 ms，LP 89.4 / 89.9% | 3.1 / 3.1 ms，89.9 / 89.8% |

20 次全部逐位正确。LP 吞吐完全相同；HP 时延差别都在运行间波动内。唯一例外是 S8-ppl 的 TTFT p50 两次都是新保护高约 0.45 ms，但 2 + 2 次运行无法区分它与噪声，而 S8-prefill 的同一指标方向不一致。

原因（推断）：真实负载中 LP 内核是毫秒级的，HP 请求之间有空隙，两种保护的触发条件都很难满足。这些基准不记录保护计数器，所以“未触发”是推断。**决定**：默认保持新保护——真实负载上没有代价，病态负载下给 HP 尾延迟一个上界。【实测 + 推断】

#### 4.8 要点

- 用**设备端的事实**（控制头里的头部内核）判断状态，而不是主机侧的推测（最后提交的内核）。
- “有进展”与“完成”是两回事：准活锁恰恰是“一直有进展、永远不完成”。
- 回退的粒度要和判定的粒度一致：判定看的是头部内核，回退就只等头部内核。
- 保护机制的职责要窄：它保证活性，公平交给策略层。

---
### 专题 5　多租户时“切回后驱逐不到 CTA”的机理（P3-a）

#### 5.1 问题

第一轮 A3 观测（K-109、K-112）发现：有外来 context 分时时，大部分挂起轮次驱逐不到 CTA（5080 4096³ GEMM：单租户 79% 的轮次有驱逐，有受害者时只有约 15%）。这可能有两种解释，对设计的含义完全不同：

- **解释 A（硬件）**：context 被切回后，恢复的 warp 处在某种**不可驱逐**的状态，脉冲打不动它们。如果是这样，多租户下 Mode 5 从根本上不可靠。
- **解释 B（驻留）**：挂起那一刻 GPU 上本来就没有本 context 的在途 CTA，自然没东西可驱逐。如果是这样，这只是负载的时序特征。

#### 5.2 实验设计

区分两者的关键是让“挂起时一定有在途 CTA”：用 DEF-27 竞态测试的**长 CTA 内核**（60 个 CTA、单波、每个 CTA 运行整个内核时长），关闭切出即只排空（让每次挂起都发脉冲），打开驱逐统计（`XSCHED_SM120_EVICT_STATS=1`，统计每轮驱逐 / 排空 / 退出的 CTA 数），分别在空闲对端（单租户）和繁忙对端（时间片轮转）下运行。

#### 5.3 结果（R2-18，5060）

| 内核 | 对端 | 轮次 | 有驱逐的轮次 | 每个有驱逐轮次驱逐的 CTA | 每轮排空 |
|---|---|---:|---:|---:|---:|
| 2 ms | 空闲 | 11,882 | 82% | 56.6 | 5.4 |
| 2 ms | 繁忙 | 5,670 | 23% | 56.8 | 44.0 |
| 40 ms | 空闲 | 18,410 | 99.4% | 56.1 | 0.0 |
| 40 ms | 繁忙 | 8,354 | **85.6%** | **55.7** | 7.7 |

读法：

- **40 ms 内核、繁忙对端**：CTA 活得足够长，挂起时几乎总有在途 CTA，85.6% 的轮次有驱逐，而且**每次驱逐的 CTA 数（55.7）与单租户（56.1）相同**。也就是说，切回后恢复的 warp 被脉冲打中后可以正常驱逐——解释 A 不成立。
- **2 ms 内核、繁忙对端**：有驱逐的轮次降到 23%，但每轮排空 44 个 CTA。说明“没驱逐到”的轮次里，CTA 要么已经跑完，要么还没开始（在入口被排空）——内核还没被派发（LP 在等时间片），新 CTA 在 Guardian 处被排空。

**结论**：K-112 的现象是**驻留性**问题，不是硬件不可驱逐。全部 0 错、0 Xid。【实测】

#### 5.4 要点

- 设计实验时要让被测机制“有机会发生”：短 CTA 的负载无法区分“不能驱逐”和“没东西可驱逐”，长 CTA 可以。
- 这个结论让专题 2（切出即只排空）的合理性更清楚：不驻留时的脉冲不是“打不动”，而是“打空了”，省掉它们不损失任何驱逐能力。
- 唯一还未解释的是 K-77 的“切回后立刻脉冲会损坏现场”（专题 13）；它已被心跳门控 + 切出即只排空规避。

---

### 专题 6　桌面卡上长 CTA 的挂起尾延迟（P3-c）

#### 6.1 现象（R2-20）

5060 上 40 ms 长 CTA 单租户约 1% 的挂起需要约 22 ms。

#### 6.2 机理

这一轮的脉冲没打到全部 warp——例如某些 warp 正在 trap 处理程序里恢复现场，或本 context 恰好被切出。流仍然忙，`ConfirmPreemptLocked` 要等 `XSCHED_SM120_RECOVERY_STALL_US`（15 ms）无进展后才补发恢复脉冲，于是这一次挂起要约 15–22 ms。

#### 6.3 探索

把补发阈值降到 1000 µs：p99 降到 7.6 ms，但补发脉冲占轮次的 10%；在 2000 µs 的一次运行中，5060 出现 1 次 **Xid 109**。补发脉冲越多，越容易撞上处理程序窗口与上下文切换的冲突。所以默认值保持 15 ms。

#### 6.4 关键对照（v49，5080）

同一测试（40 ms CTA、空闲对端、60 s）在 5080 上：59,260 次挂起，**p99 151 µs**，只有 1 次补发脉冲，没有这条尾巴。

差别在于 5060 是桌面卡：显示 context 一直在分时，偶尔把本 context 切出，于是出现“脉冲落空 → 等 15 ms 补发”。所以尾巴来自**桌面卡上的图形 context**，不是长 CTA 机制本身的问题。记为桌面卡局限；只影响 CTA 持续数毫秒以上的内核，而常见深度学习内核的 CTA 很短。【实测】

#### 6.5 要点

- 在两种平台上做同一实验，能把“机制问题”和“平台问题”分开。
- 补发脉冲是有代价的补救手段，阈值调低会增加暴露于处理程序 / 切换冲突的次数。

---

### 专题 7　Blackwell cluster launch control：只排空下的正确性缺陷（P3-f、P3-g、P3-h）

这是第二轮最复杂的一个问题：一个罕见的错误结果，追到 Blackwell 的一个新硬件特性；修复后又发现第二种失败模式，最终的结论是“这类内核只能在内核边界挂起”。

#### 7.1 发现（R2-25，v51 / v52，5080）

覆盖面调研（专题 11）发现 FP8 rowwise `_scaled_mm` 是 TMA / mbarrier 内核，会自动走只排空。用 `test_mbarrier_drain_rd.py --workload fp8-rowwise`（8192³ GEMM 加非幂等累加链）测试：

- 只排空、无对端：0 错；
- 只排空 + 同 context 的对端队列同时被挂起：**360 次挂起中 3 次结果错误**（三组分别 1 / 60、2 / 150、0 / 150）。

#### 7.2 隔离实验（v52）

| 配置 | 结果 | 排除了什么 |
|---|---|---|
| FP8 从不挂起，只被对端脉冲打（716 次脉冲） | 0 / 600 | “warp 陷入后原样返回”本身有问题（因此也与 `setmaxnreg` 无关） |
| FP8 不插桩（Level-1）+ 对端 | 0 / 300 | 对端本身的问题 |
| 只排空、无对端 | 0 / 300（另有 0 / 120） | 只排空本身的问题 |

只剩下“**部分排空 + 重放**”这一个组合。为什么需要对端才出错？对端的内核占住了 SM，FP8 内核的部分 CTA 启动得晚，才会在入口被排空；没有对端时，持久化内核的 CTA 一次全部启动，从不发生部分排空。【实测】

#### 7.3 内核特征（`nvdisasm`）

反汇编 libtorch 的 `sm_120a` cubin（同名的 `sm_120` 版本只是 `BPT` + `EXIT` 占位，真正运行的是 `sm_120a` 版本），内核是 CUTLASS `KernelTmaWarpSpecializedCooperativeSm120` / `PingpongSm120`，包含三类特殊指令：

| 指令 | 作用 |
|---|---|
| `USETMAXREG` | warp 专门化：生产者 warp 把寄存器降到 40 个，消费者 warp 升到 232 个 |
| `UTMALDG` / `UTMASTG`、`SYNCS` | TMA 拷贝与硬件 mbarrier |
| **`UGETNEXTWORKID.BROADCAST`** | **cluster launch control**（PTX `clusterlaunchcontrol.try_cancel`） |

#### 7.4 背景知识：cluster launch control（CLC）

CLC 是 Blackwell 引入的**动态持久化调度**机制：一个正在运行的 CTA 可以向硬件请求“取消一个尚未启动的 CTA 的发射”，成功后由自己接手那个 CTA 的工作（tile）。好处是负载均衡：先做完的 CTA 去抢后面的工作，而不是固定地按 `blockIdx` 分配。

这直接破坏了 Level-3 逐 CTA 重放的基本假设：

- **Level-3 的假设**：CTA i 的工作由 `blockIdx = i` 决定，CTA 之间相互独立；所以可以按 CTA 编号记录“谁完成了、谁需要重跑”，重放时让完成的跳过、没完成的重跑。
- **CLC 的现实**：哪个 CTA 计算哪个 tile 由运行时决定；一个 CTA 可能被取消、从未启动，它的 tile 由别的 CTA 完成了。

#### 7.5 机理一：陈旧的 CTA 状态项（代码 + 推理）

一步一步看会发生什么：

1. 挂起时，部分 CTA 在入口被排空，状态项 = 2（C）；
2. 恢复波次中，状态 2 的 CTA **启动时**才由 Guardian 把自己的状态清零（`replay_state_c`，槽 69–70）；
3. 但 CLC 内核在重放中，运行的 CTA 会取消尚未启动的 CTA——被取消的那些 **C 状态 CTA 从未启动**，Guardian 从没在它们身上运行，它们的状态项**一直是 2**；
4. CTA 状态项数组**按流共享、按 CTA 编号索引**（第 1 部分 1.4 节）；之后只有“挂起时什么都没抢到”的轮次（`ResetControlSync`）才会整体清它；
5. 于是同一流上**之后另一个内核**（这里是非幂等的 `mul_` / `add_`）被挂起、恢复时，它的恢复波次读到这些编号上的状态 2，会把这些编号上**本已完成**的 CTA 再跑一遍——非幂等内核重跑就算错了。

另外，CLC 内核自己在重放中也可能取消状态 0（已完成）的待启动 CTA、重算已完成的 tile，只有内核幂等时才安全。

#### 7.6 修复：CLC 内核走 Level-1

Guardian 扫描内核二进制：含 `UGETNEXTWORKID`（指令字低 12 位 `0x3ca`）的内核**不插桩**，路由到 Level-1 边界（新路由 `lv1_clc`）。【代码】`sm120_guardian.cpp`：

```cpp
// UGETNEXTWORKID (clusterlaunchcontrol.try_cancel) lets a running CTA cancel the launch of a pending CTA
// and process its work, so which CTA computes a tile depends on run-time decisions, not on blockIdx.
// Partial drain + replay is unsafe for such kernels ... Opcode: low 12 bits 0x3ca (sm_120a, checked
// against libtorch_cuda's sm_120 cubins).
bool BinaryHasClusterLaunchControl(const uint8_t *bin, size_t bytes)
{
    if (!bin || bytes < 16) return false;
    for (size_t i = 0; i + 16 <= bytes; i += 16) {      // SM120 指令定长 16 字节
        uint64_t w0 = 0;
        memcpy(&w0, bin + i, sizeof(w0));
        if ((w0 & 0xfffU) == 0x3caU) return true;
    }
    return false;
}
```

在 libtorch 的 sm_120 / sm_120a cubin 中，低 12 位 `0x3ca` 只对应这一条指令，所以这个简单扫描没有误报。队列侧（`cuda_queue.cpp`）：记录带 `has_clc` 且未插桩时，计 `lv1_clc` 路由、标记不可陷入、清除可撤销属性，首次遇到时打印一次警告。`XSCHED_SM120_CLC_DRAIN=1` 恢复只排空，**仅供实验**。

这个修复**没有时延代价**：对这个持久化内核，只排空本来就没有收益（5080：只排空 p50 2.66 ms，Level-1 2.32 ms）。调研的约 40 种算子中只有 FP8 rowwise 被改路由；cuDNN 注意力（无 CLC）仍走只排空。

#### 7.7 方法转折：统计显著性不够，改查不变量（R2-26）

修复后验证（v53，5080）：修复 3 × 150 次挂起 **0 / 450 错**；但旧行为（`CLC_DRAIN=1`）这次 **0 / 300**，没有重现。旧行为累计 3 / 660、修复 0 / 450，Fisher 检验 p ≈ 0.2——**统计上不显著**，不能证明修复有效。

罕见的错误结果很难用统计证明因果。于是改为**直接检查机理所预言的不变量**：

> **不变量**：一条流空闲时（cmd 0、不在恢复波次、流内无在途工作），它的 CTA 状态项应**全部为零**。

如果机理一正确，旧行为下应该能直接看到违反这个不变量的“陈旧项”，不管这一次结果有没有算错。

- 新诊断导出 `XSm120DebugStaleCtaStates(stale, scanned, busy_streams)`：扫描所有空闲流的状态项，返回陈旧项数、扫描项数、被跳过的忙流数；
- `test_mbarrier_drain_rd.py --stale-scan`：每次挂起 / 恢复并同步后扫描；只要出现陈旧项，测试即失败。

**5060 结果**（FP8 rowwise 8192³ + 对端，每组 40–60 次挂起）：

| 配置 | 出现陈旧项的运行 | 最多陈旧项 | 结果 |
|---|---|---|---|
| `CLC_DRAIN=1`（旧行为），4 组 | 8 / 60、16 / 60、11 / 40、10 / 40 | 2,704 / 66,560 | 1 组 FP8 **40 / 40 错**，1 组对端 **61 / 61 错**，2 组通过 |
| 默认（修复），5 组 | 全部 0 | 0 | 全部 0 错 |
| cuDNN 注意力只排空（无 CLC）+ 对端 | 0 / 60 | 0 | 0 错 |
| mbar 探针只排空 + Mode 5 混合 + 对端 | 0 / 60 | 0 | 0 错 |

**5080 复核**（v54）：旧行为两组各 100 次挂起，1 / 100 与 7 / 100 的运行出现陈旧项（最多 3,928 个），其中一组 1 / 100 错；修复两组 0 / 200 错、0 陈旧。【实测】

结论：陈旧 C 状态项**只在 CLC 内核走只排空时出现**（约 25% 的运行，一次最多数千项），修复后以及非 CLC 的只排空与 Mode 5 下都为零。这是机理一的直接证据。新增 quick 回归项 `SYN-fp8-clc-peer` 与 `SYN-cudnn-drain-peer`（均带 `--stale-scan`）。

但表中也出现了新的疑点：错误有时是“整个进程全错”（FP8 40 / 40、对端 61 / 61），而且**对端**（另一条流、另一个内核）也会出错。

#### 7.8 防御：恢复后有条件清零 CTA 状态项（R2-27）

不管陈旧项来自哪里，“恢复波次结束后，状态项应该清干净”都是一个应该成立的性质。原来只有控制头有清零核，状态项没有。新增 PTX 辅助内核 `sm120_cond_clear_ctas`：

```text
.entry sm120_cond_clear_ctas(p_ctrl, p_n)
  cmd = ld.global.cg [p_ctrl]
  if (cmd != 6 && cmd != 2) return                // 恢复波次中途又被挂起：不清，保留状态
  for (i = global_thread_id; i < p_n; i += total_threads)   // grid-stride
      st.global.cg.v2.u64 [p_ctrl + 0x50 + i * 16], {0, 0}  // 每项 16 字节清零
```

在头部内核重放之后、原有的 `sm120_cond_clear_hdr` **之前**入队（它要在控制头被清零之前读到 cmd），清 `[0, min(dirty_ctas_, cap))`。安全性论证：

1. 流内按序执行，清零核运行时头部内核已经结束；
2. 一轮里只有活跃内核写状态项；
3. 之后的内核要等清零完成才开始；
4. 若恢复中途发生第二次挂起，cmd 已被改为 1 / 3 / 5，清零不执行，状态得以保留。

开关 `XSCHED_SM120_RESTORE_CLEAR_CTAS`（默认 1）。

**结果**：

| 配置（5060，`CLC_DRAIN=1` + 对端，每组 40 次挂起） | 陈旧项 | 结果 |
|---|---|---|
| 开清零，3 组 | **0 / 40**（3 组都是） | 2 组 FP8 **40 / 40 错**，1 组通过 |
| 关清零 | 8 / 40（最多 3,646） | 0 错 |

5080（v55）：开清零后 quick 回归 + 专项 139 / 139、0 Xid；Mode 5 竞态测试 119,323 次挂起，p50 131 µs、p99 160 µs，0 错；vLLM 3B TTFT p50 3.1 ms、200 / 200、LP 93.7%，均与以前持平。清零默认开启。【实测】

这个实验得出两个结论：

- 陈旧状态项是**真实的不变量违反**，清零能消除它——作为防御有价值，默认开启；
- 但它**不是**“整个进程全错”的原因：开了清零、陈旧项为 0，进程照样 40 / 40 全错。CLC 内核走只排空还有**第二种失败模式**。

#### 7.9 第二种失败模式：排查八种假设（R2-28）

**错误形态**（5060，在 FP8 结果上加诊断）：

- 失败的进程里，**每个元素、每个 128 × 128 tile 都错**（8192² 中错 67,108,843 个）；
- 每次挂起后的结果**完全相同**（确定性的错）：结果 / 正确值的中位数 0.00068，最大绝对误差 58.75；
- 首次插桩运行与确定性检查都正确；
- 同一配置下约 1/4 – 2/3 的进程失败，其余进程全对；另一类失败进程里错的是对端流（40 / 40）。

逐一排除的假设：

| # | 假设 | 检查方法 | 结果 |
|---|---|---|---|
| 1 | 对端脉冲落进 cmd 6 的重放 | 实验开关让对端等到重放完全结束才发脉冲 | 失败率不降（开 2 / 5，关 0 / 5）→ 否定 |
| 2 | 控制头卡死 | 读失败进程里 FP8 流空闲时的控制头 | 干净 → 否定 |
| 3 | 陈旧状态项 | 开清零（R2-27） | 陈旧项为 0 仍失败 → 否定 |
| 4 | 指令内存重叠 | 查指令池分配 | 按 16 MB 块分配，远大于该内核 → 否定 |
| 5 | 常量 bank 冲突 | 读内核用到的常量槽 | 只读驱动槽 `0x348` / `0x358` / `0x370`–`0x37c`，不碰 XSched 用的 `0x170`–`0x188` → 否定 |
| 6 | 输入或参考答案被改写 | 开始时把 FP8 A / B / 缩放、参考答案、对端输入与参考答案存到主机，结束时比较 | 失败进程中全部未变 → 否定 |
| 7 | 插桩代码被改写 | `XSCHED_SM120_DEBUG_CODE_VERIFY=1` + `XSm120DebugVerifyCode`：从指令内存读回每个插桩镜像，与写入时比较 | 6 / 6 一致（含失败进程）→ 否定 |
| 8 | 插桩副本相邻，越界的相对引用落到邻居代码 | `XSCHED_SM120_DEBUG_INSTR_PAD_KB=256`：每个镜像后留 256 KB 空隙 | 失败率不变（3 / 10）→ 否定 |

决定性的一个实验：**销毁两个 XQueue 后，原生重算**（不经 XSched）。失败进程里，受影响的那条流原生重算**仍然错**（FP8 或对端），通过的进程都对。（共 37 个进程。）

**结论**：插桩并排空 CLC 内核后，约 1/3 的进程进入一种**持久性的上下文级损坏**：某个内核此后（包括不经 XSched 时）一直算错，而输入、参考答案、插桩代码、控制头和 CTA 状态都完好。受损的对象在这些检查之外——推测是驱动 / 库的设备端状态或 CLC 硬件状态——用户态无法进一步定位。【实测；根因未定】

**推断的整体图景**：失败进程中，挂起的时序稳定地造成这个持久化 GEMM 的部分排空，而逐 CTA 重放会进入某种持久的坏状态；通过的进程里从不发生部分排空。逐 CTA 重放的前提是 CTA 相互独立；持久化 + CLC 的内核不满足（运行中的 CTA 接手别人的工作，可能还有只由特定 CTA 做的一次性准备）。重放时已完成的 CTA 在入口退出，会破坏内核内部的协作。

#### 7.10 收尾与影响范围

- **默认配置不受影响**：CLC 内核从不插桩，两种失败都不会发生。
- **通用部分已验证无问题**：代码完整性、代码布局、状态项清理——这些若有缺陷会波及所有内核，现在都排除了。
- **实验开关已删除**（假设 1 用的开关）；诊断接口保留：`XSm120DebugStaleCtaStates`（改为跳过运行中 / 被挂起 / 处于一轮中的流）、`XSCHED_SM120_DEBUG_CODE_VERIFY`、`XSCHED_SM120_DEBUG_INSTR_PAD_KB`。
- 对端流出错的传播路径仍未查清。

#### 7.11 要点

- **逐 CTA 重放要求 CTA 相互独立**。CLC 这类动态调度让运行时决定“谁做什么”，打破了这个前提；对这类内核，内核边界是唯一安全的挂起点。
- **用不变量代替统计**：罕见错误的统计检验很难有显著性（p ≈ 0.2），而检查机理所预言的不变量可以给出决定性证据。
- **一个修复消除了一种症状，不等于找到了全部原因**：清零消除了陈旧项，但“全错”依旧，由此发现了第二种失败模式。
- 排查“持久性损坏”时，“销毁后原生重算”是一个强有力的分类实验：它把“抢占路径上的错”与“上下文本身坏了”区分开。

---

### 专题 8　挂起时延：分解、一次失败的优化与时延模型（P3-i）

#### 8.1 单租户挂起的分解（v55，5080，119k 次挂起）

| 段 | 耗时 | 组成 |
|---|---|---|
| 主机侧 | ≈ 23 µs | 读控制头 4.9 + 写命令 6.7 + 同步 3.8 + 驻留栅栏 5.9 + 脉冲 2.0 |
| `wait-drain`（脉冲后到流空闲） | 47 µs | 被打中的 warp 在处理程序里保存现场并退出；主要由硬件决定 |
| `wait-trap-inflight`（stage 5） | 42.6 µs | 新挂起打断一个 Mode 5 恢复波次时：固定等 30 µs + 轮询 `trap_inflight` + 30 µs |

最后一段值得注意：约 70% 的轮次都要付这笔钱。原因是恢复后的内核在 cmd 6 下一直跑到结束，下一次挂起到来时，上一次恢复（在控制头看来）还处在“恢复波次中”。【实测】

#### 8.2 一次看似漂亮的优化（R2-30）

**观察**：在 cmd 翻转之前，stage 32 已经等到上一次恢复完成（`restored ≥ evicted` 且 `trap_inflight == 0`），实测均值 0.0 µs——恢复几乎总是早已完成。此后不会再有新的 Cave 1 恢复入口：(1) 所有状态 5 的 CTA 都已自陷恢复；(2) 本流持有的 context 脉冲锁排除了别的队列的脉冲。唯一可能还在 Cave 1 的，是刚递减 `trap_inflight`、正在执行处理程序最后几条指令的 warp。

**实现**：只有“第一次读控制头时恢复就已完成”的轮次，才把 30 + 轮询 + 30 µs 换成 `XSCHED_SM120_SETTLED_RESTORE_GUARD_US`（5 µs）加一次检查；计数 `XSm120SettledRestoreFast`。当时的推理是：最坏情况是有 warp 错过脉冲，只会触发恢复脉冲、表现为时延，**不影响正确性**——这个推理后来被证明是错的。

**结果**（当时看起来很好）：

| 平台 / 场景 | 旧 | 新 |
|---|---|---|
| 5060 单租户竞态，`wait-trap-inflight` | 37 µs | **5 µs** |
| 5060 挂起 p50 | 287–291 µs | 249–253 µs（−13%） |
| 5080 alu 2 ms，p50 / p99 | 132.0 / 159.7 µs | **83.6 / 105.6 µs**（−37% / −34%） |
| 5080 smem / 40 ms 内核 | — | 88.8 / 110.5、87.6 / 105.2 µs |

恢复脉冲 0、错误 0；多队列通过；quick 回归 + 专项 143 / 143。后来在 v61 浸泡中经历约 196 万次挂起，0 错、0 Xid。

一个插曲：vLLM 3B 的 A / B（v59）显示新版 TTFT 3.0 → 3.5 ms、脉冲 +22%，据此推断“多流 context 中原来的 30 µs 顺带让其他流正在恢复的 warp 离开处理程序”，于是把快速路径限定在单流 context（`StreamCount() <= 1`）。**这个推断后来被证明没有依据**：A / B 中的环境变量根本没传到进程（专题 10）。

#### 8.3 负结果：驱逐时间不受统一寄存器保存支配（R2-33）

短等待之后，`wait-drain`（约 47 µs）成了最大的一段。每个 warp 的统一寄存器洞穴固定保存 64 个 UR（外加谓词与收敛屏障），猜测它对寄存器少的内核占比较大。临时开关只保存前 16 个 UR（UR7 用于中转谓词，必须保留）：5060 单队列竞态中 `wait-drain` 51.5 / 55.7 µs，全量保存时 47.7 / 64.1 µs，差异在噪声内。结论：驱逐时间主要不在 UR 保存。开关已删除。【实测】

#### 8.4 驱逐时间的扩展性与时延模型（R2-34，v62，5080，单租户）

改变驻留规模，看 `wait-drain` 怎么变：

| 驻留（CTA × 线程） | 每 SM warp 数 | `wait-drain` | 挂起 p50 |
|---|---:|---:|---:|
| 84 × 64 | 2 | 26.7 µs | 61.9 µs |
| 84 × 256 | 8 | 32.5 µs | 67.2 µs |
| 168 × 256 | 16 | 48.9 µs | 83.5 µs |
| 84 × 1024 | 32 | 75.8 µs | 110.4 µs |

（这组数据测于 R2-30 开启时，所以不含 stage 5 的固定等待。）`smem` 模式在此基础上多 5–9 µs（共享内存转储）；其余阶段不随规模变化（`wait-trap-inflight` 约 6.6、栅栏约 6.2、读控制头约 5.1 µs）。

`wait-drain` 对每 SM warp 数几乎是线性的：约 23 µs 固定 + 约 1.6 µs / warp。可变部分折算的保存带宽约为 DRAM 带宽的 25%，说明处理程序的保存是**延迟受限**而非带宽受限。

**代码分析**：寄存器保存洞穴（`BuildRegCascadeCave`）已经是最优结构——按 `SR_REGALLOC` 用 `BRX` 跳进展开的、彼此独立的 64 位存储序列，只保存实际分配的寄存器（探针内核每线程约 10 条存储）；UR 保存已被 R2-33 排除。所以每个 warp 约 1.6 µs 的开销，最可能在**驱动自带的 trap 处理程序序言 / 尾声**（每次陷入都会执行，不在我们修补的洞穴里），无法安全地改。【代码 + 推断】

#### 8.5 短等待被撤销：它会让真实模型算错（R2-37）

最终构建的 full 回归（v65）**290 / 291**，唯一失败是 `S9-ppl-glb-lv3`：GLB 多进程，LP 计算困惑度，每次运行 5–10 次 LP 结果错误，HP 全对。这个测试此前 21 次运行全部通过（11-26 至 v56）。

按提交二分（在 5080 上按提交重新构建，每个提交跑 2 次）：

| 提交 | 结果 |
|---|---|
| `0b30566`（v56 的构建） | 通过 |
| `5f2ba4c` | 通过 |
| `2fee787` | 通过 |
| `cd42971` | **失败**（6 / 7 次错） |

从 `2fee787` 到 `cd42971`，除了文档提交，唯一的代码改动就是 R2-30——**是短等待**。

为什么之前做的“旧等待”对照（A66）也失败了？因为对照的环境变量没传到进程（专题 10），它跑的其实也是短等待。用正确的写法重做（v68）：

| 配置 | 结果 |
|---|---|
| 困惑度 LP（GLB），短等待关 × 3 | **3 / 3 通过**，LP 0 错 |
| 同上，强制开短等待（`=5`）× 2 | **2 / 2 失败**，LP 7 / 6 次错 |

因果确认。【实测 + 二分】

**机理**（推断，与二分一致）：短等待只保证 `trap_inflight` 已归零，但 warp 递减计数之后，还要执行**驱动 trap 处理程序的尾声**才能返回用户代码。如果脉冲恰好落在这段时间内，这个 warp 会**错过脉冲**，而同一 CTA 的其他 warp 已被驱逐——CTA 只被**部分驱逐**。部分驱逐的 CTA 恢复时，错过脉冲的 warp 的现场没有被保存，结果静默出错。

这推翻了 R2-30 当初“最坏情况只是时延”的推理：错过脉冲的不是整个 CTA（那样确实只会停滞、触发恢复脉冲），而是 CTA 里的**一部分 warp**。合成内核（alu / smem）的 CTA 内 warp 之间没有协作，部分驱逐不会暴露；真实模型内核（多 warp、CTA 内同步）会暴露。

**处理**：短等待默认关闭（`XSCHED_SM120_SETTLED_RESTORE_GUARD_US=-1`，一直使用 30 + 轮询 + 30 µs），仅保留为实验开关。单租户挂起时延回到约 130 µs。代码中的注释：

```cpp
// R2-37: DEFAULT OFF (-1). The short settle (R2-30) corrupted a real model LP (GLB perplexity test S9-ppl:
// 5-10 wrong LP iterations per run on the RTX 5080; bisected to this change), although ~1.96M synthetic
// suspensions were clean: a warp that has left Cave 1 but is still in the trap-handler epilogue can miss the
// pulse, so its CTA is evicted only partly. Kept as an experiment only (>= 0 = guard in us). The earlier
// "single stream only" condition came from an invalid A/B (the env var never reached the process, v59).
```

#### 8.6 当前的时延模型

单租户挂起时延 ≈

| 项 | 约 | 能否由软件降低 |
|---|---|---|
| 主机侧与各等待阶段 | 35 µs | 少量（已多轮优化） |
| 上次恢复后的固定等待（stage 5） | 55 µs | **不能安全降低**（R2-37） |
| 固定驱逐时延（脉冲投递、陷入、完成通知） | 23 µs | 不能 |
| 每 SM 驻留 warp 数 × 1.6 µs | 视负载 | 在驱动处理程序序言 / 尾声中，不能安全修改 |

验算：alu 测试 168 × 256（每 SM 16 个 warp）→ 35 + 55 + 23 + 16 × 1.6 ≈ 139 µs，实测 p50 约 130–132 µs，量级一致。

可用于容量规划：寄存器多、驻留 warp 多的内核，按上式估算挂起时延。**结论：单租户挂起时延在当前机制下已接近下限。**

#### 8.7 要点

- **“最坏情况只是变慢”的推理必须验证**：它假设的失效单位（整个 CTA）比实际的失效单位（单个 warp）粗。
- **合成内核的大样本不能替代真实模型**：196 万次合成挂起 0 错，真实模型每次运行 5–10 次错。之后 quick 回归加入了真实模型逐位测试（R2-39）。
- **我们不控制的代码（驱动处理程序的序言 / 尾声）决定了两件事**：时延的下限，以及等待不能再缩短的原因。
- 一次被撤销的优化也有价值：它留下了精确的时延分解和时延模型。

---
### 专题 9　源码审查：测试覆盖不到的问题（R2-35、R2-36）

#### 9.1 为什么要专门审查

第二轮的改动在实现时都经过了测试，但从未有人从头到尾读过一遍。测试只能覆盖设计者想到的场景；审查能找到“没人想到要测”的路径。审查对象是第二轮约 570 行源码改动，以及第一轮的保持内核。

#### 9.2 审查发现（R2-35）

| # | 发现 | 类别 | 处理 |
|---|---|---|---|
| 1 | arena 空闲释放的恢复窗口（专题 3.5） | **真实缺陷**，测试从未覆盖 | 修复；因残余 Xid 109 改为默认关闭 |
| 2 | 跨流扫描放在挂起的关键路径上（持锁、武装之前），`cuMemUnmap` / `cuMemRelease` 几十到几百 µs 会加到一个不相干的挂起上 | 性能问题 | 移到恢复路径（`SweepIdleArenas`） |
| 3 | R2-30 的快速等待假设别的进程的脉冲打不到本流正在恢复的 warp。不同 context 之间成立（时间片 + 驻留栅栏），但 **MPS 客户端共享硬件 context**，不成立 | 前提不成立 | MPS 客户端不走快速路径（之后 R2-30 整体默认关闭） |
| 4 | 一处过时注释：只排空的恢复写成了 cmd 2 | 文档 | 改为 cmd 6 |

#### 9.3 保持内核的令牌回绕（R2-36）

**审查的推断**：保持内核循环的退出条件原来是 `flag >= token`（**无符号**比较）。令牌是 32 位、每次脉冲加 1。审查推断：2³² 次脉冲后令牌回绕到小值，而 flag 还停在大值上，此后**每个**保持内核都会立即退出，心跳门控每次超时、走回退路径——相当于悄悄关掉了保持内核和心跳门控。多队列高频时约 7.5 天可达。听起来很严重。

**反向对照推翻了这个推断**。用测试开关 `XSCHED_SM120_TEST_HOLD_TOKEN_START` 把起始令牌设在 2³² 前约 500 处，让回绕在测试中发生（5060，`FOREIGN_CTX=allow`，关闭切出即只排空以确保走心跳门控）：

| 配置 | 门控放行 / 超时 |
|---|---|
| 旧比较，跨越回绕 | 4,257 / **1** |
| 修复后，跨越回绕 | 4,198 / 0 |
| 不回绕的基线 | 4,215 / 0 |

原因是机制会**自愈**：回绕后第一个保持内核立即退出（门控超时 1 次），但随后 `EndPulseHold` 把 flag 写成新的小令牌，之后的比较都恢复正常。**实际影响只是每 2³² 次脉冲有 1 次走回退路径。**

**仍然修正**：改为回绕安全的比较 `(int32)(flag − token) >= 0`（PTX：`sub.u32 %r3, %r2, %r1; setp.ge.s32 %p0, %r3, 0;`），并跳过令牌 0（调用方把 0 当作“没有保持”）。5080 复核（v64）：外来进程 GEMM + 受害者，门控 / 超时 9,211 / 0（不回绕）与 9,195 / 0（起始令牌在 2³² 前约 1,000 处），双方 0 错；quick 回归 + 专项 138 / 138。【审查 + 实测】

#### 9.4 要点

- 测试之外还需要源码审查：恢复窗口缺陷是审查发现的，没有任何测试覆盖过那个时序。
- **审查结论还需要反向对照**：令牌回绕的严重程度被审查推断夸大了，构造出回绕的场景一测，影响只有 1 次回退。推断出的“严重”要用实验确认后再下结论。
- 审查也能纠正“设计前提”：R2-30 的快速等待隐含“不同 context 之间脉冲互不干扰”，在 MPS 下不成立。

---

### 专题 10　实验方法学：无效对照、二分定位与逐位比较（P3-j）

#### 10.1 一个让六组对照失效的 bash 细节（R2-37）

5080 上的实验都由守护运行器按“计划文件”执行，计划的每一行是一条 shell 命令，运行器用 `bash -c "$cmd"` 执行。有些行写成了：

```bash
VAR=x source ~/p3runs/env_regress_5080.sh && ... $PY test.py ...
```

在 bash 中，`VAR=x cmd` 这种前缀赋值**只作用于紧跟的那一个命令**——这里是 `source`。`source` 执行完后，`VAR` 不会留在 shell 里，后面的 Python 进程**根本读不到 `VAR`**。本地用最小示例确认：`VAR=-1 source f && python` 里读不到 `VAR`。

正确写法是让变量紧贴目标命令，或用 `export`：

```bash
source ~/p3runs/env_regress_5080.sh && VAR=x $PY test.py ...
source ~/p3runs/env_regress_5080.sh && export VAR=x && $PY test.py ...
```

审计所有计划文件，受影响的实验：

| 计划 | 想设置的 | 实际 | 影响 |
|---|---|---|---|
| v45 `R45-vllm-3b-foreign-swoff` | 切出即只排空关 | 开 | R2-13 的“关”数据无效 |
| v45 `R45-vllm-two-lv3` | `LV3_PEERS=allow` | 默认对等规则 | R2-13 的标签更正 |
| v48 vLLM idle-off | 空闲释放关 | 开 | R2-17 的开 / 关对比无效 |
| v59 / v60 vLLM old | 旧等待 | 新等待 | R2-30 中“vLLM TTFT 3.0 → 3.5 ms”的回归及据此加的“限定单流”条件没有依据 |
| A66 / A67 ppl 各开关 | 旧等待、空闲释放开、保持核关 | 默认 | 解释了它们为什么同样失败 |

v68 还顺带说明了 v59 的“3.0 → 3.5 ms”只是运行间波动：vLLM 的 LP 有 4 条流，快速路径本来就不生效，开 / 关短等待的 TTFT 3.1 / 3.4 ms 差异属于波动。

#### 10.2 按提交二分，而不是按开关排查

R2-30 的问题之所以能定位，靠的是**按提交二分**：在 5080 上逐个提交重新构建、各跑 2 次。按环境开关排查（A66 / A67）因为上面的 bash 问题全部失效，而且即使写法正确，开关也只能验证“你怀疑的那个”，二分能找到“你没怀疑的那个”。规则：一直通过的测试突然失败时，先按提交二分。

为安全起见，二分脚本去掉了 `rsync --delete`（避免误删远端目录中的其他文件）。

#### 10.3 逐位比较需要固定 vLLM 的 KV 容量

vLLM 根据剖析到的空闲显存决定 KV 缓存块数。块数不同 → 调度批次的组成不同 → 数值上的近平局（两个候选 token 概率几乎相等）可能翻转，产生“流畅但不同”的输出（例如 “outlines” 与 “discusses” 互换）。这不是抢占的错，第一轮已有记录（K-63 – K-66、K-104）。

R2-30 的 v59 中 LP 出现过这种单提示词替换（新版 3 / 3 次，**旧版也有 1 次**），一度被怀疑是短等待的问题。用 `--lp-kv-blocks 200` 固定 KV 容量、并使用对应的参考答案重测后（v60），翻转不再出现。规则：vLLM 的 LP 逐位比较一律固定 KV 容量。

#### 10.4 用不变量而不是统计（R2-26）

见专题 7.7。罕见错误（3 / 660 对 0 / 450，p ≈ 0.2）无法用统计证明修复有效；检查机理所预言的不变量（流空闲时 CTA 状态项全为零）在每次运行中都能给出确定的是 / 否。

#### 10.5 用真实模型验收（R2-39）

R2-30 的教训：合成竞态内核约 200 万次挂起和 quick 回归都没有发现它，只有 full 回归里的真实模型测试发现了。于是 quick 回归的 SYN 组新增 `SYN-real-ppl-glb-lv3`：GLB 多进程，HP 与困惑度 LP 分进程，LP 每次迭代都与进程内原生结果逐位比较，约 20 s。5080 上最终代码 quick 回归 136 / 136（v70）。以后对 trap 路径做任何性能改动，quick 回归就能覆盖真实模型内核（多 warp CTA、块内同步）。

#### 10.6 时间记录

第二轮工作日志中约从 v46 起的条目，时间标签是会话中估算的，越往后偏得越多，最后写到了“12-06”；准确时间以 5080 守护运行器日志的时间戳为准（服务器时钟与本机一致），第二轮实际在 2026-12-03 12:50 – 12-04 03:40 CST 完成。规则：日期取自 `date` 或日志时间戳，不靠推算。（附带核实：full 回归 291 项测试本身只需约 15 分钟，quick 回归近 2 小时主要是运行器每项之前等待“GPU 上没有他人进程”的时间。）

#### 10.7 要点

| 规则 | 起因 |
|---|---|
| 环境变量紧贴目标命令 | 六组对照因 `VAR=x source …` 失效 |
| 一直通过的测试突然失败，先按提交二分 | R2-30 |
| 性能优化用真实模型逐位测试验收 | R2-30（合成内核 196 万次 0 错） |
| vLLM 逐位比较固定 KV 容量 | 近平局翻转（K-63） |
| 罕见错误查不变量，不靠统计 | CLC（R2-26） |
| 审查推断的严重程度用反向对照确认 | 令牌回绕（R2-36） |
| 交替 A / B，而不是先跑完 A 再跑完 B | 消除温度、频率、他人负载随时间的漂移 |
| 时间取自时钟或日志 | 日志时间标签漂移 |

---

### 专题 11　覆盖面调研与暂缓项：cluster 内核、超大网格（P2-c、P2-d、P3-e）

#### 11.1 覆盖面调研（R2-23，5060）

在一个 Level-3 队列上跑约 40 种算子变体，记录路由统计：

- mm（16 / 128 / 1 / 4096 / 8192 的各种形状 × bf16 / fp16 / fp32 / tf32）；
- FP8 `_scaled_mm`（tensorwise / rowwise × 3 种形状）、int8 `_int_mm`、bmm；
- 三种 SDPA 后端；
- layer_norm / softmax / cross_entropy / topk / sort / cumsum / nonzero；
- conv3d / 深度卷积 / 转置卷积；
- `torch.compile`（max-autotune，Triton 内核）。

发现：

1. **没有任何一个走 `lv1_cluster`**：本栈（PyTorch + cuBLAS / cuDNN / CUTLASS / Triton，sm_120）的常见算子不启动 thread block cluster。
2. **FP8 rowwise `_scaled_mm` 是 TMA / mbarrier 内核**（tensorwise 是普通内核），自动走只排空。但挂起 p50 只从 9.4 降到 8.7 ms，约等于内核剩余时间，推断是**持久化内核**：CUTLASS 3.x 的 TMA warp-specialized GEMM 默认用持久化 tile 调度。（此处 CUPTI 不支持 sm_120，nsys 生成了 3.6 GB 未转换的流，没能拿到 grid，是根据时延推断。）这条线索引出了专题 7。

#### 11.2 P2-c：cluster 级排空 —— 需要 cluster 共识的 Guardian（暂缓）

**为什么不能直接套用只排空**（R2-09）：只排空依赖“每个 CTA 在入口读 cmd、各自决定”。同一 cluster 的 CTA 同时启动、各自读 cmd；主机写 cmd 的时刻若恰好落在两次读之间，同一 cluster 会出现一部分 CTA 运行、一部分在入口退出。运行的 CTA 随后在 `barrier.cluster` 上等不到退出的 CTA（**挂死**），或访问已退出 CTA 的分布式共享内存（DSMEM，非法地址）。概率小，但后果是挂死，不可接受。

**可行方案**：cluster 共识的 Guardian 变体——rank 0 读 cmd，经 DSMEM 写到各 rank 的共享内存，`barrier.cluster.arrive/wait` 之后所有 rank 用同一个决定。`barrier.cluster` 与 `mapa` 在 cluster 大小为 1 时也合法，所以可以做成只给 cluster 内核用的变体；但要保持处理程序依赖的固定偏移（`kGuardianBarOff` 等），需要重新排布 80 个槽位。工作量约 1–2 周。

**暂缓理由**：当前负载中 cluster 内核为 0（vLLM 路由统计、约 40 种算子调研）。【分析】

#### 11.3 P2-d：极大网格只重发未完成部分 —— 通用形态不可行（R2-24）

恢复时整网格重发、已完成的 CTA 在入口早退，每百万 CTA 约 2 ms（K-106）。“只重发未完成部分”需要以偏移后的较小网格重发，并改写所有 `S2R SR_CTAID` 读取（加基址偏移）。但：

- 较小的网格会改变 `gridDim`：grid-stride 循环（`i += gridDim.x * blockDim.x`）与按 gridDim 分块的归约会算错；
- `gridDim` 在 SASS 里多数是常量 bank 操作数（`c[0x0][0xc]` 等），直接嵌在任意指令里，无法像 `S2R` 那样逐点改写。

所以只对“经 SASS 扫描确认不读 nctaid / gridDim 常量”的一维内核可行（例如 PyTorch 的 `vectorized_elementwise_kernel`）。收益只在百万级 CTA 内核上明显（每次挂起 +2–4 ms），而新饥饿保护已保证它们的活性。**结论**：通用形态不可行，受限形态暂缓。【分析】

#### 11.4 跨进程 TSG 方式（P1-b(3)）

第一轮 E3（K-93、K-97）已给出跨进程时“TSG 时间片置 0”与 Mode 5 接近的数据。切出即只排空使有外来 context 时 Mode 5 路径的脉冲减少约 95%，两者在跨进程场景的差别进一步缩小。部署建议不变：非 MPS 的跨进程可选 TSG 方式，进程内与 MPS 用 Mode 5。

---

### 专题 12　最终验证：回归、浸泡与跨卡复核

#### 12.1 回归测试的组成

`regress_p3.py --suites full`（291 项）：

| 子集 | 内容 | 项数 |
|---|---|---:|
| SYN | 机制测试（部分退出、收敛屏障、压力、每次调用、图抢占、事件桥、驱动内核、MPS、对等、FP8-CLC、cuDNN 只排空、真实模型困惑度…） | 26（v70 起 27） |
| S1 | 库算子 | 45 |
| S4 | — | 6 |
| S5 | 真实 DNN 训练：ViT、Swin / ConvNeXt、分割 / 检测算子、AMP + fused AdamW、长程收敛、`torch.compile` 默认与 CUDA 图、LSTM / 扩散 | 8 |
| S6 | 真实 LLM | 9 |
| S7 | 生产算子 × 5 轮 | 145 |
| S8 | 同进程 HP / LP 服务 | 16 |
| S9 | 多进程 HP / LP（GLB 等） | 8 |
| ACC | 重复性 | 28 |

`--suites quick`（136 项）包括 SYN、S1、S4 与部分 S7（例如 v54 中 SYN 26、S1 45、S4 6、S7 58），v70 起 SYN 组加入真实模型逐位测试 `SYN-real-ppl-glb-lv3`。

#### 12.2 结果总表

| 运行 | 代码 | 内容 | 结果 |
|---|---|---|---|
| v56 | 第二轮全部默认（R2-30 尚未加入） | full 回归 | 291 / 291（R2-29） |
| v61 | `cd42971`（**R2-30 开**） | 合成为主的浸泡 | 约 196 万次挂起、181 万次脉冲，0 错、0 Xid（R2-31） |
| v65 | `fa4396b`（R2-30 开） | full 回归 | **290 / 291**（`S9-ppl-glb-lv3` 失败）→ 引出 R2-37 |
| v68 | R2-30 关 / 强制开 | 因果确认 | 关 3 / 3 通过；开 2 / 2 失败 |
| **v69** | **`8830ebd`（最终）** | full 回归 | **291 / 291**（含此前失败的 S9-ppl-glb-lv3，R2-38） |
| **v70** | 最终 | quick 回归（含真实模型测试） | **136 / 136**（R2-39） |
| v71 | 最终 | 饥饿保护新旧 A / B，5 种真实负载 × 4 | 20 / 20 逐位正确（R2-40） |
| **v72** | 最终 | 真实模型为主的浸泡 | **49 / 49**（R2-41） |
| 5060 | 最终 | 跨卡真实模型复核 | **8 / 8**（R2-42） |

**v61 浸泡明细**（R2-31；注意构建中 R2-30 仍开着，单租户时延因此偏低）：

| 场景 | 挂起次数 | 脉冲 | 结果 |
|---|---:|---:|---|
| 单租户 smem，600 s | 618,379 | 617,466 | p50 83.8 / p99 108 µs，0 次恢复脉冲 |
| 单租户 alu，600 s | 622,296 | 621,298 | p50 77.8 / p99 102 µs |
| 时间片 duty 25% / 50% | 259,244 / 216,673 | 254,435 / 208,216 | 0 错 |
| 繁忙对端 2 ms / 40 ms | 136,684 / 103,806 | 16,608 / 90,267 | 0 错（40 ms 时 157 次恢复脉冲） |
| 多队列 8,000 步 | — | 7,580 | 通过 |
| mbar 混合 / cuDNN / FP8（CLC）+ 对端 | 300 / 300 / 200 | — | 0 错、0 陈旧状态、输入完好、销毁后原生重算正确 |
| 外来 context GEMM | 29,213 | 752 | 聚合者与受害者都 0 错 |
| vLLM 3B（固定 KV）/ 7B | — | 3,336 / 2,413 | 200 / 200、100 / 100，LP 0 错 |

**v72 浸泡明细**（R2-41，最终代码）：

| 场景 | 次数 | 结果 |
|---|---:|---|
| 困惑度 LP，GLB（HP / LP 分进程） | 20 | 20 / 20 通过，LP 0 错 |
| 困惑度 LP，request 调度 | 10 | 10 / 10，LP 0 错 |
| S8 同进程服务（prefill / ppl LP 各 5 次） | 10 | 10 / 10，bad = 0 |
| vLLM 3B（固定 KV）/ 7B | 3 / 1 | 200 / 200 × 3、100 / 100，LP 0 错；TTFT p50 3.2–3.5 ms |
| 单租户竞态 alu，300 s | 300,209 次挂起 | 0 错 |
| 时间片 duty 50% smem，300 s | 209,809 次挂起 | 0 错 |
| 多队列 8,000 步 | 7,633 次脉冲 | 通过，0 次恢复脉冲 |
| mbar 混合 + 对端 / cuDNN + 对端（只排空，陈旧状态扫描） | 300 / 300 | 0 错，0 陈旧项，输入完好 |

全部 0 Xid、0 跳过。

**5060 跨卡复核**（R2-42，Qwen2.5-0.5B）：

| 场景 | 次数 | 结果 |
|---|---:|---|
| 困惑度 LP，GLB，`FOREIGN_CTX=allow` | 3 | HP 20 / 20，LP 0 错；TPOT p50 8.4–8.7 ms（solo 8.7–8.9） |
| 困惑度 LP，request，`allow` | 2 | LP 0 错；同步挂起 p50 0.49–0.63 ms |
| S8 同进程 prefill / ppl LP，`allow` | 2 | bad = 0、recov = 0 |
| 困惑度 LP，GLB，默认（`fence`） | 1 | LP 0 错 |

桌面卡默认（`fence`）时，图形客户端会扣住脉冲，Level-3 实际退化为 Level-1 语义；所以主要用 `allow` 让 Level-3 真正发脉冲，另跑 1 次默认作对照。全部 0 Xid。

#### 12.3 要点

- 最终代码有四类独立证据：full 回归、含真实模型的 quick 回归、真实模型浸泡、跨卡复核。
- v61 那次 196 万次的浸泡**不是最终代码**的证据（R2-30 开着），文档中已在所有引用处注明。
- 两种规模不同的 Blackwell 消费卡（30 SM 桌面卡、84 SM 无显示卡）上，最终默认对真实模型都逐位正确。

---

### 专题 13　内核级 FECS 标签：K-77 / DEF-27 硬件机理的下一步（P3-d）

#### 13.1 还没解释的问题

第一轮查明并规避了两个条件，但硬件层面的“为什么”还没观察到：

- **DEF-27**（Xid 109）：旧挂起路径中“cmd 写入在 LP 时间片开始时才落地 + 写入后约 200 µs 才发脉冲”的时序组合致命。拷贝引擎写入或精确等待任一项即可消除，但为何“时间片开始后约 200 µs 的脉冲”致命，未直接观察到。
- **K-77**（静默损坏）：脉冲在本 context 刚被切回（p50 3.7 µs）时发出，会损坏 cutlass_80 WMMA GEMM 的现场；心跳门控（连续驻留 ≥ 50 µs，脉冲距切入 p50 57.8 µs）消除了它。哪一部分硬件状态在切入后最初几微秒尚未就绪，仍未知（候选：H-06“共享内存保存循环之前未等待在途 `cp.async`”、H-07“切回时共享内存 / 异步拷贝状态的恢复尚未完成”，现象更支持后者）。

直接回答这些问题，需要看到上下文切换的细节：本 context 被切出时，在途 CTA 是被跑完（WFI）、在 CTA 边界停下（CTA 抢占）、还是在指令级保存（CILP）？FECS 的上下文切换跟踪里有 `FE_ACK_WFI / GFXP / CTAP / CILP` 标签能直接回答——但用户态拿不到。

#### 13.2 关键代码事实（R2-43）

第一轮已用 root 在用户态实现了非注入的 FECS 读取器（`probes/fecs_reader_rd.c`，K-108），但只拿到 SIMPLE 级别的标签。读开源驱动找到原因（`src/nvidia/src/kernel/gpu/gr/fecs_event_list.c`）：

```c
bKernel = pCallContext->secInfo.privLevel >= RS_PRIV_LEVEL_KERNEL;
bSelectLOD = bKernel;
#if defined(DEBUG) || defined(DEVELOP) || defined(NV_VERIF_FEATURES)
bSelectLOD = NV_TRUE;
#endif
...
if (bSelectLOD) { switch (levelOfDetail) { case ..._LOD_FULL: ... case ..._LOD_COMPAT: ... case ..._LOD_CUSTOM: ... } }
// 否则固定为 SIMPLE
```

- 只有**内核特权**（`RS_PRIV_LEVEL_KERNEL`）的客户端才能按请求选择 FULL / COMPAT / CUSTOM 级别；root 的用户态客户端被降为 SIMPLE。只有 DEBUG / DEVELOP 构建对所有客户端放开。
- 我们的读取器请求的是 FULL（`lod = 0`），但被降级，所以看不到 FE_ACK_CTAP / FE_ACK_CILP。
- 记录分发时，对非内核绑定还会把 `userInfo == 0`（内核 context）的记录脱敏；这不影响本进程自己的 context。
- **这段逻辑在 CPU 侧 RM（`nvidia.ko`）执行，不经 GSP 固件**——所以改一行（`bSelectLOD = bKernel || bAdmin;`）就能让 root 客户端拿到 FULL 级别标签。【代码】

#### 13.3 5080 的驱动情况（只读检查）

| 项 | 值 |
|---|---|
| 内核模块 | 开源模块 580.95.05（`Dual MIT/GPL`），DKMS 安装在 `/lib/modules/6.17.0-40-generic/updates/dkms/` |
| 内核头文件 | 已在 |
| 模块依赖 | `nvidia` 被 `nvidia_uvm`、`nvidia_modeset`（再被 `nvidia_drm`）引用 |
| `nvidia-persistenced` | 运行中 |
| `kernel.panic` / `kernel.panic_on_oops` | 0 / 0——内核崩溃后**不会自动重启**，远程机器会一直挂着 |

替换模块需要卸下整套驱动，必须在 GPU 完全无人使用时进行。仓库根目录只有 550.163.01 与 595.99.02 的源码，需要取与 5080 完全一致的 580.95.05 源码（内核模块必须与 GSP 固件版本一致）。

#### 13.4 可恢复的执行方案

用户已有条件地授权：**可恢复，且 5080 上没有其他用户和任务**。2026-12-04 03:30 检查时有 4 位其他用户在线或有常驻进程，条件不满足，未执行。方案：

1. **准备**：取 580.95.05 开源模块源码，改 `bSelectLOD = bKernel || bAdmin;`，在临时目录编译（`make modules`，指向已有的内核头文件）。
2. **前置检查**：`who` 中没有其他用户；`ps` 中没有其他用户的进程；`nvidia-smi` 中没有计算进程。三者都满足才继续。
3. **可恢复性保障**：
   - 改过的模块**不安装**进 `/lib/modules`、不动 DKMS——重启必然回到原驱动；
   - 实验期间临时设 `kernel.panic=10`、`kernel.panic_on_oops=1`，崩溃后 10 秒自动重启，而不是挂起。
4. **加载**：停止 `nvidia-persistenced`；依次 `rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia`；`insmod` 改过的 `nvidia.ko` 与同次编译的 `nvidia-uvm.ko`。
5. **实验**：FECS 读取器以 FULL 级别绑定，配合 K-77 场景（切出期间武装、切回后脉冲）与 DEF-27 场景，记录 FE_ACK_CTAP / CILP 与 SAVE_END / RESTORE_START 的时序。
6. **恢复**：`rmmod` 改过的模块 → `modprobe` 原模块（`nvidia`、`nvidia_uvm`、`nvidia_modeset`、`nvidia_drm`）→ 启动 `nvidia-persistenced` → 还原 sysctl → 用 `/proc/driver/nvidia/version` 与 `modinfo` 确认回到原驱动。

#### 13.5 期望能回答的问题

| 问题 | 需要的标签 |
|---|---|
| 本 context 被切出时，在途 CTA 是跑完、在 CTA 边界停、还是指令级保存？ | FE_ACK_WFI / CTAP / CILP |
| 切回后多久保存的状态才完全恢复（K-77 窗口的真实宽度）？ | RESTORE_START / 完成 与脉冲时刻的对比 |
| DEF-27 的“时间片开始后约 200 µs”对应切换的哪个阶段？ | 切换各阶段的时间戳 |

这些答案不会改变当前默认（触发条件都已规避），但能把“规避”变成“理解”，并为将来放宽心跳门控等保守措施提供依据。

---

### 专题 14　模型架构通用性：已准备的第三轮测试（P4-a）

#### 14.1 缺口

到目前为止，真实模型逐位验证只覆盖 Qwen2.5（0.5B / 3B / 7B-AWQ），一个架构家族。不同架构会引入完全不同的内核类型，而专题 7 已经说明，一种新内核结构就可能打破 Level-3 的前提。

#### 14.2 准备的模型

| 模型 | 架构 | 新增覆盖 | 5080 上的状态 |
|---|---|---|---|
| Qwen3-1.7B | Qwen3（QK-norm） | 新一代注意力结构 | 已下载 |
| SmolLM2-1.7B-Instruct | Llama | 最常见的架构 | 已下载 |
| Granite-3.1-1B-A400M-Instruct | MoE | `fused_moe` Triton 专家内核 | 已下载 |
| Granite-4.0-H-1B | Mamba2 混合 | SSM 扫描内核 | 部分下载 |
| Qwen3-1.7B-FP8 | FP8 块量化 | 真实模型里的 FP8 GEMM（检验 CLC 路由） | 未下载 |

5080 不能直连 huggingface.co，需经 `HF_ENDPOINT=https://hf-mirror.com`。已下载的约 9.5 GB 在 5080 本人的 HF 缓存中。

#### 14.3 方法

每个模型依次运行（`bench_vllm_mp_p35.py`）：

1. `--mode ref`：原生参考答案（不加载 XSched）；
2. `--mode glb-lv1` 一次：**对照**。如果它也和参考不一致，问题在模型自身的非确定性，与 Level-3 无关；
3. `--mode glb-lv3` 三次：Level-3 逐位比较。

沿用 3B 的固定 KV 参数 `--lp-util 0.6 --n-req 200 --lp-kv-blocks 200`，参考目录按模型分开。基准已补上 `lv3_drain` 与 `lv1_clc` 路由统计（`f06fa32`），可以直接看出每个模型有多少内核走只排空、有多少因 CLC 退回 Level-1——这本身就是一份“各架构内核类型分布”的数据。

2026-12-04 03:40 按用户指示（5080 上有其他用户的任务）停止，未运行。

---
## 第 3 部分　设计原理与方法论

### 3.1 设计原则

第二轮的各个决定背后有一组反复出现的原则。下表列出每条原则、它的理由，以及它在哪些专题中起了作用。

| # | 原则 | 理由 | 体现 |
|---|---|---|---|
| 1 | **先找已有机制中的不对称，再考虑改处理程序** | 处理程序是在驱动代码洞里手写的 SASS，改动风险高、难验证；已有的不对称往往能直接提供新语义 | 只排空（cmd 3）一条处理程序指令都没改（专题 1） |
| 2 | **不发脉冲的操作碰不到任何人** | 脉冲是全卡广播，所有锁、租户检查、门控都是为它服务的；不发脉冲就不需要这些 | 只排空省掉锁、租户检查、arena（专题 1）；切出即只排空（专题 2） |
| 3 | **用设备端的事实做判断，不用主机侧的推测** | 主机看到的是“提交了什么”，GPU 上执行的是“流里最早没完成的那个” | 饥饿保护按控制头里的头部内核判定（专题 4）；陈旧状态按控制块不变量检查（专题 7） |
| 4 | **判定与回退的粒度要一致** | 判定看头部内核，回退却等全部在途，会把一个小问题放大成几百毫秒 | 饥饿保护只等头部内核（专题 4） |
| 5 | **保护机制只保证活性，公平属于调度策略** | 让保护机制顺带提供份额，会在 HP 优先与 LP 吞吐之间做出隐含的、不可调的取舍 | 饥饿保护 T = 200 ms（专题 4） |
| 6 | **透明抢占的前提要显式检查；不满足就退回内核边界** | 逐 CTA 重放要求 CTA 相互独立；不满足时的错误是静默的 | CLC 内核扫描 opcode 走 Level-1；cluster 内核走 Level-1（专题 7、11） |
| 7 | **每份状态都要有明确的清理点，清理要有条件** | 状态项按流共享、跨内核存活，没有清理点就会被后来的内核误读；无条件清理会破坏“恢复中途再挂起”的状态 | `sm120_cond_clear_ctas` 只在 cmd 仍为 6 / 2 时清（专题 7） |
| 8 | **主机侧状态与 GPU 侧状态之间有时间差** | 主机“已入队”不等于 GPU“已执行”；回收 GPU 可能访问的资源前，要确认 GPU 侧已用完 | arena 恢复窗口：释放前 `StreamQuery`（专题 3） |
| 9 | **不在 warp 可能处于处理程序中时改动它可能访问的映射** | 处理程序中的 warp 正在读写 arena；VMM 映射变化与之重叠可能导致 Xid 109 | 空闲释放默认关闭；若重新启用应在脉冲锁下进行（专题 3） |
| 10 | **推理“最坏情况”时，失效单位要取到最细** | “错过脉冲”的单位是单个 warp，不是整个 CTA；按 CTA 推理会得出“只是变慢”的错误结论 | R2-30 短等待被撤销（专题 8） |
| 11 | **保守的在途保护：宁可多排空，不可误驱逐** | 驱逐一个不能驱逐的内核是静默错误；多排空只是稍慢 | `DrainOnlyInFlight` 让整个挂起按只排空处理（专题 1） |
| 12 | **收益小、风险高的功能默认关闭** | 默认值决定绝大多数用户的体验；可选功能留给明确需要的人 | arena 空闲释放、短恢复等待、CTA 抢占模式、CLC 只排空 |
| 13 | **一个信号只用在它真正可靠的地方** | 驻留栅栏的等待时长能说明“开始时在不在”，不能说明“连续驻留多久” | 切出即只排空用栅栏；心跳门控用心跳（专题 2） |

### 3.2 方法论

| 方法 | 做法 | 起因 / 例子 |
|---|---|---|
| **不变量检查** | 从机理推出一个必须成立的性质，在每次运行中直接检查 | CLC：3 / 660 vs 0 / 450 统计不显著，陈旧状态扫描给出决定性证据（R2-26） |
| **反向对照** | 构造出被怀疑的条件，测量真实影响 | 令牌回绕：审查推断“严重”，构造回绕后实际只有 1 次回退（R2-36） |
| **分类实验** | 设计一个能把两类原因分开的实验 | 销毁后原生重算区分“抢占路径的错”与“上下文损坏”（R2-28）；长 CTA 区分“不能驱逐”与“没东西可驱逐”（R2-18） |
| **隔离矩阵** | 逐个去掉条件，看错误是否消失 | CLC：不挂起只被打 / 不插桩 / 无对端，三者都 0 错，只剩“部分排空 + 重放”（R2-25） |
| **按提交二分** | 一直通过的测试突然失败时，逐提交重建重跑 | R2-30 定位到 `cd42971`（R2-37） |
| **真实模型验收** | trap 路径的任何性能改动都要跑真实模型逐位测试 | 合成 196 万次 0 错、真实模型每次 5–10 错（R2-37、R2-39） |
| **跨平台对照** | 同一实验在两种卡上跑 | 长 CTA 尾延迟只在桌面卡上出现（R2-20） |
| **交替 A / B** | A、B 交替运行，而不是先跑完 A | 消除随时间漂移的因素（温度、频率、他人负载）（R2-40） |
| **固定 KV 容量** | vLLM 逐位比较时 `--lp-kv-blocks` 固定 | 近平局翻转（K-63、R2-30 插曲） |
| **环境变量紧贴命令** | `source env && VAR=x python …` | 六组对照失效（R2-37） |
| **证据等级标注** | 每条结论标【实测】【代码】【推断】等 | 让读者知道哪些可以直接依赖 |
| **安全运行规程** | 共享卡用守护运行器；只按 PID 终止自己的进程；口令只经标准输入；桌面卡不做高频多队列压测 | 共享服务器与桌面的安全 |

### 3.3 我们曾经错在哪里：更正记录

记录错误与更正，和记录结论同样重要。下面是第二轮中被后来的证据推翻或修正的说法：

| 原来的说法 | 更正 | 怎么发现的 |
|---|---|---|
| 只排空的恢复走 Mode 1 重放（cmd 2）（R2-01） | 实际走 cmd 6；没有状态 5 时两者行为相同 | 排查 CLC 时读 `PrepareRestore`（R2-25） |
| R2-13 中“切出即只排空关闭时 vLLM + 外来进程 53.2 / 6.0 ms” | 无效：变量没传到进程，两次都是“开” | 计划文件审计（R2-37） |
| R2-13 / R2-14 中“两个 Level-3 进程（`allow`）” | 实际是默认对等规则 | 同上 |
| R2-17 中空闲释放“开 / 关”的 vLLM 对比 | 无效（两组都开）；“arena 是工作集”的结论仍成立 | 同上 |
| R2-30：“vLLM TTFT 3.0 → 3.5 ms，所以快速路径限定单流” | 没有依据（变量没传到进程）；差异是运行间波动 | 同上 + v68 |
| R2-30：“最坏情况只是变慢，不影响正确性” | 错误：warp 级的部分驱逐会让真实模型静默出错；R2-30 默认关闭 | full 回归失败 + 二分（R2-37） |
| R2-31：“最终构建浸泡约 196 万次挂起” | 那次构建中 R2-30 开着，不是最终代码的证据；最终代码的浸泡是 v72 | 回退 R2-30 之后复查（R2-41） |
| R2-34：“重写保存序列最多能省 10–15 µs” | 读代码发现寄存器保存洞穴已是最优结构，每 warp 开销在驱动处理程序序言 / 尾声，无法安全改 | 代码分析（R2-34 补充） |
| R2-36 审查推断：“令牌回绕后保持内核与心跳门控被悄悄关掉” | 机制会自愈，实际每 2³² 次脉冲只有 1 次回退 | 反向对照 |
| R2-16：“空闲释放默认 2000 ms” | R2-35 起默认关闭；3 处文档曾未同步，已更正 | 代码审查 + 文档一致性检查 |
| 工作日志中约从 v46 起的时间标签（最晚写到“12-06”） | 实际在 12-03 12:50 – 12-04 03:40 CST | 对照守护运行器日志时间戳 |

---

## 第 4 部分　现状与参考

### 4.1 默认配置与环境变量

**第二轮新增或改变的环境变量**：

| 变量 | 默认 | 作用 | 专题 |
|---|---|---|---|
| `XSCHED_SM120_MBARRIER_DRAIN` | 1 | mbarrier / TMA 内核只排空；0 = 内核边界 | 1 |
| `XSCHED_SM120_CLC_DRAIN` | 0 | 1 = CLC 内核也走只排空（**仅实验用，会出错**） | 7 |
| `XSCHED_SM120_SWITCHED_DRAIN` | 1 | 挂起开始时本 context 不驻留就只排空、不发脉冲 | 2 |
| `XSCHED_SM120_FENCE_SETTLE_MIN_US` | 20 | 栅栏等待超过此值视为“开始时不驻留”（第一轮引入，第二轮复用） | 2 |
| `XSCHED_SM120_ARENA_IDLE_RELEASE_MS` | **0** | 可选：空闲流释放 arena 物理内存（R2-35 起默认关闭） | 3 |
| `XSCHED_SM120_STARVATION_LIMIT` / `_MS` | 8 / 200 | 饥饿保护：同一头部内核至少多少次挂起、持续多久才触发 | 4 |
| `XSCHED_SM120_STARVATION_HEAD_WAIT_MS` | 2000 | 触发时只等头部内核的上限；0 = 等全部在途 | 4 |
| `XSCHED_SM120_STARVATION_LEGACY` | 0 | 1 = 旧 OBS-23 保护（LP 吞吐优先） | 4 |
| `XSCHED_SM120_RESTORE_CLEAR_CTAS` | 1 | 恢复后有条件清零 CTA 状态项 | 7 |
| `XSCHED_SM120_SETTLED_RESTORE_GUARD_US` | **-1** | 短恢复等待（≥ 0 会损坏真实模型 LP，仅供实验） | 8 |
| `XSCHED_SM120_DEBUG_CODE_VERIFY` | 0 | 诊断：插桩代码完整性校验 | 7 |
| `XSCHED_SM120_DEBUG_INSTR_PAD_KB` | 0 | 诊断：插桩镜像之间留空隙，测试布局相关问题 | 7 |
| `XSCHED_SM120_TEST_HOLD_TOKEN_START` | 0 | 测试：保持内核起始令牌（验证回绕） | 9 |
| `XSCHED_SM120_RECOVERY_STALL_US` | 15000 | 流停滞多久后补发恢复脉冲（第一轮；第二轮评估后保持不变） | 6 |

**第一轮引入、第二轮仍然有效的主要默认**（详见主参考 §6）：`XSCHED_SM120_FOREIGN_CTX=fence`、`XSCHED_SM120_HEARTBEAT_GATE=1`（`FENCE_SETTLE_US=50`）、`XSCHED_SM120_ARENA_LAZY=1`、`XSCHED_SM120_BATCH_PREEMPT=1`、`XSCHED_SM120_PULSE_HOLD`（MPS 客户端默认不启动）、`XSCHED_SM120_HOLD_MAX_US=20000`。

### 4.2 诊断接口与计数器

| 导出函数 | 含义 |
|---|---|
| `XSm120GetRouteStats(buf, n, reset)` | 各路由的内核计数，顺序：`lv3_killable`、`lv1_mbarrier`、`lv1_coop`、`lv1_cluster`、`lv1_graph`、`lv1_uninstr`、`lv1_short_cta`、`lv1_glb`、`rf_full`、`lv1_rf_full`、`lv1_no_engine`、`starvation_lv1`、`lv1_name`、**`lv3_drain`**、**`lv1_clc`**（后两项为第二轮新增） |
| `XSm120DrainOnlyRounds()` | 只排空的挂起轮次 |
| `XSm120SwitchedSkips()` | 切出即只排空跳过的脉冲数 |
| `XSm120StarvationFallbacks()` | 饥饿保护触发次数 |
| `XSm120ArenaIdleReleases()` | arena 空闲释放次数 |
| `XSm120SettledRestoreFast()` | 短恢复等待的使用次数（默认关闭时为 0） |
| `XSm120DebugStaleCtaStates(&stale, &scanned, &busy)` | 扫描空闲流的陈旧 CTA 状态项 |
| `XSm120DebugVerifyCode(...)` | 从指令内存读回插桩镜像并比较（需 `XSCHED_SM120_DEBUG_CODE_VERIFY=1`） |
| `XSm120StageStats()` | 挂起路径各阶段累计耗时 |
| `XSm120Pulses()` / `XSm120RecoveryPulses()` | 脉冲 / 恢复脉冲总数 |
| `XSm120HeartbeatStats(&gates, &timeouts)` | 心跳门控放行 / 超时 |
| `XSm120MemStats(&ctrl, &arena, &retired, &streams)` | Level-3 显存 |
| `XSm120BatchStats(&ops, &streams)` | 批量抢占 |

另有 `XSCHED_SM120_EVICT_STATS=1`：统计每次确认挂起时的 Mode 5 驱逐 / Guardian 排空 / Mode 1 退出 CTA 数；配合 `XSCHED_SM120_PULSE_LOG` 写逐轮记录。

### 4.3 测试工具

| 工具 | 用途 |
|---|---|
| `kernels/mbarprobe.cu` | 自写 mbarrier + TMA 非幂等多波内核 |
| `test_mbarrier_drain_rd.py` | 只排空验证：`--workload mbar / cudnn-sdpa / fp8-rowwise`，`--peer`、`--mixed`、`--unsuspended`、`--stale-scan`、`--gemm`；输入快照与销毁后原生重算 |
| `test_arena_idle_release_rd.py` | 空闲释放与恢复窗口场景（长挂起 + 兄弟流连续挂起） |
| `test_ctxsw_race_p35.py` | 单租户 / 时间片 / 繁忙对端竞态（打印 `LP_EVICT` 与饥饿保护计数） |
| `test_lv3_driver_kernels_p35.py` | 驱动内核与 OBS-23（极大网格）场景 |
| `test_multiqueue_lv3_p35.py` | 多队列 |
| `bench_mp_serving_p34.py` | 多进程困惑度 LP（S9） |
| `bench_real_serving_p3.py` | 同进程服务（S8） |
| `bench_vllm_mp_p35.py` | 两个 vLLM 进程（参考 / Level-1 / Level-3，固定 KV，路由统计含 `lv3_drain` / `lv1_clc`） |
| `probes/fecs_reader_rd.c` | 非注入 FECS 上下文切换读取器（root） |
| `regress_p3.py` | 回归计划生成与汇总（full 291 项、quick 136 项；新增 `SYN-fp8-clc-peer`、`SYN-cudnn-drain-peer`、`SYN-real-ppl-glb-lv3`） |

### 4.4 挂起时延预算

| 场景 | 挂起时延 | 由什么决定 |
|---|---|---|
| 单租户 / 同进程，普通内核（Mode 5） | 约 110–160 µs（alu 168 × 256：约 130 µs） | 35 µs 主机 + 55 µs 恢复后等待 + 23 µs 固定驱逐 + 1.6 µs × 每 SM warp 数 |
| 多租户（同卡有其他忙进程） | 约 1–2 ms（p50） | 等自己的时间片；多数轮次靠排空，不发脉冲 |
| TMA / mbarrier 内核（只排空） | 在途 CTA 的剩余时间（cuDNN 注意力约 0.36 ms） | CTA 长度 |
| CLC / 持久化内核、cluster 内核（Level-1） | 内核剩余时间 | 内核长度 |
| 饥饿保护触发 | 头部内核剩余时间，每队列每 200 ms 最多一次 | 头部内核长度 |
| 跨进程 vLLM（GLB） | HP TTFT 约 3.0–3.4 ms（Level-1 6.9–8.0 ms） | 端到端 |

### 4.5 开放问题

| 问题 | 状态 | 下一步 |
|---|---|---|
| K-77 / DEF-27 的硬件机理 | 触发条件已规避；需要 FULL 级 FECS 标签 | 自建内核模块（已有条件授权，专题 13） |
| CLC 只排空的持久性上下文损坏的根因 | 默认不受影响；用户态无法进一步定位 | 需要驱动 / 硬件层面的信息；对端流出错的传播路径也未查清 |
| 模型架构通用性 | 只验证过 Qwen2.5 家族 | P4-a（专题 14） |
| cluster 内核的细粒度抢占（P2-c） | 当前负载中 cluster 内核为 0 | 出现 cluster 内核时再做共识 Guardian |
| 极大网格只重发未完成部分（P2-d） | 通用形态不可行 | 受限形态（不读 gridDim 的一维内核）暂缓 |
| 持久化 TMA 内核的细粒度抢占 | 需要内核在 tile 边界配合 | 不在透明抢占范围内 |
| 同 context 共享 arena | 与批量抢占冲突 | 有显存压力证据时再做（持有者令牌方案） |
| 桌面卡长 CTA 的尾延迟 | 图形 context 分时造成，5080 上没有 | 记为桌面卡局限 |
| 只排空 peer 组偶发 13–17 ms 最大值 | 疑为 Python 线程竞争 | 未细查 |
| v61 vLLM TTFT 3.3–3.4 ms（高于 v60 的 3.0 ms） | 排在 2.5 h 压力测试之后，记为运行间波动 | 原因未确认 |

### 4.6 证据与时间线

**证据文件**（`evidence/`，本地保存，不入库）：`v49_starve_progress_variant.log`、`v50_starve_age_headonly.log`、`v56_full_regression.log`、`v57_final_quick.log`、`v61_final_soak.log`、`v69_final_full_regression.log`、`v70_quick_with_real_ppl.log`、`v71_starvation_guard_realistic.log`、`v72_final_real_model_soak.log`；5080 上的原始日志在 `~/p3runs/rd/`。

**真实时间线**（以 5080 守护运行器日志为准，CST）：

| 时间 | 事件 |
|---|---|
| 12-03 12:50 | 建立第二轮目录与规划；P1-a 开始 |
| 12-03 13:00 – 15:30（约） | 只排空与切出即只排空的实现与 5060 验证（约 R2-01 – R2-10）；其间 5080 被他人 cuBLAS 作业占用，运行器等待 |
| 12-03 15:34 – 16:55 | v45 – v47：P1 的 5080 验证、P2-b 大样本浸泡（R2-11 – R2-15） |
| 12-03 16:59 – 17:09 | v48：arena 空闲释放验证（R2-16、R2-17） |
| 12-03 17:10 – 18:26 | 切回后驱逐机理（R2-18）、饥饿保护三种判定的探索（R2-19 – R2-22），v49 / v50 |
| 12-03 18:26 – 19:24 | 覆盖面调研（R2-23、R2-24）；发现 CLC 缺陷，v51 – v55（18:42 起）：修复、不变量检查、状态清零（R2-25 – R2-27） |
| 12-03 19:28 – 19:58 | v56 full 回归 291 / 291；CLC 第二种失败模式排查（R2-28）；v57 |
| 12-03 20:06 – 21:46 | R2-30 短等待（v58 – v60）、v61 浸泡、R2-33、R2-34（v62） |
| 12-03 22:00 – 22:58 | 源码审查（R2-35、R2-36），v63 / v64 |
| 12-03 23:00 – 23:44 | v65 full 回归 290 / 291 → 二分 → 发现环境变量缺陷 → R2-30 回退（R2-37），v68 因果确认 |
| 12-03 23:46 – 12-04 01:55 | v69 full 回归 291 / 291（R2-38）；v70 quick 136 / 136（R2-39） |
| 12-04 02:23 – 03:30 | v71 饥饿保护真实负载 A / B（R2-40）；v72 真实模型浸泡（R2-41）；5060 跨卡复核（R2-42）；文档一致性检查 |
| 12-04 03:30 – 03:40 | 推送；内核模块条件检查（不满足）；R2-43；P4-a 准备；按用户指示停止测试 |

---

*本文由第二轮的知识条目、工作日志、规划状态、P2 分析、主参考文档与源码整理而成。数据均可在 `KNOWLEDGE.md` 对应条目中找到出处。*
