# Blackwell `sm_120` 用户态透明 GPU 硬件抢占：关键能力、原理与问题

> 仅用于学术用途，不用于商用；本资料为个人整理、尚未公开，仅代表个人观点。
> 硬件：RTX 5060（GB206，30 SM，驱动 595.99.02，驱动桌面）、RTX 5080（GB203，84 SM，驱动 580.95.05，无显示共享服务器）。分支 `phase3-def20-production-testing`。
> 本文按关键词 / topic 组织，给出关键细节与数据；每节链接到 [`doc/`](doc/) 中的详细参考文档。证据等级：【实测】可复现测量 / 日志；【代码】源码直接可见；【推断】由实测与代码推出；【推测】与现象相符、未验证。

本文结构：**A. 机制与能力**（抢占与恢复怎么做到）→ **B. 成果与优势**（实测结果）→ **C. 问题与限制**（触及硬件边界与工程困境）。
完整文档索引见 [`doc/README.md`](doc/README.md)；按时间线的开发经过见 [`doc/archive/`](doc/archive/)；跨上下文冲突专题与最新实验见 [`advisor_discussion_sources_20261129/`](advisor_discussion_sources_20261129/)。

---

## 0. 一页结论

- **能力**【实测】：在单个 CUDA 上下文内，Level-3 可以在内核**执行中途**挂起任意内核（**不依赖幂等**），精确保存每个 CTA 的完整架构状态并**原位恢复**，挂起延迟与内核时长无关（驱逐 50–120 µs、恢复 30–330 µs）；用户不改代码即可接入。
- **价值**【实测】：LP 内核占满 SM 时，HP 尾延迟有界（0.8–2.6 ms），而 native 随 LP 内核增长到 12.7–26.6 ms、同步式 Level-1 到 368 ms。端到端两个不改代码的 vLLM 进程：HP 端到端 P50 **30.0 ms ≈ 独占 30.5 ms**，LP 保留 **88–93%** 吞吐，输出全部逐位一致。
- **最主要的边界**【实测 + 推断】：BAR0 脉冲是全 GPU 广播，且 Mode 5 处理程序内有 CTA 级同步；它与“同样经由 Trap 处理程序完成的硬件上下文时间片切换”相遇时会 Xid 109（DEF-27 / 41）。在 XSched 管理的部署中已用就绪门控 / Level-3 轮换 / MPS 消除触发条件；不受控租户在场时自动退化为 Level-1。
- **硬件硬伤**【实测】：寄存器文件被分配满的 SM 不接受 Trap（DEF-34）；协作启动、线程块 Cluster、硬件 mbarrier、不可展平的 CUDA Graph 的状态无法保存，均退化为 Level-1 边界。
- **定位**：消费级 Blackwell 上无需改应用与驱动即可对非幂等内核中途抢占并恢复，是**研究原型**；依赖逆向得到的驱动内部结构与 BAR0 寄存器。

---

# A. 机制与能力

主机（host）负责**决定何时抢占、发布命令、触发脉冲、确认完成、重放命令**；设备（device）上所有“现场”相关的工作——谁在运行、保存什么、每个 CTA 处于什么状态、如何恢复——都由 GPU 在 Trap 处理程序与 Entry Guardian 中自己完成，主机不读写寄存器 / 共享内存现场。详见 [`doc/SM120_V2_ARCHITECTURE_ZH.md`](doc/SM120_V2_ARCHITECTURE_ZH.md)。

## A1. BAR0 MMIO `0x424684`：抢占触发

**能力**：向 PGRAPH 的调试广播寄存器 `0x00424684` 写 `STOP_TRIGGER`，硬件会向**整块 GPU 的所有 SM** 广播中断，强制所有正在运行的用户态线程束暂停当前 PC、切入特权 Trap 模式。这是 Level-3 唯一的“外部中断”手段。

**脉冲序列**：写 `0x80001c01`（置位）→ 读一次 `NV_PTIMER_TIME_0`（`0x9400`，非 PRI 寄存器，把写操作刷出去，脉宽约 1 µs）→ 写 `0x00001c01`（撤销）。**D10 硬件安全法则**：置位期间严禁读 `0x424684` 或任意 PGRAPH PRI 寄存器（会截断广播或总线死锁），必须用非 PRI 的 PTIMER 读刷新。

**权限**：映射 BAR0 默认需要 root。这是 Level-3 唯一需要特权的操作；现在可通过只能发脉冲的特权代理 `xsched-bar0d`（root 启动、映射两页 BAR0 后降权为 `nobody`）下放给普通用户进程（DEF-10，非 root 验证 5060 37/37、5080 50/50，每次脉冲多一次约 4.5–17 µs 的进程间往返）。

**关键属性（后面所有跨进程问题的根源）**：脉冲是全 GPU 广播、不分上下文 / 不分流，打到的是脉冲时刻驻留在 SM 上的任何上下文；只能打断**已驻留**的 CTA（之后才开始的 CTA 由 Entry Guardian 拦截）；**进入 trap 模式后若没有及时退出就再次陷入，会导致死锁等问题**（见 [C1](#c1-def-27绕过控制进入-trap-与-tsg-时间片切换的冲突最严重)）。

> 详细：[`doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md`](doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md) 第 7.1 章（D9/D10 法则）；代理 [`doc/archive/SM120_V2_PHASE3_4_DEF10_BAR0_PROXY_ZH.md`](doc/archive/SM120_V2_PHASE3_4_DEF10_BAR0_PROXY_ZH.md)。

## A2. 控制面存储：`ControlHeader` / `u_arena` / `DebuggerParams`

主机与设备之间唯一的共享状态分三处，全部驻留 GDDR7 显存（享受 L2 缓存与 384–960 GB/s 带宽；v2.0 时放在 PCIe Zero-Copy 宿主内存，每次访问跨总线往返 1.6–2.0 µs，是 `DEF-01` 性能瓶颈，v2.2 迁入显存后 Guardian 空载开销从微秒级降到 0.43–0.99 µs）：

| 结构 | 位置 / 大小 | 内容 | 读写 |
|---|---|---|---|
| **`Sm120ControlHeader`** | GDDR7 显存，每条 CUDA stream 一块（80 B） | 控制命令 `cmd`（0 正常 / 1 Mode1 驱逐 / 2 Mode1 重放 / 5 Mode5 驱逐 / 6 Mode5 恢复）、`active_kernel_idx`、`is_restore_wave`、GPU 原子更新的计数（驱逐 / 恢复 / 排空 / 在途线程束数）、布局字段 | CPU 经高优拷贝引擎写 `cmd` / 布局；GPU 原子读写计数 |
| **`Sm120CtaEntry[]`** | 紧随控制头（每 CTA 16 B） | 每个 CTA 的 `state`（A/B/C）、`entry_dec`、`slot_id`、`warp_mask`（驱逐时哪些线程束存活） | GPU 写、CPU 读 |
| **`u_arena`** | GDDR7 连续显存 | 被驱逐 CTA 的完整现场（寄存器、共享内存、局部内存、屏障）。按**单个 GPU 上同时驻留的 CTA 物理并发上限**分配，与网格大小无关 → 16,384 CTA 网格占用从 v1 的 4 GiB 降到 5080 的 29.3 MiB / 5060 的 9.4 MiB | GPU 读写 |
| **`DebuggerParams` `c[0][0x170..0x18f]`** | 常量缓存，`cuXtraSetDebuggerParams` 一次性设置 | 本流控制头地址、本函数不可变描述符地址、`kernel_idx`。**为 0 表示未托管发射**（高优流透传），Guardian 直接放行 | CPU 写、GPU 读 |

**写入通道铁律**：所有主机对控制面的写入都走**固定内存的拷贝引擎（Copy Engine）DMA**，严禁用 `MemsetD32Async`——它由驱动提交到 Compute Engine，SM 被 100% 占满时会被在途内核完全阻塞（这正是 DEF-39 的根源，见 [C4](#c4-def-38--def-39同进程多个-level-3-队列的卡死)）；即使满载，Copy Engine 往返仍恒定约 12.6 µs。

> 逐字节 ABI 与显存布局公式：[`doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md`](doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md) 第 6 章；回收与泄漏处理见 [A10](#a10-显存回收与进程退出)。

## A3. 代码洞（Code Cave）：驱动函数的 NOP 填充区

**能力**：利用 `ToolsTrapHandler` 句柄配合 CUDA 内部导出表得到代码基址，在 Trap Handler 自身代码段各子函数尾部（结束指令 `BRA self` 之后）找到天然的 `NOP` 填充区——这些地址属于官方合法可执行代码段，可以写入自定义处理逻辑。**若把处理程序写到未分配的普通显存并跳过去执行，会报 `cudaErrorIllegalAddress (700)`**，所以必须用这些代码洞。

每个上下文的 `.text.traphandler` 布局随驱动版本漂移（580 与 595 之间整体 `+0x5900`），因此用“导出表 + 跨驱动不变量（`tools_pc − handler_va == 0x4400`）+ 10 条指令二进制指纹”动态定位，不认识的布局整体退化为 Level-1（`lv1_no_engine`）。双卡各发掘出 11 个代码洞、约 1,700 槽位，静态 9-Cave 引擎占用其中 1,045 / 1,390 槽，每洞余量 ≥ 13 槽。安装时一次性两遍汇编写入，运行期**零指令热补丁、零 I-Cache 刷新**，天然支持同一上下文内多条流并发抢占。

> 定位算法、挂钩点与双卡代码洞分布全表：[`doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md`](doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md) 第 2 章。

## A4. 进入 Trap、`RTT.FALLTHROUGH` 与 `BPT.TRAP 0x1`

线程束陷入时，硬件把 PC（`local[0xffffa8]`）、SIMT 重收敛栈、活跃掩码压入局部内存并进入 trap 模式；驱动序言把 `R0..R13`、`P0..P6`、线程状态保存到局部内存（112 B 硬件帧）。本引擎的处理逻辑随后执行。几条关键硬件命令：

| 命令 / 机制 | 作用 |
|---|---|
| **Trap Reason（`R2`）** | 可区分调试挂起、CILP 上下文切换等原因（`R2 & 0x11` 为上下文切换）。据此**只拦截本引擎的抢占（preemption）**，其余原样交还驱动——这使 Trap 引擎能与硬件上下文切换共存（但见 [C1](#c1-def-27绕过控制进入-trap-与-tsg-时间片切换的冲突最严重)） |
| **特殊寄存器 `S2R`** | 可读 `SR_CTAID / SR_TID / SR_REGALLOC / SR_SMEMSZ / SR_VIRTUALSMID` 等，用于计算每个 CTA / 线程不重叠的全局显存导出位置 |
| **修改 `local[0xffffa8..0xffffaf]`** | 自行决定返回地址：驱逐完成后改成一条 `EXIT` 指令（`exit_stub`），让线程束在用户态合法退出、回收寄存器 / 线程束 / 共享内存（这一步前需先消除分支掩码） |
| **`RTT.FALLTHROUGH`** | 从 trap 返回：恢复之前保存的寄存器并跳到指定地址，精确回到被抢占瞬间的 PC |
| **`BPT.TRAP 0x1`** | 用户态主动进入 trap，用于**恢复时**读回保存的数据——恢复不需要主机再发脉冲（“0 脉冲恢复”）。它是 SM 级事件，同 SM 上其他线程束被伴随陷入，由分发器过滤后 NO-OP 返回 |
| **`NANOSLEEP`** | 尽量少占 ALU 的自旋等待 |

> 进入 Trap 的内核级细节与硬件帧布局：[`doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md`](doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md) 第 2、5.1 章。

## A5. Entry Guardian 与 CTA 三状态

脉冲只能打断**已驻留**的 CTA。一个网格往往有很多波 CTA，抢占命令发布之后才开始的 CTA 必须自己发现“现在处于抢占状态”，恢复波次中的 CTA 必须找到自己的状态并分派。**Entry Guardian** 就是插桩在每个内核入口的 0x500 字节 / 80 条指令（原内核搬到 `+0x500`）。

一次抢占里每个 CTA 落入三种状态之一：

- **A（已完成）**：抢占前已运行并退出 → 恢复时直接退出；
- **B（中途换出）**：执行中被 Trap、现场保存在 `u_arena` → 恢复时自陷（`BPT.TRAP`）进入恢复、从被打断的 PC 继续；
- **C（排队中）**：抢占后才进入 SM、尚未进入用户代码 → 排空退出，恢复时从头执行。

Entry Guardian 负责拦截 C（排空），并在恢复时为 A/B/C 分流。它还承担**多内核 FIFO 隔离**（排在被抢占内核之后的内核 CTA 直接退出，不污染状态表）。无抢占稳态下它的开销已优化到每内核 +0.4–1.0 µs（Suite 7 Level-3 / native 批量延迟中位数 1.003–1.005）。

> 逐槽位逻辑与开销优化（去冗余重读、短 CTA 路由、`BAR.RED` 归约、门控镜像）：[`doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md`](doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md) 第 4 章；[`doc/SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md`](doc/SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md) 第 4 章。

## A6. 能保存与不能保存的信息

Mode 5 把一个执行中 CTA 的**完整架构状态**写进 `u_arena` 的一个槽位：

| 状态 | 保存方式 |
|---|---|
| `R0..R13`、PC、谓词、活跃掩码 | 112 B 硬件帧 |
| `R14..R(N−1)`（N = 内核寄存器数） | `SR_REGALLOC` + `BRX` 零循环跳表，64 位成对 `ST.E.128`/`LD.E.128` |
| `UR0..UR63`、`UPR`、收敛屏障 `B0..B15` | 每线程束选一条 lane 保存 |
| 命名屏障 `0..15` | `B2R.BAR` / `R2B.BAR` |
| 共享内存 | 按 `SR_SMEMSZ − 0x400`（含 1 KiB 系统保留区）warp 合并搬运；部分线程束退出时由最低存活线程束合并步长完整保存 |
| 栈溢出局部内存（含 `__noinline__` 调用栈） | 按“静态局部 + 运行时栈上限”精确预留 |
| 线程束存活掩码 | 写入 CTA 表项，恢复时只恢复驱逐时存活的线程束 |

**不能（直接）保存、退化为 Level-1 的**：硬件 mbarrier（`SYNCS`）的事务相位、线程块 Cluster 的集群屏障相位与 DSMEM 映射、协作启动的全网格同时驻留语义、寄存器文件分配满的 SM（见 [C2](#c2-def-34寄存器文件分配满时不接受-trap硬件硬伤)、[C3](#c3-自动退化为-level-1-的内核类别)）。早期 `local[1..15]` 号命名屏障与栈溢出曾无法保存，现已全部解决。

> 根因 DEF-20（`SR_REGALLOC` 实测等于寄存器数，曾漏存最高 1–3 个寄存器）与保存链细节：[`doc/SM120_V2_PHASE3_DEFECT_LEDGER_ZH.md`](doc/SM120_V2_PHASE3_DEFECT_LEDGER_ZH.md) §2.1；[`doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md`](doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md) 第 5 章。

## A7. Mode 1 / Mode 5 与主机–设备全流程（抽象）

- **Mode 1**：符合论文 Level-3 语义的**不可恢复**抢占——执行中的 CTA 直接退出、标记重放，恢复时从头重跑，只适用于幂等内核。
- **Mode 5**：**不依赖幂等**的可恢复抢占，保存完整现场后原位恢复，是本项目的核心与超出论文的部分。

一次挂起与恢复（抽象）：

```
挂起（Mode 5 驱逐）                                     恢复（0 脉冲）
主机: 写 cmd=5（拷贝引擎）→ 同步 → 发 BAR0 脉冲          主机: 写 cmd=6、is_restore_wave=1 → 重新发射被中断内核
设备: 驻留 CTA 陷入 → Cave 0 过滤 → 保存现场 → state=5    设备（恢复波次）: A 退出 / B 执行 BPT.TRAP 自陷还原现场
      脉冲后才启动的 CTA → Guardian 排空 state=2                并 RTT 回到原 PC / C 从头执行
      排队的其他内核 → 直接退出                          主机: 条件清零控制头；下次挂起前确认上一轮恢复已收口
主机: 轮询流排空（通常 < 1 ms）→ 挂起返回、HP 开始运行
```

主机对设备的控制只有“发命令 + 发脉冲 + 等确认 + 重放命令”；所有现场操作在设备侧完成。恢复时间由主机自由决定（可以让 HP 先独占跑完再恢复 LP）。

> 端到端时序图（含 HP 并发）：[`doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md`](doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md) §6.4。

## A8. 运行时状态保存与避免分化的跳转逻辑

Mode 5 处理程序要让**同一个 CTA 的所有线程束对“驱逐 / 排空 / 继续”做一致的决定**，否则一部分线程束回用户态等用户屏障、一部分停在 `BAR.SYNC.TRAP`，CTA 会永久卡住（这正是 DEF-38 的机理）。为此有几项设计：

- **波次不变路由**：`is_restore_wave` 在整个恢复波次内不被二次抢占清除，从根源消灭“`cmd: 6→5` 瞬间同一 CTA 部分线程束走恢复、部分走正常门”的共享屏障死锁；
- **五区间无死锁边界**：Cave 0 按被抢占 PC 落在 Guardian 的哪一段（屏障前 / 屏障处 / 恢复路径 / 重放路径），区分“可以安全汇合 `BAR.SYNC.TRAP`”与“兄弟线程束可能已退出、必须绕过同步逃逸”；
- **奇偶判定**：所有驱逐命令（1/5）为奇数、恢复命令（2/6）为偶数，用 `cmd & 1` 一条指令区分正常恢复与恢复中途再抢占，保证同一 CTA 不被执行两次（约 3,000 次压测抢占验证，DEF-21 关闭）；
- **动态 CTA Leader 选举**：真实内核中 `warp 0` 可能已先退出，用 `ELECT` + `ATOMG.OR(warp_mask)` 选第一个抢到标志的存活线程束当 Leader 申请槽位、保存屏障；
- **重入防护分发器**：已被重定向到 `exit_stub` 的线程束若被恢复脉冲或伴随 `BPT.TRAP` 二次命中，强制 NO-OP 返回，杜绝重复计数 / 重入屏障。

> 五区间算法与 State A/B/C 完整状态机：[`doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md`](doc/SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md) §5.2–5.3。

## A9. 避免脉冲相互影响：同进程多队列的串行化（DEF-38/39）

同一上下文内多条 Level-3 流各自有控制头，但 BAR0 脉冲是全 GPU 的。队列 B 的脉冲可能恰在队列 A 写 `cmd` 落地时到达，使 A 的同一 CTA 部分线程束读到旧值、部分读到新值而分化、永久卡死。对应修复见 [C4](#c4-def-38--def-39同进程多个-level-3-队列的卡死)：引擎级脉冲互斥把同一上下文的所有 Trap 操作串行化，跨进程再加一把主机级 `flock`；控制写入只用拷贝引擎，保证 SM 卡住时脉冲仍能发出。

## A10. 显存回收与进程退出

- **`u_arena` 空闲回收（MEM-1）**：arena 随更大的内核增长，旧块被替换后原本永不释放；现在在同步安全点回收被替换的旧 arena，长期过大也会释放当前 arena（下次按需重分配）。
- **挂起期释放安全（DEF-03）**：挂起期间 `cudaFree` / `empty_cache()` 不再死锁，被挂起 LP 内核的显存延迟到恢复后才安全回收。
- **进程退出（DEF-33）**：引擎、Guardian 注册表等按上下文的单例**有意泄漏**，退出时不从静态析构调用任何驱动 API——否则会把原处理程序写回已被运行时 / cuFFT 拆除的上下文，造成 libcuda 堆损坏（5080 退出时 18/20 崩溃）。处理程序在上下文自己的 ToolsMemory 中，由驱动随上下文回收。

> [`doc/SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md`](doc/SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md) §6。

## A11. 对 XSched 原有缺陷的修复（面向真实场景）

把系统推到真实框架（vLLM、PyTorch）与多进程后，修复了 XSched 原有代码在新场景下暴露的一批缺陷：

| 编号 | 问题 | 修复 |
|---|---|---|
| DEF-29 | 普通流等待 XQueue 事件时阻塞调用线程（vLLM Level-1 −22% 吞吐） | Level-1 发射后原生等待；Level-2/3 把等待流提升为内部 Level-1 XQueue |
| DEF-32（P0 静默错误） | CUDA Graph 内核节点在**发射时**读取函数的参数窗口，继承了上一次 eager 发射的窗口，抢占后被排空而不恢复 | 整图发射前在锁内清零图中函数的窗口 |
| DEF-36 | 自动 XQueue 为每条池流建队列（每进程 128 个），空闲队列也发脉冲 → 脉冲风暴 | 流第一次提交才建队列；空闲队列不发脉冲 |
| DEF-37 | 传统默认流上的工作（vLLM 的 46% 命令）永远绕过 XSched | 默认流异步工作转到每上下文一条带 XQueue 的阻塞代理流 |
| DEF-42 | GLB 客户端退出时仍执行服务端操作 → `exit()` 死锁 / 崩溃 | atexit 标志丢弃退出期操作，容忍 `DEINITIALIZED` |
| DEF-26/28 | 调度线程无 CUDA 上下文；`xserver` 未清理 IPC 队列 | 临时压入上下文；处理 SIGTERM + 预检残留队列 |

> 透明部署与跨进程调度细节：[`doc/SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md`](doc/SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md) §7–9；缺陷台账 [`doc/SM120_V2_PHASE3_DEFECT_LEDGER_ZH.md`](doc/SM120_V2_PHASE3_DEFECT_LEDGER_ZH.md)。

---

# B. 成果与优势

## B1. 客观能力描述

| 能力 | 说明 | 依据 |
|---|---|---|
| **不依赖幂等** | Mode 5 保存完整现场、原位恢复，覆盖训练步、原地累加等非幂等内核——超出论文（论文 Level-3 只覆盖人工标注的幂等内核、从头重跑） | Suite 7 29 算子逐位一致 |
| **精确 CTA 暂停、与内核时长无关** | 在用户内核任意一条指令处打断并恢复；挂起延迟取决于保存现场而非内核长度 | 驱逐 50–120 µs、恢复 30–330 µs【实测】 |
| **抢占快** | 全 GPU 一次脉冲（约 1 µs）即让所有 SM 陷入；驱逐 + 恢复在微秒级 | 同上 |
| **自由决定重放时间** | 恢复由主机发起，可让 HP 先独占跑完再恢复 LP | 调度策略 |
| **用户透明** | 不改应用源码，`libcuda.so.1` 软链到 shim + 环境变量即可接入 | vLLM / PyTorch 实测 |
| **零改动二进制路由** | 无法 Trap 的内核（mbarrier / Cluster / 协作 / 图）自动识别并降级 Level-1 边界 | Suite 1 HW-03/04/06/07 PASS |

## B2. 实测结果

**Level-3 的价值（HP 尾延迟，RTX 5080，LP 占满 SM）**：

| LP 内核 | native HP P99 | 同步 Level-1 | Level-3 | 说明 |
|---|---|---|---|---|
| 长内核占满 SM | 12.7–26.6 ms | 最高 368 ms | **0.8–2.6 ms** | native / Level-1 随 LP 内核线性增长，Level-3 有界 |

**端到端：两个不改代码的 vLLM 进程（RTX 5080，HP = Qwen2.5-0.5B 短请求，LP = 3B / 7B-AWQ 长 prefill）**：

| HP 延迟 | E2E P50 / P99 (ms) | LP 吞吐（占独占） | 一致性 |
|---|---|---|---|
| HP 独占 | 30.5 / 30.8 | — | 40/40 |
| native（两进程时间片） | 61.9 / 66.6 | 94% | 40/40 |
| **glb-lv3（3B LP）** | **29.9 / 30.3** | **92%** | 40/40，LP 173 批 0 错 |
| glb-lv1（3B LP） | 30.0 / 36.5 | 88% | 40/40 |
| **glb-lv3（7B-AWQ LP）** | **29.8–31.5 / 33.6–36.1** | 88–89% | 40/40，LP 0 错 |

HP 达到独占延迟，LP 保留约 90% 吞吐，Level-3 尾延迟明显好于 Level-1。7B-AWQ 的 Marlin GEMM 无法 Trap（DEF-34），所以 P99 略高于 3B。

**正确性与回归**：Suite 7 的 29 个生产算子在两卡上 Lv3 逐位一致 29/29；最终全量回归 5080 **288/288**、5060 **287/288**（桌面 GPU 上危害演示项按设计 SKIP），运行期间无新增 Xid。稳态开销 Lv3 批量延迟中位数 +0.3–0.5%，最高 +4–6%。

> 完整数据：[`doc/archive/SM120_V2_PHASE3_5_TIER1_ZH.md`](doc/archive/SM120_V2_PHASE3_5_TIER1_ZH.md)（Level-3 价值、vLLM、透明部署三轮）、[`doc/archive/SM120_V2_PHASE3_PRODUCTION_OPS_GROUNDED_TESTS_ZH.md`](doc/archive/SM120_V2_PHASE3_PRODUCTION_OPS_GROUNDED_TESTS_ZH.md)（Suite 7/8 逐算子表）。

---

# C. 问题与限制

本节客观审视已触及硬件 / 系统边界、以及仍面临的工程困境。归属分类：**硬件**（与实现无关）、**机制固有**（论文的队列方式同属一类）、**本实现**。完整评估见 [`doc/SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md`](doc/SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md)。

## C1. DEF-27：绕过控制进入 Trap 与 TSG 时间片切换的冲突（最严重）

**问题**：BAR0 脉冲绕过驱动调度直接让线程束进入 Trap；而 GPU 在多个上下文（进程）之间按**时间片（实测两卡均为 2,048 µs）**轮转，**上下文切换本身也经由 Trap 处理程序完成**（Cave 0 首条判断 `R2 & 0x11` 即把切换交还驱动）。当一个上下文的线程束正处于我们的处理程序中（尤其停在 `BAR.SYNC.TRAP`、或在做 Mode 5 保存），而 GPU 要切换上下文时，切换无法在超时内完成 → **Xid 109 `CTX SWITCH TIMEOUT`**，驱动重置通道、进程收到 CUDA 719。

**现象**【实测】：无就绪门控的跨进程透明调度（HP Level-1 进程 + LP Level-3 进程），5060 每次运行约 1 次 Xid 109，HP 与 LP 两个进程几乎同时报 719、停顿约 4.3 s 且无法恢复；两个对等的 Level-3 进程 14/14 次运行全部 Xid 109。

**证据**【代码 + 推断】：上下文切换走同一处理程序入口；硬件不嵌套 Trap——线程束已在处理程序中时不再接受新陷入，上下文切换只能等它离开，而 Mode 5 的 `BAR.SYNC.TRAP` 要等同一 CTA 的所有线程束，若一部分被切换路径带走就互相等待直到超时。

**2026-11-29 受控实验**（RTX 5080，专门构造的 `test_ctxsw_race`，详见 [`advisor_discussion_sources_20261129/10_实验_20261129_DEF27触发因素测量.md`](advisor_discussion_sources_20261129/10_实验_20261129_DEF27触发因素测量.md)）：

| 问题 | 实测回答 |
|---|---|
| 5080 是否会触发？ | **会**。只要另一个上下文一直有工作，单个 Level-3 进程约 **2.7×10⁻⁴ / 次挂起**出现 Xid 109（17/63,838）；无对端时约 47,500 次挂起 0 次 |
| 触发概率多大、与什么有关？ | 约每 3,700 次挂起一次；按每秒约 1,000 次挂起计，平均十几秒一次。**必要条件是“Trap 窗口内另一个上下文有可运行工作”** |
| 和内核内部执行时间有关吗？ | **无明显关系**：`nanosleep`、DRAM 等待、48 KB 共享内存（处理程序更长）都没有提高失败率；时间片缩短到 256 µs 也没有升高 |
| 失败发生在哪个阶段？ | 6/6 次崩溃都在**挂起（驱逐）阶段**，从挂起开始到 719 恒为约 **4.56 s** |

这组数据**推翻了**“失败率取决于线程束陷入离散度、与时间片成正比”的早期推断；修正后的工作假设是：致命切换是**每次驱逐都会引起的那次切换**（LP 排空后 GPU 立即切到等待中的对端），而非随机相位的时间片到期（未证实）。

**应对（在 XSched 管理范围内已消除触发条件）**：单进程（无切换）；就绪门控（HP 等 LP 驱逐完成再发射，GLB 默认）；`xserver` Level-3 轮换（同一时刻只一个 Level-3 进程运行）；MPS（共用一个硬件上下文，无切换）；外来上下文检测（见 C5）。门控后 5060 0 Xid、5080 TPOT P99 由 3.1–3.5× 降到 1.10–1.29×。

**能否彻底解决**：条件层面已消除；机制层面尚无已验证方案。候选方向：把 `BAR.SYNC.TRAP` 改成有超时、可放弃的同步；驱逐后不让 LP 立刻变空闲（推迟让出、错开竞争窗口）；跨进程抢占改用硬件上下文切换（Context CILP）。**注意**：“调大时间片来躲”这条路经 11-29 实验否定（时间片越大失败反而越多，见 [`advisor_discussion_sources_20261129/11_实验_20261129_区分性测试_原因定位.md`](advisor_discussion_sources_20261129/11_实验_20261129_区分性测试_原因定位.md)）。

> 专题与逐问分析：[`advisor_discussion_sources_20261129/03_DEF27_专题_死锁机理与问答.md`](advisor_discussion_sources_20261129/03_DEF27_专题_死锁机理与问答.md)；[`doc/SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md`](doc/SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md) §2。

## C2. DEF-34：寄存器文件分配满时不接受 Trap（硬件硬伤）

**条件**：一个 SM 上驻留 CTA 的寄存器分配**正好用尽整个寄存器文件**（按 256 寄存器 / 线程束的分配粒度计算）。只要还有哪怕 1,024 个（4 个线程束粒度）空闲寄存器就正常驱逐；与每线程寄存器数无关（同一内核每 SM 1 个 CTA 时正常）。

**表现**：脉冲不被这些 SM 接受，线程束不进入处理程序，挂起只能等内核自然结束（等价 Level-1）。数据正确（108 次运行 0 错）【实测】。

**原因**【推测】：陷入处理需要每个 SM 有一定空闲寄存器（处理程序工作寄存器或硬件保存区），寄存器文件满时异常被延后。未找到公开资料证实。

**影响**：Suite 7 的 49 个算子中 1 个（cutlass INT8 GEMM）；vLLM 7B-AWQ 中 **19% 的 Trap 托管内核**（Marlin AWQ GEMM `255 × 8 线程束 × 1 CTA`、`_topk_topp_kernel`、`_penalties_kernel`），3B 中 0。对“单 CTA 就填满”的内核软件无解；现按几何形状检测计入 `rf_full`，可选显式路由 Level-1。

> 系统扫描数据与“`45/59` 的真实含义”：[`advisor_discussion_sources_20261129/04_DEF34专题_寄存器文件满不接受Trap.md`](advisor_discussion_sources_20261129/04_DEF34专题_寄存器文件满不接受Trap.md)；[`doc/SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md`](doc/SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md) §3。

## C3. 自动退化为 Level-1 的内核类别

| 类别 | 为什么不能 Trap 抢占 | 当前栈出现率【实测】 | 趋势 |
|---|---|---|---|
| 协作启动（`grid.sync`，DEF-04） | 全网格 CTA 必须同时驻留，部分驱逐后剩余 CTA 在网格屏障上死锁 | 0 | 少数全局同步算法 |
| 线程块 Cluster + DSMEM（DEF-19） | 集群屏障相位、DSMEM 映射不在 Trap 帧中 | 0 | sm_90+ 高性能 GEMM / 注意力 |
| 硬件 mbarrier（`SYNCS`，TMA 流水线，DEF-02） | mbarrier 是带硬件语义的共享内存对象（相位、事务计数），无法保存后重建 | 0 | **最大的未来缺口**：CUTLASS 3.x、FlashAttention-3/4 |
| 不可展平的 CUDA Graph（DEF-09） | 整图在驱动内部发射，无法逐内核插桩 | 见 C6 | — |
| 寄存器文件满（DEF-34） | 见 C2 | 7B-AWQ 19% | — |

当前 PyTorch 2.11 / vLLM 0.34 / sm_120 栈上前几类几乎不出现（Suite 7：148/148 次调用 Trap 托管；vLLM 3B：97.7%）。但新一代内核库向 TMA + mbarrier + Cluster 迁移是明确方向，届时对这类内核只能在内核边界挂起，最坏延迟等于内核长度。

> [`doc/SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md`](doc/SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md) §4。

## C4. DEF-38 / DEF-39：同进程多个 Level-3 队列的卡死

**现象**【实测】：同一进程 4 条 Level-3 流各自高频抢占（约 6,600 次脉冲/秒），5080 上 5/8 次 GPU 永久卡死（利用率 100%、功耗 48 W）。看门狗转储：一个 CTA 的部分线程束读到旧 `cmd` 回用户态停在用户 `BAR.SYNC`，部分读到新值停在 `BAR.SYNC.TRAP`，双屏障永久死锁，8 次恢复脉冲也解不开。

**两项修复**：
- **DEF-38 脉冲门控**：引擎级脉冲互斥把同一上下文的所有 Trap 操作串行化，发脉冲前等其他队列的恢复完成；跨进程再加主机级 `flock`。门控开 26/26 通过，关 13/23 卡死。
- **DEF-39 控制流只用拷贝引擎**：实测跨步 memset、大 memset、设备内拷贝由 SM 内核执行，SM 卡住时控制流也卡住、脉冲发不出去；改为固定内存的拷贝引擎 DMA 后，即使有 CTA 卡在 SM 上脉冲仍能发出。

**留下的硬件事实**：CTA 分化只能预防、不能靠事后脉冲修复。

> [`doc/SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md`](doc/SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md) §3.5b；[`doc/SM120_V2_PHASE3_DEFECT_LEDGER_ZH.md`](doc/SM120_V2_PHASE3_DEFECT_LEDGER_ZH.md) §10.13。

## C5. 对未接管进程的伤害（DEF-40）

**问题**：脉冲是全 GPU 广播，打断**发出时驻留在 GPU 上的任何上下文**。不受 XSched 管理、没有我们处理程序的上下文被脉冲打到：计算上下文的线程束进驱动原处理程序后出不来 → 之后切换超时（Xid 109 落在受害者通道）；图形上下文跳到地址 0（Xid 31 `MMU Fault … faulted @ 0x0`）。

**证据**【实测】：同卡一个原生 GEMM“受害者”进程在 Level-3 挂起压力下 2/2 次被杀死；5060 桌面多次 Xid 31（ghostty / gnome-shell / Xwayland / msedge）、一次桌面冻结重启。

**应对**：每个 XSched 进程（任何级别）都安装处理程序并在 `/dev/shm/xsched-sm120/` 登记；**每次发脉冲前同步查询 NVML 进程列表**（5080 约 6 µs、5060 约 50 µs），存在未登记进程就不发脉冲（挂起退化为 Level-1）。修复后受害者 2/2 不受影响。残留：检查与写 BAR0 之间几微秒的空窗；同进程内未建 XQueue 的第二个上下文不受保护。

> [`doc/SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md`](doc/SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md) §9.9。

## C6. CUDA Graph 的局限与展平

整图由驱动内部发射，XSched 只看到一条 `cuGraphLaunch`，不展平时只能在图边界挂起（整网捕获训练步图挂起 P50/P99 达 289 / 407 ms）。**图展平（DEF-09）**在 Level-3 队列上按节点逐个提交，挂起 P99 降到 0.4–1.4 ms、逐位一致。局限：

- **不可展平的节点**：host / event / 外部信号量 / 内存分配释放 / 条件节点、通过 `extra` 传参的内核、Cluster / 协作内核；图被修改后退回整图（Level-1）；
- **CPU 代价（OBS-17）**：每节点约 5 µs CPU（整图摊到每节点 < 1 µs），抵消了 Graph 降低发射开销的目的 → 0.5B decode 吞吐 −36%、7B −20%、prefill −10–16%；只能按图时长阈值“只展平长图”。

> [`doc/SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md`](doc/SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md) §5.1。

## C7. MPS 方案：效果、限制与局限

**效果**【实测，RTX 5080】：多个进程作为同一 MPS 服务器的客户端共用一个硬件上下文、彼此无时间片切换，从结构上消除 DEF-27 / 41。两个各自运行 Level-3 的进程 8/8 次通过、每进程约 3,800 次脉冲、0 Xid（不用 MPS 时同配置 14/14 Xid 109）。

**限制与局限**：
- **共享故障域**：一个客户端严重故障会使整个 MPS 服务器退出、连带所有客户端；
- **不保护非 XSched 客户端**：MPS 中混入一个原生客户端并放行脉冲，立即 Xid 13 并拖垮整个 MPS 服务器，DEF-40 检查仍必需；
- **端到端缺口**：MPS 下双进程 vLLM 尚未验证。

> [`advisor_discussion_sources_20261129/05_上下文合并_MPS成果与边界.md`](advisor_discussion_sources_20261129/05_上下文合并_MPS成果与边界.md)。

## C8. 对有图形输出任务的影响

驱动显示器的 GPU 上，桌面图形上下文（合成器 / 浏览器 / 终端）常驻并参与时间片。高频抢占期间它们偶发 Xid 31 MMU 故障（进程多数能恢复，极端情况下桌面冻结需重启）。因此 Level-3 在 `KERNEL_EXEC_TIMEOUT != 0` 的显示 GPU 上启动时告警，默认不发脉冲（DEF-40 把桌面进程识别为外来上下文）；**生产部署建议使用无显示的 GPU**。

## C9. 跨卡 / 跨驱动部署注意事项

- **驱动布局漂移**：`.text.traphandler` 布局随驱动版本变化（580 与 595 间 `+0x5900`）；靠导出表 + 不变量 + 指纹动态定位，不认识时整体退化 Level-1。换新驱动需要重新核验指纹（尚无自动适配）。
- **BAR0 寄存器**：`0x424684` / `0x9400` 来自逆向，跨芯片需确认。
- **物理 SM 数**：影响 `u_arena` 容量与每 SM 的 CTA 数（30 vs 84）；DEF-34、DEF-19 的触发与 SM 数相关。
- **仅在 GB206 / GB203 两款 GeForce 验证**；数据中心 Blackwell、更多驱动版本未测。

> 跨卡差异与移植清单：[`doc/SM120_V2_RTX5060_VS_RTX5080_DIFF_ZH.md`](doc/SM120_V2_RTX5060_VS_RTX5080_DIFF_ZH.md)。

## C10. 其他工程约束

- **依赖逆向**：处理程序布局、挂钩点、内部导出表、BAR0 寄存器都来自逆向，没有厂商支持时是长期维护风险。
- **特权**：BAR0 写入需要 root 或 `xsched-bar0d` 代理，多租户环境需安全评审。
- **“所有租户都在 XSched 下”是 Level-3 安全的前提**：专用推理 GPU 可满足，共享 / 桌面 GPU 不满足（此时安全退化为 Level-1）。
- **活性（OBS-23）**：约 50 万 CTA 的极大网格在高频抢占下恢复成本随网格线性增长，有饥饿防护但吞吐明显下降。

---

## 适用与不适用（给结论）

| 场景 | Level-3 状态 |
|---|---|
| 单进程内多流 HP / LP | 安全、覆盖最完整 |
| 专用 GPU、多进程、`xserver`（HP Level-1 + LP Level-3） | 安全（就绪门控），端到端 vLLM 已验证 |
| 多个 LP 租户 | 安全（轮换）或 MPS |
| 共享 GPU / 不受控租户 / 桌面 GPU | 自动退化 Level-1（不伤害其他租户，但失去中途抢占） |
| LP 为长内核且占满 SM | Level-3 价值最大 |
| LP 为 RF 满 / TMA / mbarrier / Cluster 内核 | 该内核退化 Level-1 |
