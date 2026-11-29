# Phase 3.5 第二、三轮开发全记录：问题、排查过程与解决方法（2026-11-27）

本文按时间与问题两条线完整记录 Phase 3.5 第二、三轮的开发经历：每个问题从现象出发的排查步骤（包括走错的方向）、根因、修复的代码位置、验证数据和残留。结论性的汇总见：

- Phase 3.5 报告第 8 章：[`SM120_V2_PHASE3_5_TIER1_ZH.md`](SM120_V2_PHASE3_5_TIER1_ZH.md)
- 缺陷台账 §10.13–§10.14：[`SM120_V2_PHASE3_DEFECT_LEDGER_ZH.md`](../SM120_V2_PHASE3_DEFECT_LEDGER_ZH.md)
- 原理文档（§3.5b、§9.8、§9.9、§11）：[`SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md`](../SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md)
- 能力与缺陷评估：[`SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md`](../SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md)
- 证据：[`evidence/phase3_5_round2_20261127/`](../evidence/phase3_5_round2_20261127/)

硬件：RTX 5060（GB206，30 SM，驱动 595.99，**驱动本机桌面**）；RTX 5080（GB203，84 SM，驱动 580.95.05，**与其他用户共享的服务器**，无显示）。

---

## 0. 目标与结果

**目标**：修复第一梯队遗留问题，把“不改代码的框架 + XSched 透明调度”的完整应用流程（两个 vLLM 进程，`xserver` 全局调度，自动 XQueue）跑通并纳入测试，追溯每个缺陷的根因。

**结果**：

| 项 | 结果 |
|---|---|
| 端到端应用流程 | 两个不改代码的 vLLM 进程：HP 端到端 P50 30.0–30.3 ms（独占 30.5，native 61.9–67.4），P99 30.5–30.8 ms（Level-1 66.2 ms），LP 保留 88–93% 吞吐，HP 与 LP 输出全部一致 |
| 新发现并修复的缺陷 | DEF-35、DEF-36、DEF-37、DEF-38、DEF-39、DEF-40、DEF-41、DEF-42；OBS-23 加防护；第一梯队 4（驱动鲁棒性）完成 |
| 查明根因的旧问题 | OBS-20（T-29，测试中的流竞争）、DEF-20b（不可达，关闭） |
| 结构性方案 | MPS：跨进程 Level-3 冲突在 MPS 下消失（已验证并接入代码） |
| 测试方法问题 | T-26（再现）、T-28、T-29、T-30（多队列测试结论为空，已改正重测） |
| 最终回归 | 5080 全量 288/288（Level-3 脉冲有效）+ 最终构建 SYN 25/25；5060 全量 287/288（桌面 GPU 不发脉冲，危害演示测试 SKIP） |
| 仍开放 | OBS-21（未复现，最可能机理已被阻止）；DEF-34（硬件）；mbarrier / Cluster（硬件状态）；无 `xserver` 无 MPS 时的微秒级残留窗口 |

提交（分支 `phase3-def20-production-testing`）：`60d3caa`（第二轮主体）、`20c2304`（第一梯队 4、回归）、`a8db3e8`（第三轮主体 + 评估文档）、`d856fa8`（第三轮回归）、`98b0b3d`（MPS）、以及本文所在的文档提交。

---

## 1. 时间线

| 阶段 | 事件 | 结果 |
|---|---|---|
| 第二轮上午 | 首次运行两个 vLLM 进程（`glb-lv3`） | LP 1/11 批错误、HP 比 native 还慢 → **DEF-36** |
| | 修复 DEF-36 后 3B LP 时 HP 仍 46 ms | 试 HPF 恢复延迟、查功耗 / 频率均无效；加 shim 命令计数 → 46% 命令在默认流上 → **DEF-37** |
| | 写多队列测试；在 5060 上 4 队列运行 | Xid 109，桌面终端冻结，整机随后重启（本地草稿目录丢失） |
| | 在 5080 上重现 | 4 队列 5/8 次挂死 → gdb、看门狗、CE 探针 → **DEF-38 / DEF-39** |
| | 同时：5080 上另一用户的短作业成批出现，一次与本测试重叠时出现 Xid 109 | 守护脚本加“开始前连续空闲”与“运行中出现外来作业即停止” |
| | 外来上下文实验 | 原生进程 2/2 被杀死 → **DEF-40** |
| | 两个 Level-3 进程实验 | 14/14 Xid 109 → **DEF-41**（先用“不发脉冲”缓解） |
| | 本地回归中桌面进程反复 Xid 31，用户在用浏览器时 msedge 也被打到 | 本地回归取消对桌面 GPU 的放行 |
| | 第一梯队 4 | 引擎初始化失败时退化为 Level-1（不再中止进程） |
| | 回归中守护脚本三次在测试已 PASS 后“停止”测试 | **T-28**：退出中的本进程被误判为外来作业 |
| 第三轮 | 验收检查要求追溯残留问题 | 逐项处理 OBS-20、OBS-21、DEF-40 空窗、DEF-41 |
| | 在 GPU 争用下重现 OBS-20 | **T-29**：测试脚本的流竞争 |
| | OBS-21：恢复脉冲、额外脉冲注入、驱动内部内核、外来负载 | 均未复现；排除多项机理 |
| | DEF-40 改为发脉冲前同步检查 | 空窗从 100 ms 降到微秒级 |
| | DEF-41：`xserver` 轮换 + “已排空”字节 | 第一次运行 LP 大量“错误”，本地运行挂死 |
| | 查“错误” | **T-30**：多队列 / 对等测试的负载衰减为全零，之前的正确性结论为空 |
| | 查挂死 | **DEF-42**：GLB 客户端退出时执行服务端操作 → 死锁 |
| | 驱动内部内核测试在 1 GiB 时挂住 | **OBS-23**：极大网格 + 高频挂起无前进 → 饥饿防护 |
| | 用户要求全面评估 | 写能力与缺陷评估文档；读论文原文对照 |
| | 5080 全量回归 288/288；随后服务器被 `unattended-upgrades` 重启 | 重建 `/tmp` 下的构建；冒烟通过 |
| | MPS 实验 | 跨进程冲突在 MPS 下消失；非 XSched 的 MPS 客户端仍会被打到 → MPS 感知的 DEF-40/41 |

---

## 2. 逐个问题

### 2.1 DEF-36：自动 XQueue 的脉冲风暴

**现象**：`bench_vllm_mp_p35.py --mode glb-lv3`（HP 0.5B Level-1，LP 7B-AWQ Level-3，`xserver` HPF）首次运行：LP 1/11 批输出与参考不同；HP E2E P50 79.8 ms、TTFT 13.2 ms（native 共置 67.4 ms）；日志中有就绪门控超时。

**排查**：统计 LP 进程的 XQueue：PyTorch 为每个优先级预建 32 条池流，自动 XQueue（`XSCHED_AUTO_XQUEUE=1`）在创建流时就为每条流建队列 → 每个 vLLM 进程 **128 个 XQueue**。每个 HP 请求，`xserver` 挂起 LP 的全部 128 个 Level-3 队列；`CudaQueueLv3Trap::Interrupt()` 只在“最后一个内核不可 Trap”时跳过脉冲，**空闲队列也会发全 GPU 脉冲** → 一个 HP 请求最多 128 次脉冲，打到 HP 自己的线程束，且可能落在同进程另一队列的恢复波次中。

**修复**：
- `shim/src/shim.cpp`：`StreamXQueue()` —— 创建流时只登记（`AutoXQueueOnStreamCreate`），流**第一次提交命令**时才建 XQueue；`XSCHED_AUTO_XQUEUE_LAZY`（默认 1）。
- `hal/src/level3/cuda_queue.cpp`：`Interrupt()` 中，`cur == nullptr` 或 `cuStreamQuery(kStream) == CUDA_SUCCESS`（发射线程已暂停，流空闲）时直接返回。

**验证**：LP 0 错；HP P50 33.6–39.7 ms；门控超时只在 HP 捕获 CUDA Graph 时出现。

### 2.2 DEF-37：默认流绕过 XSched（含两个走错的方向）

**现象**：DEF-36 修复后，7B LP 时 HP ≈ 独占，但 **3B LP 时 HP 仍 46 ms**（独占 30.5）。

**走错的方向 1：HPF 恢复延迟**。假设：HP 在 decode 步之间短暂空闲，LP 被反复恢复 / 挂起。新增 `XSCHED_HPF_RESUME_DELAY_US`（高优先级在该时间内就绪过时，低优先级保持挂起）。扫描：7B LP 5 ms 延迟时 HP P50 29.9 ms（有效）；3B LP 5–50 ms 延迟时 46.3–48.0 ms（无效），Level-1 也是 44.5 ms。结论：不是恢复抖动。

**走错的方向 2：功耗 / 频率**。`nvidia-smi` 每 200 ms 采样：忙时 SM 频率中位数 2,910 MHz、功耗 181 W，与独占相同，排除降频。

**定位**：`glb-solo`（只有 HP，经 XSched）30.5 ms，说明 XSched 本身没有开销 → 多出来的 16 ms 来自 LP 没被停住的工作。在 shim 中加三类命令计数（`XCudaShimStats()`：传统默认流 / 无 XQueue 的流 / XQueue）：3B LP **55,545 条命令在传统默认流上、64,831 条经 XQueue（46%）**；7B LP 为 6,581 / 87,908。默认流（`CU_STREAM_LEGACY`）在 shim 中只是“先等阻塞 XQueue 再直接提交”，永远不受调度；LP 的 XQueue 被挂起后，这些工作照常运行，GPU 在 HP、LP 两个上下文间时间片轮转。

**修复**（`shim/src/shim.cpp`、`shim.h`、`intercept.cpp`）：
- `LegacyProxyStream()`：自动 XQueue 模式下，每个上下文建一条**阻塞**代理流并为它建 XQueue；`CHECK_STREAM` / `CHECK_STREAM_PTSZ` 宏、事件记录、流等待中把传统流映射到代理流；
- 57 个同步拷贝 / 置零 API 改为 `DEFINE_EXPORT_C_SYNC_CALL`：先 `SyncApiPrologue()`（存在阻塞 XQueue 时等它们）再调用驱动——代理是阻塞流，驱动仍会把它与传统流排序；
- 应用一旦创建自己的阻塞流（传统流与阻塞流之间有隐式同步，代理流没有），默认流工作回到原路径（`g_user_blocking_streams`）；
- `XSCHED_AUTO_XQUEUE_LEGACY`（默认 1）。

**验证**：`test_auto_legacy_p35.py`（默认流 PyTorch：GEMM 链、整数 cumsum、`.item()`、pinned 拷贝、`wait_stream`、事件；约 450 次挂起）60 步全部一致，传统流命令 0；vLLM 两进程：LP 传统流命令 0，HP P50 29.9 ms。

### 2.3 DEF-38 / DEF-39：同一进程多个 Level-3 队列卡死

**现象**：`test_multiqueue_lv3_p35.py`（4 条流各一个 Level-3 XQueue，各自随机挂起 / 恢复，合计约 6,600 次脉冲 / 秒）：
- 5060：Xid 109，桌面终端（ghostty）也出现 Xid 109，桌面冻结，机器随后被重启；
- 5080：进程挂住 13 分钟，GPU 利用率 100%。

**排查步骤**：
1. **gdb**（运行中、超时前抓取）：发射线程停在 `CudaQueueLv1::Synchronize` → `cuStreamSynchronize`；三个挂起线程停在 `PreemptStream` → `cuStreamSynchronize`；一个恢复线程停在 `ResetControlSync` → `cuStreamSynchronize`。只说明“都在等 GPU”。
2. **基线**：4 队列 5/8 次挂死，2 队列 0/8。
3. **看门狗**（新增 `XSCHED_SM120_WATCHDOG_MS`）：Trap 操作某一阶段停留超过阈值时，不加锁、经私有流（带 1 s 超时）读出每个队列的控制头与 CTA 状态统计。卡死时：三个队列停在 `PreemptStream` 第 4 阶段——`cmd=5` 已写入控制头，但门控镜像的写入未完成，脉冲尚未发出；第四个停在 `ResetControlSync`；第三个队列 `evicted=54` 却从未自己发脉冲（被别的队列的脉冲驱逐）。
4. **CE 探针**（`kernels/ce_vs_sm_probe.cu`，原生 CUDA，所有 SM 被自旋 CTA 占满）：主机↔设备拷贝、≤ 4 KB 的 memset、pitched 2D 主机→设备拷贝在 SM 全满时完成；**跨步 `cuMemsetD2D32Async`、32 KB / 1 MB `cuMemsetD8Async`、`cuMemcpyDtoDAsync` 阻塞**到有 SM 空出——驱动用 SM 内核实现它们。门控镜像正是用跨步 memset 写的。

**机理**：脉冲同时打断一个 SM 上的全部线程束，各自读本队列的 cmd；队列 B 的脉冲恰在队列 A 的 cmd 写入落地时到达，A 的同一 CTA 中一部分线程束读到 0（返回用户代码，停在用户 `BAR.SYNC`），一部分读到 5（停在 `BAR.SYNC.TRAP`），CTA 卡在 SM 上；A 写镜像的 memset 拿不到 SM，A 的脉冲与恢复脉冲都发不出去 → 永久卡死。

**修复**：
- **DEF-38**（`sm120_trap_engine.cpp`）：`Sm120TrapEngine::PulseMutex()`，`PreemptStream()`（整段，含等待本流排空与恢复脉冲）与 `PrepareRestore()` 持有；发脉冲前 `WaitOtherRestoresLocked()` 等待同上下文其他流的 Mode 5 恢复完成（`RestoreQuiescent()`，上限 2 s）；跨进程再取主机级 `flock`（`/dev/shm/xsched-sm120/<PCI>.pulse`，等待上限 500 ms）。锁顺序：引擎互斥 → 主机锁 → 流注册表 → 流上下文互斥。`XSCHED_SM120_CTX_PULSE_GATE`（1 默认 / 2 只串行 / 0 关）。
- **DEF-39**：门控镜像改为固定内存的 pitched 2D 主机→设备拷贝（宽 4 字节只写 cmd，宽 8 字节写 {cmd, is_restore_wave}）；`ResetControlSync` 改为主机→设备拷贝清零，只清自上次复位以来发射过的 CTA 范围（`dirty_ctas_`），未发生脉冲 / 恢复时跳过（`control_dirty_`）。`XSCHED_SM120_CE_CONTROL`。

**验证与进一步的发现**：
- 门控开启 26/26 通过；门控关闭 13/23 挂死（含 DEF-39 构建 5/8）；**只串行化（模式 2）10/10**——串行化是关键。
- 门控关闭 + DEF-39：恢复脉冲已能发出（日志 `stream still busy after 8 recovery pulses`），仍卡死。看门狗：其余队列空闲，一个队列 83 个 CTA 已保存、54 个已排空——84 个 SM 正好少一个 CTA；GPU 100%、功耗 48 W。卡住的 CTA 不能靠脉冲修复，竞争必须预防。
- **第三轮更正（T-30）**：上述“结果一致”的判定当时是空的（见 §2.9），卡死结论有效；改正测试后门控开启 6/6、两进程 2/2，12 个非退化检查点全部一致。

### 2.4 DEF-40：脉冲打断非 XSched 的上下文

**来由**：本地回归中桌面进程反复出现 Xid 31（`MMU Fault … GPCCLIENT_GCC faulted @ 0x0`），一次 Xid 109 冻结桌面；5080 上另一用户的作业与本测试重叠时出现 Xid 109。假设：脉冲打断发出时驻留在 GPU 上的上下文，没有 XSched 处理程序的上下文无法返回。

**实验**（`test_foreign_ctx_p35.py`，只用自己的进程、GPU 空闲时）：原生进程循环 GEMM 并校验，同卡 Level-3 进程高频挂起（15 s 约 7,000–8,000 次）。对照（无挂起）5,028 次迭代无误；有挂起时**受害者 2/2 被杀死**（`CUDA error: unspecified launch failure`，受害者通道 Xid 109）。

**修复**（`sm120_trap_engine.cpp` 中 `TenantGuard`）：
1. 任何级别的 sm_120 XQueue 创建时为其上下文安装处理程序（`XSCHED_SM120_TENANT_HANDLER`），其他 XSched 进程的脉冲打到这里走“未托管内核”路径返回；
2. 登记 `/dev/shm/xsched-sm120/<PCI>.<pid>.<进程启动时间>`（启动时间防 PID 复用，退出时删除；目录 01777）；
3. NVML（`dlopen libnvidia-ml.so.1`）列出 GPU 上的计算与图形进程，有未登记的就不发脉冲，`PreemptStream()` 在写 cmd 之前返回 → Level-1 语义；
4. **第三轮**：改为**每次发脉冲（含恢复脉冲）前同步查询**（5080 约 6 µs / 列表，5060 约 50 µs；分类缓存 200 ms），空窗从最长 100 ms 降到微秒级；
5. 显示 GPU 无 NVML 时保守禁止；`XSCHED_SM120_FOREIGN_CTX=allow` 放行（只用于单用户、桌面不使用时）。

**验证**：受害者 2/2 不受影响；5060 上日志列出 gnome-shell、Xwayland、nautilus、ghostty 并禁止脉冲；S8 服务测试 TTFT 不变。

### 2.5 DEF-41：两个同时运行 Level-3 的进程

**现象**：`test_multiqueue_lv3_p35.py --procs 2 --queues 2`（两个进程同步开始挂起压力）：主机级锁关闭 6/6、开启 8/8，每次一个进程 Xid 109 → 719 → SIGSEGV。

**机理**：DEF-27 同类——两个进程是两个分时的上下文，时间片切换恰在一方的线程束处于 Trap 处理程序中时到达即超时。主机锁只能串行化脉冲，不能阻止上下文切换。

**第一步（缓解）**：运行 Level-2/3 内核的进程在登记中加 `.lv3` 标记；有其他 `.lv3` 进程时不发脉冲（`XSCHED_SM120_LV3_PEERS`）。

**第三轮（修复）**：
- `sched/src/policy/hpf.cpp`：Level-3 对等轮换——同一设备最高优先级上只恢复一个进程的 Level-3 队列，`XSCHED_HPF_LV3_QUANTUM_US`（20 ms）在有就绪队列的进程间轮换，其余进程的 Level-3 队列（含空闲的）保持挂起；`XSCHED_HPF_LV3_EXCLUSIVE`；
- `.lv3` 文件发布一个活动字节：'1' 可能有 Level-3 工作在 GPU 上，'0' 全部挂起并排空（`PreemptStream` 排空后或 `Interrupt` 发现空闲时置 0，下一次 Trap 托管发射置 1，进程级聚合 `AdjustActive`）；
- 对端为 '0' 时允许发脉冲；对端只是“活动”（随轮换翻转）的日志只记 3 次。

**验证**（`test_lv3_peers_glb_p35.py`：两个 Level-3 LP + 一个 Level-1 HP，`xserver`）：轮换开启 3/3、关闭 1/1 通过，每个 LP 505–988 次脉冲，检查点全部一致，HP P99 1.47–1.60 ms，0 Xid。

### 2.6 MPS：跨进程冲突的结构性方案

**假设**：MPS 客户端共用 MPS 服务器的一个硬件上下文，彼此之间没有时间片切换。

**实验方法**：MPS 控制守护进程使用私有 `CUDA_MPS_PIPE_DIRECTORY` / `CUDA_MPS_LOG_DIRECTORY`（只有设置了这两个变量的测试进程会连接，其他用户不受影响）；每个测试条目启动和退出守护进程。

**结果**（RTX 5080）：
- 两个 Level-3 进程作为 MPS 客户端、放行对等进程、不轮换：**8/8 次运行、每进程约 3,800 次脉冲、检查点全部一致、0 Xid**（不用 MPS 14/14 Xid 109）；8 个进程都正常安装了处理程序；
- NVML 列出 `nvidia-cuda-mps-server` 与各客户端；
- **非 XSched 的 MPS 客户端**在放行脉冲时：Xid 13（Graphics Exception），整个 MPS 服务器退出（Xid 43）——MPS 不保护非 XSched 客户端，且故障域是整个服务器；之后 `nvidia-smi` 曾显示 100% 利用率（7 MiB），新任务正常运行后归零，是残留读数而非卡死。

**接入代码**：`CheckDevice()` 用 `nvmlDeviceGetMPSComputeRunningProcesses_v3` 识别 MPS 客户端：本进程与对端同为 MPS 客户端时不适用对等规则；本进程是 MPS 客户端时 MPS 服务器进程本身不算外来（`IsMpsServer()` 读 `/proc/<pid>/cmdline`），非 XSched 客户端仍算外来。默认设置下：两客户端各约 3,400 次脉冲 3/3、`xserver` 无轮换 2/2、原生客户端不受影响；不用 MPS 时对等规则照常（只有十几次脉冲）。回归 `SYN-mps-lv3`（`test_mps_lv3_p35.py` 以 `nvidia-cuda-mps-control -f` 前台子进程方式运行，守护脚本不会把它当外来作业）。

### 2.7 DEF-42：GLB 客户端退出时死锁

**发现**：本地运行 DEF-41 测试时，一个 LP 进程打印结果后不退出。gdb：
- 主线程：`Py_Exit` → `~SchedAgent` → `GlobalScheduler::Stop()`（join 工作线程）；
- 调度器工作线程：`Resume` → `CudaQueueLv3Trap::Reactivate` → `CudaQueueLv1::Synchronize` → `CUDA_ASSERT` → `exit()` → 阻塞在 `__exit_lock`。

**根因**：静态析构期间工作线程仍执行 `xserver` 发来的操作（轮换使服务端定期发送）；驱动已拆除，`cuStreamSynchronize` 返回 `CUDA_ERROR_DEINITIALIZED`，`CUDA_ASSERT`（`XERRO` 会 `exit`）在工作线程里第二次调用 `exit()`，与主线程互相等待；5080 上表现为退出时 SIGSEGV / SIGABRT（第一次 DEF-41 实测时的 -11 / -6）。

**修复**：`sched/src/scheduler/global.cpp` 在工作线程启动时注册 `atexit` 处理函数（晚于 CUDA 运行时注册，因而早于其执行），之后丢弃服务端操作；`cuda_assert.h` 中 `CUDA_ERROR_DEINITIALIZED` 只记一次日志、不退出；同时修正 `CUDA_ASSERT` / `CUPTI_ASSERT` 在取错误字符串失败时打印未初始化指针（日志中的乱码，例如 `cuda error 4: �11;>y`）。

### 2.8 OBS-23：极大网格内核在高频挂起下无前进

**发现**：为 OBS-21 写的驱动内部内核测试（`test_lv3_driver_kernels_p35.py`：1 GiB `cuMemsetD8Async` + `cuMemcpyDtoDAsync` + 校验）在 5080 上挂住 300 s。控制组（不用驱动内核，只用逐元素 / 归约内核）同样挂住 → 与驱动内核无关。

**刻画**：64 MiB / 0.4 ms 间隔：0.87 s 完成；256 MiB / 0.4 ms：120 s 无进展；1 GiB / 2 ms：17.9 s；1 GiB / 5 ms：9.7 s（无抢占约 1 s）。GPU 忙（97%、78 W），进度计数（排空数）一直在变，所以停滞检测不触发。

**机理**：约 50 万个 CTA 的无循环内核，每次挂起要让剩余 CTA 全部经过 Guardian 排空，每次恢复要重发整个网格让已完成的 CTA 跳过；挂起间隔短于这一循环时永远完成不了（活锁）。

**防护**：`CudaQueueLv3Trap::Interrupt()` 记录挂起时在飞的最后一个内核，同一内核连续 `XSCHED_SM120_STARVATION_LIMIT`（8）次后，下一次挂起不发脉冲、在 Level-1 边界等它完成（路由统计 `starvation_lv1`）。256 MiB / 0.4 ms：5.1 s；1 GiB / 0.4 ms：19.9 s；1 GiB / 2 ms：15.4 s；结果逐字节一致；常规压力测试不受影响。

### 2.9 T-30：多队列测试的负载衰减为全零（测试方法，严重）

**发现**：DEF-41 测试第一次运行，两个 LP 的“错误检查点”几乎相等，且恰好每轮 3 个（570 / 190）——规律性太强，不像抢占错误。本地（无脉冲）原生运行即可复现：同一进程两次重复结果不同，前 3 个检查点与参考不同，后 5 个“一致”。

**根因**：`t.addmm_(A, t, beta=0.5, alpha=0.5)`，`A ~ randn/n` 的谱半径约 0.06，每步约把 `t` 减半，约 150 步后下溢为 0——之后的比较是全零对全零；且 GEMM 输出与输入 `mat2` 同址，早期步骤本身不确定。多队列测试（3,000 步）全部受影响：**DEF-38 此前的正确性结论是空的**（卡死结论有效）。

**修复**：无别名、有界的混沌递推：`u.addmm_(A, t, beta=0.5, alpha=0.5); u.tanh_(); swap(t, u)`，`A` 放大到 1.5/√n（均值稳定在约 0.42，3,000 步逐位确定）；12 个检查点逐一比较，要求末检查点均值 > 0.05。重测：门控开启 6/6、两进程 2/2。

### 2.10 T-29：OBS-20 的根因

**现象**：最终 5060 回归中 `SYN-event-bridge-lv1` 失败，原因是测试自己的原生金标准不确定；复跑 1/5 再现，受控复现 0/80；两次失败都在桌面被大量使用时。

**排查**：在同一 GPU 上并行一个原生 GEMM 负载制造争用，单独运行金标准计算：不加载 XSched 18/25、加载 shim 22/25 次不一致，且金标准**全为 0**。逐步改变：只读 `Y`、在 clone 前睡眠、在 LP 流上 clone、clone 后同步……发现是 clone **之后**的操作：`gold = Y.clone()` 在传统默认流上异步排队，下一轮 `Y.zero_()` 在非阻塞的 LP 流上执行，二者没有顺序约束，争用下清零跑到拷贝之前。clone 后同步：0/20（未修复 20/20）。

**同类**：`bench_prod_ops_p3.py` 的 `golden_once()` 在默认流上 clone 输出后返回，输出张量随即被释放回 LP 流的缓存池，第二次金标准运行复用这块内存（CUB 扫描临时存储）——此前 `S7-cumsum_64m` 两次“整数 cumsum 金标准不确定”即此（负载下旧版 9/10，修复后 0/10）。用脚本扫描全部测试的“clone 之后在非阻塞流上使用且无同步”写法，修正 / 加固 4 处。

### 2.11 OBS-21：一次 LP 迭代不一致（未复现）

背景：5080 上 `S8-prefill-lv3-slo` 一次运行 156 个 LP 迭代中 1 个与金标准不同（HP 20/20 一致；那次 TTFT P99 50 ms，平常 8–11 ms），累计约 1/12,000。

| 假设 | 方法 | 结果 |
|---|---|---|
| 恢复脉冲路径有缺陷 | 测试开关 `XSCHED_SM120_RECOVERY_STALL_US=100` | 单队列测试中恢复脉冲根本不触发；多队列 43–108 次 / 运行，全部一致 |
| 驱逐 / 排空进行中的额外脉冲 | `XSCHED_SM120_TEST_EXTRA_PULSES=3,20` | flash、GEMM、255 寄存器、多队列、S8 共约 3,700 次额外脉冲，全部一致 |
| 驱动内部 memset / 拷贝内核被脉冲截断（且不会重发） | `test_lv3_driver_kernels_p35.py` | 约 13,000 次脉冲，逐字节一致 |
| 测试竞争（T-29 类） | 审查 S8 测试 | S8 在 LP 流上 clone，比较前同步，无此问题 |
| 当时有外来上下文同时运行 | S8 + 同卡原生 GEMM，放行脉冲 | Xid 109 一次、4.3 s 停顿，TTFT P99 约 25 ms；LP 结果错误未复现（约 350 次迭代） |

结论：根因未证实；最可能的机理（当时守护脚本只在条目开始前检查，另一用户的作业可能在运行中启动）现已被 DEF-40 的同步检查与守护脚本阻止；此后的交替 A/B（9,635 次 LP 迭代）、各轮回归中的 S8 条目与上表实验中都未再出现。

### 2.12 其他

- **DEF-34**（寄存器文件分配满时不接受 Trap，硬件）、**DEF-35**（`BRA.U` 漏检）、**DEF-20b**（R254 不可达，关闭）：见 Phase 3.5 报告 §8.2–§8.3。
- **第一梯队 4**：引擎初始化失败（驱动布局不认识）时，路由阶段走 Level-1（`lv1_no_engine`，警告一次并给出驱动版本），初始化失败只尝试一次，`PrepareLaunch` 失败也退化；`XSCHED_SM120_SIMULATE_UNSUPPORTED_DRIVER=1`（`SYN-no-engine`）。
- **T-28**：守护脚本监视到“外来作业”三次都发生在测试打印 PASS 之后——本测试进程退出、上下文拆除时 `nvidia-smi` 仍短暂列出它（`[No data]`、`/proc` 中已不存在、无法追溯父进程）；已离开 `/proc` 的进程不再计入。
- **危害演示测试**（`SYN-event-bridge-hazard`）：需要真实驱逐才能演示；没有发出脉冲时报告 SKIP（5060 桌面 GPU 上）；在 5080 上实际演示出数据损坏。

---

## 3. 新增的工具与测试

| 名称 | 用途 |
|---|---|
| `bench_vllm_mp_p35.py` | 两个 vLLM 进程（HP / LP），模式 ref / solo / native / glb-solo / glb-lv1 / glb-lv3；报告 HP 延迟、LP 吞吐与一致性、LP 路由统计与命令计数 |
| `test_auto_legacy_p35.py` | 默认流 PyTorch 在自动 Level-3 XQueue 下的正确性（DEF-37） |
| `test_regpress255_p35.py` + `kernels/regpress255.cu` | 寄存器压力（255 寄存器、可调占用率、HP 擦除寄存器文件）（DEF-34 / DEF-20b） |
| `test_lv3_stress_kernel_p35.py` | flash / GEMM 高频抢占压力，报告恢复脉冲数 |
| `test_multiqueue_lv3_p35.py` | 多队列（`--procs` 多进程、`--watchdog-s` 卡死时转储、显示 GPU 自动降频、脉冲计数），T-30 后的有界混沌递推 |
| `test_foreign_ctx_p35.py` | 原生受害者 + Level-3 进程（DEF-40） |
| `test_lv3_peers_glb_p35.py` | 两个 Level-3 LP + Level-1 HP，`xserver`（DEF-41） |
| `test_lv3_driver_kernels_p35.py` | 驱动内部内核在脉冲下的完整性；OBS-23 |
| `test_mps_lv3_p35.py` | MPS 下的跨进程 Level-3（自带私有前台 MPS 守护进程） |
| `kernels/ce_vs_sm_probe.cu` | 哪些驱动操作需要空闲 SM（DEF-39） |
| `XCudaShimStats()` | shim 命令计数：传统流 / 无队列的流 / XQueue |
| `XSm120DumpStreams()`、`XSCHED_SM120_WATCHDOG_MS` | 所有 Level-3 队列的主机阶段、控制头与 CTA 状态（不加锁、私有流、带超时、刷新日志） |
| `XSm120Pulses()`、`XSm120RecoveryPulses()` | 本进程发出的脉冲与恢复脉冲数 |
| `XSCHED_SM120_RECOVERY_STALL_US`、`XSCHED_SM120_TEST_EXTRA_PULSES` | 测试开关：恢复脉冲阈值；驱逐中额外脉冲 |
| `p3_guarded_run.sh` | 开始前连续空闲 `QUIET_S` 秒；运行中每秒检查，出现非本测试进程树的计算进程即停止测试；`GUARD_IGNORE`；T-28 修正 |

---

## 4. 环境与运维记录

- **共享 5080**：另一用户以数秒间隔成批提交短作业。原守护脚本只在条目开始前检查，一次作业在测试中途启动（同时出现我方 Xid 109）。改进后：开始前要求连续空闲（回归时 10–60 s），运行中出现外来作业 1 s 内停止本测试，DEF-40 同时不发脉冲。该次重叠无法确认是否影响了对方作业（日志中对方进程没有 Xid），已在进度汇报中如实说明。
- **5080 重启**：第三轮回归结束 31 分钟后，`unattended-upgrades` 升级 `nvidia-container-toolkit` 后重启了服务器（驱动未变）。`/tmp` 下的构建与安装目录被清除，按原配置重建：`cmake -S ~/workspace/sm120preempt/xsched -B /tmp/build_sm120_5080_<user> -DCMAKE_BUILD_TYPE=Release -DPLATFORM_CUDA=ON -DBUILD_SERVICE=ON -DBUILD_STATIC_LIBS=ON -DBUILD_TEST=OFF -DSHIM_SOFTLINK=ON -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_COMPILER=$HOME/.local/cuda-12.9/bin/nvcc`，安装到 `/tmp/xsched_install_5080_<user>`，再运行 `build_regress_bins.sh`；重启后冒烟 3/3。
- **5060 桌面**：多队列压力测试使桌面冻结、整机重启；回归中放行脉冲时桌面进程（ghostty、Xwayland、gnome-shell）与用户正在使用的浏览器（msedge）出现 Xid 31。此后：5060 上默认不发脉冲（DEF-40），本地回归环境不再放行；多队列测试在检测到图形进程时自动降低脉冲频率；高频 Level-3 压力只在 5080 上运行。
- **操作约定**：sudo 密码经标准输入传递，不出现在远端命令行；只按确切 PID 结束自己的进程（`pgrep -f` 会匹配到调用它的 shell 本身）；证据经脱敏脚本（主机名、用户名、其他用户的进程）后入库。

---

## 5. 经验

1. **先确认测试的参考值非退化**：值是否下溢、输入输出是否同址、跨流是否显式同步（T-26 / T-29 / T-30）。一个看似通过的正确性测试可能在比较全零。
2. **结果过于规律时先怀疑测试**（每轮恰好 3 个错误 → T-30）。
3. **“卡住”要区分死锁与活锁**：GPU 利用率、功耗、进度计数是否在变（DEF-38 vs OBS-23）。
4. **主机控制路径不能依赖 SM**：驱动的跨步 / 大块 memset 与设备内拷贝是 SM 内核（DEF-39）。
5. **全 GPU 的机制要考虑 GPU 上的所有上下文**：其他用户、桌面、同一用户的其他进程（DEF-40 / DEF-41）。
6. **退出路径同样是并发路径**：后台线程在静态析构期间继续工作（DEF-42）。
7. **共享机器上的保护要覆盖运行期间**，而不只是开始前（守护脚本、DEF-40 同步检查）。
8. **假设要逐个排除并记录**：OBS-21 的五个假设都有对应实验与数据，即使根因未证实。

---

## 6. 最终状态

| 平台 | 回归 | 说明 |
|---|---|---|
| RTX 5080 | 第三轮全量 288/288；最终构建 SYN 25/25 | Level-3 脉冲有效；含对等进程轮换、驱动内部内核、改正后的多队列、MPS、危害演示；无 Xid |
| RTX 5060 | 全量 287/288 | 桌面 GPU 上 DEF-40 不发脉冲（Level-3 条目按 Level-1 语义运行）；危害演示 SKIP；无 Xid |

端到端（最终构建，5080）：3B LP HP 30.0 / 30.5 ms、LP 92.6%；7B-AWQ LP HP 30.3 / 30.8 ms、LP 88.5%；全部一致。

下一步建议：MPS 下的 vLLM 端到端验证；对 mbarrier / Cluster 内核寻找上下文级（Context CILP）的组合方案；DEF-34 的硬件原因确认（需要厂商信息）。
