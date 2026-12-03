# 后续研发执行记录（2026-12-02 起）

> 仅用于学术用途，不用于商用；个人工作记录，证据已脱敏（不含主机名、他人用户名与进程、口令、私有路径）。
> 依据规划：[`../SM120_后续研发方向与详细规划_ZH.md`](../SM120_后续研发方向与详细规划_ZH.md)。
> 起点：分支 `phase3-def20-production-testing`，提交 `dfaa389`。
> **状态（2026-12-03）**：规划各项均已完成（阶段 F 的 F2–F4 为可行性分析，实现属长期项）。**按主题组织的主参考**：[`../doc/SM120_V2_LEVEL3_RD_FOLLOWUP_MECHANISMS_ZH.md`](../doc/SM120_V2_LEVEL3_RD_FOLLOWUP_MECHANISMS_ZH.md)（知识、机制原理与实现、工具、环境变量、验证结果、部署建议）；本目录是按时间的执行记录。

## 目录结构

| 文件 | 内容 |
|---|---|
| [`00_阶段规划与状态.md`](00_阶段规划与状态.md) | 各阶段任务、验收标准、当前状态（随进度更新） |
| [`JOURNAL.md`](JOURNAL.md) | 按时间顺序的工作日志：做了什么、结果、证据位置 |
| [`KNOWLEDGE.md`](KNOWLEDGE.md) | 本轮获得的知识与事实清单（带证据等级与出处） |
| [`A_观测与基线.md`](A_观测与基线.md) | 阶段 A：默认计算抢占模式（CILP）、模式可在线修改、上下文切换时间线、RM 驻留查询不可用 |
| [`B_DEF27机理与修复.md`](B_DEF27机理与修复.md) | 阶段 B：DEF-27 的机理定位（与抢占模式、处理程序内容无关，取决于脉冲时刻）与修复（CE 控制写入、精确等待、驻留栅栏、保持内核） |
| [`C_只作用于自己context的触发.md`](C_只作用于自己context的触发.md) | 阶段 C：驻留栅栏使脉冲不再打到同卡非 XSched 计算进程；`XSCHED_SM120_FOREIGN_CTX=fence` |
| [`D_挂起延迟优化与批量抢占.md`](D_挂起延迟优化与批量抢占.md) | 阶段 D：挂起延迟构成、新旧对比、批量抢占（D3） |
| [`A3_FECS非注入读取器与脉冲时序.md`](A3_FECS非注入读取器与脉冲时序.md) | A3：非注入 FECS 读取器、脉冲落点硬件真值、多租户时挂起的实际机制 |
| [`F_覆盖面可行性分析.md`](F_覆盖面可行性分析.md) | 阶段 F：cluster / mbarrier / 协作内核 / 极大网格 / 图展平的测量与可行性分析 |
| [`S_本轮总结与部署建议.md`](S_本轮总结与部署建议.md) | 本轮总结、部署建议、未完成项 |
| `evidence/` | 原始日志与测量数据（已脱敏）。**只保存在开发机，不入库**（`.gitignore`）；关键数字已转录到本目录与 `doc/` 的文档中 |

工具与测试代码放在仓库常规位置（`xsched/test/sm120_v2/eval/` 等），本目录只引用。

## 知识条目按主题索引（`KNOWLEDGE.md`）

| 主题 | 条目 |
|---|---|
| 驱动接口、RM 控制、驻留查询、调试器挂起 | K-01 – K-07、K-11、K-12、K-38、K-84 |
| 计算抢占模式（CILP / CTA） | K-03、K-08 – K-10、K-14 – K-17、K-30、K-34、K-35 |
| 小线性拷贝与 GR 驻留、控制写入路径 | K-18、K-19、K-23 |
| DEF-27 触发条件与修复 | K-20 – K-29、K-31、K-33、K-44、K-85、K-91 |
| 驻留栅栏与外来进程（`fence`） | K-32、K-36、K-37、K-46、K-72、K-105、K-107 |
| 挂起延迟构成与优化、批量抢占 | K-40 – K-43、K-45、K-48、K-51 |
| vLLM 端到端、7B 诊断与 KV 预算陷阱 | K-47、K-49、K-50、K-52 – K-66（K-50、K-56 已撤销） |
| K-77（脉冲紧跟切回的静默损坏）与心跳门控 | K-67 – K-82、K-86、K-87、K-98、K-111 |
| DEF-34 再认识 | K-54、K-57、K-83、K-90 |
| 显存与延迟提交 arena | K-64、K-92、K-94、K-96 |
| 论文基线与分层方案 | K-93、K-97 |
| 两个 Level-3 进程 | K-33、K-81、K-101、K-104 |
| MPS（端到端、恢复波次、故障注入、杀进程连带） | K-88、K-89、K-95、K-99、K-102、K-103、K-107、K-110 |
| 覆盖面（极大网格、图展平、cluster / mbarrier / 协作内核） | K-106 |
| A3：FECS 读取器、时钟、脉冲落点、多租户下的排空式抢占 | K-108、K-109、K-111、K-112 |
| 签收与默认值决定 | K-39、K-100、K-105 |

## 证据等级

【实测】可复现测量 / 日志；【代码】源码或反汇编直接可见；【接口文档】驱动头文件中的接口说明；【推断】由实测与代码推出；【推测】未验证的假设。

## 运行规程（摘要）

- 只在自己的进程与 context 上操作；共存测试中的参照进程由测试自己启动。
- 共享 RTX 5080：每次 GPU 运行前确认没有其他用户的计算进程；Level-3 / root 运行经守护运行器（运行中出现外来作业即停止本测试）；前后检查 Xid。
- 本地 RTX 5060（带桌面）：不做高频或多队列 Level-3 压测；桌面相关验证需本人在场。
- 口令只经 stdin 传给 `sudo -S`，不写入命令行、文件或记录。
- 新机制以环境变量开关引入，默认保持现有保护（DEF-40 外来检测、就绪门控、轮换）。

## 本轮新增 / 修改的环境变量（2026-12-02 – 12-03）

| 变量 | 默认 | 作用 |
|---|---|---|
| `XSCHED_SM120_LV3_CTXSW_MODE` | 未设（不改） | `cta` / `wfi` / `cilp`：Level-3 队列创建时设置本 context 的计算抢占模式 |
| `XSCHED_SM120_PRECISE_WAIT` | 1 | 挂起路径的短等待用自旋让步代替 `sleep_for` |
| `XSCHED_SM120_CE_2ROW` | 1 | 小控制写入改为 2 行 2D 拷贝，走拷贝引擎，不等本 context 驻留 |
| `XSCHED_SM120_RESIDENCY_FENCE` | 1 | 每次脉冲前的驻留栅栏 |
| `XSCHED_SM120_PULSE_HOLD` | 未设置 = 开（**MPS 客户端默认关**，K-110） | 脉冲前后用 1-CTA 保持内核防止本 context 空闲让出 |
| `XSCHED_SM120_HOLD_MAX_US` | 20000 | 保持内核自旋上限（`%globaltimer` 计时，K-110） |
| `XSCHED_SM120_FOREIGN_SYNC_CHECK` | 未设置：`fence` 下用缓存（MPS 客户端仍同步） | 每次脉冲前同步查询 NVML（K-46、K-105、K-107） |
| `XSCHED_SM120_PULSE_LOG` / `_EVICT_STATS` | 未设置 / 0 | A3 诊断：脉冲时间（含 BAR0 PTIMER）/ 驱逐统计与逐轮记录（K-108、K-109、K-111） |
| `XSCHED_SM120_FOREIGN_CTX` | **未设置 = `fence`**（12-03 起，K-105；原 `block`） | `fence`：外来计算进程存在时依赖驻留栅栏 + 心跳门控继续发脉冲（外来图形进程、同一 MPS 服务器的非 XSched 客户端仍扣住，K-107） |
| `XSCHED_SM120_BATCH_PREEMPT` | **1**（12-03 起，K-105） | D3：调度器一次操作挂起同一 context 的多个 Level-3 队列时，全部武装后只发一个脉冲 |
| `XSCHED_SM120_HEARTBEAT_GATE` / `_HEARTBEAT_TIMEOUT_US` | 1 / 3000 | 栅栏等待过时，等保持内核心跳连续 ≥ 50 µs 后在心跳新鲜时发脉冲（K-82，修复 K-77 且不打到他人） |
| `XSCHED_SM120_FENCE_SETTLE_US` / `_SETTLE_MIN_US` / `_FENCE_RECHECK` | 50 / 20 / 1 | 心跳门控超时时的回退：延迟后复查一次栅栏 |
| `XSCHED_SM120_ARENA_LAZY` / `_ARENA_RESERVE_GB` | 1 / 32 | arena 只预留地址、在挂起武装时才提交物理内存（K-96，恢复 vLLM KV 预算） |
| `XSCHED_SM120_LV1_KERNELS` | 空 | 逗号分隔的内核名子串，命中者走 Level-1 边界（逃生开关 / 诊断） |
| `XSCHED_SM120_TEST_NO_INTERRUPT` / `_TEST_NO_PULSE` | 0 | 测试：插桩但挂起从不抢占 / 写 cmd 但不发脉冲 |

## 本轮新增的工具与导出

- `xsched/test/sm120_v2/eval/probes/rm_ctx_probe.cu`：本进程 context 的 RM 状态探查（模式读写、驻留查询、控制写入路径测量、调试器挂起探查）。
- `xsched/test/sm120_v2/eval/probes/ctxsw_timeline.py`、`ctxsw_failure_timeline.py`：nsys 上下文切换时间线解析（注意 K-28：nsys 下的观测需谨慎）。
- libhalcuda 导出：`XSm120Get/SetComputePreemptMode`、`XSm120StageStats`、`XSm120TestNoopPulse2`（测试专用）、`XSm120SuspendBatchBegin/End`、`XSm120BatchStats`（D3）。
- libpreempt：`preempt::SuspendBatch`（`xsched/preempt/hal/suspend_batch.h`，HAL 注册的批量挂起钩子，执行器使用）。
- `test_multiqueue_lv3_p35.py --preempt group|sched`（D3 A/B）。
- `test_rf_threshold_rd.py` + `kernels/rfprobe.cu`（DEF-34 寄存器阈值扫描）。
- `bench_vllm_mp_p35.py`：`--tag`、`--lp-kv-blocks`（固定 KV 容量）、`--foreign-busy`、`--mps`，结果中的脉冲 / 批量 / Xid / KV 容量 / 显存 / 错批明细。
- `test_foreign_ctx_p35.py`：施加方逐位自检、`--agg-linear`、`--agg-shapes`、`--no-victim`；输出延迟 / 复查 / 心跳计数。
- libhalcuda 导出（12-03）：`XSm120FenceSettles`、`XSm120FenceResettles`、`XSm120HeartbeatStats`、`XSm120MemStats`。
- A3（12-03）：`probes/fecs_reader_rd.c`（非注入 FECS 上下文切换读取器）、`probes/gtcal_rd.cu`（PTIMER 与 CLOCK_REALTIME 校准）、`a3_pulse_residency_rd.py`（脉冲落点、慢挂起与逐轮驱逐归因）；libhalcuda 导出 `XSm120EvictStats`；`test_foreign_ctx_p35.py` 增加同步挂起时延与驱逐统计。
- MPS（12-03）：`test_mps_fault_rd.py`（故障注入，`--a-kind lv3|lv1|native`、`--b-level`）、`mps_cave_probe_rd.py`（洞穴地址与保持内核状态）。
- `test_ctxsw_race_p35.py` 新选项：`--lp-ctxsw-mode`、`--lp-action noop|noop-fenced|noop-held`、`--lp-force-mode1`、`--nvtx`、`--phase-file`；结果行打印 `LP_STAGES`。
