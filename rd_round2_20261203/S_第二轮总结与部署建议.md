# 第二轮研发总结与部署建议（2026-12-03 – 12-05，最终版）

> **依据**：`00_规划与状态.md`、`KNOWLEDGE.md`（R2-01 – R2-34）、`JOURNAL.md`、`P2_分析与取舍.md`、`evidence/`。
>
> **实验环境**：RTX 5080 是共享服务器，经守护运行器执行：每项测试前要求 GPU 空闲，运行中出现他人作业即停止。本地 RTX 5060 带桌面，测试已获用户授权。两张卡上的实验都只涉及本人的测试进程。
>
> **最终代码**：R2-37 提交（R2-30 回退为默认关闭；含代码审查修正 R2-35 / R2-36）。

## 1. 一页结论

| 第一轮结束时的状态 | 第二轮结果 | 依据 |
|---|---|---|
| 硬件 mbarrier / TMA 内核只能在内核边界挂起（cuDNN 注意力同步挂起 9.4 ms） | **只排空**：新命令字 `cmd = 3`。新 CTA 在 Guardian 处退出，运行中的 CTA 不被陷入；cuDNN 融合注意力 **9.4 → 0.36 ms**，自写 mbarrier + TMA 内核 12–14 → 1.2 ms | R2-01 – R2-04、R2-07、R2-11 |
| 有外来 context 时，每次挂起都要门控并发脉冲 | **切出即只排空**：挂起开始时本 context 不驻留就不发脉冲；两卡脉冲 −82 % – −100 %，时延不变 | R2-05、R2-06、R2-12 |
| Level-3 arena 常驻显存 | **空闲释放**（可选）：2 s 未被挂起的流释放物理内存（测试中 234 → 78 MiB）；vLLM 中 arena 是工作集，不变。代码审查后改为**默认关闭**：修复了恢复窗口缺陷，但长时间挂起后紧接兄弟流挂起的场景会出现 Xid 109 | R2-16、R2-17、R2-35 |
| 饥饿保护（OBS-23）在在途队列深时误判，p99 0.3–0.5 s | **按设备端头部内核年龄判定，只等头部内核**：5080 单租户 p99 319 ms → **156 µs**，繁忙对端 553 → 30 ms，K-109 场景 8.8 → 2.0 ms；LP 只保证活性 | R2-19、R2-21、R2-22 |
| “多租户时切回后几乎驱逐不到 CTA”机理不明 | **结案**：切回后恢复的 warp 能正常驱逐（长 CTA 对照中每轮驱逐量与单租户相同）；驱逐不到，是因为当时本 context 没有在途 CTA | R2-18 |
| 新发现：FP8 rowwise GEMM 走只排空时偶发算错（5080 3 / 360） | 根因：Blackwell cluster launch control（`UGETNEXTWORKID`）。动态持久化内核在部分排空 + 逐 CTA 重放时不安全；**这类内核改走 Level-1**（`lv1_clc`），之后 0 / 650 错 | R2-23、R2-25、R2-26 |
| 恢复后，未启动的 C 状态 CTA 会留下陈旧状态项（新发现的一类隐患） | **恢复后有条件清零 CTA 状态**（`sm120_cond_clear_ctas`）；新增陈旧状态与插桩代码完整性诊断 | R2-26、R2-27、R2-28 |
| 单租户挂起 p50 约 164–179 µs（5080 第二轮初测得 132 µs） | 曾用短等待降到约 80 µs（R2-30），但 full 回归发现它会让真实模型 LP 出错（二分定位、强制开启可复现），**已回退**；当前约 130 µs | R2-30、R2-37 |
| 第二轮改动从未做过源码级审查 | **代码审查**：发现 arena 空闲释放的恢复窗口缺陷（已修复，并因残余的 Xid 109 场景改为默认关闭）、扫描位于挂起关键路径、MPS 下快速等待的前提不成立；第一轮保持核令牌回绕（反向对照证明只影响 1 次脉冲，已修正） | R2-35、R2-36 |
| — | **挂起时延模型**：约 35 µs（主机侧和各等待阶段）+ 约 55 µs（上次恢复后的固定等待，R2-30 回退后恢复）+ 约 23 µs（固定的驱逐时延）+ 约 1.6 µs × 每 SM 驻留 warp 数 | R2-34、R2-37 |
| 回归与浸泡 | **full 回归 291 / 291**；quick 回归 142 / 142；**最终浸泡约 196 万次挂起、181 万次脉冲，0 错、0 Xid** | R2-29、R2-31 |

## 2. 最重要的新认识

1. **Guardian 与处理程序的分工让“只排空”几乎免费可得**（R2-01）。Guardian 对任何非零 cmd 都排空新 CTA，而处理程序只对 1 / 5 / 6 动作，所以奇数命令字 3 天然就是“排空、不驱逐”，不必改处理程序。前提是 mbarrier 内核也要插桩，原来它们完全不插桩（R2-02）。
2. **只排空的效果取决于 CTA 是否短而独立**。非持久化内核（cuDNN 注意力）的挂起时延从整个内核降到在途 CTA 的剩余时间。持久化内核（FP8 rowwise GEMM）每个 CTA 都活到内核结束，只排空没有时延收益（R2-23）。
3. **逐 CTA 重放要求 CTA 相互独立**。Blackwell 的 cluster launch control 让运行中的 CTA 取消尚未启动的 CTA、接手它们的工作，这破坏了这一前提：被取消的 C 状态 CTA 会留下陈旧状态项（R2-25）；部分排空后逐 CTA 重放会进入持久性的上下文级损坏（R2-28）。所以对这类内核，内核边界是唯一安全的挂起点。
4. **用不变量检查代替统计显著性**（R2-26）。偶发的错误结果很难证明因果（3 / 660 对 0 / 450，p ≈ 0.2）；直接检查“流空闲时 CTA 状态项全为零”可以给出决定性证据。
5. **多租户时 Level-3 是驻留性问题，不是硬件问题**（R2-18）。切回后恢复的 warp 能被正常驱逐；“驱逐不到”是因为挂起时本 context 根本没有在途 CTA（内核还在等时间片，或已经跑完）。
6. **饥饿保护应按设备端头部内核判定**（R2-19 – R2-22）。“最后提交的内核”位于在途队列末尾，用它判断会把正常前进误判为饥饿；按 CTA 级进展判定又会放过准活锁。“同一头部内核 ≥ 8 次挂起且 ≥ 200 ms 未完成，就只等它跑完”给出了可解释的上界。
7. **只用合成内核验证的优化，必须用真实模型的逐位测试验收**（R2-30、R2-37）。短等待在约 196 万次合成内核挂起中没有任何错误，却让真实模型的困惑度 LP 每次运行出错 5–10 次（推测是部分驱逐），已回退。另外，实验中的环境变量必须紧贴目标命令：`VAR=x source env && python` 不会把变量传给 Python，这曾使 6 组对照无效。vLLM 的 LP 逐位比较应固定 KV 缓存（`--lp-kv-blocks`）。
9. **测试之外还需要源码审查，审查结论还需要反向对照**（R2-35、R2-36）。arena 空闲释放的恢复窗口缺陷是审查发现的，测试从未覆盖；而审查对令牌回绕严重程度的推断被反向对照推翻（实际只影响 1 次脉冲）。
8. **驱逐时间的大部分不在我们的代码里**（R2-33、R2-34）。我们的保存洞穴已是独立存储序列，统一寄存器保存也已排除；每个 warp 约 1.6 µs 的开销最可能来自驱动自带的处理程序序言 / 尾声。

## 3. 代码改动（第二轮）

| 改动 | 主要文件 | 默认 |
|---|---|---|
| 只排空（`kDrainOnly`、`cmd = 3`、`DrainOnlyInFlight`、路由 `lv3_drain`） | `sm120_trap_engine.{h,cpp}`、`sm120_guardian.cpp`、`cuda_queue.{h,cpp}` | 开（`XSCHED_SM120_MBARRIER_DRAIN=1`） |
| 切出即只排空（`ResidencyFence(allow_skip)`、`kFenceSkipPulse`） | `sm120_trap_engine.cpp` | 开（`XSCHED_SM120_SWITCHED_DRAIN=1`） |
| arena 空闲释放（`ReleaseIdleArenaLocked`、`ReleaseIdleArenas`） | `sm120_trap_engine.{h,cpp}` | **关**（可选；R2-35） |
| 饥饿保护：头部内核年龄判定（`StarvedLocked`）+ 只等头部内核（`head_event_`） | `sm120_trap_engine.cpp`、`cuda_queue.cpp` | 开（8 次挂起且 200 ms） |
| CLC 内核走 Level-1（`BinaryHasClusterLaunchControl`、路由 `lv1_clc`） | `sm120_guardian.cpp`、`cuda_queue.cpp` | 开（`XSCHED_SM120_CLC_DRAIN=0`） |
| 恢复后有条件清零 CTA 状态（`sm120_cond_clear_ctas`） | `sm120_trap_engine.cpp` | 开 |
| 单流 context 的短恢复等待 | `sm120_trap_engine.{h,cpp}` | **关**（R2-37：会损坏真实模型 LP） |
| 诊断：`XSm120DebugStaleCtaStates`、`XSm120DebugVerifyCode`、指令内存填充；计数 `XSm120DrainOnlyRounds` / `SwitchedSkips` / `ArenaIdleReleases` / `StarvationFallbacks` / `SettledRestoreFast` | 同上 | 诊断默认关 |
| 测试：`test_mbarrier_drain_rd.py`（`mbar` / `cudnn-sdpa` / `fp8-rowwise`，`--peer`、`--mixed`、`--stale-scan`），`kernels/mbarprobe.cu`，`test_arena_idle_release_rd.py`；回归新增 `SYN-fp8-clc-peer`、`SYN-cudnn-drain-peer` | `xsched/test/sm120_v2/eval/` | — |

## 4. 第二轮新增或改变的环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `XSCHED_SM120_MBARRIER_DRAIN` | 1 | mbarrier / TMA 内核只排空；0 = 内核边界 |
| `XSCHED_SM120_CLC_DRAIN` | 0 | 1 = cluster launch control 内核也走只排空（**仅实验用，会出错**） |
| `XSCHED_SM120_SWITCHED_DRAIN` | 1 | 挂起开始时本 context 不驻留就只排空、不发脉冲 |
| `XSCHED_SM120_ARENA_IDLE_RELEASE_MS` | **0** | 可选：空闲流释放 arena 物理内存（R2-35 起默认关闭） |
| `XSCHED_SM120_STARVATION_LIMIT` / `_MS` | 8 / 200 | 饥饿保护：同一头部内核至少多少次挂起、持续多久才触发 |
| `XSCHED_SM120_STARVATION_HEAD_WAIT_MS` | 2000 | 触发时只等头部内核的上限；0 = 等全部在途 |
| `XSCHED_SM120_STARVATION_LEGACY` | 0 | 1 = 旧 OBS-23 保护（LP 吞吐优先） |
| `XSCHED_SM120_RESTORE_CLEAR_CTAS` | 1 | 恢复后有条件清零 CTA 状态 |
| `XSCHED_SM120_SETTLED_RESTORE_GUARD_US` | **-1** | 短恢复等待（R2-37 起默认关闭；≥ 0 会损坏真实模型 LP，仅供实验） |
| `XSCHED_SM120_DEBUG_CODE_VERIFY` / `_DEBUG_INSTR_PAD_KB` | 0 | 诊断：插桩代码完整性校验 / 指令内存布局测试 |
| `XSCHED_SM120_TEST_HOLD_TOKEN_START` | 0 | 测试：保持核起始令牌（用于验证回绕，R2-36） |

## 5. 验证汇总（RTX 5080）

| 验证 | 结果 |
|---|---|
| full 回归（含真实 DNN 训练 S5、真实 LLM S6、生产算子 S7 × 5 轮、S8、S9、ACC） | **291 / 291**（最终代码 v69；此前 v56 也是 291 / 291，v65 因 R2-30 为 290 / 291） |
| 最终代码在 RTX 5060 上的真实模型复核（R2-42） | 8 / 8：困惑度 LP（GLB / request）与 S8 服务全部逐位正确，0 Xid（跨卡通用性） |
| 最终代码真实模型浸泡（v72，R2-41） | 49 / 49：困惑度 LP 30 次、S8 服务 10 次、vLLM 3B ×3 / 7B 全部逐位正确；合成竞态约 51 万次挂起 0 错；0 Xid |
| quick 回归 + 专项（审查修正后的最终提交） | **138 / 138**（v64）；此前 142 / 142（v60）、139 / 139（v63） |
| 最终浸泡（v61） | 约 196 万次挂起、181 万次脉冲，0 错、0 Xid（单租户 smem / alu、时间片 25 % / 50 %、繁忙对端 2 / 40 ms、多队列、只排空三类 + 对端 + 陈旧状态扫描、外来 context GEMM、vLLM 3B / 7B） |
| 单租户挂起（alu，168 × 256） | 约 130 µs（R2-30 回退后；第一轮 164–179 µs） |
| vLLM 3B 多进程（GLB） | TTFT p50 3.0–3.4 ms、HP 200 / 200 逐位正确、LP 吞吐 89–94 %（固定 KV 时 LP 全对） |

## 6. 部署建议

1. **单租户或同进程抢占**（最能发挥 Mode 5 细粒度驱逐的场景）：使用默认配置即可，挂起时延约 110–160 µs（第 1 节模型中约 35 µs 的主机侧项，加上约 55 µs 恢复后的固定等待）。
2. **多租户（同卡有其他计算进程）**：默认（`fence` + 切出即只排空）。挂起时延约为“等到自己的时间片”的量级（约 1–2 ms）；HP 跨进程时更应看端到端 TTFT。
3. **含 TMA / mbarrier 的模型**（cuDNN 注意力等）：默认只排空。用 FP8 rowwise 等 CUTLASS sm120 warp-specialized 内核时，它们自动走 Level-1（路由 `lv1_clc`），挂起时延约等于内核剩余时间。**不要设置 `XSCHED_SM120_CLC_DRAIN=1`。**
4. **LP 吞吐敏感、HP 持续高频挂起**的部署：考虑 `XSCHED_SM120_STARVATION_LEGACY=1`，或调小 `XSCHED_SM120_STARVATION_MS`（代价是 HP 尾延迟）。在常规服务负载下两者没有可测差别（R2-40），无需调整。
5. **验证方法**：端到端逐位比较时固定 vLLM 的 KV 容量；怀疑 Level-3 状态有问题时，用 `--stale-scan` 检查不变量。

## 7. 已知局限与开放项

| 项目 | 状态 |
|---|---|
| 饥饿保护默认值（HP 优先 vs LP 吞吐） | **已按数据定为新保护**：五种真实负载 20 次 A / B 无可测差别，取舍只出现在病态高频挂起下（R2-40）；需要 LP 吞吐的部署可用 `XSCHED_SM120_STARVATION_LEGACY=1` |
| CLC 内核只排空时的持久性上下文级损坏 | 根因在用户态检查范围之外；默认从不插桩这类内核 |
| Cluster 内核（P2-c） | 只能在内核边界挂起；约 40 种算子无一使用 cluster，暂缓 |
| 极大网格只重发未完成部分（P2-d） | 通用形态不可行（会改变 `gridDim` 语义） |
| 持久化 TMA 内核的细粒度抢占 | 需要内核在 tile 边界配合，不在透明抢占的范围内 |
| K-77 / DEF-27 的确切硬件机理 | 需要内核特权才能读到的 FECS 标签；触发条件已规避 |
| 驱逐时间 | 当前机制下接近下限（主要开销在驱动自带的处理程序） |
| 桌面卡上长 CTA 约 1 % 挂起的约 22 ms 尾延迟 | 图形 context 分时造成；5080 上没有 |

## 8. 记录索引

- 状态与规划：`00_规划与状态.md`（P1 / P2 / P3 表）；P2 取舍：`P2_分析与取舍.md`。
- 知识：`KNOWLEDGE.md`（R2-01 – R2-34）；日志：`JOURNAL.md`；证据：`evidence/`（v44 – v62，本地保存，不提交）。
- 主参考：`../doc/SM120_V2_LEVEL3_RD_FOLLOWUP_MECHANISMS_ZH.md`（§3.13 – §3.15、§6 环境变量、§9 开放项）及 Word 版。
- 第一轮总结：`../rd_followup_20261202/S_本轮总结与部署建议.md`。
