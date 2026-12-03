# 第二轮后续研发记录（2026-12-03）

> **最终总结与部署建议：[`S_第二轮总结与部署建议.md`](S_第二轮总结与部署建议.md)**（一页结论、新认识、代码改动、环境变量、验证、部署建议、开放项）。
>
> **完整技术记录：[`T_第二轮技术全记录_问题机理设计与发现.md`](T_第二轮技术全记录_问题机理设计与发现.md)**（按问题组织的 14 个专题：机理、探索过程、设计原理、代码实现、验证数据、局限；设计原则、方法论、更正记录；含 Word 版）。

> 仅用于学术用途，不用于商用；个人工作记录。上一轮：[`../rd_followup_20261202/`](../rd_followup_20261202/README.md)。机制说明已并入主参考 [`../doc/SM120_V2_LEVEL3_RD_FOLLOWUP_MECHANISMS_ZH.md`](../doc/SM120_V2_LEVEL3_RD_FOLLOWUP_MECHANISMS_ZH.md) §3.13、§3.14。

| 文件 | 内容 |
|---|---|
| [`T_第二轮技术全记录_问题机理设计与发现.md`](T_第二轮技术全记录_问题机理设计与发现.md) | **完整技术记录**：每个问题的机理、探索、设计原理、实现、验证与局限（另有 `.docx`） |
| [`00_规划与状态.md`](00_规划与状态.md) | P1 / P2 任务、验收标准与状态 |
| [`KNOWLEDGE.md`](KNOWLEDGE.md) | 知识与事实 R2-01 起（带证据等级） |
| [`JOURNAL.md`](JOURNAL.md) | 按时间的工作日志 |
| [`P2_分析与取舍.md`](P2_分析与取舍.md) | 共享 arena、cluster 级排空、极大网格、TSG 方式的分析与暂缓理由 |
| `evidence/` | 原始日志摘要（只保存在开发机，不入库） |

## 本轮结果一览

| 任务 | 结果 |
|---|---|
| P1-a 只排空（mbarrier / TMA） | `cmd = 3`；自写内核同步挂起 12–14 → 1.2 ms，cuDNN 融合注意力 9.4 → 0.36 ms；两卡约 700 次挂起 0 错；默认开 |
| P1-b 多租户 | 切出即只排空：脉冲 −82 – −100%、时延不变；vLLM 默认 / 外来忙 / 两个 Level-3 / MPS 全部逐位正确；默认开 |
| P2-a arena 显存 | 空闲释放已实现（`XSCHED_SM120_ARENA_IDLE_RELEASE_MS`；R2-35 起**默认关闭**，可选）；vLLM 中 arena 是工作集；共享 arena 暂缓 |
| P2-b 浸泡与大样本 | 两卡浸泡合计约 120 万次挂起 0 错、0 Xid；单租户挂起 p50 137–142 µs（R2-08、R2-13 – R2-15） |
| P3-a 切回后驱逐机理 | 驻留性问题，不是硬件不可驱逐（R2-18） |
| P3-b 饥饿保护 | 按头部内核年龄判定 + 只等头部内核：繁忙对端 p99 538 → 31 ms、K-109 p99 27 → 2.9 ms，LP 活性有保证（R2-19） |
| P3-c 长 CTA 尾延迟 | 已知局限（R2-20） |
| 最终代码 full 回归 | 291 / 291（v69，R2-38；R2-30 回退后） |
| 单流挂起时延 | R2-30 曾降到 p50 80 µs，但会损坏真实模型 LP，已回退为默认关闭（R2-37）；当前约 130 µs |
| 合成浸泡（构建中 R2-30 仍开着） | 约 196 万次挂起、181 万次脉冲，0 错、0 Xid（v61，R2-31） |
| 最终代码 quick 回归 / 真实模型 | quick 136 / 136（v70，含真实模型逐位测试，R2-39）；真实模型浸泡 49 / 49（v72，R2-41）；5060 复核 8 / 8（R2-42） |
| 饥饿保护默认值 | 五种真实负载 20 次 A / B 无可测差别 → 保持新保护（R2-40） |
| 第三轮候选（已准备，未运行） | P4-a 模型架构通用性（5 种架构）；P3-d 内核级 FECS 标签（R2-43，已有条件授权）。见总结 §9 |
| P3-f 只排空 + cluster launch control 缺陷 | FP8 rowwise + 对端 3 / 360 错 → CLC 内核走 Level-1（`lv1_clc`，R2-25） |
| P2-c Cluster 级排空 | 分析：需要 cluster 共识的 Guardian，暂缓 |
| P2-d 极大网格 | 维持 F 阶段结论，暂缓 |

## 新增环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `XSCHED_SM120_MBARRIER_DRAIN` | 1 | 硬件 mbarrier / TMA 内核只排空；0 = Level-1 边界 |
| `XSCHED_SM120_SWITCHED_DRAIN` | 1 | 挂起开始时本 context 不驻留就不发脉冲；0 = 心跳门控后发脉冲 |
| `XSCHED_SM120_ARENA_IDLE_RELEASE_MS` | **0**（R2-35 起默认关闭） | 设为例如 2000：流在此时长内未被武装挂起、也没有在途工作时，释放 arena 物理内存（可选；R2-35 场景下会出现 Xid 109） |
| `XSCHED_SM120_STARVATION_MS` | 200 | 饥饿保护：同一设备端头部内核 ≥ `XSCHED_SM120_STARVATION_LIMIT`（8）次挂起且 ≥ 此时长未完成才触发 |
| `XSCHED_SM120_STARVATION_HEAD_WAIT_MS` | 2000 | 触发时只等头部内核完成的上限；0 = 等全部在途（旧式） |
| `XSCHED_SM120_STARVATION_LEGACY` | 0 | 1 = 旧 OBS-23 保护 |
| `XSCHED_SM120_SETTLED_RESTORE_GUARD_US` | **-1**（R2-37 起默认关闭；≥ 0 时会损坏真实模型 LP，仅供实验） | 单流 context 中上次恢复已完成时，挂起前只等这么久再检查一次 `trap_inflight`；< 0 = 原来的 30 + 轮询 + 30 µs |
| `XSCHED_SM120_CLC_DRAIN` | 0 | 1 = cluster launch control 内核也走只排空（实验用，会重现 R2-25） |

## 新增工具

- `xsched/test/sm120_v2/eval/kernels/mbarprobe.cu`：mbarrier + TMA bulk-copy 非幂等多波内核。
- `xsched/test/sm120_v2/eval/test_mbarrier_drain_rd.py`：只排空正确性与挂起时延（`--peer` 他人脉冲、`--mixed` 混合流、`--workload cudnn-sdpa`）。
- `xsched/test/sm120_v2/eval/test_arena_idle_release_rd.py`：空闲释放与重新提交后的驱逐正确性。
- libhalcuda 导出：`XSm120DrainOnlyRounds`、`XSm120SwitchedSkips`、`XSm120ArenaIdleReleases`、`XSm120StarvationFallbacks`；路由统计新增 `lv3_drain`（第 14 项）、`lv1_clc`（第 15 项，R2-25）。
