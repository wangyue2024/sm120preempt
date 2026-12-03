# Blackwell `sm_120` 用户态透明 GPU 硬件抢占（Level-3 Mode 5）文档索引

> 仅用于学术用途，不用于商用；本资料为个人整理、尚未公开，仅代表个人观点。
> 硬件：RTX 5060（GB206，30 SM，驱动 595.99.02，本地桌面）、RTX 5080（GB203，84 SM，驱动 580.95.05，无显示共享服务器）。
> 分支：`phase3-def20-production-testing`。

本目录是**当前状态的详细参考资料**（按主题组织）。面向汇报的文档在仓库根目录：

- **[`SM120_汇报_关键能力与问题_ZH.md`](../SM120_汇报_关键能力与问题_ZH.md)**：按关键词 / topic 组织的单一汇报文档，含关键细节与数据，并链接到本目录对应位置。

---

## 一、按主题导航（当前参考文档）

| 主题 | 文档 | 内容 |
|---|---|---|
| **总体架构** | [`SM120_V2_ARCHITECTURE_ZH.md`](SM120_V2_ARCHITECTURE_ZH.md) | 系统全景、调用路径、Cave 职责概览、BAR0 安全法则与重入保护 |
| **触发与 Trap 机制（底层）** | [`SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md`](SM120_V2_COMPLETE_TECHNICAL_MANUAL_ZH.md) 第 1–5 章 | BAR0 `0x424684` 脉冲、`.text.traphandler` 定位与代码洞、128-bit SASS 编码、Entry Guardian 逐槽位、9 个代码洞逐洞逻辑 |
| **控制面、显存与保存 / 恢复** | 同上 第 6 章 | GDDR7 控制面、`Sm120ControlHeader` / `Sm120CtaEntry` / `u_arena` 逐字节 ABI、端到端 Evict → 并发 → 0 脉冲 Restore 时序 |
| **自适应路由、Shim/HAL、Context CILP** | 同上 第 7 章 | 内核 / 模式自动路由、生产级并发加固、独立硬件 CILP 后端 |
| **XQueue 运行时、调度与透明部署** | [`SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md`](SM120_V2_PHASE3_PRINCIPLES_AND_IMPLEMENTATION_ZH.md) | XQueue、挂起 / 恢复序列、显存回收、透传发射、CUDA Graph 展平、跨流事件、跨进程调度与就绪门控、环境变量全参考、构建 / 回归操作 |
| **2026-12 后续研发：新机制原理与知识体系** | [`SM120_V2_LEVEL3_RD_FOLLOWUP_MECHANISMS_ZH.md`](SM120_V2_LEVEL3_RD_FOLLOWUP_MECHANISMS_ZH.md)（Word 版：[`.docx`](SM120_V2_LEVEL3_RD_FOLLOWUP_MECHANISMS_ZH.docx)，由 Markdown 生成，以 Markdown 为准） | 本轮主参考：DEF-27 触发条件、驻留栅栏 / 保持内核 / 心跳门控、K-77（脉冲紧跟切回）、`fence` 默认与 MPS 例外、延迟提交 arena、批量抢占、多租户下“排空式”抢占、A3 非注入 FECS 读取器与时钟、MPS 故障域、环境变量与验证结果 |
| **能力、缺陷与适用边界（评估）** | [`SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md`](SM120_V2_LEVEL3_CAPABILITY_ASSESSMENT_ZH.md) | 与论文对照、DEF-27 / 40 / 41 跨上下文冲突、DEF-34、退化为 Level-1 的内核类别、缺陷归属、部署约束、场景对照 |
| **缺陷台账（证据）** | [`SM120_V2_PHASE3_DEFECT_LEDGER_ZH.md`](SM120_V2_PHASE3_DEFECT_LEDGER_ZH.md) | 每个 DEF / OBS / T 项的现象、根因、证据、修复、样本量；测试方法问题；调查时间线 |
| **跨卡 / 跨驱动可移植性** | [`SM120_V2_RTX5060_VS_RTX5080_DIFF_ZH.md`](SM120_V2_RTX5060_VS_RTX5080_DIFF_ZH.md) | 5060 vs 5080 的规格、驱动偏移、延迟与行为差异，跨卡移植清单 |

## 一b、2026-12 后续研发轮记录

- 规划：[`../SM120_后续研发方向与详细规划_ZH.md`](../SM120_后续研发方向与详细规划_ZH.md)。
- 执行记录：[`../rd_followup_20261202/`](../rd_followup_20261202/)（`README.md` 为索引）：阶段状态表、按时间的知识清单 `KNOWLEDGE.md`（K-01 – K-112，含撤销与更正）、工作日志 `JOURNAL.md`、阶段报告 A / B / C / D / F / A3、本轮总结 `S_本轮总结与部署建议.md`。原始日志只保存在开发机（不入库），关键数字已转录到这些文档与上面的主参考。
- Word 版：根目录 README 中的 `Blackwell_SM120_Level3_Preemption_Technical_Manual_v2.2.1_ZH.docx` 是技术手册 v2.2.1（第 1–10 章）的排版快照，未包含第 11 章；本轮内容的 Word 版为 [`SM120_V2_LEVEL3_RD_FOLLOWUP_MECHANISMS_ZH.docx`](SM120_V2_LEVEL3_RD_FOLLOWUP_MECHANISMS_ZH.docx)。
- 第二轮（2026-12-03 – 12-04）：[`../rd_round2_20261203/`](../rd_round2_20261203/)（**[总结与部署建议](../rd_round2_20261203/S_第二轮总结与部署建议.md)**、**[完整技术记录](../rd_round2_20261203/T_第二轮技术全记录_问题机理设计与发现.md)**、规划与状态、知识 R2-01 – R2-43、日志、P2 分析与取舍；§9 第三轮候选）；机制见主参考 §3.13（只排空，含 CLC 例外）、§3.14（切出即只排空）、§3.15（饥饿保护）。
- 本轮对既有文档的同步：能力评估 §2.4 后的“2026-12-03 更新”、缺陷台账 §10.15、原理与实现 §2.2 / §9.4 / §9.9 的更新注与 §11.1b 环境变量表、技术手册第 11 章、架构文档第 6 节。

## 二、原始证据

- [`evidence/`](evidence/)：各阶段已脱敏的 JSONL 原始结果、Trace 摘录、SASS 现场、内核日志、回归汇总。
- [`../advisor_discussion_sources_20261129/`](../advisor_discussion_sources_20261129/)：DEF-27 / DEF-34 专题与 2026-11-29 受控实验的原始资料（含 `raw_20261129/`）。

## 三、开发过程归档

[`archive/`](archive/) 保存了按时间线组织的开发过程文档（阶段报告、探索回顾、开发日志、各阶段验证报告）。这些内容的结论都已并入上面的主题文档与缺陷台账；查阅开发经过时参考。

| 归档文档 | 内容 |
|---|---|
| `SM120_V2_PHASE3_5_DEV_JOURNAL_ZH.md` | Phase 3.5 开发全记录（每个问题的排查过程，含走过的弯路） |
| `SM120_V2_PHASE3_5_TIER1_ZH.md` | Phase 3.5 第一梯队：Level-3 价值实验、CUDA Graph、vLLM、透明部署三轮 |
| `SM120_V2_PHASE3_2_3_3_REPORT_ZH.md` | Phase 3.2 / 3.3：正确性收尾与性能优化 |
| `SM120_V2_PHASE3_4_MULTIPROCESS_ZH.md` | Phase 3.4-2：多进程服务测试与就绪门控 |
| `SM120_V2_PHASE3_4_DEF10_BAR0_PROXY_ZH.md` | Phase 3.4-1：非 root 脉冲代理 |
| `SM120_V2_PHASE3_PRODUCTION_OPS_GROUNDED_TESTS_ZH.md` | 生产算子与真实负载接地测试 |
| `SM120_V2_PHASE3_EXPLORATION_REVIEW_ZH.md` | Phase 3 探索回顾 |
| `SM120_V2_COMPREHENSIVE_EVALUATION_ZH.md`、`SM120_V2_VERIFICATION_AND_BENCHMARK_ZH.md` | v2.2 阶段评测与验证 |
| `SM120_V2_PHASE3_SUMMARY_AND_ROADMAP_ZH.md`、`SM120_V2_STATUS_PROBLEMS_AND_ROADMAP_ZH.md` | 阶段汇总与路线图 |
