# 第二轮工作日志

- **2026-12-03 12:50 CST** 建立目录与规划；P1-a 开始：阅读 Guardian（任何非零 cmd 都排空新 CTA）与处理程序分发（只对 6 / 1 / 5 动作），确定 cmd = 3 方案。
- **13:00–14:10 CST** P1-a 实现：`Sm120PreemptMode::kDrainOnly` / `kCmdDrainOnly = 3`；`ArmPreemptLocked` 对只排空不提交 arena、不做租户检查、写 cmd 3；`PreemptStream` 只排空时不取脉冲锁、不保持 / 栅栏 / 脉冲；`ConfirmPreemptLocked` 只排空时不发恢复脉冲；`PreemptBatch` 只在有非只排空成员时发脉冲；队列侧：路由 `lv3_drain`（`XSCHED_SM120_MBARRIER_DRAIN`）、`drain_only` 标志、`DrainOnlyInFlight()`（每次只排空内核发射后记录事件，事件未完成时整个挂起按只排空处理，防止排在其后的普通内核选中 Mode 5 而驱逐仍在运行的 mbarrier 内核）、`XSm120DrainOnlyRounds`；Guardian：只排空开启时 mbarrier 内核照常插桩。新测试 `kernels/mbarprobe.cu` + `test_mbarrier_drain_rd.py`（`--peer`、`--mixed`）。5060 全部通过（R2-03、R2-04），默认改为开启，转 5080 验证。
- **14:10–14:40 CST** 5080 被其他用户的 cublas 作业占用，守护运行器等待中（v44：mbarrier 场景 + quick 回归）。P1-b：实现实验开关 `XSCHED_SM120_SWITCHED_DRAIN`（`ResidencyFence(allow_skip)` 返回 `kFenceSkipPulse`，`PreemptStream` 只排空；恢复脉冲与批量路径不受影响；导出 `XSm120SwitchedSkips`）；5060 上脉冲减少约 97%、时延与正确性不变（R2-05）。
- **14:40–15:40 CST** cuDNN 融合注意力是 mbarrier 内核，只排空收益约 24×（R2-07）；切出即只排空设为默认（批量路径同样适用），5060 新默认浸泡通过（R2-08）；P2 分析与取舍（`P2_分析与取舍.md`）。5080 一直被其他用户的 cublas 作业占用：停掉等待中的 v44（只按 PID 停自己的守护运行器，未在测试中），以新默认重建并启动 v45（mbarrier / cuDNN、切出即只排空对照、vLLM 默认 / 外来忙 / 两个 Level-3 / MPS、MPS 故障注入、quick 回归；`WAIT_BUSY_S=14400` 以免因他人作业跳过）。
- **15:40–17:10 CST** v45 完成：154 / 154、0 Xid；只排空两卡一致（R2-11）；切出即只排空 5080 脉冲 −82 – −100%、时延不变（R2-12）；vLLM 默认 / 外来忙 / 两个 Level-3 / MPS 全部逐位正确（R2-13）。启动 v46（P2-b 大样本浸泡）。
- **17:10–18:15 CST** v46（P2-b 大样本）与 v47（纯 Mode 5 / 混合占空比浸泡）全部通过（R2-14、R2-15）；单租户挂起 p50 降到 137–142 µs。重新生成主参考的 Word 版；第二轮收尾提交。
- **18:15–18:45 CST** P2-a 改做安全形态：空闲流释放延迟 arena 的物理内存（本流同步时 + 其他流挂起时 try_lock 扫描），5060 测试通过（R2-16）；启动 v48（5080：空闲释放测试、vLLM 3B / 7B 开 / 关对比、quick 回归）。
- **18:45–19:50 CST** v48：空闲释放测试 234 → 78 MiB、vLLM 3B / 7B 开关对比（arena 为工作集，不变）、quick 回归 + 专项 138 / 138、0 Xid（R2-17）。P2-a 以安全形态完成。
