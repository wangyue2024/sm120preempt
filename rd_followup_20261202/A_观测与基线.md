# 阶段 A：观测与基线（2026-12-02）

> 对应规划 D1。证据目录：`evidence/A1_rm_probe/`、`evidence/A2_ctxsw_trace/`。知识条目见 `KNOWLEDGE.md` K-08..K-16。

## 1. 结论

| 问题 | 回答 | 等级 |
|---|---|---|
| CUDA context 默认的计算抢占模式 | **CILP**（两卡、两驱动） | 实测 |
| 能否在运行中的 context 上改模式 | 能：`SET_CTXSW_PREEMPTION_MODE`（传 TSG 句柄）约 260–380 µs，读回一致，内核正常 | 实测 |
| 改为 CTA 后硬件切换行为是否改变 | 是：400 ms 的 CTA 不再每约 2.14 ms 被切走，而是一次跑完 | 实测 |
| CTA 模式的代价 | 其他 context（包括新进程初始化）要等该 context 当前 CTA 结束才能用 GPU（2 s CTA 时等 2 s，未出 Xid） | 实测 |
| 能否经 RM 判断“当前驻留的是不是自己” | 不能：`GET_CURRENT_RESIDENT_CHANNEL` 返回恒定值，单次约 110 µs | 实测 |
| 能否观测上下文切换时间线 | 能：5080 上 `nsys --gpuctxsw`（root）给出每 context 的驻留区间；没有抢占类型标签 | 实测 |
| 能否在 XSched 中（含 Python 进程）读写 context 抢占模式 | 能：经 cuxtra 的每 context 模块取 RM 句柄，无需 ioctl 钩子；已实现 `XSm120Get/SetComputePreemptMode` 与 `XSCHED_SM120_LV3_CTXSW_MODE` | 实测 |

**对 DEF-27 的意义**：默认 CILP 意味着计算 context 被时间片切出时，线程束要进入 trap 处理程序由驱动代码保存——与 Mode 5 共用处理程序的前提成立。改为 CTA 后，硬件切换不再进入处理程序（K-15），所以“LP 使用 CTA 模式”是值得在阶段 B 验证的机制级修复。

## 2. 方法

### 2.1 `rm_ctx_probe`（`xsched/test/sm120_v2/eval/probes/rm_ctx_probe.cu`）

- 可执行文件以 `-Xlinker -export-dynamic` 链接并定义 `ioctl`，使 libcuda 的 RM 调用经过它；记录每次 `NV_ESC_RM_ALLOC` 的类、句柄与父对象。
- GR channel 取 compute 对象（`0xcec0`）的父对象，TSG 取该 channel 的父对象，subdevice 取同一 client 下的 `0x2080` 对象。
- 只对本进程自己的对象发 RM control：`GET_CTXSW_MODES`、`SET_CTXSW_PREEMPTION_MODE`、`GET_WORK_SUBMIT_TOKEN`、`NVA06C GET_INFO`、`GET_CURRENT_RESIDENT_CHANNEL`；`spin` 子命令在设模式后用 400 ms 级的长 CTA 占满 SM。
- `kmod` 子命令（`-DWITH_CUXTRA` 链接 cuxtra 静态库）把 cuxtra 的每 context 模块中的句柄与钩子捕获的句柄比对：client、subdevice、GR TSG 完全一致；cuxtra 的 channel 是同一 GR TSG 中的另一个 channel，模式查询在两者上结果相同。

### 2.2 上下文切换时间线

- `nsys profile --gpuctxsw=true`（root）运行两个本进程测试程序；`nsys export --type sqlite` 后用 `probes/ctxsw_timeline.py` 统计每个 context 的驻留区间（`RESTORE_START` → `SAVE_END`）。
- 判断切换类型的方法：每个 CTA 自旋 400 ms。若 context 每约 2 ms 就被切走，切换发生在 CTA 中途，只能是 CILP；若一次驻留持续 400 ms，切换等待了 CTA 结束（CTA 模式）。

## 3. 数据摘要（RTX 5080，GPU 上无其他进程）

| 配置 | 每 context 驻留段数 | 驻留时长 P50 | 最长 | 切换空隙 P50 |
|---|---|---|---|---|
| 两进程默认（CILP） | 105 / 105 | 2.144 ms | 11.1 ms | 45 µs |
| 两进程各设 CTA | 15 / 16 | 1.0–1.3 ms（启动期短段） | **400.04 ms** | 34 µs |

模式设置时延：单独 377 µs；对端 CILP 正在运行时 326 µs；对端 CTA 且 CTA 长 2 s 时，另一进程的 CUDA 初始化被推迟约 2 s。

## 4. 对规划的修正

1. **调试器会话对象**：libcuda 在每个 context 中已分配一个 `0x83de` 对象（K-11），规划中“正常运行时调试器句柄为 0、`SUSPEND_CONTEXT` 路径从未被走到”的推断不成立；阶段 C 可直接使用该对象做本 context 的挂起探查。
2. **D3-2（驻留检查后再写 BAR0）放弃**：RM 的驻留查询不可用（K-12）。若要驻留信息，只剩 FECS 跟踪（有延迟，只适合事后分析）。
3. **CTA 模式的部署代价**需要在阶段 B 明确：对受 XSched 管理的对端，LP 内核由 Mode 5 抢占，影响小；对不受管理的 context（桌面），其等待上限变为 LP 的 CTA 长度。可选折中：只在 Trap 窗口内切到 CTA（每次多约 2 × 300 µs 的 RM 调用，需评估）。

## 5. 待办

- A3：在 `test_ctxsw_race` 失败复现中叠加 `nsys --gpuctxsw`，看失败前最后的切换时间线（阶段 B 的对照组可同时完成）。
- A4：挂起延迟逐阶段分解——已在 `PreemptStream` 加入阶段计时（`XSm120StageStats`），`test_ctxsw_race` 打印 `LP_STAGES`；待 B2 结束后部署到 5080 测量。
