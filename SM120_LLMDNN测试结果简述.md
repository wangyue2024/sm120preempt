

整体结论：**在单个上下文内或“专用 GPU + 全租户受 XSched 管理”的多进程部署下，Level-3（Mode 5）在 LLM 推理与非幂等 DNN 训练中都能实现微秒级抢占、接近独占的 HP 尾延迟与极高正确性；但在受 CPU 发射限制的 CUDA Graph 小模型 decode、寄存器文件占满（DEF-34）或共享/桌面 GPU 等场景下，存在明确的吞吐折损或退化边界。**

以下是分类实测结果：

---

### 一、LLM 部署实测效果

#### 1. 不改代码的双进程透明 vLLM 服务（RTX 5080，最新端到端结果）
配置：HP 为 `Qwen2.5-0.5B-Instruct`（短请求 16 token），LP 为 `Qwen2.5-3B-Instruct` 或 `Qwen2.5-7B-Instruct-AWQ`（长 prefill），两进程均零改代码，通过 `XSCHED_SCHEDULER=GLB` + `XSCHED_AUTO_XQUEUE=1` + `xserver`（HPF + 就绪门控）调度（见 [SM120_V2_PHASE3_5_TIER1_ZH.md](doc/archive/SM120_V2_PHASE3_5_TIER1_ZH.md#L248-L275)）：

| 配置 | HP E2E P50 / P99 (ms) | LP 吞吐（占独占） | 一致性 |
|---|---:|---:|---|
| HP 独占 | 30.5 / 30.8 | — | 40/40 |
| native（3B LP，时间片） | 61.9 / 66.6 | 94% | 40/40 |
| `glb-lv1`（3B LP） | 30.0–33.8 / 36.5–39.3 | 88% | 40/40 |
| **`glb-lv3`（3B LP）** | **29.9 / 30.3–31.8** | **91.1%–92%** | **40/40，LP 173 批 0 错** |
| native（7B-AWQ LP） | 67.4 / 68.0 | 92% | 40/40 |
| `glb-lv1`（7B-AWQ LP） | 35.9–49.6 / 56.8–66.2 | 89% | 40/40 |
| **`glb-lv3`（7B-AWQ LP）** | **29.8–31.5 / 30.9–36.1** | **88.3%–89%** | **40/40，LP 0 错** |

- **效果**：HP 端到端延迟基本达到**独占水平**，同时 LP 保留 **88%–92%** 吞吐；P99 显著低于 `glb-lv1`。
- **细节边界**：7B-AWQ 中 Marlin AWQ GEMM、`_topk_topp_kernel` 等约 **19%** 的 Trap 托管内核会触发 **DEF-34**（寄存器文件分配满时不接受 Trap，退化为等内核结束），因此 7B-AWQ 的 HP P99 略高于 3B。

#### 2. 单进程 vLLM 与 CUDA Graph 图内抢占（RTX 5080）
在同一进程内用高优先级流抢占 vLLM（`0.5B / 3B / 7B-AWQ`，贪心解码 **32/32** 条与 native 完全一致，见 [SM120_V2_PHASE3_5_TIER1_ZH.md](doc/archive/SM120_V2_PHASE3_5_TIER1_ZH.md#L176-L205)）：
- **Level-3 + 图展平**：HP 尾延迟最低——7B-AWQ prefill HP P99 压到 **1.39 ms**（native `4.07 ms`、Lv1 `9.55 ms`），7B-AWQ decode HP P99 压到 **1.08 ms**（另一轮 `2.6 ms`；native `3.39 ms`、Lv1 `7.22 ms`）。
- **代价（OBS-17）**：逐节点展平带来约 **5 µs/节点**的 CPU 提交开销，受 CPU 限制的模型吞吐会下降——`0.5B decode` **−36%**，`7B-AWQ decode` **−20%**，`7B / 3B prefill` **−11% / −16%**。不展平则吞吐只降 2%–8%，但 HP P99 退回 Level-1 图边界水平（6.16–10.57 ms）。

#### 3. HuggingFace 服务混部（Suite 8 / Suite 9，`Qwen2.5-0.5B-Instruct`）
- **单进程（Suite 8，Phase 3.2/3.3）**：两卡 16/16 全过、0 错。5080 上 `request` 策略使 TPOT P50 为无 XSched solo 的 **1.02–1.06×**（native 为 1.26–1.37×），挂起 P50 仅 **0.12–0.13 ms**（P99 `0.37–0.82 ms`）。由于按请求整段挂起 LP，原高负载（HP 占空比 ~30%）下 LP 吞吐受 `1 − 占空比` 限制（5080 68%–71%、5060 58%–62%）；在较低 HP 负载（请求间隔 1.5 s / 3 s）下，两卡 LP 吞吐可达 **79%–85%**（Lv3）/ **89%–95%**（Lv1），TPOT P50 为 **0.99–1.07×**（见 [SM120_V2_PHASE3_2_3_3_REPORT_ZH.md](doc/archive/SM120_V2_PHASE3_2_3_3_REPORT_ZH.md#L258-L348)）。
- **多进程（Phase 3.4-2）**：消除同进程 GIL 争用后，`req-lv3` 两卡 TPOT P50 均为 solo 的 **1.00×**；`glb-lv3` 开启就绪门控后两卡 **0 次 Xid 109**，5080 TPOT P50 / P99 为 **1.01–1.04× / 1.10–1.29×**（无门控时 P99 高达 3.1–3.5×，5060 无门控则 4/4 次 Xid 109）（见 [SM120_V2_PHASE3_4_MULTIPROCESS_ZH.md](doc/archive/SM120_V2_PHASE3_4_MULTIPROCESS_ZH.md#L61-L151)）。

#### 4. Level-3 相对原生流优先级（native）的价值边界
在 420 组对照实验（[SM120_V2_PHASE3_5_TIER1_ZH.md](doc/archive/SM120_V2_PHASE3_5_TIER1_ZH.md#L49-L116)）中发现（**OBS-16**）：
- 当 LP 内核留有 SM 空位（部分占用持久化 GEMM、普通 cuBLAS 波间空隙）时，原生高优先级流可硬件共驻，HP P99 已只有 `0.3–1.8 ms`。
- **只有 LP 占满 SM 或 HP 需要大比例 SM 时**，native 才严重劣化——HP P99 随 LP 内核线性涨到 **12.7–26.6 ms**（5060）/ **4.0–19.4 ms**（5080），同步式 Level-1（`lv1-sync`）最高达 **368 ms**；而 Level-3 始终将 HP P99 稳定压在 **0.4–2.6 ms**，与 LP 内核长度无关，LP 保留 **83%–99%** 吞吐。

---

### 二、DNN 推理与非幂等训练实测效果

#### 1. 真实未修改 PyTorch / cuDNN / Triton 负载（Suite 3 & Suite 5）
- **Suite 5（RTX 5080 / 5060，8/8 PASS）**：涵盖 `ViT-B/16`、`Swin-B + ConvNeXt`、`DeepLabV3 + RoIAlign + NMS`、`AMP + 梯度累积 + Fused AdamW`、20 步收敛 31 次抢占、`torch.compile`（`default` / `reduce-overhead`）、`cuDNN BiLSTM + Diffusers UNet`，全部比特级误差 `0.000e+00`（见 [SM120_V2_PHASE3_PRODUCTION_OPS_GROUNDED_TESTS_ZH.md](doc/archive/SM120_V2_PHASE3_PRODUCTION_OPS_GROUNDED_TESTS_ZH.md#L74)）。
- **Suite 3（`PT-01..06`，两卡 11/11 PASS）**：
  - `ResNet-50` FP16 推理：挂起 **0.291 ms**（5060）/ **70 µs**（5080），`0.000e+00` 误差；
  - `ResNet-18` 完整非幂等训练（Fwd + Bwd + AdamW）：挂起 **0.023 ms**（5060）/ **31 µs**（5080），误差 `5.472e-9`；
  - 4 种 Llama SDPA 后端（Math / FlashAttention-2 / xFormers / cuDNN 9.19）：挂起 **0.033–0.539 ms**（cuDNN SDPA 5080 仅 **23 µs**），`0.000e+00` 误差；
  - 挂起期间触发 `torch.cuda.empty_cache()`（`PT-06`）：挂起 `0.139 ms`，无死锁（见 [SM120_V2_COMPREHENSIVE_EVALUATION_ZH.md](doc/archive/SM120_V2_COMPREHENSIVE_EVALUATION_ZH.md#L85-L100)）。

#### 2. 整网 CUDA Graph 训练步图内抢占（DEF-09）
在 8 层 2048 维 MLP 前向 + 反向 + `capturable` AdamW 整网捕获图上（[SM120_V2_PHASE3_5_TIER1_ZH.md](doc/archive/SM120_V2_PHASE3_5_TIER1_ZH.md#L138-L147)）：
- 不展平（图边界）：挂起 P50 / P99 为 **289 / 407 ms**（5060）；
- 展平后：挂起 P50 / P99 降至 **0.13–0.20 / 0.38–1.39 ms**（5060）和 **0.08 / 0.40 ms**（5080），参数 + 梯度 + 优化器状态 **比特一致**，无抢占重放开销仅 **+1.3%**（26.7 → 27.1 ms，GPU 计算时间远大于 CPU 提交代价，被完全隐藏）；
- `DNN-07`（`torch.compile(mode="reduce-overhead")`）：挂起时间从 10–31 ms 降至 **0.09–0.78 ms**，`max_err = 0`。

#### 3. 100% SM 饱和非幂等训练混部（Suite 2，LP 原地 AdamW + HP 推理）
- **RTX 5080**：**HP P50 = `0.060 ms`**（比 Lv1 低 **102.6×**）、**SUSP P50 = `45 µs`**、`SLO ≤ 2 ms = 100%`、**LP 吞吐保留 = `103.4%`**（见 [README.md](README.md#L34)）。
- **RTX 5060**：**HP P50 = `0.083 ms`**、HP P99 = `0.106 ms`（比 native `0.277 ms` 低 2.6×、P50 比 Lv1 低 85×）、**SUSP P50 = `66 µs`**、`SLO ≤ 2 ms = 100%`、**LP 吞吐保留 = `100.7%`**、`0` 权重误差；5 / 10 / 20 / 50 ms 抢占周期扫描均 **100% 达标且 0 误差**（见 [SM120_V2_COMPREHENSIVE_EVALUATION_ZH.md](doc/archive/SM120_V2_COMPREHENSIVE_EVALUATION_ZH.md#L120-L139)）。

#### 4. 29 个生产算子覆盖与稳态开销（Suite 7，DEF-20 + DEF-17 修复后）
在 PyTorch 2.11 + cuDNN 9.19 + Triton 3.6.0 上测得的 29 个常用算子（GEMM/FP8/INT8/MoE、SDPA/RoPE、RMSNorm/LayerNorm/SwiGLU/Softmax、Conv/BN、CUB Sort/Cumsum/TopK、Embedding/Cast/Transpose、Fused AdamW/反向累加，见 [SM120_V2_PHASE3_2_3_3_REPORT_ZH.md](doc/archive/SM120_V2_PHASE3_2_3_3_REPORT_ZH.md#L412-L485)）：
- **正确性**：两卡默认 Lv3 与纯 Mode 5 均 **29/29 比特一致**（修复 DEF-20 漏存最高寄存器后）。
- **稳态开销**：经门控镜像 + `BAR.RED` + 短 CTA 路由优化后，29 个算子批量延迟增量**中位数两卡均为 +0.3%**，最高开销 5060 为 `sort_16m` **+5.7%**、5080 为 `topk_sampling` **+4.9%**（优化前 5080 `rope_apply` +101.2% → 优化后 +2.2%，`transpose_copy` +81.8% → −0.0%）；单内核调用提交延迟 Lv1 +1.1–1.2 µs、Lv3 +2.2–2.4 µs。
- **覆盖率**：当前软件栈下这 29 个算子未触发 `mbarrier`/Cluster/Cooperative 退化（注：默认短 CTA 路由会把部分无循环短核路由到 Level-1 以免除 Guardian 开销，如需要亚毫秒抢占可关闭该路由，纯 Mode 5 下开销最高也仅 +7.3%–+8.0%）。

---

### 三、当前部署边界与未覆盖项（客观约束）

1. **多进程协调前提**：由于 BAR0 脉冲全 GPU 广播且与上下文时间片切换存在竞争（DEF-27 / DEF-40 / DEF-41），生产部署要求**专用无显示 GPU + 所有 GPU 进程均在 XSched 管理下**（配合 `xserver` 就绪门控 / 轮换，或同一 MPS 下运行）；若检测到外来未接管进程或桌面图形上下文，Level-3 会自动退化为 Level-1。
2. **硬件/新算子退化**：寄存器文件满（DEF-34，如 7B-AWQ 的 Marlin GEMM）以及未来的 TMA / `mbarrier` / Cluster / 协作内核目前均退化到 Level-1 内核边界等待。
3. **尚未评测项**：`SGLang` 推理引擎、以及 **MPS 模式下的端到端双进程 vLLM** 目前尚未实测（见 [SM120_V2_PHASE3_5_TIER1_ZH.md](doc/archive/SM120_V2_PHASE3_5_TIER1_ZH.md#L386) 与 [05_上下文合并_MPS成果与边界.md](advisor_discussion_sources_20261129/05_上下文合并_MPS成果与边界.md#L36)）。