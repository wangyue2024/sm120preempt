# 05　最新的“上下文合并”成果：MPS 作为跨进程冲突的结构性方案

> 提交：`98b0b3d`（2026-11-27）。证据：`doc/evidence/phase3_5_round2_20261127/mps_evidence.txt`；测试 `xsched/test/sm120_v2/eval/test_mps_lv3_p35.py`（回归 `SYN-mps-lv3`）。
> 说明：“上下文合并”指 MPS 让多个进程共用一个硬件上下文；它与早先放弃的 `release/context-isolation` 分支（`CudaContextRegistry`，按上下文隔离 `cuCtxSynchronize` / `cuMemFree`，未接入、已删除，保存在提交 `84e10dc`）**不是一回事**。

---

## 1. 为什么 MPS 能解决 DEF-27 / DEF-41

- DEF-27/41 的必要条件是“GPU 上有 ≥2 个分时运行的上下文，在 Trap 窗口内发生时间片切换”（`03_…md` §3.1）。
- MPS 客户端进程共用 MPS 服务器的**一个硬件上下文**，客户端之间**没有时间片切换**，于是这个条件在结构上不存在【推断，下面的实验验证了结果】。
- 每个 XSched 客户端仍在自己的进程中安装 Trap 处理程序、使用自己的控制块（8/8 个客户端进程正常安装）【实测】。

## 2. 实验（RTX 5080，测试自带私有前台 MPS 守护进程，只有测试进程连接）

| 实验 | 配置 | 结果【实测】 |
|---|---|---|
| A. 两个 Level-3 进程，放行对等、不轮换（`XSCHED_SM120_LV3_PEERS=allow`） | `test_multiqueue_lv3_p35.py --procs 2 --queues 2`，每进程 2 队列、6,000 步、12 个非退化检查点 | **8/8 次通过**，每进程约 3,770–3,840 次脉冲，检查点全部一致，**0 Xid**（不用 MPS 时同配置 14/14 次 Xid 109） |
| B. 默认设置（DEF-40/41 识别 MPS） | 同上 | 3/3 通过，每进程约 3,405–3,425 次脉冲 |
| C. `xserver` 下 2 LP + 1 HP，**关闭轮换** | `test_lv3_peers_glb_p35.py --exclusive 0` | 2/2 通过，每 LP 879–950 次脉冲，HP P99 1.51–1.55 ms，0 Xid（MPS 识别前同配置脉冲被扣住：pulses [0, 0]，80 条 withheld 告警） |
| D. 回归 `SYN-mps-lv3` | 两个 Level-3 MPS 客户端 + 非 XSched MPS 客户端 | 5080 2/2（脉冲 3,409–3,479），5060 1/1；非 XSched 客户端不受影响 |
| E. **非 XSched MPS 客户端，放行脉冲** | 原生 GEMM 客户端与 Level-3 客户端同在 MPS 中 | **Xid 13**（`Graphics SM Warp Exception … Illegal Instruction Encoding`、`Multiple Warp Errors`，GPC 6 TPC 5 SM 0/1），约 5 分钟后 **MPS 服务器 Xid 43**，整个 MPS 服务器退出；守护进程随后正常关闭，之后原生作业运行正常 |
| F. 同上，默认（检测到非 XSched 客户端不发脉冲） | — | 受害者 2,277 次迭代 0 错；侵略者 2,481 次挂起（退化） |

## 3. 代码改动（DEF-40/41 识别 MPS）

- `TenantGuard` 用 `nvmlDeviceGetMPSComputeRunningProcesses_v3` 识别 MPS 客户端。
- 本进程与对端**都是同一 MPS 服务器的客户端**时，不适用 DEF-41 的对等规则（可以并发发脉冲，不需要轮换）。
- 本进程是 MPS 客户端时，`nvidia-cuda-mps-server` 本身不算外来租户；但它承载的每个客户端仍被逐个检查，**非 XSched 客户端仍算外来**。

## 4. 边界与风险（客观）

1. **共享故障域**：实验 E 显示一个客户端的严重错误会让整个 MPS 服务器退出，所有客户端受影响。这是 MPS 的固有属性，也意味着 Level-3 的任何缺陷在 MPS 下影响面更大。
2. **非 XSched 客户端不受保护**：MPS 只去掉了时间片切换，没有让脉冲变得“按客户端”生效；DEF-40 检查在 MPS 下仍必需。
3. **为什么非 XSched 客户端是 Xid 13 而不是 Xid 109**：没有时间片切换，所以不是切换超时；它的线程束进入了处理程序后执行出错（非法指令编码）【实测现象；机理未查明——推测与 MPS 下处理程序 / 常量窗口的组织方式有关】。
4. **未验证**：MPS 下的端到端 vLLM（两个 vLLM 进程作为 MPS 客户端）；MPS 下 HP 的延迟特性（MPS 客户端的 SM 共享方式与时间片不同，HP / LP 的隔离可能不同）；MPS 的 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 等资源限制与 Level-3 的交互；客户端崩溃 / 退出时控制块与 arena 的清理。
5. **部署要求**：GPU 上所有进程都必须是 XSched 管理的 MPS 客户端；MPS 守护进程的生命周期与权限（本测试使用私有前台守护进程与私有目录，避免影响共享机器上的他人）。

## 5. 与其他跨进程方案的比较

| 方案 | 去掉冲突的方式 | 多个 Level-3 进程 | 代价 | 状态 |
|---|---|---|---|---|
| 就绪门控 | HP 等 LP 驱逐完成 | 不覆盖 | HP 多等 160–580 µs | 默认（GLB） |
| Level-3 轮换 | 同时只有一个 Level-3 进程运行 | 覆盖（串行） | LP 之间不并发 | 默认（`xserver`） |
| MPS | 一个硬件上下文 | 覆盖（并发） | 共享故障域；全员必须是 XSched 客户端 | 已验证（正确性、0 Xid），端到端未做 |
| Context CILP | 用硬件上下文切换做跨进程抢占 | — | 粒度 = 进程；约 420 µs | 后端存在，未与 Mode 5 组合验证 |
| 独占进程模式 | 只允许一个上下文 | — | 失去多进程共享 | 未测 |

## 6. 可向导师讨论的问题

- MPS 的共享故障域在生产中能否接受？论文的部署假设中 MPS 是否是可选项？
- MPS 下的 HP / LP 隔离应如何评测（空间共享 + Level-3 时间抢占的组合）？
- 是否值得做 MPS 下的端到端 vLLM 与故障注入（客户端崩溃）实验？
