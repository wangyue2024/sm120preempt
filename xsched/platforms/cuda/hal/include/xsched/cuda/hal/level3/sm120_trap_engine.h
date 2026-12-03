#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "xsched/cuda/hal/common/cuda.h"
#include "xsched/cuda/hal/level3/sm120_arena.h"
#include "xsched/cuda/hal/level3/sm120_guardian.h"

namespace xsched::cuda::sm120
{

/// @brief Simplified Blackwell SM120 preemption modes (v2).
enum class Sm120PreemptMode : uint32_t
{
    kEarlyExit = 1, // Mode 1: Idempotent fast early-exit + CTA-granular replay
    kDrainOnly = 3, // Round 2 P1-a: drain only (cmd 3) - CTAs that have not started exit at the Entry
                    // Guardian, running CTAs are never trapped / evicted and run to completion; no pulse.
                    // For kernels whose state cannot be saved (hardware mbarrier / TMA). Restore = Mode 1 replay.
    kTrapFrame = 5, // Mode 5: Non-idempotent universal trap-frame evict + BPT.TRAP restore
};

enum Sm120CommandWord : uint32_t
{
    kCmdNormal       = 0,
    kCmdMode1Evict   = 1,
    kCmdMode1Replay  = 2,
    kCmdDrainOnly    = 3,   // Guardian drains (cmd != 0); the handler dispatcher NO-OPs every cmd but 1 / 5 / 6
    kCmdMode5Evict   = 5,
    kCmdMode5Restore = 6,
};

enum Sm120CtaState : uint32_t
{
    kCtaStateDone   = 0, // State A (natural completion / cleared)
    kCtaStateReplay = 1, // Mode 1 replay required
    kCtaStateQueued = 2, // State C (drained before entering user code)
    kCtaStateSaved  = 5, // State B (trap frame + SMEM/LMEM/bars/regs saved in slot_id)
};

struct alignas(16) Sm120CtaEntry
{
    uint32_t state;
    uint32_t entry_dec;
    uint32_t slot_id;
    uint32_t warp_mask; // bit w = 1 iff warp w was alive at Mode 5 Evict
};
static_assert(sizeof(Sm120CtaEntry) == 16, "Sm120CtaEntry ABI mismatch");

/// @brief Zero-copy mapped host-device control block per XQueue/CUDA stream.
/// First 32 bytes [0x00..0x1f] hold per-round mutable run state and can be cleared
/// with a single 32-byte DMA transfer/memset after a restored kernel finishes.
struct alignas(16) Sm120ControlHeader
{
    uint32_t cmd;                 // +0x00: Sm120CommandWord
    uint32_t evicted_slots;       // +0x04: ATOMG.E.ADD counter for State B compact slot_id
    uint64_t active_kernel_idx;   // +0x08: Claimed 64-bit kernel_idx
    uint32_t restored_slots;      // +0x10: REDG.E.ADD counter on Cave 1 restore finish
    uint32_t drained_cnt;         // +0x14: Mode 5 State C exits
    uint32_t mode1_exit_cnt;      // +0x18: Mode 1 exits
    uint32_t is_restore_wave;     // +0x1c: 1 while Mode 1/5 restore wave active (cleared by 32B DMA)

    uint64_t arena_va;            // +0x20: Pooled device u_arena VA
    uint32_t slot_stride_bytes;   // +0x28: Bytes per evicted CTA slot in u_arena
    uint32_t max_slots;           // +0x2c: Capacity of u_arena in compact slots
    uint32_t thread_area_off;     // +0x30: Offset within slot to per-thread frame area
    uint32_t thread_frame_stride; // +0x34: Bytes per thread frame
    uint32_t smem_area_off;       // +0x38: Offset within slot to SMEM dump
    uint32_t lmem_area_off;       // +0x3c: Offset within slot to LMEM dump

    uint32_t lmem_cap_bytes;      // +0x40: Effective per-thread LMEM capacity
    uint32_t max_ctas;            // +0x44: Allocated CTA entry capacity in u_control
    uint32_t overflow_err;        // +0x48: Set if slot_id >= max_slots
    uint32_t trap_inflight;       // +0x4c: Active warps currently inside Cave 1 (cmd == 6)
};
static_assert(sizeof(Sm120ControlHeader) == 0x50, "Sm120ControlHeader ABI mismatch");

struct Sm120StreamTelemetry
{
    uint32_t cmd = 0;
    uint32_t evicted_slots = 0;
    uint32_t restored_slots = 0;
    uint32_t drained_cnt = 0;
    uint32_t mode1_exit_cnt = 0;
    uint32_t overflow_err = 0;
    uint32_t trap_inflight = 0;
    uint32_t is_restore_wave = 0;
    uint64_t active_kernel_idx = 0;
    size_t   arena_bytes = 0;
};

class Sm120StreamContext;

/// @brief Context-wide static 9-cave SM120 trap handler engine.
/// Installed ONCE per CUcontext; zero runtime cave re-patching across heterogeneous streams.
class Sm120TrapEngine
{
public:
    static std::shared_ptr<Sm120TrapEngine> Instance(CUcontext ctx);
    static std::mutex &LaunchMutex(CUcontext ctx);

    Sm120TrapEngine(CUcontext ctx, CUdevice dev);
    ~Sm120TrapEngine();

    bool Init();
    bool IsReady() const { return ready_; }
    CUdevice Device() const { return dev_; }
    bool HasBar0() const { return arena_.HasBar0(); }
    bool FireEvictPulse();
    /// Phase D / H-03 (2026-12, rd_followup K-18, K-21): wait until THIS context is resident on
    /// the GR engine and executing, by syncing a 4-byte linear host-to-device copy on a private
    /// stream (small linear copies only execute while the context is resident). Called right before
    /// a pulse so the pulse lands on this context and not on a context switch in progress.
    /// XSCHED_SM120_RESIDENCY_FENCE=0 disables it. Returns the fence time in microseconds (-1: off/failed).
    int64_t ResidencyFence(bool allow_skip = false);
    /// Round 2 P1-b: with XSCHED_SM120_SWITCHED_DRAIN=1, ResidencyFence(true) returns kFenceSkipPulse when the
    /// fence had to wait (this context was switched out): the caller then skips the pulse and only drains.
    static constexpr int64_t kFenceSkipPulse = -2;
    /// H-03' (2026-12): keep THIS context busy across a pulse so it cannot go idle and start a
    /// context switch-out exactly when the pulse arrives. Launches a 1-CTA hold kernel (polls a
    /// host-mapped flag, bounded ~20 ms) on a private stream; EndPulseHold releases it.
    /// XSCHED_SM120_PULSE_HOLD=0 disables it. Returns a token (0: not held).
    uint32_t BeginPulseHold();
    void EndPulseHold(uint32_t token);
    /// K-82: wait until the hold kernel's heartbeat shows this context continuously resident for
    /// streak_us (false on timeout or without a hold kernel).
    bool WaitResidentStreak(int64_t streak_us, int64_t timeout_us);
    void RestoreOriginal();

    int SmCount() const { return sm_count_; }
    int MaxThreadsPerSm() const { return max_threads_per_sm_; }
    CUcontext Context() const { return ctx_; }
    const Sm120Arena &Arena() const { return arena_; }
    CUfunction CondClearFunc() const { return cond_clear_fn_; }
    CUfunction CondClearCtasFunc() const { return cond_clear_ctas_fn_; }   // R2-27

    /// DEF-38 (Phase 3.5): context-wide pulse gate. The BAR0 pulse is GPU-wide: all warps of an SM
    /// trap together and each reads the cmd of its own queue. With several Level-3 queues in one
    /// context, queue B's pulse could arrive exactly while queue A's cmd write landed: part of an A
    /// CTA read 0 and returned to user code (then waited at a user BAR.SYNC), the rest read 5 and
    /// waited at BAR.SYNC.TRAP; the CTA held its SM. A's own pulse would have re-trapped the user-mode
    /// warps, but it could not be issued (DEF-39), and the GPU wedged (4 queues, 5080: 5 of 8 runs).
    /// PreemptStream() and PrepareRestore() of all stream contexts of the engine hold this mutex,
    /// and a pulse waits until no other stream context has a Mode 5 restore in flight.
    /// XSCHED_SM120_CTX_PULSE_GATE=0 disables it (diagnostics).
    std::mutex &PulseMutex() { return pulse_mu_; }
    static bool CtxPulseGate();
    void RegisterStream(Sm120StreamContext *s);
    void UnregisterStream(Sm120StreamContext *s);
    /// With PulseMutex() held: wait (bounded) until no stream context other than `self` has a
    /// Mode 5 restore in flight.
    void WaitOtherRestoresLocked(const Sm120StreamContext *self);
    /// Round 2 P2-a: release the lazy-arena backing of other streams of this context that have not been armed
    /// for XSCHED_SM120_ARENA_IDLE_RELEASE_MS (try_lock only; never blocks).
    void ReleaseIdleArenas(const Sm120StreamContext *self);
    size_t StreamCount() const { return n_streams_.load(std::memory_order_relaxed); }
    /// Diagnostics: log every registered stream context's host stage, control header and CTA
    /// state histogram, read through a private stream with a timeout and without taking locks.
    void DumpStreams(const char *why);
    static void DumpAll(const char *why);
    /// N2: add the device memory held by this engine's stream contexts.
    void AddMemUsage(size_t *ctrl, size_t *arena, size_t *retired, size_t *streams);
    /// R2-25 diagnostics: CTA state entries that are non-zero while their stream is idle (stale).
    void DebugStaleCtaStates(uint64_t *stale, uint64_t *scanned, uint64_t *busy_streams);

private:
    CUstream hold_stream_ = nullptr;
    volatile uint32_t *hold_flag_host_ = nullptr;
    CUdeviceptr hold_flag_dev_ = 0;
    uint32_t hold_token_ = 0;
    std::atomic<bool> hold_active_{false};   // a hold kernel is outstanding (heartbeat valid)
    CUfunction hold_fn_ = nullptr;
    CUstream fence_stream_ = nullptr;
    CUdeviceptr fence_dev_ = 0;
    uint32_t *fence_host_ = nullptr;
    std::mutex fence_mu_;
    void WatchdogLoop(int64_t stall_ms);
    bool EmitStaticHandler();
    bool LoadHelperModule();

    CUcontext ctx_ = nullptr;
    CUdevice  dev_ = 0;
    int sm_count_ = 84;
    int max_threads_per_sm_ = 1536;
    bool ready_ = false;
    bool init_failed_ = false;
    Sm120Arena arena_;
    CUmodule helper_mod_ = nullptr;
    CUfunction cond_clear_fn_ = nullptr;
    CUfunction cond_clear_ctas_fn_ = nullptr;   // R2-27: conditional clear of CTA state entries after a restore
    std::mutex mu_;
    std::mutex pulse_mu_;
    std::mutex streams_mu_;
    std::atomic<size_t> n_streams_{0};   // R2-30: lock-free count of registered streams
    std::vector<Sm120StreamContext *> streams_;
    std::atomic<bool> watchdog_started_{false};
};

/// @brief Per-stream state owning zero-copy u_control and dynamic compact-slot pooled u_arena.
/// D3 (2026-12): suspension batching. Between Begin() and End() on a thread (the scheduler executor's
/// suspension loop, via preempt::SuspendBatch), Level-3 queues defer their preemption (Defer); End()
/// preempts the deferred streams of each engine with one pulse (Sm120StreamContext::PreemptBatch).
/// Only with XSCHED_SM120_BATCH_PREEMPT=1. FlushIfPending(): a queue about to synchronize / restore
/// flushes the batch first; Forget(): a destroyed stream leaves the batch.
namespace batch
{
void Begin();
void End();
bool Defer(Sm120StreamContext *st, Sm120PreemptMode mode);
void FlushIfPending(Sm120StreamContext *st);
void Forget(Sm120StreamContext *st);
} // namespace batch

class Sm120StreamContext
{
public:
    Sm120StreamContext(CUcontext ctx, CUdevice dev, std::shared_ptr<Sm120TrapEngine> engine);
    ~Sm120StreamContext();

    /// @brief Ensure guardian instrumentation, capacity of u_control and pooled u_arena,
    /// and populate c[0][0x170..0x187] DebuggerParams before kernel launch.
    /// @note Callers launching the same CUfunction concurrently across threads must serialize
    /// PrepareLaunch + LaunchWrapper around the function's DebuggerParams.
    bool PrepareLaunch(CUfunction func,
                       uint32_t num_ctas,
                       uint32_t threads_per_cta,
                       uint32_t dyn_smem_bytes,
                       uint64_t kernel_idx,
                       Sm120PreemptMode mode,
                       CUstream stream = nullptr,
                       const void *launch_handle = nullptr);

    /// @brief Monotonic count of PrepareLaunch() calls (snapshot before a stream synchronization).
    uint64_t LaunchSeq() const;

    /// @brief Write {cmd, is_restore_wave} into every gate mirror line (stream-ordered; caller holds mu_
    /// and synchronizes the stream before firing a pulse / relaunching).
    void WriteGateMirrorAsync(uint32_t cmd, uint32_t is_restore_wave, CUstream stream);
    /// @brief Write only the cmd word of every gate mirror line (PreemptStream).
    void WriteGateMirrorCmdAsync(uint32_t cmd, CUstream stream);

    /// @brief Phase 3.3 arena trimming, called after the stream was synchronized. If no launch was
    /// prepared since `seq_before_sync` and no eviction/restore state is pending, frees arenas
    /// retired by growth and, if the current arena stayed > 2x (and > 64 MiB) above the largest
    /// requirement for a window of synchronizations, frees it too (re-allocated on demand).
    /// @return bytes released.
    size_t TrimArenas(uint64_t seq_before_sync);

    /// @brief Zero c[0][0x170..0x187] so an instrumented function bypasses the Guardian cleanly.
    /// No-op (no driver call) if the window is already zero.
    static void ClearDebuggerParams(CUfunction func);

    /// @brief Whether a function launched through `launch_handle` (the CUkernel / CUfunction passed
    /// to cuLaunchKernel) may still hold non-zero Mode 5 debugger params. Lets pass-through
    /// launches skip resolving the CUfunction. Call with the context's LaunchMutex held.
    static bool MaybeParamsSet(const void *launch_handle);
    /// True if any function currently holds a Mode 5 window (cheap, lock-free).
    static bool AnyParamsSet();

    /// @brief Evict running/queued waves on this stream with 1 single BAR0 pulse.
    bool PreemptStream(Sm120PreemptMode mode);
    /// @brief D3 (2026-12): evict several streams of ONE engine with a single pulse: arm all (cmd
    /// written), one fenced pulse, confirm each drain. Falls back to PreemptStream() per stream for a
    /// single item, mixed engines or with the context pulse gate off.
    static bool PreemptBatch(const std::vector<std::pair<Sm120StreamContext *, Sm120PreemptMode>> &items);
    const Sm120TrapEngine *Engine() const { return engine_.get(); }

    /// @brief Configure control header for 0-pulse BPT.TRAP restore / Mode 1 replay.
    /// Returns active_kernel_idx (0 if none was recorded).
    uint64_t PrepareRestore(Sm120PreemptMode mode);

    /// @brief Asynchronously clear the 32-byte mutable run-state header after restored kernel completes.
    bool EnqueuePostRestoreClear(CUstream stream);

    /// @brief Explicitly reset mutable header & CtaEntries (useful in standalone tests).
    void ResetControlSync();

    Sm120StreamTelemetry Telemetry() const;
    bool ReadCtaEntries(std::vector<Sm120CtaEntry> &out, uint32_t count) const;
    /// R2-25 diagnostics: count non-zero CTA state entries if the stream is idle (cmd 0, no restore wave).
    /// Streams that are running, suspended or in a round are skipped (returns true).
    bool DebugStaleCtaStates(uint64_t *stale, uint64_t *scanned);

    /// @brief Diagnostics (XSCHED_SM120_TRACE_LAUNCH): after a Mode 5 evict, log up to
    /// `max_ctas` State-B CTAs of the active kernel with slot id, warp mask and the saved
    /// per-lane TRAP_RETURN_PC expressed as an offset into the ORIGINAL kernel SASS
    /// (pc - ep_inst - kGuardianBytes), for correlation with `nvdisasm -b SM120`.
    /// The trap-frame layout is recomputed from `rec` (the header layout slot may already have
    /// been overwritten by queued kernels' stream-ordered layout DMAs during the drain).
    void DebugDumpEvicted(const Sm120KernelRecord *rec, uint32_t num_ctas, uint32_t threads_per_cta,
                          uint32_t dyn_smem_bytes, uint32_t max_ctas) const;
    CUdeviceptr ControlDevVA() const { return ctrl_dev_; }

    /// DEF-38: whether this context's last Mode 5 restore is complete (all evicted CTAs restored and
    /// no warp inside Cave 1). Cheap when no restore was prepared since the last positive answer.
    /// Takes mu_ with a bounded try-lock; returns false if it cannot be taken in time.
    bool RestoreQuiescent();
    /// N2: add this context's control-block, live-arena and retired-arena bytes.
    void MemUsage(size_t *ctrl, size_t *arena, size_t *retired) const;
    /// DEF-41: the queue was found idle while suspended (nothing of it on the GPU).
    void NoteQuiescent();
    /// Round 2: true once after a suspension fell back to the Level-1 boundary because the device head
    /// kernel stayed unfinished for XSCHED_SM120_STARVATION_LIMIT suspensions and XSCHED_SM120_STARVATION_MS.
    bool TakeStarvationFallback() { return starved_.exchange(false); }
    /// Round 2 P2-a: release the lazy-arena backing of this context's other idle streams (try_lock only).
    /// Called on the resume path (R2-35), not while a suspension is in progress.
    void SweepIdleArenas() { engine_->ReleaseIdleArenas(this); }
    /// Diagnostics (DumpStreams): host-side stage of the trap operation in progress, 0 = none.
    int Stage(int64_t *since_us) const;
    void DiagDump(int idx) const;
    volatile uint32_t *ControlHostPtr() const { return reinterpret_cast<volatile uint32_t *>(ctrl_host_); }

private:
    bool ArmPreemptLocked(Sm120PreemptMode mode);
    bool EnsureArenaBackedLocked();
    void ReleaseArenaBackingLocked();
    size_t ReleaseIdleArenaLocked(int64_t now_us);   // round 2 P2-a
    friend class Sm120TrapEngine;
    void ConfirmPreemptLocked();
    static void WarnPulseFailed();
    bool EnsureControlCapacity(uint32_t num_ctas);
    bool EnsureArenaPool(size_t required_bytes);
    bool ReadHeaderLocked(Sm120ControlHeader *out) const;
    bool WriteHeaderSliceLocked(size_t offset, const void *src, size_t bytes);

    CUcontext ctx_ = nullptr;
    CUdevice  dev_ = 0;
    std::shared_ptr<Sm120TrapEngine> engine_;
    std::shared_ptr<Sm120GuardianRegistry> guardian_reg_;

    // VRAM-resident control header + CtaEntry[] (GPU L2-cached, zero PCIe traffic in Guardian/Trap!)
    CUdeviceptr ctrl_dev_ = 0;
    size_t ctrl_bytes_ = 0;
    uint32_t ctrl_cta_cap_ = 0;
    // Pinned 80B host staging buffer + dedicated high-priority Copy Engine stream for DMA header sync
    Sm120ControlHeader *ctrl_host_ = nullptr;
    CUstream ctrl_op_stream_ = nullptr;

    CUdeviceptr arena_dev_ = 0;
    size_t arena_bytes_ = 0;
    uint64_t launch_seq_ = 0;                 // PrepareLaunch() calls
    size_t window_max_required_ = 0;          // largest arena requirement in the trim window
    uint32_t window_syncs_ = 0;               // synchronizations in the trim window
    std::vector<CUdeviceptr> retired_arenas_;
    size_t retired_bytes_ = 0;               // N2: bytes in retired_arenas_
    bool arena_lazy_ = false;                // N2: VMM-reserved arena, physical backing at arm time
    bool drain_only_round_ = false;          // round 2 P1-a: the armed suspension is drain-only (no pulse)
    std::atomic<int64_t> last_arm_us_{0};    // round 2 P2-a: last armed (non drain-only) suspension
    // Round 2 head-kernel age starvation guard (replaces the queue's last-launched-kernel count, OBS-23).
    uint64_t starve_kernel_ = 0;              // device head kernel (active_kernel_idx) being tracked
    int64_t starve_rounds_ = 0;               // further suspensions that found it still unfinished
    int64_t starve_since_us_ = 0;             // when it was first found preempted
    std::atomic<bool> starved_{false};
    bool StarvedLocked(const Sm120ControlHeader &hdr);
    size_t arena_need_ = 0;                  // N2: largest arena requirement to back
    size_t arena_mapped_ = 0;                // N2: physically backed bytes from arena_dev_
    std::vector<std::pair<CUmemGenericAllocationHandle, size_t>> arena_chunks_;
    std::vector<CUdeviceptr> retired_ctrls_;
    uint8_t *layout_stage_ = nullptr;
    size_t layout_stage_cursor_ = 0;
    // Last arena layout enqueued to the control header (Phase 3.3): the 36 B HtoD copy is skipped
    // when the next launch on the same stream would write identical bytes to the same header.
    // Device code never writes these header fields; header reallocation changes ctrl_dev_.
    uint8_t last_layout_[36] = {};
    CUdeviceptr last_layout_ctrl_ = 0;
    CUstream last_layout_stream_ = nullptr;
    CUdeviceptr saved_arena_dev_ = 0;
    bool is_restore_cmd_active_ = false;
    CUstream last_stream_ = nullptr;
    std::map<uint64_t, CUdeviceptr> kernel_arena_map_;

    uint64_t last_kernel_idx_ = 0;
    mutable std::mutex mu_;
    std::atomic<bool> restore_pending_{false};
    // DEF-39: copy-engine-only control writes. Strided / large memsets and device-to-device copies
    // run as SM kernels and cannot start while every SM is occupied, so a pulse could not be issued
    // (nor a recovery pulse) exactly when CTAs were stuck on the SMs.
    uint32_t *mirror_stage_ = nullptr;        // pinned {cmd, is_restore_wave} x kGateMirrorEntries
    bool control_dirty_ = false;              // a pulse / restore touched the control block since reset
    bool marked_lv3_ = false;                 // DEF-40: registered as a Level-3 peer
    std::atomic<bool> lv3_active_{false};     // DEF-41: trap-managed work possibly in flight
    void SetLv3Active(bool active);
    uint32_t dirty_ctas_ = 0;                 // largest CTA count launched since the last reset
    bool CopyMirrorAsync(uint32_t cmd, uint32_t is_restore_wave, bool both_words, CUstream stream);
    std::atomic<int> stage_{0};
    std::atomic<int64_t> stage_since_us_{0};
    std::atomic<int64_t> stage_since_ns_{0};
    void SetStage(int stage);
    // Phase D (2026-12, rd_followup K-18): small linear host-to-device copies (<= 16 KB) only execute
    // while this context is resident on the GR engine, so with another context busy every control
    // write waited ~1.5 ms for the next time slice. A 2-row 2D copy always runs on a copy engine:
    // row 0 writes the target, row 1 the scratch tail of the control allocation.
    CUdeviceptr ctrl_scratch_dev_ = 0;        // kCtrlScratchBytes at the end of the control allocation
    uint8_t *wstage_ = nullptr;               // pinned ring of small write payloads (2 rows each)
    uint32_t wstage_cursor_ = 0;
    bool CtrlWriteAsync(CUdeviceptr dst, const void *src, size_t bytes);
};

} // namespace xsched::cuda::sm120
