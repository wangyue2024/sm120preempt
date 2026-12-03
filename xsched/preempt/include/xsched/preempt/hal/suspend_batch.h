#pragma once

namespace xsched::preempt
{

/// @brief D3 (SM120, 2026-12): lets a HAL coalesce the interrupts of several queues suspended by one
/// scheduler operation. The scheduler executor calls Begin() before suspending more than one queue and
/// End() after the last one, on the same thread; a HAL that registered hooks may defer the interrupts
/// issued in between and carry them out together in End() (CUDA SM120 Level 3: one trap pulse for
/// all queues of a context). Without registered hooks both are no-ops.
class SuspendBatch
{
public:
    using Hook = void (*)();
    /// @brief Register a HAL's begin / end hooks (called once, e.g. from a static initializer).
    static void Register(Hook begin, Hook end);
    static void Begin();
    static void End();
};

} // namespace xsched::preempt
