#pragma once

// Compute preemption mode of a CUDA context (2026-12 follow-up, phase B; rd_followup_20261202/).
//
// The GPU switches a compute context out at instruction level (CILP, the CUDA default on sm_120:
// the context's warps enter the trap handler and the driver's handler code saves them) or at CTA
// boundaries (CTA: no trap; the switch waits for running CTAs to finish). Mode 5 also runs in the
// trap handler, so a CILP switch that arrives while a context is inside a Level-3 trap window can
// split a CTA between the two paths (DEF-27 working hypothesis). Running the Level-3 (LP) context
// in CTA mode takes the hardware switch out of the trap handler.
//
// The RM handles come from cuxtra's per-context module (CUDA export table), so no ioctl hook or
// LD_PRELOAD is needed. Only the calling process's own context is touched.

#include <cstdint>

#include "xsched/cuda/hal/common/cuda.h"

namespace xsched::cuda::sm120
{

enum class Sm120ComputePreemptMode : int
{
    kWfi = 0,
    kCta = 1,
    kCilp = 2,
};

struct Sm120CtxRmHandles
{
    int      ctl_fd = -1;
    uint32_t hClient = 0;
    uint32_t hSubdevice = 0;
    uint32_t hTsg = 0;
    uint32_t hChannel = 0;
};

bool GetCtxRmHandles(CUcontext ctx, Sm120CtxRmHandles *out);

/// @return 0 = WFI, 1 = CTA, 2 = CILP, -1 on failure.
int GetComputePreemptMode(CUcontext ctx);

/// @return RM status (0 = OK); 0xffffffff when handles are unavailable.
uint32_t SetComputePreemptMode(CUcontext ctx, int mode);

/// XSCHED_SM120_LV3_CTXSW_MODE=cta|wfi|cilp: set the context's compute preemption mode once per
/// context (called when a Level-3 SM120 queue is created). Unset or empty: no change (default).
void ApplyLv3CtxswModeOnce(CUcontext ctx);

} // namespace xsched::cuda::sm120
