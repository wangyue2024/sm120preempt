#include "xsched/cuda/hal/level3/sm120_ctxsw_mode.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <sys/syscall.h>
#include <unistd.h>

#include "xsched/utils/log.h"

// cuxtra (static, 3rdparty) keeps one module per context holding the RM handles it obtained from
// CUDA's export table. Layout from the disassembly of CudaKernelModule::CudaKernelModule(CUctx_st*):
// {CUcontext; int ctl_fd; int uvm_fd; u32 hClient; u32 hSubdevice; u32 hTsg; u32 hChannel}.
// Verified on 580.95.05 and 595.99.02 against the handles libcuda allocates (rm_ctx_probe kmod).
namespace cuxtra::cuda
{
class CudaKernelModule
{
public:
    static CudaKernelModule *GetKMod(CUctx_st *ctx);
};
} // namespace cuxtra::cuda

namespace xsched::cuda::sm120
{

namespace
{

struct KModView
{
    void    *ctx;
    int      ctl_fd;
    int      uvm_fd;
    uint32_t hClient;
    uint32_t hSubdevice;
    uint32_t hTsg;
    uint32_t hChannel;
};

struct NvOs54
{
    uint32_t hClient, hObject, cmd, flags;
    uint64_t params;
    uint32_t paramsSize, status;
};
static_assert(sizeof(NvOs54) == 32, "NVOS54_PARAMETERS");

constexpr unsigned long kNvEscRmControl = 0xc020462aUL;
constexpr uint32_t kCmdGetCtxswModes = 0x20801235u;        // NV2080_CTRL_CMD_GR_GET_CTXSW_MODES
constexpr uint32_t kCmdSetCtxswPreemptMode = 0x20801210u;  // NV2080_CTRL_CMD_GR_SET_CTXSW_PREEMPTION_MODE

struct GetCtxswModesParams
{
    uint32_t hChannel, zcullMode, pmMode, smpcMode, cilpPreemptMode, gfxpPreemptMode;
};

struct SetPreemptModeParams
{
    uint32_t flags, hChannel, gfxpPreemptMode, cilpPreemptMode;
    uint32_t routeFlags, pad;
    uint64_t route;
};
static_assert(sizeof(SetPreemptModeParams) == 32, "NV2080_CTRL_GR_SET_CTXSW_PREEMPTION_MODE_PARAMS");

uint32_t RmControl(const Sm120CtxRmHandles &h, uint32_t obj, uint32_t cmd, void *p, uint32_t sz)
{
    NvOs54 c{};
    c.hClient = h.hClient;
    c.hObject = obj;
    c.cmd = cmd;
    c.params = reinterpret_cast<uint64_t>(p);
    c.paramsSize = sz;
    c.status = 0xffffffffu;
    // Raw syscall: bypass every ioctl interposer (including sm120_rm_handles.cpp's).
    if (syscall(SYS_ioctl, h.ctl_fd, kNvEscRmControl, &c) < 0) return 0xfffffffeu;
    return c.status;
}

const char *ModeName(int m)
{
    switch (m) {
    case 0: return "WFI";
    case 1: return "CTA";
    case 2: return "CILP";
    default: return "?";
    }
}

} // namespace

bool GetCtxRmHandles(CUcontext ctx, Sm120CtxRmHandles *out)
{
    if (ctx == nullptr || out == nullptr) return false;
    auto *k = reinterpret_cast<KModView *>(cuxtra::cuda::CudaKernelModule::GetKMod(ctx));
    if (k == nullptr || k->ctx != static_cast<void *>(ctx) || k->ctl_fd < 0 || k->hClient == 0 ||
        k->hSubdevice == 0 || k->hTsg == 0 || k->hChannel == 0) {
        return false;
    }
    out->ctl_fd = k->ctl_fd;
    out->hClient = k->hClient;
    out->hSubdevice = k->hSubdevice;
    out->hTsg = k->hTsg;
    out->hChannel = k->hChannel;
    return true;
}

int GetComputePreemptMode(CUcontext ctx)
{
    Sm120CtxRmHandles h;
    if (!GetCtxRmHandles(ctx, &h)) return -1;
    GetCtxswModesParams m{};
    m.hChannel = h.hChannel;  // this control takes a channel handle (a TSG handle returns 0x21)
    if (RmControl(h, h.hSubdevice, kCmdGetCtxswModes, &m, sizeof(m)) != 0) return -1;
    return static_cast<int>(m.cilpPreemptMode);
}

uint32_t SetComputePreemptMode(CUcontext ctx, int mode)
{
    Sm120CtxRmHandles h;
    if (!GetCtxRmHandles(ctx, &h)) return 0xffffffffu;
    SetPreemptModeParams s{};
    s.flags = 0x1u;  // NV2080_CTRL_GR_SET_CTXSW_PREEMPTION_MODE_FLAGS_CILP_SET (compute mode valid)
    s.hChannel = h.hTsg;
    s.cilpPreemptMode = static_cast<uint32_t>(mode);
    return RmControl(h, h.hSubdevice, kCmdSetCtxswPreemptMode, &s, sizeof(s));
}

void ApplyLv3CtxswModeOnce(CUcontext ctx)
{
    static const int want = [] {
        const char *v = getenv("XSCHED_SM120_LV3_CTXSW_MODE");
        if (v == nullptr || v[0] == '\0') return -1;
        if (strcasecmp(v, "cta") == 0) return 1;
        if (strcasecmp(v, "wfi") == 0) return 0;
        if (strcasecmp(v, "cilp") == 0) return 2;
        XWARN("sm120_ctxsw_mode: ignoring XSCHED_SM120_LV3_CTXSW_MODE=%s (expected cta|wfi|cilp)", v);
        return -1;
    }();
    if (want < 0 || ctx == nullptr) return;

    static std::mutex mu;
    static std::set<CUcontext> done;
    std::lock_guard<std::mutex> lock(mu);
    if (!done.insert(ctx).second) return;

    const int before = GetComputePreemptMode(ctx);
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t st = SetComputePreemptMode(ctx, want);
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
    const int after = GetComputePreemptMode(ctx);
    if (st == 0 && after == want) {
        XINFO("sm120_ctxsw_mode: context %p compute preemption %s -> %s (%lld us)", static_cast<void *>(ctx),
              ModeName(before), ModeName(after), static_cast<long long>(us));
    } else {
        XWARN("sm120_ctxsw_mode: context %p: set compute preemption %s failed (status 0x%x, now %s)",
              static_cast<void *>(ctx), ModeName(want), st, ModeName(after));
    }
}

} // namespace xsched::cuda::sm120

extern "C" __attribute__((visibility("default"))) int XSm120GetComputePreemptMode(CUcontext ctx)
{
    return xsched::cuda::sm120::GetComputePreemptMode(ctx);
}

extern "C" __attribute__((visibility("default"))) unsigned XSm120SetComputePreemptMode(CUcontext ctx, int mode)
{
    return xsched::cuda::sm120::SetComputePreemptMode(ctx, mode);
}
