// rm_ctx_probe: query / adjust RM state of THIS process's own CUDA context.
//
// Phase A/B/C instrument of the 2026-12 follow-up work (rd_followup_20261202/).
// It hooks ioctl() to learn the RM handles libcuda allocates for its context
// (client, subdevice, TSG, GR channel, compute object), then issues RM controls on
// those handles only. It never touches another process's objects.
//
//   rm_ctx_probe handles              print captured handles
//   rm_ctx_probe modes                NV2080_CTRL_CMD_GR_GET_CTXSW_MODES on own channel / TSG
//   rm_ctx_probe setmode <0|1|2>      SET_CTXSW_PREEMPTION_MODE (WFI/CTA/CILP) on own TSG, read back
//   rm_ctx_probe token                NVC36F GET_WORK_SUBMIT_TOKEN of own GR channel
//   rm_ctx_probe resident <n> <busy_ms>
//                                     GET_CURRENT_RESIDENT_CHANNEL latency + chID histogram,
//                                     while an own spin kernel runs and while idle
//
// Build: nvcc -O2 -std=c++17 -arch=sm_120 -Xlinker -export-dynamic rm_ctx_probe.cu -lcuda -ldl
// (-export-dynamic makes libcuda's ioctl() calls resolve to the hook below.)

#include <cuda.h>
#include <dlfcn.h>
#include <sys/ioctl.h>

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#ifdef WITH_CUXTRA
// cuxtra (3rdparty, static library) keeps per-context RM handles obtained through CUDA's internal
// export table. Layout read from the disassembly of CudaKernelModule::CudaKernelModule(CUctx_st*).
namespace cuxtra { namespace cuda {
class CudaKernelModule { public: static CudaKernelModule *GetKMod(CUctx_st *ctx); };
} }
struct KModView { void *ctx; int ctl_fd; int uvm_fd; uint32_t hClient, h14, hTsg, hChannel; };
#endif

namespace {

struct NVOS21 {  // NV_ESC_RM_ALLOC
    uint32_t hRoot, hParent, hObject, hClass;
    uint64_t pAllocParms, pRightsRequested;
    uint32_t paramsSize, flags;
    int32_t status;
};
static_assert(sizeof(NVOS21) == 48, "NVOS21");

struct NVOS54 {  // NV_ESC_RM_CONTROL
    uint32_t hClient, hObject, cmd, flags;
    uint64_t params;
    uint32_t paramsSize, status;
};
static_assert(sizeof(NVOS54) == 32, "NVOS54");

constexpr unsigned long kEscRmAlloc = 0xc030462bUL;
constexpr unsigned long kEscRmControl = 0xc020462aUL;

struct AllocRec {
    int fd;
    uint32_t hRoot, hParent, hObject, hClass;
};

std::mutex g_mu;
std::vector<AllocRec> g_allocs;
using IoctlFn = int (*)(int, unsigned long, ...);
IoctlFn g_real = nullptr;

IoctlFn Real()
{
    if (!g_real) g_real = reinterpret_cast<IoctlFn>(dlsym(RTLD_NEXT, "ioctl"));
    return g_real;
}

}  // namespace

extern "C" int ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    int r = Real()(fd, req, arg);
    if (r == 0 && arg && req == kEscRmAlloc) {
        NVOS21 a;
        memcpy(&a, arg, sizeof(a));
        if (a.status == 0 && a.hObject != 0) {
            std::lock_guard<std::mutex> lk(g_mu);
            g_allocs.push_back({fd, a.hRoot, a.hParent, a.hObject, a.hClass});
        }
    }
    return r;
}

namespace {

struct Handles {
    int fd = -1;
    uint32_t client = 0, subdev = 0, tsg = 0, channel = 0, compute = 0;
};

const AllocRec *FindObj(uint32_t h)
{
    for (const auto &a : g_allocs)
        if (a.hObject == h) return &a;
    return nullptr;
}

// The GR channel is the parent of the compute object (class 0xcXc0); the TSG is the channel's parent.
bool Resolve(Handles *h)
{
    std::lock_guard<std::mutex> lk(g_mu);
    const AllocRec *comp = nullptr;
    for (const auto &a : g_allocs)
        if ((a.hClass & 0xff) == 0xc0 && a.hClass >= 0xc000) comp = &a;  // last compute object
    if (!comp) return false;
    h->fd = comp->fd;
    h->client = comp->hRoot;
    h->compute = comp->hObject;
    h->channel = comp->hParent;
    if (const AllocRec *ch = FindObj(h->channel)) h->tsg = ch->hParent;
    for (const auto &a : g_allocs)
        if (a.hClass == 0x2080 && a.hRoot == h->client) { h->subdev = a.hObject; break; }
    return h->subdev != 0;
}

uint32_t RmControl(const Handles &h, uint32_t obj, uint32_t cmd, void *p, uint32_t sz)
{
    NVOS54 c{};
    c.hClient = h.client;
    c.hObject = obj;
    c.cmd = cmd;
    c.params = reinterpret_cast<uint64_t>(p);
    c.paramsSize = sz;
    c.status = 0xffffffffu;
    if (Real()(h.fd, kEscRmControl, &c) < 0) return 0xfffffffeu;
    return c.status;
}

struct GetCtxswModes {  // NV2080_CTRL_GR_GET_CTXSW_MODES_PARAMS
    uint32_t hChannel, zcullMode, pmMode, smpcMode, cilpPreemptMode, gfxpPreemptMode;
};
struct SetPreemptMode {  // NV2080_CTRL_GR_SET_CTXSW_PREEMPTION_MODE_PARAMS
    uint32_t flags, hChannel, gfxpPreemptMode, cilpPreemptMode;
    uint32_t routeFlags, pad;
    uint64_t route;
};
static_assert(sizeof(SetPreemptMode) == 32, "SET_CTXSW_PREEMPTION_MODE");
struct ResidentChannel {  // NV2080_CTRL_GR_GET_CURRENT_RESIDENT_CHANNEL_PARAMS
    uint32_t chID, pad;
    uint32_t routeFlags, pad2;
    uint64_t route;
};
static_assert(sizeof(ResidentChannel) == 24, "GET_CURRENT_RESIDENT_CHANNEL");

const char *ModeName(uint32_t m)
{
    switch (m) {
    case 0: return "WFI";
    case 1: return "CTA";
    case 2: return "CILP";
    default: return "?";
    }
}

#define CK(x)                                                                    \
    do {                                                                         \
        CUresult e_ = (x);                                                       \
        if (e_ != CUDA_SUCCESS) {                                                \
            const char *s_ = nullptr;                                            \
            cuGetErrorString(e_, &s_);                                           \
            fprintf(stderr, "%s failed: %d %s\n", #x, (int)e_, s_ ? s_ : "?");   \
            exit(2);                                                             \
        }                                                                        \
    } while (0)

__global__ void SpinKernel(uint64_t ns, unsigned long long *sink)
{
    uint64_t t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    } while (t1 - t0 < ns);
    if (threadIdx.x == 0 && blockIdx.x == 0) *sink = t1 - t0;
}

// Progress kernel for the suspend probe: thread 0 of every CTA bumps a host-visible counter about
// every microsecond until <ns> of GPU time has passed.
__global__ void CountKernel(unsigned long long *ctr, uint64_t ns)
{
    uint64_t t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        if (threadIdx.x == 0) atomicAdd(ctr, 1ull);
        __nanosleep(1000);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    } while (t1 - t0 < ns);
}

struct SmDbgStatus {  // NV83DE_CTRL_DEBUG_GET_SINGLE_SM_DEBUGGER_STATUS_PARAMS
    uint32_t smID;
    uint8_t bInTrapMode, bCrsFlushDone, bRunTriggerInProgress, bComputeContext, bLockedDown;
    uint8_t pad[3];
};

void ModesOn(const Handles &h, uint32_t obj, const char *what)
{
    GetCtxswModes m{};
    m.hChannel = obj;
    uint32_t st = RmControl(h, h.subdev, 0x20801235u, &m, sizeof(m));
    printf("GET_CTXSW_MODES(%s=0x%08x): status=0x%x cilpPreemptMode=%u(%s) gfxpPreemptMode=%u "
           "zcull=%u pm=%u smpc=%u\n",
           what, obj, st, m.cilpPreemptMode, ModeName(m.cilpPreemptMode), m.gfxpPreemptMode,
           m.zcullMode, m.pmMode, m.smpcMode);
}

double Pct(std::vector<double> v, double p)
{
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    size_t i = std::min(v.size() - 1, static_cast<size_t>(p * (v.size() - 1) + 0.5));
    return v[i];
}

void ResidentLoop(const Handles &h, int n, const char *phase)
{
    std::map<uint32_t, int> hist;
    std::vector<double> us;
    int fails = 0;
    for (int i = 0; i < n; ++i) {
        ResidentChannel r{};
        auto t0 = std::chrono::steady_clock::now();
        uint32_t st = RmControl(h, h.subdev, 0x2080121cu, &r, sizeof(r));
        auto t1 = std::chrono::steady_clock::now();
        us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        if (st != 0) { ++fails; continue; }
        hist[r.chID]++;
    }
    printf("[%s] GET_CURRENT_RESIDENT_CHANNEL n=%d fails=%d latency_us p50=%.1f p90=%.1f p99=%.1f max=%.1f\n",
           phase, n, fails, Pct(us, .5), Pct(us, .9), Pct(us, .99), Pct(us, 1.0));
    for (auto &kv : hist) printf("[%s]   chID=0x%x (%u) count=%d\n", phase, kv.first, kv.first, kv.second);
}

}  // namespace

int main(int argc, char **argv)
{
    std::string cmd = argc > 1 ? argv[1] : "handles";
    CK(cuInit(0));
    CUdevice dev;
    CK(cuDeviceGet(&dev, 0));
    CUcontext ctx;
    CK(cuDevicePrimaryCtxRetain(&ctx, dev));
    CK(cuCtxSetCurrent(ctx));
    // Force full context creation (GR channel + compute object) with a tiny launch.
    unsigned long long *sink = nullptr;
    CK(cuMemAlloc(reinterpret_cast<CUdeviceptr *>(&sink), 8));
    SpinKernel<<<1, 32>>>(1000, sink);
    CK(cuCtxSynchronize());

    Handles h;
    if (!Resolve(&h)) {
        fprintf(stderr, "could not resolve RM handles (is the binary linked with -export-dynamic?)\n");
        std::lock_guard<std::mutex> lk(g_mu);
        for (auto &a : g_allocs)
            fprintf(stderr, "  alloc class=0x%04x obj=0x%08x parent=0x%08x root=0x%08x\n", a.hClass,
                    a.hObject, a.hParent, a.hRoot);
        return 3;
    }
    printf("handles: fd=%d client=0x%08x subdev=0x%08x tsg=0x%08x gr_channel=0x%08x compute=0x%08x\n", h.fd,
           h.client, h.subdev, h.tsg, h.channel, h.compute);
    if (const AllocRec *c = FindObj(h.compute)) printf("compute class=0x%04x\n", c->hClass);
    if (const AllocRec *c = FindObj(h.channel)) printf("channel class=0x%04x\n", c->hClass);

    if (cmd == "kmod") {
#ifdef WITH_CUXTRA
        auto *k = reinterpret_cast<KModView *>(cuxtra::cuda::CudaKernelModule::GetKMod(ctx));
        printf("cuxtra kmod: ctx_ok=%d ctl_fd=%d hClient=0x%08x h14=0x%08x hTsg=0x%08x hChannel=0x%08x\n",
               k->ctx == ctx, k->ctl_fd, k->hClient, k->h14, k->hTsg, k->hChannel);
        printf("hook      : ctl_fd=%d hClient=0x%08x subdev=0x%08x hTsg=0x%08x gr_channel=0x%08x\n", h.fd,
               h.client, h.subdev, h.tsg, h.channel);
        GetCtxswModes m{};
        m.hChannel = k->hChannel;
        Handles kh{k->ctl_fd, k->hClient, k->h14, k->hTsg, k->hChannel, 0};
        uint32_t st = RmControl(kh, k->h14, 0x20801235u, &m, sizeof(m));
        printf("GET_CTXSW_MODES via kmod handles: status=0x%x cilpPreemptMode=%u(%s)\n", st, m.cilpPreemptMode,
               ModeName(m.cilpPreemptMode));
#else
        printf("built without WITH_CUXTRA\n");
#endif
    } else if (cmd == "handles") {
        std::lock_guard<std::mutex> lk(g_mu);
        std::map<uint32_t, int> cls;
        for (auto &a : g_allocs) cls[a.hClass]++;
        for (auto &kv : cls) printf("  class 0x%04x x%d\n", kv.first, kv.second);
    } else if (cmd == "modes") {
        ModesOn(h, h.channel, "channel");
        ModesOn(h, h.tsg, "tsg");
    } else if (cmd == "setmode" && argc > 2) {
        uint32_t mode = static_cast<uint32_t>(atoi(argv[2]));
        ModesOn(h, h.channel, "before/channel");
        for (uint32_t obj : {h.tsg, h.channel}) {
            SetPreemptMode s{};
            s.flags = 0x1u;  // NV2080_CTRL_GR_SET_CTXSW_PREEMPTION_MODE_FLAGS_CILP_SET
            s.hChannel = obj;
            s.cilpPreemptMode = mode;
            uint32_t st = RmControl(h, h.subdev, 0x20801210u, &s, sizeof(s));
            printf("SET_CTXSW_PREEMPTION_MODE(obj=0x%08x, compute=%u/%s): status=0x%x\n", obj, mode,
                   ModeName(mode), st);
            if (st == 0) break;
        }
        ModesOn(h, h.channel, "after/channel");
        // Make sure the context still works after the change.
        SpinKernel<<<64, 128>>>(200000, sink);
        CK(cuCtxSynchronize());
        printf("post-change kernel OK\n");
    } else if (cmd == "token") {
        uint32_t tok = 0;
        uint32_t st = RmControl(h, h.channel, 0xc36f0108u, &tok, sizeof(tok));
        printf("GET_WORK_SUBMIT_TOKEN: status=0x%x token=0x%08x (low 12 bits 0x%x)\n", st, tok, tok & 0xfff);
    } else if (cmd == "suspend") {
        // suspend <run_ms> <hold_ms>: RM-mediated per-context suspend (NV83DE SUSPEND_CONTEXT) of THIS
        // context while its own progress kernel runs; observe the counter, then RESUME_CONTEXT.
        int run_ms = argc > 2 ? atoi(argv[2]) : 600;
        int hold_ms = argc > 3 ? atoi(argv[3]) : 50;
        std::vector<uint32_t> dbg;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            for (auto &a : g_allocs)
                if (a.hClass == 0x83de && a.hRoot == h.client) dbg.push_back(a.hObject);
        }
        printf("own debugger session objects: %zu%s\n", dbg.size(), dbg.empty() ? " (none: abort)" : "");
        if (dbg.empty()) return 4;
        const uint32_t hd = dbg.back();
        volatile unsigned long long *ctr_h = nullptr;
        CK(cuMemHostAlloc((void **)&ctr_h, 8, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE));
        *ctr_h = 0;
        CUdeviceptr ctr_d;
        CK(cuMemHostGetDevicePointer(&ctr_d, (void *)ctr_h, 0));
        int sms = 0;
        cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        CountKernel<<<sms, 128>>>(reinterpret_cast<unsigned long long *>(ctr_d),
                                  static_cast<uint64_t>(run_ms) * 1000000ull);
        auto sample = [&](const char *tag, int ms) {
            unsigned long long a = *ctr_h;
            auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(ms)) {}
            unsigned long long b = *ctr_h;
            printf("  [%s] counter %llu -> %llu (+%llu in %d ms)\n", tag, a, b, b - a, ms);
        };
        auto smstat = [&](const char *tag) {
            for (uint32_t sm : {0u, 1u}) {
                SmDbgStatus st{};
                st.smID = sm;
                uint32_t r = RmControl(h, hd, 0x83de0325u, &st, sizeof(st));
                printf("  [%s] SM%u status=0x%x inTrap=%u lockedDown=%u\n", tag, sm, r, st.bInTrapMode,
                       st.bLockedDown);
            }
        };
        sample("before", 20);
        smstat("before");
        uint32_t susp[2] = {1u, 0u};  // {waitForEvent, hResidentChannel}
        auto s0 = std::chrono::steady_clock::now();
        uint32_t st = RmControl(h, hd, 0x83de0317u, susp, sizeof(susp));
        auto s1 = std::chrono::steady_clock::now();
        printf("SUSPEND_CONTEXT(dbg=0x%08x): status=0x%x took %.1f us waitForEvent=%u hResidentChannel=0x%08x\n", hd,
               st, std::chrono::duration<double, std::micro>(s1 - s0).count(), susp[0], susp[1]);
        if (st != 0) {
            uint32_t e = RmControl(h, hd, 0x83de0301u, nullptr, 0);  // SM_DEBUG_MODE_ENABLE
            printf("SM_DEBUG_MODE_ENABLE: status=0x%x\n", e);
            susp[0] = 1u; susp[1] = 0u;
            s0 = std::chrono::steady_clock::now();
            st = RmControl(h, hd, 0x83de0317u, susp, sizeof(susp));
            s1 = std::chrono::steady_clock::now();
            printf("SUSPEND_CONTEXT retry: status=0x%x took %.1f us waitForEvent=%u hResidentChannel=0x%08x\n", st,
                   std::chrono::duration<double, std::micro>(s1 - s0).count(), susp[0], susp[1]);
        }
        sample("suspended", hold_ms);
        smstat("suspended");
        s0 = std::chrono::steady_clock::now();
        uint32_t rs = RmControl(h, hd, 0x83de0318u, nullptr, 0);
        s1 = std::chrono::steady_clock::now();
        printf("RESUME_CONTEXT: status=0x%x took %.1f us\n", rs, std::chrono::duration<double, std::micro>(s1 - s0).count());
        sample("resumed", 20);
        smstat("resumed");
        CUresult e = cuCtxSynchronize();
        printf("kernel completion after resume: %d, final counter %llu\n", (int)e, *ctr_h);
    } else if (cmd == "ctrlwrite") {
        // ctrlwrite <n>: latency of small control writes (+ stream sync) by method. Run once alone and
        // once while another process keeps the GPU busy, to see which path waits for this context's
        // GR time slice (phase D, control path of PreemptStream / PrepareRestore).
        int n = argc > 2 ? atoi(argv[2]) : 200;
        int lo = 0, hi = 0;
        cuCtxGetStreamPriorityRange(&lo, &hi);
        CUstream cs;
        CK(cuStreamCreateWithPriority(&cs, CU_STREAM_NON_BLOCKING, hi));
        const size_t big = 1u << 20;
        void *hbuf = nullptr;
        CK(cuMemHostAlloc(&hbuf, big, 0));
        memset(hbuf, 0, big);
        CUdeviceptr dbuf;
        CK(cuMemAlloc(&dbuf, big));
        int memops = 0;
        cuDeviceGetAttribute(&memops, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, dev);
        auto bench = [&](const char *name, auto fn) {
            std::vector<double> us;
            for (int i = 0; i < n; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                CUresult e = fn(i);
                CUresult e2 = cuStreamSynchronize(cs);
                auto t1 = std::chrono::steady_clock::now();
                if (e != CUDA_SUCCESS || e2 != CUDA_SUCCESS) { printf("  %-22s error %d/%d\n", name, e, e2); return; }
                us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                auto t2 = std::chrono::steady_clock::now();   // spread samples over time slices
                while (std::chrono::steady_clock::now() - t2 < std::chrono::microseconds(300 + (i * 37) % 900)) {}
            }
            printf("  %-22s p50=%8.1f p90=%8.1f max=%8.1f us\n", name, Pct(us, .5), Pct(us, .9), Pct(us, 1.0));
        };
        printf("ctrlwrite n=%d (stream mem ops supported=%d)\n", n, memops);
        bench("HtoDAsync 4B", [&](int i) { ((uint32_t *)hbuf)[0] = i; return cuMemcpyHtoDAsync(dbuf, hbuf, 4, cs); });
        bench("HtoDAsync 64KB", [&](int) { return cuMemcpyHtoDAsync(dbuf, hbuf, 65536, cs); });
        bench("HtoDAsync 1MB", [&](int) { return cuMemcpyHtoDAsync(dbuf, hbuf, big, cs); });
        if (memops) bench("StreamWriteValue32", [&](int i) { return cuStreamWriteValue32(cs, dbuf, i, 0); });
        bench("HtoD sync 4B", [&](int i) { ((uint32_t *)hbuf)[0] = i; return cuMemcpyHtoD(dbuf, hbuf, 4); });
        if (argc > 3 && std::string(argv[3]) == "sweep") {
            for (size_t sz : {64ul, 256ul, 1024ul, 2048ul, 4096ul, 8192ul, 16384ul, 32768ul, 65536ul}) {
                char nm[64];
                snprintf(nm, sizeof nm, "HtoDAsync %zuB", sz);
                bench(nm, [&, sz](int) { return cuMemcpyHtoDAsync(dbuf, hbuf, sz, cs); });
            }
            for (size_t pitch : {128ul, 4096ul, 262144ul, 1048576ul + 4096ul, 16777216ul, 67108864ul}) {
                if (pitch + 8 > big && pitch > 262144ul) {   // need a larger destination buffer
                    static CUdeviceptr far = 0;
                    if (!far) CK(cuMemAlloc(&far, 67108864ul + 4096ul));
                    char nm[64];
                    snprintf(nm, sizeof nm, "HtoD2D w4 x2 p%zu", pitch);
                    bench(nm, [&, pitch](int) {
                        CUDA_MEMCPY2D c{};
                        c.srcMemoryType = CU_MEMORYTYPE_HOST; c.srcHost = hbuf; c.srcPitch = 4;
                        c.dstMemoryType = CU_MEMORYTYPE_DEVICE; c.dstDevice = far; c.dstPitch = pitch;
                        c.WidthInBytes = 4; c.Height = 2;
                        return cuMemcpy2DAsync(&c, cs);
                    });
                    continue;
                }
                char nm[64];
                snprintf(nm, sizeof nm, "HtoD2D w4 x2 p%zu", pitch);
                bench(nm, [&, pitch](int) {
                    CUDA_MEMCPY2D c{};
                    c.srcMemoryType = CU_MEMORYTYPE_HOST; c.srcHost = hbuf; c.srcPitch = 4;
                    c.dstMemoryType = CU_MEMORYTYPE_DEVICE; c.dstDevice = dbuf; c.dstPitch = pitch;
                    c.WidthInBytes = 4; c.Height = 2;
                    return cuMemcpy2DAsync(&c, cs);
                });
            }
            for (size_t w : {4ul, 24ul}) {   // single-line 2D copy (exactly w bytes written)
                char nm[64];
                snprintf(nm, sizeof nm, "HtoD2D w%zu x1", w);
                bench(nm, [&, w](int) {
                    CUDA_MEMCPY2D c{};
                    c.srcMemoryType = CU_MEMORYTYPE_HOST; c.srcHost = hbuf; c.srcPitch = 128;
                    c.dstMemoryType = CU_MEMORYTYPE_DEVICE; c.dstDevice = dbuf; c.dstPitch = 128;
                    c.WidthInBytes = w; c.Height = 1;
                    return cuMemcpy2DAsync(&c, cs);
                });
            }
            for (size_t w : {4ul, 8ul}) {   // gate-mirror style 2D copy: 256 lines, pitch 128 B
                char nm[64];
                snprintf(nm, sizeof nm, "HtoD2D w%zu x256", w);
                bench(nm, [&, w](int) {
                    CUDA_MEMCPY2D c{};
                    c.srcMemoryType = CU_MEMORYTYPE_HOST; c.srcHost = hbuf; c.srcPitch = 128;
                    c.dstMemoryType = CU_MEMORYTYPE_DEVICE; c.dstDevice = dbuf; c.dstPitch = 128;
                    c.WidthInBytes = w; c.Height = 256;
                    return cuMemcpy2DAsync(&c, cs);
                });
            }
            bench("DtoHAsync 80B", [&](int) { return cuMemcpyDtoHAsync(hbuf, dbuf, 80, cs); });
            bench("DtoHAsync 64KB", [&](int) { return cuMemcpyDtoHAsync(hbuf, dbuf, 65536, cs); });
        }
    } else if (cmd == "spin") {
        // spin <ms> <mode|-1>: optionally set own compute preemption mode, then fill all SMs with
        // CTAs that each spin <ms> milliseconds (used with nsys --gpuctxsw to see how switches happen).
        int ms = argc > 2 ? atoi(argv[2]) : 400;
        int mode = argc > 3 ? atoi(argv[3]) : -1;
        if (mode >= 0) {
            SetPreemptMode s{};
            s.flags = 0x1u;
            s.hChannel = h.tsg;
            s.cilpPreemptMode = static_cast<uint32_t>(mode);
            auto s0 = std::chrono::steady_clock::now();
            uint32_t st = RmControl(h, h.subdev, 0x20801210u, &s, sizeof(s));
            auto s1 = std::chrono::steady_clock::now();
            printf("SET_CTXSW_PREEMPTION_MODE(tsg, %s): status=0x%x took %.1f us (mono %.3f..%.3f ms)\n",
                   ModeName(mode), st, std::chrono::duration<double, std::micro>(s1 - s0).count(),
                   std::chrono::duration<double, std::milli>(s0.time_since_epoch()).count(),
                   std::chrono::duration<double, std::milli>(s1.time_since_epoch()).count());
        }
        ModesOn(h, h.channel, "spin/channel");
        int sms = 0;
        cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        auto t0 = std::chrono::steady_clock::now();
        SpinKernel<<<sms * 2, 256>>>(static_cast<uint64_t>(ms) * 1000000ull, sink);
        CK(cuCtxSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        printf("spin %d ms x %d CTAs: wall %.1f ms (mono %.3f..%.3f ms)\n", ms, sms * 2,
               std::chrono::duration<double, std::milli>(t1 - t0).count(),
               std::chrono::duration<double, std::milli>(t0.time_since_epoch()).count(),
               std::chrono::duration<double, std::milli>(t1.time_since_epoch()).count());
    } else if (cmd == "resident") {
        int n = argc > 2 ? atoi(argv[2]) : 200;
        int busy_ms = argc > 3 ? atoi(argv[3]) : 200;
        uint32_t tok = 0;
        uint32_t st = RmControl(h, h.channel, 0xc36f0108u, &tok, sizeof(tok));
        printf("own work submit token: status=0x%x token=0x%08x\n", st, tok);
        std::vector<uint32_t> tsgs;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            for (auto &a : g_allocs)
                if (a.hClass == 0xa06c && a.hRoot == h.client) tsgs.push_back(a.hObject);
        }
        for (uint32_t t : tsgs) {
            uint32_t id = 0xffffffffu;
            uint32_t s = RmControl(h, t, 0xa06c0106u, &id, sizeof(id));  // NVA06C_CTRL_CMD_GET_INFO
            printf("own TSG handle=0x%08x%s: status=0x%x tsgID=%u\n", t, t == h.tsg ? " (GR)" : "", s, id);
        }
        ResidentLoop(h, n, "idle");
        int sms = 0;
        cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        SpinKernel<<<sms * 2, 256>>>(static_cast<uint64_t>(busy_ms) * 1000000ull, sink);
        ResidentLoop(h, n, "busy");
        CK(cuCtxSynchronize());
    } else {
        fprintf(stderr, "unknown command\n");
        return 1;
    }
    return 0;
}
