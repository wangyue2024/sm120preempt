#pragma once

#include <cstring>

#include "xsched/preempt/hal/hw_command.h"
#include "xsched/cuda/hal/common/cuda.h"
#include "xsched/cuda/hal/common/driver.h"
#include "xsched/cuda/hal/common/cuda_assert.h"

namespace xsched::cuda
{

#define CUDA_COMMAND(name, base, func, ...) \
    class name : public base \
    { \
    public: \
        name(FOR_EACH_PAIR_COMMA(DECLARE_PARAM, __VA_ARGS__)) \
            : base(), FOR_EACH_PAIR_COMMA(DECLARE_COPY_PRIVATE_ARG, __VA_ARGS__) {} \
        virtual ~name() = default; \
    private: \
        FOR_EACH_PAIR_SEMICOLON(DECLARE_PRIVATE_PARAM, __VA_ARGS__) \
        virtual CUresult Launch(CUstream stream) override \
        { return func(FOR_EACH_PAIR_COMMA(DECLARE_PRIVATE_ARG, __VA_ARGS__), stream); } \
    };

class CudaCommand : public preempt::HwCommand
{
public:
    CudaCommand(preempt::XCommandProperties props);
    virtual ~CudaCommand();
    virtual void Synchronize() override;
    virtual bool Synchronizable() override;
    virtual bool EnableSynchronization() override;
    virtual CUresult LaunchWrapper(CUstream stream);
    CUcontext GetContext() const { return ctx_; }

private:
    CUcontext ctx_ = nullptr;
    CUevent following_event_ = nullptr;
    virtual CUresult Launch(CUstream stream) = 0;
};

// cuda kernels
class CudaKernelCommand : public CudaCommand
{
public:
    CudaKernelCommand(CUfunction func, void **params, void **extra, bool deep_copy);
    virtual ~CudaKernelCommand();
    virtual unsigned int BlockCnt() const = 0;
    virtual unsigned int ThreadCnt() const = 0;
    virtual unsigned int DynSmemBytes() const = 0;
    virtual bool IsCooperative() const { return false; }
    virtual unsigned int ClusterSize() const { return 1; }
    // Kernel launches never block in BeforeLaunch() and are issued with the creating thread's
    // context, so they may be launched on the submitting thread (direct submit).
    virtual bool DirectLaunchable() const override { return true; }

    // After CUDA 12, kFunc could be a CUkernel. We convert CUkernel to CUfunction
    // by calling cuKernelGetFunction, the actual CUfunction is stored in kFuncHandle.
    // Phase 3.3: the conversion is a costly driver call (~8% of a PyTorch decode step), so it is
    // done in the constructor only for commands submitted to an XQueue (deep_copy == true).
    // Pass-through commands (no XQueue) leave kFuncHandle == nullptr; use FuncHandle(), which
    // resolves on demand.
    const CUfunction kFunc;
    const CUfunction kFuncHandle;
    CUfunction FuncHandle() const;
    mutable CUfunction lazy_func_handle_ = nullptr;

    bool killable = false;
    bool drain_only = false;   // SM120 round 2 P1-a: trap-managed but drain-only (hardware mbarrier / TMA kernel)
    /// DEF-17 duration-aware routing: when set, Level-3 Launch() times this launch with CUDA events
    /// so the router can learn whether the kernel is short enough for the Level-1 route.
    uint64_t route_probe_key = 0;
    CUdeviceptr preempt_buffer = 0;
    CUdeviceptr entry_point_original = 0;
    CUdeviceptr entry_point_guardian = 0;

protected:
    bool EnsureDynamicSmem(unsigned int shm) const;
    bool deep_copy_ = false;
    // If extra is passed, its param ptrs will also be filled into params_ during deep-copy.
    // When launching the kernel, if extra_ is not nullptr, use extra_ instead of params_.
    void **params_ = nullptr;
    void **extra_ = nullptr;

private:
    size_t param_cnt_ = 0;
    char *param_data_ = nullptr;
    char *extra_data_ = nullptr;
    size_t extra_buffer_size_ = 0;
};

class CudaKernelLaunchCommand : public CudaKernelCommand
{
public:
    CudaKernelLaunchCommand(CUfunction func,
                            unsigned int gdx, unsigned int gdy, unsigned int gdz,
                            unsigned int bdx, unsigned int bdy, unsigned int bdz,
                            unsigned int shm, void **params, void **extra, bool deep_copy)
        : CudaKernelCommand(func, params, extra, deep_copy)
        , gdx_(gdx), gdy_(gdy), gdz_(gdz), bdx_(bdx), bdy_(bdy), bdz_(bdz), shm_(shm) {}
    virtual ~CudaKernelLaunchCommand() = default;
    virtual unsigned int BlockCnt() const override { return gdx_ * gdy_ * gdz_; }
    virtual unsigned int ThreadCnt() const override { return bdx_ * bdy_ * bdz_; }
    virtual unsigned int DynSmemBytes() const override { return shm_; }

private:
    const unsigned int gdx_, gdy_, gdz_; // grid dimension
    const unsigned int bdx_, bdy_, bdz_; // block dimension
    const unsigned int shm_; // shared memory byte size
    virtual CUresult Launch(CUstream stream) override
    {
        void **params = params_;
        if (deep_copy_ && extra_ != nullptr) params = nullptr;
        CUresult r = Driver::LaunchKernel(kFunc, gdx_, gdy_, gdz_, bdx_, bdy_, bdz_,
                                          shm_, stream, params, extra_);
        if (UNLIKELY(r == CUDA_ERROR_INVALID_VALUE && shm_ > 0 && EnsureDynamicSmem(shm_))) {
            r = Driver::LaunchKernel(kFunc, gdx_, gdy_, gdz_, bdx_, bdy_, bdz_,
                                     shm_, stream, params, extra_);
        }
        return r;
    }
};

class CudaKernelLaunchExCommand : public CudaKernelCommand
{
public:
    CudaKernelLaunchExCommand(const CUlaunchConfig *cfg, CUfunction func,
                              void **params, void **extra, bool deep_copy);
    virtual ~CudaKernelLaunchExCommand();
    virtual unsigned int BlockCnt() const override
    { return cfg_.gridDimX * cfg_.gridDimY * cfg_.gridDimZ; }
    virtual unsigned int ThreadCnt() const override
    { return cfg_.blockDimX * cfg_.blockDimY * cfg_.blockDimZ; }
    virtual unsigned int DynSmemBytes() const override
    { return cfg_.sharedMemBytes; }
    virtual bool IsCooperative() const override;
    virtual unsigned int ClusterSize() const override;

private:
    CUlaunchConfig cfg_{};
    bool attrs_deep_copied_ = false;
    virtual CUresult Launch(CUstream stream) override;
};

class CudaCooperativeKernelLaunchCommand : public CudaKernelCommand
{
public:
    CudaCooperativeKernelLaunchCommand(CUfunction func,
                                       unsigned int gdx, unsigned int gdy, unsigned int gdz,
                                       unsigned int bdx, unsigned int bdy, unsigned int bdz,
                                       unsigned int shm, void **params, bool deep_copy)
        : CudaKernelCommand(func, params, nullptr, deep_copy)
        , gdx_(gdx), gdy_(gdy), gdz_(gdz), bdx_(bdx), bdy_(bdy), bdz_(bdz), shm_(shm)
    {
        // Cooperative grid.sync() requires whole-grid residency; route safely at Level-1 boundary.
        ClearProps(preempt::kCommandPropertyDeactivatable);
    }
    virtual ~CudaCooperativeKernelLaunchCommand() = default;
    virtual unsigned int BlockCnt() const override { return gdx_ * gdy_ * gdz_; }
    virtual unsigned int ThreadCnt() const override { return bdx_ * bdy_ * bdz_; }
    virtual unsigned int DynSmemBytes() const override { return shm_; }
    virtual bool IsCooperative() const override { return true; }

private:
    const unsigned int gdx_, gdy_, gdz_;
    const unsigned int bdx_, bdy_, bdz_;
    const unsigned int shm_;
    virtual CUresult Launch(CUstream stream) override
    {
        CUresult r = Driver::LaunchCooperativeKernel(kFunc, gdx_, gdy_, gdz_, bdx_, bdy_, bdz_,
                                                     shm_, stream, params_);
        if (UNLIKELY(r == CUDA_ERROR_INVALID_VALUE && shm_ > 0 && EnsureDynamicSmem(shm_))) {
            r = Driver::LaunchCooperativeKernel(kFunc, gdx_, gdy_, gdz_, bdx_, bdy_, bdz_,
                                                shm_, stream, params_);
        }
        return r;
    }
};

// host function
class CudaHostFuncCommand : public CudaCommand
{
public:
    CudaHostFuncCommand(CUhostFn fn, void *data)
        : CudaCommand(preempt::kCommandPropertyNone), fn_(fn), data_(data) {}
    virtual ~CudaHostFuncCommand() = default;

private:
    const CUhostFn fn_;
    void * const data_;
    virtual CUresult Launch(CUstream stream) override
    { return Driver::LaunchHostFunc(stream, fn_, data_); }
};

// cuda graphs
class CudaGraphCommand : public CudaCommand
{
public:
    /// @note We assue applications will not modify a CUDA graph before
    /// after submission and before waiting for its completion.
    /// Otherwise, we should do deep copy of the graph exec here,
    /// or set kCommandPropertyBlockingSubmit in the command properties.
    CudaGraphCommand(CUgraphExec graph_exec)
        : CudaCommand(preempt::kCommandPropertyNone), graph_exec_(graph_exec) {}
    virtual ~CudaGraphCommand() = default;

protected:
    CUgraphExec graph_exec_;
};

class CudaGraphUploadCommand : public CudaGraphCommand
{
public:
    CudaGraphUploadCommand(CUgraphExec graph_exec): CudaGraphCommand(graph_exec) {}
    virtual ~CudaGraphUploadCommand() = default;

private:
    virtual CUresult Launch(CUstream stream) override
    { return Driver::GraphUpload(graph_exec_, stream); }
};

class CudaGraphLaunchCommand : public CudaGraphCommand
{
public:
    CudaGraphLaunchCommand(CUgraphExec graph_exec): CudaGraphCommand(graph_exec) {}
    virtual ~CudaGraphLaunchCommand() = default;
    /// DEF-32: the CUfunctions of the graph's kernel nodes. A kernel node runs with the Guardian
    /// parameter window its function holds when the graph is launched, so a Level-3 queue clears
    /// these windows right before launching the graph as a whole (see CudaQueueLv3Trap::Launch).
    std::shared_ptr<const std::vector<CUfunction>> graph_funcs;

private:
    virtual CUresult Launch(CUstream stream) override
    { return Driver::GraphLaunch(graph_exec_, stream); }
};

// memory commands
class CudaMemoryCommand : public CudaCommand
{
public:
    CudaMemoryCommand(): CudaCommand(preempt::kCommandPropertyNone) {}
    virtual ~CudaMemoryCommand() = default;
};

class CudaMemcpyHtoDV2Command : public CudaMemoryCommand
{
public:
    CudaMemcpyHtoDV2Command(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount)
        : CudaMemoryCommand(), dstDevice_(dstDevice), srcHost_(srcHost), ByteCount_(ByteCount)
    {
        if (srcHost == nullptr || ByteCount == 0) return;
        // check if srcHost is pinned
        uint32_t type = 0;
        CUresult res = Driver::PointerGetAttribute(
            &type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, (CUdeviceptr)srcHost
        );
        if (res == CUDA_SUCCESS && type == CU_MEMORYTYPE_HOST) return; // pinned host memory
        /// FIXME: Do not copy DEVICE/ARRAY/UNIFIED memory
        void *pinned_host = nullptr;
        CUDA_ASSERT(Driver::MemAllocHost_v2(&pinned_host, ByteCount));
        srcHost_ = pinned_host;
        src_host_allocated_ = true;
        memcpy(pinned_host, srcHost, ByteCount);
    }
    virtual ~CudaMemcpyHtoDV2Command()
    {
        if (!src_host_allocated_) return;
        CUDA_ASSERT(Driver::MemFreeHost((void *)srcHost_));
    };

private:
    CUdeviceptr dstDevice_;
    const void *srcHost_;
    size_t ByteCount_;
    bool src_host_allocated_ = false;

    virtual CUresult Launch(CUstream stream) override
    {
        return Driver::MemcpyHtoDAsync_v2(dstDevice_, srcHost_, ByteCount_, stream);
    }
};
// CUDA_COMMAND(CudaMemcpyHtoDV2Command, CudaMemoryCommand, Driver::MemcpyHtoDAsync_v2, CUdeviceptr, dstDevice, const void *, srcHost, size_t, ByteCount);
class CudaMemcpyAsyncCommand : public CudaMemoryCommand
{
public:
    CudaMemcpyAsyncCommand(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount)
        : CudaMemoryCommand(), dst_(dst), src_(src), ByteCount_(ByteCount)
    {
        if (src == 0 || ByteCount == 0) return;
        uint32_t type = 0;
        CUresult res = Driver::PointerGetAttribute(
            &type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, src
        );
        if (res == CUDA_SUCCESS) return;
        void *pinned_host = nullptr;
        CUDA_ASSERT(Driver::MemAllocHost_v2(&pinned_host, ByteCount));
        memcpy(pinned_host, reinterpret_cast<const void *>(src), ByteCount);
        src_ = reinterpret_cast<CUdeviceptr>(pinned_host);
        src_host_allocated_ = true;
    }
    virtual ~CudaMemcpyAsyncCommand()
    {
        if (!src_host_allocated_) return;
        CUDA_ASSERT(Driver::MemFreeHost(reinterpret_cast<void *>(src_)));
    }

private:
    CUdeviceptr dst_;
    CUdeviceptr src_;
    size_t ByteCount_;
    bool src_host_allocated_ = false;

    virtual CUresult Launch(CUstream stream) override
    {
        return Driver::MemcpyAsync(dst_, src_, ByteCount_, stream);
    }
};
CUDA_COMMAND(CudaMemcpyDtoHV2Command, CudaMemoryCommand, Driver::MemcpyDtoHAsync_v2, void *, dstHost, CUdeviceptr, srcDevice, size_t, ByteCount);
CUDA_COMMAND(CudaMemcpyDtoDV2Command, CudaMemoryCommand, Driver::MemcpyDtoDAsync_v2, CUdeviceptr, dstDevice, CUdeviceptr, srcDevice, size_t, ByteCount);
CUDA_COMMAND(CudaMemsetD8Command, CudaMemoryCommand, Driver::MemsetD8Async, CUdeviceptr, dstDevice, unsigned char, uc, size_t, N);
CUDA_COMMAND(CudaMemsetD16Command, CudaMemoryCommand, Driver::MemsetD16Async, CUdeviceptr, dstDevice, unsigned short, us, size_t, N);
CUDA_COMMAND(CudaMemsetD32Command, CudaMemoryCommand, Driver::MemsetD32Async, CUdeviceptr, dstDevice, unsigned int, ui, size_t, N);
CUDA_COMMAND(CudaMemsetD2D8Command, CudaMemoryCommand, Driver::MemsetD2D8Async, CUdeviceptr, dstDevice, size_t, dstPitch, unsigned char, uc, size_t, Width, size_t, Height);
CUDA_COMMAND(CudaMemsetD2D16Command, CudaMemoryCommand, Driver::MemsetD2D16Async, CUdeviceptr, dstDevice, size_t, dstPitch, unsigned short, us, size_t, Width, size_t, Height);
CUDA_COMMAND(CudaMemsetD2D32Command, CudaMemoryCommand, Driver::MemsetD2D32Async, CUdeviceptr, dstDevice, size_t, dstPitch, unsigned int, ui, size_t, Width, size_t, Height);
CUDA_COMMAND(CudaMemoryAllocCommand, CudaMemoryCommand, Driver::MemAllocAsync, CUdeviceptr *, dptr, size_t, bytesize);
CUDA_COMMAND(CudaMemoryAllocFromPoolCommand, CudaMemoryCommand, Driver::MemAllocFromPoolAsync, CUdeviceptr *, dptr, size_t, bytesize, CUmemoryPool, pool);
CUDA_COMMAND(CudaMemoryFreeCommand, CudaMemoryCommand, Driver::MemFreeAsync, CUdeviceptr, dptr);

class CudaMemcpy2DV2Command : public CudaMemoryCommand
{
public:
    CudaMemcpy2DV2Command(const CUDA_MEMCPY2D *p_copy): CudaMemoryCommand(), copy_(*p_copy) {}
    virtual ~CudaMemcpy2DV2Command() = default;
private:
    const CUDA_MEMCPY2D copy_;
    virtual CUresult Launch(CUstream stream) override
    { return Driver::Memcpy2DAsync_v2(&copy_, stream); }
};

class CudaMemcpy3DV2Command : public CudaMemoryCommand
{
public:
    CudaMemcpy3DV2Command(const CUDA_MEMCPY3D *p_copy): CudaMemoryCommand(), copy_(*p_copy) {}
    virtual ~CudaMemcpy3DV2Command() = default;
private:
    const CUDA_MEMCPY3D copy_;
    virtual CUresult Launch(CUstream stream) override
    { return Driver::Memcpy3DAsync_v2(&copy_, stream); }
};

// cuda events
class CudaEventRecordCommand : public CudaCommand
{
public:
    CudaEventRecordCommand(CUevent event);
    virtual ~CudaEventRecordCommand();
    virtual void Synchronize() override { CUDA_ASSERT(Driver::EventSynchronize(event_)); }
    virtual bool Synchronizable() override { return true; }
    virtual bool EnableSynchronization() override { return true; }
    virtual CUresult LaunchWrapper(CUstream stream) override { return Launch(stream); }
    // Mark the event_ as destroyed, so that the event_ will be destroyed in the destructor.
    void DestroyEvent() { destroy_event_ = true; }

protected:
    CUevent event_;

private:
    bool destroy_event_ = false;
    virtual CUresult Launch(CUstream stream) override
    { return Driver::EventRecord(event_, stream); }
};

class CudaEventRecordWithFlagsCommand : public CudaEventRecordCommand
{
public:
    CudaEventRecordWithFlagsCommand(CUevent event, unsigned int flags)
        : CudaEventRecordCommand(event), flags_(flags) {}
    virtual ~CudaEventRecordWithFlagsCommand() = default;

private:
    const unsigned int flags_;
    virtual CUresult Launch(CUstream stream) override
    { return Driver::EventRecordWithFlags(event_, stream, flags_); }
};

class CudaEventWaitCommand : public CudaCommand
{
public:
    CudaEventWaitCommand(CUevent event, unsigned int flags)
        : CudaCommand(preempt::kCommandPropertyIdempotent)
        , event_(event), event_cmd_(nullptr), flags_(flags) {}
    CudaEventWaitCommand(std::shared_ptr<CudaEventRecordCommand> event_cmd, unsigned int flags)
        : CudaCommand(preempt::kCommandPropertyIdempotent)
        , event_(nullptr), event_cmd_(event_cmd), flags_(flags) {}
    virtual ~CudaEventWaitCommand() = default;
    virtual void BeforeLaunch() override;

private:
    const CUevent event_; // the event to wait is recorded on a normal cuda stream
    const std::shared_ptr<CudaEventRecordCommand> event_cmd_; // recorded on an XQueue
    const unsigned int flags_;
    virtual CUresult Launch(CUstream stream) override;
};

} // namespace xsched::cuda
