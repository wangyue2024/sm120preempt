// Round 2 P1-a (2026-12-03): a hardware-mbarrier + TMA bulk-copy kernel for the "drain only" Level-3 path.
// Each CTA initializes an mbarrier in shared memory and, per iteration, thread 0 issues a 1-D bulk copy
// (cp.async.bulk ... mbarrier::complete_tx) of `chunk` floats from global into shared memory; all threads
// wait on the mbarrier phase, then every thread does a read-modify-write of its own global output slot.
// The per-iteration global update makes the kernel non-idempotent: a CTA that is partly executed and then
// re-executed from the start (or restored with a stale mbarrier / in-flight copy) gives a different result.
// The SASS contains SYNCS instructions, so XSched routes it to the Level-1 boundary unless
// XSCHED_SM120_MBARRIER_DRAIN=1 (drain-only Level-3).
#include <cuda_runtime.h>
#include <cstdint>

extern "C" __global__ void mbar_chain(const float *__restrict__ in, float *out, int iters, int chunk)
{
    extern __shared__ __align__(128) float buf[];
    __shared__ __align__(8) uint64_t bar;
    const unsigned bar_addr = static_cast<unsigned>(__cvta_generic_to_shared(&bar));
    const unsigned buf_addr = static_cast<unsigned>(__cvta_generic_to_shared(buf));
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar_addr) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const unsigned bytes = static_cast<unsigned>(chunk) * 4u;
    float *slot = out + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned phase = 0;
    for (int it = 0; it < iters; ++it) {
        const float *src = in + static_cast<size_t>((blockIdx.x * 7 + it) % 64) * chunk;
        if (threadIdx.x == 0) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar_addr), "r"(bytes)
                         : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         ::"r"(buf_addr), "l"(src), "r"(bytes), "r"(bar_addr)
                         : "memory");
        }
        asm volatile("{\n\t.reg .pred p;\n"
                     "LAB_WAIT%=:\n\t"
                     "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
                     "@!p bra LAB_WAIT%=;\n}" ::"r"(bar_addr),
                     "r"(phase)
                     : "memory");
        phase ^= 1u;
        float acc = 0.f;
        for (int i = threadIdx.x; i < chunk; i += blockDim.x) acc += buf[i] * (1.0f + 1e-3f * (i & 7));
        *slot = *slot * 0.9995f + acc;   // non-idempotent per-iteration global update
        __syncthreads();                 // all reads of buf done before the next bulk copy overwrites it
    }
}

extern "C" int launch_mbar(const float *in, float *out, int iters, int chunk, int blocks, int threads, void *stream)
{
    const size_t smem = static_cast<size_t>(chunk) * 4u;
    static bool attr = false;
    if (!attr) {
        attr = true;
        cudaFuncSetAttribute(mbar_chain, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    }
    mbar_chain<<<blocks, threads, smem, static_cast<cudaStream_t>(stream)>>>(in, out, iters, chunk);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mbar_occupancy(int threads, int chunk, int *blocks_per_sm)
{
    cudaFuncSetAttribute(mbar_chain, cudaFuncAttributeMaxDynamicSharedMemorySize, chunk * 4);
    return static_cast<int>(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks_per_sm, mbar_chain, threads, static_cast<size_t>(chunk) * 4u));
}
