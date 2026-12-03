// D6-1 / DEF-34 threshold probe (2026-12 rd_followup): a register-pressure kernel whose per-thread
// register count is fixed at compile time (-maxrregcount=R, NACC live accumulators) and whose CTA
// size is chosen at launch, so that the register file of every SM is allocated up to a chosen number
// of free registers (allocation granularity: 256 registers per warp). Long-running (iters), so a
// suspension either traps it (fast) or waits for it (slow).
#include <cuda_runtime.h>
#ifndef NACC
#define NACC 120
#endif
extern "C" __global__ void rfprobe(const float *in, float *out, int iters)
{
    float acc[NACC];
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc[i] = in[(threadIdx.x * 7 + i) & 4095];
    for (int t = 0; t < iters; ++t) {
        const float k = 1.0f + 1e-6f * (float)(t & 7);
#pragma unroll
        for (int i = 0; i < NACC; ++i) acc[i] = fmaf(acc[i], k, 1e-7f * (float)i);
    }
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NACC; ++i) s = fmaf(acc[i], (float)(i + 1), s);
    out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}

extern "C" int launch_rfprobe(const float *in, float *out, int iters, int blocks, int threads, void *stream)
{
    rfprobe<<<blocks, threads, 0, (cudaStream_t)stream>>>(in, out, iters);
    return (int)cudaGetLastError();
}

extern "C" int rfprobe_attrs(int threads, int *regs, int *lmem, int *max_blocks_per_sm)
{
    cudaFuncAttributes fa;
    cudaError_t e = cudaFuncGetAttributes(&fa, rfprobe);
    if (e != cudaSuccess) return (int)e;
    *regs = fa.numRegs;
    *lmem = (int)fa.localSizeBytes;
    return (int)cudaOccupancyMaxActiveBlocksPerMultiprocessor(max_blocks_per_sm, rfprobe, threads, 0);
}
