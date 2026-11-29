// DEF-27 experiment kernels: the same deterministic result computed with four bodies that differ in how
// promptly a warp can take a trap and in how much state the Mode 5 handler has to save.
//   mode 0  alu    dependent FMA chain (warps always issue; trap taken at the next instruction)
//   mode 1  sleep  __nanosleep(sleep_ns) every iteration (warps mostly asleep)
//   mode 2  mem    dependent pointer chase through a random cycle larger than L2 (warps wait on DRAM)
//   mode 3  smem   alu body + 48 KB dynamic shared memory read every iteration (longer handler: SMEM save)
#include <cuda_runtime.h>

#define SMEM_FLOATS 12288  // 48 KB

extern "C" __global__ void ctxsw_race_body(int mode, int iters, int sleep_ns, const unsigned *chain,
                                           unsigned mask, float *out)
{
    extern __shared__ float sm[];
    float a = 0.25f + 1e-3f * (float)(threadIdx.x & 31);
    unsigned p = ((blockIdx.x * blockDim.x + threadIdx.x) * 2654435761u) & mask;
    if (mode == 3) {
        for (int i = threadIdx.x; i < SMEM_FLOATS; i += blockDim.x) sm[i] = 1e-4f * (float)(i & 1023);
        __syncthreads();
    }
    for (int t = 0; t < iters; ++t) {
        if (mode == 1) {
            __nanosleep(sleep_ns);
        } else if (mode == 2) {
            p = chain[p];
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) a = fmaf(a, 0.9999f, 1e-4f);
        if (mode == 3) a += 1e-3f * sm[(t * 97 + threadIdx.x) % SMEM_FLOATS];
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = a + (float)(p & 1023);
}

extern "C" int launch_ctxsw_race(int mode, int iters, int sleep_ns, const unsigned *chain, unsigned mask,
                                 float *out, int blocks, int threads, void *stream)
{
    const size_t smem = (mode == 3) ? SMEM_FLOATS * sizeof(float) : 0;
    ctxsw_race_body<<<blocks, threads, smem, (cudaStream_t)stream>>>(mode, iters, sleep_ns, chain, mask, out);
    return (int)cudaGetLastError();
}
