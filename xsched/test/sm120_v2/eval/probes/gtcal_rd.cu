// A3 (rd_followup K-108): offset between the GPU PTIMER (%globaltimer, also the FECS trace clock) and the
// host CLOCK_REALTIME. A 1-thread kernel streams %globaltimer into host-mapped memory; the host brackets
// each read with two clock_gettime calls and keeps samples whose bracket is < 1.5 us.
//   nvcc -O2 -arch=sm_120 -o gtcal_rd gtcal_rd.cu && ./gtcal_rd [ms]
// Prints "GTCAL offset_ns <median host_rt - gpu_ptimer> spread_ns <p90 - p10> samples <n>".
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <cuda_runtime.h>

__global__ void stream_timer(volatile unsigned long long *out, volatile int *stop)
{
    while (*stop == 0) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        *out = t;
        __threadfence_system();
    }
}

static long long rt_ns()
{
    timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

int main(int argc, char **argv)
{
    const int ms = argc > 1 ? atoi(argv[1]) : 200;
    unsigned long long *out; int *stop;
    cudaHostAlloc(&out, 64, cudaHostAllocMapped);
    cudaHostAlloc(&stop, 64, cudaHostAllocMapped);
    *out = 0; *stop = 0;
    unsigned long long *d_out; int *d_stop;
    cudaHostGetDevicePointer(&d_out, out, 0);
    cudaHostGetDevicePointer(&d_stop, stop, 0);
    stream_timer<<<1, 1>>>(d_out, d_stop);
    volatile unsigned long long *vo = out;
    while (*vo == 0) {}
    std::vector<long long> off;
    const long long end = rt_ns() + ms * 1000000LL;
    unsigned long long last = 0;
    while (rt_ns() < end) {
        const long long a = rt_ns();
        const unsigned long long g = *vo;
        const long long b = rt_ns();
        if (g != last && b - a < 1500) off.push_back((a + b) / 2 - static_cast<long long>(g));
        last = g;
    }
    *(volatile int *)stop = 1;
    cudaDeviceSynchronize();
    std::sort(off.begin(), off.end());
    if (off.empty()) { printf("GTCAL no samples\n"); return 1; }
    const size_t n = off.size();
    printf("GTCAL offset_ns %lld spread_ns %lld samples %zu\n", off[n / 2], off[n * 9 / 10] - off[n / 10], n);
    return 0;
}
