// A3 (2026-12 rd_followup): non-injecting FECS context-switch trace reader.
//
// Allocates its own RM client (raw ioctls on /dev/nvidiactl), an event buffer backed by two read-only
// host buffers (OS-descriptor memory), and binds it to the FECS ctxsw trace for all users
// (NV2080_CTRL_CMD_GR_FECS_BIND_EVTBUF_FOR_UID_V2, root needed for other users' records). Non-kernel
// clients get the SIMPLE level of detail: CONTEXT_START -> SIMPLE_START (0x06), SAVE_END -> SIMPLE_END
// (0x07), each with pid, context_id (TSG / channel handle) and the GPU PTIMER timestamp of the switch.
// RM drains the FECS trace with a 30 Hz timer; NV_EVENT_BUFFER_CTRL_CMD_FLUSH drains it on demand, so
// --flush-us sets the polling interval. Nothing is written to the GPU or to any other context.
//
//   gcc -O2 -o fecs_reader_rd fecs_reader_rd.c && sudo ./fecs_reader_rd --seconds 5 [--flush-us 200]
//       [--csv out.csv] [--pid P] [--stop-file F]   (stops early once F exists)
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

typedef struct { uint32_t hRoot, hParent, hObject, hClass; uint64_t pAllocParms, pRights; uint32_t paramsSize, flags; int32_t status; } NVOS21;
typedef struct { uint32_t hClient, hObject, cmd, flags; uint64_t params; uint32_t paramsSize, status; } NVOS54;
typedef struct { uint32_t hRoot, hParent, hObjectOld, status; } NVOS00;
_Static_assert(sizeof(NVOS21) == 48, "NVOS21");
_Static_assert(sizeof(NVOS54) == 32, "NVOS54");
#define ESC_RM_ALLOC   _IOWR('F', 0x2b, NVOS21)
#define ESC_RM_CONTROL _IOWR('F', 0x2a, NVOS54)
#define ESC_RM_FREE    _IOWR('F', 0x29, NVOS00)
#define ESC_REGISTER_FD _IOWR('F', 201, int)
typedef struct { uint32_t hRoot, hParent, hObjectNew, hClass, flags, pad; uint64_t pMemory, limit; uint32_t status, pad2; int32_t fd, pad3; } NVOS02_FD;
_Static_assert(sizeof(NVOS02_FD) == 56, "NVOS02_FD");
#define ESC_RM_ALLOC_MEMORY _IOWR('F', 0x27, NVOS02_FD)
typedef struct { uint32_t owner, type, flags, width, height; int32_t pitch; uint32_t attr, attr2, format, comprCovg, zcullCovg, pad;
                 uint64_t rangeLo, rangeHi, size, alignment, offset, limit, address;
                 uint32_t ctagOffset, hVASpace, internalflags, tag; int32_t numaNode, pad2; } MEM_ALLOC;
_Static_assert(sizeof(MEM_ALLOC) == 128, "MEM_ALLOC");
typedef struct { uint32_t hClient, hDevice, hMemory, pad; uint64_t offset, length, pLinearAddress; uint32_t status, flags; int32_t fd, pad2; } NVOS33_FD;
_Static_assert(sizeof(NVOS33_FD) == 56, "NVOS33_FD");
#define ESC_RM_MAP_MEMORY _IOWR('F', 0x4e, NVOS33_FD)

typedef struct { uint32_t deviceId, hClientShare, hTargetClient, hTargetDevice, flags, pad; uint64_t vaSpaceSize, vaStartInternal, vaLimitInternal; uint32_t vaMode, pad2; } NV0080_ALLOC;
typedef struct { uint32_t type, flags, attr, attr2; uint64_t descriptor, limit; uint32_t descriptorType, tag; } OS_DESC_ALLOC;
typedef struct {
    uint64_t bufferHeader, recordBuffer; uint32_t recordSize, recordCount; uint64_t vardataBuffer;
    uint32_t vardataBufferSize, recordsFreeThreshold; uint64_t notificationHandle; uint32_t vardataFreeThreshold,
    hSubDevice, flags, hBufferHeader, hRecordBuffer, hVardataBuffer;
} EVTBUF_ALLOC;
typedef struct { uint32_t recordGet, recordPut; uint64_t recordCount, recordDropcount, vardataDropcount; } EVTBUF_HEADER;
typedef struct { uint8_t tag, vmid; uint16_t seqno; uint32_t context_id, pid; uint16_t r0; uint8_t gi, ci; uint64_t timestamp; } FECS_V2;
typedef struct { uint16_t type, subtype; uint32_t varData; FECS_V2 rec; } RECORD;
typedef struct { uint32_t hEventBuffer, recordSize, lod, eventFilter; uint8_t bAllUsers, p[3]; uint32_t reasonCode; } BIND_V2;
typedef struct { uint8_t enable, p[3]; uint32_t flags; } ENABLE_EVENTS;
_Static_assert(sizeof(FECS_V2) == 24, "FECS_V2");
_Static_assert(sizeof(RECORD) == 32, "RECORD");
_Static_assert(sizeof(EVTBUF_HEADER) == 32, "HDR");
_Static_assert(sizeof(BIND_V2) == 24, "BIND");

static int g_ctl;
static uint32_t g_client;

static int rm_alloc(uint32_t parent, uint32_t h, uint32_t cls, void *p, uint32_t sz, uint32_t *out)
{
    NVOS21 a = {g_client, parent, h, cls, (uint64_t)(uintptr_t)p, 0, sz, 0, 0};
    if (ioctl(g_ctl, ESC_RM_ALLOC, &a) < 0) return -errno;
    if (out) *out = a.hObject;
    return a.status;
}
static int rm_ctrl(uint32_t h, uint32_t cmd, void *p, uint32_t sz)
{
    NVOS54 c = {g_client, h, cmd, 0, (uint64_t)(uintptr_t)p, sz, 0};
    if (ioctl(g_ctl, ESC_RM_CONTROL, &c) < 0) return -errno;
    return c.status;
}
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint64_t realtime_ns(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return t.tv_sec * 1000000000ull + t.tv_nsec; }
static int cmp_u64(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }

#define MAXCTX 64
typedef struct { uint32_t pid, ctx; uint64_t starts, ends, last_start, resident_ns; uint64_t *res; size_t nres, cap; } Ctx;
static Ctx g_ctx[MAXCTX]; static int g_nctx;
static Ctx *find_ctx(uint32_t pid, uint32_t ctx)
{
    for (int i = 0; i < g_nctx; i++) if (g_ctx[i].pid == pid && g_ctx[i].ctx == ctx) return &g_ctx[i];
    if (g_nctx == MAXCTX) return NULL;
    Ctx *c = &g_ctx[g_nctx++]; memset(c, 0, sizeof(*c)); c->pid = pid; c->ctx = ctx; return c;
}

int main(int argc, char **argv)
{
    double seconds = 5; long flush_us = 200; const char *csv = NULL; long want_pid = -1; int minor = 0;
    const char *stop_file = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--seconds") && i + 1 < argc) seconds = atof(argv[++i]);
        else if (!strcmp(argv[i], "--flush-us") && i + 1 < argc) flush_us = atol(argv[++i]);
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc) csv = argv[++i];
        else if (!strcmp(argv[i], "--pid") && i + 1 < argc) want_pid = atol(argv[++i]);
        else if (!strcmp(argv[i], "--minor") && i + 1 < argc) minor = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--stop-file") && i + 1 < argc) stop_file = argv[++i];
    }
    g_ctl = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    char dev[32]; snprintf(dev, sizeof dev, "/dev/nvidia%d", minor);
    int gfd = open(dev, O_RDWR | O_CLOEXEC);
    if (g_ctl < 0 || gfd < 0) { perror("open"); return 2; }
    int st = ioctl(gfd, ESC_REGISTER_FD, &g_ctl);
    if (st < 0) { perror("register fd"); return 2; }
    g_client = 0;
    NVOS21 a = {0, 0, 0, 0x41, 0, 0, 0, 0, 0};
    if (ioctl(g_ctl, ESC_RM_ALLOC, &a) < 0 || a.status) { fprintf(stderr, "root client: %d\n", a.status); return 2; }
    g_client = a.hObject;
    const uint32_t hDev = 0xcf000001, hSub = 0xcf000002, hHdr = 0xcf000003, hRec = 0xcf000004, hBuf = 0xcf000005;
    NV0080_ALLOC d = {0}; d.deviceId = 0; d.hClientShare = g_client;
    if ((st = rm_alloc(g_client, hDev, 0x80, &d, sizeof d, NULL))) { fprintf(stderr, "device: %#x\n", st); return 2; }
    uint32_t sd = 0;
    if ((st = rm_alloc(hDev, hSub, 0x2080, &sd, sizeof sd, NULL))) { fprintf(stderr, "subdevice: %#x\n", st); return 2; }

    const uint32_t nrec = 1u << 16;
    size_t hdr_sz = 4096, rec_sz = (size_t)nrec * sizeof(RECORD);
    // RM-allocated system memory, read-only for the user (RM requires it for a non-kernel event-buffer
    // client); mapped into this process through NV_ESC_RM_MAP_MEMORY + mmap on a fresh /dev/nvidiactl fd.
    const uint32_t attr = (1u << 25) | (1u << 27) | (1u << 29);  // LOCATION_PCI, NONCONTIGUOUS, COHERENCY_CACHED
    const uint32_t attr2 = 1u << 22;                              // PROTECTION_USER_READ_ONLY
    void *bufs[2]; const size_t szs[2] = {hdr_sz, rec_sz}; const uint32_t hs[2] = {hHdr, hRec};
    for (int i = 0; i < 2; i++) {
        MEM_ALLOC m = {0}; m.owner = 0x58534348; m.type = 0; m.flags = 0x00008000u; m.attr = attr; m.attr2 = attr2;
        m.size = szs[i];
        if ((st = rm_alloc(hDev, hs[i], 0x3e, &m, sizeof m, NULL))) { fprintf(stderr, "sysmem %d: %#x\n", i, st); return 2; }
        int mfd = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);  // sysmem mappings belong to the control device
        NVOS33_FD mp = {g_client, hDev, hs[i], 0, 0, szs[i], 0, 0, 1 /* ACCESS_READ_ONLY */, mfd, 0};
        if (ioctl(g_ctl, ESC_RM_MAP_MEMORY, &mp) < 0 || mp.status) { fprintf(stderr, "map %d: %#x errno %d\n", i, mp.status, errno); return 2; }
        bufs[i] = mmap(NULL, szs[i], PROT_READ, MAP_SHARED, mfd, 0);
        if (bufs[i] == MAP_FAILED) { perror("mmap"); return 2; }
    }
    void *hdr = bufs[0], *recs = bufs[1];
    EVTBUF_ALLOC e = {0}; e.recordSize = sizeof(RECORD); e.recordCount = nrec; e.hSubDevice = hSub;
    e.hBufferHeader = hHdr; e.hRecordBuffer = hRec;
    if ((st = rm_alloc(g_client, hBuf, 0x90cd, &e, sizeof e, NULL))) { fprintf(stderr, "event buffer: %#x\n", st); return 2; }
    ENABLE_EVENTS en = {1, {0}, 2 /* KEEP_NEWEST */};
    if ((st = rm_ctrl(hBuf, 0x90cd0101, &en, sizeof en))) { fprintf(stderr, "enable: %#x\n", st); return 2; }
    BIND_V2 b = {hBuf, sizeof(FECS_V2), 0 /* FULL, RM downgrades to SIMPLE */, 0, 1, {0}, 0};
    if ((st = rm_ctrl(hSub, 0x20801238, &b, sizeof b))) { fprintf(stderr, "bind: %#x reason %u\n", st, b.reasonCode); return 2; }
    fprintf(stderr, "[FECS-READER] bound (client %#x), flush every %ld us, %.1f s\n", g_client, flush_us, seconds);

    volatile EVTBUF_HEADER *H = hdr; const RECORD *R = recs;
    FILE *out = csv ? fopen(csv, "w") : NULL;
    if (out) fprintf(out, "tag,pid,context_id,seqno,gpu_ts_ns,host_rt_ns\n");
    uint32_t cur = 0; uint64_t n = 0, flushes = 0, lag_sum = 0, lag_n = 0; uint16_t last_seq = 0; int have_seq = 0;
    uint64_t seq_gaps = 0; uint64_t *lags = malloc(sizeof(uint64_t) * 4000000); size_t nl = 0;
    double t_end = now_s() + seconds, flush_cost = 0;
    while (now_s() < t_end && !(stop_file && access(stop_file, F_OK) == 0)) {
        if (flush_us > 0) { double t0 = now_s(); rm_ctrl(hBuf, 0x90cd0104, NULL, 0); flush_cost += now_s() - t0; flushes++; }
        uint64_t rt = realtime_ns();
        uint32_t put = H->recordPut;
        __sync_synchronize();
        while (cur != put) {
            const FECS_V2 *r = &R[cur].rec;
            if (have_seq && (uint16_t)(last_seq + 1) != r->seqno) seq_gaps++;
            last_seq = r->seqno; have_seq = 1; n++;
            if (out) fprintf(out, "%u,%u,%u,%u,%llu,%llu\n", r->tag, r->pid, r->context_id, r->seqno,
                             (unsigned long long)r->timestamp, (unsigned long long)rt);
            if (rt > r->timestamp && nl < 4000000) { lags[nl++] = rt - r->timestamp; lag_sum += rt - r->timestamp; lag_n++; }
            Ctx *c = find_ctx(r->pid, r->context_id);
            if (c) {
                if (r->tag == 0x06 || r->tag == 0x05) { c->starts++; c->last_start = r->timestamp; }
                else if ((r->tag == 0x07 || r->tag == 0x03) && c->last_start) {
                    c->ends++;
                    uint64_t d = r->timestamp - c->last_start; c->resident_ns += d; c->last_start = 0;
                    if (c->nres == c->cap) { c->cap = c->cap ? c->cap * 2 : 1024; c->res = realloc(c->res, c->cap * 8); }
                    c->res[c->nres++] = d;
                }
            }
            cur = (cur + 1) % nrec;
        }
        if (flush_us > 0) usleep(flush_us); else usleep(5000);
    }
    if (out) fclose(out);
    qsort(lags, nl, 8, cmp_u64);
    printf("[FECS-READER] records %llu | seq gaps %llu | flushes %llu (mean %.1f us each) | drops %llu | "
           "host-observe lag p50 %.0f us p99 %.0f us (CLOCK_REALTIME vs GPU PTIMER)\n",
           (unsigned long long)n, (unsigned long long)seq_gaps, (unsigned long long)flushes,
           flushes ? flush_cost / flushes * 1e6 : 0, (unsigned long long)H->recordDropcount,
           nl ? lags[nl / 2] / 1e3 : -1, nl ? lags[nl * 99 / 100] / 1e3 : -1);
    for (int i = 0; i < g_nctx; i++) {
        Ctx *c = &g_ctx[i];
        if (want_pid >= 0 && c->pid != (uint32_t)want_pid) continue;
        qsort(c->res, c->nres, 8, cmp_u64);
        printf("[FECS-READER ctx] pid %u ctx %#x | starts %llu ends %llu | resident total %.1f ms | slice p50 %.1f us "
               "p99 %.1f us max %.1f us (n %zu)\n", c->pid, c->ctx, (unsigned long long)c->starts,
               (unsigned long long)c->ends, c->resident_ns / 1e6, c->nres ? c->res[c->nres / 2] / 1e3 : 0,
               c->nres ? c->res[c->nres * 99 / 100] / 1e3 : 0, c->nres ? c->res[c->nres - 1] / 1e3 : 0, c->nres);
    }
    NVOS00 f = {g_client, g_client, g_client, 0};
    ioctl(g_ctl, ESC_RM_FREE, &f);
    return 0;
}
