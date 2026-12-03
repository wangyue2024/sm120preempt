#include "xsched/cuda/hal/level3/sm120_trap_engine.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <cstring>
#include <map>
#include <thread>
#include <unordered_set>
#include <unordered_map>
#include <atomic>
#include <mutex>
#include <vector>

#include <cuxtra/cuxtra.h>
#include "xsched/preempt/hal/suspend_batch.h"
#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cstdio>
#include <set>
#include <tuple>
#include <string>

#include "xsched/cuda/hal/common/cuda_assert.h"
#include "xsched/cuda/hal/common/driver.h"
#include "xsched/cuda/hal/level3/sm120_sass.h"
#include "xsched/utils/env.h"
#include "xsched/utils/log.h"

namespace xsched::cuda::sm120
{

// Phase D (2026-12): 2-row copy-engine control writes (Sm120StreamContext::CtrlWriteAsync).
static constexpr size_t kCtrlScratchBytes = 32768;   // scratch tail of the control allocation
static constexpr size_t kCeLinearMinBytes = 32768;   // linear HtoD copies of >= 32 KB already use a CE
static constexpr size_t kWStageSlot = 64;            // payload <= 32 B + the row-1 source
static constexpr size_t kWStageSlots = 64;

namespace
{

using namespace sass;

uint32_t AlignUp(uint32_t v, uint32_t align)
{
    return (v + align - 1u) & ~(align - 1u);
}

size_t AlignUpSize(size_t v, size_t align)
{
    return (v + align - 1ULL) & ~(align - 1ULL);
}

// Compute 3D tid -> tid_reg, 3D threads_per_cta -> tpc_reg, 3D cta_id -> cta_reg.
// Clobbers: R0, R1, R2, R3, R6, R7 (preserves R4:R5 and R12).
void EmitCompute3DCoords(std::vector<Ins> &code, int cta_reg, int tid_reg, int tpc_reg)
{
    code.push_back(s2r(0, kSrTidX));
    code.push_back(s2r(1, kSrTidY));
    code.push_back(s2r(2, kSrTidZ));
    code.push_back(ldc_u32(6, 0x360)); // blockDim.x
    code.push_back(ldc_u32(7, 0x364)); // blockDim.y
    code.push_back(ldc_u32(3, 0x368)); // blockDim.z
    code.push_back(imad_regs(tid_reg, 2, 7, 1));
    code.push_back(imad_regs(tid_reg, tid_reg, 6, 0));
    code.push_back(imad_regs(tpc_reg, 6, 7, kRegZero));
    code.push_back(imad_regs(tpc_reg, tpc_reg, 3, kRegZero));

    code.push_back(s2r(0, kSrCtaIdZ));
    code.push_back(ldc_u32(6, 0x374)); // gridDim.y
    code.push_back(s2r(7, kSrCtaIdY));
    code.push_back(ldc_u32(2, 0x370)); // gridDim.x
    code.push_back(s2r(3, kSrCtaIdX));
    code.push_back(imad_regs(cta_reg, 0, 6, 7));
    code.push_back(imad_regs(cta_reg, cta_reg, 2, 3));
}

// Compute slot_base = arena_va + slot_id * slot_stride_bytes into dst_even:dst_even+1.
// Reads R4:R5 = u_control_va and [0xffff7c] = slot_id. Clobbers tmp0, tmp1.
void EmitLoadSlotBase(std::vector<Ins> &code, int dst_even, int tmp_slot, int tmp_stride)
{
    code.push_back(ldl_32(tmp_slot, kRegZero, 0xffff7c));
    code.push_back(ld_e_64(dst_even, 4, offsetof(Sm120ControlHeader, arena_va)));
    code.push_back(ld_e_32(tmp_stride, 4, offsetof(Sm120ControlHeader, slot_stride_bytes)));
    code.push_back(imad_wide_u32_regs(dst_even, tmp_slot, tmp_stride, dst_even));
}

// Compute thread_base (or lmem_base) into dst_even:dst_even+1.
void EmitComputePerThreadPtr(std::vector<Ins> &code,
                             int dst_even,
                             uint32_t area_off_field,
                             uint32_t stride_field,
                             int tmp0,
                             int tmp1)
{
    EmitLoadSlotBase(code, dst_even, tmp0, tmp1);
    code.push_back(ld_e_32(tmp0, 4, area_off_field));
    code.push_back(imad_wide_u32(dst_even, tmp0, 1, dst_even));
    code.push_back(ldl_32(tmp0, kRegZero, 0xffff74)); // tid
    code.push_back(ld_e_32(tmp1, 4, stride_field));
    code.push_back(imad_wide_u32_regs(dst_even, tmp0, tmp1, dst_even));
}

// Shared SMEM save/restore loop (`is_save = true` copies SMEM->u_arena, `false` u_arena->SMEM).
void EmitDynamicSmemLoop(std::vector<Ins> &code, bool is_save)
{
    code.push_back(s2r(8, kSrSmemSz));
    // Guard against SR_SMEMSZ <= 0x400 (e.g. 0-SMEM kernels where SR_SMEMSZ == 0 or 0x400):
    // subtracting 0x400 unconditionally would wrap unsigned to 0xFFFFFC00 -> illegal SMEM fault.
    code.push_back(isetp_ge_u32_imm(8, 0x401u));
    const int br_skip = static_cast<int>(code.size());
    code.push_back(nop());
    code.push_back(iadd_imm(8, 8, static_cast<uint32_t>(-0x400)));

    code.push_back(ldl_32(9, kRegZero, 0xffff74));  // tid
    code.push_back(ldl_32(10, kRegZero, 0xffff78)); // threads_per_cta

    int br_partial_skip = -1;
    if (is_save) {
        // full_mask = ((1u << (((tpc + 31) >> 5) - 1)) << 1) - 1
        code.push_back(iadd_imm(0, 10, 31u));
        code.push_back(shf_r_u32(0, 0, 5));
        code.push_back(iadd_imm(0, 0, static_cast<uint32_t>(-1)));
        code.push_back(shf_l_one(0, 0));
        code.push_back(lea_shl(0, 0, 1));
        code.push_back(iadd_imm(0, 0, static_cast<uint32_t>(-1)));

        code.push_back(ldl_32(1, kRegZero, 0xffff70)); // cta_id
        code.push_back(imad_wide_u32(6, 1, 16, 4));
        code.push_back(ld_e_32(1, 6, 0x5c));            // cta[b].warp_mask
        code.push_back(isetp_eq_u32_regs(1, 0));
        const int br_full_cta = static_cast<int>(code.size());
        code.push_back(nop());

        // Partial CTA fallback (some warps exited): lowest surviving warp copies full SMEM coalesced.
        code.push_back(iadd3_sub_regs(2, kRegZero, 1));
        code.push_back(lop3_and_regs(2, 1, 2));         // R2 = lowest live warp bit
        code.push_back(shf_r_u32(3, 9, 5));             // R3 = warp_id
        code.push_back(shf_l_one(3, 3));                // R3 = 1u << warp_id
        code.push_back(isetp_eq_u32_regs(3, 2));
        br_partial_skip = static_cast<int>(code.size());
        code.push_back(nop());
        code.push_back(lop3_and_imm(9, 9, 31u));        // lane_id
        code.push_back(mov_imm(10, 32u));               // 32-lane stride

        const int full_cta_idx = static_cast<int>(code.size());
        code[br_full_cta] = bra_rel(full_cta_idx - br_full_cta - 1, kP0);
    }

    code.push_back(lea_shl(9, 9, 2));               // R9 = init_tid * 4
    code.push_back(lea_shl(10, 10, 2));             // R10 = stride * 4
    EmitLoadSlotBase(code, 6, 0, 1);                // preserve R8, R9, R10
    code.push_back(ld_e_32(1, 4, offsetof(Sm120ControlHeader, smem_area_off)));
    code.push_back(imad_wide_u32(6, 1, 1, 6));
    code.push_back(imad_wide_u32(6, 9, 1, 6));

    const int loop_head = static_cast<int>(code.size());
    code.push_back(isetp_ge_u32_regs(9, 8));
    const int br_done = static_cast<int>(code.size());
    code.push_back(nop());
    if (is_save) {
        code.push_back(lds_u32(0, 9, 0x400));
        code.push_back(st_e_32(6, 0x0, 0));
    } else {
        code.push_back(ld_e_32(0, 6, 0x0));
        code.push_back(sts_u32(9, 0x400, 0));
    }
    code.push_back(imad_add(9, 9, 10));
    code.push_back(imad_wide_u32(6, 10, 1, 6));
    const int back_idx = static_cast<int>(code.size());
    code.push_back(bra_rel(loop_head - back_idx - 1));

    const int done_idx = static_cast<int>(code.size());
    code[br_skip] = bra_rel(done_idx - br_skip - 1, kNotP0);
    code[br_done] = bra_rel(done_idx - br_done - 1, kP0);
    if (br_partial_skip >= 0) {
        code[br_partial_skip] = bra_rel(done_idx - br_partial_skip - 1, kNotP0);
    }
}

// Cave 2 (is_save=true) and Cave 5 (is_save=false): Static SR_REGALLOC + BRX R14..R252 cascade.
std::vector<Ins> BuildRegCascadeCave(bool is_save, uint64_t cave_va, uint64_t return_va)
{
    std::vector<Ins> c;
    c.reserve(136);

    // Header: compute r_top = min(SR_REGALLOC - 1, 252). Skip if < 14.
    // DEF-20 (2026-11-25): SR_REGALLOC reports EXACTLY the kernel's register count
    // (== CU_FUNC_ATTRIBUTE_NUM_REGS, measured on GB206/GB203 with a patched S2R probe); it does
    // NOT include two reserved registers. The previous "SR_REGALLOC - 3" silently skipped the top
    // 2-3 live registers of every kernel (R14/R15 entirely for 14..16-register kernels), causing
    // Mode 5 restore crashes (700/717) and silent corruption (DEF-14/15/16).
    c.push_back(s2r(4, kSrRegAlloc));
    c.push_back(iadd_imm(4, 4, static_cast<uint32_t>(-1)));
    c.push_back(isetp_ge_u32_imm(4, 14));
    const int br_too_low = static_cast<int>(c.size());
    c.push_back(nop());

    // R253 (32-bit) when SR_REGALLOC >= 254 (r_top >= 253).
    // DEF-20b (closed, Phase 3.5): R254 is not saved. It is unreachable: ptxas for sm_120 never
    // allocates R253 / R254, even when it reports 255 registers -- the highest register in all 272
    // PyTorch flash-attention kernels (reported 255) and in a synthetic 255-register kernel is R252.
    c.push_back(isetp_ge_u32_imm(4, 253));
    if (is_save) {
        c.push_back(st_e_32(6, 0x434, 253, kP0));
    } else {
        c.push_back(ld_e_32(253, 6, 0x434, kP0));
    }

    c.push_back(isetp_ge_u32_imm(4, 252));
    c.push_back(mov_imm(4, 252, kP0));
    c.push_back(with_pred(lop3_and_imm(4, 4, 0xfffffffeU), kNotP0));
    c.push_back(iadd3_sub_from_imm(10, 4, 252u));
    c.push_back(lea_shl(10, 10, 3)); // ((252 - r_start) / 2) * 16 bytes
    c.push_back(mov_imm(11, 0));     // SM120 BRX R10 consumes 64-bit offset pair R10:R11
    c.push_back(brx(10));

    // Index 0: R252 at +0x430 (32-bit); Index 1..119: R250..R14 paired 64-bit.
    if (is_save) {
        c.push_back(st_e_32(6, 0x430, 252));
        for (int r = 250; r >= 14; r -= 2) {
            c.push_back(st_e_64(6, static_cast<uint32_t>(0x78 + (r - 14) * 4), r));
        }
    } else {
        c.push_back(ld_e_32(252, 6, 0x430));
        for (int r = 250; r >= 14; r -= 2) {
            c.push_back(ld_e_64(r, 6, static_cast<uint32_t>(0x78 + (r - 14) * 4)));
        }
    }

    const int done_idx = static_cast<int>(c.size());
    c[br_too_low] = bra_rel(done_idx - br_too_low - 1, kNotP0);

    // Reload R4:R5 = u_control_va so R4:R5 ABI stays unbroken for Cave 0/1!
    c.push_back(ldc_u32(4, 0x170));
    c.push_back(ldc_u32(5, 0x174));
    c.push_back(bra_to(cave_va + c.size() * 16, return_va));
    return c;
}

// Cave 3: Named Barriers 0..15 + B2R.WARP Save+Clear, Mode 1/State C Clear+Exit, and Restore.
// Runs on Thread 0 / Elected Lane 0 so 1-thread blocks through 1024-thread blocks all work uniformly.
struct Cave3Layout
{
    std::vector<Ins> code;
    size_t save_idx = 0;
    size_t clear_exit_idx = 0;
    size_t rest_idx = 0;
};

Cave3Layout BuildNamedBarriersCave(uint64_t cave_va,
                                   uint64_t ev_ret_va,
                                   uint64_t rest_ret_va,
                                   uint64_t clean_exit_va)
{
    Cave3Layout L;
    auto &c = L.code;
    c.reserve(112);

    // --- Section 0: Save B2R.WARP + B2R[0..15] and Clear Barriers + R2B.WARP ---
    L.save_idx = 0;
    EmitLoadSlotBase(c, 6, 9, 10);
    c.push_back(ldl_32(8, kRegZero, 0xffff74)); // tid
    c.push_back(shf_r_u32(10, 8, 5));          // warp_id
    c.push_back(imad_wide_u32(2, 10, 0x160, 6));
    c.push_back(b2r_warp(11));
    c.push_back(elect_p0());
    c.push_back(st_e_32(2, 0x144, 11, kP0));   // warp_base + 0x104

    // Wait for all warps in CTA before dynamic CTA leader captures and clears CTA barriers 0..15.
    c.push_back(bar_sync_trap());
    c.push_back(ldl_32(8, kRegZero, 0xffff6c)); // is_leader (dynamic CTA leader)
    c.push_back(isetp_ne_imm(8, 0, kP0));
    for (int grp = 0; grp < 4; ++grp) {
        for (int off = 0; off < 4; ++off) {
            c.push_back(b2r_bar(kP0, 8 + off, grp * 4 + off));
        }
        c.push_back(st_e_128(6, static_cast<uint32_t>(grp * 16), 8, kP0));
    }
    for (int b = 0; b < 16; ++b) {
        c.push_back(r2b_bar(kP0, b, kRegZero));
    }
    c.push_back(r2b_warp(kPT, kRegZero));
    c.push_back(bar_sync_trap());
    c.push_back(bra_to(cave_va + c.size() * 16, ev_ret_va));

    // --- Section 1: Clear Barriers 0..15 + R2B.WARP and jump to clean_exit (Mode 1 / State C / A) ---
    // Never execute bar_sync_trap() here: sibling warps may have already exited at Guardian Slot 49 or 61.
    L.clear_exit_idx = c.size();
    c.push_back(elect_p0());
    for (int b = 0; b < 16; ++b) {
        c.push_back(r2b_bar(kP0, b, kRegZero));
    }
    c.push_back(r2b_warp(kPT, kRegZero));
    c.push_back(bra_to(cave_va + c.size() * 16, clean_exit_va));

    // --- Section 2: Restore Named Barriers 0..15 (post-sync R2B.WARP runs in Cave 1!) ---
    L.rest_idx = c.size();
    EmitLoadSlotBase(c, 6, 9, 10);
    c.push_back(ldl_32(8, kRegZero, 0xffff74)); // tid
    c.push_back(isetp_eq_imm(8, 0, kP0));
    for (int grp = 0; grp < 4; ++grp) {
        c.push_back(ld_e_128(8, 6, static_cast<uint32_t>(grp * 16), kP0));
        for (int off = 0; off < 4; ++off) {
            c.push_back(r2b_bar(kP0, grp * 4 + off, 8 + off));
        }
    }
    c.push_back(bar_sync_trap());
    c.push_back(bra_to(cave_va + c.size() * 16, rest_ret_va));
    return L;
}

// Cave 4 (is_save=true) and Cave 6 (is_save=false): Per-Warp UR0..UR63 + UPR + B0..B15 on Elected Lane.
std::vector<Ins> BuildUniformCave(bool is_save, uint64_t cave_va, uint64_t return_va)
{
    std::vector<Ins> c;
    c.reserve(120);

    EmitLoadSlotBase(c, 6, 9, 10);
    c.push_back(ldl_32(8, kRegZero, 0xffff74)); // tid
    c.push_back(shf_r_u32(10, 8, 5));          // warp_id
    c.push_back(imad_wide_u32(6, 10, 0x160, 6));
    c.push_back(iadd64_imm(6, 6, 0x40u));      // R6:R7 = warp_base
    c.push_back(elect_p0());                   // P0 = single elected active lane in warp

    if (!is_save) {
        // Restore UPR FIRST via temporary UR7 before overwriting UR0..UR63 with original UR7.
        c.push_back(ld_e_32(8, 6, 0x100, kP0));
        c.push_back(r2ur(7, 8, kP0));
        c.push_back(ur2up_ur7());
    }

    // 16 chunks x 4 URs (UR0..UR63) at warp_base + [0x000..0x0ff].
    for (int chunk = 0; chunk < 16; ++chunk) {
        if (is_save) {
            for (int i = 0; i < 4; ++i) {
                c.push_back(mov_r_ur(8 + i, chunk * 4 + i, kP0));
            }
            c.push_back(st_e_128(6, static_cast<uint32_t>(chunk * 16), 8, kP0));
        } else {
            c.push_back(ld_e_128(8, 6, static_cast<uint32_t>(chunk * 16), kP0));
            for (int i = 0; i < 4; ++i) {
                c.push_back(r2ur(chunk * 4 + i, 8 + i, kP0));
            }
        }
    }

    if (is_save) {
        // Safe to clobber UR7 with UPR now that original UR7 is stored in chunk 1.
        c.push_back(up2ur_ur7());
        c.push_back(mov_r_ur(8, 7, kP0));
        c.push_back(st_e_32(6, 0x100, 8, kP0));

        // Save convergence barriers B0..B15 to [warp_base + 0x110..0x14f].
        c.push_back(ldl_32(8, kRegZero, 0xffffbc, kP0)); // B0
        for (int b = 1; b <= 3; ++b) c.push_back(bmov_clear_r_b(kP0, 8 + b, b));
        c.push_back(st_e_128(6, 0x110, 8, kP0));
        for (int grp = 0; grp < 3; ++grp) {
            for (int i = 0; i < 4; ++i) {
                c.push_back(bmov_clear_r_b(kP0, 8 + i, 4 + grp * 4 + i));
            }
            c.push_back(st_e_128(6, static_cast<uint32_t>(0x120 + grp * 16), 8, kP0));
        }
    } else {
        // Restore B1..B15 (B0 lives in [0xffffbc] restored in official .text.traphandler epilogue).
        c.push_back(ld_e_128(8, 6, 0x110, kP0));
        for (int b = 1; b <= 3; ++b) c.push_back(bmov_b_r(kP0, b, 8 + b));
        for (int grp = 0; grp < 3; ++grp) {
            c.push_back(ld_e_128(8, 6, static_cast<uint32_t>(0x120 + grp * 16), kP0));
            for (int i = 0; i < 4; ++i) {
                c.push_back(bmov_b_r(kP0, 4 + grp * 4 + i, 8 + i));
            }
        }
    }

    c.push_back(bra_to(cave_va + c.size() * 16, return_va));
    return c;
}

// Cave 7: Dynamic Stack-Spill & __noinline__ LMEM Save + Restore.
struct Cave7Layout
{
    std::vector<Ins> code;
    size_t save_idx = 0;
    size_t rest_idx = 0;
};

Cave7Layout BuildLmemCave(uint64_t cave_va, uint64_t ev_ret_va, uint64_t rest_ret_va)
{
    Cave7Layout L;
    auto &c = L.code;
    c.reserve(80);

    // --- Section 0: LMEM Save ---
    L.save_idx = 0;
    c.push_back(ldc_64(8, 0x178)); // kdesc_va
    c.push_back(ld_e_32(0, 8, offsetof(Sm120KernelDesc, lmem_cap_bytes)));
    c.push_back(isetp_eq_imm(0, 0));
    const int br_save_skip = static_cast<int>(c.size());
    c.push_back(nop());

    // Compute static_lo = stack_top - lmem_static; extend down to user_R1 if has_calls.
    // Never clobber R12:R13 (64-bit link register for RET.ABS back to .text.traphandler!).
    c.push_back(ldc_u32(10, 0x37c)); // R10 = stack_top (e.g. 0xfffdc0)
    c.push_back(ld_e_32(11, 8, offsetof(Sm120KernelDesc, lmem_static_bytes)));
    c.push_back(iadd3_sub_regs(11, 10, 11)); // R11 = static_lo
    c.push_back(ld_e_32(1, 8, offsetof(Sm120KernelDesc, flags)));
    c.push_back(lop3_tst_imm_p0(1, 2u)); // bit 1 = has_device_calls
    const int br_no_calls = static_cast<int>(c.size());
    c.push_back(nop());

    c.push_back(ldl_32(2, kRegZero, 0xffffc4)); // user R1
    c.push_back(lop3_and_imm(2, 2, 0xfffffff0U));
    c.push_back(iadd3_sub_regs(3, 10, 0));      // min_lo = stack_top - lmem_cap
    c.push_back(isetp_lt_u32_regs(2, 11, kP0)); // P0 = (user_R1 < static_lo)
    c.push_back(isetp_lt_u32_regs(2, 3, kP1));  // P1 = (user_R1 < min_lo)
    c.push_back(mov_reg(2, 3, kP1));            // R2 = max(user_R1, min_lo)
    c.push_back(mov_reg(11, 2, kP0));           // if user_R1 < static_lo: R11 = max(user_R1, min_lo)

    const int save_ptr_idx = static_cast<int>(c.size());
    c[br_no_calls] = bra_rel(save_ptr_idx - br_no_calls - 1, kNotP0);
    c.push_back(mov_reg(0, 10)); // R0 = stack_top (preserved across loop; R10 reused below)

    // Store save_lo (R11) to [thread_base + 0x70] using R6:R7 temporary, then R2 = save_lo.
    c.push_back(mov_reg(2, 11)); // preserve save_lo in R2 across EmitComputePerThreadPtr (clobbers R10,R11)
    EmitComputePerThreadPtr(c, 6,
                            offsetof(Sm120ControlHeader, thread_area_off),
                            offsetof(Sm120ControlHeader, thread_frame_stride),
                            10, 11);
    c.push_back(st_e_32(6, 0x70, 2)); // [thread_base + 0x70] = save_lo

    EmitComputePerThreadPtr(c, 6,
                            offsetof(Sm120ControlHeader, lmem_area_off),
                            offsetof(Sm120ControlHeader, lmem_cap_bytes),
                            10, 11);

    const int sloop = static_cast<int>(c.size());
    c.push_back(isetp_ge_u32_regs(2, 0));
    const int br_save_done = static_cast<int>(c.size());
    c.push_back(nop());
    c.push_back(ldl_128(8, 2, 0));
    c.push_back(st_e_128(6, 0, 8));
    c.push_back(iadd_imm(2, 2, 16));
    c.push_back(iadd64_imm(6, 6, 16));
    c.push_back(bra_rel(sloop - static_cast<int>(c.size()) - 1));

    const int save_done = static_cast<int>(c.size());
    c[br_save_skip] = bra_rel(save_done - br_save_skip - 1, kP0);
    c[br_save_done] = bra_rel(save_done - br_save_done - 1, kP0);
    c.push_back(bra_to(cave_va + c.size() * 16, ev_ret_va));

    // --- Section 1: LMEM Restore ---
    L.rest_idx = c.size();
    c.push_back(ldc_64(8, 0x178));
    c.push_back(ld_e_32(0, 8, offsetof(Sm120KernelDesc, lmem_cap_bytes)));
    c.push_back(isetp_eq_imm(0, 0));
    const int br_rest_skip = static_cast<int>(c.size());
    c.push_back(nop());

    c.push_back(ldc_u32(0, 0x37c)); // R0 = stack_top
    EmitComputePerThreadPtr(c, 6,
                            offsetof(Sm120ControlHeader, thread_area_off),
                            offsetof(Sm120ControlHeader, thread_frame_stride),
                            10, 11);
    c.push_back(ld_e_32(2, 6, 0x70)); // R2 = saved_lmem_lo

    EmitComputePerThreadPtr(c, 6,
                            offsetof(Sm120ControlHeader, lmem_area_off),
                            offsetof(Sm120ControlHeader, lmem_cap_bytes),
                            10, 11);

    const int rloop = static_cast<int>(c.size());
    c.push_back(isetp_ge_u32_regs(2, 0));
    const int br_rest_done = static_cast<int>(c.size());
    c.push_back(nop());
    c.push_back(ld_e_128(8, 6, 0));
    c.push_back(stl_128(2, 0, 8));
    c.push_back(iadd_imm(2, 2, 16));
    c.push_back(iadd64_imm(6, 6, 16));
    c.push_back(bra_rel(rloop - static_cast<int>(c.size()) - 1));

    const int rest_done = static_cast<int>(c.size());
    c[br_rest_skip] = bra_rel(rest_done - br_rest_skip - 1, kP0);
    c[br_rest_done] = bra_rel(rest_done - br_rest_done - 1, kP0);
    c.push_back(bra_to(cave_va + c.size() * 16, rest_ret_va));
    return L;
}

// Cave 8: Dynamic SR_SMEMSZ Save/Restore and 112B HW Trap Frame Save/Restore
// (tail-chaining directly into Cave 2 Save GPRs and Cave 5 Restore GPRs).
struct Cave8Layout
{
    std::vector<Ins> code;
    size_t smem_save_idx = 0;
    size_t smem_rest_idx = 0;
    size_t hwframe_save_idx = 0;
    size_t hwframe_rest_idx = 0;
};

Cave8Layout BuildSmemHwFrameCave(uint64_t cave_va,
                                  uint64_t ev_smem_ret_va,
                                  uint64_t rest_smem_ret_va,
                                  uint64_t cave2_save_regs_va,
                                  uint64_t cave5_rest_regs_va)
{
    Cave8Layout L;
    auto &c = L.code;
    c.reserve(116);

    L.smem_save_idx = c.size();
    EmitDynamicSmemLoop(c, /*is_save=*/true);
    c.push_back(bra_to(cave_va + c.size() * 16, ev_smem_ret_va));

    L.smem_rest_idx = c.size();
    EmitDynamicSmemLoop(c, /*is_save=*/false);
    c.push_back(bra_to(cave_va + c.size() * 16, rest_smem_ret_va));

    L.hwframe_save_idx = c.size();
    EmitComputePerThreadPtr(c, 6,
                            offsetof(Sm120ControlHeader, thread_area_off),
                            offsetof(Sm120ControlHeader, thread_frame_stride),
                            10, 11);
    for (int k = 0; k < 7; ++k) {
        c.push_back(ldl_128(8, kRegZero, static_cast<uint32_t>(0xffff90 + 16 * k)));
        c.push_back(st_e_128(6, static_cast<uint32_t>(16 * k), 8));
    }
    c.push_back(bra_to(cave_va + c.size() * 16, cave2_save_regs_va));

    L.hwframe_rest_idx = c.size();
    EmitComputePerThreadPtr(c, 6,
                            offsetof(Sm120ControlHeader, thread_area_off),
                            offsetof(Sm120ControlHeader, thread_frame_stride),
                            10, 11);
    for (int k = 0; k < 7; ++k) {
        c.push_back(ld_e_128(8, 6, static_cast<uint32_t>(16 * k)));
        c.push_back(stl_128(kRegZero, static_cast<uint32_t>(0xffff90 + 16 * k), 8));
    }
    c.push_back(bra_to(cave_va + c.size() * 16, cave5_rest_regs_va));
    return L;
}

} // namespace

static std::mutex &EngineMapMutex()
{
    static auto *m = new std::mutex();
    return *m;
}

static std::map<CUcontext, std::shared_ptr<Sm120TrapEngine>> &EngineMap()
{
    static auto *m = new std::map<CUcontext, std::shared_ptr<Sm120TrapEngine>>();
    return *m;
}

void Sm120TrapEngine::DumpAll(const char *why)
{
    std::vector<std::shared_ptr<Sm120TrapEngine>> engines;
    {
        std::lock_guard<std::mutex> lock(EngineMapMutex());
        for (auto &kv : EngineMap()) engines.push_back(kv.second);
    }
    for (auto &e : engines) e->DumpStreams(why);
}

std::shared_ptr<Sm120TrapEngine> Sm120TrapEngine::Instance(CUcontext ctx)
{
    std::mutex &s_mtx = EngineMapMutex();
    // DEF-33: intentionally leaked. Engines used to be destroyed by static destruction at process
    // exit, where ~Sm120TrapEngine wrote the original trap handler back into ToolsMemory
    // (cuXtraMemcpyHtoD) - after exit handlers of the CUDA runtime / libraries (e.g. cuFFT) may
    // already have torn the context down: heap corruption inside libcuda (RTX 5080, LIB-12,
    // "malloc(): invalid size", 5-8 of 8 runs). The trap handler lives in the context's own
    // ToolsMemory, so restoring it at exit is unnecessary; the driver reclaims it with the context.
    auto *s_map = &EngineMap();
    std::lock_guard<std::mutex> lock(s_mtx);
    auto it = s_map->find(ctx);
    if (it != s_map->end()) return it->second;

    CUdevice dev = 0;
    CUDA_ASSERT(Driver::CtxGetDevice(&dev));
    auto eng = std::make_shared<Sm120TrapEngine>(ctx, dev);
    (*s_map)[ctx] = eng;
    return eng;
}

std::mutex &Sm120TrapEngine::LaunchMutex(CUcontext ctx)
{
    static std::mutex s_mtx;
    // Leaked (DEF-33): launch workers may still hold these mutexes while static destructors run.
    static auto *s_map = new std::map<CUcontext, std::unique_ptr<std::mutex>>();
    std::lock_guard<std::mutex> lock(s_mtx);
    auto &ptr = (*s_map)[ctx];
    if (!ptr) ptr = std::make_unique<std::mutex>();
    return *ptr;
}

Sm120TrapEngine::Sm120TrapEngine(CUcontext ctx, CUdevice dev)
    : ctx_(ctx), dev_(dev), arena_(ctx)
{
    int sm = 0, mt = 0;
    if (Driver::DeviceGetAttribute(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev_) == CUDA_SUCCESS && sm > 0) {
        sm_count_ = sm;
    }
    if (Driver::DeviceGetAttribute(&mt, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, dev_) == CUDA_SUCCESS && mt > 0) {
        max_threads_per_sm_ = mt;
    }
}

Sm120TrapEngine::~Sm120TrapEngine()
{
    RestoreOriginal();
    if (helper_mod_ != nullptr) {
        CUcontext cur = nullptr;
        if (Driver::CtxGetCurrent(&cur) == CUDA_SUCCESS && cur == ctx_) {
            Driver::ModuleUnload(helper_mod_);
        }
        helper_mod_ = nullptr;
        cond_clear_fn_ = nullptr;
        cond_clear_ctas_fn_ = nullptr;
    }
}

bool Sm120TrapEngine::LoadHelperModule()
{
    if (cond_clear_fn_ != nullptr) return true;
    // Conditional post-restore clear (DEF-12): clears header[0..31] and every gate mirror line
    // (Phase 3.3) ONLY if cmd is still 6 or 2 (no-op if Preempt #2 flipped cmd to 5/1). Launched with
    // kGateMirrorEntries threads: all threads read cmd before the barrier, then thread t clears mirror t
    // and thread 0 clears the header.
    static constexpr const char *kCondClearPtx =
        ".version 8.0\n"
        ".target sm_80\n"
        ".address_size 64\n"
        ".visible .entry sm120_cond_clear_hdr(.param .u64 p_ctrl) {\n"
        "    .reg .u64 %rd<4>;\n"
        "    .reg .u32 %r<3>;\n"
        "    .reg .pred %p<3>;\n"
        "    ld.param.u64 %rd1, [p_ctrl];\n"
        "    ld.global.cg.u32 %r1, [%rd1];\n"
        "    setp.eq.u32 %p0, %r1, 6;\n"
        "    setp.eq.u32 %p1, %r1, 2;\n"
        "    or.pred %p0, %p0, %p1;\n"
        "    bar.sync 0;\n"
        "    @!%p0 bra DONE;\n"
        "    mov.u64 %rd0, 0;\n"
        "    mov.u32 %r2, %tid.x;\n"
        "    mul.wide.u32 %rd2, %r2, 128;\n"
        "    sub.u64 %rd3, %rd1, 32768;\n"
        "    add.u64 %rd3, %rd3, %rd2;\n"
        "    st.global.cg.u64 [%rd3], %rd0;\n"
        "    setp.ne.u32 %p2, %r2, 0;\n"
        "    @%p2 bra DONE;\n"
        "    st.global.cg.u64 [%rd1 + 0], %rd0;\n"
        "    st.global.cg.u64 [%rd1 + 8], %rd0;\n"
        "    st.global.cg.u64 [%rd1 + 16], %rd0;\n"
        "    st.global.cg.u64 [%rd1 + 24], %rd0;\n"
        "DONE:\n"
        "    ret;\n"
        "}\n"
        // R2-27: conditional clear of the CTA state entries [0, p_n) after a restore wave, launched right
        // before sm120_cond_clear_hdr (so cmd is read before the header is cleared). Same condition: only if
        // cmd is still 6 or 2, i.e. the head kernel's restore relaunch completed without a Preempt #2, so
        // every entry of this round has been consumed. Entries of State C CTAs that never launched (a CTA
        // cancelled through cluster launch control, R2-25) would otherwise stay stale until the next
        // ResetControlSync and make a later replay re-run a completed CTA. Grid-stride, 16 B per entry.
        ".visible .entry sm120_cond_clear_ctas(.param .u64 p_ctrl, .param .u32 p_n) {\n"
        "    .reg .u64 %rd<5>;\n"
        "    .reg .u32 %r<8>;\n"
        "    .reg .pred %p<3>;\n"
        "    ld.param.u64 %rd1, [p_ctrl];\n"
        "    ld.param.u32 %r1, [p_n];\n"
        "    ld.global.cg.u32 %r2, [%rd1];\n"
        "    setp.eq.u32 %p0, %r2, 6;\n"
        "    setp.eq.u32 %p1, %r2, 2;\n"
        "    or.pred %p0, %p0, %p1;\n"
        "    @!%p0 bra CDONE;\n"
        "    mov.u32 %r3, %ctaid.x;\n"
        "    mov.u32 %r4, %ntid.x;\n"
        "    mov.u32 %r6, %tid.x;\n"
        "    mad.lo.u32 %r3, %r3, %r4, %r6;\n"
        "    mov.u32 %r5, %nctaid.x;\n"
        "    mul.lo.u32 %r5, %r5, %r4;\n"
        "    mov.u64 %rd0, 0;\n"
        "    add.u64 %rd4, %rd1, 80;\n"
        "CLOOP:\n"
        "    setp.ge.u32 %p2, %r3, %r1;\n"
        "    @%p2 bra CDONE;\n"
        "    mul.wide.u32 %rd2, %r3, 16;\n"
        "    add.u64 %rd3, %rd4, %rd2;\n"
        "    st.global.cg.v2.u64 [%rd3], {%rd0, %rd0};\n"
        "    add.u32 %r3, %r3, %r5;\n"
        "    bra CLOOP;\n"
        "CDONE:\n"
        "    ret;\n"
        "}\n"
        // H-03' pulse hold: wait until *flag >= token (host-mapped), at most p_max_ns (%globaltimer).
        // K-82: thread 0 also bumps a heartbeat counter at p_flag + 8 (host-mapped) on every iteration,
        // so the host can tell whether this context is resident right now and for how long.
        // K-110: the bound is time-based and set by the host (XSCHED_SM120_HOLD_MAX_US, default 20 ms, the
        // old ~100k-iteration bound): a hold whose process was killed spins until then on host memory.
        ".visible .entry sm120_hold(.param .u64 p_flag, .param .u32 p_token, .param .u64 p_max_ns) {\n"
        "    .reg .u64 %rd<7>;\n"
        "    .reg .u32 %r<5>;\n"
        "    .reg .pred %p<3>;\n"
        "    ld.param.u64 %rd1, [p_flag];\n"
        "    ld.param.u32 %r1, [p_token];\n"
        "    ld.param.u64 %rd4, [p_max_ns];\n"
        "    mov.u64 %rd3, 0;\n"
        "    mov.u32 %r4, %tid.x;\n"
        "    setp.eq.u32 %p2, %r4, 0;\n"
        "    mov.u64 %rd5, %globaltimer;\n"
        "HLOOP:\n"
        "    ld.volatile.global.u32 %r2, [%rd1];\n"
        // R2-36: wraparound-safe "flag has reached token": (int32)(flag - token) >= 0. A plain unsigned
        // compare made every hold exit at once after 2^32 pulses (token wrapped, flag still large), which
        // silently disabled the hold and its heartbeat (K-82 gate -> timeout fallback on every pulse).
        "    sub.u32 %r3, %r2, %r1;\n"
        "    setp.ge.s32 %p0, %r3, 0;\n"
        "    @%p0 bra HDONE;\n"
        "    add.u64 %rd3, %rd3, 1;\n"
        "    @%p2 st.volatile.global.u64 [%rd1+8], %rd3;\n"
        "    nanosleep.u32 200;\n"
        "    mov.u64 %rd6, %globaltimer;\n"
        "    sub.u64 %rd6, %rd6, %rd5;\n"
        "    setp.lt.u64 %p1, %rd6, %rd4;\n"
        "    @%p1 bra HLOOP;\n"
        "HDONE:\n"
        "    ret;\n"
        "}\n";
    if (Driver::ModuleLoadData(&helper_mod_, kCondClearPtx) != CUDA_SUCCESS || !helper_mod_) {
        XWARN("sm120_trap_engine: failed to load cond_clear_hdr PTX helper");
        return false;
    }
    if (Driver::ModuleGetFunction(&cond_clear_fn_, helper_mod_, "sm120_cond_clear_hdr") != CUDA_SUCCESS ||
        !cond_clear_fn_) {
        XWARN("sm120_trap_engine: failed to resolve sm120_cond_clear_hdr");
        return false;
    }
    if (Driver::ModuleGetFunction(&hold_fn_, helper_mod_, "sm120_hold") != CUDA_SUCCESS) hold_fn_ = nullptr;
    if (Driver::ModuleGetFunction(&cond_clear_ctas_fn_, helper_mod_, "sm120_cond_clear_ctas") != CUDA_SUCCESS) {
        cond_clear_ctas_fn_ = nullptr;
    }
    return true;
}

bool Sm120TrapEngine::Init()
{
    std::lock_guard<std::mutex> lock(mu_);
    if (ready_) return true;
    if (init_failed_) return false;            // tier-1 item 4: do not rescan on every launch
    static const bool simulate = GetEnvOption("XSCHED_SM120_SIMULATE_UNSUPPORTED_DRIVER", false);
    if (simulate || !arena_.Discover(true)) {
        init_failed_ = true;
        int drv = 0;
        Driver::DriverGetVersion(&drv);
        XWARN("sm120_trap_engine: trap-handler layout of this driver not recognised (CUDA driver API %d%s); "
              "Level-3 disabled for this context", drv, simulate ? ", simulated" : "");
        return false;
    }
    LoadHelperModule();
    if (!EmitStaticHandler()) {
        arena_.RestoreAll();
        init_failed_ = true;
        return false;
    }
    arena_.EnsureBar0Mapped();
    // OBS-14 (Phase 3.4-2): the evict pulse is a GPU-wide broadcast. On a GPU that also drives a
    // display (kernel execution timeout active), Level-3 stress runs coincided with occasional
    // MMU faults (Xid 31) in desktop graphics processes, which recovered. Warn once.
    CUdevice dev = 0;
    int exec_timeout = 0;
    if (Driver::CtxGetDevice(&dev) == CUDA_SUCCESS &&
        Driver::DeviceGetAttribute(&exec_timeout, CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT, dev) ==
            CUDA_SUCCESS && exec_timeout != 0) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            XWARN("sm120_trap_engine: this GPU drives a display; Level-3 trap pulses can "
                  "occasionally fault desktop graphics clients (OBS-14), prefer a GPU without display");
        }
    }
    ready_ = true;
    return true;
}

void Sm120TrapEngine::RestoreOriginal()
{
    std::lock_guard<std::mutex> lock(mu_);
    arena_.RestoreAll();
    ready_ = false;
}

static std::atomic<uint64_t> g_pulses_fired{0};

namespace {
// A3 (rd_followup K-108): XSCHED_SM120_PULSE_LOG=<prefix> records CLOCK_REALTIME right before and after
// every BAR0 pulse plus the GPU PTIMER read during the pulse (0 via the BAR0 proxy), and writes
// "<before_ns> <after_ns> <ptimer_ns>" lines to <prefix>.<pid> at exit, to be lined up with the FECS
// context-switch trace (same PTIMER clock).
struct PulseLog
{
    std::mutex mu;
    std::vector<std::tuple<int64_t, int64_t, uint64_t>> v;
    // With XSCHED_SM120_EVICT_STATS=1: one "<ptimer of the round's last pulse> <evicted> <drained>" record per
    // confirmed suspension, written to <prefix>.<pid>.rounds (A3 / K-109).
    std::vector<std::tuple<uint64_t, uint32_t, uint32_t>> rounds;
    std::atomic<uint64_t> last_ptimer{0};
    std::string path;
    PulseLog()
    {
        const char *p = getenv("XSCHED_SM120_PULSE_LOG");
        if (p == nullptr || p[0] == '\0') return;
        path = std::string(p) + "." + std::to_string(getpid());
        v.reserve(1u << 20);
    }
    ~PulseLog()
    {
        if (path.empty()) return;
        FILE *f = fopen(path.c_str(), "w");
        if (f == nullptr) return;
        for (const auto &e : v) {
            fprintf(f, "%lld %lld %llu\n", static_cast<long long>(std::get<0>(e)), static_cast<long long>(std::get<1>(e)),
                    static_cast<unsigned long long>(std::get<2>(e)));
        }
        fclose(f);
        if (rounds.empty()) return;
        FILE *g = fopen((path + ".rounds").c_str(), "w");
        if (g == nullptr) return;
        for (const auto &r : rounds) {
            fprintf(g, "%llu %u %u\n", static_cast<unsigned long long>(std::get<0>(r)), std::get<1>(r), std::get<2>(r));
        }
        fclose(g);
    }
};
PulseLog &PulseLogInstance()
{
    static PulseLog log;
    return log;
}
void RecordPulseRound(uint32_t evicted, uint32_t drained)
{
    PulseLog &plog = PulseLogInstance();
    if (plog.path.empty()) return;
    const uint64_t pt = plog.last_ptimer.exchange(0, std::memory_order_relaxed);
    if (pt == 0) return;                       // no pulse in this round
    std::lock_guard<std::mutex> lk(plog.mu);
    if (plog.rounds.size() < (1u << 20)) plog.rounds.emplace_back(pt, evicted, drained);
}

int64_t RealtimeNs()
{
    timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return static_cast<int64_t>(t.tv_sec) * 1000000000LL + t.tv_nsec;
}
}  // namespace

bool Sm120TrapEngine::FireEvictPulse()
{
    // Test knob (rd_followup K-61): XSCHED_SM120_TEST_NO_PULSE=1 never fires the BAR0 pulse (the cmd
    // is still written: CTAs that have not started drain at the Entry Guardian and are relaunched).
    static const bool no_pulse = GetEnvOption("XSCHED_SM120_TEST_NO_PULSE", false);
    if (no_pulse) return false;
    static PulseLog &plog = PulseLogInstance();
    const bool logging = !plog.path.empty();
    const int64_t t0 = logging ? RealtimeNs() : 0;
    uint64_t ptimer = 0;
    const bool ok = arena_.FireEvictPulse(logging ? &ptimer : nullptr);
    if (ok) g_pulses_fired.fetch_add(1, std::memory_order_relaxed);
    if (ok && logging) {
        const int64_t t1 = RealtimeNs();
        std::lock_guard<std::mutex> lk(plog.mu);
        if (plog.v.size() < (1u << 20)) plog.v.emplace_back(t0, t1, ptimer);
        plog.last_ptimer.store(ptimer, std::memory_order_relaxed);
    }
    return ok;
}

bool Sm120TrapEngine::EmitStaticHandler()
{
    std::vector<size_t> cidx;
    if (!arena_.SelectWorkingCaves(9, 144, cidx)) {
        XWARN("sm120_trap_engine: insufficient trap arena caves (found %zu)", arena_.Caves().size());
        return false;
    }
    const auto &all_caves = arena_.Caves();
    const uint64_t cave_va[9] = {
        all_caves[cidx[0]].va, all_caves[cidx[1]].va, all_caves[cidx[2]].va,
        all_caves[cidx[3]].va, all_caves[cidx[4]].va, all_caves[cidx[5]].va,
        all_caves[cidx[6]].va, all_caves[cidx[7]].va, all_caves[cidx[8]].va,
    };

    // Pass 1: build Cave 0 & Cave 1 skeletons to obtain exact cross-cave return VAs,
    // then generate Caves 2..8 with exact target VAs and finalize branches in Pass 2.
    std::vector<Ins> c0, c1;

    // ----------------------------------------------------------------------
    // Build Cave 1 (Mode 5 Restore Main + clean_exit_redirect + exit_stub)
    // ----------------------------------------------------------------------
    constexpr size_t kC1RestoreEntryIdx = 0;
    // Track warps currently inside Cave 1 synchronously so PreemptStream (cmd 6 -> 5/1)
    // never fires BAR0 while a collaterally-trapped warp is still waiting on PCIe reads.
    c1.push_back(elect_p0());
    c1.push_back(mov_imm(0, 1));
    c1.push_back(atomg_add_u32(1, 4, offsetof(Sm120ControlHeader, trap_inflight), 0, kP0));
    EmitCompute3DCoords(c1, 8, 9, 10);

    // Multi-kernel filter: if active_kernel_idx != 0 && my_idx != active_kernel_idx -> NO-OP RTT.
    c1.push_back(ld_e_64(6, 4, offsetof(Sm120ControlHeader, active_kernel_idx)));
    c1.push_back(mov_imm(2, 0));
    c1.push_back(mov_imm(3, 0));
    c1.push_back(isetp_ne_u64_regs(6, 2));        // P0 = (active != 0)
    const int br_c1_no_active = static_cast<int>(c1.size());
    c1.push_back(nop());                          // @!P0 -> chk_state5
    c1.push_back(ldc_64(0, 0x180));               // R0:R1 = my_idx
    c1.push_back(isetp_ne_u64_regs(0, 6));        // P0 = (my_idx != active)
    const size_t c1_br_wrong_kernel = c1.size();
    c1.push_back(nop());                          // @P0 -> cave0_done_clear_r2 (NO-OP RTT)

    // SM-wide BPT.TRAP 0x1 filter: only State B (cta[b].state == 5) restores.
    // Co-resident State A (0), State C (2), and already-restored State B (0) CTAs on the same SM
    // get collaterally trapped and must return cleanly via NO-OP RTT.
    const int c1_chk_state5_idx = static_cast<int>(c1.size());
    c1[br_c1_no_active] = bra_rel(c1_chk_state5_idx - br_c1_no_active - 1, kNotP0);
    c1.push_back(imad_wide_u32(6, 8, 16, 4));     // R6:R7 = u_ctrl + 16*cta_id
    c1.push_back(ld_e_32(2, 6, 0x50));            // R2 = cta[b].state
    c1.push_back(isetp_ne_imm(2, kCtaStateSaved));// P0 = (state != 5)
    const size_t c1_br_not_state_b = c1.size();
    c1.push_back(nop());                          // @P0 -> cave0_done_clear_r2 (NO-OP RTT)

    c1.push_back(ld_e_32(11, 6, 0x58)); // slot_id
    c1.push_back(stl_128(kRegZero, 0xffff70, 8));

    // Check whether this warp was alive at Mode 5 Evict (cta[b].warp_mask bit w).
    c1.push_back(ld_e_32(1, 6, 0x5c));            // R1 = cta[b].warp_mask
    c1.push_back(shf_r_u32(2, 9, 5));             // R2 = warp_id
    c1.push_back(shf_l_one(3, 2));                // R3 = 1u << warp_id
    c1.push_back(lop3_tst_regs_p0(1, 3));         // P0 = ((warp_mask & my_bit) != 0)
    c1.push_back(mov_imm(0, 0));
    c1.push_back(mov_imm(0, 1, kP0));
    c1.push_back(stl_32(kRegZero, 0xffff6c, 0));  // [0xffff6c] = is_live_warp

    const size_t c1_call_smem_idx = c1.size();
    c1.push_back(nop()); // -> cave8_smem_restore
    const size_t c1_after_smem_idx = c1.size();

    c1.push_back(ldl_32(0, kRegZero, 0xffff6c));
    c1.push_back(isetp_eq_imm(0, 0));
    const int br_c1_skip_lmem = static_cast<int>(c1.size());
    c1.push_back(nop()); // @P0 -> c1_after_lmem_idx
    const size_t c1_call_lmem_idx = c1.size();
    c1.push_back(nop()); // -> cave7_lmem_restore
    const size_t c1_after_lmem_idx = c1.size();
    c1[br_c1_skip_lmem] = bra_rel(static_cast<int>(c1_after_lmem_idx) - br_c1_skip_lmem - 1, kP0);

    const size_t c1_call_bars_idx = c1.size();
    c1.push_back(nop()); // -> cave3_rest_bars
    const size_t c1_after_bars_idx = c1.size();

    c1.push_back(ldl_32(0, kRegZero, 0xffff6c));
    c1.push_back(isetp_eq_imm(0, 0));
    const int br_c1_skip_regs = static_cast<int>(c1.size());
    c1.push_back(nop()); // @P0 -> c1_finalize_idx

    const size_t c1_call_unif_idx = c1.size();
    c1.push_back(nop()); // -> cave6_rest_uniforms
    const size_t c1_after_unif_idx = c1.size();

    const size_t c1_call_hwregs_idx = c1.size();
    c1.push_back(nop()); // -> cave8_hwframe_restore -> cave5_rest_regs
    const size_t c1_after_hwregs_idx = c1.size();

    // Pre-load per-warp B2R.WARP state into R8 BEFORE restored_slots++ (preserve R12:R13!).
    EmitLoadSlotBase(c1, 6, 9, 10);
    c1.push_back(ldl_32(1, kRegZero, 0xffff74)); // tid
    c1.push_back(shf_r_u32(10, 1, 5));          // warp_id
    c1.push_back(imad_wide_u32(6, 10, 0x160, 6));
    c1.push_back(ld_e_32(8, 6, 0x144));         // R8 = warp_base + 0x104 (B2R.WARP)

    const int c1_finalize_idx = static_cast<int>(c1.size());
    c1[br_c1_skip_regs] = bra_rel(c1_finalize_idx - br_c1_skip_regs - 1, kP0);

    // Finalize restore: clear cta[b].state/entry_dec/warp_mask, BAR.SYNC.TRAP, restored_slots++,
    // exit dead warps cleanly, then R2B.WARP on live warps!
    c1.push_back(ldl_128(0, kRegZero, 0xffff70)); // R0=cta_id, R1=tid, R3=slot_id
    c1.push_back(imad_wide_u32(6, 0, 16, 4));
    c1.push_back(isetp_eq_imm(1, 0));
    c1.push_back(mov_imm(2, 0));
    c1.push_back(st_e_32(6, 0x50, 2, kP0));
    c1.push_back(st_e_32(6, 0x54, 2, kP0));
    c1.push_back(st_e_32(6, 0x5c, 2, kP0));
    c1.push_back(bar_sync_trap());
    c1.push_back(isetp_eq_imm(1, 0));
    c1.push_back(mov_imm(2, 1));
    c1.push_back(redg_add_u32(4, offsetof(Sm120ControlHeader, restored_slots), 2, kP0));

    c1.push_back(ldl_32(0, kRegZero, 0xffff6c)); // preserves R8 (B2R.WARP)
    c1.push_back(isetp_eq_imm(0, 0));
    const int br_c1_dead_exit = static_cast<int>(c1.size());
    c1.push_back(nop()); // @P0 -> c1_dead_dec_exit_idx

    c1.push_back(elect_p0());
    c1.push_back(r2b_warp(kP0, 8));
    c1.push_back(mov_imm(0, 0xffffffffu));
    c1.push_back(redg_add_u32(4, offsetof(Sm120ControlHeader, trap_inflight), 0, kP0));
    const size_t c1_ret_rtt_idx = c1.size();
    c1.push_back(nop()); // -> cave0_done_clear_r2

    const size_t c1_exit_stub_idx = c1.size();
    c1.push_back(exit_inst());
    const uint64_t exit_stub_va = cave_va[1] + c1_exit_stub_idx * 16;

    const size_t c1_dead_dec_exit_idx = c1.size();
    c1[br_c1_dead_exit] = bra_rel(static_cast<int>(c1_dead_dec_exit_idx) - br_c1_dead_exit - 1, kP0);
    c1.push_back(elect_p0());
    c1.push_back(mov_imm(0, 0xffffffffu));
    c1.push_back(redg_add_u32(4, offsetof(Sm120ControlHeader, trap_inflight), 0, kP0));

    const size_t c1_clean_exit_idx = c1.size();
    c1.push_back(mov_imm(8, 0xffffffffu));
    c1.push_back(mov_imm(9, 0));
    c1.push_back(mov_imm(10, 0));
    c1.push_back(mov_imm(11, 0));
    c1.push_back(stl_128(kRegZero, 0xffff90, 8));
    c1.push_back(mov_imm(8, 0));
    c1.push_back(stl_128(kRegZero, 0xffffb0, 8));
    c1.push_back(mov_imm(0, 0xffffffffu));
    c1.push_back(stl_32(kRegZero, 0xfffffc, 0));
    c1.push_back(mov_imm(0, 0));
    c1.push_back(stl_32(kRegZero, 0xffffa0, 0));
    c1.push_back(mov_imm(0, static_cast<uint32_t>(exit_stub_va)));
    c1.push_back(mov_imm(1, static_cast<uint32_t>(exit_stub_va >> 32)));
    c1.push_back(stl_64(kRegZero, 0xffffa8, 0));
    const size_t c1_clean_exit_ret_idx = c1.size();
    c1.push_back(nop()); // -> cave0_done_clear_r2

    // Collateral-trap / wrong-kernel exit from Cave 1:
    // Re-read cmd while trap_inflight > 0; if PreemptStream already switched cmd to 5 or 1,
    // dispatch straight into Cave 0 Evict so this warp can never escape to user mode and
    // miss the 1-shot BAR0 pulse.
    const size_t c1_noop_recheck_idx = c1.size();
    c1[c1_br_wrong_kernel] = bra_rel(static_cast<int>(c1_noop_recheck_idx) -
                                     static_cast<int>(c1_br_wrong_kernel) - 1, kP0);
    c1[c1_br_not_state_b]  = bra_rel(static_cast<int>(c1_noop_recheck_idx) -
                                     static_cast<int>(c1_br_not_state_b) - 1, kP0);
    c1.push_back(ld_e_32(1, 4, 0x0));
    c1.push_back(elect_p0());
    c1.push_back(mov_imm(0, 0xffffffffu));
    c1.push_back(redg_add_u32(4, offsetof(Sm120ControlHeader, trap_inflight), 0, kP0));
    c1.push_back(isetp_eq_imm(1, kCmdMode5Evict));
    const size_t c1_recheck_m5_idx = c1.size();
    c1.push_back(nop()); // @P0 -> cave0_coords_idx
    c1.push_back(isetp_eq_imm(1, kCmdMode1Evict));
    const size_t c1_recheck_m1_idx = c1.size();
    c1.push_back(nop()); // @P0 -> cave0_coords_idx
    const size_t c1_recheck_rtt_idx = c1.size();
    c1.push_back(nop()); // -> cave0_done_clear_r2

    // Re-entrancy-safe command dispatcher (entered from Cave 0 whenever cmd != 0):
    // Any warp already redirected to exit_stub_va (user-mode EXIT) must always take NO-OP RTT,
    // preventing re-entry if a recovery BAR0 pulse or collateral BPT.TRAP hits it before EXIT.
    const size_t c1_dispatch_guard_idx = c1.size();
    c1.push_back(ldl_64(6, kRegZero, 0xffffa8));
    c1.push_back(mov_imm(8, static_cast<uint32_t>(exit_stub_va)));
    c1.push_back(mov_imm(9, static_cast<uint32_t>(exit_stub_va >> 32)));
    c1.push_back(isetp_ne_u64_regs(6, 8));
    const size_t c1_br_exit_stub_noop = c1.size();
    c1.push_back(nop()); // @!P0 -> cave0_done_clear_r2

    c1.push_back(isetp_eq_imm(1, kCmdMode5Restore));
    c1.push_back(bra_rel(static_cast<int>(kC1RestoreEntryIdx) -
                         static_cast<int>(c1.size()) - 1, kP0));
    c1.push_back(isetp_eq_imm(1, kCmdMode1Evict));
    const size_t c1_br_disp_m1 = c1.size();
    c1.push_back(nop()); // @P0 -> cave0_coords_idx
    c1.push_back(isetp_eq_imm(1, kCmdMode5Evict));
    const size_t c1_br_disp_m5 = c1.size();
    c1.push_back(nop()); // @P0 -> cave0_coords_idx
    const size_t c1_br_disp_noop = c1.size();
    c1.push_back(nop()); // -> cave0_done_clear_r2

    // ----------------------------------------------------------------------
    // Build Cave 0 (Trap Dispatcher + 3-Region Zero-Race Boundary + Mode 1/5 Evict)
    // ----------------------------------------------------------------------
    c0.push_back(lop3_tst_imm_p0(2, 0x11));
    const int br_ctxsw = static_cast<int>(c0.size());
    c0.push_back(nop());
    c0.push_back(lop3_and_imm(2, 2, 0xfffffff7U));

    c0.push_back(ldc_u32(4, 0x170));
    c0.push_back(ldc_u32(5, 0x174));
    c0.push_back(lop3_or3_p0(4, 5, kRegZero));
    const int br_unmanaged = static_cast<int>(c0.size());
    c0.push_back(nop());

    c0.push_back(ld_e_32(1, 4, 0x0));
    c0.push_back(isetp_eq_imm(1, 0));
    const int br_cmd0 = static_cast<int>(c0.size());
    c0.push_back(nop());
    c0.push_back(bra_to(cave_va[0] + c0.size() * 16,
                        cave_va[1] + c1_dispatch_guard_idx * 16));

    const int coords_idx = static_cast<int>(c0.size());
    EmitCompute3DCoords(c0, 8, 9, 10);
    c0.push_back(mov_imm(11, 0));
    c0.push_back(stl_128(kRegZero, 0xffff70, 8)); // {cta_id, tid, threads_per_cta, 0}

    // Multi-kernel FIFO stream claim/filter.
    c0.push_back(ldc_64(6, 0x180));
    c0.push_back(mov_imm(2, 0));
    c0.push_back(mov_imm(3, 0));
    c0.push_back(isetp_ne_u64_regs(6, 2));
    const int br_untagged = static_cast<int>(c0.size());
    c0.push_back(nop());
    c0.push_back(ld_e_64(10, 4, offsetof(Sm120ControlHeader, active_kernel_idx)));
    c0.push_back(isetp_ne_u64_regs(10, 2));
    const int br_has_active = static_cast<int>(c0.size());
    c0.push_back(nop());
    c0.push_back(elect_p0()); // elected active lane claims active_kernel_idx
    c0.push_back(st_e_64(4, offsetof(Sm120ControlHeader, active_kernel_idx), 6, kP0));
    const int br_claimed = static_cast<int>(c0.size());
    c0.push_back(nop());
    const int chk_match_idx = static_cast<int>(c0.size());
    c0[br_has_active] = bra_rel(chk_match_idx - br_has_active - 1, kP0);
    c0.push_back(isetp_ne_u64_regs(6, 10));
    c0.push_back(bra_to(cave_va[0] + c0.size() * 16,
                        cave_va[1] + c1_clean_exit_idx * 16, kP0));

    const int boundary_idx = static_cast<int>(c0.size());
    c0[br_untagged] = bra_rel(boundary_idx - br_untagged - 1, kNotP0);
    c0[br_claimed]  = bra_rel(boundary_idx - br_claimed - 1, kPT);

    // Handle cmd == 1 (Mode 1 idempotent early exit) directly with ZERO bar_sync_trap():
    // sibling warps may have already exited at Guardian Slot 49 (BAR.SYNC 0 + EXIT).
    c0.push_back(ld_e_32(1, 4, 0x0));
    c0.push_back(isetp_ne_imm(1, 1));
    const int br_m5_boundary = static_cast<int>(c0.size());
    c0.push_back(nop());

    c0.push_back(ldl_32(8, kRegZero, 0xffff70)); // cta_id
    c0.push_back(ldl_32(9, kRegZero, 0xffff74)); // tid
    c0.push_back(imad_wide_u32(6, 8, 16, 4));    // R6:R7 = u_ctrl + 16*cta_id
    c0.push_back(ld_e_32(2, 6, 0x54));           // entry_dec
    c0.push_back(isetp_eq_imm(9, 0, kP0));       // P0 = (tid == 0)
    c0.push_back(isetp_eq_and_pred(2, 0, kP0, kP0)); // P0 = (tid == 0 && entry_dec == 0)
    c0.push_back(mov_imm(0, kCtaStateReplay));   // 1 (reused for state and redg_add)
    c0.push_back(st_e_32(6, 0x50, 0, kP0));
    c0.push_back(redg_add_u32(4, offsetof(Sm120ControlHeader, mode1_exit_cnt), 0, kP0));
    const int br_clear_bars_m1 = static_cast<int>(c0.size());
    c0.push_back(nop());                         // -> clear_bars_exit_va (no bar_sync_trap!)

    // Direct 4-interval unsigned 64-bit Guardian boundary check for cmd == 5:
    //   Interval 1 [0x000..0x2e0]: pre/at BAR.SYNC 0 -> mark State A (3) or C (2), sync
    //   Interval 2 [0x2f0..0x320]: post-BAR.SYNC 0 -> if entry_dec!=0 escape w/o bar_sync_trap; else sync State B
    //   Interval 3 [0x330..0x410]: restore_path -> if State A escape w/o bar_sync_trap; else mark State C
    //   Interval 4 [0x420..0x4f0]: replay_state_c -> mark State C, sync
    const int m5_boundary_idx = static_cast<int>(c0.size());
    c0[br_m5_boundary] = bra_rel(m5_boundary_idx - br_m5_boundary - 1, kP0);
    c0.push_back(ldl_32(8, kRegZero, 0xffff70)); // cta_id
    c0.push_back(imad_wide_u32(2, 8, 16, 4));    // R2:R3 = u_ctrl + 16*cta_id (keep intact!)
    c0.push_back(ldl_64(6, kRegZero, 0xffffa8)); // TRAP_RETURN_PC
    c0.push_back(ldc_64(8, 0x178));              // kdesc_va
    c0.push_back(ld_e_64(10, 8, offsetof(Sm120KernelDesc, ep_inst_va)));
    c0.push_back(iadd64_sub_regs(6, 6, 10));     // R6:R7 = pc_off

    // Interval 1: pc_off < kGuardianBarOff (strictly before BAR.SYNC 0: no sibling warp can have exited!)
    // Note: if pc_off == kGuardianBarOff, this warp may have just released BAR.SYNC 0 while
    // sibling warps already exited at slot 42 (when entry_dec != 0), so it MUST take Interval 2!
    c0.push_back(isetp_lt_u64_imm(6, kGuardianBarOff));
    const int br_r1 = static_cast<int>(c0.size());
    c0.push_back(nop());

    // Interval 2: kGuardianBarOff <= pc_off < kGuardianRestorePathOff
    c0.push_back(isetp_lt_u64_imm(6, GuardianRestorePathOff()));
    const int br_not_r2 = static_cast<int>(c0.size());
    c0.push_back(nop());
    const int r2_postbar_chk_idx = static_cast<int>(c0.size());
    c0.push_back(ld_e_32(0, 2, 0x54));           // entry_dec
    // Only escape without bar_sync_trap if Guardian decided drain (entry_dec == 2);
    // entry_dec == 4 means a sibling warp inside Cave 0 marked drain and is waiting at bar_sync_trap!
    c0.push_back(isetp_eq_imm(0, 2));
    const int br_escape_postbar = static_cast<int>(c0.size());
    c0.push_back(nop());                         // @P0 -> clear_bars_exit_va
    const int br_postbar_body = static_cast<int>(c0.size());
    c0.push_back(nop());                         // -> post_gate_sync_idx (State B or entry_dec==4)

    // Interval 3: pc_off < kGuardianReplayCIdxOff
    const int chk_r3_idx = static_cast<int>(c0.size());
    c0[br_not_r2] = bra_rel(chk_r3_idx - br_not_r2 - 1, kNotP0);
    c0.push_back(isetp_lt_u64_imm(6, GuardianReplayCIdxOff()));
    const int br_not_r3 = static_cast<int>(c0.size());
    c0.push_back(nop());
    const int chk_state_a_idx = static_cast<int>(c0.size());
    c0.push_back(ld_e_32(0, 4, offsetof(Sm120ControlHeader, is_restore_wave)));
    c0.push_back(ld_e_32(10, 2, 0x50));          // cta[b].state (do NOT clobber R3!)
    c0.push_back(isetp_ne_imm(0, 0, kP0));
    c0.push_back(isetp_eq_and_pred(10, 0, kP0, kP0));
    const int br_escape_state_a = static_cast<int>(c0.size());
    c0.push_back(nop());                         // @P0 -> clear_bars_exit_va
    const int br_r3_mark_c = static_cast<int>(c0.size());
    c0.push_back(nop());                         // -> mark_c_idx

    // Interval 4: pc_off < kGuardianReplayBarOff -> mark_c_idx (escape if entry_dec==2; else set 4 & sync).
    // Interval 5: kGuardianReplayBarOff <= pc_off < kGuardianBytes -> at/post-BAR.SYNC 0 exit check in replay_state_c
    //             (reuses r2_postbar_chk_idx: if entry_dec == 2 escape w/o bar_sync_trap; else sync).
    const int chk_r4_idx = static_cast<int>(c0.size());
    c0[br_not_r3] = bra_rel(chk_r4_idx - br_not_r3 - 1, kNotP0);
    c0.push_back(isetp_lt_u64_imm(6, kGuardianReplayBarOff));
    const int br_r4_mark_c = static_cast<int>(c0.size());
    c0.push_back(nop());                         // @P0 -> mark_c_idx
    c0.push_back(isetp_lt_u64_imm(6, kGuardianBytes));
    c0.push_back(bra_rel(r2_postbar_chk_idx - static_cast<int>(c0.size()) - 1, kP0));
    const int br_not_in_guardian = static_cast<int>(c0.size());
    c0.push_back(nop());                         // -> post_gate_sync_idx (user body)

    // Interval 1 jumps directly to chk_state_a_idx: if (is_restore_wave && state==0) escape w/o bar_sync_trap
    // (sibling warps may have exited at slot 54), else fall into mark_c_idx (if entry_dec==2 escape w/o
    // bar_sync_trap; else write entry_dec=4 and sync at bar_sync_trap).
    c0[br_r1] = bra_rel(chk_state_a_idx - br_r1 - 1, kP0);

    const int mark_c_idx = static_cast<int>(c0.size());
    c0[br_r3_mark_c] = bra_rel(mark_c_idx - br_r3_mark_c - 1, kPT);
    c0[br_r4_mark_c] = bra_rel(mark_c_idx - br_r4_mark_c - 1, kP0);
    c0.push_back(ld_e_32(0, 2, 0x54));           // entry_dec
    c0.push_back(isetp_eq_imm(0, 2));            // Guardian already decided drain -> sibling may have exited!
    c0.push_back(bra_rel(br_escape_postbar - static_cast<int>(c0.size()) - 1, kP0));
    c0.push_back(mov_imm(0, 4));                 // 4 = trap-handler decided State C (all warps alive)
    c0.push_back(st_e_32(2, 0x54, 0));           // cta[b].entry_dec = 4

    const int post_gate_sync_idx = static_cast<int>(c0.size());
    c0[br_postbar_body]    = bra_rel(post_gate_sync_idx - br_postbar_body - 1, kPT);
    c0[br_not_in_guardian] = bra_rel(post_gate_sync_idx - br_not_in_guardian - 1, kPT);
    c0.push_back(bar_sync_trap());

    // Consensus drain check for State C (entry_dec != 0, i.e., 4) vs State B (0).
    c0.push_back(ldl_32(8, kRegZero, 0xffff70)); // cta_id
    c0.push_back(ldl_32(9, kRegZero, 0xffff74)); // tid
    c0.push_back(imad_wide_u32(6, 8, 16, 4));
    c0.push_back(ld_e_32(2, 6, 0x54));           // entry_dec

    c0.push_back(isetp_ne_imm(2, 0));            // State C (entry_dec != 0)?
    const int br_state_b_evict = static_cast<int>(c0.size());
    c0.push_back(nop());

    // State C drained path (cmd == 5 && entry_dec != 0).
    c0.push_back(isetp_eq_imm(9, 0));
    c0.push_back(mov_imm(2, kCtaStateQueued));
    c0.push_back(st_e_32(6, 0x50, 2, kP0));
    c0.push_back(mov_imm(0, 1));
    c0.push_back(redg_add_u32(4, offsetof(Sm120ControlHeader, drained_cnt), 0, kP0));
    const int br_clear_bars_c = static_cast<int>(c0.size());
    c0.push_back(nop());

    // Mode 5 State B Evict: record surviving warp_mask and elect dynamic CTA leader for slot_id allocation.
    const int state_b_idx = static_cast<int>(c0.size());
    c0[br_state_b_evict] = bra_rel(state_b_idx - br_state_b_evict - 1, kNotP0);
    c0.push_back(shf_r_u32(10, 9, 5));                                                      // warp_id
    c0.push_back(shf_l_one(3, 10));                                                         // my_bit = 1u << warp_id
    c0.push_back(elect_p0());                                                               // P0 = elected active lane
    c0.push_back(atomg_or_u32(0, 6, 0x5c, 3, kP0));                                         // @P0 R0 = old warp_mask; mask |= my_bit
    c0.push_back(isetp_eq_and_pred(0, 0, kP0, kP0));                                        // P0 = (elected && old == 0)
    c0.push_back(mov_imm(0, 0));
    c0.push_back(mov_imm(0, 1, kP0));
    c0.push_back(stl_32(kRegZero, 0xffff6c, 0));                                            // [0xffff6c] = is_leader
    c0.push_back(mov_imm(0, 1));
    c0.push_back(atomg_add_u32(11, 4, offsetof(Sm120ControlHeader, evicted_slots), 0, kP0));
    c0.push_back(st_e_32(6, 0x58, 11, kP0));
    c0.push_back(bar_sync_trap());
    c0.push_back(ld_e_32(11, 6, 0x58));
    c0.push_back(stl_32(kRegZero, 0xffff7c, 11));
    c0.push_back(ld_e_32(0, 4, offsetof(Sm120ControlHeader, max_slots)));
    c0.push_back(isetp_lt_u32_regs(11, 0));
    const int br_slot_ok = static_cast<int>(c0.size());
    c0.push_back(nop());
    c0.push_back(mov_imm(0, 1));
    c0.push_back(st_e_32(4, offsetof(Sm120ControlHeader, overflow_err), 0));
    c0.push_back(bra_to(cave_va[0] + c0.size() * 16,
                        cave_va[1] + c1_clean_exit_idx * 16));

    const int slot_ok_idx = static_cast<int>(c0.size());
    c0[br_slot_ok] = bra_rel(slot_ok_idx - br_slot_ok - 1, kP0);

    // Jump Chain: Cave 3 (Bars) -> Cave 4 (Uniforms) -> Cave 8 (SMEM) -> Cave 7 (LMEM) -> Cave 8 (HW Frame) -> Cave 2 (GPRs).
    const size_t c0_call_bars_idx = c0.size();
    c0.push_back(nop());
    const size_t c0_after_bars_idx = c0.size();

    const size_t c0_call_unif_idx = c0.size();
    c0.push_back(nop());
    const size_t c0_after_unif_idx = c0.size();

    const size_t c0_call_smem_idx = c0.size();
    c0.push_back(nop());
    const size_t c0_after_smem_idx = c0.size();

    const size_t c0_call_lmem_idx = c0.size();
    c0.push_back(nop());
    const size_t c0_after_lmem_idx = c0.size();

    const size_t c0_call_hwregs_idx = c0.size();
    c0.push_back(nop());
    const size_t c0_after_hwregs_idx = c0.size();

    // Finalize Evict: BAR.SYNC.TRAP -> cta[b].state = 5 -> clean exit!
    c0.push_back(bar_sync_trap());
    c0.push_back(ldl_32(8, kRegZero, 0xffff70));
    c0.push_back(ldl_32(9, kRegZero, 0xffff6c));
    c0.push_back(imad_wide_u32(6, 8, 16, 4));
    c0.push_back(isetp_ne_imm(9, 0));
    c0.push_back(mov_imm(2, kCtaStateSaved));
    c0.push_back(st_e_32(6, 0x50, 2, kP0));
    c0.push_back(bra_to(cave_va[0] + c0.size() * 16,
                        cave_va[1] + c1_clean_exit_idx * 16));

    const size_t c0_done_clear_r2_idx = c0.size();
    c0[br_cmd0] = bra_rel(static_cast<int>(c0_done_clear_r2_idx) - br_cmd0 - 1, kP0);
    c0.push_back(mov_imm(2, 0));

    const size_t c0_done_ctxsw_idx = c0.size();
    c0[br_ctxsw]     = bra_rel(static_cast<int>(c0_done_ctxsw_idx) - br_ctxsw - 1, kP0);
    c0[br_unmanaged] = bra_rel(static_cast<int>(c0_done_ctxsw_idx) - br_unmanaged - 1, kNotP0);
    c0.push_back(mov_imm(1, 0xffff80u));
    c0.push_back(mov_imm(3, 0));
    c0.push_back(iadd_imm(12, 12, 0x10u));
    c0.push_back(ret_r12());

    // ----------------------------------------------------------------------
    // Build Caves 2..8 and wire inter-cave branches
    // ----------------------------------------------------------------------
    Cave3Layout c3 = BuildNamedBarriersCave(cave_va[3],
                                            cave_va[0] + c0_after_bars_idx * 16,
                                            cave_va[1] + c1_after_bars_idx * 16,
                                            cave_va[1] + c1_clean_exit_idx * 16);
    std::vector<Ins> c4 = BuildUniformCave(/*is_save=*/true, cave_va[4],
                                           cave_va[0] + c0_after_unif_idx * 16);
    std::vector<Ins> c2 = BuildRegCascadeCave(/*is_save=*/true, cave_va[2],
                                              cave_va[0] + c0_after_hwregs_idx * 16);
    std::vector<Ins> c5 = BuildRegCascadeCave(/*is_save=*/false, cave_va[5],
                                              cave_va[1] + c1_after_hwregs_idx * 16);
    std::vector<Ins> c6 = BuildUniformCave(/*is_save=*/false, cave_va[6],
                                           cave_va[1] + c1_after_unif_idx * 16);
    Cave7Layout c7 = BuildLmemCave(cave_va[7],
                                   cave_va[0] + c0_after_lmem_idx * 16,
                                   cave_va[1] + c1_after_lmem_idx * 16);
    Cave8Layout c8 = BuildSmemHwFrameCave(cave_va[8],
                                          cave_va[0] + c0_after_smem_idx * 16,
                                          cave_va[1] + c1_after_smem_idx * 16,
                                          cave_va[2],
                                          cave_va[5]);

    const uint64_t clear_bars_exit_va = cave_va[3] + c3.clear_exit_idx * 16;
    c0[br_escape_postbar] = bra_to(cave_va[0] + br_escape_postbar * 16, clear_bars_exit_va, kP0);
    c0[br_escape_state_a] = bra_to(cave_va[0] + br_escape_state_a * 16, clear_bars_exit_va, kP0);
    c0[br_clear_bars_c]   = bra_to(cave_va[0] + br_clear_bars_c * 16,   clear_bars_exit_va);
    c0[br_clear_bars_m1]  = bra_to(cave_va[0] + br_clear_bars_m1 * 16,  clear_bars_exit_va);

    c0[c0_call_bars_idx]   = bra_to(cave_va[0] + c0_call_bars_idx * 16,   cave_va[3] + c3.save_idx * 16);
    c0[c0_call_unif_idx]   = bra_to(cave_va[0] + c0_call_unif_idx * 16,   cave_va[4]);
    c0[c0_call_smem_idx]   = bra_to(cave_va[0] + c0_call_smem_idx * 16,   cave_va[8] + c8.smem_save_idx * 16);
    c0[c0_call_lmem_idx]   = bra_to(cave_va[0] + c0_call_lmem_idx * 16,   cave_va[7] + c7.save_idx * 16);
    c0[c0_call_hwregs_idx] = bra_to(cave_va[0] + c0_call_hwregs_idx * 16, cave_va[8] + c8.hwframe_save_idx * 16);

    c1[c1_recheck_m5_idx]     = bra_to(cave_va[1] + c1_recheck_m5_idx * 16,
                                       cave_va[0] + static_cast<size_t>(coords_idx) * 16, kP0);
    c1[c1_recheck_m1_idx]     = bra_to(cave_va[1] + c1_recheck_m1_idx * 16,
                                       cave_va[0] + static_cast<size_t>(coords_idx) * 16, kP0);
    c1[c1_recheck_rtt_idx]    = bra_to(cave_va[1] + c1_recheck_rtt_idx * 16,
                                       cave_va[0] + c0_done_clear_r2_idx * 16);
    c1[c1_br_exit_stub_noop]  = bra_to(cave_va[1] + c1_br_exit_stub_noop * 16,
                                       cave_va[0] + c0_done_clear_r2_idx * 16, kNotP0);
    c1[c1_br_disp_m1]         = bra_to(cave_va[1] + c1_br_disp_m1 * 16,
                                       cave_va[0] + static_cast<size_t>(coords_idx) * 16, kP0);
    c1[c1_br_disp_m5]         = bra_to(cave_va[1] + c1_br_disp_m5 * 16,
                                       cave_va[0] + static_cast<size_t>(coords_idx) * 16, kP0);
    c1[c1_br_disp_noop]       = bra_to(cave_va[1] + c1_br_disp_noop * 16,
                                       cave_va[0] + c0_done_clear_r2_idx * 16);
    c1[c1_call_smem_idx]   = bra_to(cave_va[1] + c1_call_smem_idx * 16,   cave_va[8] + c8.smem_rest_idx * 16);
    c1[c1_call_lmem_idx]   = bra_to(cave_va[1] + c1_call_lmem_idx * 16,   cave_va[7] + c7.rest_idx * 16);
    c1[c1_call_bars_idx]   = bra_to(cave_va[1] + c1_call_bars_idx * 16,   cave_va[3] + c3.rest_idx * 16);
    c1[c1_call_unif_idx]   = bra_to(cave_va[1] + c1_call_unif_idx * 16,   cave_va[6]);
    c1[c1_call_hwregs_idx] = bra_to(cave_va[1] + c1_call_hwregs_idx * 16, cave_va[8] + c8.hwframe_rest_idx * 16);
    c1[c1_ret_rtt_idx]     = bra_to(cave_va[1] + c1_ret_rtt_idx * 16,     cave_va[0] + c0_done_clear_r2_idx * 16);
    c1[c1_clean_exit_ret_idx] = bra_to(cave_va[1] + c1_clean_exit_ret_idx * 16,
                                       cave_va[0] + c0_done_clear_r2_idx * 16);

    const std::vector<Ins> *bins[9] = {&c0, &c1, &c2, &c3.code, &c4, &c5, &c6, &c7.code, &c8.code};
    for (int i = 0; i < 9; ++i) {
        if (bins[i]->size() > all_caves[cidx[i]].capacity_instrs) {
            XERRO("sm120_trap_engine: cave %d overflow (%zu > %u slots)",
                  i, bins[i]->size(), all_caves[cidx[i]].capacity_instrs);
            return false;
        }
        if (!arena_.WriteCave(cidx[i], *bins[i])) return false;
    }

    if (!arena_.PatchHandlerHook(cave_va[0])) return false;

    // D5-2 diagnostics (K-103): addresses of the patched caves (compare MPS clients).
    XINFO("sm120_trap_engine: pid %d cave VAs %#llx %#llx %#llx %#llx %#llx %#llx %#llx %#llx %#llx",
          static_cast<int>(getpid()),
          (unsigned long long)cave_va[0], (unsigned long long)cave_va[1], (unsigned long long)cave_va[2],
          (unsigned long long)cave_va[3], (unsigned long long)cave_va[4], (unsigned long long)cave_va[5],
          (unsigned long long)cave_va[6], (unsigned long long)cave_va[7], (unsigned long long)cave_va[8]);
    XINFO("sm120_trap_engine: installed static 9-cave engine "
          "(c0=%zu/%u c1=%zu/%u c2=%zu/%u c3=%zu/%u c4=%zu/%u c5=%zu/%u c6=%zu/%u c7=%zu/%u c8=%zu/%u)",
          c0.size(), all_caves[cidx[0]].capacity_instrs,
          c1.size(), all_caves[cidx[1]].capacity_instrs,
          c2.size(), all_caves[cidx[2]].capacity_instrs,
          c3.code.size(), all_caves[cidx[3]].capacity_instrs,
          c4.size(), all_caves[cidx[4]].capacity_instrs,
          c5.size(), all_caves[cidx[5]].capacity_instrs,
          c6.size(), all_caves[cidx[6]].capacity_instrs,
          c7.code.size(), all_caves[cidx[7]].capacity_instrs,
          c8.code.size(), all_caves[cidx[8]].capacity_instrs);
    return true;
}

// ==========================================================================
// Sm120StreamContext (VRAM-Resident Control Plane + High-Priority CE DMA)
// ==========================================================================

namespace
{

constexpr size_t kLayoutStageSlots = 256;
constexpr size_t kLayoutStageBytes = kLayoutStageSlots * 64;

struct ScopedCudaCtx
{
    bool pushed = false;
    explicit ScopedCudaCtx(CUcontext target)
    {
        if (target == nullptr) return;
        CUcontext cur = nullptr;
        if (Driver::CtxGetCurrent(&cur) != CUDA_SUCCESS || cur != target) {
            if (Driver::CtxPushCurrent_v2(target) == CUDA_SUCCESS) {
                pushed = true;
            }
        }
    }
    ~ScopedCudaCtx()
    {
        if (pushed) {
            CUcontext popped = nullptr;
            (void)Driver::CtxPopCurrent_v2(&popped);
        }
    }
};

} // namespace

// ---------------------------------------------------------------------------------------------
// DEF-40 (Phase 3.5): foreign-tenant guard.
// The BAR0 pulse traps the warps of whatever context is resident on the GPU at that instant. A
// context without the XSched trap handler (another user's job, the desktop, any process outside
// XSched) has no handler to return through: its work dies (RTX 5080: a native GEMM process was
// killed with CUDA error 719 / Xid 109 within seconds in 2 of 2 runs; RTX 5060: desktop Xid 31 at
// address 0, Xid 109, once a frozen desktop). Every XSched process on sm_120 therefore installs the
// handler for its contexts (a pulse then returns through the unmanaged-kernel no-op path) and
// registers itself in /dev/shm/xsched-sm120/<pci>.<pid>.<starttime>; a poller lists the processes
// on the GPU through NVML every XSCHED_SM120_FOREIGN_POLL_MS (100) ms and pulses are withheld while
// an unregistered one is present (XSCHED_SM120_FOREIGN_CTX=block, default; =allow opts out).
namespace
{
struct NvmlProcInfo { unsigned int pid; unsigned long long mem; unsigned int gi; unsigned int ci; };
using NvmlDev = void *;

struct Nvml
{
    bool ok = false;
    int (*by_bus)(const char *, NvmlDev *) = nullptr;
    int (*compute)(NvmlDev, unsigned int *, NvmlProcInfo *) = nullptr;
    int (*graphics)(NvmlDev, unsigned int *, NvmlProcInfo *) = nullptr;
    int (*mps)(NvmlDev, unsigned int *, NvmlProcInfo *) = nullptr;   // MPS clients (optional)

    static Nvml &Get()
    {
        static Nvml *n = [] {
            auto *x = new Nvml();
            void *h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
            if (h == nullptr) return x;
            auto init = reinterpret_cast<int (*)()>(dlsym(h, "nvmlInit_v2"));
            x->by_bus = reinterpret_cast<int (*)(const char *, NvmlDev *)>(dlsym(h, "nvmlDeviceGetHandleByPciBusId_v2"));
            x->compute = reinterpret_cast<int (*)(NvmlDev, unsigned int *, NvmlProcInfo *)>(
                dlsym(h, "nvmlDeviceGetComputeRunningProcesses_v3"));
            x->graphics = reinterpret_cast<int (*)(NvmlDev, unsigned int *, NvmlProcInfo *)>(
                dlsym(h, "nvmlDeviceGetGraphicsRunningProcesses_v3"));
            x->mps = reinterpret_cast<int (*)(NvmlDev, unsigned int *, NvmlProcInfo *)>(
                dlsym(h, "nvmlDeviceGetMPSComputeRunningProcesses_v3"));
            x->ok = init && x->by_bus && x->compute && x->graphics && init() == 0;
            return x;
        }();
        return *n;
    }
};

constexpr const char *kTenantDir = "/dev/shm/xsched-sm120";

std::string ProcStartTime(int pid)
{
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/stat", pid);
    FILE *f = fopen(path, "r");
    if (f == nullptr) return "";
    char buf[1024];
    const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = '\0';
    const char *p = strrchr(buf, ')');            // comm may contain spaces
    if (p == nullptr) return "";
    // fields after ')': 3 state ... 22 starttime
    int field = 2;
    for (const char *q = p + 1; *q; ++q) {
        if (*q == ' ') {
            ++field;
            if (field == 22) {
                const char *e = q + 1;
                while (*e && *e != ' ') ++e;
                return std::string(q + 1, e);
            }
        }
    }
    return "";
}

std::string ProcComm(int pid)
{
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/comm", pid);
    FILE *f = fopen(path, "r");
    if (f == nullptr) return "?";
    char buf[64] = {};
    if (fgets(buf, sizeof(buf), f) == nullptr) buf[0] = '\0';
    fclose(f);
    buf[strcspn(buf, "\n")] = '\0';
    return buf;
}

// The MPS server process hosts the shared context of its clients; NVML lists the clients themselves.
bool IsMpsServer(int pid)
{
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/cmdline", pid);
    FILE *f = fopen(path, "r");
    if (f == nullptr) return false;
    char buf[256] = {};
    const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = '\0';
    const char *base = strrchr(buf, '/');
    base = base ? base + 1 : buf;
    return strcmp(base, "nvidia-cuda-mps-server") == 0;
}

std::string TenantFile(const std::string &bus, int pid, const std::string &start)
{
    return std::string(kTenantDir) + "/" + bus + "." + std::to_string(pid) + "." + start;
}

class TenantGuard
{
public:
    /// This process is a client of an MPS server (as of the last process-list check).
    bool SelfMps() const { return self_mps_.load(std::memory_order_relaxed); }

    static TenantGuard &Instance()
    {
        static auto *g = new TenantGuard();   // leaked (DEF-33)
        return *g;
    }

    static bool ForeignAllowed()
    {
        static const bool allow = [] {
            const char *v = getenv("XSCHED_SM120_FOREIGN_CTX");
            return v != nullptr && strcasecmp(v, "allow") == 0;
        }();
        return allow;
    }

    /// 2026-12 (rd_followup K-32): XSCHED_SM120_FOREIGN_CTX=fence keeps Level-3 pulses enabled while
    /// foreign COMPUTE processes are on the GPU, relying on the residency fence (each pulse fires only
    /// right after this context was observed executing on GR, so another context is not resident).
    /// Foreign GRAPHICS processes still withhold pulses (not validated). Requires the fence to be on.
    static bool ForeignFence()
    {
        // Default since 2026-12-03 (rd_followup K-105): unset == fence. `block` restores the DEF-40 behaviour
        // (no pulse while any foreign context is on the GPU); `allow` also pulses next to graphics clients.
        static const bool fence = [] {
            const char *v = getenv("XSCHED_SM120_FOREIGN_CTX");
            const bool want = (v == nullptr || v[0] == '\0' || strcasecmp(v, "fence") == 0);
            return want && GetEnvOption("XSCHED_SM120_RESIDENCY_FENCE", true);
        }();
        return fence;
    }

    /// The poller runs unless both checks (foreign contexts, Level-3 peers) are switched off.
    static bool Enabled() { return !(ForeignAllowed() && PeersAllowed()); }

    /// Register this process as a tenant of `dev` (its handler is installed) and start the poller.
    void Attach(CUdevice dev)
    {
        char bus[32] = {};
        if (Driver::DeviceGetPCIBusId(bus, sizeof(bus), dev) != CUDA_SUCCESS) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto &d = devs_[dev];
        if (!d.bus.empty()) return;
        d.bus = bus;
        for (auto &c : d.bus) c = static_cast<char>(tolower(c));
        int timeout = 0;
        Driver::DeviceGetAttribute(&timeout, CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT, dev);
        d.display = timeout != 0;
        mkdir(kTenantDir, 01777);
        chmod(kTenantDir, 01777);
        const std::string f = TenantFile(d.bus, getpid(), ProcStartTime(getpid()));
        const int fd = open(f.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0644);
        if (fd >= 0) close(fd);
        own_files_.push_back(f);
        static bool hooked = false;
        if (!hooked) {
            hooked = true;
            atexit([] { for (auto &f : TenantGuard::Instance().own_files_) unlink(f.c_str()); });
        }
        if (!Enabled()) return;
        Nvml &n = Nvml::Get();
        if (n.ok) n.by_bus(d.bus.c_str(), &d.nvml);
        if (!poller_) {
            poller_ = true;
            int64_t ms = 100;
            GetEnvInt64("XSCHED_SM120_FOREIGN_POLL_MS", ms);
            std::thread([this, ms] {
                while (true) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(std::max<int64_t>(ms, 10)));
                    PollAll();
                }
            }).detach();
        }
    }

    /// Mark this process as running Level-2/3 queues on `dev` (a "Level-3 peer" for the others).
    void MarkLv3(CUdevice dev)
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = devs_.find(dev);
        if (it == devs_.end() || it->second.marked_lv3) return;
        it->second.marked_lv3 = true;
        it->second.state = 0;        // the peer rule applies from now on: re-poll before the next pulse
        const std::string f = TenantFile(it->second.bus, getpid(), ProcStartTime(getpid())) + ".lv3";
        it->second.lv3_fd = open(f.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
        WriteActivity(it->second);
        own_files_.push_back(f);
    }

    /// DEF-41: this process's trap-managed work went from none to some in flight (+1) or a stream
    /// context became quiescent (-1). The aggregate is published as one byte in the `.lv3` file
    /// ('1' = may have Level-3 work on the GPU, '0' = every Level-3 queue suspended / drained): a peer
    /// may pulse while this process is quiescent (it has no runnable context to time-slice to).
    void AdjustActive(CUdevice dev, int delta)
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = devs_.find(dev);
        if (it == devs_.end()) return;
        Dev &d = it->second;
        const bool before = d.active > 0;
        d.active = std::max(0, d.active + delta);
        if ((d.active > 0) != before) WriteActivity(d);
    }

    static bool PeersAllowed()
    {
        static const bool allow = [] {
            const char *v = getenv("XSCHED_SM120_LV3_PEERS");
            return v != nullptr && strcasecmp(v, "allow") == 0;
        }();
        return allow;
    }

    /// False while a process that is not a registered XSched tenant has a context on `dev`, or (unless
    /// XSCHED_SM120_LV3_PEERS=allow) another process with Level-2/3 queues does. By default the GPU's
    /// process list is queried synchronously right before every pulse (NVML: ~6 us per list on the
    /// RTX 5080, ~50 us on the RTX 5060; tenants are cached for 200 ms), so the window in which a newly
    /// started foreign context can be hit is the few microseconds between this check and the BAR0
    /// write. XSCHED_SM120_FOREIGN_SYNC_CHECK=0 falls back to the poller's cached state.
    bool PulseAllowed(CUdevice dev)
    {
        if (!Enabled()) return true;
        // K-105: in fence mode the residency fence + heartbeat gate keep pulses off other contexts, so the
        // per-pulse NVML query (~30 us, K-46) defaults to the poller's cached state there.
        // As an MPS client the synchronous check stays on: a non-XSched client of our MPS server shares our
        // hardware context, so neither the fence nor the heartbeat gate can keep a pulse off it.
        static const int sync_env = [] {
            const char *v = getenv("XSCHED_SM120_FOREIGN_SYNC_CHECK");
            if (v == nullptr || v[0] == '\0') return -1;
            return GetEnvOption("XSCHED_SM120_FOREIGN_SYNC_CHECK", true) ? 1 : 0;
        }();
        const bool sync_check = sync_env >= 0 ? sync_env == 1
                                              : (!ForeignFence() || self_mps_.load(std::memory_order_relaxed));
        std::string bus;
        NvmlDev nvml = nullptr;
        bool display = false, self_lv3 = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            auto it = devs_.find(dev);
            if (it == devs_.end()) return true;       // not attached (should not happen)
            if (!sync_check && it->second.state != 0) return it->second.state == 1;
            bus = it->second.bus;
            nvml = it->second.nvml;
            display = it->second.display;
            for (auto &kv : devs_) self_lv3 = self_lv3 || kv.second.marked_lv3;
        }
        std::string desc;
        const bool foreign = CheckDevice(bus, nvml, display, self_lv3, &desc);
        Update(dev, foreign, desc);
        return !foreign;
    }

private:
    std::atomic<bool> self_mps_{false};   // this process is a client of an MPS server (last poll)

    struct Dev
    {
        std::string bus;
        NvmlDev nvml = nullptr;
        bool display = false;
        int state = 0;             // 0 unknown, 1 only XSched tenants, 2 foreign present / Level-3 peer
        std::string last_desc;
        int logs = 0;
        bool marked_lv3 = false;
        int peer_logs = 0;
        bool last_peer_only = false;
        int lv3_fd = -1;           // our `.lv3` file (activity byte)
        int active = 0;            // stream contexts with trap-managed work possibly in flight
    };

    static void WriteActivity(const Dev &d)
    {
        if (d.lv3_fd < 0) return;
        const char c = d.active > 0 ? '1' : '0';
        ssize_t r = pwrite(d.lv3_fd, &c, 1, 0);
        (void)r;
    }

    /// '0' in a peer's `.lv3` file: all its Level-3 queues are suspended / drained.
    static bool PeerQuiescent(const std::string &lv3_file)
    {
        const int fd = open(lv3_file.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        char c = '1';
        const ssize_t r = pread(fd, &c, 1, 0);
        close(fd);
        return r == 1 && c == '0';
    }

    struct PidClass
    {
        int cls = 0;               // 0 XSched tenant, 1 foreign, 2 Level-3 peer
        int64_t checked_us = 0;
        std::string lv3_file;      // cls 2: its activity byte, read on every check
    };

    static int64_t MonoUs()
    {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    /// True if a context outside XSched (or a Level-3 peer) is on the GPU; fills `desc`.
    bool CheckDevice(const std::string &bus, NvmlDev nvml, bool display, bool self_lv3, std::string *desc)
    {
        Nvml &n = Nvml::Get();
        if (!n.ok || nvml == nullptr) {
            const bool foreign = display && !ForeignAllowed();   // no process list: conservative on a display GPU
            if (foreign) *desc = "display GPU and NVML unavailable";
            return foreign;
        }
        bool foreign = false;
        unsigned int pids[512];
        unsigned int np = 0;
        NvmlProcInfo info[256];
        std::set<unsigned int> gfx_pids;
        for (auto fn : {n.compute, n.graphics}) {
            unsigned int cnt = 256;
            if (fn(nvml, &cnt, info) == 0) {
                for (unsigned int k = 0; k < cnt && np < 512; ++k) {
                    pids[np++] = info[k].pid;
                    if (fn == n.graphics) gfx_pids.insert(info[k].pid);
                }
            } else if (!ForeignAllowed()) {
                foreign = true;                        // too many processes or an error: block
                *desc = "NVML process query failed";
            }
        }
        // MPS: clients of one MPS server share a single hardware context, so they are never
        // time-sliced against each other and the DEF-41 peer rule does not apply between them
        // (RTX 5080: two Level-3 MPS clients 8/8 runs, ~7,600 pulses each, no Xid; without MPS
        // 14/14 Xid 109). Non-XSched MPS clients remain foreign (a pulse took down the MPS server).
        std::set<unsigned int> mps_pids;
        if (n.mps != nullptr) {
            unsigned int cnt = 256;
            if (n.mps(nvml, &cnt, info) == 0) {
                for (unsigned int k = 0; k < cnt; ++k) mps_pids.insert(info[k].pid);
            }
        }
        const bool self_mps = mps_pids.count(static_cast<unsigned int>(getpid())) != 0;
        self_mps_.store(self_mps, std::memory_order_relaxed);
        const int64_t now = MonoUs();
        std::lock_guard<std::mutex> lk(cache_mu_);
        for (unsigned int k = 0; k < np; ++k) {
            const unsigned int pid = pids[k];
            if (static_cast<int>(pid) == getpid()) continue;
            if (self_mps && IsMpsServer(static_cast<int>(pid))) continue;   // our own shared context
            PidClass &pc = cache_[pid];
            if (pc.checked_us == 0 || now - pc.checked_us > 200000) {
                const std::string st = ProcStartTime(static_cast<int>(pid));
                const std::string tf = st.empty() ? "" : TenantFile(bus, static_cast<int>(pid), st);
                if (tf.empty() || access(tf.c_str(), F_OK) != 0) {
                    pc.cls = 1;
                } else if (access((tf + ".lv3").c_str(), F_OK) == 0) {
                    pc.cls = 2;
                    pc.lv3_file = tf + ".lv3";
                } else {
                    pc.cls = 0;
                }
                pc.checked_us = now;
            }
            const char *why = nullptr;
            // A non-XSched client of our own MPS server runs inside our hardware context: the residency
            // fence cannot tell it apart, so it withholds pulses in fence mode too (K-107: with fence as
            // the default, v39 SYN-mps-lv3 hit Xid 109 CTX SWITCH TIMEOUT on the MPS server).
            const bool same_ctx = self_mps && mps_pids.count(pid) != 0;
            if (pc.cls == 1 && !ForeignAllowed() && !(ForeignFence() && gfx_pids.count(pid) == 0 && !same_ctx)) {
                why = gfx_pids.count(pid) ? " (graphics)" : (same_ctx ? " (client of our MPS server)" : "");
            } else if (pc.cls == 2 && self_lv3 && !PeersAllowed() && !(self_mps && mps_pids.count(pid)) &&
                       !PeerQuiescent(pc.lv3_file)) {
                // Two busy Level-3 processes are two time-sliced contexts: a context switch that
                // arrives while one's warps are in the trap handler times out (Xid 109, DEF-27 class;
                // 14/14 runs with two independent Level-3 processes). The ready gate only covers
                // Level-1 peers that wait for the suspension.
                why = " (Level-3 peer)";
            }
            if (why == nullptr) continue;
            foreign = true;
            if (desc->size() < 160) *desc += (desc->empty() ? "" : ", ") + std::to_string(pid) + " " +
                                             ProcComm(static_cast<int>(pid)) + why;
        }
        if (cache_.size() > 4096) cache_.clear();
        return foreign;
    }

    void Update(CUdevice dev, bool foreign, const std::string &desc)
    {
        std::lock_guard<std::mutex> lk(mu_);
        Dev &d = devs_[dev];
        const int state = foreign ? 2 : 1;
        // A Level-3 peer that is merely active flips with every rotation turn (DEF-41): log those
        // transitions a few times only; contexts outside XSched keep the higher limit.
        const bool peer_only = desc.find("(Level-3 peer)") != std::string::npos &&
                               desc.find(") ") == std::string::npos && desc.find(", ") == std::string::npos;
        const int limit = (peer_only || (!foreign && d.last_peer_only)) ? 3 : 40;
        int &count = (peer_only || (!foreign && d.last_peer_only)) ? d.peer_logs : d.logs;
        if (foreign) d.last_peer_only = peer_only;
        if (state != d.state || (foreign && desc != d.last_desc)) {
            if (d.marked_lv3 && count++ < limit) {
                if (foreign) {
                    XWARN("sm120 DEF-40/41: GPU %s has context(s) outside XSched or active Level-3 processes (%s): "
                          "Level-3 pulses withheld, suspension waits for running kernels "
                          "(XSCHED_SM120_FOREIGN_CTX=allow / XSCHED_SM120_LV3_PEERS=allow to override)",
                          d.bus.c_str(), desc.c_str());
                } else if (d.state == 2) {
                    XINFO("sm120 DEF-40: GPU %s has only XSched tenants again: Level-3 pulses enabled", d.bus.c_str());
                }
            }
            d.last_desc = desc;
        }
        d.state = state;
    }

    void PollAll()
    {
        std::vector<std::tuple<CUdevice, std::string, NvmlDev, bool>> todo;
        bool self_lv3 = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto &kv : devs_) {
                todo.emplace_back(kv.first, kv.second.bus, kv.second.nvml, kv.second.display);
                self_lv3 = self_lv3 || kv.second.marked_lv3;
            }
        }
        for (auto &[dev, bus, nvml, display] : todo) {
            std::string desc;
            const bool foreign = CheckDevice(bus, nvml, display, self_lv3, &desc);
            Update(dev, foreign, desc);
        }
    }

    std::mutex cache_mu_;
    std::map<unsigned int, PidClass> cache_;
    std::mutex mu_;
    std::map<CUdevice, Dev> devs_;
    std::vector<std::string> own_files_;
    bool poller_ = false;
};
/// DEF-38 across processes: one host-wide lock per GPU (flock on /dev/shm/xsched-sm120/<pci>.pulse)
/// taken by the holder of an engine's PulseMutex around PreemptStream() / PrepareRestore(), so that
/// two processes never interleave a cmd write with the other's pulse. Bounded wait
/// (XSCHED_SM120_HOST_PULSE_GATE_MS, 500): a peer stuck while holding it cannot block this process.
class HostPulseLock
{
public:
    static HostPulseLock &Instance()
    {
        static auto *l = new HostPulseLock();   // leaked (DEF-33)
        return *l;
    }

    static bool Enabled()
    {
        static const bool on = GetEnvOption("XSCHED_SM120_HOST_PULSE_GATE", true);
        return on;
    }

    /// Returns the fd that was locked (-1: not locked).
    int Lock(CUdevice dev)
    {
        if (!Enabled()) return -1;
        const int fd = Fd(dev);
        if (fd < 0) return -1;
        static const int64_t limit_ms = [] { int64_t v = 500; GetEnvInt64("XSCHED_SM120_HOST_PULSE_GATE_MS", v); return v; }();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(limit_ms);
        while (flock(fd, LOCK_EX | LOCK_NB) != 0) {
            if (errno != EWOULDBLOCK && errno != EINTR) return -1;
            if (std::chrono::steady_clock::now() >= deadline) {
                static std::atomic<int> warned{0};
                if (warned.fetch_add(1) < 10) {
                    XWARN("sm120_trap_engine: host-wide pulse lock busy for %lld ms (another process's trap "
                          "operation stalled?); proceeding", static_cast<long long>(limit_ms));
                }
                return -1;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        return fd;
    }

    static void Unlock(int fd)
    {
        if (fd >= 0) flock(fd, LOCK_UN);
    }

private:
    int Fd(CUdevice dev)
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = fds_.find(dev);
        if (it != fds_.end()) return it->second;
        char bus[32] = {};
        int fd = -1;
        if (Driver::DeviceGetPCIBusId(bus, sizeof(bus), dev) == CUDA_SUCCESS) {
            std::string b = bus;
            for (auto &c : b) c = static_cast<char>(tolower(c));
            mkdir(kTenantDir, 01777);
            chmod(kTenantDir, 01777);
            const std::string path = std::string(kTenantDir) + "/" + b + ".pulse";
            fd = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
            if (fd >= 0) fchmod(fd, 0666);    // every user's XSched processes share it (umask)
        }
        fds_[dev] = fd;
        return fd;
    }

    std::mutex mu_;
    std::map<CUdevice, int> fds_;
};

struct HostPulseGuard
{
    int fd = -1;
    void Lock(CUdevice dev) { fd = HostPulseLock::Instance().Lock(dev); }
    ~HostPulseGuard() { HostPulseLock::Unlock(fd); }
};
} // namespace

// Recovery pulses fired by PreemptStream() (XSm120RecoveryPulses()).
static std::atomic<uint64_t> g_recovery_pulses{0};
// A3 (K-108): XSCHED_SM120_EVICT_STATS=1 reads the control header once after each confirmed suspension
// (one extra DtoH) and sums how the stream drained: CTAs saved by Mode 5 (evicted), CTAs that exited at
// the Entry Guardian (drained) and Mode 1 exits.
static std::atomic<uint64_t> g_ev_rounds{0}, g_ev_evicted{0}, g_ev_drained{0}, g_ev_mode1{0}, g_ev_nonzero{0};
// Round 2 P1-a: drain-only suspensions (XSm120DrainOnlyRounds).
static std::atomic<uint64_t> g_drain_rounds{0};

static int64_t NowUs()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// XSCHED_SM120_CTX_PULSE_GATE: 1 (default) = serialize trap operations of the context and wait for
// other queues' Mode 5 restores before a pulse; 2 = serialize only (diagnostics); 0 = off.
static int64_t CtxPulseGateMode()
{
    static const int64_t mode = [] {
        int64_t v = 1;
        GetEnvInt64("XSCHED_SM120_CTX_PULSE_GATE", v);
        return v;
    }();
    return mode;
}

bool Sm120TrapEngine::CtxPulseGate()
{
    return CtxPulseGateMode() != 0;
}

void Sm120TrapEngine::RegisterStream(Sm120StreamContext *st)
{
    {
        std::lock_guard<std::mutex> lk(streams_mu_);
        streams_.push_back(st);
        n_streams_.store(streams_.size(), std::memory_order_relaxed);
    }
    int64_t ms = 0;
    if (GetEnvInt64("XSCHED_SM120_WATCHDOG_MS", ms) && ms > 0 && !watchdog_started_.exchange(true)) {
        std::thread([this, ms] { WatchdogLoop(ms); }).detach();   // engines are never destroyed (DEF-33)
    }
}

void Sm120TrapEngine::UnregisterStream(Sm120StreamContext *st)
{
    std::lock_guard<std::mutex> lk(streams_mu_);
    streams_.erase(std::remove(streams_.begin(), streams_.end(), st), streams_.end());
    n_streams_.store(streams_.size(), std::memory_order_relaxed);
}

void Sm120TrapEngine::WaitOtherRestoresLocked(const Sm120StreamContext *self)
{
    if (CtxPulseGateMode() == 2) return;
    std::lock_guard<std::mutex> lk(streams_mu_);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (Sm120StreamContext *st : streams_) {
        if (st == self) continue;
        while (!st->RestoreQuiescent()) {
            if (std::chrono::steady_clock::now() >= deadline) {
                XWARN("sm120_trap_engine: pulse gate timed out waiting for the restore of another queue "
                      "of this context; pulsing anyway");
                return;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
    }
}

static std::atomic<uint64_t> g_arena_idle_releases{0};   // round 2 P2-a: idle lazy-arena backing releases

// R2-35: default OFF. With idle release on, a queue suspended past the idle threshold and resumed while its
// sibling queues suspend / resume right away gave CUDA 719 + Xid 109 (CTX SWITCH TIMEOUT) on the RTX 5060 even
// with the restore-window fix below; with it off the same scenario passes. Suspected: VMM unmap / re-map of an
// arena while other streams of the context have warps in the trap handler. The benefit is small (in vLLM the
// arena is working set, R2-17), so this is opt-in (e.g. XSCHED_SM120_ARENA_IDLE_RELEASE_MS=2000).
static int64_t ArenaIdleReleaseMs()
{
    static const int64_t ms = [] {
        int64_t v = 0;
        GetEnvInt64("XSCHED_SM120_ARENA_IDLE_RELEASE_MS", v);
        return v;
    }();
    return ms;
}

// Round 2 P2-a: the lazy arena only needs physical memory while a suspension of its stream may evict into
// it. A stream that has not been armed for ArenaIdleReleaseMs() and holds no evicted state gives its backing
// back; the next armed suspension re-commits it (EnsureArenaBackedLocked). Caller holds mu_.
size_t Sm120StreamContext::ReleaseIdleArenaLocked(int64_t now_us)
{
    const int64_t idle_ms = ArenaIdleReleaseMs();
    if (idle_ms <= 0 || !arena_lazy_ || arena_mapped_ == 0) return 0;
    if (saved_arena_dev_ != 0 || is_restore_cmd_active_) return 0;      // evicted state may live in it
    // Review fix (R2-35): saved_arena_dev_ is reset when the restore is *enqueued*, before the GPU has run the
    // restore wave that reads the saved frames back. The restore wave runs on this stream, so only release when
    // the stream has no work in flight; a restore also counts as arena use (last_arm_us_ refreshed in
    // PrepareRestore).
    const int64_t last = last_arm_us_.load(std::memory_order_relaxed);
    if (last == 0 || now_us - last < idle_ms * 1000) return 0;
    ScopedCudaCtx guard(ctx_);
    if (last_stream_ != nullptr && Driver::StreamQuery(last_stream_) != CUDA_SUCCESS) return 0;
    const size_t bytes = arena_mapped_;
    ReleaseArenaBackingLocked();
    g_arena_idle_releases.fetch_add(1, std::memory_order_relaxed);
    XDEBG("sm120_arena: released idle lazy arena backing %zu B", bytes);
    return bytes;
}

void Sm120TrapEngine::ReleaseIdleArenas(const Sm120StreamContext *self)
{
    if (ArenaIdleReleaseMs() <= 0) return;
    std::unique_lock<std::mutex> lk(streams_mu_, std::try_to_lock);
    if (!lk.owns_lock()) return;
    const int64_t now = NowUs();
    for (Sm120StreamContext *st : streams_) {
        if (st == self) continue;
        std::unique_lock<std::mutex> sl(st->mu_, std::try_to_lock);
        if (sl.owns_lock()) st->ReleaseIdleArenaLocked(now);
    }
}

void Sm120TrapEngine::WatchdogLoop(int64_t stall_ms)
{
    bool dumped = false;
    while (true) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        bool stalled = false;
        {
            std::unique_lock<std::mutex> lk(streams_mu_, std::try_to_lock);
            if (!lk.owns_lock()) {
                continue;   // checked again in 200 ms (a stuck holder shows up as a stalled stage)
            }
            const int64_t now = NowUs();
            for (Sm120StreamContext *st : streams_) {
                int64_t since = 0;
                if (st->Stage(&since) != 0 && now - since > stall_ms * 1000) stalled = true;
            }
        }
        if (stalled && !dumped) {
            DumpStreams("watchdog: trap operation stalled");
            dumped = true;
        } else if (!stalled) {
            dumped = false;
        }
    }
}

void Sm120TrapEngine::DumpStreams(const char *why)
{
    std::vector<Sm120StreamContext *> copy;
    for (int i = 0; i < 50 && copy.empty(); ++i) {
        std::unique_lock<std::mutex> lk(streams_mu_, std::try_to_lock);
        if (lk.owns_lock()) { copy = streams_; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    XWARN("sm120_dump_streams (%s): %zu stream contexts%s", why, copy.size(),
          copy.empty() ? " (registry busy or empty)" : "");
    // Racy by design: a stuck thread may hold a context's mutex. Contexts are never destroyed while
    // a queue is stuck inside one of them.
    for (size_t i = 0; i < copy.size(); ++i) copy[i]->DiagDump(static_cast<int>(i));
    FLUSH_XLOG();   // the dump is mostly needed when the process is about to be killed
}

static void WaitAtLeastUs(int64_t us);
static std::atomic<uint64_t> g_fence_settles{0};   // pulses delayed by the fence settle (K-77)
static std::atomic<uint64_t> g_fence_resettles{0}; // re-check fence found the context switched out again (K-80)
static std::atomic<uint64_t> g_hb_gates{0};        // pulses released by the heartbeat streak (K-82)
static std::atomic<uint64_t> g_hb_timeouts{0};
static std::atomic<uint64_t> g_settled_restore_fast{0};   // R2-30: suspensions that took the short post-restore settle
static std::atomic<uint64_t> g_restore_cta_clears{0};   // R2-27: conditional CTA-state clears enqueued
static std::atomic<uint64_t> g_starvation_fallbacks{0};   // round 2: head-kernel age starvation guard fallbacks
static std::atomic<uint64_t> g_switched_skips{0};  // round 2 P1-b: pulses skipped by XSCHED_SM120_SWITCHED_DRAIN     // heartbeat streak not seen in time -> fence fallback
static std::atomic<uint64_t> g_arena_maps{0};      // N2: lazy arena backing commits

// K-82: wait until the hold kernel's heartbeat (hold_flag_host_ + 8) has advanced continuously for
// streak_us (no gap longer than kGapUs between observed changes). Returns false on timeout.
bool Sm120TrapEngine::WaitResidentStreak(int64_t streak_us, int64_t timeout_us)
{
    if (hold_flag_host_ == nullptr) return false;
    constexpr int64_t kGapUs = 4;
    const volatile uint64_t *hb =
        reinterpret_cast<const volatile uint64_t *>(reinterpret_cast<const volatile uint8_t *>(hold_flag_host_) + 8);
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    auto last_change = t0, streak_start = t0;
    uint64_t last = *hb;
    bool running = false;
    while (true) {
        const uint64_t v = *hb;
        const auto t = clk::now();
        const auto us = [](clk::duration d) {
            return std::chrono::duration_cast<std::chrono::microseconds>(d).count();
        };
        if (v != last) {
            if (!running || us(t - last_change) > kGapUs) streak_start = t;
            running = true;
            last = v;
            last_change = t;
            if (us(t - streak_start) >= streak_us) return true;
        } else if (running && us(t - last_change) > kGapUs) {
            running = false;
        }
        if (us(t - t0) > timeout_us) return false;
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
    }
}

int64_t Sm120TrapEngine::ResidencyFence(bool allow_skip)
{
    static const bool on = GetEnvOption("XSCHED_SM120_RESIDENCY_FENCE", true);
    if (!on) return -1;
    std::lock_guard<std::mutex> lock(fence_mu_);
    ScopedCudaCtx guard(ctx_);
    if (fence_stream_ == nullptr) {
        int lo = 0, hi = 0;
        Driver::CtxGetStreamPriorityRange(&lo, &hi);
        void *h = nullptr;
        if (Driver::StreamCreateWithPriority(&fence_stream_, CU_STREAM_NON_BLOCKING, hi) != CUDA_SUCCESS ||
            Driver::MemAlloc_v2(&fence_dev_, 256) != CUDA_SUCCESS ||
            Driver::MemHostAlloc(&h, 64, CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS || h == nullptr) {
            XWARN("sm120_trap_engine: residency fence unavailable");
            fence_stream_ = nullptr;
            return -1;
        }
        fence_host_ = static_cast<uint32_t *>(h);
        *fence_host_ = 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    ++*fence_host_;
    // A 4-byte LINEAR copy on purpose: it runs on the GR engine, i.e. only while this context is resident.
    if (Driver::MemcpyHtoDAsync_v2(fence_dev_, fence_host_, sizeof(uint32_t), fence_stream_) != CUDA_SUCCESS ||
        Driver::StreamSynchronize(fence_stream_) != CUDA_SUCCESS) {
        return -1;
    }
    const int64_t waited_us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    // rd_followup K-77 / H-07 (2026-12): a pulse that lands right after this context was switched back in
    // (which is exactly when the fence completes if it had to wait) can corrupt the saved state of
    // cutlass_80 WMMA GEMMs (vLLM decode shapes: ~0.5% of such GEMMs wrong while another context is busy;
    // 0 with a 50 us delay). So if the fence had to wait (>= XSCHED_SM120_FENCE_SETTLE_MIN_US, default
    // 20 us: the context was not resident when the fence was issued), let it run for
    // XSCHED_SM120_FENCE_SETTLE_US (default 50 us; 0 disables) before the pulse. A fence that completes
    // at once (context already resident, e.g. no other busy context) adds nothing.
    static const int64_t settle_us = [] {
        int64_t v = 50;
        GetEnvInt64("XSCHED_SM120_FENCE_SETTLE_US", v);
        return std::max<int64_t>(v, 0);
    }();
    static const int64_t settle_min_us = [] {
        int64_t v = 20;
        GetEnvInt64("XSCHED_SM120_FENCE_SETTLE_MIN_US", v);
        return std::max<int64_t>(v, 0);
    }();
    // Round 2 P1-b (default on since R2-05 / R2-06): the context was switched out when the fence was issued. Pulses then evict
    // CTAs only in ~11% of the rounds (K-112: CTAs that have not started drain at the Guardian anyway), so
    // optionally skip the heartbeat gate and the pulse and let the suspension complete by draining.
    static const bool switched_drain = GetEnvOption("XSCHED_SM120_SWITCHED_DRAIN", true);   // default on (round 2 R2-05/06)
    if (allow_skip && switched_drain && waited_us >= settle_min_us) {
        g_switched_skips.fetch_add(1, std::memory_order_relaxed);
        return kFenceSkipPulse;
    }
    if (settle_us > 0 && waited_us >= settle_min_us) {
        // K-82: preferred - the hold kernel's heartbeat (bumped every few hundred ns while this context
        // runs on GR) shows residency directly: wait for an uninterrupted streak of settle_us, then pulse
        // while the heartbeat is fresh (a switch-out during the streak restarts it).
        static const bool hb_gate = GetEnvOption("XSCHED_SM120_HEARTBEAT_GATE", true);
        if (hb_gate && hold_active_.load(std::memory_order_acquire)) {
            static const int64_t hb_timeout_us = [] {
                int64_t v = 3000;
                GetEnvInt64("XSCHED_SM120_HEARTBEAT_TIMEOUT_US", v);
                return std::max<int64_t>(v, 100);
            }();
            if (WaitResidentStreak(settle_us, hb_timeout_us)) {
                g_fence_settles.fetch_add(1, std::memory_order_relaxed);
                g_hb_gates.fetch_add(1, std::memory_order_relaxed);
                return waited_us;
            }
            g_hb_timeouts.fetch_add(1, std::memory_order_relaxed);
        }
        // K-80 (fallback): the settle widens the window between the residency check and the pulse; if
        // this context is switched out during it (time slice end, a higher-priority graphics context),
        // the pulse would hit the other context (5060 desktop under sustained GL load: Xid 31 on the GL
        // client). So after the settle the fence is repeated once; a fence's own duration is a poor
        // residency signal under graphics load (it always exceeded 20 us there), hence a single round.
        static const bool recheck = GetEnvOption("XSCHED_SM120_FENCE_RECHECK", true);
        for (int round = 0; round < 1; ++round) {
            WaitAtLeastUs(settle_us);
            if (!recheck) {
                g_fence_settles.fetch_add(1, std::memory_order_relaxed);
                break;
            }
            g_fence_settles.fetch_add(1, std::memory_order_relaxed);
            const auto t1 = std::chrono::steady_clock::now();
            ++*fence_host_;
            if (Driver::MemcpyHtoDAsync_v2(fence_dev_, fence_host_, sizeof(uint32_t), fence_stream_) != CUDA_SUCCESS ||
                Driver::StreamSynchronize(fence_stream_) != CUDA_SUCCESS) {
                return -1;
            }
            const int64_t again_us =
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t1).count();
            if (again_us < settle_min_us) break;          // still resident: pulse now
            g_fence_resettles.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return waited_us;
}

uint32_t Sm120TrapEngine::BeginPulseHold()
{
    // K-110: as an MPS client the hold kernel is off by default. It polls host-mapped memory owned by this
    // process; if the process is killed mid-hold, MPS tears that memory down while the kernel still spins in
    // the server's shared context, and the MMU fault takes down every client of the server (A=Level-3,
    // B=Level-1: 7/60 rounds with the hold, 0/15 without). Clients of one MPS server are not time-sliced
    // against each other; the fence + settle + re-check fallback still applies. XSCHED_SM120_PULSE_HOLD
    // set explicitly wins.
    static const int hold_env = [] {
        const char *v = getenv("XSCHED_SM120_PULSE_HOLD");
        if (v == nullptr || v[0] == '\0') return -1;
        return GetEnvOption("XSCHED_SM120_PULSE_HOLD", true) ? 1 : 0;
    }();
    const bool on = hold_env >= 0 ? hold_env == 1 : !TenantGuard::Instance().SelfMps();
    if (!on && hold_env < 0) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) XINFO("sm120_trap_engine: MPS client: pulse hold kernel off (K-110)");
    }
    if (!on || hold_fn_ == nullptr) return 0;
    std::lock_guard<std::mutex> lock(fence_mu_);
    ScopedCudaCtx guard(ctx_);
    if (hold_stream_ == nullptr) {
        int lo = 0, hi = 0;
        Driver::CtxGetStreamPriorityRange(&lo, &hi);
        void *h = nullptr;
        if (Driver::StreamCreateWithPriority(&hold_stream_, CU_STREAM_NON_BLOCKING, hi) != CUDA_SUCCESS ||
            Driver::MemHostAlloc(&h, 64, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS ||
            h == nullptr || Driver::MemHostGetDevicePointer_v2(&hold_flag_dev_, h, 0) != CUDA_SUCCESS) {
            XWARN("sm120_trap_engine: pulse hold unavailable");
            hold_stream_ = nullptr;
            hold_fn_ = nullptr;
            return 0;
        }
        hold_flag_host_ = static_cast<volatile uint32_t *>(h);
        *hold_flag_host_ = 0;
        // R2-36 test knob: start the token (and flag) just below 2^32 to exercise the wraparound quickly.
        int64_t start = 0;
        if (GetEnvInt64("XSCHED_SM120_TEST_HOLD_TOKEN_START", start) && start > 0) {
            hold_token_ = static_cast<uint32_t>(start);
            *hold_flag_host_ = static_cast<uint32_t>(start);
        }
    }
    uint32_t token = ++hold_token_;
    if (token == 0) token = ++hold_token_;   // R2-36: 0 means "no hold" to the callers
    static const uint64_t max_ns = [] {
        int64_t v = 20000;
        GetEnvInt64("XSCHED_SM120_HOLD_MAX_US", v);
        return static_cast<uint64_t>(std::max<int64_t>(v, 100)) * 1000ull;
    }();
    uint64_t max_arg = max_ns;
    void *args[] = {&hold_flag_dev_, &token, &max_arg};
    if (Driver::LaunchKernel(hold_fn_, 1, 1, 1, 32, 1, 1, 0, hold_stream_, args, nullptr) != CUDA_SUCCESS) {
        return 0;
    }
    hold_active_.store(true, std::memory_order_release);
    return token;
}

void Sm120TrapEngine::EndPulseHold(uint32_t token)
{
    if (token == 0 || hold_flag_host_ == nullptr) return;
    hold_active_.store(false, std::memory_order_release);
    __atomic_store_n(hold_flag_host_, token, __ATOMIC_RELEASE);
}

void Sm120StreamContext::SetLv3Active(bool active)
{
    if (!marked_lv3_ && active) return;
    if (lv3_active_.exchange(active) != active) TenantGuard::Instance().AdjustActive(dev_, active ? +1 : -1);
}

void Sm120StreamContext::NoteQuiescent()
{
    SetLv3Active(false);
}

int Sm120StreamContext::Stage(int64_t *since_us) const
{
    if (since_us) *since_us = stage_since_us_.load(std::memory_order_relaxed);
    return stage_.load(std::memory_order_relaxed);
}

// Phase A4 (2026-12): per-stage time accounting of PreemptStream / PrepareRestore. Every stage
// change adds the time spent in the previous stage to a process-wide accumulator (sum, count, max);
// read with XSm120StageStats(). Stage numbers: see PreemptStream / PrepareRestore.
static constexpr int kStageSlots = 64;
static std::atomic<uint64_t> g_stage_ns[kStageSlots];
static std::atomic<uint64_t> g_stage_cnt[kStageSlots];
static std::atomic<uint64_t> g_stage_max_ns[kStageSlots];

static int64_t NowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Phase D (D4-1, 2026-12): the suspend path waits a few tens of microseconds at a time. With the
// default 50 us timer slack, sleep_for(25..30 us) actually sleeps ~75 us or more. Precise waiting
// keeps the same minimum wait and drops the oversleep (spin with yield). XSCHED_SM120_PRECISE_WAIT=0
// restores sleep_for.
static void WaitAtLeastUs(int64_t us)
{
    static const bool precise = GetEnvOption("XSCHED_SM120_PRECISE_WAIT", true);
    if (!precise) {
        std::this_thread::sleep_for(std::chrono::microseconds(us));
        return;
    }
    const int64_t until = NowNs() + us * 1000;
    while (NowNs() < until) std::this_thread::yield();
}

void Sm120StreamContext::SetStage(int stage)
{
    const int64_t now_ns = NowNs();
    const int prev = stage_.load(std::memory_order_relaxed);
    const int64_t prev_ns = stage_since_ns_.load(std::memory_order_relaxed);
    if (prev > 0 && prev < kStageSlots && prev_ns > 0 && now_ns >= prev_ns) {
        const uint64_t d = static_cast<uint64_t>(now_ns - prev_ns);
        g_stage_ns[prev].fetch_add(d, std::memory_order_relaxed);
        g_stage_cnt[prev].fetch_add(1, std::memory_order_relaxed);
        uint64_t m = g_stage_max_ns[prev].load(std::memory_order_relaxed);
        while (d > m && !g_stage_max_ns[prev].compare_exchange_weak(m, d, std::memory_order_relaxed)) {}
    }
    stage_since_ns_.store(now_ns, std::memory_order_relaxed);
    stage_since_us_.store(now_ns / 1000, std::memory_order_relaxed);
    stage_.store(stage, std::memory_order_relaxed);
}

const int kStageSlotsExport = kStageSlots;
uint64_t g_stage_ns_export(int i) { return g_stage_ns[i].load(std::memory_order_relaxed); }
uint64_t g_stage_cnt_export(int i) { return g_stage_cnt[i].load(std::memory_order_relaxed); }
uint64_t g_stage_max_export(int i) { return g_stage_max_ns[i].load(std::memory_order_relaxed); }

void Sm120StreamContext::DiagDump(int idx) const
{
    int64_t since = 0;
    const int stage = Stage(&since);
    ScopedCudaCtx guard(ctx_);
    const CUdeviceptr ctrl = ctrl_dev_;
    const uint32_t cap = std::min<uint32_t>(ctrl_cta_cap_, 65536u);
    const char *uq = "-";
    if (last_stream_ != nullptr) {
        const CUresult q = Driver::StreamQuery(last_stream_);
        uq = (q == CUDA_SUCCESS) ? "idle" : (q == CUDA_ERROR_NOT_READY) ? "busy" : "error";
    }
    const int64_t age_ms = stage ? (NowUs() - since) / 1000 : 0;
    if (ctrl == 0) {
        XWARN("sm120_dump[%d]: stage=%d (%lld ms) stream=%s no control block", idx, stage,
              static_cast<long long>(age_ms), uq);
        return;
    }
    static void *pin = nullptr;
    const size_t bytes = sizeof(Sm120ControlHeader) + static_cast<size_t>(cap) * sizeof(Sm120CtaEntry);
    if (pin == nullptr && Driver::MemHostAlloc(&pin, sizeof(Sm120ControlHeader) + 65536u * sizeof(Sm120CtaEntry),
                                               CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) {
        pin = nullptr;
    }
    CUstream ds = nullptr;
    bool ok = pin != nullptr && Driver::StreamCreate(&ds, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS &&
              Driver::MemcpyDtoHAsync_v2(pin, ctrl, bytes, ds) == CUDA_SUCCESS;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    CUresult q = CUDA_ERROR_NOT_READY;
    while (ok && (q = Driver::StreamQuery(ds)) == CUDA_ERROR_NOT_READY &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    if (!ok || q != CUDA_SUCCESS) {
        XWARN("sm120_dump[%d]: stage=%d (%lld ms) stream=%s ctrl=%#llx: header read %s", idx, stage,
              static_cast<long long>(age_ms), uq, static_cast<unsigned long long>(ctrl),
              ok ? "did not complete within 1 s (copy engine blocked?)" : "could not be issued");
        return;   // the private stream is leaked on purpose: destroying it could block
    }
    Driver::StreamDestroy_v2(ds);
    Sm120ControlHeader hdr{};
    memcpy(&hdr, pin, sizeof(hdr));
    const auto *ent = reinterpret_cast<const Sm120CtaEntry *>(static_cast<uint8_t *>(pin) + sizeof(hdr));
    uint32_t st[8] = {}, dec4 = 0, masked = 0;
    for (uint32_t b = 0; b < cap; ++b) {
        st[std::min(ent[b].state, 7u)]++;
        if (ent[b].entry_dec == 4) ++dec4;
        if (ent[b].warp_mask != 0) ++masked;
    }
    XWARN("sm120_dump[%d]: stage=%d (%lld ms) stream=%s restore_pending=%d | cmd=%u evicted=%u restored=%u "
          "drained=%u m1exit=%u inflight=%u restore_wave=%u active=%llu max_slots=%u ovf=%u | CTA states "
          "0:%u 1:%u 2:%u 3:%u 5:%u other:%u entry_dec=4:%u warp_mask!=0:%u", idx, stage,
          static_cast<long long>(age_ms), uq, restore_pending_.load() ? 1 : 0, hdr.cmd, hdr.evicted_slots,
          hdr.restored_slots, hdr.drained_cnt, hdr.mode1_exit_cnt, hdr.trap_inflight, hdr.is_restore_wave,
          static_cast<unsigned long long>(hdr.active_kernel_idx), hdr.max_slots, hdr.overflow_err,
          st[0], st[1], st[2], st[3], st[5], st[4] + st[6] + st[7], dec4, masked);
}

bool Sm120StreamContext::RestoreQuiescent()
{
    if (!restore_pending_.load(std::memory_order_acquire)) return true;
    std::unique_lock<std::mutex> lock(mu_, std::try_to_lock);
    if (!lock.owns_lock()) return false;
    Sm120ControlHeader hdr{};
    if (!ReadHeaderLocked(&hdr)) return true;
    const uint32_t target = (hdr.max_slots > 0) ? std::min(hdr.evicted_slots, hdr.max_slots) : hdr.evicted_slots;
    const bool done = hdr.trap_inflight == 0u && (hdr.cmd != kCmdMode5Restore || hdr.restored_slots >= target);
    if (done) restore_pending_.store(false, std::memory_order_release);
    return done;
}

Sm120StreamContext::Sm120StreamContext(CUcontext ctx, CUdevice dev,
                                       std::shared_ptr<Sm120TrapEngine> engine)
    : ctx_(ctx), dev_(dev), engine_(std::move(engine))
{
    ScopedCudaCtx guard(ctx_);
    guardian_reg_ = Sm120GuardianRegistry::Instance(ctx_);

    int lp = 0, hp = 0;
    if (Driver::CtxGetStreamPriorityRange(&lp, &hp) == CUDA_SUCCESS) {
        if (Driver::StreamCreateWithPriority(&ctrl_op_stream_, CU_STREAM_NON_BLOCKING, hp) != CUDA_SUCCESS) {
            Driver::StreamCreate(&ctrl_op_stream_, CU_STREAM_NON_BLOCKING);
        }
    } else {
        Driver::StreamCreate(&ctrl_op_stream_, CU_STREAM_NON_BLOCKING);
    }

    void *hdr_pin = nullptr;
    if (Driver::MemHostAlloc(&hdr_pin, 128, CU_MEMHOSTALLOC_PORTABLE) == CUDA_SUCCESS && hdr_pin) {
        memset(hdr_pin, 0, 128);
        ctrl_host_ = reinterpret_cast<Sm120ControlHeader *>(hdr_pin);
    }

    void *ms = nullptr;
    if (Driver::MemHostAlloc(&ms, 8u * kGateMirrorEntries, CU_MEMHOSTALLOC_PORTABLE) == CUDA_SUCCESS && ms) {
        mirror_stage_ = static_cast<uint32_t *>(ms);
    }

    void *ws = nullptr;
    if (Driver::MemHostAlloc(&ws, kWStageSlots * kWStageSlot, CU_MEMHOSTALLOC_PORTABLE) == CUDA_SUCCESS && ws) {
        memset(ws, 0, kWStageSlots * kWStageSlot);
        wstage_ = static_cast<uint8_t *>(ws);
    }

    void *stage = nullptr;
    if (Driver::MemHostAlloc(&stage, kLayoutStageBytes, CU_MEMHOSTALLOC_PORTABLE) == CUDA_SUCCESS && stage) {
        memset(stage, 0, kLayoutStageBytes);
        layout_stage_ = reinterpret_cast<uint8_t *>(stage);
    }

    EnsureControlCapacity(65536);
    if (engine_) engine_->RegisterStream(this);
    // DEF-40: every XSched queue's context gets the trap handler (pulses from other XSched processes
    // then return through its unmanaged-kernel path) and the process registers as a tenant.
    static const bool tenant_handler = GetEnvOption("XSCHED_SM120_TENANT_HANDLER", true);
    if (engine_ && tenant_handler && (engine_->IsReady() || engine_->Init())) TenantGuard::Instance().Attach(dev_);
}

Sm120StreamContext::~Sm120StreamContext()
{
    batch::Forget(this);   // D3: drop a deferred preemption (waits for a batch in progress)
    if (engine_) engine_->UnregisterStream(this);
    CUcontext cur = nullptr;
    if (Driver::CtxGetCurrent(&cur) == CUDA_ERROR_DEINITIALIZED) {
        return;
    }
    ScopedCudaCtx guard(ctx_);
    if (ctrl_op_stream_ != nullptr) {
        (void)Driver::StreamSynchronize(ctrl_op_stream_);
        Driver::StreamDestroy_v2(ctrl_op_stream_);
        ctrl_op_stream_ = nullptr;
    }
    for (CUdeviceptr old_arena : retired_arenas_) {
        if (old_arena != 0) Driver::MemFree_v2(old_arena);
    }
    retired_arenas_.clear();
    retired_bytes_ = 0;
    if (arena_dev_ != 0 && arena_lazy_) {
        ReleaseArenaBackingLocked();
        Driver::MemAddressFree(arena_dev_, arena_bytes_);
        arena_dev_ = 0;
        arena_bytes_ = 0;
    } else if (arena_dev_ != 0) {
        Driver::MemFree_v2(arena_dev_);
        arena_dev_ = 0;
        arena_bytes_ = 0;
    }
    // retired_ctrls_ hold allocation bases; the live allocation starts kGateMirrorBytes before ctrl_dev_.
    for (CUdeviceptr old_ctrl : retired_ctrls_) {
        if (old_ctrl != 0) Driver::MemFree_v2(old_ctrl);
    }
    retired_ctrls_.clear();
    if (ctrl_dev_ != 0) {
        Driver::MemFree_v2(ctrl_dev_ - kGateMirrorBytes);
        ctrl_dev_ = 0;
    }
    if (ctrl_host_ != nullptr) {
        Driver::MemFreeHost(ctrl_host_);
        ctrl_host_ = nullptr;
    }
    if (layout_stage_ != nullptr) {
        Driver::MemFreeHost(layout_stage_);
        layout_stage_ = nullptr;
    }
    if (mirror_stage_ != nullptr) {
        Driver::MemFreeHost(mirror_stage_);
        mirror_stage_ = nullptr;
    }
    if (wstage_ != nullptr) {
        Driver::MemFreeHost(wstage_);
        wstage_ = nullptr;
    }
}

bool Sm120StreamContext::ReadHeaderLocked(Sm120ControlHeader *out) const
{
    if (!out || ctrl_dev_ == 0 || ctrl_host_ == nullptr || ctrl_op_stream_ == nullptr) return false;
    ScopedCudaCtx guard(ctx_);
    if (Driver::MemcpyDtoHAsync_v2(ctrl_host_, ctrl_dev_, sizeof(Sm120ControlHeader), ctrl_op_stream_) != CUDA_SUCCESS) {
        return false;
    }
    if (Driver::StreamSynchronize(ctrl_op_stream_) != CUDA_SUCCESS) return false;
    memcpy(out, ctrl_host_, sizeof(Sm120ControlHeader));
    static const bool check_mirror = GetEnvOption("XSCHED_SM120_GATE_MIRROR_CHECK", false);
    if (check_mirror) {
        // DEBUG: every gate mirror line must equal {cmd, is_restore_wave} of the primary header.
        static thread_local std::vector<uint32_t> buf(kGateMirrorBytes / 4);
        if (Driver::MemcpyDtoH_v2(buf.data(), ctrl_dev_ - kGateMirrorBytes, kGateMirrorBytes) == CUDA_SUCCESS) {
            int bad = 0, first = -1;
            for (uint32_t i = 0; i < kGateMirrorEntries; ++i) {
                const uint32_t c = buf[i * (kGateMirrorStride / 4)], r = buf[i * (kGateMirrorStride / 4) + 1];
                if (c != out->cmd || r != out->is_restore_wave) { if (first < 0) first = static_cast<int>(i); ++bad; }
            }
            if (bad) {
                const uint32_t i = static_cast<uint32_t>(first);
                XWARN("sm120_gate_mirror MISMATCH: %d lines, first line %u = {cmd %u, rw %u} vs header {cmd %u, rw %u}",
                      bad, i, buf[i * 32], buf[i * 32 + 1], out->cmd, out->is_restore_wave);
            }
        }
    }
    return true;
}

bool Sm120StreamContext::WriteHeaderSliceLocked(size_t offset, const void *src, size_t bytes)
{
    if (!src || ctrl_dev_ == 0 || ctrl_host_ == nullptr || ctrl_op_stream_ == nullptr) return false;
    if (offset + bytes > sizeof(Sm120ControlHeader)) return false;
    ScopedCudaCtx guard(ctx_);
    uint8_t *dst_pin = reinterpret_cast<uint8_t *>(ctrl_host_) + offset;
    memcpy(dst_pin, src, bytes);
    if (!CtrlWriteAsync(ctrl_dev_ + offset, dst_pin, bytes)) {
        return false;
    }
    return Driver::StreamSynchronize(ctrl_op_stream_) == CUDA_SUCCESS;
}

static const void *ZeroPinned();

// Phase D (2026-12): see CtrlWriteAsync in the header. Two rows always take the copy-engine path
// (measured on 580.95.05 / 595.99.02 for row pitches 128 B .. 64 MB); one row or a linear copy
// <= 16 KB waits until this context is resident on GR. XSCHED_SM120_CE_2ROW=0 restores linear copies.
bool Sm120StreamContext::CtrlWriteAsync(CUdeviceptr dst, const void *src, size_t bytes)
{
    static const bool two_row = GetEnvOption("XSCHED_SM120_CE_2ROW", true);
    const bool zero_src = (src == ZeroPinned() && src != nullptr);
    const size_t max_bytes = zero_src ? kCtrlScratchBytes : kWStageSlot / 2;
    if (!two_row || bytes == 0 || bytes > max_bytes || bytes >= kCeLinearMinBytes || ctrl_scratch_dev_ == 0 ||
        dst + bytes > ctrl_scratch_dev_ || (!zero_src && wstage_ == nullptr)) {
        return Driver::MemcpyHtoDAsync_v2(dst, src, bytes, ctrl_op_stream_) == CUDA_SUCCESS;
    }
    const void *host = src;
    if (!zero_src) {
        // The slot must stay untouched until the copy executes: every caller synchronizes
        // ctrl_op_stream_ after at most a handful of writes, far fewer than kWStageSlots.
        uint8_t *slot = wstage_ + static_cast<size_t>(wstage_cursor_++ % kWStageSlots) * kWStageSlot;
        memcpy(slot, src, bytes);
        host = slot;
    }
    CUDA_MEMCPY2D c = {};
    c.srcMemoryType = CU_MEMORYTYPE_HOST;
    c.srcHost = host;
    c.srcPitch = bytes;                         // row 1 reads the next `bytes` of the slot / zero page
    c.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    c.dstDevice = dst;
    c.dstPitch = static_cast<size_t>(ctrl_scratch_dev_ - dst);   // row 1 lands in the scratch tail
    c.WidthInBytes = bytes;
    c.Height = 2;
    return Driver::Memcpy2DAsync_v2(&c, ctrl_op_stream_) == CUDA_SUCCESS;
}

bool Sm120StreamContext::EnsureControlCapacity(uint32_t num_ctas)
{
    const uint32_t needed_ctas = std::max(num_ctas, 65536u);
    if (ctrl_dev_ != 0 && needed_ctas <= ctrl_cta_cap_) return true;

    ScopedCudaCtx guard(ctx_);
    // If growing u_control after kernels have already been queued on last_stream_,
    // wait for the stream so no in-flight kernel references the retired ctrl_dev_.
    if (ctrl_dev_ != 0 && last_stream_ != nullptr) {
        (void)Driver::StreamSynchronize(last_stream_);
    }

    // Layout: [gate mirror: kGateMirrorEntries x 128 B][Sm120ControlHeader][CtaEntry x needed_ctas];
    // ctrl_dev_ (u_control) points at the header, the mirror sits at negative offsets from it.
    const size_t data_bytes = AlignUpSize(kGateMirrorBytes + sizeof(Sm120ControlHeader) +
                                          static_cast<size_t>(needed_ctas) * sizeof(Sm120CtaEntry),
                                          4096ULL);
    const size_t new_bytes = data_bytes + kCtrlScratchBytes;   // + scratch tail for 2-row CE writes
    CUdeviceptr new_base = 0;
    if (Driver::MemAlloc_v2(&new_base, new_bytes) != CUDA_SUCCESS || new_base == 0) {
        return false;
    }
    const CUdeviceptr new_dev = new_base + kGateMirrorBytes;
    if (ctrl_op_stream_ != nullptr) {
        Driver::MemsetD8Async(new_base, 0, new_bytes, ctrl_op_stream_);
        if (ctrl_dev_ != 0) {
            const size_t copy_bytes = kGateMirrorBytes + sizeof(Sm120ControlHeader) +
                                      static_cast<size_t>(ctrl_cta_cap_) * sizeof(Sm120CtaEntry);
            Driver::MemcpyDtoDAsync_v2(new_base, ctrl_dev_ - kGateMirrorBytes, copy_bytes, ctrl_op_stream_);
            retired_ctrls_.push_back(ctrl_dev_ - kGateMirrorBytes);
        }
        Driver::MemsetD32Async(new_dev + offsetof(Sm120ControlHeader, max_ctas),
                               needed_ctas, 1, ctrl_op_stream_);
        Driver::StreamSynchronize(ctrl_op_stream_);
    } else {
        Driver::MemsetD8_v2(new_base, 0, new_bytes);
        if (ctrl_dev_ != 0) {
            const size_t copy_bytes = kGateMirrorBytes + sizeof(Sm120ControlHeader) +
                                      static_cast<size_t>(ctrl_cta_cap_) * sizeof(Sm120CtaEntry);
            Driver::MemcpyDtoD_v2(new_base, ctrl_dev_ - kGateMirrorBytes, copy_bytes);
            retired_ctrls_.push_back(ctrl_dev_ - kGateMirrorBytes);
        }
        Driver::MemsetD32_v2(new_dev + offsetof(Sm120ControlHeader, max_ctas), needed_ctas, 1);
    }

    ctrl_dev_ = new_dev;
    ctrl_scratch_dev_ = new_base + data_bytes;
    ctrl_bytes_ = new_bytes;
    ctrl_cta_cap_ = needed_ctas;
    if (ctrl_host_ != nullptr) ctrl_host_->max_ctas = needed_ctas;
    return true;
}

// N2 (2026-12, rd_followup K-64 / K-92 / K-96): XSCHED_SM120_ARENA_LAZY (default 1) reserves the arena's virtual range
// once (stable VA for layouts, the kernel->arena map and the handler) and backs it with physical memory
// only when a suspension is armed (EnsureArenaBackedLocked). Until the first suspension no arena memory
// is committed, e.g. during vLLM's start-up profiling that sizes the KV cache from free memory.
static bool ArenaLazy()
{
    // Default on since 2026-12-03 (rd_followup K-96: quick regression 133 / 133, vLLM KV budget restored).
    static const bool v = GetEnvOption("XSCHED_SM120_ARENA_LAZY", true);
    return v;
}

static size_t ArenaGranularity(CUdevice dev)
{
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t g = 0;
    if (Driver::MemGetAllocationGranularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) {
        g = 2ULL << 20;
    }
    return g;
}

bool Sm120StreamContext::EnsureArenaBackedLocked()
{
    if (!arena_lazy_ || arena_dev_ == 0) return true;
    const size_t gran = ArenaGranularity(dev_);
    const size_t need = AlignUpSize(arena_need_, gran);
    if (need <= arena_mapped_) return true;
    if (need > arena_bytes_) return false;
    ScopedCudaCtx guard(ctx_);
    const size_t size = need - arena_mapped_;
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev_;
    CUmemGenericAllocationHandle h = 0;
    if (Driver::MemCreate(&h, size, &prop, 0) != CUDA_SUCCESS) return false;
    if (Driver::MemMap(arena_dev_ + arena_mapped_, size, 0, h, 0) != CUDA_SUCCESS) {
        Driver::MemRelease(h);
        return false;
    }
    CUmemAccessDesc acc = {};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (Driver::MemSetAccess(arena_dev_ + arena_mapped_, size, &acc, 1) != CUDA_SUCCESS) {
        Driver::MemUnmap(arena_dev_ + arena_mapped_, size);
        Driver::MemRelease(h);
        return false;
    }
    arena_chunks_.emplace_back(h, size);
    arena_mapped_ = need;
    g_arena_maps.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void Sm120StreamContext::ReleaseArenaBackingLocked()
{
    size_t off = 0;
    for (auto &c : arena_chunks_) {
        Driver::MemUnmap(arena_dev_ + off, c.second);
        Driver::MemRelease(c.first);
        off += c.second;
    }
    arena_chunks_.clear();
    arena_mapped_ = 0;
}

bool Sm120StreamContext::EnsureArenaPool(size_t required_bytes)
{
    if (required_bytes > window_max_required_) window_max_required_ = required_bytes;
    if (required_bytes == 0) return true;
    if (ArenaLazy()) {
        if (required_bytes > arena_need_) arena_need_ = required_bytes;
        if (arena_dev_ != 0) return arena_lazy_ && required_bytes <= arena_bytes_;
        static const size_t reserve = [] {
            int64_t gb = 32;
            GetEnvInt64("XSCHED_SM120_ARENA_RESERVE_GB", gb);
            return static_cast<size_t>(std::max<int64_t>(gb, 1)) << 30;
        }();
        if (required_bytes > reserve) return false;
        CUdeviceptr va = 0;
        if (Driver::MemAddressReserve(&va, reserve, ArenaGranularity(dev_), 0, 0) != CUDA_SUCCESS || va == 0) {
            return false;
        }
        arena_dev_ = va;
        arena_bytes_ = reserve;
        arena_lazy_ = true;
        return true;
    }
    if (arena_dev_ != 0 && required_bytes <= arena_bytes_) return true;

    const size_t alloc_bytes = AlignUpSize(required_bytes, 65536ULL);
    CUdeviceptr new_arena = 0;
    if (Driver::MemAlloc_v2(&new_arena, alloc_bytes) != CUDA_SUCCESS || !new_arena) {
        return false;
    }
    if (arena_dev_ != 0) {
        retired_arenas_.push_back(arena_dev_);
        retired_bytes_ += arena_bytes_;
    }
    arena_dev_ = new_arena;
    arena_bytes_ = alloc_bytes;
    return true;
}

// N2 (2026-12, rd_followup K-64): device memory held by this stream context.
void Sm120StreamContext::MemUsage(size_t *ctrl, size_t *arena, size_t *retired) const
{
    std::lock_guard<std::mutex> lock(mu_);
    if (ctrl) *ctrl += ctrl_bytes_;
    if (arena) *arena += arena_lazy_ ? arena_mapped_ : arena_bytes_;
    if (retired) *retired += retired_bytes_;
}

void Sm120TrapEngine::AddMemUsage(size_t *ctrl, size_t *arena, size_t *retired, size_t *streams)
{
    std::lock_guard<std::mutex> lk(streams_mu_);
    for (Sm120StreamContext *st : streams_) {
        st->MemUsage(ctrl, arena, retired);
        if (streams) ++*streams;
    }
}

void Sm120TrapEngine::DebugStaleCtaStates(uint64_t *stale, uint64_t *scanned, uint64_t *busy_streams)
{
    std::lock_guard<std::mutex> lk(streams_mu_);
    for (Sm120StreamContext *st : streams_) {
        if (!st->DebugStaleCtaStates(stale, scanned) && busy_streams) ++*busy_streams;
    }
}

bool Sm120StreamContext::DebugStaleCtaStates(uint64_t *stale, uint64_t *scanned)
{
    uint32_t count = 0;
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (ctrl_dev_ == 0 || last_stream_ == nullptr) return true;
        if (Driver::StreamQuery(last_stream_) != CUDA_SUCCESS) return true;      // busy: not checked
        Sm120ControlHeader hdr{};
        ScopedCudaCtx guard(ctx_);
        if (!ReadHeaderLocked(&hdr)) return true;
        if (hdr.cmd != 0 || hdr.is_restore_wave != 0) return true;   // suspended / in a round: not checked
        count = static_cast<uint32_t>(std::min(dirty_ctas_, ctrl_cta_cap_));
    }
    std::vector<Sm120CtaEntry> e;
    if (!ReadCtaEntries(e, count)) return false;
    for (const auto &x : e) {
        if (x.state != 0 || x.entry_dec != 0) ++*stale;
    }
    *scanned += e.size();
    return true;
}

uint64_t Sm120StreamContext::LaunchSeq() const
{
    std::lock_guard<std::mutex> lock(mu_);
    return launch_seq_;
}

size_t Sm120StreamContext::TrimArenas(uint64_t seq_before_sync)
{
    static const bool enabled = GetEnvOption("XSCHED_SM120_ARENA_TRIM", true);
    if (!enabled) return 0;
    std::lock_guard<std::mutex> lock(mu_);
    // Something was launched after the synchronization started (it may use the current arena), or
    // an evicted kernel's state still lives in an arena: nothing is safe to free.
    if (launch_seq_ != seq_before_sync || saved_arena_dev_ != 0 || is_restore_cmd_active_) return 0;
    size_t freed = ReleaseIdleArenaLocked(NowUs());   // round 2 P2-a
    if (!retired_arenas_.empty()) {
        ScopedCudaCtx guard(ctx_);
        for (CUdeviceptr old_arena : retired_arenas_) {
            if (old_arena != 0 && Driver::MemFree_v2(old_arena) == CUDA_SUCCESS) freed += 1;
        }
        retired_arenas_.clear();
        retired_bytes_ = 0;
    }
    constexpr uint32_t kWindowSyncs = 64;
    static const size_t kMinTrimBytes = []() {
        int64_t mb = 64;
        GetEnvInt64("XSCHED_SM120_ARENA_TRIM_MIN_MB", mb);
        return static_cast<size_t>(mb < 0 ? 0 : mb) << 20;
    }();
    if (++window_syncs_ >= kWindowSyncs) {
        if (arena_lazy_) {
            // Lazy arena: keep the reservation (stable VA), release the physical backing if it is
            // oversized for the recent window; it is re-committed at the next armed suspension.
            if (arena_mapped_ > kMinTrimBytes && arena_mapped_ > 2 * window_max_required_) {
                ScopedCudaCtx guard(ctx_);
                freed += arena_mapped_;
                XINFO("sm120_arena: released lazy arena backing %zu B (window max requirement %zu B)",
                      arena_mapped_, window_max_required_);
                ReleaseArenaBackingLocked();
                arena_need_ = window_max_required_;
            }
            window_syncs_ = 0;
            window_max_required_ = 0;
            return freed;
        }
        if (arena_dev_ != 0 && arena_bytes_ > kMinTrimBytes && arena_bytes_ > 2 * window_max_required_) {
            ScopedCudaCtx guard(ctx_);
            if (Driver::MemFree_v2(arena_dev_) == CUDA_SUCCESS) {
                XINFO("sm120_arena: trimmed idle arena %zu B (window max requirement %zu B)",
                      arena_bytes_, window_max_required_);
                freed += arena_bytes_;
                arena_dev_ = 0;
                arena_bytes_ = 0;
            }
        }
        window_syncs_ = 0;
        window_max_required_ = 0;
    }
    if (freed) kernel_arena_map_.clear();   // no launched kernel can still reference a freed arena
    return freed;
}

namespace
{
// Functions whose debugger-params window currently holds a non-zero (Mode 5) value. Written only
// by PrepareLaunch(); ClearDebuggerParams() skips the driver call for every other function
// (never instrumented, or already cleared). Both callers hold the context's LaunchMutex, so an
// LP Mode 5 launch cannot interleave between a clear and the following pass-through launch.
// g_params_set maps each such CUfunction to the launch handle it was launched with (CUkernel or
// CUfunction as passed to cuLaunchKernel); g_orig_cnt counts entries per launch handle so that
// pass-through launches can decide without resolving the CUfunction (MaybeParamsSet()).
std::mutex g_params_mtx;
std::unordered_map<CUfunction, const void *> g_params_set;
std::unordered_map<const void *, int> g_orig_cnt;
std::atomic<size_t> g_params_cnt{0};
} // namespace

void Sm120StreamContext::ClearDebuggerParams(CUfunction func)
{
    static const bool always = GetEnvOption("XSCHED_SM120_ALWAYS_CLEAR_PARAMS", false);
    if (!always) {
        std::lock_guard<std::mutex> lk(g_params_mtx);
        auto it = g_params_set.find(func);
        if (it == g_params_set.end()) return;   // already zero
        auto oc = g_orig_cnt.find(it->second);
        if (oc != g_orig_cnt.end() && --oc->second <= 0) g_orig_cnt.erase(oc);
        g_params_set.erase(it);
        g_params_cnt.store(g_params_set.size(), std::memory_order_release);
    }
    uint8_t zeros[24] = {};
    cuXtraSetDebuggerParams(func, zeros, sizeof(zeros));
}

bool Sm120StreamContext::AnyParamsSet()
{
    return g_params_cnt.load(std::memory_order_acquire) != 0;
}

bool Sm120StreamContext::MaybeParamsSet(const void *launch_handle)
{
    static const bool always = GetEnvOption("XSCHED_SM120_ALWAYS_CLEAR_PARAMS", false);
    if (always) return true;
    if (g_params_cnt.load(std::memory_order_acquire) == 0) return false;
    std::lock_guard<std::mutex> lk(g_params_mtx);
    return g_orig_cnt.count(launch_handle) != 0;
}

bool Sm120StreamContext::PrepareLaunch(CUfunction func,
                                       uint32_t num_ctas,
                                       uint32_t threads_per_cta,
                                       uint32_t dyn_smem_bytes,
                                       uint64_t kernel_idx,
                                       Sm120PreemptMode mode,
                                       CUstream stream,
                                       const void *launch_handle)
{
    if (launch_handle == nullptr) launch_handle = func;
    std::lock_guard<std::mutex> lock(mu_);
    if (!engine_->IsReady() && !engine_->Init()) return false;

    const Sm120KernelRecord *rec = guardian_reg_->EnsureInstrumented(func);
    if (!rec) return false;
    if (!EnsureControlCapacity(num_ctas)) return false;

    last_kernel_idx_ = kernel_idx;
    dirty_ctas_ = std::max(dirty_ctas_, num_ctas);
    if (!marked_lv3_) {                       // DEF-40: this process now runs trap-managed kernels
        marked_lv3_ = true;
        TenantGuard::Instance().MarkLv3(dev_);
    }
    SetLv3Active(true);
    ++launch_seq_;
    if (stream != nullptr) last_stream_ = stream;

    if (mode == Sm120PreemptMode::kTrapFrame) {
        const uint32_t warps = std::max((threads_per_cta + 31u) / 32u, 1u);
        const uint32_t warp_area_off = 0x40u;
        const uint32_t thread_area_off = AlignUp(warp_area_off + warps * 0x160u, 128u);

        // Conservative SM120 register-file ceiling per thread (+16 slack for HW +2 trap regs & quantum).
        const uint32_t reg_ceil = std::min(AlignUp(static_cast<uint32_t>(rec->clamped_regs) + 16u, 16u), 256u);
        const uint32_t gpr_tail_regs = (reg_ceil > 14u) ? (reg_ceil - 14u) : 0u;
        const uint32_t thread_frame_stride = AlignUp(0x78u + gpr_tail_regs * 4u, 16u);

        const uint32_t smem_area_off =
            AlignUp(thread_area_off + threads_per_cta * thread_frame_stride, 128u);
        const uint32_t total_user_smem =
            static_cast<uint32_t>(rec->static_smem_bytes) + dyn_smem_bytes;
        // Hardware allocates SMEM in 4096B quanta AFTER adding the 0x400B driver-reserved region,
        // so SR_SMEMSZ can reach AlignUp(total_user_smem + 0x400, 4096) (e.g., 36352B -> 40960B).
        const uint32_t smem_area =
            (total_user_smem > 0u) ? AlignUp(total_user_smem + 0x400u, 4096u) : 0u;

        const uint32_t lmem_area_off = smem_area_off + smem_area;
        const uint32_t lmem_cap = rec->desc.lmem_cap_bytes;
        const uint32_t lmem_area = AlignUp(threads_per_cta * lmem_cap, 128u);
        const uint32_t slot_stride = AlignUp(lmem_area_off + lmem_area, 128u);

        // Compute resident CTA upper bound on GPU using occupancy when available.
        int max_blocks_sm = 0;
        if (Driver::OccupancyMaxActiveBlocksPerMultiprocessor(
                &max_blocks_sm, func, static_cast<int>(threads_per_cta), dyn_smem_bytes) != CUDA_SUCCESS ||
            max_blocks_sm <= 0) {
            max_blocks_sm = std::max(engine_->MaxThreadsPerSm() / static_cast<int>(threads_per_cta), 1);
        }
        const uint32_t slack = std::max(64u, static_cast<uint32_t>(engine_->SmCount() * 2));
        const uint32_t max_resident =
            static_cast<uint32_t>(engine_->SmCount() * max_blocks_sm) + slack;
        const uint32_t max_slots = std::min(num_ctas, max_resident);

        if (!EnsureArenaPool(static_cast<size_t>(slot_stride) * max_slots)) return false;

        const bool is_restore = is_restore_cmd_active_ && (saved_arena_dev_ != 0);
        const uint64_t effective_arena = static_cast<uint64_t>(is_restore ? saved_arena_dev_ : arena_dev_);
        if (kernel_idx != 0) {
            kernel_arena_map_[kernel_idx] = static_cast<CUdeviceptr>(effective_arena);
            while (kernel_arena_map_.size() > 256) {
                kernel_arena_map_.erase(kernel_arena_map_.begin());
            }
        }

        struct __attribute__((packed)) Layout36
        {
            uint64_t arena_va;
            uint32_t slot_stride_bytes;
            uint32_t max_slots;
            uint32_t thread_area_off;
            uint32_t thread_frame_stride;
            uint32_t smem_area_off;
            uint32_t lmem_area_off;
            uint32_t lmem_cap_bytes;
        } layout{
            effective_arena,
            slot_stride,
            max_slots,
            thread_area_off,
            thread_frame_stride,
            smem_area_off,
            lmem_area_off,
            lmem_cap
        };
        static_assert(sizeof(Layout36) == 36, "Layout36 size mismatch");

        static const bool layout_cache = GetEnvOption("XSCHED_SM120_LAYOUT_CACHE", true);
        if (layout_cache && stream != nullptr && stream == last_layout_stream_ &&
            ctrl_dev_ == last_layout_ctrl_ && memcmp(last_layout_, &layout, sizeof(layout)) == 0) {
            // Identical layout already enqueued on this stream (stream-ordered before this kernel).
        } else if (stream != nullptr && layout_stage_ != nullptr) {
            memcpy(last_layout_, &layout, sizeof(layout));
            last_layout_ctrl_ = ctrl_dev_;
            last_layout_stream_ = stream;
            // Destination ctrl_dev_ is in GPU GDDR7 VRAM: single strictly-async HtoD DMA on stream!
            const size_t slot_off = (layout_stage_cursor_ % kLayoutStageSlots) * 64u;
            ++layout_stage_cursor_;
            void *host_slot = layout_stage_ + slot_off;
            memcpy(host_slot, &layout, sizeof(layout));
            Driver::MemcpyHtoDAsync_v2(
                ctrl_dev_ + offsetof(Sm120ControlHeader, arena_va),
                host_slot, sizeof(layout), stream);
        } else {
            WriteHeaderSliceLocked(offsetof(Sm120ControlHeader, arena_va), &layout, sizeof(layout));
            last_layout_ctrl_ = 0;  // synchronous write: no stream-ordered cache entry
            last_layout_stream_ = nullptr;
        }
    }

    struct
    {
        uint64_t u_control_va;
        uint64_t kdesc_va;
        uint64_t kernel_idx;
    } __attribute__((packed)) dbg{
        static_cast<uint64_t>(ctrl_dev_),
        static_cast<uint64_t>(rec->kdesc_dev),
        kernel_idx
    };
    static_assert(sizeof(dbg) == 24, "DebuggerParams window size must be 24B");
    {
        std::lock_guard<std::mutex> lk(g_params_mtx);
        auto [it, inserted] = g_params_set.emplace(func, launch_handle);
        if (inserted) {
            g_orig_cnt[launch_handle]++;
        } else if (it->second != launch_handle) {
            auto oc = g_orig_cnt.find(it->second);
            if (oc != g_orig_cnt.end() && --oc->second <= 0) g_orig_cnt.erase(oc);
            it->second = launch_handle;
            g_orig_cnt[launch_handle]++;
        }
        g_params_cnt.store(g_params_set.size(), std::memory_order_release);
    }
    cuXtraSetDebuggerParams(func, &dbg, sizeof(dbg));
    return true;
}

bool Sm120StreamContext::PreemptStream(Sm120PreemptMode mode)
{
    // DEF-38: one trap operation per context at a time, and no pulse during another queue's restore
    // (lock order: engine pulse mutex -> engine stream registry -> stream context mutex).
    std::unique_lock<std::mutex> pulse_lock(engine_->PulseMutex(), std::defer_lock);
    struct StageReset { Sm120StreamContext *c; ~StageReset() { c->SetStage(0); } } stage_reset{this};
    HostPulseGuard host_lock;   // destroyed before pulse_lock: host lock released first
    // Round 2 P1-a: a drain-only suspension fires no pulse and only writes this stream's control header, so
    // it neither needs the context / host pulse locks nor has to wait for other queues' restores; holding
    // them while its running CTAs finish would only delay other queues' pulses.
    if (Sm120TrapEngine::CtxPulseGate() && mode != Sm120PreemptMode::kDrainOnly) {
        SetStage(1);
        pulse_lock.lock();
        host_lock.Lock(dev_);
        SetStage(2);
        engine_->WaitOtherRestoresLocked(this);
    }
    SetStage(3);
    std::lock_guard<std::mutex> lock(mu_);
    if (!ArmPreemptLocked(mode)) return false;
    if (mode == Sm120PreemptMode::kDrainOnly) {      // round 2 P1-a: no hold, fence or pulse
        g_drain_rounds.fetch_add(1, std::memory_order_relaxed);
        ConfirmPreemptLocked();
        return true;
    }

    SetStage(50);   // H-03: hold this context busy + residency fence (pulse only while it runs on GR)
    const uint32_t hold = engine_->BeginPulseHold();
    if (engine_->ResidencyFence(true) == Sm120TrapEngine::kFenceSkipPulse) {   // round 2 P1-b experiment
        engine_->EndPulseHold(hold);
        ConfirmPreemptLocked();
        return true;
    }
    SetStage(51);   // A4: the pulse itself
    const bool pulsed = engine_->FireEvictPulse();
    engine_->EndPulseHold(hold);
    if (!pulsed) {
        WarnPulseFailed();
        return false;
    }
    ConfirmPreemptLocked();
    return true;
}

// At most one warning per second (a stopped proxy would otherwise log every pulse).
void Sm120StreamContext::WarnPulseFailed()
{
    static std::atomic<int64_t> last_warn_ms{-1000000};
    static std::atomic<uint64_t> failed{0};
    const uint64_t n = failed.fetch_add(1) + 1;
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t prev = last_warn_ms.load();
    if (now_ms - prev >= 1000 && last_warn_ms.compare_exchange_strong(prev, now_ms)) {
        XWARN("sm120_trap_engine: BAR0 pulse failed (%llu so far; run as root or start xsched-bar0d; "
              "waiting for the kernel instead)", static_cast<unsigned long long>(n));
    }
}

// Round 2: head-kernel age starvation guard (replaces OBS-23's count of suspensions with the same
// last-launched kernel). The old count could not tell a starving kernel from one that makes progress
// behind a deep in-flight queue: with 8 queued 40 ms kernels, every 9th suspension waited at the Level-1
// boundary for all of them (p99 0.3-0.5 s), although Mode 5 preserves the progress of evicted CTAs.
// Called with the header as read at arming, i.e. the state left by the previous round and its restore.
// The device head kernel is active_kernel_idx while a restore command is set; the post-restore clear
// (after the head kernel's relaunch completes) zeroes both, so "same head kernel" means it has not
// completed since it was first preempted. When the same head kernel has been preempted for at least
// XSCHED_SM120_STARVATION_LIMIT (default 8, 0 = off) suspensions spanning XSCHED_SM120_STARVATION_MS
// (default 200), this suspension waits at the Level-1 boundary (nothing is armed) and the kernel completes:
// a preempted kernel is delayed by at most about that time, whatever its CTA-level progress (K-109: under
// time slicing with another context, a 4096^3 GEMM preempted every ~2 ms completed 14 iterations in 10 s
// although CTAs kept completing). Caller holds mu_.
bool Sm120StreamContext::StarvedLocked(const Sm120ControlHeader &hdr)
{
    static const int64_t limit = [] {
        int64_t v = 8;
        GetEnvInt64("XSCHED_SM120_STARVATION_LIMIT", v);
        return v;
    }();
    static const int64_t min_us = [] {
        int64_t v = 200;
        GetEnvInt64("XSCHED_SM120_STARVATION_MS", v);
        return v * 1000;
    }();
    static const bool legacy = GetEnvOption("XSCHED_SM120_STARVATION_LEGACY", false);
    if (limit <= 0 || legacy) return false;
    const bool in_restore = (hdr.cmd == kCmdMode5Restore || hdr.cmd == kCmdMode1Replay);
    const int64_t now = NowUs();
    if (!in_restore || hdr.active_kernel_idx == 0 || hdr.active_kernel_idx != starve_kernel_) {
        starve_kernel_ = in_restore ? hdr.active_kernel_idx : 0;   // first preemption of this head kernel
        starve_since_us_ = now;
        starve_rounds_ = 0;
        return false;
    }
    if (++starve_rounds_ < limit || now - starve_since_us_ < min_us) return false;
    starve_kernel_ = 0;
    starve_rounds_ = 0;
    g_starvation_fallbacks.fetch_add(1, std::memory_order_relaxed);
    starved_.store(true, std::memory_order_relaxed);
    return true;
}

// D3 (2026-12): first part of PreemptStream - everything up to the pulse. Caller holds mu_ (and, with
// the context pulse gate, the engine pulse mutex + host pulse lock, with no other restore in flight).
// Returns false if no pulse may / needs to be fired for this stream.
bool Sm120StreamContext::ArmPreemptLocked(Sm120PreemptMode mode)
{
    if (!engine_->IsReady() || ctrl_dev_ == 0) return false;
    // Round 2 P1-a: a drain-only suspension never pulses and never evicts, so it needs neither arena
    // backing nor the tenant check (nothing of anyone else's can be hit).
    const bool drain_only = (mode == Sm120PreemptMode::kDrainOnly);
    drain_only_round_ = drain_only;
    // N2: a lazy arena gets its physical backing before the first trap can write to it; if that fails,
    // no pulse (the suspension waits at the Level-1 boundary).
    if (!drain_only) last_arm_us_.store(NowUs(), std::memory_order_relaxed);   // round 2 P2-a
    if (!drain_only && arena_lazy_ && !EnsureArenaBackedLocked()) {
        static std::atomic<int> warned{0};
        if (warned.fetch_add(1) < 3) {
            XWARN("sm120_arena: cannot back the lazy arena (%zu B needed): suspension without a pulse", arena_need_);
        }
        return false;
    }
    // DEF-40: no pulse while a context outside XSched is on the GPU (before any cmd write, so the
    // suspension behaves exactly like Level 1: running kernels complete).
    if (!drain_only && !TenantGuard::Instance().PulseAllowed(dev_)) return false;
    ScopedCudaCtx guard(ctx_);
    SetStage(31);   // A4: read control header (DtoH + sync)

    Sm120ControlHeader hdr{};
    if (!ReadHeaderLocked(&hdr)) return false;
    if (StarvedLocked(hdr)) return false;   // round 2: Level-1 boundary for this suspension (nothing armed)
    SetStage(32);   // A4: wait for a prior Mode 5 restore (if any)

    // If a prior Mode 5 restore is in flight, wait until all State B CTAs self-trapped & restored,
    // and all warps (including collaterally-trapped warps on the same SM) have drained Cave 1.
    const bool was_mode5_restore = (hdr.cmd == kCmdMode5Restore);
    // R2-30: the prior restore was already complete at the first header read (all State B CTAs restored, no
    // warp in Cave 1). No new Cave 1 restore entry can follow (every saved CTA has self-trapped already, and
    // the context pulse lock held here excludes collateral pulses), so the post-flip settle below can be short.
    bool restore_settled_at_read = false;
    if (was_mode5_restore) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        bool first = true;
        while (true) {
            const uint32_t target_restored =
                (hdr.max_slots > 0) ? std::min(hdr.evicted_slots, hdr.max_slots) : hdr.evicted_slots;
            if (hdr.restored_slots >= target_restored && hdr.trap_inflight == 0u) {
                restore_settled_at_read = first;
                break;
            }
            first = false;
            if (std::chrono::steady_clock::now() >= deadline) {
                XWARN("sm120_trap_engine: timed out waiting for prior restore (%u/%u, max=%u, inflight=%u)",
                      hdr.restored_slots, hdr.evicted_slots, hdr.max_slots, hdr.trap_inflight);
                break;
            }
            WaitAtLeastUs(25);
            if (!ReadHeaderLocked(&hdr)) break;
        }
    }

    is_restore_cmd_active_ = false;
    SetStage(33);   // A4: queue the cmd / counter / mirror writes

    // Capture currently active arena VA as fallback; PrepareRestore will resolve the exact
    // arena recorded for active_kernel_idx in kernel_arena_map_.
    saved_arena_dev_ = static_cast<CUdeviceptr>(hdr.arena_va);

    // Reset per-round mutable run state and overflow_err, preserving is_restore_wave (+0x1c).
    // If preempting mid-restore (cmd==6 or 2), ALSO preserve active_kernel_idx (+0x08..+0x0f) so
    // queued K2 exits cleanly at Entry Guardian Slot 51 instead of stealing active_kernel_idx!
    const bool was_restore_wave = (hdr.cmd == kCmdMode5Restore || hdr.cmd == kCmdMode1Replay);
    const uint32_t new_cmd = drain_only ? kCmdDrainOnly
                           : (mode == Sm120PreemptMode::kEarlyExit) ? kCmdMode1Evict : kCmdMode5Evict;
    control_dirty_ = true;
    ctrl_host_->cmd = new_cmd;
    ctrl_host_->evicted_slots = 0u;
    ctrl_host_->restored_slots = 0u;
    ctrl_host_->drained_cnt = 0u;
    ctrl_host_->mode1_exit_cnt = 0u;
    ctrl_host_->overflow_err = 0u;
    CtrlWriteAsync(ctrl_dev_ + offsetof(Sm120ControlHeader, overflow_err), &ctrl_host_->overflow_err, sizeof(uint32_t));
    if (was_restore_wave) {
        CtrlWriteAsync(ctrl_dev_ + offsetof(Sm120ControlHeader, evicted_slots), &ctrl_host_->evicted_slots, sizeof(uint32_t));
        CtrlWriteAsync(ctrl_dev_ + offsetof(Sm120ControlHeader, restored_slots), &ctrl_host_->restored_slots, 3 * sizeof(uint32_t));
    } else {
        ctrl_host_->active_kernel_idx = 0ULL;
        CtrlWriteAsync(ctrl_dev_ + 4, reinterpret_cast<uint8_t *>(ctrl_host_) + 4, 6 * sizeof(uint32_t));
    }
    CtrlWriteAsync(ctrl_dev_, ctrl_host_, sizeof(uint32_t));
    // Gate mirror: cmd word only. is_restore_wave must NOT be written here: `hdr` may be stale (the
    // post-restore clear kernel can reset the header's is_restore_wave after it was read), and the
    // header itself only gets cmd from this function. Mirrors therefore follow exactly the header's
    // writers: cmd here, {cmd, is_restore_wave} in PrepareRestore / clear kernel / reset.
    WriteGateMirrorCmdAsync(new_cmd, ctrl_op_stream_);
    SetStage(4);
    Driver::StreamSynchronize(ctrl_op_stream_);
    SetStage(5);

    // R2-37: DEFAULT OFF (-1). The short settle (R2-30) corrupted a real model LP (GLB perplexity test S9-ppl:
    // 5-10 wrong LP iterations per run on the RTX 5080; bisected to this change), although ~1.96M synthetic
    // suspensions were clean: a warp that has left Cave 1 but is still in the trap-handler epilogue can miss the
    // pulse, so its CTA is evicted only partly. Kept as an experiment only (>= 0 = guard in us). The earlier
    // "single stream only" condition came from an invalid A/B (the env var never reached the process, v59).
    static const int64_t settled_guard_us = [] {
        int64_t v = -1;
        GetEnvInt64("XSCHED_SM120_SETTLED_RESTORE_GUARD_US", v);   // < 0: always the full 30 + poll + 30 us
        return v;
    }();
    // Not for MPS clients either: other clients share the hardware context, so their pulses can still trap
    // this stream's restoring warps (worst case only a missed pulse, but keep the conservative settle).
    if (was_mode5_restore && restore_settled_at_read && settled_guard_us >= 0 && engine_->StreamCount() <= 1 &&
        !TenantGuard::Instance().SelfMps()) {
        // R2-30: only a warp that decremented trap_inflight and is executing its last handler instructions can
        // still be in Cave 1; a short guard plus one check covers it.
        g_settled_restore_fast.fetch_add(1, std::memory_order_relaxed);
        WaitAtLeastUs(settled_guard_us);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        while (ReadHeaderLocked(&hdr) && hdr.trap_inflight != 0u) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            WaitAtLeastUs(25);
        }
    } else if (was_mode5_restore) {
        WaitAtLeastUs(30);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        while (ReadHeaderLocked(&hdr) && hdr.trap_inflight != 0u) {
            if (std::chrono::steady_clock::now() >= deadline) {
                XWARN("sm120_trap_engine: timed out waiting for trap_inflight drain (%u)",
                      hdr.trap_inflight);
                break;
            }
            WaitAtLeastUs(25);
        }
        WaitAtLeastUs(30);
    }
    return true;
}

// D3 (2026-12): last part of PreemptStream - after the pulse, wait until the stream drained (recovery
// pulses on a stall). Caller holds mu_ (and the locks of ArmPreemptLocked).
void Sm120StreamContext::ConfirmPreemptLocked()
{
    ScopedCudaCtx guard(ctx_);
    Sm120ControlHeader hdr{};
    SetStage(6);
    // Test knob (OBS-21 investigation): XSCHED_SM120_TEST_EXTRA_PULSES="k,us" fires up to k additional
    // pulses, `us` microseconds apart, while the stream is still busy (what a recovery pulse does
    // during an eviction / drain in progress).
    static const std::pair<int, int> extra = [] {
        const char *v = getenv("XSCHED_SM120_TEST_EXTRA_PULSES");
        int k = 0, us = 0;
        if (v != nullptr && sscanf(v, "%d,%d", &k, &us) < 1) k = 0;
        return std::make_pair(k, us);
    }();
    // Round 2 P1-a: a drain-only round waits for the running CTAs to finish; no recovery pulses (they
    // would only trap this kernel's warps, which take the NO-OP path under cmd 3, and hit other contexts).
    if (drain_only_round_) {
        while (last_stream_ != nullptr && Driver::StreamQuery(last_stream_) == CUDA_ERROR_NOT_READY) {
            WaitAtLeastUs(20);
        }
    }
    for (int e = 0; !drain_only_round_ && e < extra.first && last_stream_ != nullptr; ++e) {
        if (extra.second > 0) std::this_thread::sleep_for(std::chrono::microseconds(extra.second));
        if (Driver::StreamQuery(last_stream_) != CUDA_ERROR_NOT_READY) break;
        if (!TenantGuard::Instance().PulseAllowed(dev_)) break;
        g_recovery_pulses.fetch_add(1, std::memory_order_relaxed);
        engine_->FireEvictPulse();
    }
    // Progress-aware bounded confirmation: on the normal fast path StreamQuery returns
    // CUDA_SUCCESS in < 1 ms with ZERO extra DMA overhead; only sample counters via CE DMA
    // every 2 ms if the stream stays active (display/shared GPU recovery protection).
    if (last_stream_ != nullptr) {
        uint32_t last_prog = 0;
        auto last_prog_tp = std::chrono::steady_clock::now();
        auto last_sample_tp = last_prog_tp;
        constexpr int kMaxRecoveryPulses = 8;
        int retries = 0;
        while (Driver::StreamQuery(last_stream_) == CUDA_ERROR_NOT_READY) {
            const auto now = std::chrono::steady_clock::now();
            const int64_t since_sample_us =
                std::chrono::duration_cast<std::chrono::microseconds>(now - last_sample_tp).count();
            static const int64_t sample_us = [] {
                int64_t v = 15000;
                GetEnvInt64("XSCHED_SM120_RECOVERY_STALL_US", v);
                return std::min<int64_t>(2000LL, std::max<int64_t>(v / 4, 20));
            }();
            if (since_sample_us >= sample_us) {
                last_sample_tp = now;
                if (ReadHeaderLocked(&hdr)) {
                    const uint32_t prog = hdr.evicted_slots + hdr.drained_cnt + hdr.mode1_exit_cnt;
                    if (prog != last_prog) {
                        last_prog = prog;
                        last_prog_tp = now;
                    } else {
                        const int64_t stall_us =
                            std::chrono::duration_cast<std::chrono::microseconds>(now - last_prog_tp).count();
                        // XSCHED_SM120_RECOVERY_STALL_US (default 15000): test knob for the recovery
                        // path (OBS-21 investigation: makes recovery pulses frequent).
                        static const int64_t stall_base_us = [] {
                            int64_t v = 15000;
                            GetEnvInt64("XSCHED_SM120_RECOVERY_STALL_US", v);
                            return std::max<int64_t>(v, 50);
                        }();
                        const int64_t threshold_us =
                            std::min<int64_t>(stall_base_us << std::min(retries, 2), std::max<int64_t>(60000LL, stall_base_us));
                        if (stall_us >= threshold_us) {
                            if (retries >= kMaxRecoveryPulses) {
                                XWARN("sm120_trap_engine: stream still busy after %d recovery pulses "
                                      "(ev=%u dr=%u m1=%u cmd=%u active=%llu max_ctas=%u inflight=%u ctrl=%#llx)",
                                      retries, hdr.evicted_slots, hdr.drained_cnt, hdr.mode1_exit_cnt,
                                      hdr.cmd, (unsigned long long)hdr.active_kernel_idx, hdr.max_ctas,
                                      hdr.trap_inflight, (unsigned long long)ctrl_dev_);
                                break;
                            }
                            if (!TenantGuard::Instance().PulseAllowed(dev_)) {   // DEF-40
                                last_prog_tp = std::chrono::steady_clock::now();
                                continue;
                            }
                            ++retries;
                            g_recovery_pulses.fetch_add(1, std::memory_order_relaxed);
                            XDEBG("sm120_trap_engine: recovery pulse #%d after %lld us stall "
                                  "(ev=%u dr=%u m1=%u)",
                                  retries, static_cast<long long>(stall_us),
                                  hdr.evicted_slots, hdr.drained_cnt, hdr.mode1_exit_cnt);
                            const uint32_t rhold = engine_->BeginPulseHold();
                            engine_->ResidencyFence();
                            engine_->FireEvictPulse();
                            engine_->EndPulseHold(rhold);
                            last_prog_tp = std::chrono::steady_clock::now();
                        }
                    }
                }
            }
            std::this_thread::yield();
        }
    }
    static const bool evict_stats = GetEnvOption("XSCHED_SM120_EVICT_STATS", false);
    if (evict_stats && ReadHeaderLocked(&hdr)) {
        g_ev_rounds.fetch_add(1, std::memory_order_relaxed);
        g_ev_evicted.fetch_add(hdr.evicted_slots, std::memory_order_relaxed);
        g_ev_drained.fetch_add(hdr.drained_cnt, std::memory_order_relaxed);
        g_ev_mode1.fetch_add(hdr.mode1_exit_cnt, std::memory_order_relaxed);
        if (hdr.evicted_slots > 0) g_ev_nonzero.fetch_add(1, std::memory_order_relaxed);
        RecordPulseRound(hdr.evicted_slots, hdr.drained_cnt);
    }
    // DEF-41: the stream drained (evicted / drained / completed): no Level-3 work of ours is on the
    // GPU until the next trap-managed launch.
    if (last_stream_ == nullptr || Driver::StreamQuery(last_stream_) == CUDA_SUCCESS) SetLv3Active(false);
}

// D3 (2026-12, rd_followup): batched suspension. The scheduler suspends all lower-priority queues of a
// process in one operation; serially, every busy Level-3 queue of a context paid its own fence + pulse
// + drain under the pulse mutex, and every pulse also trapped the other queues' warps while their cmd
// was still 0 (they trap and return: the residual risk of K-27). Here all streams of one engine are
// armed first (cmd written and synchronized), then ONE fenced pulse traps them all, then each stream's
// drain is confirmed (the drains overlap on the GPU).
static std::atomic<uint64_t> g_batch_ops{0};        // batched pulses
static std::atomic<uint64_t> g_batch_streams{0};    // streams armed for batched pulses

bool Sm120StreamContext::PreemptBatch(const std::vector<std::pair<Sm120StreamContext *, Sm120PreemptMode>> &items)
{
    if (items.empty()) return true;
    Sm120TrapEngine *engine = items[0].first->engine_.get();
    bool same_engine = true;
    for (const auto &it : items) same_engine = same_engine && it.first->engine_.get() == engine;
    if (items.size() == 1 || !same_engine || !Sm120TrapEngine::CtxPulseGate()) {
        bool any = false;
        for (const auto &it : items) any = it.first->PreemptStream(it.second) || any;
        return any;
    }
    std::unique_lock<std::mutex> pulse_lock(engine->PulseMutex());
    HostPulseGuard host_lock;   // destroyed before pulse_lock
    host_lock.Lock(engine->Device());
    engine->WaitOtherRestoresLocked(nullptr);   // batch members' own restores are awaited by their arm
    std::vector<Sm120StreamContext *> armed;
    bool need_pulse = false;   // round 2 P1-a: drain-only members (cmd 3) need no pulse
    for (const auto &it : items) {
        Sm120StreamContext *st = it.first;
        st->SetStage(3);
        std::lock_guard<std::mutex> lk(st->mu_);
        if (st->ArmPreemptLocked(it.second)) {
            st->SetStage(52);   // D3: armed, waiting for the batch pulse
            armed.push_back(st);
            if (it.second == Sm120PreemptMode::kDrainOnly) {
                g_drain_rounds.fetch_add(1, std::memory_order_relaxed);
            } else {
                need_pulse = true;
            }
        } else {
            st->SetStage(0);
        }
    }
    if (armed.empty()) return false;
    Sm120StreamContext *lead = armed[0];
    bool pulsed = true;
    if (need_pulse) {
        lead->SetStage(50);
        const uint32_t hold = engine->BeginPulseHold();
        if (engine->ResidencyFence(true) != Sm120TrapEngine::kFenceSkipPulse) {   // round 2 P1-b
            lead->SetStage(51);
            pulsed = engine->FireEvictPulse();
        }
        engine->EndPulseHold(hold);
    }
    if (!pulsed) {
        WarnPulseFailed();
        for (Sm120StreamContext *st : armed) st->SetStage(0);
        return false;
    }
    g_batch_ops.fetch_add(1, std::memory_order_relaxed);
    g_batch_streams.fetch_add(armed.size(), std::memory_order_relaxed);
    for (Sm120StreamContext *st : armed) {
        std::lock_guard<std::mutex> lk(st->mu_);
        st->ConfirmPreemptLocked();
        st->SetStage(0);
    }
    return true;
}

namespace batch
{
namespace
{
struct Pending
{
    Sm120StreamContext *st;
    Sm120PreemptMode mode;
    std::thread::id tid;
};
std::mutex g_mu;                  // held while a batch is processed: Forget() waits for it
std::vector<Pending> g_pending;   // deferred preemptions of all threads (a few entries)
thread_local int t_depth = 0;

bool Enabled()
{
    // Default on since 2026-12-03 (rd_followup K-105: K-45 / K-51 / K-48 data; no effect with one busy stream).
    static const bool v = GetEnvOption("XSCHED_SM120_BATCH_PREEMPT", true);
    return v;
}

// Caller holds g_mu.
void FlushThreadLocked(std::thread::id tid)
{
    std::vector<std::pair<Sm120StreamContext *, Sm120PreemptMode>> mine;
    for (auto it = g_pending.begin(); it != g_pending.end();) {
        if (it->tid == tid) {
            mine.emplace_back(it->st, it->mode);
            it = g_pending.erase(it);
        } else {
            ++it;
        }
    }
    // Group by engine (one group per CUDA context), preserving the order of the suspensions.
    while (!mine.empty()) {
        const Sm120TrapEngine *e = mine[0].first->Engine();
        std::vector<std::pair<Sm120StreamContext *, Sm120PreemptMode>> group, rest;
        for (auto &m : mine) (m.first->Engine() == e ? group : rest).push_back(m);
        Sm120StreamContext::PreemptBatch(group);
        mine.swap(rest);
    }
}
} // namespace

void Begin()
{
    if (Enabled()) ++t_depth;
}

void End()
{
    if (!Enabled() || t_depth <= 0) return;
    if (--t_depth > 0) return;
    std::lock_guard<std::mutex> lk(g_mu);
    FlushThreadLocked(std::this_thread::get_id());
}

bool Defer(Sm120StreamContext *st, Sm120PreemptMode mode)
{
    if (t_depth <= 0 || st == nullptr) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    for (auto &p : g_pending) {
        if (p.st == st) {   // suspended twice in one batch: keep the latest mode
            p.mode = mode;
            return true;
        }
    }
    g_pending.push_back({st, mode, std::this_thread::get_id()});
    return true;
}

void FlushIfPending(Sm120StreamContext *st)
{
    if (t_depth <= 0) return;
    std::lock_guard<std::mutex> lk(g_mu);
    bool found = false;
    for (const auto &p : g_pending) found = found || (p.st == st && p.tid == std::this_thread::get_id());
    if (found) FlushThreadLocked(std::this_thread::get_id());
}

void Forget(Sm120StreamContext *st)
{
    std::lock_guard<std::mutex> lk(g_mu);
    for (auto it = g_pending.begin(); it != g_pending.end();) {
        it = (it->st == st) ? g_pending.erase(it) : it + 1;
    }
}

// The scheduler executor brackets multi-queue suspensions with preempt::SuspendBatch (no-ops unless
// XSCHED_SM120_BATCH_PREEMPT=1).
static const bool g_hooks_registered = [] {
    xsched::preempt::SuspendBatch::Register(&Begin, &End);
    return true;
}();
} // namespace batch

uint64_t Sm120StreamContext::PrepareRestore(Sm120PreemptMode mode)
{
    std::unique_lock<std::mutex> pulse_lock(engine_->PulseMutex(), std::defer_lock);
    struct StageReset { Sm120StreamContext *c; ~StageReset() { c->SetStage(0); } } stage_reset{this};
    HostPulseGuard host_lock;
    SetStage(10);
    if (Sm120TrapEngine::CtxPulseGate()) {                    // DEF-38: no restore setup during a pulse
        pulse_lock.lock();
        host_lock.Lock(dev_);
    }
    SetStage(11);
    std::lock_guard<std::mutex> lock(mu_);
    if (ctrl_dev_ == 0) return 0;
    ScopedCudaCtx guard(ctx_);

    Sm120ControlHeader hdr{};
    (void)ReadHeaderLocked(&hdr);

    uint64_t idx = hdr.active_kernel_idx;
    if (idx == 0) idx = last_kernel_idx_;

    // Resolve exact arena VA used when the evicted kernel was originally launched so
    // back-to-back multi-kernel arena growth can never mismatch Evict vs Restore.
    if (idx != 0) {
        auto it = kernel_arena_map_.find(idx);
        if (it != kernel_arena_map_.end() && it->second != 0) {
            saved_arena_dev_ = it->second;
        }
    }

    last_arm_us_.store(NowUs(), std::memory_order_relaxed);   // R2-35: a restore uses the arena too
    const uint32_t restore_cmd = (mode == Sm120PreemptMode::kEarlyExit)
                               ? kCmdMode1Replay : kCmdMode5Restore;
    is_restore_cmd_active_ = (mode == Sm120PreemptMode::kTrapFrame);

    // Update restored_slots=0 (+0x10), is_restore_wave=1 (+0x1c), then cmd=restore_cmd (+0x00)
    // atomically in GPU VRAM via high-priority Copy Engine stream.
    control_dirty_ = true;
    ctrl_host_->restored_slots = 0u;
    ctrl_host_->is_restore_wave = 1u;
    ctrl_host_->cmd = restore_cmd;
    CtrlWriteAsync(ctrl_dev_ + offsetof(Sm120ControlHeader, restored_slots), &ctrl_host_->restored_slots, sizeof(uint32_t));
    CtrlWriteAsync(ctrl_dev_ + offsetof(Sm120ControlHeader, is_restore_wave), &ctrl_host_->is_restore_wave, sizeof(uint32_t));
    CtrlWriteAsync(ctrl_dev_ + offsetof(Sm120ControlHeader, cmd), &ctrl_host_->cmd, sizeof(uint32_t));
    WriteGateMirrorAsync(restore_cmd, 1u, ctrl_op_stream_);   // before the restore-wave relaunch
    if (mode == Sm120PreemptMode::kTrapFrame) restore_pending_.store(true, std::memory_order_release);
    SetStage(12);
    Driver::StreamSynchronize(ctrl_op_stream_);
    return idx;
}

static bool CeControl()
{
    static const bool on = GetEnvOption("XSCHED_SM120_CE_CONTROL", true);
    return on;
}

// DEF-39: a pinned zero page for copy-engine clears (host-to-device copies never need an SM).
static constexpr size_t kZeroPinnedBytes = 1u << 20;
static const void *ZeroPinned()
{
    static const void *z = [] {
        void *p = nullptr;
        if (Driver::MemHostAlloc(&p, kZeroPinnedBytes, CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) return
            static_cast<void *>(nullptr);
        memset(p, 0, kZeroPinnedBytes);
        return p;
    }();
    return z;
}

bool Sm120StreamContext::CopyMirrorAsync(uint32_t cmd, uint32_t is_restore_wave, bool both_words, CUstream stream)
{
    // Caller holds mu_ and synchronizes `stream` before the stage is written again.
    if (!CeControl() || mirror_stage_ == nullptr || ctrl_dev_ == 0) return false;
    for (uint32_t i = 0; i < kGateMirrorEntries; ++i) {
        mirror_stage_[2 * i] = cmd;
        mirror_stage_[2 * i + 1] = is_restore_wave;
    }
    CUDA_MEMCPY2D c = {};
    c.srcMemoryType = CU_MEMORYTYPE_HOST;
    c.srcHost = mirror_stage_;
    c.srcPitch = 8;
    c.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    c.dstDevice = ctrl_dev_ - kGateMirrorBytes;
    c.dstPitch = kGateMirrorStride;
    c.WidthInBytes = both_words ? 8 : 4;
    c.Height = kGateMirrorEntries;
    return Driver::Memcpy2DAsync_v2(&c, stream) == CUDA_SUCCESS;
}

void Sm120StreamContext::WriteGateMirrorCmdAsync(uint32_t cmd, CUstream stream)
{
    if (ctrl_dev_ == 0) return;
    if (CopyMirrorAsync(cmd, 0u, false, stream)) return;
    Driver::MemsetD2D32Async(ctrl_dev_ - kGateMirrorBytes, kGateMirrorStride, cmd, 1, kGateMirrorEntries, stream);
}

void Sm120StreamContext::WriteGateMirrorAsync(uint32_t cmd, uint32_t is_restore_wave, CUstream stream)
{
    if (ctrl_dev_ == 0) return;
    if (CopyMirrorAsync(cmd, is_restore_wave, true, stream)) return;
    const CUdeviceptr base = ctrl_dev_ - kGateMirrorBytes;
    // Strided 32-bit memsets: word 0 (cmd) and word 1 (is_restore_wave) of every 128 B mirror line.
    Driver::MemsetD2D32Async(base, kGateMirrorStride, cmd, 1, kGateMirrorEntries, stream);
    Driver::MemsetD2D32Async(base + 4, kGateMirrorStride, is_restore_wave, 1, kGateMirrorEntries, stream);
}

bool Sm120StreamContext::EnqueuePostRestoreClear(CUstream stream)
{
    std::lock_guard<std::mutex> lock(mu_);
    saved_arena_dev_ = 0;
    is_restore_cmd_active_ = false;
    if (ctrl_dev_ == 0) return false;
    ScopedCudaCtx guard(ctx_);

    // R2-27: clear the CTA state entries first (reads cmd before the header clear below resets it).
    static const bool clear_ctas = GetEnvOption("XSCHED_SM120_RESTORE_CLEAR_CTAS", true);
    CUfunction fn_ctas = engine_->CondClearCtasFunc();
    const uint32_t n_ctas = static_cast<uint32_t>(std::min(dirty_ctas_, ctrl_cta_cap_));
    if (clear_ctas && fn_ctas != nullptr && n_ctas > 0) {
        CUdeviceptr dev_arg = ctrl_dev_;
        uint32_t n_arg = n_ctas;
        void *cparams[] = { &dev_arg, &n_arg };
        const uint32_t blocks = std::min<uint32_t>(256u, (n_ctas + 2047u) / 2048u);
        if (Driver::LaunchKernel(fn_ctas, std::max(blocks, 1u), 1, 1, 256, 1, 1, 0, stream, cparams, nullptr) ==
            CUDA_SUCCESS) {
            g_restore_cta_clears.fetch_add(1, std::memory_order_relaxed);
        }
    }
    CUfunction fn = engine_->CondClearFunc();
    if (fn != nullptr) {
        // Launch 1-thread GPU-native conditional clear (~2 us, strictly ordered on stream):
        // clears ctrl_dev_[0..31] ONLY if cmd == 6 or 2 (no-op if Preempt #2 flipped cmd to 5/1!).
        CUdeviceptr dev_arg = ctrl_dev_;
        void *params[] = { &dev_arg };
        return Driver::LaunchKernel(fn, 1, 1, 1, kGateMirrorEntries, 1, 1, 0, stream, params, nullptr) ==
               CUDA_SUCCESS;
    }
    return Driver::MemsetD8Async(ctrl_dev_ - kGateMirrorBytes, 0, kGateMirrorBytes, stream) == CUDA_SUCCESS &&
           Driver::MemsetD8Async(ctrl_dev_, 0, 32, stream) == CUDA_SUCCESS;
}

void Sm120StreamContext::ResetControlSync()
{
    std::lock_guard<std::mutex> lock(mu_);
    saved_arena_dev_ = 0;
    is_restore_cmd_active_ = false;
    if (ctrl_dev_ == 0 || ctrl_op_stream_ == nullptr) return;
    ScopedCudaCtx guard(ctx_);

    const void *zero = CeControl() ? ZeroPinned() : nullptr;
    if (zero != nullptr && mirror_stage_ != nullptr && ctrl_host_ != nullptr) {
        // DEF-39: nothing to reset if no pulse / restore touched the control block since the last
        // reset (the Guardian and the trap handler write it only when cmd != 0).
        if (!control_dirty_) {
            restore_pending_.store(false, std::memory_order_release);
            return;
        }
        // Copy-engine only: mirror words 0..1 (the only mirror bytes ever written), header run state,
        // overflow_err, the CTA entries launched since the last reset, and max_ctas.
        CopyMirrorAsync(0u, 0u, true, ctrl_op_stream_);
        CtrlWriteAsync(ctrl_dev_, zero, 32);
        CtrlWriteAsync(ctrl_dev_ + offsetof(Sm120ControlHeader, overflow_err), zero, 8);
        size_t left = static_cast<size_t>(std::min(dirty_ctas_, ctrl_cta_cap_)) * sizeof(Sm120CtaEntry);
        for (size_t off = 0; left > 0;) {
            const size_t n = std::min(left, kZeroPinnedBytes);
            CtrlWriteAsync(ctrl_dev_ + sizeof(Sm120ControlHeader) + off, zero, n);
            off += n;
            left -= n;
        }
        ctrl_host_->max_ctas = ctrl_cta_cap_;
        CtrlWriteAsync(ctrl_dev_ + offsetof(Sm120ControlHeader, max_ctas), &ctrl_host_->max_ctas, sizeof(uint32_t));
    } else {
        Driver::MemsetD8Async(ctrl_dev_ - kGateMirrorBytes, 0, kGateMirrorBytes, ctrl_op_stream_);
        Driver::MemsetD8Async(ctrl_dev_, 0, 32, ctrl_op_stream_);
        Driver::MemsetD8Async(ctrl_dev_ + offsetof(Sm120ControlHeader, overflow_err), 0, 8, ctrl_op_stream_);
        const size_t entries_bytes = static_cast<size_t>(ctrl_cta_cap_) * sizeof(Sm120CtaEntry);
        if (entries_bytes > 0) {
            Driver::MemsetD8Async(ctrl_dev_ + sizeof(Sm120ControlHeader), 0, entries_bytes, ctrl_op_stream_);
        }
        Driver::MemsetD32Async(ctrl_dev_ + offsetof(Sm120ControlHeader, max_ctas),
                               ctrl_cta_cap_, 1, ctrl_op_stream_);
    }
    control_dirty_ = false;
    dirty_ctas_ = 0;
    SetStage(20);
    Driver::StreamSynchronize(ctrl_op_stream_);
    SetStage(0);
    restore_pending_.store(false, std::memory_order_release);
}

Sm120StreamTelemetry Sm120StreamContext::Telemetry() const
{
    std::lock_guard<std::mutex> lock(mu_);
    Sm120StreamTelemetry t;
    Sm120ControlHeader hdr{};
    if (!ReadHeaderLocked(&hdr)) return t;
    t.cmd               = hdr.cmd;
    t.evicted_slots     = hdr.evicted_slots;
    t.restored_slots    = hdr.restored_slots;
    t.drained_cnt       = hdr.drained_cnt;
    t.mode1_exit_cnt    = hdr.mode1_exit_cnt;
    t.overflow_err      = hdr.overflow_err;
    t.trap_inflight     = hdr.trap_inflight;
    t.is_restore_wave   = hdr.is_restore_wave;
    t.active_kernel_idx = hdr.active_kernel_idx;
    t.arena_bytes       = arena_bytes_;
    return t;
}

void Sm120StreamContext::DebugDumpEvicted(const Sm120KernelRecord *rec, uint32_t num_ctas,
                                          uint32_t threads_per_cta, uint32_t dyn_smem_bytes,
                                          uint32_t max_ctas) const
{
    std::lock_guard<std::mutex> lock(mu_);
    if (ctrl_dev_ == 0 || ctrl_op_stream_ == nullptr || rec == nullptr) return;
    const CUdeviceptr ep_inst = rec->ep_inst;
    const CUdeviceptr ep_orig = rec->ep_orig;
    // Recompute the Mode 5 slot layout exactly as PrepareLaunch() does (diagnostic copy).
    const uint32_t lw = std::max((threads_per_cta + 31u) / 32u, 1u);
    const uint32_t l_thread_area_off = AlignUp(0x40u + lw * 0x160u, 128u);
    const uint32_t l_reg_ceil = std::min(AlignUp(static_cast<uint32_t>(rec->clamped_regs) + 16u, 16u), 256u);
    const uint32_t l_gpr_tail = (l_reg_ceil > 14u) ? (l_reg_ceil - 14u) : 0u;
    const uint32_t l_thr_stride = AlignUp(0x78u + l_gpr_tail * 4u, 16u);
    const uint32_t l_smem_off = AlignUp(l_thread_area_off + threads_per_cta * l_thr_stride, 128u);
    const uint32_t l_user_smem = static_cast<uint32_t>(rec->static_smem_bytes) + dyn_smem_bytes;
    const uint32_t l_smem_area = (l_user_smem > 0u) ? AlignUp(l_user_smem + 0x400u, 4096u) : 0u;
    const uint32_t l_lmem_off = l_smem_off + l_smem_area;
    const uint32_t l_slot_stride =
        AlignUp(l_lmem_off + AlignUp(threads_per_cta * rec->desc.lmem_cap_bytes, 128u), 128u);
    ScopedCudaCtx guard(ctx_);
    Sm120ControlHeader hdr{};
    if (!ReadHeaderLocked(&hdr)) return;
    const uint32_t n = std::min(num_ctas, ctrl_cta_cap_);
    std::vector<Sm120CtaEntry> ents(n);
    if (n == 0 ||
        Driver::MemcpyDtoHAsync_v2(ents.data(), ctrl_dev_ + sizeof(Sm120ControlHeader),
                                   static_cast<size_t>(n) * sizeof(Sm120CtaEntry),
                                   ctrl_op_stream_) != CUDA_SUCCESS ||
        Driver::StreamSynchronize(ctrl_op_stream_) != CUDA_SUCCESS) {
        return;
    }
    uint32_t cnt[8] = {};
    for (const auto &e : ents) cnt[std::min(e.state, 7u)]++;
    XINFO("sm120_dump: active-kernel layout stride=%u thr_off=%#x thr_stride=%u smem_off=%#x smem_area=%u "
          "(regs=%d static_smem=%d dyn_smem=%u thr=%u)", l_slot_stride, l_thread_area_off, l_thr_stride,
          l_smem_off, l_smem_area, rec->clamped_regs, rec->static_smem_bytes, dyn_smem_bytes,
          threads_per_cta);
    XINFO("sm120_dump: hdr(last DMA) cmd=%u evicted=%u drained=%u active=%llu arena=%#llx stride=%u "
          "max_slots=%u thr_off=%#x thr_stride=%u smem_off=%#x | states: 0=%u 1=%u 2=%u 5=%u other=%u",
          hdr.cmd, hdr.evicted_slots, hdr.drained_cnt,
          static_cast<unsigned long long>(hdr.active_kernel_idx),
          static_cast<unsigned long long>(hdr.arena_va), hdr.slot_stride_bytes, hdr.max_slots,
          hdr.thread_area_off, hdr.thread_frame_stride, hdr.smem_area_off,
          cnt[0], cnt[1], cnt[2], cnt[5], n - cnt[0] - cnt[1] - cnt[2] - cnt[5]);
    uint32_t shown = 0;
    const uint32_t warps = std::max((threads_per_cta + 31u) / 32u, 1u);
    for (uint32_t b = 0; b < n && shown < max_ctas; ++b) {
        if (ents[b].state != 5u) continue;
        ++shown;
        const CUdeviceptr arena = saved_arena_dev_ ? saved_arena_dev_ : static_cast<CUdeviceptr>(hdr.arena_va);
        const CUdeviceptr slot = arena + static_cast<CUdeviceptr>(ents[b].slot_id) * l_slot_stride;
        std::string pcs;
        for (uint32_t w = 0; w < warps && w < 32; ++w) {
            if (((ents[b].warp_mask >> w) & 1u) == 0) { pcs += "w" + std::to_string(w) + ":dead "; continue; }
            // Lanes 0 and 31 of each live warp: 112B HW frame, TRAP_RETURN_PC at +0x18.
            for (uint32_t lane : {0u, 31u}) {
                const uint32_t tid = w * 32u + lane;
                if (tid >= threads_per_cta) break;
                uint64_t pc = 0;
                const CUdeviceptr fr = slot + l_thread_area_off +
                                       static_cast<CUdeviceptr>(tid) * l_thr_stride;
                Driver::MemcpyDtoHAsync_v2(&pc, fr + 0x18, sizeof(pc), ctrl_op_stream_);
                Driver::StreamSynchronize(ctrl_op_stream_);
                char buf[64];
                if (pc >= ep_inst + 0x500 && pc < ep_inst + 0x500 + (1u << 24)) {
                    snprintf(buf, sizeof(buf), "w%u.%u:+%#llx ", w, lane,
                             static_cast<unsigned long long>(pc - ep_inst - 0x500));
                } else if (pc >= ep_inst && pc < ep_inst + 0x500) {
                    snprintf(buf, sizeof(buf), "w%u.%u:G%#llx ", w, lane,
                             static_cast<unsigned long long>(pc - ep_inst));
                } else if (ep_orig != 0 && pc >= ep_orig && pc < ep_orig + (1u << 24)) {
                    snprintf(buf, sizeof(buf), "w%u.%u:ORIG+%#llx ", w, lane,
                             static_cast<unsigned long long>(pc - ep_orig));
                } else {
                    snprintf(buf, sizeof(buf), "w%u.%u:abs%#llx ", w, lane,
                             static_cast<unsigned long long>(pc));
                }
                pcs += buf;
            }
            if (pcs.size() > 600) { pcs += "..."; break; }
        }
        XINFO("sm120_dump: cta=%u slot=%u warp_mask=%#x entry_dec=%u pcs=[%s]", b, ents[b].slot_id,
              ents[b].warp_mask, ents[b].entry_dec, pcs.c_str());
    }
}

bool Sm120StreamContext::ReadCtaEntries(std::vector<Sm120CtaEntry> &out, uint32_t count) const
{
    std::lock_guard<std::mutex> lock(mu_);
    if (ctrl_dev_ == 0 || ctrl_op_stream_ == nullptr || count > ctrl_cta_cap_) return false;
    out.resize(count);
    if (count == 0) return true;
    ScopedCudaCtx guard(ctx_);
    if (Driver::MemcpyDtoHAsync_v2(out.data(), ctrl_dev_ + sizeof(Sm120ControlHeader),
                                   static_cast<size_t>(count) * sizeof(Sm120CtaEntry),
                                   ctrl_op_stream_) != CUDA_SUCCESS) {
        return false;
    }
    return Driver::StreamSynchronize(ctrl_op_stream_) == CUDA_SUCCESS;
}

} // namespace xsched::cuda::sm120

/// Diagnostics: dump all SM120 Level-3 stream contexts of every context (see DumpStreams). Safe to
/// call from a thread without a current CUDA context.
extern "C" __attribute__((visibility("default"))) void XSm120EvictStats(uint64_t *rounds, uint64_t *evicted,
                                                                         uint64_t *drained, uint64_t *mode1,
                                                                         uint64_t *rounds_with_evictions)
{
    using namespace xsched::cuda::sm120;
    if (rounds) *rounds = g_ev_rounds.load();
    if (evicted) *evicted = g_ev_evicted.load();
    if (drained) *drained = g_ev_drained.load();
    if (mode1) *mode1 = g_ev_mode1.load();
    if (rounds_with_evictions) *rounds_with_evictions = g_ev_nonzero.load();
}

/// Round 2 P1-a: number of drain-only suspensions (hardware-mbarrier / TMA kernels; no pulse).
extern "C" __attribute__((visibility("default"))) uint64_t XSm120DrainOnlyRounds()
{
    return xsched::cuda::sm120::g_drain_rounds.load();
}

/// Round 2: suspensions that fell back to the Level-1 boundary (head-kernel age starvation guard).
extern "C" __attribute__((visibility("default"))) uint64_t XSm120StarvationFallbacks()
{
    return xsched::cuda::sm120::g_starvation_fallbacks.load();
}

/// Round 2 P2-a: idle lazy-arena backing releases.
extern "C" __attribute__((visibility("default"))) uint64_t XSm120ArenaIdleReleases()
{
    return xsched::cuda::sm120::g_arena_idle_releases.load();
}

/// Round 2 P1-b: pulses skipped because the context had been switched out (XSCHED_SM120_SWITCHED_DRAIN=1).
extern "C" __attribute__((visibility("default"))) uint64_t XSm120SwitchedSkips()
{
    return xsched::cuda::sm120::g_switched_skips.load();
}

extern "C" __attribute__((visibility("default"))) void XSm120DumpStreams()
{
    xsched::cuda::sm120::Sm120TrapEngine::DumpAll("XSm120DumpStreams");
}

/// Number of recovery pulses fired so far (PreemptStream stall recovery).
// D3: explicit suspension batch for tests (the scheduler executor uses preempt::SuspendBatch). Both
// are no-ops unless XSCHED_SM120_BATCH_PREEMPT=1.
extern "C" __attribute__((visibility("default"))) void XSm120SuspendBatchBegin()
{
    xsched::cuda::sm120::batch::Begin();
}

extern "C" __attribute__((visibility("default"))) void XSm120SuspendBatchEnd()
{
    xsched::cuda::sm120::batch::End();
}

extern "C" __attribute__((visibility("default"))) uint64_t XSm120FenceSettles()
{
    return xsched::cuda::sm120::g_fence_settles.load();
}

extern "C" __attribute__((visibility("default"))) uint64_t XSm120FenceResettles()
{
    return xsched::cuda::sm120::g_fence_resettles.load();
}

// N2: Level-3 device memory of this process: control blocks, live arenas, retired (not yet freed)
// arenas, and the number of stream contexts.
extern "C" __attribute__((visibility("default"))) void XSm120MemStats(uint64_t *ctrl, uint64_t *arena, uint64_t *retired,
                                                                      uint64_t *streams)
{
    size_t c = 0, a = 0, r = 0, n = 0;
    std::vector<std::shared_ptr<xsched::cuda::sm120::Sm120TrapEngine>> engines;
    {
        std::lock_guard<std::mutex> lock(xsched::cuda::sm120::EngineMapMutex());
        for (auto &kv : xsched::cuda::sm120::EngineMap()) engines.push_back(kv.second);
    }
    for (auto &e : engines) e->AddMemUsage(&c, &a, &r, &n);
    if (ctrl) *ctrl = c;
    if (arena) *arena = a;
    if (retired) *retired = r;
    if (streams) *streams = n;
}

// R2-25 diagnostics: CTA state entries left non-zero on idle Level-3 streams (should be 0). Streams that are
// running, suspended or in a round are skipped; the third output is reserved (always 0).
extern "C" __attribute__((visibility("default"))) void XSm120DebugStaleCtaStates(uint64_t *stale, uint64_t *scanned,
                                                                                 uint64_t *busy_streams)
{
    uint64_t st = 0, sc = 0, busy = 0;
    std::vector<std::shared_ptr<xsched::cuda::sm120::Sm120TrapEngine>> engines;
    {
        std::lock_guard<std::mutex> lock(xsched::cuda::sm120::EngineMapMutex());
        for (auto &kv : xsched::cuda::sm120::EngineMap()) engines.push_back(kv.second);
    }
    for (auto &e : engines) e->DebugStaleCtaStates(&st, &sc, &busy);
    if (stale) *stale = st;
    if (scanned) *scanned = sc;
    if (busy_streams) *busy_streams = busy;
}

// R2-30: suspensions after a completed restore that took the short settle instead of 30 + poll + 30 us.
extern "C" __attribute__((visibility("default"))) uint64_t XSm120SettledRestoreFast()
{
    return xsched::cuda::sm120::g_settled_restore_fast.load();
}

extern "C" __attribute__((visibility("default"))) void XSm120HeartbeatStats(uint64_t *gates, uint64_t *timeouts)
{
    if (gates) *gates = xsched::cuda::sm120::g_hb_gates.load();
    if (timeouts) *timeouts = xsched::cuda::sm120::g_hb_timeouts.load();
}

extern "C" __attribute__((visibility("default"))) void XSm120BatchStats(uint64_t *ops, uint64_t *streams)
{
    if (ops) *ops = xsched::cuda::sm120::g_batch_ops.load();
    if (streams) *streams = xsched::cuda::sm120::g_batch_streams.load();
}

extern "C" __attribute__((visibility("default"))) uint64_t XSm120RecoveryPulses()
{
    return xsched::cuda::sm120::g_recovery_pulses.load();
}

/// Number of BAR0 pulses this process has fired (tests: pulses were not withheld).
// Phase B6 (2026-12, mechanism decomposition of DEF-27; TEST ONLY): fire one BAR0 pulse for the
// current context's engine WITHOUT writing any cmd. Every resident warp traps and returns through
// the cmd == 0 no-op path; nothing is evicted. Same safety checks as a real pulse (engine pulse mutex,
// host-wide pulse lock, DEF-40 tenant check). Returns 0 = fired, -1 no engine, -2 withheld (foreign
// context present), -3 pulse failed.
extern "C" __attribute__((visibility("default"))) int XSm120TestNoopPulse2(CUcontext ctx, int fenced);

extern "C" __attribute__((visibility("default"))) int XSm120TestNoopPulse(CUcontext ctx)
{
    return XSm120TestNoopPulse2(ctx, 0);
}

extern "C" __attribute__((visibility("default"))) int XSm120TestNoopPulse2(CUcontext ctx, int fenced)
{
    using namespace xsched::cuda::sm120;
    // The caller passes the context explicitly (the pulsing thread need not have it current).
    if (ctx == nullptr && (xsched::cuda::Driver::CtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr)) return -1;
    auto eng = Sm120TrapEngine::Instance(ctx);
    if (!eng || !eng->IsReady()) return -1;
    CUdevice dev = eng->Device();
    std::lock_guard<std::mutex> pulse_lock(eng->PulseMutex());
    HostPulseGuard host_lock;
    host_lock.Lock(dev);
    if (!TenantGuard::Instance().PulseAllowed(dev)) return -2;
    const uint32_t hold = (fenced >= 2) ? eng->BeginPulseHold() : 0;   // 2 = hold + fence
    if (fenced) eng->ResidencyFence();
    const bool ok = eng->FireEvictPulse();
    eng->EndPulseHold(hold);
    return ok ? 0 : -3;
}

// A4: per-stage time of PreemptStream / PrepareRestore (process-wide). Fills up to n slots indexed by
// stage number; returns the number of slots.
extern "C" __attribute__((visibility("default"))) int XSm120StageStats(uint64_t *sum_ns, uint64_t *cnt,
                                                                        uint64_t *max_ns, int n)
{
    const int k = std::min(n, xsched::cuda::sm120::kStageSlotsExport);
    for (int i = 0; i < k; ++i) {
        if (sum_ns) sum_ns[i] = xsched::cuda::sm120::g_stage_ns_export(i);
        if (cnt) cnt[i] = xsched::cuda::sm120::g_stage_cnt_export(i);
        if (max_ns) max_ns[i] = xsched::cuda::sm120::g_stage_max_export(i);
    }
    return k;
}

extern "C" __attribute__((visibility("default"))) uint64_t XSm120Pulses()
{
    return xsched::cuda::sm120::g_pulses_fired.load();
}
