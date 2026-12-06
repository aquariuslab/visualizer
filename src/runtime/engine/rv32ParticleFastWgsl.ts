/**
 * Aquarius Substrate-First — High-Throughput Hardware WebGPU WGSL RV32IMA-on-Pass-H-Particles Kernel
 * (`src/client/runtime/engine/rv32ParticleFastWgsl.ts`)
 *
 * Executes the complete architectural RV32IMA + Zicsr + Zicntr + M/U-mode + CLINT + 16550A UART
 * + SYSCON specification (`aquarius-rv32/src/ref_rv32ima.h`) strictly on the GPU-private Pass H
 * 5D particle buffers (`core_coords`, `page_meta`, `ram_pool`, `uart_io`, `st`) using the exact
 * same Group 0 bind group layout and Pass H 5D EFT encode/decode functions as
 * `RV32_PARTICLE_PASS_H_WGSL` (zero shadow integer RAM buffer, zero WebGPU extensions).
 *
 * Architecture (v5 — Zero-Call / Zero-Spill Scalar Inner Loop + 32-Thread 128B Pass H Lines):
 *   - `@workgroup_size(32)`: single hardware SIMDgroup/warp; 100% lane utilization on every 128B
 *     (32-particle) Pass H line fill and selective per-word dirty flush.
 *   - `tg_ic[32 * 32]`   = 4,096 B (32 direct-mapped 128-byte instruction lines; O(1) MRU hit).
 *   - `tg_dc[64 * 32]`   = 8,192 B (64 direct-mapped 128-byte data lines; O(1) lookup).
 *   - `tg_dc_dirty[64]`  =   256 B (32-bit per-word dirty mask; only written words re-encoded!).
 *   - `tg_x[32]`         =   128 B (RV32 x0..x31 in on-chip SRAM; zero thread-local stack spill).
 *   - `tg_latch[51]`     =   204 B (51 Pass H core latch words).
 *   - Total workgroup mem = 13,560 B <= 16,384 B WebGPU 1.0 portable minimum.
 *   - The inner `while` loop touches ZERO `var<private>` globals, ZERO `var<storage>` buffers,
 *     and makes ZERO function calls — all cold paths (cache refills, MMIO, unaligned memory,
 *     RV32M, RV32A, SYSTEM/CSR, traps) break out and execute outside the hot loop, preventing
 *     Metal LLVM inlining/register-spilling while preserving 100% bit-exact SHA-256 parity.
 */

import { RV32_PARTICLE_PASS_H_WGSL } from './wgslSources.ts';

const PASS_H_LINES = RV32_PARTICLE_PASS_H_WGSL.split('\n');

// Slice 1: constants, structs, and Group 0 bindings (lines 1..191; omits Group 1 & tg_sig)
const SHARED_HEADER_AND_BINDINGS = PASS_H_LINES.slice(0, 191).join('\n');

// Slice 2: 64-bit counters, Theorem A13 MUX tree, exact Pass H 5D EFT encode/decode (lines 203..544)
const SHARED_PASS_H_MATH = PASS_H_LINES.slice(202, 544).join('\n');

const FAST_PARTICLE_STEP_BODY = /* wgsl */ `
// ============================================================================
// v5 Zero-Spill Hot-Loop + 32-Thread 128B Pass H RV32IMA GPU Kernel
// ============================================================================

const RV32_CLINT_BASE_U: u32 = 0x11000000u;
const RV32_SYSCON_ADDR_U: u32 = 0x11100000u;
const RV32_MISA_VAL_U: u32 = 0x40101101u;
const MSTATUS_MIE_BIT_U: u32 = 1u << 3u;
const MSTATUS_MPIE_BIT_U: u32 = 1u << 7u;
const MSTATUS_MPP_MASK_U: u32 = 3u << 11u;
const MIP_MSIP_BIT_U: u32 = 1u << 3u;
const MIP_MTIP_BIT_U: u32 = 1u << 7u;
const MIP_MEIP_BIT_U: u32 = 1u << 11u;
const MIE_WR_MASK_U: u32 = MIP_MSIP_BIT_U | MIP_MTIP_BIT_U | MIP_MEIP_BIT_U;

const FAST_WG_SIZE: u32 = 32u;
const IC_SLOTS: u32 = 32u;
const IC_MASK: u32 = 31u;
const DC_SLOTS: u32 = 64u;
const DC_MASK: u32 = 63u;
const LINE_WORDS: u32 = 32u; // 128 bytes = 32 Pass H particles = 1 per thread across all 32 lanes!

const REQ_DONE: u32 = 0u;
const REQ_FILL_IC: u32 = 1u;
const REQ_FILL_DC: u32 = 2u;

const COLD_OK: u32 = 0u;
const COLD_REFILL: u32 = 1u;
const COLD_STOP: u32 = 2u;

var<workgroup> tg_ic: array<u32, 1024>;      // 32 x 32 words (4 KiB)
var<workgroup> tg_dc: array<u32, 2048>;      // 64 x 32 words (8 KiB)
var<workgroup> tg_ic_tag: array<u32, 32>;
var<workgroup> tg_dc_tag: array<u32, 64>;
var<workgroup> tg_dc_phys: array<u32, 64>;
var<workgroup> tg_dc_dirty: array<u32, 64>;  // 32-bit per-word dirty bitmask
var<workgroup> tg_x: array<u32, 32>;         // RV32 x0..x31 in on-chip SRAM
var<workgroup> tg_latch: array<u32, 51>;

var<workgroup> tg_req_op: u32;
var<workgroup> tg_req_slot: u32;
var<workgroup> tg_req_line: u32;
var<workgroup> tg_req_alloc: u32;
var<workgroup> tg_req_in_dc: u32;
var<workgroup> tg_flush_mask: u32;
var<workgroup> tg_flush_slot: u32;
var<workgroup> tg_flush_line: u32;
var<workgroup> tg_flush_phys: u32;
var<workgroup> tg_step_base: u32;

// Thread-0 private architectural CSRs & mirrored state (touched ONLY outside inner hot loop!)
var<private> r_pc: u32;
var<private> r_priv: u32;
var<private> r_wfi: u32;
var<private> r_mstatus: u32;
var<private> r_mie: u32;
var<private> r_mtvec: u32;
var<private> r_mcounteren: u32;
var<private> r_mcountinhibit: u32;
var<private> r_mscratch: u32;
var<private> r_mepc: u32;
var<private> r_mcause: u32;
var<private> r_mtval: u32;
var<private> r_mcycle_lo: u32;
var<private> r_mcycle_hi: u32;
var<private> r_minstret_lo: u32;
var<private> r_minstret_hi: u32;
var<private> r_mtime_lo: u32;
var<private> r_mtime_hi: u32;
var<private> r_mtimecmp_lo: u32;
var<private> r_mtimecmp_hi: u32;
var<private> r_msip: u32;
var<private> r_lr_valid: u32;
var<private> r_lr_addr: u32;

var<private> l_batch_insns: u32;
var<private> l_batch_cycles: u32;
var<private> l_status_code: u32;
var<private> l_ext_meip: u32;
var<private> l_stop_syscon: u32;
var<private> l_stop_prompt: u32;
var<private> l_uart_rx_valid: u32;
var<private> l_uart_rx_byte: u32;
var<private> l_uart_rx_head: u32;
var<private> l_uart_rx_tail: u32;
var<private> l_uart_tx_count: u32;
var<private> l_uart_prev_nl: u32;
var<private> l_syscon_written: u32;
var<private> l_prompt_detected: u32;
var<private> l_ram_size_bytes: u32;
var<private> l_word_reads: u32;
var<private> l_word_writes: u32;

fn extract_bits_tg_latch(bit_offset: u32, width: u32) -> u32 {
    var v: u32 = 0u;
    for (var i: u32 = 0u; i < width; i = i + 1u) {
        let li: u32 = bit_offset + i;
        if (((tg_latch[li >> 5u] >> (li & 31u)) & 1u) != 0u) {
            v = v | (1u << i);
        }
    }
    return v;
}

fn write_bits_tg_latch(bit_offset: u32, width: u32, val: u32) {
    for (var i: u32 = 0u; i < width; i = i + 1u) {
        let li: u32 = bit_offset + i;
        let wi: u32 = li >> 5u;
        let bit: u32 = 1u << (li & 31u);
        if (((val >> i) & 1u) != 0u) {
            tg_latch[wi] = tg_latch[wi] | bit;
        } else {
            tg_latch[wi] = tg_latch[wi] & (~bit);
        }
    }
}

fn unpack_arch_from_tg_latch() {
    for (var r: u32 = 0u; r < 32u; r = r + 1u) {
        tg_x[r] = extract_bits_tg_latch(cfg.bus2.z + r * 32u, 32u);
    }
    tg_x[0] = 0u;
    r_pc = extract_bits_tg_latch(cfg.bus2.y, 32u);
    r_priv = extract_bits_tg_latch(cfg.bus2.w, 1u);
    r_wfi = extract_bits_tg_latch(cfg.arch0.x, 1u);
    r_mstatus =
        select(0u, MSTATUS_MIE_BIT_U, extract_bits_tg_latch(cfg.arch0.y, 1u) != 0u) |
        select(0u, MSTATUS_MPIE_BIT_U, extract_bits_tg_latch(cfg.arch0.z, 1u) != 0u) |
        select(0u, MSTATUS_MPP_MASK_U, extract_bits_tg_latch(cfg.arch0.w, 1u) != 0u);
    r_mie =
        select(0u, MIP_MSIP_BIT_U, extract_bits_tg_latch(cfg.arch1.x, 1u) != 0u) |
        select(0u, MIP_MTIP_BIT_U, extract_bits_tg_latch(cfg.arch1.y, 1u) != 0u) |
        select(0u, MIP_MEIP_BIT_U, extract_bits_tg_latch(cfg.arch1.z, 1u) != 0u);
    r_mtvec =
        (extract_bits_tg_latch(cfg.arch1.w, cfg.arch2.x) << 2u) |
        extract_bits_tg_latch(cfg.arch2.y, 1u);
    r_mcounteren = extract_bits_tg_latch(cfg.arch2.z, cfg.arch2.w);
    r_mcountinhibit =
        select(0u, 1u, extract_bits_tg_latch(cfg.arch3.x, 1u) != 0u) |
        select(0u, 4u, extract_bits_tg_latch(cfg.arch3.y, 1u) != 0u);
    r_mscratch = extract_bits_tg_latch(cfg.arch3.z, 32u);
    r_mepc = extract_bits_tg_latch(cfg.arch3.w, cfg.arch4.x) << 2u;
    r_mcause = extract_bits_tg_latch(cfg.arch4.y, 32u);
    r_mtval = extract_bits_tg_latch(cfg.arch4.z, 32u);
    r_mcycle_lo = extract_bits_tg_latch(cfg.arch4.w, 32u);
    r_mcycle_hi = extract_bits_tg_latch(cfg.arch4.w + 32u, 32u);
    r_minstret_lo = extract_bits_tg_latch(cfg.arch5.x, 32u);
    r_minstret_hi = extract_bits_tg_latch(cfg.arch5.x + 32u, 32u);
    r_mtime_lo = extract_bits_tg_latch(cfg.arch5.y, 32u);
    r_mtime_hi = extract_bits_tg_latch(cfg.arch5.y + 32u, 32u);
    r_mtimecmp_lo = extract_bits_tg_latch(cfg.arch5.z, 32u);
    r_mtimecmp_hi = extract_bits_tg_latch(cfg.arch5.z + 32u, 32u);
    r_msip = extract_bits_tg_latch(cfg.arch5.w, 1u);
    r_lr_valid = extract_bits_tg_latch(cfg.arch6.x, 1u);
    r_lr_addr = extract_bits_tg_latch(cfg.arch6.y, cfg.arch6.z) << 2u;
}

fn pack_arch_to_tg_latch() {
    tg_x[0] = 0u;
    for (var r: u32 = 0u; r < 32u; r = r + 1u) {
        write_bits_tg_latch(cfg.bus2.z + r * 32u, 32u, tg_x[r]);
    }
    write_bits_tg_latch(cfg.bus2.y, 32u, r_pc);
    write_bits_tg_latch(cfg.bus2.w, 1u, r_priv & 1u);
    write_bits_tg_latch(cfg.arch0.x, 1u, r_wfi & 1u);
    write_bits_tg_latch(cfg.arch0.y, 1u, select(0u, 1u, (r_mstatus & MSTATUS_MIE_BIT_U) != 0u));
    write_bits_tg_latch(cfg.arch0.z, 1u, select(0u, 1u, (r_mstatus & MSTATUS_MPIE_BIT_U) != 0u));
    write_bits_tg_latch(cfg.arch0.w, 1u, select(0u, 1u, (r_mstatus & MSTATUS_MPP_MASK_U) == MSTATUS_MPP_MASK_U));
    write_bits_tg_latch(cfg.arch1.x, 1u, select(0u, 1u, (r_mie & MIP_MSIP_BIT_U) != 0u));
    write_bits_tg_latch(cfg.arch1.y, 1u, select(0u, 1u, (r_mie & MIP_MTIP_BIT_U) != 0u));
    write_bits_tg_latch(cfg.arch1.z, 1u, select(0u, 1u, (r_mie & MIP_MEIP_BIT_U) != 0u));
    write_bits_tg_latch(cfg.arch1.w, cfg.arch2.x, r_mtvec >> 2u);
    write_bits_tg_latch(cfg.arch2.y, 1u, r_mtvec & 1u);
    write_bits_tg_latch(cfg.arch2.z, cfg.arch2.w, r_mcounteren);
    write_bits_tg_latch(cfg.arch3.x, 1u, select(0u, 1u, (r_mcountinhibit & 1u) != 0u));
    write_bits_tg_latch(cfg.arch3.y, 1u, select(0u, 1u, (r_mcountinhibit & 4u) != 0u));
    write_bits_tg_latch(cfg.arch3.z, 32u, r_mscratch);
    write_bits_tg_latch(cfg.arch3.w, cfg.arch4.x, r_mepc >> 2u);
    write_bits_tg_latch(cfg.arch4.y, 32u, r_mcause);
    write_bits_tg_latch(cfg.arch4.z, 32u, r_mtval);
    write_bits_tg_latch(cfg.arch4.w, 32u, r_mcycle_lo);
    write_bits_tg_latch(cfg.arch4.w + 32u, 32u, r_mcycle_hi);
    write_bits_tg_latch(cfg.arch5.x, 32u, r_minstret_lo);
    write_bits_tg_latch(cfg.arch5.x + 32u, 32u, r_minstret_hi);
    write_bits_tg_latch(cfg.arch5.y, 32u, r_mtime_lo);
    write_bits_tg_latch(cfg.arch5.y + 32u, 32u, r_mtime_hi);
    write_bits_tg_latch(cfg.arch5.z, 32u, r_mtimecmp_lo);
    write_bits_tg_latch(cfg.arch5.z + 32u, 32u, r_mtimecmp_hi);
    write_bits_tg_latch(cfg.arch5.w, 1u, r_msip & 1u);
    write_bits_tg_latch(cfg.arch6.x, 1u, r_lr_valid & 1u);
    write_bits_tg_latch(cfg.arch6.y, cfg.arch6.z, r_lr_addr >> 2u);
}

fn u64_ge(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> bool {
    return (a_hi > b_hi) || (a_hi == b_hi && a_lo >= b_lo);
}

fn fold_dt(dt: u32) {
    if (dt == 0u) { return; }
    if ((r_mcountinhibit & 1u) == 0u) {
        let mc = add_u64_pair(r_mcycle_lo, r_mcycle_hi, dt);
        r_mcycle_lo = mc.x; r_mcycle_hi = mc.y;
    }
    if ((r_mcountinhibit & 4u) == 0u) {
        let mi = add_u64_pair(r_minstret_lo, r_minstret_hi, dt);
        r_minstret_lo = mi.x; r_minstret_hi = mi.y;
    }
    let mt = add_u64_pair(r_mtime_lo, r_mtime_hi, dt);
    r_mtime_lo = mt.x; r_mtime_hi = mt.y;
    l_batch_cycles = l_batch_cycles + dt;
    l_batch_insns = l_batch_insns + dt;
    l_word_reads = l_word_reads + dt;
}

fn raise_trap(pc: u32, cause: u32, tval: u32) {
    r_mepc = pc & (~3u);
    r_mcause = cause;
    r_mtval = tval;
    let mie_bit: u32 = select(0u, MSTATUS_MPIE_BIT_U, (r_mstatus & MSTATUS_MIE_BIT_U) != 0u);
    let mpp_bits: u32 = select(0u, MSTATUS_MPP_MASK_U, r_priv != 0u);
    r_mstatus = mie_bit | mpp_bits;
    r_priv = 1u;
    r_lr_valid = 0u;
    r_pc = r_mtvec & (~3u);
    if ((r_mcountinhibit & 1u) == 0u) {
        let mc = add_u64_pair(r_mcycle_lo, r_mcycle_hi, 1u);
        r_mcycle_lo = mc.x; r_mcycle_hi = mc.y;
    }
    let mt = add_u64_pair(r_mtime_lo, r_mtime_hi, 1u);
    r_mtime_lo = mt.x; r_mtime_hi = mt.y;
    l_batch_cycles = l_batch_cycles + 1u;
    l_batch_insns = l_batch_insns + 1u;
}

fn fast_arch_mip() -> u32 {
    var mip: u32 = 0u;
    if ((r_msip & 1u) != 0u) { mip = mip | MIP_MSIP_BIT_U; }
    if (u64_ge(r_mtime_lo, r_mtime_hi, r_mtimecmp_lo, r_mtimecmp_hi)) { mip = mip | MIP_MTIP_BIT_U; }
    if ((l_ext_meip & 1u) != 0u) { mip = mip | MIP_MEIP_BIT_U; }
    return mip;
}

fn fast_addr_is_ram(addr: u32, size: u32) -> bool {
    if (addr < RV32_RAM_BASE_U) { return false; }
    let ofs: u32 = addr - RV32_RAM_BASE_U;
    return (ofs <= l_ram_size_bytes) && (size <= (l_ram_size_bytes - ofs));
}

fn fast_addr_is_mmio(addr: u32) -> bool {
    if (addr >= RV32_UART_BASE_U && addr < RV32_UART_BASE_U + 8u) { return true; }
    if (addr == RV32_CLINT_BASE_U ||
        addr == RV32_CLINT_BASE_U + 0x4000u ||
        addr == RV32_CLINT_BASE_U + 0x4004u ||
        addr == RV32_CLINT_BASE_U + 0xBFF8u ||
        addr == RV32_CLINT_BASE_U + 0xBFFCu) { return true; }
    if (addr == RV32_SYSCON_ADDR_U) { return true; }
    return false;
}

fn fast_mmio_read(addr: u32) -> u32 {
    if (l_uart_rx_valid == 0u && l_uart_rx_head != l_uart_rx_tail) {
        l_uart_rx_byte = uart_io[l_uart_rx_head % RV32_UART_BUF_CAP] & 0xFFu;
        l_uart_rx_head = l_uart_rx_head + 1u;
        l_uart_rx_valid = 1u;
    }
    if (addr == RV32_UART_BASE_U) {
        if (l_uart_rx_valid != 0u) {
            let b: u32 = l_uart_rx_byte;
            l_uart_rx_valid = 0u;
            return b;
        }
        return 0u;
    }
    if (addr == RV32_UART_BASE_U + 5u) {
        return 0x60u | select(0u, 1u, l_uart_rx_valid != 0u);
    }
    if (addr == RV32_CLINT_BASE_U) { return r_msip & 1u; }
    if (addr == RV32_CLINT_BASE_U + 0x4000u) { return r_mtimecmp_lo; }
    if (addr == RV32_CLINT_BASE_U + 0x4004u) { return r_mtimecmp_hi; }
    if (addr == RV32_CLINT_BASE_U + 0xBFF8u) { return r_mtime_lo; }
    if (addr == RV32_CLINT_BASE_U + 0xBFFCu) { return r_mtime_hi; }
    return 0u;
}

fn mulhu32(a: u32, b: u32) -> u32 {
    let a0: u32 = a & 0xFFFFu;
    let a1: u32 = a >> 16u;
    let b0: u32 = b & 0xFFFFu;
    let b1: u32 = b >> 16u;
    let p00: u32 = a0 * b0;
    let p01: u32 = a0 * b1;
    let p10: u32 = a1 * b0;
    let p11: u32 = a1 * b1;
    let mid: u32 = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    return p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
}

fn exec_muldiv(funct3: u32, rs1: u32, rs2: u32) -> u32 {
    switch (funct3) {
        case 0u: { return rs1 * rs2; }
        case 1u: {
            var hi: u32 = mulhu32(rs1, rs2);
            if ((rs1 & 0x80000000u) != 0u) { hi = hi - rs2; }
            if ((rs2 & 0x80000000u) != 0u) { hi = hi - rs1; }
            return hi;
        }
        case 2u: {
            var hi: u32 = mulhu32(rs1, rs2);
            if ((rs1 & 0x80000000u) != 0u) { hi = hi - rs2; }
            return hi;
        }
        case 3u: { return mulhu32(rs1, rs2); }
        case 4u: {
            let b: i32 = bitcast<i32>(rs2);
            if (b == 0) { return 0xFFFFFFFFu; }
            if (rs1 == 0x80000000u && rs2 == 0xFFFFFFFFu) { return 0x80000000u; }
            return bitcast<u32>(bitcast<i32>(rs1) / b);
        }
        case 5u: { return select(rs1 / max(rs2, 1u), 0xFFFFFFFFu, rs2 == 0u); }
        case 6u: {
            let b: i32 = bitcast<i32>(rs2);
            if (b == 0) { return rs1; }
            if (rs1 == 0x80000000u && rs2 == 0xFFFFFFFFu) { return 0u; }
            return bitcast<u32>(bitcast<i32>(rs1) % b);
        }
        default: { return select(rs1 % max(rs2, 1u), rs1, rs2 == 0u); }
    }
}

fn dc_write_word_masked(slot: u32, line_tag: u32, w: u32, val: u32, byte_mask: u32) {
    var bit_mask: u32 = 0u;
    if ((byte_mask & 1u) != 0u) { bit_mask = bit_mask | 0x000000FFu; }
    if ((byte_mask & 2u) != 0u) { bit_mask = bit_mask | 0x0000FF00u; }
    if ((byte_mask & 4u) != 0u) { bit_mask = bit_mask | 0x00FF0000u; }
    if ((byte_mask & 8u) != 0u) { bit_mask = bit_mask | 0xFF000000u; }
    if (bit_mask == 0u) { return; }

    let idx: u32 = (slot << 5u) | w;
    let next_w: u32 = (tg_dc[idx] & (~bit_mask)) | (val & bit_mask);
    tg_dc[idx] = next_w;
    tg_dc_dirty[slot] = tg_dc_dirty[slot] | (1u << w);

    let ic_slot: u32 = line_tag & IC_MASK;
    if (tg_ic_tag[ic_slot] == line_tag) {
        tg_ic[(ic_slot << 5u) | w] = next_w;
    }
}

fn ensure_dc_line(line_tag: u32, is_write: bool) -> u32 {
    let slot: u32 = line_tag & DC_MASK;
    if (tg_dc_tag[slot] == line_tag) {
        if (!is_write || tg_dc_phys[slot] != RV32_UNALLOC_PAGE_U) {
            return slot;
        }
        let page: u32 = line_tag >> 5u;
        let cur_phys: u32 = page_meta[page];
        if (cur_phys != RV32_UNALLOC_PAGE_U) {
            tg_dc_phys[slot] = cur_phys;
            return slot;
        }
        if (st.allocated_pages >= cfg.mem1.x) {
            l_status_code = RV32_STATUS_POOL_EXHAUSTED;
            st.fault_addr = RV32_RAM_BASE_U + (page << 12u);
            tg_req_op = REQ_DONE;
            return RV32_UNALLOC_PAGE_U;
        }
        tg_flush_mask = 0u;
        tg_req_op = REQ_FILL_DC;
        tg_req_slot = slot;
        tg_req_line = line_tag;
        tg_req_alloc = 1u;
        return RV32_UNALLOC_PAGE_U;
    }

    let page: u32 = line_tag >> 5u;
    let phys: u32 = page_meta[page];
    if (is_write && phys == RV32_UNALLOC_PAGE_U && st.allocated_pages >= cfg.mem1.x) {
        l_status_code = RV32_STATUS_POOL_EXHAUSTED;
        st.fault_addr = RV32_RAM_BASE_U + (page << 12u);
        tg_req_op = REQ_DONE;
        return RV32_UNALLOC_PAGE_U;
    }

    let dirty_m: u32 = tg_dc_dirty[slot];
    if (dirty_m != 0u && tg_dc_tag[slot] != RV32_UNALLOC_PAGE_U && tg_dc_phys[slot] != RV32_UNALLOC_PAGE_U) {
        tg_flush_mask = dirty_m;
        tg_flush_slot = slot;
        tg_flush_line = tg_dc_tag[slot];
        tg_flush_phys = tg_dc_phys[slot];
        tg_step_base = st.step_counter;
    } else {
        tg_flush_mask = 0u;
    }
    tg_req_op = REQ_FILL_DC;
    tg_req_slot = slot;
    tg_req_line = line_tag;
    tg_req_alloc = select(0u, 1u, is_write && phys == RV32_UNALLOC_PAGE_U);
    return RV32_UNALLOC_PAGE_U;
}

fn retire_one_cold(next_pc: u32, cycs: u32, suppress_mcycle: bool, suppress_minstret: bool, suppress_mtime: bool, pre_inh: u32) {
    r_pc = next_pc;
    if (!suppress_minstret && (pre_inh & 4u) == 0u) {
        let mi = add_u64_pair(r_minstret_lo, r_minstret_hi, 1u);
        r_minstret_lo = mi.x; r_minstret_hi = mi.y;
    }
    if (!suppress_mcycle && (pre_inh & 1u) == 0u) {
        let mc = add_u64_pair(r_mcycle_lo, r_mcycle_hi, cycs);
        r_mcycle_lo = mc.x; r_mcycle_hi = mc.y;
    }
    if (!suppress_mtime) {
        let mt = add_u64_pair(r_mtime_lo, r_mtime_hi, cycs);
        r_mtime_lo = mt.x; r_mtime_hi = mt.y;
    }
    l_batch_cycles = l_batch_cycles + cycs;
    l_batch_insns = l_batch_insns + 1u;
    l_word_reads = l_word_reads + 1u;
}

fn exec_cold_instruction(pc: u32, ir: u32) -> u32 {
    let op: u32 = ir & 0x7Fu;
    let rd: u32 = (ir >> 7u) & 0x1Fu;
    let f3: u32 = (ir >> 12u) & 7u;
    let rs1_id: u32 = (ir >> 15u) & 0x1Fu;
    let rs2_id: u32 = (ir >> 20u) & 0x1Fu;
    let rs1: u32 = tg_x[rs1_id];
    let rs2: u32 = tg_x[rs2_id];
    let pre_inh: u32 = r_mcountinhibit;

    if (op == 0x03u) { // Slow LOAD (miss, unaligned, MMIO, or fault)
        var size: u32 = 0u;
        var is_signed: bool = false;
        switch (f3) {
            case 0u: { size = 1u; is_signed = true; }
            case 1u: { size = 2u; is_signed = true; }
            case 2u: { size = 4u; is_signed = false; }
            case 4u: { size = 1u; is_signed = false; }
            case 5u: { size = 2u; is_signed = false; }
            default: { l_word_reads = l_word_reads + 1u; raise_trap(pc, 2u, ir); return COLD_OK; }
        }
        let addr: u32 = rs1 + bitcast<u32>(bitcast<i32>(ir) >> 20u);
        if (fast_addr_is_mmio(addr)) {
            if (size != 4u && (addr < RV32_UART_BASE_U || addr >= RV32_UART_BASE_U + 8u)) {
                l_word_reads = l_word_reads + 1u; raise_trap(pc, 4u, addr); return COLD_OK;
            }
            var val: u32 = fast_mmio_read(addr);
            if (size == 1u) {
                val = val & 0xFFu;
                if (is_signed && (val & 0x80u) != 0u) { val = val | 0xFFFFFF00u; }
            } else if (size == 2u) {
                val = val & 0xFFFFu;
                if (is_signed && (val & 0x8000u) != 0u) { val = val | 0xFFFF0000u; }
            }
            if (rd != 0u) { tg_x[rd] = val; }
            retire_one_cold(pc + 4u, 1u, false, false, false, pre_inh);
            return COLD_OK;
        }
        if (!fast_addr_is_ram(addr, size)) {
            l_word_reads = l_word_reads + 1u; raise_trap(pc, 5u, addr); return COLD_OK;
        }
        let ofs: u32 = addr - RV32_RAM_BASE_U;
        let bo: u32 = ofs & 3u;
        let l0: u32 = ofs >> 7u;
        let spans: bool = (bo + size) > 4u;
        let l1: u32 = (ofs + 4u) >> 7u;
        let s0: u32 = ensure_dc_line(l0, false);
        if (s0 == RV32_UNALLOC_PAGE_U) { return COLD_REFILL; }
        var s1: u32 = s0;
        if (spans && l1 != l0) {
            s1 = ensure_dc_line(l1, false);
            if (s1 == RV32_UNALLOC_PAGE_U) { return COLD_REFILL; }
        }
        let w0: u32 = tg_dc[(s0 << 5u) | ((ofs >> 2u) & 31u)];
        l_word_reads = l_word_reads + 1u;
        var raw: u32 = w0 >> (bo * 8u);
        if (spans) {
            let w1: u32 = tg_dc[(s1 << 5u) | (((ofs + 4u) >> 2u) & 31u)];
            l_word_reads = l_word_reads + 1u;
            raw = raw | (w1 << ((4u - bo) * 8u));
        }
        if (size == 1u) {
            raw = raw & 0xFFu;
            if (is_signed && (raw & 0x80u) != 0u) { raw = raw | 0xFFFFFF00u; }
        } else if (size == 2u) {
            raw = raw & 0xFFFFu;
            if (is_signed && (raw & 0x8000u) != 0u) { raw = raw | 0xFFFF0000u; }
        }
        if (rd != 0u) { tg_x[rd] = raw; }
        retire_one_cold(pc + 4u, 1u, false, false, false, pre_inh);
        return COLD_OK;
    }

    if (op == 0x23u) { // Slow STORE (miss, unaligned, MMIO, or fault)
        var size: u32 = 0u;
        if (f3 == 0u) { size = 1u; }
        else if (f3 == 1u) { size = 2u; }
        else if (f3 == 2u) { size = 4u; }
        else { l_word_reads = l_word_reads + 1u; raise_trap(pc, 2u, ir); return COLD_OK; }
        var imm: u32 = rd | (((ir >> 25u) & 0x7Fu) << 5u);
        if ((imm & 0x800u) != 0u) { imm = imm | 0xFFFFF000u; }
        let addr: u32 = rs1 + imm;
        if (fast_addr_is_mmio(addr)) {
            if (size != 4u && (addr < RV32_UART_BASE_U || addr >= RV32_UART_BASE_U + 8u)) {
                l_word_reads = l_word_reads + 1u; raise_trap(pc, 6u, addr); return COLD_OK;
            }
            var suppress_mtime: bool = false;
            if (addr == RV32_UART_BASE_U) {
                let b: u32 = rs2 & 0xFFu;
                if (l_uart_tx_count < RV32_UART_BUF_CAP) {
                    uart_io[RV32_UART_BUF_CAP + l_uart_tx_count] = b;
                    l_uart_tx_count = l_uart_tx_count + 1u;
                } else {
                    l_status_code = RV32_STATUS_UART_TX_FULL;
                }
                if (l_uart_prev_nl != 0u && (b == 0x23u || b == 0x24u)) { l_prompt_detected = 1u; }
                if (b == 0x0Au || b == 0x0Du) { l_uart_prev_nl = 1u; }
                else if (b != 0x20u && b != 0x2Fu && b != 0x7Eu) { l_uart_prev_nl = 0u; }
            } else if (addr == RV32_CLINT_BASE_U) { r_msip = rs2 & 1u; }
            else if (addr == RV32_CLINT_BASE_U + 0x4000u) { r_mtimecmp_lo = rs2; }
            else if (addr == RV32_CLINT_BASE_U + 0x4004u) { r_mtimecmp_hi = rs2; }
            else if (addr == RV32_CLINT_BASE_U + 0xBFF8u) { r_mtime_lo = rs2; suppress_mtime = true; }
            else if (addr == RV32_CLINT_BASE_U + 0xBFFCu) { r_mtime_hi = rs2; suppress_mtime = true; }
            else if (addr == RV32_SYSCON_ADDR_U) { l_syscon_written = 1u; st.syscon_val = rs2; }
            retire_one_cold(pc + 4u, 1u, false, false, suppress_mtime, pre_inh);
            if (l_status_code == RV32_STATUS_OK) {
                if (l_stop_syscon != 0u && l_syscon_written != 0u) { l_status_code = RV32_STATUS_SYSCON_STOP; return COLD_STOP; }
                if (l_stop_prompt != 0u && l_prompt_detected != 0u) { l_status_code = RV32_STATUS_PROMPT_REACHED; return COLD_STOP; }
            }
            return select(COLD_OK, COLD_STOP, l_status_code != RV32_STATUS_OK);
        }
        if (!fast_addr_is_ram(addr, size)) {
            l_word_reads = l_word_reads + 1u; raise_trap(pc, 7u, addr); return COLD_OK;
        }
        let ofs: u32 = addr - RV32_RAM_BASE_U;
        let bo: u32 = ofs & 3u;
        let l0: u32 = ofs >> 7u;
        let spans: bool = (bo + size) > 4u;
        let l1: u32 = (ofs + 4u) >> 7u;
        let s0: u32 = ensure_dc_line(l0, true);
        if (s0 == RV32_UNALLOC_PAGE_U) { return COLD_REFILL; }
        var s1: u32 = s0;
        if (spans && l1 != l0) {
            s1 = ensure_dc_line(l1, true);
            if (s1 == RV32_UNALLOC_PAGE_U) { return COLD_REFILL; }
        }
        let base_mask: u32 = select(select(1u, 3u, size == 2u), 15u, size == 4u);
        let m0: u32 = (base_mask << bo) & 15u;
        dc_write_word_masked(s0, l0, (ofs >> 2u) & 31u, rs2 << (bo * 8u), m0);
        l_word_writes = l_word_writes + 1u;
        if (spans) {
            let m1: u32 = (base_mask >> (4u - bo)) & 15u;
            dc_write_word_masked(s1, l1, ((ofs + 4u) >> 2u) & 31u, rs2 >> ((4u - bo) * 8u), m1);
            l_word_writes = l_word_writes + 1u;
        }
        retire_one_cold(pc + 4u, 1u, false, false, false, pre_inh);
        return COLD_OK;
    }

    if (op == 0x33u && (ir >> 25u) == 0x01u) { // RV32M (exact 34-cycle RTL parity)
        if (rd != 0u) { tg_x[rd] = exec_muldiv(f3, rs1, rs2); }
        retire_one_cold(pc + 4u, 34u, false, false, false, pre_inh);
        return COLD_OK;
    }

    if (op == 0x2Fu) { // RV32A
        let funct5: u32 = (ir >> 27u) & 0x1Fu;
        let valid_amo: bool = (f3 == 2u) && (
            (funct5 == 0x02u && rs2_id == 0u) ||
            funct5 == 0x03u || funct5 == 0x01u || funct5 == 0x00u ||
            funct5 == 0x04u || funct5 == 0x0Cu || funct5 == 0x08u ||
            funct5 == 0x10u || funct5 == 0x14u || funct5 == 0x18u || funct5 == 0x1Cu);
        if (!valid_amo) { l_word_reads = l_word_reads + 1u; raise_trap(pc, 2u, ir); return COLD_OK; }
        if ((rs1 & 3u) != 0u) { l_word_reads = l_word_reads + 1u; raise_trap(pc, select(6u, 4u, funct5 == 0x02u), rs1); return COLD_OK; }
        if (!fast_addr_is_ram(rs1, 4u)) { l_word_reads = l_word_reads + 1u; raise_trap(pc, select(7u, 5u, funct5 == 0x02u), rs1); return COLD_OK; }
        let ofs: u32 = rs1 - RV32_RAM_BASE_U;
        let l0: u32 = ofs >> 7u;
        let s0: u32 = ensure_dc_line(l0, funct5 != 0x02u);
        if (s0 == RV32_UNALLOC_PAGE_U) { return COLD_REFILL; }
        let w: u32 = (ofs >> 2u) & 31u;
        let oldv: u32 = tg_dc[(s0 << 5u) | w];
        l_word_reads = l_word_reads + 1u;
        var wb_val: u32 = oldv;
        if (funct5 == 0x02u) {
            r_lr_valid = 1u; r_lr_addr = rs1 & (~3u);
        } else if (funct5 == 0x03u) {
            let ok: bool = (r_lr_valid != 0u) && (r_lr_addr == (rs1 & (~3u)));
            r_lr_valid = 0u;
            if (ok) { dc_write_word_masked(s0, l0, w, rs2, 0xFu); l_word_writes = l_word_writes + 1u; wb_val = 0u; }
            else { wb_val = 1u; }
        } else {
            var newv: u32 = rs2;
            if (funct5 == 0x00u) { newv = oldv + rs2; }
            else if (funct5 == 0x04u) { newv = oldv ^ rs2; }
            else if (funct5 == 0x0Cu) { newv = oldv & rs2; }
            else if (funct5 == 0x08u) { newv = oldv | rs2; }
            else if (funct5 == 0x10u) { newv = select(rs2, oldv, bitcast<i32>(oldv) < bitcast<i32>(rs2)); }
            else if (funct5 == 0x14u) { newv = select(rs2, oldv, bitcast<i32>(oldv) > bitcast<i32>(rs2)); }
            else if (funct5 == 0x18u) { newv = select(rs2, oldv, oldv < rs2); }
            else if (funct5 == 0x1Cu) { newv = select(rs2, oldv, oldv > rs2); }
            dc_write_word_masked(s0, l0, w, newv, 0xFu);
            l_word_writes = l_word_writes + 1u;
        }
        if (rd != 0u) { tg_x[rd] = wb_val; }
        retire_one_cold(pc + 4u, 1u, false, false, false, pre_inh);
        return COLD_OK;
    }

    if (op == 0x0Fu) { // FENCE / FENCE.I
        if (f3 == 1u) {
            for (var ic_i: u32 = 0u; ic_i < IC_SLOTS; ic_i = ic_i + 1u) {
                tg_ic_tag[ic_i] = RV32_UNALLOC_PAGE_U;
            }
            retire_one_cold(pc + 4u, 1u, false, false, false, pre_inh);
            return COLD_OK;
        }
        if (f3 == 0u) {
            retire_one_cold(pc + 4u, 1u, false, false, false, pre_inh);
            return COLD_OK;
        }
        l_word_reads = l_word_reads + 1u; raise_trap(pc, 2u, ir); return COLD_OK;
    }

    if (op == 0x73u) { // SYSTEM / Zicsr
        let csr: u32 = (ir >> 20u) & 0xFFFu;
        if (f3 == 0u) {
            if (ir == 0x00000073u) { l_word_reads = l_word_reads + 1u; raise_trap(pc, select(8u, 11u, r_priv != 0u), 0u); return COLD_OK; }
            if (ir == 0x00100073u) { l_word_reads = l_word_reads + 1u; raise_trap(pc, 3u, pc); return COLD_OK; }
            if (ir == 0x30200073u) {
                if (r_priv == 0u) { l_word_reads = l_word_reads + 1u; raise_trap(pc, 2u, ir); return COLD_OK; }
                let mpie: u32 = select(0u, MSTATUS_MIE_BIT_U, (r_mstatus & MSTATUS_MPIE_BIT_U) != 0u);
                let next_priv: u32 = select(0u, 1u, (r_mstatus & MSTATUS_MPP_MASK_U) == MSTATUS_MPP_MASK_U);
                r_mstatus = mpie | MSTATUS_MPIE_BIT_U;
                r_priv = next_priv;
                r_lr_valid = 0u;
                retire_one_cold(r_mepc & (~3u), 1u, false, false, false, pre_inh);
                return COLD_OK;
            }
            if (ir == 0x10500073u) {
                if ((fast_arch_mip() & r_mie) == 0u) { r_wfi = 1u; }
                retire_one_cold(pc + 4u, 1u, false, false, false, pre_inh);
                return COLD_OK;
            }
            l_word_reads = l_word_reads + 1u; raise_trap(pc, 2u, ir); return COLD_OK;
        }
        if (f3 == 4u) { l_word_reads = l_word_reads + 1u; raise_trap(pc, 2u, ir); return COLD_OK; }
        let is_write: bool = (f3 == 1u || f3 == 5u) || (rs1_id != 0u);
        let is_ro: bool = (((csr >> 10u) & 3u) == 3u);
        let min_priv: u32 = (csr >> 8u) & 3u;
        let priv_ok: bool = (r_priv != 0u) || (min_priv == 0u);
        if (!priv_ok || (is_write && is_ro)) { l_word_reads = l_word_reads + 1u; raise_trap(pc, 2u, ir); return COLD_OK; }
        var exists: bool = true;
        var oldv: u32 = 0u;
        switch (csr) {
            case 0x300u: { oldv = r_mstatus; }
            case 0x301u: { oldv = RV32_MISA_VAL_U; }
            case 0x304u: { oldv = r_mie; }
            case 0x305u: { oldv = r_mtvec; }
            case 0x306u: { oldv = r_mcounteren; }
            case 0x320u: { oldv = r_mcountinhibit; }
            case 0x340u: { oldv = r_mscratch; }
            case 0x341u: { oldv = r_mepc; }
            case 0x342u: { oldv = r_mcause; }
            case 0x343u: { oldv = r_mtval; }
            case 0x344u: { oldv = fast_arch_mip(); }
            case 0x3A0u, 0xF11u, 0xF12u, 0xF13u, 0xF14u: { oldv = 0u; }
            case 0x3B0u, 0x7A0u: { oldv = 0xFFFFFFFFu; }
            case 0xB00u: { oldv = r_mcycle_lo; }
            case 0xB80u: { oldv = r_mcycle_hi; }
            case 0xB02u: { oldv = r_minstret_lo; }
            case 0xB82u: { oldv = r_minstret_hi; }
            case 0xC00u: { if (r_priv == 0u && (r_mcounteren & 1u) == 0u) { exists = false; } else { oldv = r_mcycle_lo; } }
            case 0xC80u: { if (r_priv == 0u && (r_mcounteren & 1u) == 0u) { exists = false; } else { oldv = r_mcycle_hi; } }
            case 0xC01u: { if (r_priv == 0u && (r_mcounteren & 2u) == 0u) { exists = false; } else { oldv = r_mtime_lo; } }
            case 0xC81u: { if (r_priv == 0u && (r_mcounteren & 2u) == 0u) { exists = false; } else { oldv = r_mtime_hi; } }
            case 0xC02u: { if (r_priv == 0u && (r_mcounteren & 4u) == 0u) { exists = false; } else { oldv = r_minstret_lo; } }
            case 0xC82u: { if (r_priv == 0u && (r_mcounteren & 4u) == 0u) { exists = false; } else { oldv = r_minstret_hi; } }
            default: { exists = false; }
        }
        if (!exists) { l_word_reads = l_word_reads + 1u; raise_trap(pc, 2u, ir); return COLD_OK; }
        let src: u32 = select(rs1, rs1_id, (f3 & 4u) != 0u);
        var newv: u32 = oldv;
        let op2: u32 = f3 & 3u;
        if (op2 == 1u) { newv = src; }
        else if (op2 == 2u) { newv = oldv | src; }
        else if (op2 == 3u) { newv = oldv & (~src); }
        var suppress_mcycle: bool = false;
        var suppress_minstret: bool = false;
        if (is_write) {
            switch (csr) {
                case 0x300u: {
                    let mpp_m: u32 = select(0u, MSTATUS_MPP_MASK_U, (newv & MSTATUS_MPP_MASK_U) == MSTATUS_MPP_MASK_U);
                    r_mstatus = (newv & (MSTATUS_MIE_BIT_U | MSTATUS_MPIE_BIT_U)) | mpp_m;
                }
                case 0x304u: { r_mie = newv & MIE_WR_MASK_U; }
                case 0x305u: { r_mtvec = newv & (~2u); }
                case 0x306u: { r_mcounteren = newv & 7u; }
                case 0x320u: { r_mcountinhibit = newv & 5u; }
                case 0x340u: { r_mscratch = newv; }
                case 0x341u: { r_mepc = newv & (~3u); }
                case 0x342u: { r_mcause = newv; }
                case 0x343u: { r_mtval = newv; }
                case 0xB00u: { r_mcycle_lo = newv; suppress_mcycle = true; }
                case 0xB80u: { r_mcycle_hi = newv; suppress_mcycle = true; }
                case 0xB02u: { r_minstret_lo = newv; suppress_minstret = true; }
                case 0xB82u: { r_minstret_hi = newv; suppress_minstret = true; }
                default: {}
            }
        }
        if (rd != 0u) { tg_x[rd] = oldv; }
        retire_one_cold(pc + 4u, 1u, suppress_mcycle, suppress_minstret, false, pre_inh);
        return COLD_OK;
    }

    // Misaligned JAL / JALR / BRANCH targets or illegal opcodes
    if (op == 0x6Fu) {
        var imm: u32 = ((ir & 0x80000000u) >> 11u) | ((ir & 0x7FE00000u) >> 20u) | ((ir & 0x00100000u) >> 9u) | (ir & 0x000FF000u);
        if ((imm & 0x00100000u) != 0u) { imm = imm | 0xFFE00000u; }
        l_word_reads = l_word_reads + 1u; raise_trap(pc, 0u, pc + imm); return COLD_OK;
    }
    if (op == 0x67u && f3 == 0u) {
        let jmp_target: u32 = (rs1 + bitcast<u32>(bitcast<i32>(ir) >> 20u)) & (~1u);
        if ((jmp_target & 3u) != 0u) {
            l_word_reads = l_word_reads + 1u; raise_trap(pc, 0u, jmp_target); return COLD_OK;
        }
        if (rd != 0u) { tg_x[rd] = pc + 4u; }
        retire_one_cold(jmp_target, 1u, false, false, false, pre_inh);
        return COLD_OK;
    }
    if (op == 0x63u && f3 != 2u && f3 != 3u) {
        var imm: u32 = ((ir & 0x80000000u) >> 19u) | ((ir & 0x00000080u) << 4u) | ((ir & 0x7E000000u) >> 20u) | ((ir & 0x00000F00u) >> 7u);
        if ((imm & 0x00001000u) != 0u) { imm = imm | 0xFFFFE000u; }
        l_word_reads = l_word_reads + 1u; raise_trap(pc, 0u, pc + imm); return COLD_OK;
    }
    l_word_reads = l_word_reads + 1u;
    raise_trap(pc, 2u, ir);
    return COLD_OK;
}

@compute @workgroup_size(32)
fn rv32_wgsl_step_particle_fast(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid: u32 = lid.x;
    let latch_words: u32 = cfg.dims0.z;

    // 1. Parallel decode 51 Pass H core latch particles + clear 32 IC & 64 DC tags
    for (var w: u32 = tid; w < latch_words; w = w + FAST_WG_SIZE) {
        tg_latch[w] = rv32_decode_word_h(core_coords[w], RV32_CORE_SLOT_BASE + w);
    }
    tg_ic_tag[tid] = RV32_UNALLOC_PAGE_U;
    tg_dc_tag[tid] = RV32_UNALLOC_PAGE_U;
    tg_dc_tag[tid + 32u] = RV32_UNALLOC_PAGE_U;
    tg_dc_phys[tid] = RV32_UNALLOC_PAGE_U;
    tg_dc_phys[tid + 32u] = RV32_UNALLOC_PAGE_U;
    tg_dc_dirty[tid] = 0u;
    tg_dc_dirty[tid + 32u] = 0u;
    if (tid == 0u) {
        st.batch_instructions = 0u;
        st.batch_cycles = 0u;
        st.status_code = RV32_STATUS_OK;
        st.uart_tx_valid = 0u;
        st.syscon_written = 0u;
        inc_core_decode_ops(latch_words);
    }
    workgroupBarrier();

    if (tid == 0u) {
        unpack_arch_from_tg_latch();
        l_batch_insns = 0u;
        l_batch_cycles = 0u;
        l_status_code = RV32_STATUS_OK;
        l_ext_meip = st.ext_meip;
        l_stop_syscon = st.stop_on_syscon;
        l_stop_prompt = st.stop_on_prompt;
        l_uart_rx_valid = st.uart_rx_valid;
        l_uart_rx_byte = st.uart_rx_byte;
        l_uart_rx_head = st.uart_rx_head;
        l_uart_rx_tail = st.uart_rx_tail;
        l_uart_tx_count = st.uart_tx_count;
        l_uart_prev_nl = st.uart_prev_nl;
        l_syscon_written = 0u;
        l_prompt_detected = st.prompt_detected;
        l_ram_size_bytes = cfg.mem0.z;
        l_word_reads = 0u;
        l_word_writes = 0u;
    }

    let max_insns: u32 = st.max_instructions;
    let max_cycs: u32 = st.max_cycles;

    // 2. Main execution + 32-thread parallel Pass H 128-byte line fill/flush loop
    loop {
        if (tid == 0u) {
            tg_req_op = REQ_DONE;
            tg_flush_mask = 0u;
            let ram_sz: u32 = l_ram_size_bytes;

            loop {
                if (l_batch_insns >= max_insns ||
                    l_batch_cycles >= max_cycs ||
                    l_status_code != RV32_STATUS_OK) {
                    tg_req_op = REQ_DONE;
                    break;
                }

                let mip: u32 = fast_arch_mip();
                let pending: u32 = mip & r_mie;

                if (r_wfi != 0u) {
                    if (pending == 0u) {
                        let rem_i: u32 = max_insns - l_batch_insns;
                        let rem_c: u32 = max_cycs - l_batch_cycles;
                        var jump: u32 = min(rem_i, rem_c);
                        if ((r_mie & MIP_MTIP_BIT_U) != 0u && !u64_ge(r_mtime_lo, r_mtime_hi, r_mtimecmp_lo, r_mtimecmp_hi)) {
                            let borrow: u32 = select(0u, 1u, r_mtimecmp_lo < r_mtime_lo);
                            let diff_lo: u32 = r_mtimecmp_lo - r_mtime_lo;
                            let diff_hi: u32 = r_mtimecmp_hi - r_mtime_hi - borrow;
                            if (diff_hi == 0u && diff_lo < jump) { jump = diff_lo; }
                        }
                        if (jump == 0u) { jump = 1u; }
                        if ((r_mcountinhibit & 1u) == 0u) {
                            let mc = add_u64_pair(r_mcycle_lo, r_mcycle_hi, jump);
                            r_mcycle_lo = mc.x; r_mcycle_hi = mc.y;
                        }
                        let mt = add_u64_pair(r_mtime_lo, r_mtime_hi, jump);
                        r_mtime_lo = mt.x; r_mtime_hi = mt.y;
                        l_batch_cycles = l_batch_cycles + jump;
                        l_batch_insns = l_batch_insns + jump;
                        continue;
                    }
                    r_wfi = 0u;
                }

                let intr_en: bool = (r_priv == 0u) || ((r_mstatus & MSTATUS_MIE_BIT_U) != 0u);
                if (intr_en && pending != 0u) {
                    let code: u32 = select(
                        select(7u, 3u, (pending & MIP_MSIP_BIT_U) != 0u),
                        11u,
                        (pending & MIP_MEIP_BIT_U) != 0u
                    );
                    r_mepc = r_pc & (~3u);
                    r_mcause = 0x80000000u | code;
                    r_mtval = 0u;
                    let mie_bit: u32 = select(0u, MSTATUS_MPIE_BIT_U, (r_mstatus & MSTATUS_MIE_BIT_U) != 0u);
                    let mpp_bits: u32 = select(0u, MSTATUS_MPP_MASK_U, r_priv != 0u);
                    r_mstatus = mie_bit | mpp_bits;
                    r_priv = 1u;
                    r_lr_valid = 0u;
                    let base: u32 = r_mtvec & (~3u);
                    r_pc = select(base, base + (code << 2u), (r_mtvec & 1u) != 0u);
                    if ((r_mcountinhibit & 1u) == 0u) {
                        let mc = add_u64_pair(r_mcycle_lo, r_mcycle_hi, 1u);
                        r_mcycle_lo = mc.x; r_mcycle_hi = mc.y;
                    }
                    let mt = add_u64_pair(r_mtime_lo, r_mtime_hi, 1u);
                    r_mtime_lo = mt.x; r_mtime_hi = mt.y;
                    l_batch_cycles = l_batch_cycles + 1u;
                    l_batch_insns = l_batch_insns + 1u;
                    continue;
                }

                if ((r_pc & 3u) != 0u) { raise_trap(r_pc, 0u, r_pc); continue; }
                if (r_pc < RV32_RAM_BASE_U || (r_pc - RV32_RAM_BASE_U) >= ram_sz) { raise_trap(r_pc, 1u, r_pc); continue; }

                var fast_budget: u32 = min(max_insns - l_batch_insns, max_cycs - l_batch_cycles);
                if (intr_en && (r_mie & MIP_MTIP_BIT_U) != 0u && !u64_ge(r_mtime_lo, r_mtime_hi, r_mtimecmp_lo, r_mtimecmp_hi)) {
                    let borrow: u32 = select(0u, 1u, r_mtimecmp_lo < r_mtime_lo);
                    let diff_lo: u32 = r_mtimecmp_lo - r_mtime_lo;
                    let diff_hi: u32 = r_mtimecmp_hi - r_mtime_hi - borrow;
                    if (diff_hi == 0u && diff_lo < fast_budget) { fast_budget = diff_lo; }
                }

                // ============================================================
                // ZERO-CALL, ZERO-SPILL SCALAR HOT LOOP
                // ============================================================
                var pc_ofs: u32 = r_pc - RV32_RAM_BASE_U;
                var cur_ic_line: u32 = RV32_UNALLOC_PAGE_U;
                var cur_ic_base: u32 = 0u;
                var dt: u32 = 0u;
                var rem: u32 = fast_budget;
                var local_rd: u32 = 0u;
                var local_wr: u32 = 0u;
                var cold_kind: u32 = 0u; // 0=budget, 1=ic_miss/oob, 2=cold_ir
                var cold_ir: u32 = 0u;

                while (rem != 0u) {
                    let pc_line: u32 = pc_ofs >> 7u;
                    if (pc_line != cur_ic_line) {
                        if (pc_ofs >= ram_sz) { cold_kind = 1u; break; }
                        let ic_s: u32 = pc_line & IC_MASK;
                        if (tg_ic_tag[ic_s] != pc_line) { cold_kind = 1u; break; }
                        cur_ic_line = pc_line;
                        cur_ic_base = ic_s << 5u;
                    }

                    let ir: u32 = tg_ic[cur_ic_base | ((pc_ofs >> 2u) & 31u)];
                    let op: u32 = ir & 0x7Fu;
                    let rd: u32 = (ir >> 7u) & 0x1Fu;
                    let f3: u32 = (ir >> 12u) & 7u;

                    switch (op) {
                        case 0x13u: { // OP-IMM (ADDI fast-pathed)
                            let rs1: u32 = tg_x[(ir >> 15u) & 0x1Fu];
                            let imm: u32 = bitcast<u32>(bitcast<i32>(ir) >> 20u);
                            if (f3 == 0u) {
                                if (rd != 0u) { tg_x[rd] = rs1 + imm; }
                                pc_ofs = pc_ofs + 4u;
                                dt = dt + 1u; rem = rem - 1u;
                            } else {
                                var v: u32 = 0u;
                                switch (f3) {
                                    case 2u: { v = select(0u, 1u, bitcast<i32>(rs1) < bitcast<i32>(imm)); }
                                    case 3u: { v = select(0u, 1u, rs1 < imm); }
                                    case 4u: { v = rs1 ^ imm; }
                                    case 6u: { v = rs1 | imm; }
                                    case 7u: { v = rs1 & imm; }
                                    case 1u: {
                                        if ((ir >> 25u) != 0u) { cold_kind = 2u; cold_ir = ir; rem = 0u; }
                                        else { v = rs1 << ((ir >> 20u) & 31u); }
                                    }
                                    default: {
                                        let f7: u32 = ir >> 25u;
                                        let sh: u32 = (ir >> 20u) & 31u;
                                        if (f7 == 0u) { v = rs1 >> sh; }
                                        else if (f7 == 0x20u) { v = bitcast<u32>(bitcast<i32>(rs1) >> sh); }
                                        else { cold_kind = 2u; cold_ir = ir; rem = 0u; }
                                    }
                                }
                                if (cold_kind == 0u) {
                                    if (rd != 0u) { tg_x[rd] = v; }
                                    pc_ofs = pc_ofs + 4u;
                                    dt = dt + 1u; rem = rem - 1u;
                                }
                            }
                        }
                        case 0x03u: { // LOAD (aligned cached LW/LH/LHU/LB/LBU)
                            let rs1: u32 = tg_x[(ir >> 15u) & 0x1Fu];
                            let ofs: u32 = (rs1 + bitcast<u32>(bitcast<i32>(ir) >> 20u)) - RV32_RAM_BASE_U;
                            let l0: u32 = ofs >> 7u;
                            let s0: u32 = l0 & DC_MASK;
                            let ok: bool = (ofs < ram_sz) && (tg_dc_tag[s0] == l0) &&
                                ((f3 == 2u && (ofs & 3u) == 0u) || f3 == 0u || f3 == 4u || ((ofs & 1u) == 0u && (f3 == 1u || f3 == 5u)));
                            if (ok) {
                                var val: u32 = tg_dc[(s0 << 5u) | ((ofs >> 2u) & 31u)];
                                if (f3 != 2u) {
                                    let sh: u32 = (ofs & 3u) * 8u;
                                    if (f3 == 4u) { val = (val >> sh) & 0xFFu; }
                                    else if (f3 == 0u) { val = bitcast<u32>(bitcast<i32>((val >> sh) << 24u) >> 24u); }
                                    else if (f3 == 5u) { val = (val >> sh) & 0xFFFFu; }
                                    else { val = bitcast<u32>(bitcast<i32>((val >> sh) << 16u) >> 16u); }
                                }
                                if (rd != 0u) { tg_x[rd] = val; }
                                local_rd = local_rd + 1u;
                                pc_ofs = pc_ofs + 4u;
                                dt = dt + 1u; rem = rem - 1u;
                            } else {
                                cold_kind = 2u; cold_ir = ir; rem = 0u;
                            }
                        }
                        case 0x23u: { // STORE (aligned cached SW/SH/SB)
                            let rs1: u32 = tg_x[(ir >> 15u) & 0x1Fu];
                            var imm: u32 = rd | (((ir >> 25u) & 0x7Fu) << 5u);
                            if ((imm & 0x800u) != 0u) { imm = imm | 0xFFFFF000u; }
                            let ofs: u32 = (rs1 + imm) - RV32_RAM_BASE_U;
                            let l0: u32 = ofs >> 7u;
                            let s0: u32 = l0 & DC_MASK;
                            let ok: bool = (ofs < ram_sz) && (tg_dc_tag[s0] == l0) && (tg_dc_phys[s0] != RV32_UNALLOC_PAGE_U) &&
                                ((f3 == 2u && (ofs & 3u) == 0u) || f3 == 0u || (f3 == 1u && (ofs & 1u) == 0u));
                            if (ok) {
                                let rs2: u32 = tg_x[(ir >> 20u) & 0x1Fu];
                                let w: u32 = (ofs >> 2u) & 31u;
                                let idx: u32 = (s0 << 5u) | w;
                                var nw: u32 = rs2;
                                if (f3 != 2u) {
                                    let sh: u32 = (ofs & 3u) * 8u;
                                    let m: u32 = select(0xFFu, 0xFFFFu, f3 == 1u) << sh;
                                    nw = (tg_dc[idx] & (~m)) | ((rs2 << sh) & m);
                                }
                                tg_dc[idx] = nw;
                                tg_dc_dirty[s0] = tg_dc_dirty[s0] | (1u << w);
                                let ic_s: u32 = l0 & IC_MASK;
                                if (tg_ic_tag[ic_s] == l0) { tg_ic[(ic_s << 5u) | w] = nw; }
                                local_wr = local_wr + 1u;
                                pc_ofs = pc_ofs + 4u;
                                dt = dt + 1u; rem = rem - 1u;
                            } else {
                                cold_kind = 2u; cold_ir = ir; rem = 0u;
                            }
                        }
                        case 0x63u: { // BRANCH
                            let rs1: u32 = tg_x[(ir >> 15u) & 0x1Fu];
                            let rs2: u32 = tg_x[(ir >> 20u) & 0x1Fu];
                            var taken: bool = false;
                            switch (f3) {
                                case 0u: { taken = (rs1 == rs2); }
                                case 1u: { taken = (rs1 != rs2); }
                                case 4u: { taken = (bitcast<i32>(rs1) < bitcast<i32>(rs2)); }
                                case 5u: { taken = (bitcast<i32>(rs1) >= bitcast<i32>(rs2)); }
                                case 6u: { taken = (rs1 < rs2); }
                                case 7u: { taken = (rs1 >= rs2); }
                                default: { cold_kind = 2u; cold_ir = ir; rem = 0u; }
                            }
                            if (cold_kind == 0u) {
                                if (taken) {
                                    var imm: u32 = ((ir & 0x80000000u) >> 19u) | ((ir & 0x00000080u) << 4u) | ((ir & 0x7E000000u) >> 20u) | ((ir & 0x00000F00u) >> 7u);
                                    if ((imm & 0x00001000u) != 0u) { imm = imm | 0xFFFFE000u; }
                                    let next_ofs: u32 = pc_ofs + imm;
                                    if ((next_ofs & 3u) != 0u) { cold_kind = 2u; cold_ir = ir; rem = 0u; }
                                    else { pc_ofs = next_ofs; dt = dt + 1u; rem = rem - 1u; }
                                } else {
                                    pc_ofs = pc_ofs + 4u;
                                    dt = dt + 1u; rem = rem - 1u;
                                }
                            }
                        }
                        case 0x33u: { // OP (non-M fast-pathed; M breaks to cold)
                            let f7: u32 = ir >> 25u;
                            let rs1: u32 = tg_x[(ir >> 15u) & 0x1Fu];
                            let rs2: u32 = tg_x[(ir >> 20u) & 0x1Fu];
                            if (f7 == 0u) {
                                var v: u32 = rs1 + rs2;
                                if (f3 != 0u) {
                                    let sh: u32 = rs2 & 31u;
                                    switch (f3) {
                                        case 1u: { v = rs1 << sh; }
                                        case 2u: { v = select(0u, 1u, bitcast<i32>(rs1) < bitcast<i32>(rs2)); }
                                        case 3u: { v = select(0u, 1u, rs1 < rs2); }
                                        case 4u: { v = rs1 ^ rs2; }
                                        case 5u: { v = rs1 >> sh; }
                                        case 6u: { v = rs1 | rs2; }
                                        default: { v = rs1 & rs2; }
                                    }
                                }
                                if (rd != 0u) { tg_x[rd] = v; }
                                pc_ofs = pc_ofs + 4u;
                                dt = dt + 1u; rem = rem - 1u;
                            } else if (f7 == 0x20u && (f3 == 0u || f3 == 5u)) {
                                if (rd != 0u) { tg_x[rd] = select(bitcast<u32>(bitcast<i32>(rs1) >> (rs2 & 31u)), rs1 - rs2, f3 == 0u); }
                                pc_ofs = pc_ofs + 4u;
                                dt = dt + 1u; rem = rem - 1u;
                            } else {
                                cold_kind = 2u; cold_ir = ir; rem = 0u;
                            }
                        }
                        case 0x37u: { // LUI
                            if (rd != 0u) { tg_x[rd] = ir & 0xFFFFF000u; }
                            pc_ofs = pc_ofs + 4u;
                            dt = dt + 1u; rem = rem - 1u;
                        }
                        case 0x17u: { // AUIPC
                            if (rd != 0u) { tg_x[rd] = (RV32_RAM_BASE_U + pc_ofs) + (ir & 0xFFFFF000u); }
                            pc_ofs = pc_ofs + 4u;
                            dt = dt + 1u; rem = rem - 1u;
                        }
                        case 0x6Fu: { // JAL
                            var imm: u32 = ((ir & 0x80000000u) >> 11u) | ((ir & 0x7FE00000u) >> 20u) | ((ir & 0x00100000u) >> 9u) | (ir & 0x000FF000u);
                            if ((imm & 0x00100000u) != 0u) { imm = imm | 0xFFE00000u; }
                            let next_ofs: u32 = pc_ofs + imm;
                            if ((next_ofs & 3u) != 0u) { cold_kind = 2u; cold_ir = ir; rem = 0u; }
                            else {
                                if (rd != 0u) { tg_x[rd] = RV32_RAM_BASE_U + pc_ofs + 4u; }
                                pc_ofs = next_ofs;
                                dt = dt + 1u; rem = rem - 1u;
                            }
                        }
                        case 0x67u: { // JALR
                            let rs1: u32 = tg_x[(ir >> 15u) & 0x1Fu];
                            let jmp_t: u32 = (rs1 + bitcast<u32>(bitcast<i32>(ir) >> 20u)) & (~1u);
                            if (f3 != 0u || (jmp_t & 3u) != 0u || jmp_t < RV32_RAM_BASE_U) {
                                cold_kind = 2u; cold_ir = ir; rem = 0u;
                            } else {
                                if (rd != 0u) { tg_x[rd] = RV32_RAM_BASE_U + pc_ofs + 4u; }
                                pc_ofs = jmp_t - RV32_RAM_BASE_U;
                                dt = dt + 1u; rem = rem - 1u;
                            }
                        }
                        default: {
                            cold_kind = 2u; cold_ir = ir; rem = 0u;
                        }
                    }
                }

                // Fold retired hot instructions once outside the tight loop
                r_pc = RV32_RAM_BASE_U + pc_ofs;
                l_word_reads = l_word_reads + local_rd;
                l_word_writes = l_word_writes + local_wr;
                fold_dt(dt);

                if (cold_kind == 1u) {
                    if (pc_ofs >= ram_sz) {
                        raise_trap(r_pc, 1u, r_pc);
                        continue;
                    }
                    let pc_line: u32 = pc_ofs >> 7u;
                    let ic_s: u32 = pc_line & IC_MASK;
                    let dc_s: u32 = pc_line & DC_MASK;
                    tg_req_op = REQ_FILL_IC;
                    tg_req_slot = ic_s;
                    tg_req_line = pc_line;
                    tg_req_in_dc = select(RV32_UNALLOC_PAGE_U, dc_s, tg_dc_tag[dc_s] == pc_line);
                    break;
                }
                if (cold_kind == 2u) {
                    let rc: u32 = exec_cold_instruction(r_pc, cold_ir);
                    if (rc != COLD_OK) {
                        break;
                    }
                }
            }
        }

        let req_op: u32 = workgroupUniformLoad(&tg_req_op);
        if (req_op == REQ_DONE) {
            break;
        }

        // Selective per-word 32-thread parallel Pass H flush of evicted dirty 128B line
        let f_mask: u32 = workgroupUniformLoad(&tg_flush_mask);
        if (f_mask != 0u) {
            let f_slot: u32 = tg_flush_slot;
            let f_line: u32 = tg_flush_line;
            let f_phys: u32 = tg_flush_phys;
            let sb: u32 = tg_step_base;
            if (((f_mask >> tid) & 1u) != 0u) {
                let sub_off: u32 = (f_line & 31u) << 5u;
                let pool_idx: u32 = (f_phys << RV32_PAGE_SHIFT_U) + sub_off + tid;
                let widx: u32 = (f_line << 5u) + tid;
                ram_pool[pool_idx] = rv32_encode_word_h(tg_dc[(f_slot << 5u) | tid], widx, sb + tid + 1u);
            }
            if (tid == 0u) {
                st.step_counter = sb + LINE_WORDS + 1u;
                inc_mem_encode_ops(countOneBits(f_mask));
                tg_dc_dirty[f_slot] = 0u;
                let f_page: u32 = f_line >> 5u;
                let dirty_idx: u32 = cfg.mem0.w + f_page;
                if (page_meta[dirty_idx] == 0u) {
                    page_meta[dirty_idx] = 1u;
                    st.dirty_pages = st.dirty_pages + 1u;
                }
            }
            storageBarrier();
            workgroupBarrier();
        }

        // Parallel 32-thread (100% SIMDgroup!) Pass H decode / page zero-init for requested 128B line
        let target_line: u32 = tg_req_line;
        let target_slot: u32 = tg_req_slot;
        let target_page: u32 = target_line >> 5u;
        let target_sub: u32 = (target_line & 31u) << 5u;

        if (req_op == REQ_FILL_IC) {
            let dc_slot: u32 = tg_req_in_dc;
            var word_val: u32 = 0u;
            if (dc_slot != RV32_UNALLOC_PAGE_U) {
                word_val = tg_dc[(dc_slot << 5u) | tid];
            } else {
                let phys: u32 = page_meta[target_page];
                if (phys != RV32_UNALLOC_PAGE_U) {
                    let pw: ParticleWordH = ram_pool[(phys << RV32_PAGE_SHIFT_U) + target_sub + tid];
                    if (pw.step != 0u) {
                        word_val = rv32_decode_word_h(pw, (target_line << 5u) + tid);
                    }
                }
            }
            tg_ic[(target_slot << 5u) | tid] = word_val;
            if (tid == 0u) {
                tg_ic_tag[target_slot] = target_line;
                if (dc_slot == RV32_UNALLOC_PAGE_U && page_meta[target_page] != RV32_UNALLOC_PAGE_U) {
                    inc_mem_decode_ops(LINE_WORDS);
                }
            }
        } else if (req_op == REQ_FILL_DC) {
            let need_alloc: bool = (workgroupUniformLoad(&tg_req_alloc) != 0u);
            if (need_alloc) {
                if (tid == 0u) {
                    let new_phys: u32 = st.allocated_pages;
                    st.allocated_pages = new_phys + 1u;
                    page_meta[target_page] = new_phys;
                    let dirty_idx: u32 = cfg.mem0.w + target_page;
                    if (page_meta[dirty_idx] == 0u) {
                        page_meta[dirty_idx] = 1u;
                        st.dirty_pages = st.dirty_pages + 1u;
                    }
                    tg_dc_phys[target_slot] = new_phys;
                    tg_dc_tag[target_slot] = target_line;
                    tg_dc_dirty[target_slot] = 0u;
                }
                workgroupBarrier();
                let pbase: u32 = tg_dc_phys[target_slot] << RV32_PAGE_SHIFT_U;
                for (var k: u32 = 0u; k < 32u; k = k + 1u) {
                    ram_pool[pbase + k * FAST_WG_SIZE + tid].step = 0u;
                }
                tg_dc[(target_slot << 5u) | tid] = 0u;
                storageBarrier();
            } else {
                let phys: u32 = page_meta[target_page];
                var word_val: u32 = 0u;
                if (phys != RV32_UNALLOC_PAGE_U) {
                    let pw: ParticleWordH = ram_pool[(phys << RV32_PAGE_SHIFT_U) + target_sub + tid];
                    if (pw.step != 0u) {
                        word_val = rv32_decode_word_h(pw, (target_line << 5u) + tid);
                    }
                }
                tg_dc[(target_slot << 5u) | tid] = word_val;
                if (tid == 0u) {
                    if (phys != RV32_UNALLOC_PAGE_U) {
                        inc_mem_decode_ops(LINE_WORDS);
                    }
                    tg_dc_phys[target_slot] = phys;
                    tg_dc_tag[target_slot] = target_line;
                    tg_dc_dirty[target_slot] = 0u;
                }
            }
        }
        workgroupBarrier();
    }

    // 3. On exit: selectively flush only modified words of dirty 128B lines back to Pass H ram_pool
    for (var s: u32 = 0u; s < DC_SLOTS; s = s + 1u) {
        if (tid == 0u) {
            let dm: u32 = tg_dc_dirty[s];
            tg_step_base = st.step_counter;
            tg_flush_mask = select(
                0u,
                dm,
                dm != 0u &&
                tg_dc_tag[s] != RV32_UNALLOC_PAGE_U &&
                tg_dc_phys[s] != RV32_UNALLOC_PAGE_U
            );
        }
        let fm: u32 = workgroupUniformLoad(&tg_flush_mask);
        if (fm != 0u) {
            let f_line: u32 = tg_dc_tag[s];
            let f_phys: u32 = tg_dc_phys[s];
            let sb: u32 = tg_step_base;
            if (((fm >> tid) & 1u) != 0u) {
                let sub_off: u32 = (f_line & 31u) << 5u;
                let pool_idx: u32 = (f_phys << RV32_PAGE_SHIFT_U) + sub_off + tid;
                let widx: u32 = (f_line << 5u) + tid;
                ram_pool[pool_idx] = rv32_encode_word_h(tg_dc[(s << 5u) | tid], widx, sb + tid + 1u);
            }
            if (tid == 0u) {
                st.step_counter = sb + LINE_WORDS + 1u;
                inc_mem_encode_ops(countOneBits(fm));
                let f_page: u32 = f_line >> 5u;
                let dirty_idx: u32 = cfg.mem0.w + f_page;
                if (page_meta[dirty_idx] == 0u) {
                    page_meta[dirty_idx] = 1u;
                    st.dirty_pages = st.dirty_pages + 1u;
                }
            }
            workgroupBarrier();
        }
    }

    // 4. Pack updated RV32IMA architectural registers -> 51 Pass H core latch particles in parallel
    if (tid == 0u) {
        pack_arch_to_tg_latch();
        tg_step_base = st.step_counter;
    }
    workgroupBarrier();

    let core_sb: u32 = tg_step_base;
    for (var w: u32 = tid; w < latch_words; w = w + FAST_WG_SIZE) {
        core_coords[w] = rv32_encode_word_h(tg_latch[w], RV32_CORE_SLOT_BASE + w, core_sb + w + 1u);
    }
    storageBarrier();
    workgroupBarrier();

    if (tid == 0u) {
        st.step_counter = core_sb + latch_words + 1u;
        st.batch_instructions = l_batch_insns;
        st.batch_cycles = l_batch_cycles;
        st.status_code = l_status_code;
        st.uart_rx_valid = l_uart_rx_valid;
        st.uart_rx_byte = l_uart_rx_byte;
        st.uart_rx_head = l_uart_rx_head;
        st.uart_tx_count = l_uart_tx_count;
        st.uart_prev_nl = l_uart_prev_nl;
        st.syscon_written = l_syscon_written;
        st.prompt_detected = l_prompt_detected;

        inc_core_encode_ops(latch_words);
        inc_total_cycles(l_batch_cycles);
        inc_total_instructions(l_batch_insns);
        inc_mem_word_reads(l_word_reads);
        inc_mem_word_writes(l_word_writes);
        inc_mem_junction_evals(l_word_reads * cfg.mem1.w + l_word_writes * 32u);
        st.state_mutation_seq = st.state_mutation_seq + 1u;

        let s0 = core_coords[0];
        st.last_core_coords_0 = s0.xv;
        st.last_core_coords_1 = s0.yv;
        st.last_core_coords_2 = s0.zv;
        st.last_core_coords_3 = s0.xr;
        st.last_core_coords_4 = s0.yr;
        st.last_core_coords_5 = 0.0;
        st.last_core_coord_len = 5u;
    }
}
`;

export const RV32_PARTICLE_FAST_PASS_H_WGSL: string =
  `${SHARED_HEADER_AND_BINDINGS}\n${SHARED_PASS_H_MATH}\n${FAST_PARTICLE_STEP_BODY}`;
