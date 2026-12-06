import { StorageBufferAttribute, WebGPURenderer } from 'three/webgpu';
import { THETA_NAND_OPTIMAL, THETA_NOR_OPTIMAL } from '../math/junction';
import {
  Aq8rRefMachine,
  BR_COND,
  MISC_SUB,
  OP,
  RAM_BYTES,
  ROM_WORDS,
  encodeBr,
  encodeJ,
  encodeMisc,
  encodeR,
} from './isa';
import { assembleAq8r } from './assembler';
import { MONITOR_ROM_WORDS } from './monitorRom';
import { Aq8rJunctionMachine } from './netlist';
import {
  UEXT,
  UNIFIED_TOTAL_JUNCTIONS,
  createUnifiedInitialState,
  getUnifiedAq8rNetlist,
  programUnifiedRomThetas,
  type UnifiedAq8rNetlist,
} from './unifiedNetlist';

/**
 * Full 180,737-Junction AQ-8R WebGPU Compute Kernel (`src/computer/aq8rGpuKernel.ts`).
 *
 * Executes EVERY SINGLE ONE of the 180,737 Aquarius Theorem A10 & A13 junctions natively on
 * Three.js WebGPURenderer's WgDevice:
 *   - `2,391` CPU Core junctions (760 master-slave SR latches + 1,631 levelised comb NANDs)
 *   - `163,776` Field-Programmed Monitor ROM junctions (`16 x U_11`, all 16 bit slices in parallel)
 *   - `14,570` Junction RAM junctions (1,154 decoder + 7,680 gated SR latches + 5,736 read MUXes)
 *
 * Writes settled `(y, P_j)` directly into `this.stateAttr`'s underlying Three.js WgBuffer so
 * `Aq8rMachine3D` renders the live kernel buffer with ZERO CPU copy!
 */

// Minimal WebGPU DOM types & spec constants so strict tsc passes without @webgpu/types
const GPU_BUF = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  INDIRECT: 0x0100,
  STORAGE: 0x0080,
} as const;
const GPU_MAP_READ = 0x0001;
const GPU_STAGE_COMPUTE = 0x0004;

interface WgBuffer {
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}
interface WgComputePass {
  setBindGroup(index: number, bindGroup: unknown): void;
  setPipeline(pipeline: unknown): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  dispatchWorkgroupsIndirect(indirectBuffer: WgBuffer, indirectOffset: number): void;
  end(): void;
}
interface WgCommandEncoder {
  beginComputePass(): WgComputePass;
  copyBufferToBuffer(src: WgBuffer, srcOff: number, dst: WgBuffer, dstOff: number, size: number): void;
  finish(): unknown;
}
interface WgDeviceLostInfo {
  readonly reason?: string;
  readonly message?: string;
}
interface WgDevice {
  readonly lost?: Promise<WgDeviceLostInfo>;
  queue: {
    writeBuffer(
      buffer: WgBuffer,
      bufferOffset: number,
      data: ArrayBuffer | ArrayBufferView,
      dataOffset?: number,
      size?: number
    ): void;
    submit(commandBuffers: unknown[]): void;
    onSubmittedWorkDone(): Promise<void>;
  };
  createBuffer(desc: { size: number; usage: number }): WgBuffer;
  createShaderModule(desc: { code: string }): unknown;
  createBindGroupLayout(desc: unknown): unknown;
  createPipelineLayout(desc: unknown): unknown;
  createComputePipeline(desc: unknown): unknown;
  createBindGroup(desc: unknown): unknown;
  createCommandEncoder(): WgCommandEncoder;
}

// Layout of `ioBuf` (array<u32>, total = 4896 u32s = 19,584 bytes)
const IO_RX_HEAD = 0;
const IO_RX_TAIL = 1;
const IO_TX_TAIL = 2;
const IO_PROG_ADDR = 3;
const IO_PROG_HI = 4;
const IO_CYCLES = 5;
const IO_LAST_PC = 6;
const IO_LAST_WORD = 7;
const IO_LAST_RAM_ADDR = 8;
const IO_LAST_RAM_WRITE = 9;
const IO_HALT = 10;
const IO_IS_LDROM = 11;
const IO_LDROM_ADDR = 12;
const IO_REGS_PACKED = 13;
const IO_FLAGS_PC = 14;
const IO_STACK_01 = 15;
const IO_STACK_23 = 16;
const IO_TRACE_INDEX = 17;
const IO_RX_RING_BASE = 32;   // 512 entries (32..543)
const IO_RX_RING_MASK = 511;
const IO_TX_RING_BASE = 544;  // 4096 entries (544..4639)
const IO_TX_RING_MASK = 4095;
const IO_PROG_RAM_BASE = 4640; // 256 words (4640..4895)
// Packed live state snapshot for Particles view (64 words: 4896..4959)
//   [0..59]  240 RAM bytes packed 4 bytes/u32 (byte i = (w[i>>2] >> ((i&3)*8)) & 0xFF)
//   [60]     R0 | (R1 << 8) | (R2 << 16) | (R3 << 24)
//   [61]     (PC & 0xFF) | (((PC >> 8) & 0x0F) << 8) | (FLAGS << 16)
const IO_LIVE_BYTES_BASE = 4896;
const IO_TOTAL_WORDS = 4960;

/** Exported offsets into `Aq8rGpuKernel.ioAttr` so 3D TSL shaders read exact same-cycle ROM/RAM addresses on GPU. */
export const AQ8R_IO_OFFSETS = {
  CYCLES: IO_CYCLES,
  LAST_PC: IO_LAST_PC,
  LAST_WORD: IO_LAST_WORD,
  LAST_RAM_ADDR: IO_LAST_RAM_ADDR,
  LAST_RAM_WRITE: IO_LAST_RAM_WRITE,
  HALT: IO_HALT,
  LIVE_BYTES_BASE: IO_LIVE_BYTES_BASE,
  TOTAL_WORDS: IO_TOTAL_WORDS,
} as const;

// Cycle trace record layout for 1,000-program differential verification (66 u32s/cycle)
const TRACE_STRIDE = 66; // [0]=regs, [1]=flagsPc, [2]=stack01, [3]=stack23, [4]=cycles, [5]=txTail, [6..65]=240 RAM bytes packed 4/u32
const TRACE_MAX_CYCLES = 64;

export interface GpuTelemetrySummary {
  regs: [number, number, number, number];
  pc: number;
  z: number;
  c: number;
  halt: number;
  cycles: number;
  romFetchAddr: number;
  fetchedWord: number;
  ramAccessAddr: number;
  ramWasWrite: boolean;
  ramBytes: Uint8Array;
  txTail: number;
}

export interface GpuDifferentialResult {
  programsTested: number;
  totalCyclesCompared: number;
  disagreements: number;
  firstMismatch: string | null;
  elapsedMs: number;
  cyclesPerSec: number;
  monitorSessionPassed: boolean;
  monitorTranscriptMatch: boolean;
  monitorTranscript: string;
  totalJunctionsOnGpu: number;
  zeroCpuRenderCopy: boolean;
  passed: boolean;
}

export interface GpuThroughputResult {
  backend: 'webgpu';
  junctionsPerCycle: number;
  cyclesExecuted: number;
  elapsedMs: number;
  cyclesPerSec: number;
  junctionEvalsPerSec: number;
}

/** Build the unified WGSL shader source for ALL 180,737 Aquarius junctions. */
function buildAq8rWgsl(t: {
  cpuCombNodesOff: number;
  cpuCombLevelsOff: number;
  cpuCombLevelCount: number;
  romStart: number;
  romSliceStride: number;
  romRelNodesOff: number;
  romLevelsOff: number;
  romLevelCount: number;
  ramDecNodesOff: number;
  ramDecLevelsOff: number;
  ramDecLevelCount: number;
  ramMuxStart: number;
  ramMuxSliceStride: number;
  ramMuxRelNodesOff: number;
  ramMuxLevelsOff: number;
  ramMuxLevelCount: number;
  cpuLatchesOff: number;
  cpuLatchCount: number;
  ramLatchesOff: number;
  ramLatchCount: number;
  wireTableOff: number;
}): string {
  // wireTable layout (starting at wireTableOff):
  //   [0..31]   regQ[0..3][0..7]
  //   [32..43]  pcQ[0..11]
  //   [44..91]  stackQ[0..3][0..11]
  //   [92]      flagZ
  //   [93]      flagC
  //   [94]      flagHalt
  //   [95..102] memAddrWires[0..7]
  //   [103..110] memDataWires[0..7]
  //   [111]     memReadEnWire
  //   [112]     memWriteEnWire
  //   [113..128] romRootOut[0..15]
  //   [129..136] ramReadOut[0..7]
  //   [137..2056] ramQ[0..1919]
  const W = t.wireTableOff;

  return /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> state: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> topo: array<u32>;
@group(0) @binding(2) var<storage, read> theta: array<f32>;
@group(0) @binding(3) var<storage, read> tables: array<u32>;
@group(0) @binding(4) var<storage, read_write> io: array<u32>;
@group(0) @binding(5) var<storage, read_write> traceBuf: array<u32>;

const W_REG_Q: u32 = ${W}u;
const W_PC_Q: u32 = ${W + 32}u;
const W_STACK_Q: u32 = ${W + 44}u;
const W_FLAG_Z: u32 = ${W + 92}u;
const W_FLAG_C: u32 = ${W + 93}u;
const W_FLAG_HALT: u32 = ${W + 94}u;
const W_MEM_ADDR: u32 = ${W + 95}u;
const W_MEM_DATA: u32 = ${W + 103}u;
const W_MEM_READ_EN: u32 = ${W + 111}u;
const W_MEM_WRITE_EN: u32 = ${W + 112}u;
const W_ROM_ROOT: u32 = ${W + 113}u;
const W_RAM_READ_OUT: u32 = ${W + 129}u;
const W_RAM_Q: u32 = ${W + 137}u;

const UEXT_CONST0: u32 = ${UEXT.CONST0}u;
const UEXT_CONST1: u32 = ${UEXT.CONST1}u;
const UEXT_PHI1: u32 = ${UEXT.PHI1}u;
const UEXT_PHI2: u32 = ${UEXT.PHI2}u;
const UEXT_INSTR_BASE: u32 = ${UEXT.INSTR_BASE}u;
const UEXT_MEM_IN_BASE: u32 = ${UEXT.MEM_IN_BASE}u;
const UEXT_ROM_IN_BASE: u32 = ${UEXT.ROM_IN_BASE}u;
const UEXT_ROM_ADDR_BASE: u32 = ${UEXT.ROM_ADDR_BASE}u;

const IO_RX_HEAD: u32 = ${IO_RX_HEAD}u;
const IO_RX_TAIL: u32 = ${IO_RX_TAIL}u;
const IO_TX_TAIL: u32 = ${IO_TX_TAIL}u;
const IO_PROG_ADDR: u32 = ${IO_PROG_ADDR}u;
const IO_PROG_HI: u32 = ${IO_PROG_HI}u;
const IO_CYCLES: u32 = ${IO_CYCLES}u;
const IO_LAST_PC: u32 = ${IO_LAST_PC}u;
const IO_LAST_WORD: u32 = ${IO_LAST_WORD}u;
const IO_LAST_RAM_ADDR: u32 = ${IO_LAST_RAM_ADDR}u;
const IO_LAST_RAM_WRITE: u32 = ${IO_LAST_RAM_WRITE}u;
const IO_HALT: u32 = ${IO_HALT}u;
const IO_IS_LDROM: u32 = ${IO_IS_LDROM}u;
const IO_LDROM_ADDR: u32 = ${IO_LDROM_ADDR}u;
const IO_REGS_PACKED: u32 = ${IO_REGS_PACKED}u;
const IO_FLAGS_PC: u32 = ${IO_FLAGS_PC}u;
const IO_STACK_01: u32 = ${IO_STACK_01}u;
const IO_STACK_23: u32 = ${IO_STACK_23}u;
const IO_TRACE_INDEX: u32 = ${IO_TRACE_INDEX}u;
const IO_RX_RING_BASE: u32 = ${IO_RX_RING_BASE}u;
const IO_RX_RING_MASK: u32 = ${IO_RX_RING_MASK}u;
const IO_TX_RING_BASE: u32 = ${IO_TX_RING_BASE}u;
const IO_TX_RING_MASK: u32 = ${IO_TX_RING_MASK}u;
const IO_PROG_RAM_BASE: u32 = ${IO_PROG_RAM_BASE}u;
const IO_LIVE_BYTES_BASE: u32 = ${IO_LIVE_BYTES_BASE}u;
const TRACE_STRIDE: u32 = ${TRACE_STRIDE}u;

fn evalA10(id: u32) {
  let a = state[topo[id * 2u]].x;
  let b = state[topo[id * 2u + 1u]].x;
  let pj = (a + b) / 3.0;
  let y = select(0.0, 1.0, pj < theta[id]);
  state[id] = vec2<f32>(y, pj);
}

fn readBitsFromTable(tableOff: u32, count: u32) -> u32 {
  var v: u32 = 0u;
  for (var i: u32 = 0u; i < count; i = i + 1u) {
    let sig = tables[tableOff + i];
    if (state[sig].x > 0.5) {
      v = v | (1u << i);
    }
  }
  return v;
}

fn writeExtBits(baseSig: u32, count: u32, val: u32) {
  for (var i: u32 = 0u; i < count; i = i + 1u) {
    let bit = f32((val >> i) & 1u);
    state[baseSig + i] = vec2<f32>(bit, 0.0);
  }
}

// Stage 1: Load PC[0..10] -> ROM_ADDR[0..10]
@compute @workgroup_size(1)
fn busLoadPc() {
  state[UEXT_CONST0] = vec2<f32>(0.0, 0.0);
  state[UEXT_CONST1] = vec2<f32>(1.0, 0.0);
  let haltSig = tables[W_FLAG_HALT];
  let halted = select(0u, 1u, state[haltSig].x > 0.5);
  io[IO_HALT] = halted;
  io[IO_IS_LDROM] = 0u;
  if (halted == 1u) {
    return;
  }
  let pc = readBitsFromTable(W_PC_Q, 12u);
  io[IO_LAST_PC] = pc;
  writeExtBits(UEXT_ROM_ADDR_BASE, 11u, pc & 0x7FFu);
}

// Stage 2: Evaluate ALL 16 x U_11 = 163,776 Field ROM junctions!
// 16 workgroups (wid.x = output bit 0..15) x 256 threads step all 23 DAG levels via storageBarrier().
@compute @workgroup_size(256)
fn evalRomAll16(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let isRunning = io[IO_HALT] == 0u;
  let bit = wid.x;
  let sliceBase = ${t.romStart}u + bit * ${t.romSliceStride}u;
  for (var lvl: u32 = 0u; lvl < ${t.romLevelCount}u; lvl = lvl + 1u) {
    if (isRunning) {
      let off = tables[${t.romLevelsOff}u + lvl * 2u];
      let cnt = tables[${t.romLevelsOff}u + lvl * 2u + 1u];
      var k = lid.x;
      loop {
        if (k >= cnt) { break; }
        let rel = tables[${t.romRelNodesOff}u + off + k];
        evalA10(sliceBase + rel);
        k = k + 256u;
      }
    }
    storageBarrier();
  }
}

// Stage 4: Optional second 16 x U_11 ROM evaluation when opcode is MISC.LDROM (addr12 < 2048)
@compute @workgroup_size(256)
fn evalRomLdrom(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let needRom = io[IO_HALT] == 0u && io[IO_IS_LDROM] == 1u && io[IO_LDROM_ADDR] < 2048u;
  let bit = wid.x;
  let sliceBase = ${t.romStart}u + bit * ${t.romSliceStride}u;
  for (var lvl: u32 = 0u; lvl < ${t.romLevelCount}u; lvl = lvl + 1u) {
    if (needRom) {
      let off = tables[${t.romLevelsOff}u + lvl * 2u];
      let cnt = tables[${t.romLevelsOff}u + lvl * 2u + 1u];
      var k = lid.x;
      loop {
        if (k >= cnt) { break; }
        let rel = tables[${t.romRelNodesOff}u + off + k];
        evalA10(sliceBase + rel);
        k = k + 256u;
      }
    }
    storageBarrier();
  }
}

// Stage 3: Latch fetched 16-bit instruction from 16 x U_11 ROM (or progRam if PC in 0x800..0x8FF),
// and prepare ROM_ADDR for LDROM if opcode is MISC.LDROM (0xF..6)!
@compute @workgroup_size(1)
fn busLatchInstr() {
  if (io[IO_HALT] == 1u) {
    io[IO_IS_LDROM] = 0u;
    return;
  }
  let pc = io[IO_LAST_PC];
  var instr: u32 = 0xF005u; // HALT out-of-range
  if (pc < 2048u) {
    instr = readBitsFromTable(W_ROM_ROOT, 16u);
  } else if (pc >= 2048u && pc < 2304u) {
    instr = io[IO_PROG_RAM_BASE + (pc - 2048u)] & 0xFFFFu;
  }
  io[IO_LAST_WORD] = instr;
  writeExtBits(UEXT_INSTR_BASE, 16u, instr);

  let isLdrom = ((instr >> 12u) & 0xFu) == 0xFu && (instr & 0xFu) == 6u;
  io[IO_IS_LDROM] = select(0u, 1u, isLdrom);
  if (isLdrom) {
    let r2 = readBitsFromTable(W_REG_Q + 16u, 8u);
    let r3 = readBitsFromTable(W_REG_Q + 24u, 8u);
    let addr12 = ((r2 & 0xFu) << 8u) | r3;
    io[IO_LDROM_ADDR] = addr12;
    if (addr12 < 2048u) {
      writeExtBits(UEXT_ROM_ADDR_BASE, 11u, addr12 & 0x7FFu);
    }
  }
}

// Stage 5: Commit LDROM byte into ROM_IN[0..7] if instruction is MISC.LDROM
@compute @workgroup_size(1)
fn busLatchRomIn() {
  if (io[IO_HALT] == 1u || io[IO_IS_LDROM] == 0u) {
    return;
  }
  let addr12 = io[IO_LDROM_ADDR];
  var romByte: u32 = 0x05u; // matches fetchWordJunction out-of-range (0xF005 & 0xFF)
  if (addr12 < 2048u) {
    romByte = readBitsFromTable(W_ROM_ROOT, 8u);
  } else if (addr12 >= 2048u && addr12 < 2304u) {
    romByte = io[IO_PROG_RAM_BASE + (addr12 - 2048u)] & 0xFFu;
  }
  writeExtBits(UEXT_ROM_IN_BASE, 8u, romByte);
}

// Stage 6 & 10: Evaluate ALL 1,631 CPU combinational junctions across all DAG levels in 1 workgroup!
@compute @workgroup_size(256)
fn evalCpuComb(@builtin(local_invocation_id) lid: vec3<u32>) {
  let isRunning = io[IO_HALT] == 0u;
  for (var lvl: u32 = 0u; lvl < ${t.cpuCombLevelCount}u; lvl = lvl + 1u) {
    if (isRunning) {
      let off = tables[${t.cpuCombLevelsOff}u + lvl * 2u];
      let cnt = tables[${t.cpuCombLevelsOff}u + lvl * 2u + 1u];
      var k = lid.x;
      loop {
        if (k >= cnt) { break; }
        let id = tables[${t.cpuCombNodesOff}u + off + k];
        evalA10(id);
        k = k + 256u;
      }
    }
    storageBarrier();
  }
}

// Stage 7: Evaluate ALL 1,154 RAM 8-to-240 Address & WE Decoder junctions in 1 workgroup!
@compute @workgroup_size(256)
fn evalRamDec(@builtin(local_invocation_id) lid: vec3<u32>) {
  let isRunning = io[IO_HALT] == 0u;
  for (var lvl: u32 = 0u; lvl < ${t.ramDecLevelCount}u; lvl = lvl + 1u) {
    if (isRunning) {
      let off = tables[${t.ramDecLevelsOff}u + lvl * 2u];
      let cnt = tables[${t.ramDecLevelsOff}u + lvl * 2u + 1u];
      var k = lid.x;
      loop {
        if (k >= cnt) { break; }
        let id = tables[${t.ramDecNodesOff}u + off + k];
        evalA10(id);
        k = k + 256u;
      }
    }
    storageBarrier();
  }
}

// Stage 8: Evaluate ALL 8 x 240:1 = 5,736 RAM Read Multiplexer junctions in 8 workgroups!
@compute @workgroup_size(256)
fn evalRamReadMux(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let isRunning = io[IO_HALT] == 0u;
  let bit = wid.x;
  let sliceBase = ${t.ramMuxStart}u + bit * ${t.ramMuxSliceStride}u;
  for (var lvl: u32 = 0u; lvl < ${t.ramMuxLevelCount}u; lvl = lvl + 1u) {
    if (isRunning) {
      let off = tables[${t.ramMuxLevelsOff}u + lvl * 2u];
      let cnt = tables[${t.ramMuxLevelsOff}u + lvl * 2u + 1u];
      var k = lid.x;
      loop {
        if (k >= cnt) { break; }
        let rel = tables[${t.ramMuxRelNodesOff}u + off + k];
        evalA10(sliceBase + rel);
        k = k + 256u;
      }
    }
    storageBarrier();
  }
}

// Stage 9: Route RAM Read MUX byte (< 240) or MMIO byte (>= 240) into MEM_IN[0..7]
@compute @workgroup_size(1)
fn busMemRead() {
  if (io[IO_HALT] == 1u) { return; }
  let memAddr = readBitsFromTable(W_MEM_ADDR, 8u);
  let doRead = state[tables[W_MEM_READ_EN]].x > 0.5;
  var memByte: u32 = 0u;
  if (doRead) {
    if (memAddr < 240u) {
      memByte = readBitsFromTable(W_RAM_READ_OUT, 8u);
      io[IO_LAST_RAM_ADDR] = memAddr;
      io[IO_LAST_RAM_WRITE] = 0u;
    } else if (memAddr == 0xF1u) {
      // TERM_IN: pop from GPU rxRing if available
      let head = io[IO_RX_HEAD];
      let tail = io[IO_RX_TAIL];
      if (head != tail) {
        memByte = io[IO_RX_RING_BASE + (head & IO_RX_RING_MASK)] & 0xFFu;
        io[IO_RX_HEAD] = head + 1u;
      }
    } else if (memAddr == 0xF2u) {
      // TERM_STAT: bit 0 = RX_READY, bit 1 = TX_READY (always 1)
      let hasRx = select(0u, 1u, io[IO_RX_HEAD] != io[IO_RX_TAIL]);
      memByte = hasRx | 2u;
    }
  }
  writeExtBits(UEXT_MEM_IN_BASE, 8u, memByte);
}

// Stage 11: Commit MMIO writes (>= 0xF0) & record active RAM write address
@compute @workgroup_size(1)
fn busCommitMmio() {
  if (io[IO_HALT] == 1u) { return; }
  let doWrite = state[tables[W_MEM_WRITE_EN]].x > 0.5;
  if (!doWrite) { return; }
  let memAddr = readBitsFromTable(W_MEM_ADDR, 8u);
  let val = readBitsFromTable(W_MEM_DATA, 8u);
  if (memAddr < 240u) {
    io[IO_LAST_RAM_ADDR] = memAddr;
    io[IO_LAST_RAM_WRITE] = 1u;
  } else if (memAddr == 0xF0u) {
    let tIdx = io[IO_TX_TAIL];
    io[IO_TX_RING_BASE + (tIdx & IO_TX_RING_MASK)] = val;
    io[IO_TX_TAIL] = tIdx + 1u;
  } else if (memAddr == 0xF3u) {
    io[IO_PROG_ADDR] = val & 0xFFu;
  } else if (memAddr == 0xF4u) {
    io[IO_PROG_HI] = val & 0xFFu;
  } else if (memAddr == 0xF5u) {
    let pa = io[IO_PROG_ADDR] & 0xFFu;
    io[IO_PROG_RAM_BASE + pa] = ((io[IO_PROG_HI] & 0xFFu) << 8u) | (val & 0xFFu);
    io[IO_PROG_ADDR] = (pa + 1u) & 0xFFu;
  }
}

// Stage 12: Settle ALL 1,920 RAM gated cross-coupled NAND SR latches (7,680 junctions!)
// 8 workgroups x 256 threads (1 thread per RAM bit). Runs 3 write relaxation passes + 1 hold pass.
@compute @workgroup_size(256)
fn latchRamAll(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (io[IO_HALT] == 1u) { return; }
  let idx = gid.x;
  if (idx >= ${t.ramLatchCount}u) { return; }
  let base = ${t.ramLatchesOff}u + idx * 6u;
  let sm = tables[base + 0u];
  let rm = tables[base + 1u];
  let q = tables[base + 2u];
  let qb = tables[base + 3u];
  let rowWe = tables[base + 4u];
  let dWire = tables[base + 5u];

  let d = state[dWire].x;
  let we = state[rowWe].x;
  var yQ = state[q].x;
  var yQb = state[qb].x;

  // Write pulse (we = rowWe): 3 relaxation passes settle cross-coupled SR latch
  for (var p: u32 = 0u; p < 3u; p = p + 1u) {
    let pSm = (d + we) / 3.0;
    let ySm = select(0.0, 1.0, pSm < 0.5);
    let pRm = (ySm + we) / 3.0;
    let yRm = select(0.0, 1.0, pRm < 0.5);
    let pQ = (ySm + yQb) / 3.0;
    yQ = select(0.0, 1.0, pQ < 0.5);
    let pQb = (yRm + yQ) / 3.0;
    yQb = select(0.0, 1.0, pQb < 0.5);
  }

  // Hold settle (we = 0): Sm = Rm = 1, Q & QBar lock cleanly in Theorem A10 hold state
  let pSmH = d / 3.0;
  let ySmH = select(0.0, 1.0, pSmH < 0.5);
  let pRmH = ySmH / 3.0;
  let yRmH = select(0.0, 1.0, pRmH < 0.5);
  let pQH = (ySmH + yQb) / 3.0;
  yQ = select(0.0, 1.0, pQH < 0.5);
  let pQbH = (yRmH + yQ) / 3.0;
  yQb = select(0.0, 1.0, pQbH < 0.5);

  state[sm] = vec2<f32>(ySmH, pSmH);
  state[rm] = vec2<f32>(yRmH, pRmH);
  state[q] = vec2<f32>(yQ, pQH);
  state[qb] = vec2<f32>(yQb, pQbH);
}

// Stage 13: Settle ALL 95 CPU two-phase (Phi1, Phi2) master-slave DFFs (760 junctions!)
// 1 workgroup of 128 threads runs all 4 phases (1,0 -> 0,0 -> 0,1 -> 0,0) x 3 passes + snapshots telemetry!
@compute @workgroup_size(128)
fn latchCpuAll(@builtin(local_invocation_id) lid: vec3<u32>) {
  let isRunning = io[IO_HALT] == 0u;
  let i = lid.x;

  // 4 non-overlapping clock phases: (1,0), (0,0), (0,1), (0,0)
  for (var ph: u32 = 0u; ph < 4u; ph = ph + 1u) {
    if (isRunning && i == 0u) {
      let p1 = select(0.0, 1.0, ph == 0u);
      let p2 = select(0.0, 1.0, ph == 2u);
      state[UEXT_PHI1] = vec2<f32>(p1, 0.0);
      state[UEXT_PHI2] = vec2<f32>(p2, 0.0);
    }
    storageBarrier();

    if (isRunning && i < ${t.cpuLatchCount}u) {
      let base = ${t.cpuLatchesOff}u + i * 8u;
      let sm = tables[base + 0u];
      let rm = tables[base + 1u];
      let qm = tables[base + 2u];
      let qmb = tables[base + 3u];
      let ss = tables[base + 4u];
      let rs = tables[base + 5u];
      let q = tables[base + 6u];
      let qb = tables[base + 7u];

      for (var rp: u32 = 0u; rp < 3u; rp = rp + 1u) {
        evalA10(sm);
        evalA10(rm);
        evalA10(qm);
        evalA10(qmb);
        evalA10(ss);
        evalA10(rs);
        evalA10(q);
        evalA10(qb);
      }
    }
    storageBarrier();
  }

  // Thread 0 updates compact telemetry header in ioBuf (zero overhead!)
  if (isRunning && i == 0u) {
    io[IO_CYCLES] = io[IO_CYCLES] + 1u;
    let r0 = readBitsFromTable(W_REG_Q + 0u, 8u);
    let r1 = readBitsFromTable(W_REG_Q + 8u, 8u);
    let r2 = readBitsFromTable(W_REG_Q + 16u, 8u);
    let r3 = readBitsFromTable(W_REG_Q + 24u, 8u);
    let pc = readBitsFromTable(W_PC_Q, 12u);
    let z = select(0u, 1u, state[tables[W_FLAG_Z]].x > 0.5);
    let c = select(0u, 1u, state[tables[W_FLAG_C]].x > 0.5);
    let h = select(0u, 1u, state[tables[W_FLAG_HALT]].x > 0.5);
    let s0 = readBitsFromTable(W_STACK_Q + 0u, 12u);
    let s1 = readBitsFromTable(W_STACK_Q + 12u, 12u);
    let s2 = readBitsFromTable(W_STACK_Q + 24u, 12u);
    let s3 = readBitsFromTable(W_STACK_Q + 36u, 12u);

    io[IO_REGS_PACKED] = r0 | (r1 << 8u) | (r2 << 16u) | (r3 << 24u);
    io[IO_FLAGS_PC] = pc | (z << 12u) | (c << 13u) | (h << 14u);
    io[IO_STACK_01] = s0 | (s1 << 16u);
    io[IO_STACK_23] = s2 | (s3 << 16u);
    io[IO_HALT] = h;
  }
}

// Optional differential-gate helper: snapshot EVERY register, flag, stack slot & all 240 RAM bytes!
@compute @workgroup_size(64)
fn recordTrace(@builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = io[IO_TRACE_INDEX];
  let valid = idx < ${TRACE_MAX_CYCLES}u;
  if (valid) {
    let base = idx * TRACE_STRIDE;
    if (lid.x == 0u) {
      traceBuf[base + 0u] = io[IO_REGS_PACKED];
      traceBuf[base + 1u] = io[IO_FLAGS_PC];
      traceBuf[base + 2u] = io[IO_STACK_01];
      traceBuf[base + 3u] = io[IO_STACK_23];
      traceBuf[base + 4u] = io[IO_CYCLES];
      traceBuf[base + 5u] = io[IO_TX_TAIL];
    }
    // 60 threads pack 4 RAM bytes each -> all 240 RAM bytes directly from RAM SR latch Q outputs!
    if (lid.x < 60u) {
      var packed: u32 = 0u;
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let row = lid.x * 4u + k;
        var bv: u32 = 0u;
        let qOff = W_RAM_Q + row * 8u;
        for (var b: u32 = 0u; b < 8u; b = b + 1u) {
          if (state[tables[qOff + b]].x > 0.5) {
            bv = bv | (1u << b);
          }
        }
        packed = packed | (bv << (k * 8u));
      }
      traceBuf[base + 6u + lid.x] = packed;
    }
  }
  storageBarrier();
  if (valid && lid.x == 0u) {
    io[IO_TRACE_INDEX] = idx + 1u;
  }
}

// Pack all 240 live RAM bytes + 7 register bytes (R0..R3, PC_LO, PC_HI, FLAGS) into io[IO_LIVE_BYTES_BASE..]
// Runs once per interactive frame / readback (64 threads, zero CPU copy for Particles view!).
@compute @workgroup_size(64)
fn packLiveState(@builtin(local_invocation_id) lid: vec3<u32>) {
  if (lid.x < 60u) {
    var packed: u32 = 0u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
      let row = lid.x * 4u + k;
      var bv: u32 = 0u;
      let qOff = W_RAM_Q + row * 8u;
      for (var b: u32 = 0u; b < 8u; b = b + 1u) {
        if (state[tables[qOff + b]].x > 0.5) {
          bv = bv | (1u << b);
        }
      }
      packed = packed | (bv << (k * 8u));
    }
    io[IO_LIVE_BYTES_BASE + lid.x] = packed;
  } else if (lid.x == 60u) {
    io[IO_LIVE_BYTES_BASE + 60u] = io[IO_REGS_PACKED];
  } else if (lid.x == 61u) {
    let fp = io[IO_FLAGS_PC];
    let pcLo = fp & 0xFFu;
    let pcHi = (fp >> 8u) & 0x0Fu;
    let flags = (fp >> 12u) & 0x07u; // bit0=Z, bit1=C, bit2=HALT
    io[IO_LIVE_BYTES_BASE + 61u] = pcLo | (pcHi << 8u) | (flags << 16u);
  }
}
`;
}

export class Aq8rGpuKernel {
  readonly net: UnifiedAq8rNetlist;
  /** Shared Three.js StorageBufferAttribute: rendered directly by Aq8rMachine3D with ZERO CPU copy! */
  readonly stateAttr: StorageBufferAttribute;
  /** Shared Three.js StorageBufferAttribute for live same-cycle IO/PC/RAM telemetry on GPU! */
  readonly ioAttr: StorageBufferAttribute;

  private readonly device: WgDevice;
  private readonly stateBuf: WgBuffer;
  private readonly topoBuf: WgBuffer;
  private readonly thetaBuf: WgBuffer;
  private readonly tablesBuf: WgBuffer;
  private readonly ioBuf: WgBuffer;
  private readonly traceBuf: WgBuffer;

  // Tiny staging readback buffers (NEVER reads back the 180,737-junction stateBuf for rendering!)
  private readonly ioReadBuf: WgBuffer;
  private readonly traceReadBuf: WgBuffer;

  private readonly bindGroup: unknown;
  private readonly pBusLoadPc: unknown;
  private readonly pEvalRomAll16: unknown;
  private readonly pEvalRomLdrom: unknown;
  private readonly pBusLatchInstr: unknown;
  private readonly pBusLatchRomIn: unknown;
  private readonly pEvalCpuComb: unknown;
  private readonly pEvalRamDec: unknown;
  private readonly pEvalRamReadMux: unknown;
  private readonly pBusMemRead: unknown;
  private readonly pBusCommitMmio: unknown;
  private readonly pLatchRamAll: unknown;
  private readonly pLatchCpuAll: unknown;
  private readonly pRecordTrace: unknown;
  private readonly pPackLiveState: unknown;

  private readonly initStateF32: Float32Array;
  private readonly zeroIoU32 = new Uint32Array(IO_TOTAL_WORDS);

  // Host-side RX/TX ring pointers (mirroring GPU ioBuf)
  private rxTail = 0;
  private txReadCursor = 0;
  private pollInFlight = false;
  private dispatchInFlight = false;
  private lastDispatchMs = 0;
  private resetGen = 0;
  private disposed = false;
  private deviceLost = false;
  private onDeviceLostCb?: (info: WgDeviceLostInfo) => void;
  private readonly lostAbortListeners = new Set<(reason: string) => void>();
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private readonly backend: any;

  private telemetry: GpuTelemetrySummary = {
    regs: [0, 0, 0, 0],
    pc: 0,
    z: 0,
    c: 0,
    halt: 0,
    cycles: 0,
    romFetchAddr: 0,
    fetchedWord: 0,
    ramAccessAddr: 0,
    ramWasWrite: false,
    ramBytes: new Uint8Array(RAM_BYTES),
    txTail: 0,
  };

  private onTxChunk?: (text: string) => void;

  static create(renderer: WebGPURenderer, romWords: Uint16Array = MONITOR_ROM_WORDS): Aq8rGpuKernel | null {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const backend = (renderer as any)?.backend;
    if (!backend?.isWebGPUBackend || !backend.device) {
      return null;
    }
    try {
      return new Aq8rGpuKernel(backend, romWords);
    } catch {
      return null;
    }
  }

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private constructor(backend: any, romWords: Uint16Array) {
    this.backend = backend;
    this.device = backend.device as WgDevice;
    this.net = getUnifiedAq8rNetlist();
    programUnifiedRomThetas(this.net, romWords);

    // Handle WebGPU device.lost cleanly with no hang on any pending poll or dispatch
    if (this.device.lost && typeof this.device.lost.then === 'function') {
      void this.device.lost.then((info) => {
        if (this.disposed) return;
        this.deviceLost = true;
        this.pollInFlight = false;
        this.dispatchInFlight = false;
        const msg = `WebGPU device lost (${info?.reason || 'unknown'})`;
        for (const cb of this.lostAbortListeners) {
          try { cb(msg); } catch { /* ignore */ }
        }
        this.lostAbortListeners.clear();
        this.onDeviceLostCb?.(info ?? {});
      });
    }

    // 1. Allocate the shared Three.js StorageBufferAttribute & grab its exact underlying WgBuffer!
    this.initStateF32 = createUnifiedInitialState(this.net);
    this.stateAttr = new StorageBufferAttribute(new Float32Array(this.initStateF32), 2);
    backend.createStorageAttribute(this.stateAttr);
    const attrData = backend.get(this.stateAttr);
    this.stateBuf = attrData.buffer as WgBuffer;

    // 2. Upload flat (inA, inB) topology buffer
    const topoInterleaved = new Uint32Array(this.net.totalSignals * 2);
    for (let i = 0; i < this.net.totalSignals; i++) {
      topoInterleaved[i * 2 + 0] = this.net.inA[i];
      topoInterleaved[i * 2 + 1] = this.net.inB[i];
    }
    this.topoBuf = this.device.createBuffer({
      size: topoInterleaved.byteLength,
      usage: GPU_BUF.STORAGE | GPU_BUF.COPY_DST,
    });
    this.device.queue.writeBuffer(this.topoBuf, 0, topoInterleaved);

    // 3. Upload Field ROM + Theorem A10 threshold buffer (theta)
    this.thetaBuf = this.device.createBuffer({
      size: this.net.theta.byteLength,
      usage: GPU_BUF.STORAGE | GPU_BUF.COPY_DST,
    });
    this.device.queue.writeBuffer(
      this.thetaBuf,
      0,
      this.net.theta.buffer as ArrayBuffer,
      this.net.theta.byteOffset,
      this.net.theta.byteLength
    );

    // 4. Pack all level tables, latch descriptors & wire indices into ONE compact tablesBuf
    const tablesList: number[] = [];
    const pushArr = (arr: ArrayLike<number>): number => {
      const off = tablesList.length;
      for (let i = 0; i < arr.length; i++) tablesList.push(arr[i]);
      return off;
    };
    const pushLevels = (lvls: readonly { offset: number; count: number }[]): number => {
      const off = tablesList.length;
      for (let i = 0; i < lvls.length; i++) {
        tablesList.push(lvls[i].offset, lvls[i].count);
      }
      return off;
    };

    const cpuCombNodesOff = pushArr(this.net.cpuCombLevelNodes);
    const cpuCombLevelsOff = pushLevels(this.net.cpuCombLevels);
    const romRelNodesOff = pushArr(this.net.romSliceLevelRelNodes);
    const romLevelsOff = pushLevels(this.net.romSliceLevels);
    const ramDecNodesOff = pushArr(this.net.ramDecLevelNodes);
    const ramDecLevelsOff = pushLevels(this.net.ramDecLevels);
    const ramMuxRelNodesOff = pushArr(this.net.ramMuxSliceLevelRelNodes);
    const ramMuxLevelsOff = pushLevels(this.net.ramMuxSliceLevels);

    const cpuLatchesOff = tablesList.length;
    for (const l of this.net.cpuLatches) {
      tablesList.push(l.sm, l.rm, l.qm, l.qmb, l.ss, l.rs, l.q, l.qb);
    }
    const ramLatchesOff = tablesList.length;
    for (const l of this.net.ramLatches) {
      tablesList.push(l.sm, l.rm, l.q, l.qb, l.rowWe, l.dataWire);
    }

    const wireTableOff = tablesList.length;
    for (let r = 0; r < 4; r++) pushArr(this.net.regQ[r]);
    pushArr(this.net.pcQ);
    for (let s = 0; s < 4; s++) pushArr(this.net.stackQ[s]);
    tablesList.push(this.net.flagZ, this.net.flagC, this.net.flagHalt);
    pushArr(this.net.memAddrWires);
    pushArr(this.net.memDataWires);
    tablesList.push(this.net.memReadEnWire, this.net.memWriteEnWire);
    pushArr(this.net.romRootOut);
    pushArr(this.net.ramReadOut);
    pushArr(this.net.ramQ);

    const tablesU32 = new Uint32Array(tablesList);
    this.tablesBuf = this.device.createBuffer({
      size: tablesU32.byteLength,
      usage: GPU_BUF.STORAGE | GPU_BUF.COPY_DST,
    });
    this.device.queue.writeBuffer(this.tablesBuf, 0, tablesU32);

    // 5. GPU-resident I/O, MMIO & progRam buffer (shared StorageBufferAttribute so particles read same-cycle PC/RAM!)
    this.ioAttr = new StorageBufferAttribute(new Uint32Array(IO_TOTAL_WORDS), 1);
    backend.createStorageAttribute(this.ioAttr);
    const ioAttrData = backend.get(this.ioAttr);
    this.ioBuf = ioAttrData.buffer as WgBuffer;
    this.device.queue.writeBuffer(this.ioBuf, 0, this.zeroIoU32);

    this.traceBuf = this.device.createBuffer({
      size: TRACE_MAX_CYCLES * TRACE_STRIDE * 4,
      usage: GPU_BUF.STORAGE | GPU_BUF.COPY_SRC | GPU_BUF.COPY_DST,
    });

    this.ioReadBuf = this.device.createBuffer({
      size: IO_TOTAL_WORDS * 4,
      usage: GPU_BUF.MAP_READ | GPU_BUF.COPY_DST,
    });
    this.traceReadBuf = this.device.createBuffer({
      size: TRACE_MAX_CYCLES * TRACE_STRIDE * 4,
      usage: GPU_BUF.MAP_READ | GPU_BUF.COPY_DST,
    });

    // 6. Compile ONE unified WGSL compute shader module & all pipelines
    const wgsl = buildAq8rWgsl({
      cpuCombNodesOff,
      cpuCombLevelsOff,
      cpuCombLevelCount: this.net.cpuCombLevels.length,
      romStart: this.net.romStart,
      romSliceStride: this.net.romSliceStride,
      romRelNodesOff,
      romLevelsOff,
      romLevelCount: this.net.romSliceLevels.length,
      ramDecNodesOff,
      ramDecLevelsOff,
      ramDecLevelCount: this.net.ramDecLevels.length,
      ramMuxStart: this.net.ramMuxStart,
      ramMuxSliceStride: this.net.ramMuxSliceStride,
      ramMuxRelNodesOff,
      ramMuxLevelsOff,
      ramMuxLevelCount: this.net.ramMuxSliceLevels.length,
      cpuLatchesOff,
      cpuLatchCount: this.net.cpuLatches.length,
      ramLatchesOff,
      ramLatchCount: this.net.ramLatches.length,
      wireTableOff,
    });

    const module = this.device.createShaderModule({ code: wgsl });
    const bgl = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'storage' } },
        { binding: 1, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPU_STAGE_COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: [bgl] });

    const makePipe = (entryPoint: string) =>
      this.device.createComputePipeline({ layout, compute: { module, entryPoint } });

    this.pBusLoadPc = makePipe('busLoadPc');
    this.pEvalRomAll16 = makePipe('evalRomAll16');
    this.pEvalRomLdrom = makePipe('evalRomLdrom');
    this.pBusLatchInstr = makePipe('busLatchInstr');
    this.pBusLatchRomIn = makePipe('busLatchRomIn');
    this.pEvalCpuComb = makePipe('evalCpuComb');
    this.pEvalRamDec = makePipe('evalRamDec');
    this.pEvalRamReadMux = makePipe('evalRamReadMux');
    this.pBusMemRead = makePipe('busMemRead');
    this.pBusCommitMmio = makePipe('busCommitMmio');
    this.pLatchRamAll = makePipe('latchRamAll');
    this.pLatchCpuAll = makePipe('latchCpuAll');
    this.pRecordTrace = makePipe('recordTrace');
    this.pPackLiveState = makePipe('packLiveState');

    this.bindGroup = this.device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: { buffer: this.stateBuf } },
        { binding: 1, resource: { buffer: this.topoBuf } },
        { binding: 2, resource: { buffer: this.thetaBuf } },
        { binding: 3, resource: { buffer: this.tablesBuf } },
        { binding: 4, resource: { buffer: this.ioBuf } },
        { binding: 5, resource: { buffer: this.traceBuf } },
      ],
    });
  }

  setTxListener(cb: ((text: string) => void) | undefined): void {
    this.onTxChunk = cb;
  }

  setDeviceLostListener(cb: ((info: WgDeviceLostInfo) => void) | undefined): void {
    this.onDeviceLostCb = cb;
    if (this.deviceLost && cb) {
      cb({ reason: 'unknown', message: 'WebGPU device lost' });
    }
  }

  isDeviceLost(): boolean {
    return this.deviceLost;
  }

  isDispatchInFlight(): boolean {
    return this.dispatchInFlight;
  }

  getLastDispatchMs(): number {
    return this.lastDispatchMs;
  }

  getTelemetry(): GpuTelemetrySummary {
    return this.telemetry;
  }

  /** Underlying raw WebGPU GPUBuffer for `ioAttr` (zero-copy binding for Particles view). */
  getRawIoBuffer(): unknown {
    return this.ioBuf;
  }

  /** Reset machine state & reload Monitor ROM bias thresholds onto the GPU. */
  reset(romWords: Uint16Array = MONITOR_ROM_WORDS, maxWords = ROM_WORDS): void {
    if (this.disposed || this.deviceLost) return;
    this.resetGen++;
    this.loadRomThetas(romWords, maxWords);
    this.device.queue.writeBuffer(
      this.stateBuf,
      0,
      this.initStateF32.buffer as ArrayBuffer,
      this.initStateF32.byteOffset,
      this.initStateF32.byteLength
    );
    this.device.queue.writeBuffer(this.ioBuf, 0, this.zeroIoU32);
    this.rxTail = 0;
    this.txReadCursor = 0;
    this.telemetry = {
      regs: [0, 0, 0, 0],
      pc: 0,
      z: 0,
      c: 0,
      halt: 0,
      cycles: 0,
      romFetchAddr: 0,
      fetchedWord: 0,
      ramAccessAddr: 0,
      ramWasWrite: false,
      ramBytes: new Uint8Array(RAM_BYTES),
      txTail: 0,
    };
  }

  /** Upload Field ROM magnetic bias thresholds (`theta in {dP/6, dP/2}`) into GPU `thetaBuf`. */
  private loadRomThetas(romWords: Uint16Array, maxWords = ROM_WORDS): void {
    const count = Math.min(ROM_WORDS, maxWords);
    if (count === ROM_WORDS) {
      programUnifiedRomThetas(this.net, romWords);
      this.device.queue.writeBuffer(
        this.thetaBuf,
        this.net.romStart * 4,
        this.net.theta.buffer as ArrayBuffer,
        this.net.theta.byteOffset + this.net.romStart * 4,
        16 * this.net.romSliceStride * 4
      );
      return;
    }
    // Fast partial upload for short differential test programs (only `count` words per bit slice)
    const sliceTmp = new Float32Array(count);
    for (let bit = 0; bit < 16; bit++) {
      for (let addr = 0; addr < count; addr++) {
        const w = addr < romWords.length ? romWords[addr] : 0;
        sliceTmp[addr] = ((w >> bit) & 1) === 1 ? THETA_NAND_OPTIMAL : THETA_NOR_OPTIMAL;
      }
      const dstByteOff = (this.net.romStart + bit * this.net.romSliceStride) * 4;
      this.device.queue.writeBuffer(this.thetaBuf, dstByteOff, sliceTmp);
    }
  }

  /** Feed ASCII keystrokes straight into the GPU `ioBuf` RX FIFO ring (`0xF1 TERM_IN`). */
  enqueueRxText(text: string): void {
    if (!text.length || this.disposed || this.deviceLost) return;
    for (let i = 0; i < text.length; i++) {
      const code = text.charCodeAt(i) & 0xff;
      const slot = this.rxTail & IO_RX_RING_MASK;
      this.device.queue.writeBuffer(
        this.ioBuf,
        (IO_RX_RING_BASE + slot) * 4,
        new Uint32Array([code])
      );
      this.rxTail++;
    }
    this.device.queue.writeBuffer(this.ioBuf, IO_RX_TAIL * 4, new Uint32Array([this.rxTail]));
  }

  /** Encode `cycleCount` full 180,737-junction cycles into a single WebGPU CommandEncoder. */
  private encodeCycles(encoder: WgCommandEncoder, cycleCount: number, traceEachCycle = false): void {
    const pass = encoder.beginComputePass();
    pass.setBindGroup(0, this.bindGroup);
    for (let c = 0; c < cycleCount; c++) {
      pass.setPipeline(this.pBusLoadPc);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pEvalRomAll16);
      pass.dispatchWorkgroups(16);

      pass.setPipeline(this.pBusLatchInstr);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pEvalRomLdrom);
      pass.dispatchWorkgroups(16);

      pass.setPipeline(this.pBusLatchRomIn);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pEvalCpuComb);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pEvalRamDec);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pEvalRamReadMux);
      pass.dispatchWorkgroups(8);

      pass.setPipeline(this.pBusMemRead);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pEvalCpuComb);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pBusCommitMmio);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pLatchRamAll);
      pass.dispatchWorkgroups(8);

      pass.setPipeline(this.pLatchCpuAll);
      pass.dispatchWorkgroups(1);

      if (traceEachCycle) {
        pass.setPipeline(this.pRecordTrace);
        pass.dispatchWorkgroups(1);
      }
    }
    pass.end();
  }

  /**
   * Step `cycles` full 180,737-junction cycles directly on GPU for live interactive rendering!
   * Updates the shared Three.js `stateAttr` GPU buffer in-place (ZERO CPU copy to 3D renderer!).
   * Enforces single-in-flight GPU backpressure so slow GPUs never queue-flood across frames,
   * and asynchronously drains only the tiny `ioBuf` TX FIFO + 32-byte telemetry summary when idle.
   */
  stepInteractive(cycles: number): void {
    if (this.disposed || this.deviceLost || this.dispatchInFlight || cycles <= 0) return;

    const dispatchStart = performance.now();
    this.dispatchInFlight = true;
    let triggerPoll = false;
    try {
      const encoder = this.device.createCommandEncoder();
      this.encodeCycles(encoder, cycles, false);
      const packPass = encoder.beginComputePass();
      packPass.setBindGroup(0, this.bindGroup);
      packPass.setPipeline(this.pPackLiveState);
      packPass.dispatchWorkgroups(1);
      packPass.end();

      if (!this.pollInFlight) {
        this.pollInFlight = true;
        triggerPoll = true;
        encoder.copyBufferToBuffer(this.ioBuf, 0, this.ioReadBuf, 0, IO_TOTAL_WORDS * 4);
      }
      this.device.queue.submit([encoder.finish()]);
    } catch {
      this.dispatchInFlight = false;
      if (triggerPoll) this.pollInFlight = false;
      return;
    }

    const donePromise = this.device.queue.onSubmittedWorkDone?.();
    if (donePromise && typeof donePromise.then === 'function') {
      donePromise
        .then(() => {
          this.lastDispatchMs = Math.max(0.05, performance.now() - dispatchStart);
          this.dispatchInFlight = false;
        })
        .catch(() => {
          this.dispatchInFlight = false;
        });
    } else {
      this.lastDispatchMs = Math.max(0.05, performance.now() - dispatchStart);
      this.dispatchInFlight = false;
    }

    if (triggerPoll) {
      const pollGen = this.resetGen;
      this.ioReadBuf
        .mapAsync(GPU_MAP_READ)
        .then(() => {
          if (this.disposed || this.deviceLost) {
            this.pollInFlight = false;
            return;
          }
          if (pollGen !== this.resetGen) {
            this.ioReadBuf.unmap();
            this.pollInFlight = false;
            return;
          }
          const u32 = new Uint32Array(this.ioReadBuf.getMappedRange());
          const regsP = u32[IO_REGS_PACKED];
          const fp = u32[IO_FLAGS_PC];
          const txTail = u32[IO_TX_TAIL];
          const ramBytes = new Uint8Array(RAM_BYTES);
          for (let i = 0; i < 60; i++) {
            const w = u32[IO_LIVE_BYTES_BASE + i];
            ramBytes[i * 4 + 0] = w & 0xff;
            ramBytes[i * 4 + 1] = (w >> 8) & 0xff;
            ramBytes[i * 4 + 2] = (w >> 16) & 0xff;
            ramBytes[i * 4 + 3] = (w >> 24) & 0xff;
          }

          this.telemetry = {
            regs: [
              regsP & 0xff,
              (regsP >> 8) & 0xff,
              (regsP >> 16) & 0xff,
              (regsP >> 24) & 0xff,
            ],
            pc: fp & 0xfff,
            z: (fp >> 12) & 1,
            c: (fp >> 13) & 1,
            halt: (fp >> 14) & 1,
            cycles: u32[IO_CYCLES],
            romFetchAddr: u32[IO_LAST_PC] & 0x7ff,
            fetchedWord: u32[IO_LAST_WORD] & 0xffff,
            ramAccessAddr: u32[IO_LAST_RAM_ADDR] & 0xff,
            ramWasWrite: u32[IO_LAST_RAM_WRITE] === 1,
            ramBytes,
            txTail,
          };

          if (txTail > this.txReadCursor) {
            let chunk = '';
            while (this.txReadCursor < txTail) {
              const b = u32[IO_TX_RING_BASE + (this.txReadCursor & IO_TX_RING_MASK)] & 0xff;
              chunk += String.fromCharCode(b);
              this.txReadCursor++;
            }
            if (chunk.length > 0) this.onTxChunk?.(chunk);
          }

          this.ioReadBuf.unmap();
          this.pollInFlight = false;
        })
        .catch(() => {
          this.pollInFlight = false;
        });
    }
  }

  /**
   * Step an exact number of GPU cycles and read back BOTH the live `ioBuf` telemetry AND
   * the full 180,785-signal `(y, P_j)` GPU `stateBuf` at that exact cycle (used ONLY by
   * verification/parity gates, never on the interactive render path!).
   */
  async stepExactAndReadback(cycles: number): Promise<{
    telemetry: GpuTelemetrySummary;
    txChunk: string;
    stateF32: Float32Array;
  }> {
    await this.waitPollIdle();
    this.pollInFlight = true;
    const stateByteLen = this.net.totalSignals * 2 * 4;
    const stateReadBuf = this.device.createBuffer({
      size: stateByteLen,
      usage: GPU_BUF.MAP_READ | GPU_BUF.COPY_DST,
    });
    let ioMapped = false;
    let stateMapped = false;
    try {
      const encoder = this.device.createCommandEncoder();
      if (cycles > 0) {
        this.encodeCycles(encoder, cycles, false);
      }
      const packPass = encoder.beginComputePass();
      packPass.setBindGroup(0, this.bindGroup);
      packPass.setPipeline(this.pPackLiveState);
      packPass.dispatchWorkgroups(1);
      packPass.end();
      encoder.copyBufferToBuffer(this.ioBuf, 0, this.ioReadBuf, 0, IO_TOTAL_WORDS * 4);
      encoder.copyBufferToBuffer(this.stateBuf, 0, stateReadBuf, 0, stateByteLen);
      this.device.queue.submit([encoder.finish()]);

      await Promise.all([
        this.awaitGpu(this.ioReadBuf.mapAsync(GPU_MAP_READ)).then(() => {
          ioMapped = true;
        }),
        this.awaitGpu(stateReadBuf.mapAsync(GPU_MAP_READ)).then(() => {
          stateMapped = true;
        }),
      ]);

      const u32 = new Uint32Array(this.ioReadBuf.getMappedRange());
      const regsP = u32[IO_REGS_PACKED];
      const fp = u32[IO_FLAGS_PC];
      const txTail = u32[IO_TX_TAIL];
      const ramBytes = new Uint8Array(RAM_BYTES);
      for (let i = 0; i < 60; i++) {
        const w = u32[IO_LIVE_BYTES_BASE + i];
        ramBytes[i * 4 + 0] = w & 0xff;
        ramBytes[i * 4 + 1] = (w >> 8) & 0xff;
        ramBytes[i * 4 + 2] = (w >> 16) & 0xff;
        ramBytes[i * 4 + 3] = (w >> 24) & 0xff;
      }

      const summary: GpuTelemetrySummary = {
        regs: [
          regsP & 0xff,
          (regsP >> 8) & 0xff,
          (regsP >> 16) & 0xff,
          (regsP >> 24) & 0xff,
        ],
        pc: fp & 0xfff,
        z: (fp >> 12) & 1,
        c: (fp >> 13) & 1,
        halt: (fp >> 14) & 1,
        cycles: u32[IO_CYCLES],
        romFetchAddr: u32[IO_LAST_PC] & 0x7ff,
        fetchedWord: u32[IO_LAST_WORD] & 0xffff,
        ramAccessAddr: u32[IO_LAST_RAM_ADDR] & 0xff,
        ramWasWrite: u32[IO_LAST_RAM_WRITE] === 1,
        ramBytes,
        txTail,
      };
      this.telemetry = summary;

      let txChunk = '';
      while (this.txReadCursor < txTail) {
        const b = u32[IO_TX_RING_BASE + (this.txReadCursor & IO_TX_RING_MASK)] & 0xff;
        txChunk += String.fromCharCode(b);
        this.txReadCursor++;
      }
      if (txChunk.length > 0) this.onTxChunk?.(txChunk);

      const stateF32 = new Float32Array(stateReadBuf.getMappedRange()).slice();
      this.ioReadBuf.unmap();
      ioMapped = false;
      stateReadBuf.unmap();
      stateMapped = false;
      return { telemetry: summary, txChunk, stateF32 };
    } finally {
      if (ioMapped) {
        try { this.ioReadBuf.unmap(); } catch { /* ignore */ }
      }
      if (stateMapped) {
        try { stateReadBuf.unmap(); } catch { /* ignore */ }
      }
      try { stateReadBuf.destroy(); } catch { /* ignore */ }
      this.pollInFlight = false;
    }
  }

  /** Race a WebGPU promise against `device.lost` and `dispose()`, unsubscribing cleanly in `finally`. */
  private awaitGpu<T>(promise: Promise<T>): Promise<T> {
    if (this.disposed) return Promise.reject(new Error('Aq8rGpuKernel disposed'));
    if (this.deviceLost) return Promise.reject(new Error('WebGPU device lost'));
    return new Promise<T>((resolve, reject) => {
      let settled = false;
      const onAbort = (reason: string) => {
        if (settled) return;
        settled = true;
        reject(new Error(reason));
      };
      this.lostAbortListeners.add(onAbort);
      promise.then(
        (val) => {
          if (settled) return;
          settled = true;
          this.lostAbortListeners.delete(onAbort);
          if (this.deviceLost) {
            reject(new Error('WebGPU device lost'));
            return;
          }
          if (this.disposed) {
            reject(new Error('Aq8rGpuKernel disposed'));
            return;
          }
          resolve(val);
        },
        (err) => {
          if (settled) return;
          settled = true;
          this.lostAbortListeners.delete(onAbort);
          reject(err);
        }
      );
    });
  }

  /** Wait until any in-flight interactive poll finishes before running exclusive benchmarks/gates. */
  private async waitPollIdle(): Promise<void> {
    const deadline = performance.now() + 2000;
    while ((this.pollInFlight || this.dispatchInFlight) && !this.disposed && !this.deviceLost) {
      if (performance.now() > deadline) {
        throw new Error('Timed out waiting for in-flight WebGPU dispatch to finish');
      }
      await new Promise((r) => setTimeout(r, 4));
    }
    if (this.disposed) {
      throw new Error('Aq8rGpuKernel disposed');
    }
    if (this.deviceLost) {
      throw new Error('WebGPU device lost');
    }
  }

  /** Benchmark pure GPU kernel throughput (cycles/sec across all 180,737 junctions). */
  async benchmarkThroughput(cycles = 256): Promise<GpuThroughputResult> {
    await this.waitPollIdle();
    this.pollInFlight = true;
    try {
      // Save/reset onto Monitor ROM and run a clean batched timing pass
      this.reset(MONITOR_ROM_WORDS);
      this.enqueueRxText('fib 10\n');
      await this.awaitGpu(this.device.queue.onSubmittedWorkDone());

      const t0 = performance.now();
      const encoder = this.device.createCommandEncoder();
      this.encodeCycles(encoder, cycles, false);
      this.device.queue.submit([encoder.finish()]);
      await this.awaitGpu(this.device.queue.onSubmittedWorkDone());
      const elapsedMs = Math.max(0.01, performance.now() - t0);
      const cyclesPerSec = Math.round((cycles / elapsedMs) * 1000);

      return {
        backend: 'webgpu',
        junctionsPerCycle: UNIFIED_TOTAL_JUNCTIONS,
        cyclesExecuted: cycles,
        elapsedMs: Number(elapsedMs.toFixed(2)),
        cyclesPerSec,
        junctionEvalsPerSec: cyclesPerSec * UNIFIED_TOTAL_JUNCTIONS,
      };
    } finally {
      this.pollInFlight = false;
      this.reset(MONITOR_ROM_WORDS);
    }
  }

  /**
   * Differential Gate: Run 1,000 randomized programs on the 180,737-junction WebGPU kernel AND
   * compare EVERY register, PC, Z/C/HALT flag, all 4 call-stack slots, and ALL 240 RAM bytes
   * EVERY SINGLE CYCLE against BOTH `Aq8rJunctionMachine` (CPU) AND `Aq8rRefMachine` (ISA oracle),
   * PLUS verify the full interactive Monitor ROM session (`echo`, arithmetic, `peek`/`poke`, `fib 10`, `run`).
   */
  async runDifferentialGate(programCount = 1000, cyclesPerProgram = 24): Promise<GpuDifferentialResult> {
    await this.waitPollIdle();
    this.pollInFlight = true;
    const t0 = performance.now();

    let totalCyclesCompared = 0;
    let disagreements = 0;
    let firstMismatch: string | null = null;

    // Deterministic PRNG matching tests/aq8r-computer.test.ts
    let seed = 0x51a9c3e7;
    const nextRand = (): number => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed;
    };
    const rInt = (n: number) => nextRand() % n;

    const genRandomProgram = (len = 48): Uint16Array => {
      const rom = new Uint16Array(len);
      for (let i = 0; i < len - 1; i++) {
        const pick = rInt(16);
        const rd = rInt(4);
        const rs = rInt(4);
        if (pick === 0) rom[i] = encodeR(OP.LDI, rd, 0, rInt(256));
        else if (pick === 1) rom[i] = encodeR(OP.ADD, rd, rs);
        else if (pick === 2) rom[i] = encodeR(OP.SUB, rd, rs);
        else if (pick === 3) rom[i] = encodeR(OP.AND, rd, rs);
        else if (pick === 4) rom[i] = encodeR(OP.XOR, rd, rs);
        else if (pick === 5) rom[i] = encodeR(OP.OR, rd, rs);
        else if (pick === 6) rom[i] = encodeR(OP.ADDI, rd, 0, rInt(256));
        else if (pick === 7) rom[i] = encodeR(OP.CMPI, rd, 0, rInt(256));
        else if (pick === 8) rom[i] = encodeR(OP.LD, rd, 0, rInt(RAM_BYTES));
        else if (pick === 9) rom[i] = encodeR(OP.ST, rd, 0, rInt(RAM_BYTES));
        else if (pick === 10) rom[i] = encodeR(OP.LDR, rd, rs);
        else if (pick === 11) rom[i] = encodeR(OP.STR, rd, rs);
        else if (pick === 12) rom[i] = encodeJ(OP.JMP, rInt(len - 1));
        else if (pick === 13) rom[i] = encodeJ(OP.JAL, rInt(len - 1));
        else if (pick === 14) {
          const cond = [BR_COND.BEQ, BR_COND.BNE, BR_COND.BCS, BR_COND.BCC][rInt(4)];
          const tgt = rInt(len - 1);
          const rel = Math.max(-16, Math.min(16, tgt - (i + 1)));
          rom[i] = encodeBr(cond, rel & 0xff);
        } else {
          const sub = [
            MISC_SUB.RET,
            MISC_SUB.MOV,
            MISC_SUB.SHR,
            MISC_SUB.SHL,
            MISC_SUB.CMP,
            MISC_SUB.LDROM,
          ][rInt(6)];
          rom[i] = encodeMisc(sub, rd, rs);
        }
      }
      rom[len - 1] = encodeMisc(MISC_SUB.HALT);
      return rom;
    };

    try {
      const traceBytes = cyclesPerProgram * TRACE_STRIDE * 4;
      const fullRomScratch = new Uint16Array(ROM_WORDS);
      // Clear entire 2048-word Field ROM to 0 once so addresses 48..2047 match fullRomScratch identically
      this.loadRomThetas(fullRomScratch, ROM_WORDS);

      for (let p = 0; p < programCount; p++) {
        const prog = genRandomProgram(48);
        fullRomScratch.fill(0);
        fullRomScratch.set(prog);

        // Upload only the first 48 ROM words across all 16 U_11 slices & reset state/io on GPU
        this.reset(fullRomScratch, 48);

        const encoder = this.device.createCommandEncoder();
        this.encodeCycles(encoder, cyclesPerProgram, true);
        encoder.copyBufferToBuffer(this.traceBuf, 0, this.traceReadBuf, 0, traceBytes);
        this.device.queue.submit([encoder.finish()]);

        // Step CPU junction machine & ISA oracle concurrently while GPU runs!
        const cpu = new Aq8rJunctionMachine(fullRomScratch);
        const oracle = new Aq8rRefMachine(fullRomScratch);
        const cpuSnaps = [];
        for (let c = 0; c < cyclesPerProgram; c++) {
          cpu.stepCycle();
          oracle.step();
          const cSnap = cpu.snapshot();
          const oSnap = oracle.snapshot();
          if (
            cSnap.pc !== oSnap.pc ||
            cSnap.z !== oSnap.z ||
            cSnap.c !== oSnap.c ||
            cSnap.halt !== oSnap.halt
          ) {
            disagreements++;
            if (!firstMismatch) firstMismatch = `p=${p} c=${c} CPU!=Oracle`;
          }
          cpuSnaps.push(cSnap);
        }

        await this.awaitGpu(this.traceReadBuf.mapAsync(GPU_MAP_READ, 0, traceBytes));
        const tr = new Uint32Array(this.traceReadBuf.getMappedRange(0, traceBytes));

        for (let c = 0; c < cyclesPerProgram; c++) {
          totalCyclesCompared++;
          const base = c * TRACE_STRIDE;
          const regsP = tr[base + 0];
          const fp = tr[base + 1];
          const s01 = tr[base + 2];
          const s23 = tr[base + 3];
          const snap = cpuSnaps[c];

          const gR0 = regsP & 0xff;
          const gR1 = (regsP >> 8) & 0xff;
          const gR2 = (regsP >> 16) & 0xff;
          const gR3 = (regsP >> 24) & 0xff;
          const gPc = fp & 0xfff;
          const gZ = (fp >> 12) & 1;
          const gC = (fp >> 13) & 1;
          const gH = (fp >> 14) & 1;
          const gS0 = s01 & 0xfff;
          const gS1 = (s01 >> 16) & 0xfff;
          const gS2 = s23 & 0xfff;
          const gS3 = (s23 >> 16) & 0xfff;

          if (
            gR0 !== snap.regs[0] ||
            gR1 !== snap.regs[1] ||
            gR2 !== snap.regs[2] ||
            gR3 !== snap.regs[3] ||
            gPc !== snap.pc ||
            gZ !== snap.z ||
            gC !== snap.c ||
            gH !== snap.halt ||
            gS0 !== snap.stack[0] ||
            gS1 !== snap.stack[1] ||
            gS2 !== snap.stack[2] ||
            gS3 !== snap.stack[3]
          ) {
            disagreements++;
            if (!firstMismatch) {
              firstMismatch = `p=${p} c=${c} GPU(pc=${gPc},r=[${gR0},${gR1},${gR2},${gR3}],z=${gZ},c=${gC},h=${gH}) != CPU(pc=${snap.pc},r=[${snap.regs}])`;
            }
          } else {
            // Compare ALL 240 RAM bytes EVERY SINGLE CYCLE!
            for (let row = 0; row < RAM_BYTES; row++) {
              const word = tr[base + 6 + (row >> 2)];
              const gByte = (word >> ((row & 3) * 8)) & 0xff;
              if (gByte !== snap.ram[row]) {
                disagreements++;
                if (!firstMismatch) {
                  firstMismatch = `p=${p} c=${c} RAM[0x${row.toString(16)}] GPU=${gByte} != CPU=${snap.ram[row]}`;
                }
                break;
              }
            }
          }
        }
        this.traceReadBuf.unmap();
      }

      const elapsedMs = Math.max(0.01, performance.now() - t0);
      const cyclesPerSec = Math.round((totalCyclesCompared / elapsedMs) * 1000);

      // Full Interactive Monitor ROM Session on GPU vs CPU Reference!
      this.reset(MONITOR_ROM_WORDS);
      const asmUser = assembleAq8r("ldi r0, 'O'\nst r0, [0xF0]\nldi r0, 'K'\nst r0, [0xF0]\nldi r0, 10\nst r0, [0xF0]\nret", 0x800);
      const hexLine = Array.from(asmUser.words, (w) => w.toString(16).toUpperCase().padStart(4, '0')).join(' ');
      const commands = [
        'echo aquarius\n',
        '23 + 89\n',
        'poke 0x10 42\n',
        'peek 0x10\n',
        'fib 10\n',
        `run ${hexLine}\n`,
      ];

      const cpuMon = new Aq8rJunctionMachine(MONITOR_ROM_WORDS);
      let cpuTx = '';
      cpuMon.bus.onTxByte = (b) => {
        cpuTx += String.fromCharCode(b);
      };
      // Boot banner on both GPU & CPU
      const runBatchGpu = async (nCycles: number): Promise<string> => {
        const enc = this.device.createCommandEncoder();
        this.encodeCycles(enc, nCycles, false);
        enc.copyBufferToBuffer(this.ioBuf, 0, this.ioReadBuf, 0, IO_TOTAL_WORDS * 4);
        this.device.queue.submit([enc.finish()]);
        await this.awaitGpu(this.ioReadBuf.mapAsync(GPU_MAP_READ));
        const u32 = new Uint32Array(this.ioReadBuf.getMappedRange());
        const txTail = u32[IO_TX_TAIL];
        let out = '';
        while (this.txReadCursor < txTail) {
          out += String.fromCharCode(u32[IO_TX_RING_BASE + (this.txReadCursor & IO_TX_RING_MASK)] & 0xff);
          this.txReadCursor++;
        }
        this.ioReadBuf.unmap();
        return out;
      };

      let gpuTx = await runBatchGpu(600);
      for (let i = 0; i < 600; i++) cpuMon.stepCycle();

      for (const cmd of commands) {
        this.enqueueRxText(cmd);
        for (let i = 0; i < cmd.length; i++) cpuMon.bus.rxQueue.push(cmd.charCodeAt(i) & 0xff);
        gpuTx += await runBatchGpu(3200);
        for (let i = 0; i < 3200; i++) cpuMon.stepCycle();
      }

      const monitorTranscriptMatch = gpuTx === cpuTx;
      const monitorSessionPassed =
        monitorTranscriptMatch &&
        gpuTx.includes('aquarius') &&
        gpuTx.includes('112 (0x70)') &&
        gpuTx.includes('0x2A (42)') &&
        gpuTx.includes('0 1 1 2 3 5 8 13 21 34') &&
        gpuTx.includes('OK');

      return {
        programsTested: programCount,
        totalCyclesCompared,
        disagreements,
        firstMismatch,
        elapsedMs: Number(elapsedMs.toFixed(1)),
        cyclesPerSec,
        monitorSessionPassed,
        monitorTranscriptMatch,
        monitorTranscript: gpuTx,
        totalJunctionsOnGpu: UNIFIED_TOTAL_JUNCTIONS,
        zeroCpuRenderCopy: true,
        passed: disagreements === 0 && monitorSessionPassed,
      };
    } finally {
      this.pollInFlight = false;
      this.reset(MONITOR_ROM_WORDS);
    }
  }

  dispose(): void {
    this.disposed = true;
    this.pollInFlight = false;
    this.dispatchInFlight = false;
    this.onDeviceLostCb = undefined;
    for (const cb of this.lostAbortListeners) {
      try { cb('Aq8rGpuKernel disposed'); } catch { /* ignore */ }
    }
    this.lostAbortListeners.clear();
    try {
      if (typeof this.backend?.destroyAttribute === 'function') {
        this.backend.destroyAttribute(this.stateAttr);
        this.backend.destroyAttribute(this.ioAttr);
      } else {
        this.stateBuf.destroy();
        this.ioBuf.destroy();
      }
    } catch { /* ignore */ }
    try { this.topoBuf.destroy(); } catch { /* ignore */ }
    try { this.thetaBuf.destroy(); } catch { /* ignore */ }
    try { this.tablesBuf.destroy(); } catch { /* ignore */ }
    try { this.traceBuf.destroy(); } catch { /* ignore */ }
    try { this.ioReadBuf.destroy(); } catch { /* ignore */ }
    try { this.traceReadBuf.destroy(); } catch { /* ignore */ }
  }
}
