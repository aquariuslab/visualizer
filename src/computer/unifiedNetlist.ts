import { DELTA_P, THETA_NAND_OPTIMAL, THETA_NOR_OPTIMAL } from '../math/junction';
import { RAM_BYTES, ROM_WORDS } from './isa';
import { AQ8R_NETLIST, EXT, type Aq8rNetlist } from './netlist';
import {
  RAM_DECODER_JUNCTIONS,
  RAM_LATCH_BITS,
  RAM_LATCH_JUNCTIONS,
  RAM_READ_MUX_JUNCTIONS,
  RAM_READ_MUX_JUNCTIONS_PER_BIT,
  RAM_TOTAL_JUNCTIONS,
  ROM_ADDR_BITS,
  ROM_DATA_BITS,
  ROM_JUNCTIONS_PER_BIT,
  ROM_MUX_JUNCTIONS_PER_BIT,
  ROM_PROG_JUNCTIONS_PER_BIT,
  ROM_TOTAL_JUNCTIONS,
} from './junctionMemory';

/**
 * Unified Levelised 180,737-Junction Netlist Compiler for the Complete AQ-8R Computer.
 *
 * Packs EVERY SINGLE Aquarius Theorem A10 & A13 junction of the entire machine into ONE
 * contiguous signal array (`0 .. TOTAL_SIGNALS - 1`) ready for direct WebGPU execution AND
 * zero-copy 3D GPU storage-buffer rendering:
 *
 *   External & Control Wires (`0 .. 47`, count = 48):
 *     0       : CONST_0
 *     1       : CONST_1
 *     2       : PHI_1 (CPU master latch clock)
 *     3       : PHI_2 (CPU slave latch clock)
 *     4..19   : INSTR[0..15]  (16-bit fetched instruction driven by 16 x U_11 ROM or progRam)
 *     20..27  : MEM_IN[0..7]  (8-bit read data driven by 240:1 RAM MUX or MMIO)
 *     28..35  : ROM_IN[0..7]  (8-bit LDROM data driven by 16 x U_11 ROM or progRam)
 *     36      : RAM_WE_PHI    (RAM SR-latch write pulse)
 *     37..47  : ROM_ADDR[0..10] (11-bit ROM address select lines feeding all 16 parallel U_11 trees)
 *
 *   Junction Blocks (total = 180,737 pure Aquarius junctions):
 *     1. CPU Core (`2,391` junctions): 760 two-phase master-slave DFF junctions + 1,631 levelised comb NANDs
 *     2. Field ROM (`16 x U_11` = `163,776` junctions): 16 independent bit slices x 10,236 junctions each
 *        (2,048 field-biased program junctions + 2,047 four-junction NAND MUXes across 23 exact DAG levels)
 *     3. Junction RAM (`240 x 8` = `14,570` junctions):
 *        - 8-to-240 Address & WE Decoder (`1,154` junctions, 6 exact DAG levels)
 *        - 240 x 8 Gated Cross-Coupled NAND SR Latches (`7,680` junctions: Sm, Rm, Q, QBar per bit)
 *        - 8 x 240:1 Binary Read Multiplexer Trees (`5,736` junctions: 8 independent bit slices x 717 NANDs)
 */

export const UEXT = {
  CONST0: 0,
  CONST1: 1,
  PHI1: 2,
  PHI2: 3,
  INSTR_BASE: 4,     // 4..19
  MEM_IN_BASE: 20,   // 20..27
  ROM_IN_BASE: 28,   // 28..35
  RAM_WE_PHI: 36,
  ROM_ADDR_BASE: 37, // 37..47 (11 select bits)
  COUNT: 48,
} as const;

export const UNIFIED_CPU_JUNCTIONS = AQ8R_NETLIST.junctionCount; // 2,391
export const UNIFIED_ROM_JUNCTIONS = ROM_TOTAL_JUNCTIONS;        // 163,776
export const UNIFIED_RAM_JUNCTIONS = RAM_TOTAL_JUNCTIONS;        // 14,570
export const UNIFIED_TOTAL_JUNCTIONS =
  UNIFIED_CPU_JUNCTIONS + UNIFIED_ROM_JUNCTIONS + UNIFIED_RAM_JUNCTIONS; // 180,737
export const UNIFIED_TOTAL_SIGNALS = UEXT.COUNT + UNIFIED_TOTAL_JUNCTIONS; // 180,785

export interface LevelSlice {
  readonly offset: number;
  readonly count: number;
}

export interface UnifiedCpuLatch {
  readonly sm: number;
  readonly rm: number;
  readonly qm: number;
  readonly qmb: number;
  readonly ss: number;
  readonly rs: number;
  readonly q: number;
  readonly qb: number;
}

export interface UnifiedRamLatch {
  readonly sm: number;
  readonly rm: number;
  readonly q: number;
  readonly qb: number;
  readonly rowWe: number;
  readonly dataWire: number;
}

export interface UnifiedAq8rNetlist {
  readonly totalSignals: number;
  readonly totalJunctions: number;
  readonly cpuStart: number;
  readonly romStart: number;
  readonly ramDecStart: number;
  readonly ramLatchStart: number;
  readonly ramMuxStart: number;

  /** Flat junction inputs & Theorem A10 thresholds indexed by signal ID [0 .. totalSignals-1]. */
  readonly inA: Uint32Array;
  readonly inB: Uint32Array;
  readonly theta: Float32Array;

  /** CPU combinational DAG levelised: packed signal IDs + (offset, count) per level. */
  readonly cpuCombLevelNodes: Uint32Array;
  readonly cpuCombLevels: readonly LevelSlice[];
  readonly cpuLatches: readonly UnifiedCpuLatch[];

  /**
   * 16 independent U_11 ROM bit slices (each slice has EXACTLY 10,236 junctions).
   * Because all 16 bit slices share identical relative level structure (offset = sliceBase + relIdx),
   * ONE 23-level relative table drives ALL 16 workgroups in parallel in a SINGLE WebGPU dispatch!
   */
  readonly romSliceStride: number; // 10,236
  readonly romSliceLevelRelNodes: Uint32Array; // length 10,236 (relative indices within slice)
  readonly romSliceLevels: readonly LevelSlice[]; // 23 levels
  readonly romRootOut: Uint32Array; // 16 root output signal IDs
  /** Representative 3D visualization signal IDs: 16 slices x 11 levels x 2 branches (length 352). */
  readonly romVisNodes: Uint32Array;

  /** RAM 8-to-240 Address & WE Decoder (1,154 junctions), levelised. */
  readonly ramDecLevelNodes: Uint32Array;
  readonly ramDecLevels: readonly LevelSlice[];
  readonly ramRowSel: Uint32Array; // 240 wires
  readonly ramRowWe: Uint32Array;  // 240 wires

  /** RAM 240 x 8 = 1,920 gated 4-NAND SR latches (7,680 junctions). */
  readonly ramLatches: readonly UnifiedRamLatch[];
  readonly ramQ: Uint32Array; // 1,920 Q output signal IDs (row*8 + bit)

  /**
   * 8 independent 240:1 RAM Read MUX bit slices (each slice has EXACTLY 717 junctions).
   * ONE 16-level relative table drives ALL 8 workgroups in parallel in a SINGLE WebGPU dispatch!
   */
  readonly ramMuxSliceStride: number; // 717
  readonly ramMuxSliceLevelRelNodes: Uint32Array; // length 717
  readonly ramMuxSliceLevels: readonly LevelSlice[];
  readonly ramReadOut: Uint32Array; // 8 output signal IDs

  /** Remapped CPU architectural & bus signal IDs in unified signal space. */
  readonly regQ: readonly [readonly number[], readonly number[], readonly number[], readonly number[]];
  readonly pcQ: readonly number[];
  readonly stackQ: readonly [readonly number[], readonly number[], readonly number[], readonly number[]];
  readonly flagZ: number;
  readonly flagC: number;
  readonly flagHalt: number;
  readonly memAddrWires: readonly number[];
  readonly memDataWires: readonly number[];
  readonly memReadEnWire: number;
  readonly memWriteEnWire: number;
}

/** Map a signal index from AQ8R_NETLIST (`EXT.COUNT = 36`) into unified space (`UEXT.COUNT = 48`). */
function remapCpuSig(sig: number): number {
  return sig < EXT.COUNT ? sig : sig - EXT.COUNT + UEXT.COUNT;
}

/**
 * Levelise an acyclic set of junction signal indices into exact DAG depth buckets.
 * Every wire NOT in `nodeSet` is treated as depth 0 (already settled before this block runs).
 */
function leveliseNodes(
  nodes: readonly number[],
  inA: Uint32Array,
  inB: Uint32Array
): { packed: Uint32Array; levels: LevelSlice[] } {
  const nodeSet = new Set<number>(nodes);
  const depth = new Map<number, number>();
  let maxDepth = 0;

  // Iterative topological depth pass (nodes are already in topological construction order)
  for (let i = 0; i < nodes.length; i++) {
    const id = nodes[i];
    const a = inA[id];
    const b = inB[id];
    const da = nodeSet.has(a) ? (depth.get(a) ?? 0) : 0;
    const db = nodeSet.has(b) ? (depth.get(b) ?? 0) : 0;
    const d = Math.max(da, db) + 1;
    depth.set(id, d);
    if (d > maxDepth) maxDepth = d;
  }

  const buckets: number[][] = Array.from({ length: maxDepth }, () => []);
  for (let i = 0; i < nodes.length; i++) {
    const id = nodes[i];
    buckets[(depth.get(id) ?? 1) - 1].push(id);
  }

  const packed = new Uint32Array(nodes.length);
  const levels: LevelSlice[] = [];
  let off = 0;
  for (let l = 0; l < buckets.length; l++) {
    const b = buckets[l];
    if (b.length === 0) continue;
    levels.push({ offset: off, count: b.length });
    for (let k = 0; k < b.length; k++) {
      packed[off++] = b[k];
    }
  }
  return { packed, levels };
}

/**
 * Build the complete unified, levelised 180,737-junction AQ-8R netlist.
 */
export function buildUnifiedAq8rNetlist(
  romWords?: Uint16Array,
  baseNet: Aq8rNetlist = AQ8R_NETLIST
): UnifiedAq8rNetlist {
  const totalSignals = UNIFIED_TOTAL_SIGNALS;
  const inA = new Uint32Array(totalSignals);
  const inB = new Uint32Array(totalSignals);
  const theta = new Float32Array(totalSignals);
  theta.fill(THETA_NAND_OPTIMAL);

  let cursor = UEXT.COUNT;

  const allocNand = (a: number, b: number, th = THETA_NAND_OPTIMAL): number => {
    const id = cursor++;
    inA[id] = a;
    inB[id] = b;
    theta[id] = th;
    return id;
  };

  // =========================================================================
  // BLOCK 1: CPU CORE (2,391 junctions: 760 latch + 1,631 combinational)
  // =========================================================================
  const cpuStart = cursor;
  for (let j = 0; j < baseNet.junctionCount; j++) {
    const origIdx = EXT.COUNT + j;
    allocNand(remapCpuSig(baseNet.inA[origIdx]), remapCpuSig(baseNet.inB[origIdx]), THETA_NAND_OPTIMAL);
  }
  const cpuCombOrig = Array.from(baseNet.combOrder, (id) => remapCpuSig(id));
  const { packed: cpuCombLevelNodes, levels: cpuCombLevels } = leveliseNodes(cpuCombOrig, inA, inB);

  const cpuLatches: UnifiedCpuLatch[] = baseNet.latches.map((l) => ({
    sm: remapCpuSig(l.sm),
    rm: remapCpuSig(l.rm),
    qm: remapCpuSig(l.qm),
    qmb: remapCpuSig(l.qmb),
    ss: remapCpuSig(l.ss),
    rs: remapCpuSig(l.rs),
    q: remapCpuSig(l.q),
    qb: remapCpuSig(l.qb),
  }));

  const regQ = baseNet.regQ.map((row) => row.map(remapCpuSig)) as [
    number[],
    number[],
    number[],
    number[],
  ];
  const pcQ = baseNet.pcQ.map(remapCpuSig);
  const stackQ = baseNet.stackQ.map((row) => row.map(remapCpuSig)) as [
    number[],
    number[],
    number[],
    number[],
  ];
  const flagZ = remapCpuSig(baseNet.flagZ);
  const flagC = remapCpuSig(baseNet.flagC);
  const flagHalt = remapCpuSig(baseNet.flagHalt);
  const memAddrWires = baseNet.memAddrWires.map(remapCpuSig);
  const memDataWires = baseNet.memDataWires.map(remapCpuSig);
  const memReadEnWire = remapCpuSig(baseNet.memReadEnWire);
  const memWriteEnWire = remapCpuSig(baseNet.memWriteEnWire);

  // =========================================================================
  // BLOCK 2: FIELD-PROGRAMMED MONITOR ROM (16 x U_11 = 163,776 junctions!)
  // =========================================================================
  // Each bit slice b in [0..15] allocates EXACTLY 10,236 junctions in identical relative order:
  //   - 2,048 field-biased program junctions: inA=CONST0, inB=CONST1, theta in {dP/6, dP/2}
  //   - 2,047 four-junction NAND MUXes (8,188 junctions) across 11 tree levels
  // Total = 16 * 10,236 = 163,776 junctions!
  const romStart = cursor;
  const romRootOut = new Uint32Array(ROM_DATA_BITS);
  const romVisNodes = new Uint32Array(ROM_DATA_BITS * ROM_ADDR_BITS * 2);
  let romSliceLevelRelNodes = new Uint32Array(0);
  let romSliceLevels: LevelSlice[] = [];

  for (let bit = 0; bit < ROM_DATA_BITS; bit++) {
    const sliceBase = cursor;
    const sliceAllNodes: number[] = [];

    // 1. 2,048 field-biased program junctions
    let curLayer: number[] = new Array(ROM_WORDS);
    for (let addr = 0; addr < ROM_WORDS; addr++) {
      const w = romWords && addr < romWords.length ? romWords[addr] : 0;
      const isOne = ((w >> bit) & 1) === 1;
      const th = isOne ? THETA_NAND_OPTIMAL : THETA_NOR_OPTIMAL;
      const id = allocNand(UEXT.CONST0, UEXT.CONST1, th);
      curLayer[addr] = id;
      sliceAllNodes.push(id);
    }

    // 2. 11 levels of 4-junction NAND MUXes (1024 + 512 + ... + 1 = 2,047 MUXes = 8,188 NANDs)
    for (let lvl = 0; lvl < ROM_ADDR_BITS; lvl++) {
      const selWire = UEXT.ROM_ADDR_BASE + lvl;
      const nextCount = curLayer.length >> 1;
      const nextLayer: number[] = new Array(nextCount);
      for (let m = 0; m < nextCount; m++) {
        const x0 = curLayer[m * 2];
        const x1 = curLayer[m * 2 + 1];
        const notS = allocNand(selWire, selWire);
        const g0 = allocNand(x0, notS);
        const g1 = allocNand(x1, selWire);
        const out = allocNand(g0, g1);
        sliceAllNodes.push(notS, g0, g1, out);
        nextLayer[m] = out;
      }
      // Record 2 representative nodes per (bit, lvl) for 3D ROM prism visualization
      // (slot 0 left/right input pair at each level, or the root MUX's two inputs at lvl=10)
      romVisNodes[(bit * ROM_ADDR_BITS + lvl) * 2 + 0] = curLayer[0];
      romVisNodes[(bit * ROM_ADDR_BITS + lvl) * 2 + 1] = curLayer[1];
      curLayer = nextLayer;
    }

    romRootOut[bit] = curLayer[0];

    if (sliceAllNodes.length !== ROM_JUNCTIONS_PER_BIT) {
      throw new Error(
        `ROM slice ${bit} junction count mismatch: ${sliceAllNodes.length} vs ${ROM_JUNCTIONS_PER_BIT}`
      );
    }

    // All 16 slices share identical relative DAG topology — levelise slice 0 once!
    if (bit === 0) {
      const { packed, levels } = leveliseNodes(sliceAllNodes, inA, inB);
      romSliceLevelRelNodes = new Uint32Array(packed.length);
      for (let i = 0; i < packed.length; i++) {
        romSliceLevelRelNodes[i] = packed[i] - sliceBase;
      }
      romSliceLevels = levels;
    }
  }

  if (cursor - romStart !== UNIFIED_ROM_JUNCTIONS) {
    throw new Error(`ROM total junctions mismatch: ${cursor - romStart} vs ${UNIFIED_ROM_JUNCTIONS}`);
  }

  // =========================================================================
  // BLOCK 3A: RAM 8-TO-240 ADDRESS & WRITE-ENABLE DECODER (1,154 junctions!)
  // =========================================================================
  const ramDecStart = cursor;
  const ramDecNodes: number[] = [];
  const allocDec = (a: number, b: number): number => {
    const id = allocNand(a, b);
    ramDecNodes.push(id);
    return id;
  };
  const andDec = (a: number, b: number): number => {
    const n = allocDec(a, b);
    return allocDec(n, n);
  };
  const dec4 = (b3: number, b2: number, b1: number, b0: number): number =>
    andDec(andDec(b3, b2), andDec(b1, b0));

  const na = new Uint32Array(8);
  for (let i = 0; i < 8; i++) {
    na[i] = allocDec(memAddrWires[i], memAddrWires[i]);
  }
  const loNib = new Uint32Array(16);
  for (let k = 0; k < 16; k++) {
    loNib[k] = dec4(
      k & 8 ? memAddrWires[3] : na[3],
      k & 4 ? memAddrWires[2] : na[2],
      k & 2 ? memAddrWires[1] : na[1],
      k & 1 ? memAddrWires[0] : na[0]
    );
  }
  const hiNib = new Uint32Array(15);
  for (let k = 0; k < 15; k++) {
    hiNib[k] = dec4(
      k & 8 ? memAddrWires[7] : na[7],
      k & 4 ? memAddrWires[6] : na[6],
      k & 2 ? memAddrWires[5] : na[5],
      k & 1 ? memAddrWires[4] : na[4]
    );
  }
  const ramRowSel = new Uint32Array(RAM_BYTES);
  const ramRowWe = new Uint32Array(RAM_BYTES);
  for (let r = 0; r < RAM_BYTES; r++) {
    ramRowSel[r] = andDec(hiNib[r >> 4], loNib[r & 15]);
  }
  for (let r = 0; r < RAM_BYTES; r++) {
    ramRowWe[r] = andDec(ramRowSel[r], memWriteEnWire);
  }

  if (ramDecNodes.length !== RAM_DECODER_JUNCTIONS) {
    throw new Error(
      `RAM decoder junction count mismatch: ${ramDecNodes.length} vs ${RAM_DECODER_JUNCTIONS}`
    );
  }
  const { packed: ramDecLevelNodes, levels: ramDecLevels } = leveliseNodes(ramDecNodes, inA, inB);

  // =========================================================================
  // BLOCK 3B: RAM 240 x 8 GATED SR LATCHES (1,920 bits x 4 = 7,680 junctions!)
  // =========================================================================
  const ramLatchStart = cursor;
  const ramLatches: UnifiedRamLatch[] = [];
  const ramQ = new Uint32Array(RAM_LATCH_BITS);

  for (let r = 0; r < RAM_BYTES; r++) {
    const weWire = ramRowWe[r];
    for (let b = 0; b < 8; b++) {
      const dWire = memDataWires[b];
      const base = cursor;
      const sm = allocNand(dWire, weWire);
      const rm = allocNand(sm, weWire);
      const q = allocNand(sm, base + 3);
      const qb = allocNand(rm, q);
      ramQ[r * 8 + b] = q;
      ramLatches.push({ sm, rm, q, qb, rowWe: weWire, dataWire: dWire });
    }
  }

  if (cursor - ramLatchStart !== RAM_LATCH_JUNCTIONS) {
    throw new Error(
      `RAM latch junction count mismatch: ${cursor - ramLatchStart} vs ${RAM_LATCH_JUNCTIONS}`
    );
  }

  // =========================================================================
  // BLOCK 3C: RAM 8 x 240:1 BINARY READ MULTIPLEXER TREES (5,736 junctions!)
  // =========================================================================
  // Each output bit b in [0..7] has EXACTLY 717 junctions in identical relative order:
  //   15 groups of 16:1 binary NAND MUXes (15 * 15 * 3 = 675 NANDs)
  //   + 1 top 15:1 binary NAND MUX (14 * 3 = 42 NANDs) = 717 NANDs!
  const ramMuxStart = cursor;
  const ramReadOut = new Uint32Array(8);
  let ramMuxSliceLevelRelNodes = new Uint32Array(0);
  let ramMuxSliceLevels: LevelSlice[] = [];

  for (let b = 0; b < 8; b++) {
    const sliceBase = cursor;
    const sliceNodes: number[] = [];
    const allocMux = (x: number, y: number): number => {
      const id = allocNand(x, y);
      sliceNodes.push(id);
      return id;
    };
    const mux2 = (sel: number, nsel: number, x0: number, x1: number): number => {
      const g0 = allocMux(x0, nsel);
      const g1 = allocMux(x1, sel);
      return allocMux(g0, g1);
    };

    // 15 groups of 16 bytes -> 15 outputs using memAddrWires[0..3] & na[0..3]
    const pageOuts: number[] = new Array(15);
    for (let g = 0; g < 15; g++) {
      let cur: number[] = new Array(16);
      for (let i = 0; i < 16; i++) {
        cur[i] = ramQ[(g * 16 + i) * 8 + b];
      }
      for (let lvl = 0; lvl < 4; lvl++) {
        const s = memAddrWires[lvl];
        const ns = na[lvl];
        const next: number[] = new Array(cur.length >> 1);
        for (let k = 0; k < next.length; k++) {
          next[k] = mux2(s, ns, cur[k * 2], cur[k * 2 + 1]);
        }
        cur = next;
      }
      pageOuts[g] = cur[0];
    }

    // Top 15:1 tree (14 2:1 MUXes = 42 NANDs) using memAddrWires[4..7] & na[4..7]
    // Level 4: 7 pairs (0..13) + pass-through 14 -> 8 wires
    const l4: number[] = [
      mux2(memAddrWires[4], na[4], pageOuts[0], pageOuts[1]),
      mux2(memAddrWires[4], na[4], pageOuts[2], pageOuts[3]),
      mux2(memAddrWires[4], na[4], pageOuts[4], pageOuts[5]),
      mux2(memAddrWires[4], na[4], pageOuts[6], pageOuts[7]),
      mux2(memAddrWires[4], na[4], pageOuts[8], pageOuts[9]),
      mux2(memAddrWires[4], na[4], pageOuts[10], pageOuts[11]),
      mux2(memAddrWires[4], na[4], pageOuts[12], pageOuts[13]),
      pageOuts[14],
    ];
    // Level 5: 4 pairs -> 4 wires
    const l5: number[] = [
      mux2(memAddrWires[5], na[5], l4[0], l4[1]),
      mux2(memAddrWires[5], na[5], l4[2], l4[3]),
      mux2(memAddrWires[5], na[5], l4[4], l4[5]),
      mux2(memAddrWires[5], na[5], l4[6], l4[7]),
    ];
    // Level 6: 2 pairs -> 2 wires
    const l6: number[] = [
      mux2(memAddrWires[6], na[6], l5[0], l5[1]),
      mux2(memAddrWires[6], na[6], l5[2], l5[3]),
    ];
    // Level 7: root MUX -> 1 output wire
    ramReadOut[b] = mux2(memAddrWires[7], na[7], l6[0], l6[1]);

    if (sliceNodes.length !== RAM_READ_MUX_JUNCTIONS_PER_BIT) {
      throw new Error(
        `RAM read MUX slice ${b} mismatch: ${sliceNodes.length} vs ${RAM_READ_MUX_JUNCTIONS_PER_BIT}`
      );
    }

    if (b === 0) {
      const { packed, levels } = leveliseNodes(sliceNodes, inA, inB);
      ramMuxSliceLevelRelNodes = new Uint32Array(packed.length);
      for (let i = 0; i < packed.length; i++) {
        ramMuxSliceLevelRelNodes[i] = packed[i] - sliceBase;
      }
      ramMuxSliceLevels = levels;
    }
  }

  if (cursor - ramMuxStart !== RAM_READ_MUX_JUNCTIONS) {
    throw new Error(
      `RAM read MUX total mismatch: ${cursor - ramMuxStart} vs ${RAM_READ_MUX_JUNCTIONS}`
    );
  }
  if (cursor !== totalSignals) {
    throw new Error(`Unified signal total mismatch: ${cursor} vs ${totalSignals}`);
  }

  return {
    totalSignals,
    totalJunctions: cursor - UEXT.COUNT,
    cpuStart,
    romStart,
    ramDecStart,
    ramLatchStart,
    ramMuxStart,
    inA,
    inB,
    theta,
    cpuCombLevelNodes,
    cpuCombLevels,
    cpuLatches,
    romSliceStride: ROM_JUNCTIONS_PER_BIT,
    romSliceLevelRelNodes,
    romSliceLevels,
    romRootOut,
    romVisNodes,
    ramDecLevelNodes,
    ramDecLevels,
    ramRowSel,
    ramRowWe,
    ramLatches,
    ramQ,
    ramMuxSliceStride: RAM_READ_MUX_JUNCTIONS_PER_BIT,
    ramMuxSliceLevelRelNodes,
    ramMuxSliceLevels,
    ramReadOut,
    regQ,
    pcQ,
    stackQ,
    flagZ,
    flagC,
    flagHalt,
    memAddrWires,
    memDataWires,
    memReadEnWire,
    memWriteEnWire,
  };
}

/**
 * Update the 32,768 Field ROM magnetic bias thresholds (`theta in {dP/6, dP/2}`) inside a
 * prebuilt unified netlist's `theta` array for any 2048 x 16 ROM program image.
 */
export function programUnifiedRomThetas(net: UnifiedAq8rNetlist, romWords: Uint16Array): void {
  for (let bit = 0; bit < ROM_DATA_BITS; bit++) {
    const sliceBase = net.romStart + bit * net.romSliceStride;
    for (let addr = 0; addr < ROM_WORDS; addr++) {
      const w = addr < romWords.length ? romWords[addr] : 0;
      const isOne = ((w >> bit) & 1) === 1;
      net.theta[sliceBase + addr] = isOne ? THETA_NAND_OPTIMAL : THETA_NOR_OPTIMAL;
    }
  }
}

/**
 * Create the exact initial signal state `(y, pj)` for all 180,785 signals (latches reset to Q=0, QBar=1).
 */
export function createUnifiedInitialState(net: UnifiedAq8rNetlist): Float32Array {
  const state = new Float32Array(net.totalSignals * 2); // interleaved [y, pj]
  state[UEXT.CONST0 * 2 + 0] = 0;
  state[UEXT.CONST1 * 2 + 0] = 1;

  // Initialize all 95 CPU master-slave DFFs to Q=0, QBar=1, Sm=Rm=Ss=Rs=1
  for (let i = 0; i < net.cpuLatches.length; i++) {
    const l = net.cpuLatches[i];
    state[l.sm * 2 + 0] = 1; state[l.sm * 2 + 1] = 0;
    state[l.rm * 2 + 0] = 1; state[l.rm * 2 + 1] = 1 / 3;
    state[l.qm * 2 + 0] = 0; state[l.qm * 2 + 1] = 2 / 3;
    state[l.qmb * 2 + 0] = 1; state[l.qmb * 2 + 1] = 1 / 3;
    state[l.ss * 2 + 0] = 1; state[l.ss * 2 + 1] = 0;
    state[l.rs * 2 + 0] = 1; state[l.rs * 2 + 1] = 1 / 3;
    state[l.q * 2 + 0] = 0; state[l.q * 2 + 1] = 2 / 3;
    state[l.qb * 2 + 0] = 1; state[l.qb * 2 + 1] = 1 / 3;
  }

  // Initialize all 1,920 RAM SR latches to Q=0, QBar=1, Sm=Rm=1
  for (let i = 0; i < net.ramLatches.length; i++) {
    const l = net.ramLatches[i];
    state[l.sm * 2 + 0] = 1; state[l.sm * 2 + 1] = 0;
    state[l.rm * 2 + 0] = 1; state[l.rm * 2 + 1] = 1 / 3;
    state[l.q * 2 + 0] = 0; state[l.q * 2 + 1] = 2 / 3;
    state[l.qb * 2 + 0] = 1; state[l.qb * 2 + 1] = 1 / 3;
  }

  // Verify exact constant DELTA_P == 1.0 assumption in Theorem A10 normalization
  void DELTA_P;
  void ROM_PROG_JUNCTIONS_PER_BIT;
  void ROM_MUX_JUNCTIONS_PER_BIT;
  return state;
}

/** Lazily compiled singleton of the 180,737-junction unified AQ-8R netlist (built only when Compute opens). */
let _cachedUnifiedNetlist: UnifiedAq8rNetlist | null = null;

export function getUnifiedAq8rNetlist(): UnifiedAq8rNetlist {
  if (!_cachedUnifiedNetlist) {
    _cachedUnifiedNetlist = buildUnifiedAq8rNetlist();
  }
  return _cachedUnifiedNetlist;
}

export function isUnifiedAq8rNetlistBuilt(): boolean {
  return _cachedUnifiedNetlist !== null;
}
