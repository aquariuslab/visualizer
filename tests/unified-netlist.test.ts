import { describe, expect, it } from 'vitest';
import {
  Aq8rRefMachine,
  MMIO,
  RAM_BYTES,
  ROM_WORDS,
  USER_CODE_BASE,
  USER_CODE_WORDS,
  createIoBus,
  readDataByte,
  writeDataByte,
} from '../src/computer/isa';
import { assembleAq8r } from '../src/computer/assembler';
import { MONITOR_ROM_WORDS } from '../src/computer/monitorRom';
import { Aq8rJunctionMachine } from '../src/computer/netlist';
import {
  UEXT,
  UNIFIED_CPU_JUNCTIONS,
  UNIFIED_RAM_JUNCTIONS,
  UNIFIED_ROM_JUNCTIONS,
  UNIFIED_TOTAL_JUNCTIONS,
  buildUnifiedAq8rNetlist,
  createUnifiedInitialState,
  type LevelSlice,
  type UnifiedAq8rNetlist,
} from '../src/computer/unifiedNetlist';

/** Verify a levelised partition has zero intra-level or forward-level dependencies. */
function assertRaceFreeLevels(
  nodeIds: Uint32Array,
  levels: readonly LevelSlice[],
  inA: Uint32Array,
  inB: Uint32Array,
  baseOffset = 0
): void {
  const blockNodes = new Set<number>();
  for (let i = 0; i < nodeIds.length; i++) blockNodes.add(baseOffset + nodeIds[i]);

  const settled = new Set<number>();
  for (let l = 0; l < levels.length; l++) {
    const { offset, count } = levels[l];
    for (let k = 0; k < count; k++) {
      const id = baseOffset + nodeIds[offset + k];
      const a = inA[id];
      const b = inB[id];
      if (blockNodes.has(a)) {
        expect(settled.has(a)).toBe(true);
      }
      if (blockNodes.has(b)) {
        expect(settled.has(b)).toBe(true);
      }
    }
    for (let k = 0; k < count; k++) {
      settled.add(baseOffset + nodeIds[offset + k]);
    }
  }
  expect(settled.size).toBe(nodeIds.length);
}

/**
 * Exact software twin of our 13-stage WebGPU compute kernel executing ALL 180,737 junctions
 * strictly from `UnifiedAq8rNetlist` level tables (used to validate level tables before GPU run).
 */
function runUnifiedLevelisedCycle(
  net: UnifiedAq8rNetlist,
  state: Float32Array,
  bus: ReturnType<typeof createIoBus>
): void {
  const readBits = (wires: readonly number[] | Uint32Array): number => {
    let v = 0;
    for (let i = 0; i < wires.length; i++) {
      if (state[wires[i] * 2] > 0.5) v |= 1 << i;
    }
    return v;
  };
  const writeBits = (base: number, count: number, val: number): void => {
    for (let i = 0; i < count; i++) {
      state[(base + i) * 2] = (val >> i) & 1;
      state[(base + i) * 2 + 1] = 0;
    }
  };
  const evalJunction = (id: number): void => {
    const a = state[net.inA[id] * 2];
    const b = state[net.inB[id] * 2];
    const pj = (a + b) / 3;
    state[id * 2] = pj < net.theta[id] ? 1 : 0;
    state[id * 2 + 1] = pj;
  };
  const evalRomAll16 = (): void => {
    for (let bit = 0; bit < 16; bit++) {
      const base = net.romStart + bit * net.romSliceStride;
      for (let l = 0; l < net.romSliceLevels.length; l++) {
        const { offset, count } = net.romSliceLevels[l];
        for (let k = 0; k < count; k++) {
          evalJunction(base + net.romSliceLevelRelNodes[offset + k]);
        }
      }
    }
  };
  const evalCpuComb = (): void => {
    for (let l = 0; l < net.cpuCombLevels.length; l++) {
      const { offset, count } = net.cpuCombLevels[l];
      for (let k = 0; k < count; k++) {
        evalJunction(net.cpuCombLevelNodes[offset + k]);
      }
    }
  };

  if (state[net.flagHalt * 2] > 0.5) return;

  // Stage 1-2: Fetch instruction through ALL 163,776 ROM junctions (or progRam if PC >= 0x800)
  const pc = readBits(net.pcQ);
  writeBits(UEXT.ROM_ADDR_BASE, 11, pc & 0x7ff);
  evalRomAll16();
  let instr = 0xf005;
  if (pc < ROM_WORDS) {
    instr = readBits(net.romRootOut);
  } else if (pc >= USER_CODE_BASE && pc < USER_CODE_BASE + USER_CODE_WORDS) {
    instr = bus.progRam[pc - USER_CODE_BASE];
  }
  writeBits(UEXT.INSTR_BASE, 16, instr);

  // Stage 3-5: LDROM fetch through the same 16 x U_11 ROM if opcode is MISC.LDROM
  const isLdrom = ((instr >> 12) & 0xf) === 0xf && (instr & 0xf) === 6;
  if (isLdrom) {
    const r2 = readBits(net.regQ[2]);
    const r3 = readBits(net.regQ[3]);
    const romAddr12 = ((r2 & 0xf) << 8) | r3;
    let romByte = 0;
    if (romAddr12 < ROM_WORDS) {
      writeBits(UEXT.ROM_ADDR_BASE, 11, romAddr12 & 0x7ff);
      evalRomAll16();
      romByte = readBits(net.romRootOut) & 0xff;
    } else if (romAddr12 >= USER_CODE_BASE && romAddr12 < USER_CODE_BASE + USER_CODE_WORDS) {
      romByte = bus.progRam[romAddr12 - USER_CODE_BASE] & 0xff;
    }
    writeBits(UEXT.ROM_IN_BASE, 8, romByte);
  }

  // Stage 6: CPU decode + address generation
  evalCpuComb();

  // Stage 7-8: RAM 8-to-240 decoder (1,154 junctions) + 8 x 240:1 read MUX (5,736 junctions)
  for (let l = 0; l < net.ramDecLevels.length; l++) {
    const { offset, count } = net.ramDecLevels[l];
    for (let k = 0; k < count; k++) {
      evalJunction(net.ramDecLevelNodes[offset + k]);
    }
  }
  for (let bit = 0; bit < 8; bit++) {
    const base = net.ramMuxStart + bit * net.ramMuxSliceStride;
    for (let l = 0; l < net.ramMuxSliceLevels.length; l++) {
      const { offset, count } = net.ramMuxSliceLevels[l];
      for (let k = 0; k < count; k++) {
        evalJunction(base + net.ramMuxSliceLevelRelNodes[offset + k]);
      }
    }
  }

  // Stage 9: Route RAM read MUX output or MMIO into MEM_IN[0..7]
  const memAddr = readBits(net.memAddrWires);
  const doRead = state[net.memReadEnWire * 2] > 0.5;
  let memByte = 0;
  if (doRead) {
    if (memAddr < RAM_BYTES) {
      memByte = readBits(net.ramReadOut);
    } else {
      memByte = readDataByte(bus, memAddr, true);
    }
  }
  writeBits(UEXT.MEM_IN_BASE, 8, memByte);

  // Stage 10: Final CPU combinational propagation with live MEM_IN
  evalCpuComb();

  // Stage 11: Commit MMIO writes (>= 0xF0)
  if (state[net.memWriteEnWire * 2] > 0.5 && memAddr >= RAM_BYTES) {
    writeDataByte(bus, memAddr, readBits(net.memDataWires));
  }

  // Stage 12: Settle ALL 1,920 RAM gated SR latches (7,680 junctions)
  for (let i = 0; i < net.ramLatches.length; i++) {
    const l = net.ramLatches[i];
    const d = state[l.dataWire * 2];
    const we = state[l.rowWe * 2];
    for (let p = 0; p < 3; p++) {
      const pSm = (d + we) / 3;
      const ySm = pSm < 0.5 ? 1 : 0;
      const pRm = (ySm + we) / 3;
      const yRm = pRm < 0.5 ? 1 : 0;
      const pQ = (ySm + state[l.qb * 2]) / 3;
      const yQ = pQ < 0.5 ? 1 : 0;
      const pQb = (yRm + yQ) / 3;
      const yQb = pQb < 0.5 ? 1 : 0;
      state[l.sm * 2] = ySm; state[l.sm * 2 + 1] = pSm;
      state[l.rm * 2] = yRm; state[l.rm * 2 + 1] = pRm;
      state[l.q * 2] = yQ; state[l.q * 2 + 1] = pQ;
      state[l.qb * 2] = yQb; state[l.qb * 2 + 1] = pQb;
    }
    // Hold pass (we = 0)
    const pSm = d / 3;
    const ySm = pSm < 0.5 ? 1 : 0;
    const pRm = ySm / 3;
    const yRm = pRm < 0.5 ? 1 : 0;
    const pQ = (ySm + state[l.qb * 2]) / 3;
    const yQ = pQ < 0.5 ? 1 : 0;
    const pQb = (yRm + yQ) / 3;
    const yQb = pQb < 0.5 ? 1 : 0;
    state[l.sm * 2] = ySm; state[l.sm * 2 + 1] = pSm;
    state[l.rm * 2] = yRm; state[l.rm * 2 + 1] = pRm;
    state[l.q * 2] = yQ; state[l.q * 2 + 1] = pQ;
    state[l.qb * 2] = yQb; state[l.qb * 2 + 1] = pQb;
  }

  // Stage 13: Settle ALL 95 CPU two-phase master-slave DFFs (760 junctions) across 4 phases
  const phases: [number, number][] = [
    [1, 0],
    [0, 0],
    [0, 1],
    [0, 0],
  ];
  for (const [p1, p2] of phases) {
    state[UEXT.PHI1 * 2] = p1;
    state[UEXT.PHI2 * 2] = p2;
    for (let pass = 0; pass < 3; pass++) {
      for (let i = 0; i < net.cpuLatches.length; i++) {
        const l = net.cpuLatches[i];
        evalJunction(l.sm);
        evalJunction(l.rm);
        evalJunction(l.qm);
        evalJunction(l.qmb);
        evalJunction(l.ss);
        evalJunction(l.rs);
        evalJunction(l.q);
        evalJunction(l.qb);
      }
    }
  }
}

describe('Unified Levelised 180,737-Junction AQ-8R Netlist', () => {
  it('compiles exact 180,737 junctions with race-free parallel DAG levels across all blocks', () => {
    const net = buildUnifiedAq8rNetlist(MONITOR_ROM_WORDS);
    expect(net.totalJunctions).toBe(180_737);
    expect(UNIFIED_CPU_JUNCTIONS).toBe(2_391);
    expect(UNIFIED_ROM_JUNCTIONS).toBe(163_776);
    expect(UNIFIED_RAM_JUNCTIONS).toBe(14_570);
    expect(UNIFIED_TOTAL_JUNCTIONS).toBe(180_737);
    expect(net.cpuCombLevels.length).toBeGreaterThan(10);
    expect(net.romSliceLevels.length).toBe(23);
    expect(net.ramDecLevels.length).toBeGreaterThanOrEqual(4);
    expect(net.ramMuxSliceLevels.length).toBe(16);

    // Prove EVERY SINGLE level table is 100% race-free for parallel GPU execution!
    assertRaceFreeLevels(net.cpuCombLevelNodes, net.cpuCombLevels, net.inA, net.inB, 0);
    for (let bit = 0; bit < 16; bit++) {
      assertRaceFreeLevels(
        net.romSliceLevelRelNodes,
        net.romSliceLevels,
        net.inA,
        net.inB,
        net.romStart + bit * net.romSliceStride
      );
    }
    assertRaceFreeLevels(net.ramDecLevelNodes, net.ramDecLevels, net.inA, net.inB, 0);
    for (let bit = 0; bit < 8; bit++) {
      assertRaceFreeLevels(
        net.ramMuxSliceLevelRelNodes,
        net.ramMuxSliceLevels,
        net.inA,
        net.inB,
        net.ramMuxStart + bit * net.ramMuxSliceStride
      );
    }
  });

  it('executes a full multi-instruction program (ALU, RAM, JAL/RET, LDROM, MMIO) bit-identically to CPU & ISA oracle', () => {
    const asm = assembleAq8r(`
      ldi r0, 0
      ldi r1, 1
      ldi r2, 0
      ldi r3, 0
      st r1, [0x10]
      ld r2, [0x10]
      add r0, r2
      addi r1, 7
      st r1, [0x2A]
      ld r3, [0x2A]
      xor r3, r0
      st r3, [0xF0]
      jal sub1
      st r0, [0xEF]
      halt
    sub1:
      addi r0, 41
      ret
    `);
    const rom = new Uint16Array(ROM_WORDS);
    rom.set(asm.words);

    const net = buildUnifiedAq8rNetlist(rom);
    const state = createUnifiedInitialState(net);
    const uBus = createIoBus(rom);

    const cpu = new Aq8rJunctionMachine(rom);
    const oracle = new Aq8rRefMachine(rom);

    for (let cyc = 0; cyc < 20; cyc++) {
      runUnifiedLevelisedCycle(net, state, uBus);
      cpu.stepCycle();
      oracle.step();

      const snap = cpu.snapshot();
      const oSnap = oracle.snapshot();
      expect(snap).toEqual(oSnap);

      // Compare every register, PC, flags, stack, and all 240 RAM bytes!
      for (let r = 0; r < 4; r++) {
        let v = 0;
        for (let b = 0; b < 8; b++) if (state[net.regQ[r][b] * 2] > 0.5) v |= 1 << b;
        expect(v).toBe(snap.regs[r]);
      }
      let pc = 0;
      for (let b = 0; b < 12; b++) if (state[net.pcQ[b] * 2] > 0.5) pc |= 1 << b;
      expect(pc).toBe(snap.pc);
      expect(state[net.flagZ * 2] > 0.5 ? 1 : 0).toBe(snap.z);
      expect(state[net.flagC * 2] > 0.5 ? 1 : 0).toBe(snap.c);
      expect(state[net.flagHalt * 2] > 0.5 ? 1 : 0).toBe(snap.halt);

      for (let row = 0; row < RAM_BYTES; row++) {
        let byteVal = 0;
        for (let b = 0; b < 8; b++) if (state[net.ramQ[row * 8 + b] * 2] > 0.5) byteVal |= 1 << b;
        expect(byteVal).toBe(snap.ram[row]);
      }
    }

    expect(uBus.txBuffer).toEqual(cpu.bus.txBuffer);
    expect(uBus.txBuffer[0]).toBe(9); // (1+7) XOR 1 = 9
    expect(MMIO.TERM_OUT).toBe(0xf0);
  });
});
