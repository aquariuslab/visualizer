import { describe, expect, it } from 'vitest';
import { aq8rBridge } from '../src/computer/aq8rBridge';
import type { Aq8rGpuKernel } from '../src/computer/aq8rGpuKernel';
import { assembleAq8r } from '../src/computer/assembler';
import {
  Aq8rRefMachine,
  BR_COND,
  MISC_SUB,
  OP,
  USER_CODE_BASE,
  encodeBr,
  encodeJ,
  encodeMisc,
  encodeR,
} from '../src/computer/isa';
import { MONITOR_ROM_WORDS } from '../src/computer/monitorRom';
import {
  AquariusRamJunctions,
  AquariusRomU11,
  RAM_DECODER_JUNCTIONS,
  RAM_LATCH_JUNCTIONS,
  RAM_READ_MUX_JUNCTIONS,
  RAM_TOTAL_JUNCTIONS,
  ROM_JUNCTIONS_PER_BIT,
  ROM_TOTAL_JUNCTIONS,
} from '../src/computer/junctionMemory';
import {
  AQ8R_NETLIST,
  Aq8rJunctionMachine,
  getAq8rJunctionBreakdown,
} from '../src/computer/netlist';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function assertSnapshotsIdentical(
  ref: ReturnType<Aq8rRefMachine['snapshot']>,
  jn: ReturnType<Aq8rJunctionMachine['snapshot']>,
  context: string
) {
  expect(jn.pc, `${context}: PC mismatch`).toBe(ref.pc);
  expect(jn.regs, `${context}: regs mismatch`).toEqual(ref.regs);
  expect(jn.stack, `${context}: stack mismatch`).toEqual(ref.stack);
  expect(jn.z, `${context}: Z flag mismatch`).toBe(ref.z);
  expect(jn.c, `${context}: C flag mismatch`).toBe(ref.c);
  expect(jn.halt, `${context}: HALT mismatch`).toBe(ref.halt);
  for (let i = 0; i < ref.ram.length; i++) {
    if (jn.ram[i] !== ref.ram[i]) {
      throw new Error(`${context}: RAM[0x${i.toString(16)}] jn=${jn.ram[i]} ref=${ref.ram[i]}`);
    }
  }
}

describe('AQ-8R General-Purpose Aquarius Fluidic Computer (100% Theorem A10 NAND Junctions)', () => {
  it('compiles the complete AQ-8R machine strictly from Aquarius Theorem A10 & A13 junctions and reports exact block counts', () => {
    const counts = getAq8rJunctionBreakdown();
    expect(counts.cpuStateLatches).toBe(95 * 8); // 760 latch junctions
    expect(counts.cpuTotal).toBe(AQ8R_NETLIST.junctionCount);
    expect(counts.romProgramBiases).toBe(16 * 2048); // 32,768
    expect(counts.romMuxTrees).toBe(16 * 2047 * 4);  // 131,008
    expect(counts.romTotal).toBe(ROM_TOTAL_JUNCTIONS); // 163,776
    expect(counts.ramDecoder).toBe(RAM_DECODER_JUNCTIONS); // 1,154
    expect(counts.ramLatches).toBe(RAM_LATCH_JUNCTIONS);   // 7,680
    expect(counts.ramReadMux).toBe(RAM_READ_MUX_JUNCTIONS);// 5,736
    expect(counts.ramTotal).toBe(RAM_TOTAL_JUNCTIONS);     // 14,570
    expect(counts.grandTotal).toBe(counts.cpuTotal + counts.romTotal + counts.ramTotal);

    const jn = new Aq8rJunctionMachine();
    const audit = jn.verifyAllJunctionsA10();
    expect(audit.mismatches).toBe(0);
    expect(audit.ramLatchMismatches).toBe(0);
    expect(audit.maxPressureErr).toBeLessThan(1e-6);
    expect(audit.passed).toBe(true);
  });

  it('exhaustively verifies ALL 2,048 Monitor ROM words through 16 x U_11 and proves exact full-tree equivalence (10,236 junctions/bit)', () => {
    const romU11 = new AquariusRomU11(MONITOR_ROM_WORDS);

    // Exhaustive readback of ALL 2,048 addresses (0x000..0x7FF) through 16 x U_11
    for (let addr = 0; addr < 2048; addr++) {
      const expected = addr < MONITOR_ROM_WORDS.length ? MONITOR_ROM_WORDS[addr] : 0;
      const actual = romU11.readWord(addr);
      expect(actual, `ROM U_11 mismatch at addr 0x${addr.toString(16)}`).toBe(expected);
    }

    // Prove selected-path readWord matches UN-PRUNED full 10,236-junction U_11 tree on representative addresses
    for (const addr of [0, 1, 7, 42, 0x200, 0x214, 0x7ff]) {
      const expectedWord = addr < MONITOR_ROM_WORDS.length ? MONITOR_ROM_WORDS[addr] : 0;
      for (const bit of [0, 5, 11, 15]) {
        const full = romU11.readBitFullTree(bit, addr);
        expect(full.junctionsEvaluated).toBe(ROM_JUNCTIONS_PER_BIT); // exactly 5*2^11 - 4 = 10,236!
        expect(full.out).toBe((expectedWord >> bit) & 1);
      }
    }
  });

  it('exhaustively verifies ALL 240 bytes of Junction RAM (8-to-240 NAND decoder, 7,680 gated SR latches & 240:1 read MUX)', () => {
    const ram = new AquariusRamJunctions();
    for (let addr = 0; addr < 240; addr++) {
      const val = (addr * 73 + 19) & 0xff;
      ram.writeByte(addr, val);
    }
    for (let addr = 0; addr < 240; addr++) {
      const expected = (addr * 73 + 19) & 0xff;
      expect(ram.readByte(addr), `Junction RAM mismatch at 0x${addr.toString(16)}`).toBe(expected);
    }
    const audit = ram.verifyAllRamLatchesA10();
    expect(audit.latchJunctions).toBe(7680);
    expect(audit.mismatches).toBe(0);
    expect(audit.passed).toBe(true);
  });

  it('executes assembled Fibonacci + subroutine + MMIO output program bit-identically on reference ISA and junction CPU', () => {
    const src = `
      ; Compute F(0)..F(15) mod 256, store to RAM[0x10..0x1F], and write to TERM_OUT (0xF0)
      LDI R0, 0         ; A = F(0)
      LDI R1, 1         ; B = F(1)
      LDI R2, 0x10      ; RAM ptr
      LDI R3, 16        ; count
    loop:
      STR R0, [R2]      ; RAM[ptr] = A
      ST  R0, [0xF0]    ; TERM_OUT = A
      JAL step_fib      ; subroutine call using 4-deep NAND latch stack!
      ADDI R2, 1
      ADDI R3, 255      ; R3--
      BNE loop
      HALT

    step_fib:
      ST R2, [0x00]     ; save R2
      MOV R2, R0        ; tmp = A
      ADD R2, R1        ; tmp = A + B
      MOV R0, R1        ; A = B
      MOV R1, R2        ; B = tmp
      LD R2, [0x00]     ; restore R2
      RET
    `;
    const { words } = assembleAq8r(src);
    const ref = new Aq8rRefMachine(words);
    const jn = new Aq8rJunctionMachine(words);

    for (let cyc = 0; cyc < 250; cyc++) {
      ref.step();
      jn.stepCycle();
      assertSnapshotsIdentical(ref.snapshot(), jn.snapshot(), `fib cycle ${cyc}`);
      if (ref.halt) break;
    }

    expect(ref.halt).toBe(1);
    expect(jn.verifyAllJunctionsA10().passed).toBe(true);
    expect(jn.bus.txBuffer).toEqual([0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 121, 98]);
  });

  it('differential fuzzes 1,000 randomized programs comparing EVERY register, stack slot, flag & RAM byte EVERY cycle', () => {
    const rng = mulberry32(20261128);
    const progLen = 28;
    const stepsPerProg = 24;

    for (let trial = 0; trial < 1000; trial++) {
      const rom = new Uint16Array(progLen + 2);
      for (let i = 0; i < progLen; i++) {
        const pick = Math.floor(rng() * 19);
        const rd = Math.floor(rng() * 4);
        const rs = Math.floor(rng() * 4);
        const imm = Math.floor(rng() * 256);
        const ramAddr = Math.floor(rng() * 32); // keep writes inside 0x00..0x1F so RAM diffs stay rich
        let w = 0;
        switch (pick) {
          case 0: w = encodeR(OP.LDI, rd, 0, imm); break;
          case 1: w = encodeR(OP.ADD, rd, rs); break;
          case 2: w = encodeR(OP.SUB, rd, rs); break;
          case 3: w = encodeR(OP.AND, rd, rs); break;
          case 4: w = encodeR(OP.XOR, rd, rs); break;
          case 5: w = encodeR(OP.OR, rd, rs); break;
          case 6: w = encodeR(OP.ADDI, rd, 0, imm); break;
          case 7: w = encodeR(OP.CMPI, rd, 0, imm); break;
          case 8: w = encodeR(OP.LD, rd, 0, ramAddr); break;
          case 9: w = encodeR(OP.ST, rd, 0, ramAddr); break;
          case 10: w = encodeR(OP.LDR, rd, rs); break;
          case 11: w = encodeR(OP.STR, rd, rs); break;
          case 12: w = encodeJ(OP.JMP, Math.floor(rng() * progLen)); break;
          case 13: w = encodeJ(OP.JAL, Math.floor(rng() * progLen)); break;
          case 14: {
            const cond = Math.floor(rng() * 4);
            const target = Math.floor(rng() * progLen);
            w = encodeBr(cond as (typeof BR_COND)[keyof typeof BR_COND], target - (i + 1));
            break;
          }
          case 15: w = encodeMisc(MISC_SUB.RET); break;
          case 16: w = encodeMisc(MISC_SUB.MOV, rd, rs); break;
          case 17: w = encodeMisc(MISC_SUB.SHR, rd); break;
          default: {
            const mSub = [MISC_SUB.SHL, MISC_SUB.CMP, MISC_SUB.LDROM][Math.floor(rng() * 3)];
            w = encodeMisc(mSub, rd, rs);
            break;
          }
        }
        rom[i] = w;
      }
      rom[progLen] = encodeMisc(MISC_SUB.HALT);

      const ref = new Aq8rRefMachine(rom);
      const jn = new Aq8rJunctionMachine(rom);

      // Seed identical RX queue bytes so even random MMIO reads from 0xF1 match!
      for (let k = 0; k < 8; k++) {
        const b = Math.floor(rng() * 256);
        ref.bus.rxQueue.push(b);
        jn.bus.rxQueue.push(b);
      }

      for (let cyc = 0; cyc < stepsPerProg; cyc++) {
        ref.step();
        jn.stepCycle();
        assertSnapshotsIdentical(ref.snapshot(), jn.snapshot(), `trial ${trial} cyc ${cyc}`);
        if (ref.halt) break;
      }

      // Spot-verify every single one of ~1,800 junctions against Theorem A10 every 25th trial
      if (trial % 25 === 0) {
        const audit = jn.verifyAllJunctionsA10();
        expect(audit.passed, `trial ${trial} A10 junction audit failed`).toBe(true);
      }
    }
  });

  it('runs the full interactive Monitor Shell ROM (echo, arithmetic, peek/poke, fib, run hex & asm) identically on both machines', () => {
    const ref = new Aq8rRefMachine(MONITOR_ROM_WORDS);
    const jn = new Aq8rJunctionMachine(MONITOR_ROM_WORDS);

    // Assemble a small user program at 0x800 that prints "HI\n" via MMIO 0xF0 and returns!
    const userProg = assembleAq8r(
      `
      LDI R0, 'H'
      ST  R0, [0xF0]
      LDI R0, 'I'
      ST  R0, [0xF0]
      LDI R0, 10
      ST  R0, [0xF0]
      RET
    `,
      USER_CODE_BASE
    );
    const hexCmd =
      'run ' +
      Array.from(userProg.words)
        .map((w) => w.toString(16).toUpperCase().padStart(4, '0'))
        .join(' ');

    const session = [
      'echo hello aquarius',
      '23 + 89',
      '144 ^ 89',
      'poke 0x10 42',
      'peek 0x10',
      'fib 12',
      hexCmd,
    ].join('\n') + '\n';

    for (let i = 0; i < session.length; i++) {
      const code = session.charCodeAt(i);
      ref.bus.rxQueue.push(code);
      jn.bus.rxQueue.push(code);
    }

    // Run until all typed commands finish and monitor returns to prompt
    for (let cyc = 0; cyc < 18000; cyc++) {
      ref.step();
      jn.stepCycle();
      if (cyc % 200 === 0) {
        assertSnapshotsIdentical(ref.snapshot(), jn.snapshot(), `monitor cyc ${cyc}`);
      }
      if (jn.bus.rxQueue.length === 0 && cyc > 6000 && jn.bus.txBuffer.length > 0) {
        const tail = String.fromCharCode(...jn.bus.txBuffer.slice(-2));
        if (tail === '> ') {
          // Verify exact parity right at idle prompt!
          assertSnapshotsIdentical(ref.snapshot(), jn.snapshot(), `monitor end cyc ${cyc}`);
          break;
        }
      }
    }

    const refOut = String.fromCharCode(...ref.bus.txBuffer);
    const jnOut = String.fromCharCode(...jn.bus.txBuffer);
    expect(jnOut).toBe(refOut);
    expect(jnOut).toContain('aquarius aq-8r');
    expect(jnOut).toContain('hello aquarius\n');
    expect(jnOut).toContain('112 (0x70)\n');
    expect(jnOut).toContain('201 (0xC9)\n');
    expect(jnOut).toContain('ok\n');
    expect(jnOut).toContain('0x2A (42)\n');
    expect(jnOut).toContain('0 1 1 2 3 5 8 13 21 34 55 89\n');
    expect(jnOut).toContain('HI\n');
    expect(jn.verifyAllJunctionsA10().passed).toBe(true);
  });

  it('forwards live WebGPU kernel telemetry through aq8rBridge.getTelemetry()', () => {
    const fakeKernel = {
      net: { totalJunctions: 180737 },
      setTxListener: () => {},
      reset: () => {},
      getTelemetry: () => ({
        regs: [0x12, 0x34, 0x56, 0x78] as [number, number, number, number],
        pc: 0x1ab,
        z: 1,
        c: 0,
        halt: 0,
        cycles: 4321,
        romFetchAddr: 0x1aa,
        fetchedWord: 0x90f0,
        ramAccessAddr: 0x10,
        ramWasWrite: true,
        txTail: 17,
      }),
    } as unknown as Aq8rGpuKernel;

    try {
      aq8rBridge.attachGpuKernel(fakeKernel);
      const tel = aq8rBridge.getTelemetry();
      expect(tel.pc).toBe(0x1ab);
      expect(tel.cycles).toBe(4321);
      expect(tel.regs).toEqual([0x12, 0x34, 0x56, 0x78]);
      expect(tel.z).toBe(1);
      expect(tel.c).toBe(0);
      expect(tel.halt).toBe(0);
      expect(tel.junctionCount).toBe(180737);
      expect(tel.romFetchAddr).toBe(0x1aa);
      expect(tel.fetchedWord).toBe(0x90f0);
      expect(tel.ramAccessAddr).toBe(0x10);
      expect(tel.ramWasWrite).toBe(true);
      expect(tel.version).toBe(4321);
      expect(aq8rBridge.isBurstActive()).toBe(true);
      aq8rBridge.clearBurst();
      expect(aq8rBridge.isBurstActive()).toBe(false);
    } finally {
      aq8rBridge.attachGpuKernel(null);
      aq8rBridge.clearBurst();
    }
  });

  it('triggers burst on WebGL2 fallback for submitCommandLine, sendRawKeys, and reset', () => {
    aq8rBridge.attachGpuKernel(null);
    aq8rBridge.clearBurst();
    expect(aq8rBridge.hasGpuKernel()).toBe(false);
    expect(aq8rBridge.isBurstActive()).toBe(false);

    aq8rBridge.submitCommandLine('fib 10');
    expect(aq8rBridge.isBurstActive()).toBe(true);

    aq8rBridge.clearBurst();
    expect(aq8rBridge.isBurstActive()).toBe(false);

    aq8rBridge.sendRawKeys('help\n');
    expect(aq8rBridge.isBurstActive()).toBe(true);

    aq8rBridge.clearBurst();
    expect(aq8rBridge.isBurstActive()).toBe(false);

    aq8rBridge.reset();
    expect(aq8rBridge.isBurstActive()).toBe(true);

    aq8rBridge.clearBurst();
    expect(aq8rBridge.isBurstActive()).toBe(false);
  });
});
