import { describe, expect, it } from 'vitest';
import {
  FIB_MACHINE_SPEC,
  createFibonacciState,
  evaluateU3JunctionLevel,
  readFibonacciRegisters,
  tickFibonacciMachine,
  verifyAllJunctionsA10,
} from '../src/math/computeMachine';
import type { Bit } from '../src/math/junction';

describe('Aquarius Junction-Level Compute Machine (Theorems A10 & A13)', () => {
  it('builds the 8-bit Fibonacci processor from strictly 200 pure Theorem A10 NAND junctions', () => {
    expect(FIB_MACHINE_SPEC.junctionCount).toBe(200);
    // 64 Reg A + 64 Reg B + 72 Adder
    const regA = FIB_MACHINE_SPEC.junctions.filter((j) => j.group === 'regA_m' || j.group === 'regA_s');
    const regB = FIB_MACHINE_SPEC.junctions.filter((j) => j.group === 'regB_m' || j.group === 'regB_s');
    const adder = FIB_MACHINE_SPEC.junctions.filter((j) => j.group === 'adder');
    expect(regA.length).toBe(64);
    expect(regB.length).toBe(64);
    expect(adder.length).toBe(72);
    // Every junction sits strictly in the NAND window (theta = 0.5 dP)
    for (const j of FIB_MACHINE_SPEC.junctions) {
      expect(j.theta).toBeCloseTo(0.5, 12);
    }
  });

  it('computes F(k) mod 256 EXACTLY for 1,000 clock ticks with every single one of 200 junctions verified against A10', () => {
    const state = createFibonacciState(0, 1);

    let refA = 0;
    let refB = 1;

    // Step 0 check
    const initRegs = readFibonacciRegisters(state);
    expect(initRegs.a).toBe(0);
    expect(initRegs.b).toBe(1);
    expect(initRegs.sum).toBe(1);
    const initAudit = verifyAllJunctionsA10(state);
    expect(initAudit.passed).toBe(true);

    // 1,000 full two-phase clock ticks!
    for (let k = 1; k <= 1000; k++) {
      const nextRefA = refB;
      const nextRefB = (refA + refB) & 0xff;
      refA = nextRefA;
      refB = nextRefB;

      const regs = tickFibonacciMachine(state);
      expect(regs.a).toBe(refA);
      expect(regs.b).toBe(refB);
      expect(regs.sum).toBe((refA + refB) & 0xff);

      // Verify EVERY SINGLE ONE of the 200 junctions strictly satisfies P_j = (a+b)/3 & y = [P_j < theta]
      const audit = verifyAllJunctionsA10(state);
      expect(audit.readoutMismatches).toBe(0);
      expect(audit.maxPressureErr).toBeLessThan(1e-12);
      expect(audit.passed).toBe(true);
    }

    // Spot check known Pisano period pi(256) = 384 -> F(1000) mod 256 == F(1000 mod 384 = 232) mod 256
    let pA = 0;
    let pB = 1;
    for (let i = 0; i < 1000; i++) {
      const nxt = (pA + pB) & 0xff;
      pA = pB;
      pB = nxt;
    }
    const finalRegs = readFibonacciRegisters(state);
    expect(finalRegs.a).toBe(pA);
    expect(finalRegs.b).toBe(pB);
  });

  it('evaluates ALL 256 3-variable Boolean functions on the 36-junction U_3 network with exact A10 junction pressures', () => {
    for (let f = 0; f < 256; f++) {
      const tt: Bit[] = [];
      for (let idx = 0; idx < 8; idx++) {
        tt.push(((f >> idx) & 1) as Bit);
      }
      for (let a2 = 0 as Bit; a2 <= 1; a2 = (a2 + 1) as Bit) {
        for (let a1 = 0 as Bit; a1 <= 1; a1 = (a1 + 1) as Bit) {
          for (let a0 = 0 as Bit; a0 <= 1; a0 = (a0 + 1) as Bit) {
            const res = evaluateU3JunctionLevel(tt, a0, a1, a2);
            expect(res.junctions.length).toBe(36);
            const expected = tt[a0 + 2 * a1 + 4 * a2];
            expect(res.output).toBe(expected);

            // Check every one of the 36 junctions satisfies Theorem A10
            for (const j of res.junctions) {
              const pExact = (j.inA + j.inB) / 3;
              expect(j.pressure).toBeCloseTo(pExact, 12);
              expect(j.out).toBe(pExact < j.theta ? 1 : 0);
            }
          }
        }
      }
    }
  });
});
