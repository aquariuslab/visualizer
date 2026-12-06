import { describe, expect, it } from 'vitest';
import {
  carnotBoundA7,
  centrifugalCurlA8,
  gradStreamfunction,
  gradWallEnvelope,
  kelvinEffectivePressureA6,
  lorentzTorsionA8,
  steadySwirlCurrentProfileA8,
  thermomagneticCurlA7,
} from '../src/math/fieldHeat';
import {
  DELTA_P,
  THETA_NAND_OPTIMAL,
  THETA_NOR_OPTIMAL,
  type Bit,
  carryTritA10,
  classifyBiasWindowA10,
  fourNandXorAndCarryA10,
  junctionPressureA10,
  junctionReadoutA10,
} from '../src/math/junction';
import {
  evalMuxA13,
  evalProgramJunctionA13,
  evalUniversalNetworkA13,
  networkJunctionCountA13,
  prepareProgramBiasesA13,
  traceU2A13,
} from '../src/math/program';

describe('Theorems A6–A8 — Field, Heat & Lorentz Torsion', () => {
  it('verifies Kelvin pressure shift (A6), thermomagnetic curl alignment & Carnot bound (A7)', () => {
    const p1 = kelvinEffectivePressureA6(101325, 2.0);
    const p0 = kelvinEffectivePressureA6(101325, 0.0);
    // Diamagnetic chi_m < 0 raises effective pressure where |B|^2 is stronger
    expect(p1).toBeGreaterThan(p0);

    // Axisymmetric curl aligns strictly with (-y, x, 0) and vanishes when collinear
    const curl = thermomagneticCurlA7(0.7, -0.4, 1.2, 0.3, 0.2, 0.9);
    expect(curl[2]).toBe(0);
    // Orthogonal to radial vector (x, y, 0)
    expect(Math.abs(curl[0] * 0.7 + curl[1] * -0.4)).toBeLessThan(1e-12);
    const zeroCurl = thermomagneticCurlA7(0.7, -0.4, 2.0, 1.0, 4.0, 2.0);
    expect(Math.hypot(zeroCurl[0], zeroCurl[1], zeroCurl[2])).toBeLessThan(1e-12);

    expect(Math.abs(carnotBoundA7(300, 360) - 1 / 6)).toBeLessThan(1e-15);
  });

  it('verifies Lorentz torsion orthogonality to Psi & wall, mirror-oddness, and centrifugal curl (A8)', () => {
    const pts: [number, number, number][] = [
      [0.6, 0.5, 0.35],
      [-0.8, 0.4, -0.42],
      [0.2, -1.1, 0.18],
    ];
    for (const [x, y, z] of pts) {
      const fL = lorentzTorsionA8(x, y, z);
      const fLMirror = lorentzTorsionA8(x, y, -z);
      // Mirror-odd in z (pure torsion)
      expect(Math.abs(fL[0] + fLMirror[0])).toBeLessThan(1e-12);
      expect(Math.abs(fL[1] + fLMirror[1])).toBeLessThan(1e-12);
      expect(fL[2]).toBe(0);
      expect(steadySwirlCurrentProfileA8(0)).toBe(0);

      // Orthogonality: grad(Psi) . f_L = 0 and grad(B_wall) . f_L = 0
      const gPsi = gradStreamfunction(x, y, z);
      const gWall = gradWallEnvelope(x, y, z);
      expect(Math.abs(gPsi[0] * fL[0] + gPsi[1] * fL[1] + gPsi[2] * fL[2])).toBeLessThan(1e-10);
      expect(Math.abs(gWall[0] * fL[0] + gWall[1] * fL[1] + gWall[2] * fL[2])).toBeLessThan(1e-10);

      // Rigid swirl (d_z S = 0) gives zero centrifugal curl
      const c0 = centrifugalCurlA8(x, y, 0);
      expect(Math.hypot(c0[0], c0[1], c0[2])).toBe(0);
    }
  });
});

describe('Theorem A10 — Three-Water Junction & Carry Trit', () => {
  it('maps (a,b) to exact carry-trit pressures {0, dP/3, 2 dP/3} and sharp NOR/NAND windows', () => {
    const pairs: [Bit, Bit][] = [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
    ];
    for (const [a, b] of pairs) {
      const t = carryTritA10(a, b);
      expect(Math.abs(junctionPressureA10(a, b) - (t / 3) * DELTA_P)).toBeLessThan(1e-15);

      // Optimal & closed upper endpoint of NOR window: theta = dP/6 and theta = dP/3
      const expectedNor: Bit = a === 0 && b === 0 ? 1 : 0;
      expect(junctionReadoutA10(a, b, THETA_NOR_OPTIMAL)).toBe(expectedNor);
      expect(junctionReadoutA10(a, b, DELTA_P / 3)).toBe(expectedNor);

      // Optimal & closed upper endpoint of NAND window: theta = dP/2 and theta = 2 dP/3
      const expectedNand: Bit = a === 1 && b === 1 ? 0 : 1;
      expect(junctionReadoutA10(a, b, THETA_NAND_OPTIMAL)).toBe(expectedNand);
      expect(junctionReadoutA10(a, b, (2 * DELTA_P) / 3)).toBe(expectedNand);

      // Theorem A10(d): 4-NAND XOR & exact carry recovery
      const res = fourNandXorAndCarryA10(a, b);
      expect(res.xor).toBe((a ^ b) as Bit);
      expect(res.carry).toBe((a & b) as Bit);
    }

    expect(classifyBiasWindowA10(THETA_NOR_OPTIMAL)).toBe('nor');
    expect(classifyBiasWindowA10(DELTA_P / 3)).toBe('nor');
    expect(classifyBiasWindowA10(THETA_NAND_OPTIMAL)).toBe('nand');
    expect(classifyBiasWindowA10((2 * DELTA_P) / 3)).toBe('nand');
  });
});

describe('Theorem A13 — Universal Programmable Network U_n', () => {
  it('verifies program junction, 4-junction MUX on all 8 inputs, and junction count 5*2^n - 4', () => {
    expect(evalProgramJunctionA13(THETA_NOR_OPTIMAL)).toBe(0);
    expect(evalProgramJunctionA13(DELTA_P / 3)).toBe(0);
    expect(evalProgramJunctionA13(THETA_NAND_OPTIMAL)).toBe(1);
    expect(evalProgramJunctionA13((2 * DELTA_P) / 3)).toBe(1);

    for (const s of [0, 1] as Bit[]) {
      for (const x0 of [0, 1] as Bit[]) {
        for (const x1 of [0, 1] as Bit[]) {
          const m = evalMuxA13(s, x0, x1);
          expect(m.out).toBe(s === 0 ? x0 : x1);
        }
      }
    }

    expect(networkJunctionCountA13(1)).toBe(6);
    expect(networkJunctionCountA13(2)).toBe(16);
    expect(networkJunctionCountA13(3)).toBe(36);
  });

  it('exhaustively factors all 16 functions on U_2 and all 256 functions on U_3', () => {
    // All 16 Boolean functions of 2 variables (including traceU2A13 parity)
    for (let mask = 0; mask < 16; mask++) {
      const tt: [Bit, Bit, Bit, Bit] = [
        ((mask >> 0) & 1) as Bit,
        ((mask >> 1) & 1) as Bit,
        ((mask >> 2) & 1) as Bit,
        ((mask >> 3) & 1) as Bit,
      ];
      const biases = prepareProgramBiasesA13(tt);
      for (let v = 0; v < 4; v++) {
        const a0 = (v & 1) as Bit;
        const a1 = ((v >> 1) & 1) as Bit;
        expect(evalUniversalNetworkA13(2, biases, [a0, a1])).toBe(tt[v]);
        expect(traceU2A13(tt, a0, a1).output).toBe(tt[v]);
      }
    }

    // All 256 Boolean functions of 3 variables
    for (let mask = 0; mask < 256; mask++) {
      const tt: Bit[] = Array.from({ length: 8 }, (_, i) => ((mask >> i) & 1) as Bit);
      const biases = prepareProgramBiasesA13(tt);
      for (let v = 0; v < 8; v++) {
        const inputs: Bit[] = [(v & 1) as Bit, ((v >> 1) & 1) as Bit, ((v >> 2) & 1) as Bit];
        expect(evalUniversalNetworkA13(3, biases, inputs)).toBe(tt[v]);
      }
    }
  });
});
