/**
 * Exact Universal Programmable Fluidic Network U_n (Theorem A13 of `aquarius/paper.tex`).
 *
 * Fixed wiring for arbitrary n >= 1:
 *   - 2^n program junctions p_v (inputs held at (0, 1) -> settles at dP/3; reads 1 in NAND window, 0 in NOR window)
 *   - 2^n - 1 four-junction multiplexers:
 *       MUX(s, x0, x1) = NAND(NAND(x0, NAND(s, s)), NAND(x1, s))
 *   - Total junctions: 2^n + 4*(2^n - 1) = 5 * 2^n - 4  (16 junctions for U_2).
 *
 * For every Boolean function f: {0,1}^n -> {0,1}, setting bias(p_v) to NAND when f(v)=1 and NOR when f(v)=0
 * yields U_n(beta(f), a) = f(a) for all a in {0,1}^n without altering a single pipe.
 */

import {
  type Bit,
  DELTA_P,
  THETA_NAND_OPTIMAL,
  THETA_NOR_OPTIMAL,
  junctionReadoutA10,
  nandGate,
} from './junction';

/** Theorem A13(a): program junction with fixed inputs (0, 1) reading its field bias theta. */
export function evalProgramJunctionA13(theta: number, deltaP = DELTA_P): Bit {
  return junctionReadoutA10(0, 1, theta, deltaP);
}

export interface MuxTrace {
  s: Bit;
  x0: Bit;
  x1: Bit;
  notS: Bit; // NAND(s, s)
  g0: Bit; // NAND(x0, notS)
  g1: Bit; // NAND(x1, s)
  out: Bit; // NAND(g0, g1)
}

/** Theorem A13(b): exact four-junction NAND multiplexer. */
export function evalMuxA13(
  s: Bit,
  x0: Bit,
  x1: Bit,
  muxTheta = THETA_NAND_OPTIMAL
): MuxTrace {
  const notS = nandGate(s, s, muxTheta);
  const g0 = nandGate(x0, notS, muxTheta);
  const g1 = nandGate(x1, s, muxTheta);
  const out = nandGate(g0, g1, muxTheta);
  return { s, x0, x1, notS, g0, g1, out };
}

/** Exact junction count of U_n: 5 * 2^n - 4. */
export function networkJunctionCountA13(n: number): number {
  return 5 * (1 << n) - 4;
}

/** Convert a truth table of length 2^n into bias assignments beta(f) (NOR for 0, NAND for 1). */
export function prepareProgramBiasesA13(
  truthTable: readonly Bit[],
  thetaNor = THETA_NOR_OPTIMAL,
  thetaNand = THETA_NAND_OPTIMAL
): number[] {
  return truthTable.map((bit) => (bit === 1 ? thetaNand : thetaNor));
}

/**
 * Evaluate universal fixed-wiring network U_n(biases, inputs) recursively via Theorem A13(b).
 * Indexing convention: input bit `a[0]` is LSB (v_1), `a[n-1]` is MSB (v_n),
 * so index v = sum_{k=0}^{n-1} a[k] * 2^k.
 */
export function evalUniversalNetworkA13(
  n: number,
  programBiases: readonly number[],
  inputs: readonly Bit[],
  muxTheta = THETA_NAND_OPTIMAL
): Bit {
  if (n < 1 || programBiases.length !== 1 << n || inputs.length !== n) {
    throw new Error(`Invalid U_${n} dimensions`);
  }
  // Evaluate leaf program junctions first
  let layer: Bit[] = programBiases.map((th) => evalProgramJunctionA13(th));
  // Binary multiplexer tree: level k selects on inputs[k]
  for (let level = 0; level < n; level++) {
    const s = inputs[level];
    const next: Bit[] = [];
    for (let i = 0; i < layer.length; i += 2) {
      next.push(evalMuxA13(s, layer[i], layer[i + 1], muxTheta).out);
    }
    layer = next;
  }
  return layer[0];
}

export interface U2FullState {
  programBits: [Bit, Bit, Bit, Bit]; // p_00, p_01, p_10, p_11
  programBiases: [number, number, number, number];
  a0: Bit;
  a1: Bit;
  muxLeft: MuxTrace; // selects with a0 between p_00 and p_10 (v = a0 + 2*a1 -> a1=0 branch: v=0,1)
  muxRight: MuxTrace; // selects with a0 between p_01 and p_11 (a1=1 branch: v=2,3)
  muxRoot: MuxTrace; // selects with a1 between muxLeft.out and muxRight.out
  output: Bit;
}

/** Detailed 16-junction trace of U_2 for live 3D visual propagation and parity verification. */
export function traceU2A13(
  truthTable: readonly [Bit, Bit, Bit, Bit],
  a0: Bit,
  a1: Bit,
  muxTheta = THETA_NAND_OPTIMAL
): U2FullState {
  const biases = prepareProgramBiasesA13(truthTable) as [number, number, number, number];
  const p = biases.map((th) => evalProgramJunctionA13(th)) as [Bit, Bit, Bit, Bit];
  const muxLeft = evalMuxA13(a0, p[0], p[1], muxTheta);
  const muxRight = evalMuxA13(a0, p[2], p[3], muxTheta);
  const muxRoot = evalMuxA13(a1, muxLeft.out, muxRight.out, muxTheta);
  return {
    programBits: p,
    programBiases: biases,
    a0,
    a1,
    muxLeft,
    muxRight,
    muxRoot,
    output: muxRoot.out,
  };
}

/** Canonical 2-input Boolean programs cycled during live U_2 playback. */
export const U2_CANONICAL_PROGRAMS: readonly [Bit, Bit, Bit, Bit][] = [
  [0, 1, 1, 0], // XOR
  [0, 0, 0, 1], // AND
  [0, 1, 1, 1], // OR
  [1, 1, 1, 0], // NAND
  [1, 0, 0, 1], // XNOR
  [1, 1, 0, 1], // IMPLIES
];
