import type { Bit } from './junction';
import {
  DELTA_P,
  THETA_NAND_OPTIMAL,
  THETA_NOR_OPTIMAL,
  junctionPressureA10,
  junctionReadoutA10,
} from './junction';

/**
 * Exact Junction-Level Aquarius Computational Engine (Theorems A10 & A13):
 *
 * Every single logic element AND every single state-holding latch element is an exact
 * Theorem A10 three-water `triodos` junction:
 *   P_j - P_0 = ((a + b) / 3) * dP  in { 0, dP/3, 2 dP/3 }
 *   y         = [ P_j - P_0 < theta ]
 *
 * Zero behavioral shortcuts (`+`, `^`, `&`, `|`) are ever used inside the machine!
 * Both the 200-junction 8-bit Fibonacci processor and the 36-junction U_3 universal
 * field-programmable network compile to the exact same flat GPU-ready netlist format,
 * enabling identical execution on CPU (float64) and WebGPU compute shaders (float32).
 */

export type JunctionKind =
  | 'adder_xor'
  | 'adder_carry'
  | 'latch_gate'
  | 'latch_sr'
  | 'program_bias'
  | 'mux_nand';

export interface JunctionDef {
  id: number;
  name: string;
  /** Signal index into `signals[]` (0..N-1 are junction outputs; >= N are external ports/constants). */
  inA: number;
  inB: number;
  /** Kelvin threshold theta (dP/2 = NAND window, dP/6 = NOR window). */
  theta: number;
  kind: JunctionKind;
  /** Logical bit lane (0..7) or layer index for clean spatial layout. */
  lane: number;
  /** Sub-role tag for layout & inspection. */
  group: 'regA_m' | 'regA_s' | 'regB_m' | 'regB_s' | 'adder' | 'u3_prog' | 'u3_mux';
}

export interface NetlistState {
  /** Settled binary detector outputs `y_j in {0, 1}` for all junctions + external signals. */
  outputs: Uint8Array;
  /** Exact Theorem A10 settled node pressures `P_j - P_0 in {0, 1/3, 2/3}` for all junctions. */
  pressures: Float64Array;
}

export interface FibonacciMachineSpec {
  readonly junctionCount: number; // 200
  readonly externalBase: number;  // 200
  readonly idxConst0: number;     // 200
  readonly idxConst1: number;     // 201
  readonly idxPhi1: number;       // 202
  readonly idxPhi2: number;       // 203
  readonly totalSignals: number;  // 204
  readonly junctions: readonly JunctionDef[];
  /** Indices of Register A slave Q outputs (bit 0 LSB .. bit 7 MSB). */
  readonly regAQ: readonly number[];
  readonly regAQBar: readonly number[];
  readonly regAMasterQ: readonly number[];
  readonly regAMasterQBar: readonly number[];
  /** Indices of Register B slave Q outputs (bit 0 LSB .. bit 7 MSB). */
  readonly regBQ: readonly number[];
  readonly regBQBar: readonly number[];
  readonly regBMasterQ: readonly number[];
  readonly regBMasterQBar: readonly number[];
  /** Indices of 8-bit ripple-carry adder Sum outputs (bit 0..7) and final carry-out c_8. */
  readonly adderSum: readonly number[];
  readonly adderCarryOut: readonly number[];
}

/**
 * Build the exact 200-junction Aquarius 8-bit Fibonacci Processor netlist:
 * - Register A (8 bits): 8 x 8 = 64 NAND junctions (two-phase master-slave DFFs built strictly
 *   from 2-junction cross-coupled NAND SR latches + 2 clock-steering NANDs per latch).
 *   Input D_A[i] wired directly to Register B output Q_B[i].
 * - Register B (8 bits): 8 x 8 = 64 NAND junctions (identical master-slave NAND latch topology).
 *   Input D_B[i] wired directly to Ripple-Carry Adder output Sum[i].
 * - 8-bit Ripple-Carry Adder: 8 x 9 = 72 NAND junctions (exact Theorem A10(d) 4-NAND XOR
 *   for half-adder 1, 4-NAND XOR for half-adder 2, and 1-NAND carry recovery).
 *
 * Total: 64 + 64 + 72 = 200 pure Aquarius Theorem A10 NAND junctions!
 */
export function buildFibonacciMachineSpec(): FibonacciMachineSpec {
  const N_BITS = 8;
  const JUNCTION_COUNT = 200; // 64 (Reg A) + 64 (Reg B) + 72 (Adder)
  const EXT_BASE = JUNCTION_COUNT;
  const IDX_CONST0 = EXT_BASE + 0;
  const IDX_CONST1 = EXT_BASE + 1;
  const IDX_PHI1 = EXT_BASE + 2;
  const IDX_PHI2 = EXT_BASE + 3;

  const junctions: JunctionDef[] = [];
  const regAQ: number[] = [];
  const regAQBar: number[] = [];
  const regAMasterQ: number[] = [];
  const regAMasterQBar: number[] = [];
  const regBQ: number[] = [];
  const regBQBar: number[] = [];
  const regBMasterQ: number[] = [];
  const regBMasterQBar: number[] = [];
  const adderSum: number[] = [];
  const adderCarryOut: number[] = [];

  // Deterministic index allocation so forward wiring between Reg A, Reg B & Adder is exact:
  //   0..63   : Register A (bit i occupies base = i * 8 .. i * 8 + 7)
  //             +0: Sm, +1: Rm, +2: Qm, +3: QmBar, +4: Ss, +5: Rs, +6: Q, +7: QBar
  //   64..127 : Register B (bit i occupies base = 64 + i * 8 .. 64 + i * 8 + 7)
  //             +0: Sm, +1: Rm, +2: Qm, +3: QmBar, +4: Ss, +5: Rs, +6: Q, +7: QBar
  //   128..199: 8-bit Ripple-Carry Adder (bit i occupies base = 128 + i * 9 .. 128 + i * 9 + 8)
  //             +0: g1=NAND(a,b), +1: g2=NAND(a,g1), +2: g3=NAND(b,g1), +3: s1=NAND(g2,g3),
  //             +4: g5=NAND(s1,cin), +5: g6=NAND(s1,g5), +6: g7=NAND(cin,g5),
  //             +7: sum=NAND(g6,g7), +8: cout=NAND(g1,g5)
  const regAIdx = (bit: number, off: number) => bit * 8 + off;
  const regBIdx = (bit: number, off: number) => 64 + bit * 8 + off;
  const addIdx = (bit: number, off: number) => 128 + bit * 9 + off;

  const pushJ = (
    name: string,
    inA: number,
    inB: number,
    kind: JunctionKind,
    lane: number,
    group: JunctionDef['group']
  ) => {
    const id = junctions.length;
    junctions.push({
      id,
      name,
      inA,
      inB,
      theta: THETA_NAND_OPTIMAL,
      kind,
      lane,
      group,
    });
    return id;
  };

  // 1. Register A (64 junctions): D_A[i] = Q_B[i]
  for (let i = 0; i < N_BITS; i++) {
    const dIn = regBIdx(i, 6); // Q_B[i]
    const sm = pushJ(`A${i}_Sm`, dIn, IDX_PHI1, 'latch_gate', i, 'regA_m');
    const rm = pushJ(`A${i}_Rm`, sm, IDX_PHI1, 'latch_gate', i, 'regA_m');
    const qm = pushJ(`A${i}_Qm`, sm, regAIdx(i, 3), 'latch_sr', i, 'regA_m');
    const qmb = pushJ(`A${i}_QmB`, rm, qm, 'latch_sr', i, 'regA_m');
    const ss = pushJ(`A${i}_Ss`, qm, IDX_PHI2, 'latch_gate', i, 'regA_s');
    const rs = pushJ(`A${i}_Rs`, ss, IDX_PHI2, 'latch_gate', i, 'regA_s');
    const q = pushJ(`A${i}_Q`, ss, regAIdx(i, 7), 'latch_sr', i, 'regA_s');
    const qb = pushJ(`A${i}_QB`, rs, q, 'latch_sr', i, 'regA_s');
    regAMasterQ.push(qm);
    regAMasterQBar.push(qmb);
    regAQ.push(q);
    regAQBar.push(qb);
  }

  // 2. Register B (64 junctions): D_B[i] = Sum[i]
  for (let i = 0; i < N_BITS; i++) {
    const dIn = addIdx(i, 7); // Adder Sum[i]
    const sm = pushJ(`B${i}_Sm`, dIn, IDX_PHI1, 'latch_gate', i, 'regB_m');
    const rm = pushJ(`B${i}_Rm`, sm, IDX_PHI1, 'latch_gate', i, 'regB_m');
    const qm = pushJ(`B${i}_Qm`, sm, regBIdx(i, 3), 'latch_sr', i, 'regB_m');
    const qmb = pushJ(`B${i}_QmB`, rm, qm, 'latch_sr', i, 'regB_m');
    const ss = pushJ(`B${i}_Ss`, qm, IDX_PHI2, 'latch_gate', i, 'regB_s');
    const rs = pushJ(`B${i}_Rs`, ss, IDX_PHI2, 'latch_gate', i, 'regB_s');
    const q = pushJ(`B${i}_Q`, ss, regBIdx(i, 7), 'latch_sr', i, 'regB_s');
    const qb = pushJ(`B${i}_QB`, rs, q, 'latch_sr', i, 'regB_s');
    regBMasterQ.push(qm);
    regBMasterQBar.push(qmb);
    regBQ.push(q);
    regBQBar.push(qb);
  }

  // 3. 8-bit Ripple-Carry Adder (72 junctions): Theorem A10(d) 4-NAND XOR + 1-NAND Carry Recovery
  for (let i = 0; i < N_BITS; i++) {
    const aBit = regAIdx(i, 6);
    const bBit = regBIdx(i, 6);
    const cIn = i === 0 ? IDX_CONST0 : addIdx(i - 1, 8);

    const g1 = pushJ(`ADD${i}_g1`, aBit, bBit, 'adder_xor', i, 'adder');
    const g2 = pushJ(`ADD${i}_g2`, aBit, g1, 'adder_xor', i, 'adder');
    const g3 = pushJ(`ADD${i}_g3`, bBit, g1, 'adder_xor', i, 'adder');
    const s1 = pushJ(`ADD${i}_s1`, g2, g3, 'adder_xor', i, 'adder');
    const g5 = pushJ(`ADD${i}_g5`, s1, cIn, 'adder_xor', i, 'adder');
    const g6 = pushJ(`ADD${i}_g6`, s1, g5, 'adder_xor', i, 'adder');
    const g7 = pushJ(`ADD${i}_g7`, cIn, g5, 'adder_xor', i, 'adder');
    const sum = pushJ(`ADD${i}_sum`, g6, g7, 'adder_xor', i, 'adder');
    const cout = pushJ(`ADD${i}_cout`, g1, g5, 'adder_carry', i, 'adder');
    adderSum.push(sum);
    adderCarryOut.push(cout);
  }

  return {
    junctionCount: JUNCTION_COUNT,
    externalBase: EXT_BASE,
    idxConst0: IDX_CONST0,
    idxConst1: IDX_CONST1,
    idxPhi1: IDX_PHI1,
    idxPhi2: IDX_PHI2,
    totalSignals: EXT_BASE + 4,
    junctions,
    regAQ,
    regAQBar,
    regAMasterQ,
    regAMasterQBar,
    regBQ,
    regBQBar,
    regBMasterQ,
    regBMasterQBar,
    adderSum,
    adderCarryOut,
  };
}

export const FIB_MACHINE_SPEC: FibonacciMachineSpec = buildFibonacciMachineSpec();

/**
 * Create an initialized Fibonacci processor state `(A = initA, B = initB)`
 * with valid complementary SR latch pairs and fully settled adder pressures.
 */
export function createFibonacciState(
  initA = 0,
  initB = 1,
  spec: FibonacciMachineSpec = FIB_MACHINE_SPEC
): NetlistState {
  const outputs = new Uint8Array(spec.totalSignals);
  const pressures = new Float64Array(spec.junctionCount);

  outputs[spec.idxConst0] = 0;
  outputs[spec.idxConst1] = 1;
  outputs[spec.idxPhi1] = 0;
  outputs[spec.idxPhi2] = 0;

  // Initialize complementary SR latch states cleanly for both Master & Slave of Reg A & Reg B
  for (let i = 0; i < 8; i++) {
    const aBit = ((initA >> i) & 1) as Bit;
    const bBit = ((initB >> i) & 1) as Bit;

    // Reg A
    const baseA = i * 8;
    outputs[baseA + 0] = 1; // Sm (idle with Phi1=0)
    outputs[baseA + 1] = 1; // Rm
    outputs[baseA + 2] = aBit; // Qm
    outputs[baseA + 3] = (1 - aBit) as Bit; // QmBar
    outputs[baseA + 4] = 1; // Ss (idle with Phi2=0)
    outputs[baseA + 5] = 1; // Rs
    outputs[baseA + 6] = aBit; // Q
    outputs[baseA + 7] = (1 - aBit) as Bit; // QBar

    // Reg B
    const baseB = 64 + i * 8;
    outputs[baseB + 0] = 1;
    outputs[baseB + 1] = 1;
    outputs[baseB + 2] = bBit;
    outputs[baseB + 3] = (1 - bBit) as Bit;
    outputs[baseB + 4] = 1;
    outputs[baseB + 5] = 1;
    outputs[baseB + 6] = bBit;
    outputs[baseB + 7] = (1 - bBit) as Bit;
  }

  const st: NetlistState = { outputs, pressures };
  // Settle all 200 junctions at (Phi1=0, Phi2=0) so initial adder Sum = A + B is exact
  settleNetlistPhase(spec, st, 0, 0, 28);
  return st;
}

/**
 * Execute synchronous parallel Theorem A10 relaxation rounds across ALL 200 junctions
 * (exact 1:1 mirror of the WebGPU ping-pong compute shader!).
 */
export function settleNetlistPhase(
  spec: FibonacciMachineSpec,
  state: NetlistState,
  phi1: Bit,
  phi2: Bit,
  rounds = 24
): number {
  state.outputs[spec.idxConst0] = 0;
  state.outputs[spec.idxConst1] = 1;
  state.outputs[spec.idxPhi1] = phi1;
  state.outputs[spec.idxPhi2] = phi2;

  const n = spec.junctionCount;
  const nextOut = new Uint8Array(state.outputs);
  let lastChangedRound = 0;

  for (let r = 0; r < rounds; r++) {
    let changed = false;
    for (let j = 0; j < n; j++) {
      const def = spec.junctions[j];
      const a = state.outputs[def.inA] as Bit;
      const b = state.outputs[def.inB] as Bit;
      const pj = junctionPressureA10(a, b, DELTA_P);
      const y = junctionReadoutA10(a, b, def.theta, DELTA_P);
      state.pressures[j] = pj;
      nextOut[j] = y;
      if (y !== state.outputs[j]) changed = true;
    }
    state.outputs.set(nextOut);
    if (changed) lastChangedRound = r + 1;
  }
  return lastChangedRound;
}

/**
 * Execute ONE complete race-free two-phase clock tick on the 200-junction Aquarius processor:
 *   Phase 1 (Phi1=1, Phi2=0): Master latches sample (D_A = B, D_B = A+B) while Slaves hold.
 *   Dead    (Phi1=0, Phi2=0): Both latch banks hold.
 *   Phase 2 (Phi1=0, Phi2=1): Slave latches load from Masters -> (A, B) becomes (B, (A+B) mod 256).
 *   Dead    (Phi1=0, Phi2=0): Adder ripples to settle next A+B across all 72 adder junctions.
 */
export function tickFibonacciMachine(
  state: NetlistState,
  spec: FibonacciMachineSpec = FIB_MACHINE_SPEC,
  roundsPerPhase = 24
): { a: number; b: number; sum: number; carryOut: Bit } {
  settleNetlistPhase(spec, state, 1, 0, roundsPerPhase);
  settleNetlistPhase(spec, state, 0, 0, 6);
  settleNetlistPhase(spec, state, 0, 1, roundsPerPhase);
  settleNetlistPhase(spec, state, 0, 0, roundsPerPhase);
  return readFibonacciRegisters(state, spec);
}

/** Read Register A, Register B, and live Adder Sum (8-bit unsigned integers) strictly from junction outputs. */
export function readFibonacciRegisters(
  state: NetlistState,
  spec: FibonacciMachineSpec = FIB_MACHINE_SPEC
): { a: number; b: number; sum: number; carryOut: Bit } {
  let a = 0;
  let b = 0;
  let sum = 0;
  for (let i = 0; i < 8; i++) {
    if (state.outputs[spec.regAQ[i]]) a |= 1 << i;
    if (state.outputs[spec.regBQ[i]]) b |= 1 << i;
    if (state.outputs[spec.adderSum[i]]) sum |= 1 << i;
  }
  const carryOut = state.outputs[spec.adderCarryOut[7]] as Bit;
  return { a, b, sum, carryOut };
}

/** Verify EVERY SINGLE ONE of the 200 settled junctions strictly satisfies Theorem A10. */
export function verifyAllJunctionsA10(
  state: NetlistState,
  spec: FibonacciMachineSpec = FIB_MACHINE_SPEC
): { maxPressureErr: number; readoutMismatches: number; passed: boolean } {
  let maxPressureErr = 0;
  let readoutMismatches = 0;
  for (let j = 0; j < spec.junctionCount; j++) {
    const def = spec.junctions[j];
    const a = state.outputs[def.inA] as Bit;
    const b = state.outputs[def.inB] as Bit;
    const expectedP = ((a + b) / 3) * DELTA_P;
    const expectedY: Bit = expectedP < def.theta ? 1 : 0;
    const pErr = Math.abs(state.pressures[j] - expectedP);
    if (pErr > maxPressureErr) maxPressureErr = pErr;
    if (state.outputs[j] !== expectedY) readoutMismatches++;
  }
  return {
    maxPressureErr,
    readoutMismatches,
    passed: maxPressureErr < 1e-12 && readoutMismatches === 0,
  };
}

/**
 * Exact 36-junction Universal Field-Programmable Network U_3 (Theorem A13: 5*2^3 - 4 = 36 junctions):
 *   - 8 field-biased program junctions p_000..p_111 (inputs fixed at (0, 1) -> P_j = dP/3;
 *     magnetic field bias theta = dP/6 (NOR) yields 0, theta = dP/2 (NAND) yields 1!)
 *   - 7 four-junction NAND multiplexers (28 NAND junctions):
 *       Layer 1 (4 MUXes, select a0): m0(p0,p1), m1(p2,p3), m2(p4,p5), m3(p6,p7)
 *       Layer 2 (2 MUXes, select a1): m4(m0,m1), m5(m2,m3)
 *       Layer 3 (1 MUX,   select a2): m6(m4,m5) -> final output U_3(beta, a)
 *
 * Every single one of the 36 junctions computes exact Theorem A10 pressure P_j = (a+b)dP/3
 * and detector readout y = [P_j < theta].
 */
export interface U3JunctionTrace {
  id: number;
  name: string;
  inA: Bit;
  inB: Bit;
  theta: number;
  pressure: number; // exact {0, 1/3, 2/3}
  out: Bit;
  kind: 'program' | 'mux';
}

export interface U3EvaluationResult {
  truthTable: readonly Bit[]; // length 8
  inputs: [Bit, Bit, Bit];    // [a0, a1, a2]
  junctions: U3JunctionTrace[]; // length 36
  output: Bit;
}

export const U3_CANONICAL_PROGRAMS: {
  id: string;
  truthTable: [Bit, Bit, Bit, Bit, Bit, Bit, Bit, Bit];
}[] = [
  // Majority / Full-Adder Carry: 1 iff a0 + a1 + a2 >= 2
  { id: 'majority', truthTable: [0, 0, 0, 1, 0, 1, 1, 1] },
  // 3-bit Parity / Full-Adder Sum: a0 ^ a1 ^ a2
  { id: 'parity', truthTable: [0, 1, 1, 0, 1, 0, 0, 1] },
  // 2:1 Hardware Multiplexer: a2 ? a1 : a0
  { id: 'mux21', truthTable: [0, 1, 0, 1, 0, 0, 1, 1] },
  // 3-input AND
  { id: 'and3', truthTable: [0, 0, 0, 0, 0, 0, 0, 1] },
  // 3-input OR
  { id: 'or3', truthTable: [0, 1, 1, 1, 1, 1, 1, 1] },
  // Exact 1-of-3 detector
  { id: 'onehot', truthTable: [0, 1, 1, 0, 1, 0, 0, 0] },
];

export function evaluateU3JunctionLevel(
  truthTable: readonly Bit[], // length 8, index = a0 + 2*a1 + 4*a2
  a0: Bit,
  a1: Bit,
  a2: Bit
): U3EvaluationResult {
  const junctions: U3JunctionTrace[] = [];

  const evalJ = (
    name: string,
    inA: Bit,
    inB: Bit,
    theta: number,
    kind: 'program' | 'mux'
  ): Bit => {
    const pressure = junctionPressureA10(inA, inB, DELTA_P);
    const out = junctionReadoutA10(inA, inB, theta, DELTA_P);
    junctions.push({
      id: junctions.length,
      name,
      inA,
      inB,
      theta,
      pressure,
      out,
      kind,
    });
    return out;
  };

  // 8 field-biased program junctions: fixed inputs (0, 1) -> P_j = dP/3;
  // field writes theta = THETA_NAND_OPTIMAL (dP/2) for bit=1, THETA_NOR_OPTIMAL (dP/6) for bit=0!
  const p: Bit[] = [];
  for (let i = 0; i < 8; i++) {
    const theta = truthTable[i] === 1 ? THETA_NAND_OPTIMAL : THETA_NOR_OPTIMAL;
    p.push(evalJ(`P${i}`, 0, 1, theta, 'program'));
  }

  // Exact 4-junction NAND multiplexer (Theorem A13)
  const evalMux4 = (tag: string, s: Bit, x0: Bit, x1: Bit): Bit => {
    const notS = evalJ(`${tag}_not`, s, s, THETA_NAND_OPTIMAL, 'mux');
    const g0 = evalJ(`${tag}_g0`, x0, notS, THETA_NAND_OPTIMAL, 'mux');
    const g1 = evalJ(`${tag}_g1`, x1, s, THETA_NAND_OPTIMAL, 'mux');
    return evalJ(`${tag}_out`, g0, g1, THETA_NAND_OPTIMAL, 'mux');
  };

  // Layer 1: 4 MUXes driven by a0 (16 junctions)
  const m0 = evalMux4('M0', a0, p[0], p[1]);
  const m1 = evalMux4('M1', a0, p[2], p[3]);
  const m2 = evalMux4('M2', a0, p[4], p[5]);
  const m3 = evalMux4('M3', a0, p[6], p[7]);

  // Layer 2: 2 MUXes driven by a1 (8 junctions)
  const m4 = evalMux4('M4', a1, m0, m1);
  const m5 = evalMux4('M5', a1, m2, m3);

  // Layer 3: 1 root MUX driven by a2 (4 junctions)
  const output = evalMux4('M6', a2, m4, m5);

  return {
    truthTable,
    inputs: [a0, a1, a2],
    junctions,
    output,
  };
}
