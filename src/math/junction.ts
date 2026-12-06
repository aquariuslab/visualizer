/**
 * Exact Three-Water Junction & Carry-Trit Logic (Theorem A10 & Proposition 5.1 of `aquarius/paper.tex`).
 *
 * Three equal linear conductances G join two binary pressure inputs (P_0 + a dP, P_0 + b dP)
 * and one reference reservoir (P_0) at node pressure:
 *   P_j - P_0 = ((a + b) / 3) dP in {0, dP/3, 2 dP/3}   (exact bijection with carry trit t = a + b)
 *
 * Threshold detector with diamagnetic Kelvin bias Delta P_B (Theorem A6):
 *   theta = P_c - Delta P_B
 *   y = [ P_j - P_0 < theta ]
 *   - NOR  window: 0 < theta <= dP/3       (max bilateral margin dP/6 at theta = dP/6)
 *   - NAND window: dP/3 < theta <= 2 dP/3  (max bilateral margin dP/6 at theta = dP/2)
 */

export type Bit = 0 | 1;
export type Trit = 0 | 1 | 2;

export const DELTA_P = 1.0;
export const THETA_NOR_OPTIMAL = DELTA_P / 6.0;
export const THETA_NAND_OPTIMAL = DELTA_P / 2.0;

/** Theorem A10(a): exact unloaded junction pressure excess P_j - P_0 = ((a + b) / 3) dP. */
export function junctionPressureA10(a: Bit, b: Bit, deltaP = DELTA_P): number {
  return ((a + b) / 3.0) * deltaP;
}

/** Carry trit t(a, b) = a + b in {0, 1, 2}. */
export function carryTritA10(a: Bit, b: Bit): Trit {
  return (a + b) as Trit;
}

/**
 * Theorem A10(b)-(c): strict threshold readout D_{<P_c}(P_j) = [(P_j - P_0) < theta]
 * where theta = P_c - Delta P_B.
 */
export function junctionReadoutA10(a: Bit, b: Bit, theta: number, deltaP = DELTA_P): Bit {
  const pj = junctionPressureA10(a, b, deltaP);
  return pj < theta ? 1 : 0;
}

/** Classify which exact Theorem A10 gate window `theta` lies in. */
export function classifyBiasWindowA10(
  theta: number,
  deltaP = DELTA_P
): 'const0' | 'nor' | 'nand' | 'const1' {
  if (theta <= 0) return 'const0';
  if (theta <= deltaP / 3.0) return 'nor';
  if (theta <= (2.0 * deltaP) / 3.0) return 'nand';
  return 'const1';
}

/** Exact NAND gate realized at theta in (dP/3, 2 dP/3]. */
export function nandGate(a: Bit, b: Bit, theta = THETA_NAND_OPTIMAL): Bit {
  return junctionReadoutA10(a, b, theta);
}

/** Exact NOR gate realized at theta in (0, dP/3]. */
export function norGate(a: Bit, b: Bit, theta = THETA_NOR_OPTIMAL): Bit {
  return junctionReadoutA10(a, b, theta);
}

/** Theorem A10(d): 4-NAND XOR composition and exact carry recovery (t - y) / 2 = a * b. */
export function fourNandXorAndCarryA10(
  a: Bit,
  b: Bit,
  theta = THETA_NAND_OPTIMAL
): { c: Bit; d: Bit; e: Bit; xor: Bit; carry: Bit; trit: Trit } {
  const c = nandGate(a, b, theta);
  const d = nandGate(a, c, theta);
  const e = nandGate(b, c, theta);
  const xor = nandGate(d, e, theta);
  const trit = carryTritA10(a, b);
  const carry = ((trit - xor) / 2) as Bit;
  return { c, d, e, xor, carry, trit };
}
