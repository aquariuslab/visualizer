/**
 * Exact Theorem A9 Ring Coupling on Z/12Z (float64).
 *
 * Nearest-neighbor restoring circulant lattice:
 *   (K q)_j = k_0 q_j + kappa (2 q_j - q_{j-1} - q_{j+1})
 *
 * Seven real eigenvalue levels:
 *   Lambda_k = k_0 + 2 kappa (1 - cos(pi k / 6)) = k_0 + 4 kappa sin^2(pi k / 12)
 *
 * Second-order undamped travelling wave mode k = 1:
 *   q_j(t) = A cos(Omega_1 t - 2 pi j / 12),   Omega_1 = sqrt(Lambda_1 / M)
 *
 * Exact 30-second loop closure:
 *   Omega_1 * T_LOOP = 2 pi * M_RING_REVS  (3 full travelling revolutions per 30 s loop)
 *
 * Signed nearest-neighbor exchange flux along channel (j -> j+1 mod 12):
 *   J_j(t) = kappa * (q_j(t) - q_{(j+1) mod 12}(t))
 */

import { N_VESSELS, T_LOOP, TAU, posMod, vesselAngle } from './aquarius';

export const RING_MODE_K = 1;
export const RING_REVS_PER_LOOP = 3; // Omega_1 * 30s = 6 pi (exact 30s closure)
export const RING_OMEGA_1 = (TAU * RING_REVS_PER_LOOP) / T_LOOP; // pi / 5 rad/s
export const RING_MASS_M = 1.0;
export const RING_LAMBDA_1 = RING_MASS_M * RING_OMEGA_1 * RING_OMEGA_1; // pi^2 / 25
export const RING_KAPPA = 0.85;
// Exact k_0 such that Lambda_1 = k_0 + 2*kappa*(1 - cos(pi/6)) = M * Omega_1^2
export const RING_K0 = RING_LAMBDA_1 - 2.0 * RING_KAPPA * (1.0 - Math.cos(Math.PI / 6.0));
export const RING_MODE_AMP = 1.0;

/** Breathing scale amplitude applied to vessel geometry & flow on GPU. */
export const VESSEL_BREATH_SCALE = 0.036;
/** Luminous modulation amplitude with q_j(t). */
export const VESSEL_BREATH_LUMA = 0.16;

/** Exact spatial eigenvalue Lambda_k of Theorem A9(b) for mode k in 0..11. */
export function ringEigenvalueA9(k: number, k0 = RING_K0, kappa = RING_KAPPA): number {
  return k0 + 2.0 * kappa * (1.0 - Math.cos((Math.PI * k) / 6.0));
}

/** Exact undamped modal eigenfrequency Omega_k = sqrt(Lambda_k / M) of Theorem A9(c). */
export function ringEigenfrequencyA9(
  k: number,
  k0 = RING_K0,
  kappa = RING_KAPPA,
  M = RING_MASS_M
): number {
  return Math.sqrt(ringEigenvalueA9(k, k0, kappa) / M);
}

/**
 * Exact cyclic ring index j in 0..11 ordered monotonically along the geometric circle
 * (j = (vesselIndex - 10) mod 12 so vessel angle phi_j = 2 pi j / 12).
 */
export function ringOrdinal(vesselIndex: number): number {
  return posMod(vesselIndex - 10, N_VESSELS);
}

/** Exact travelling mode coordinate q_j(t) = A cos(Omega_1 t - 2 pi j / 12). */
export function evalRingModeQ(j: number, tSec: number, amp = RING_MODE_AMP): number {
  const phase = RING_OMEGA_1 * tSec - (TAU * j) / N_VESSELS;
  return amp * Math.cos(phase);
}

/** First time derivative qDot_j(t) = -A Omega_1 sin(Omega_1 t - 2 pi j / 12). */
export function evalRingModeQDot(j: number, tSec: number, amp = RING_MODE_AMP): number {
  const phase = RING_OMEGA_1 * tSec - (TAU * j) / N_VESSELS;
  return -amp * RING_OMEGA_1 * Math.sin(phase);
}

/** Second time derivative qDDot_j(t) = -Omega_1^2 q_j(t). */
export function evalRingModeQDDot(j: number, tSec: number, amp = RING_MODE_AMP): number {
  return -(RING_OMEGA_1 * RING_OMEGA_1) * evalRingModeQ(j, tSec, amp);
}

/**
 * Exact signed nearest-neighbor exchange flux along the equatorial channel from vessel j to j+1:
 *   J_j(t) = kappa * (q_j(t) - q_{(j+1) mod 12}(t))
 */
export function evalChannelFlux(
  j: number,
  tSec: number,
  kappa = RING_KAPPA,
  amp = RING_MODE_AMP
): number {
  const qj = evalRingModeQ(j, tSec, amp);
  const qNext = evalRingModeQ((j + 1) % N_VESSELS, tSec, amp);
  return kappa * (qj - qNext);
}

/** Maximum magnitude of J_j(t) = 2 * kappa * A * sin(pi / 12). */
export const MAX_CHANNEL_FLUX = 2.0 * RING_KAPPA * RING_MODE_AMP * Math.sin(Math.PI / N_VESSELS);

/** Apply restoring circulant operator (K q)_j = k_0 q_j + kappa (2 q_j - q_{j-1} - q_{j+1}). */
export function applyCirculantK(
  q: readonly number[],
  k0 = RING_K0,
  kappa = RING_KAPPA
): number[] {
  const n = q.length;
  const out = new Array<number>(n);
  for (let j = 0; j < n; j++) {
    const qPrev = q[(j - 1 + n) % n];
    const qNext = q[(j + 1) % n];
    out[j] = k0 * q[j] + kappa * (2.0 * q[j] - qPrev - qNext);
  }
  return out;
}

/** Exact conserved modal energy E = 1/2 sum_j [ M qDot_j^2 + k_0 q_j^2 + kappa (q_j - q_{j+1})^2 ]. */
export function evalRingEnergy(tSec: number, amp = RING_MODE_AMP): number {
  let e = 0.0;
  for (let j = 0; j < N_VESSELS; j++) {
    const qj = evalRingModeQ(j, tSec, amp);
    const qNext = evalRingModeQ((j + 1) % N_VESSELS, tSec, amp);
    const qDot = evalRingModeQDot(j, tSec, amp);
    e +=
      0.5 *
      (RING_MASS_M * qDot * qDot +
        RING_K0 * qj * qj +
        RING_KAPPA * (qj - qNext) * (qj - qNext));
  }
  return e;
}

/** Check geometric angle consistency between cyclic ordinal j and vesselAngle. */
export function ringOrdinalAngle(j: number): number {
  return vesselAngle((j + 10) % N_VESSELS);
}
