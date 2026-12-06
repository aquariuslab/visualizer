import { describe, expect, it } from 'vitest';
import {
  MAX_CHANNEL_FLUX,
  RING_K0,
  RING_KAPPA,
  RING_LAMBDA_1,
  RING_MASS_M,
  RING_OMEGA_1,
  applyCirculantK,
  evalChannelFlux,
  evalRingEnergy,
  evalRingModeQ,
  evalRingModeQDDot,
  evalRingModeQDot,
  ringEigenfrequencyA9,
  ringEigenvalueA9,
} from '../src/math/ringCoupling';
import { N_VESSELS, T_LOOP, TAU } from '../src/math/aquarius';

describe('Theorem A9 — Twelve-Vessel Ring Coupling Parity (float64 & float32)', () => {
  it('produces strictly 7 positive real eigenvalue levels on Z/12Z', () => {
    const levels = new Set<number>();
    for (let k = 0; k < N_VESSELS; k++) {
      const lam = ringEigenvalueA9(k);
      expect(lam).toBeGreaterThanOrEqual(RING_K0 - 1e-15);
      expect(lam).toBeGreaterThan(0);
      // Mirror symmetry Lambda_k = Lambda_{12-k}
      const lamSym = ringEigenvalueA9((N_VESSELS - k) % N_VESSELS);
      expect(Math.abs(lam - lamSym)).toBeLessThan(1e-14);
      levels.add(Number(lam.toFixed(10)));
    }
    expect(levels.size).toBe(7);
    expect(Math.abs(ringEigenvalueA9(1) - RING_LAMBDA_1)).toBeLessThan(1e-14);
    expect(Math.abs(ringEigenfrequencyA9(1) - RING_OMEGA_1)).toBeLessThan(1e-14);
  });

  it('closes Omega_1 * T_LOOP to an exact integer multiple of 2*pi on the 30s loop', () => {
    const cycles = (RING_OMEGA_1 * T_LOOP) / TAU;
    expect(Math.abs(cycles - Math.round(cycles))).toBeLessThan(1e-14);

    for (let j = 0; j < N_VESSELS; j++) {
      expect(Math.abs(evalRingModeQ(j, T_LOOP) - evalRingModeQ(j, 0))).toBeLessThan(1e-13);
      expect(Math.abs(evalRingModeQDot(j, T_LOOP) - evalRingModeQDot(j, 0))).toBeLessThan(1e-13);
      expect(Math.abs(evalChannelFlux(j, T_LOOP) - evalChannelFlux(j, 0))).toBeLessThan(1e-13);
    }
  });

  it('satisfies M qDDot + K q = 0, discrete flux divergence, zero net flux, and conserved energy', () => {
    const probeTimes = [0.0, 2.73, 7.5, 13.11, 17.5, 24.8, 30.0];
    const e0 = evalRingEnergy(0.0);
    const exactEnergy = 6.0 * RING_MASS_M * RING_OMEGA_1 * RING_OMEGA_1;
    expect(Math.abs(e0 - exactEnergy)).toBeLessThan(1e-13);

    for (const t of probeTimes) {
      const q = Array.from({ length: N_VESSELS }, (_, j) => evalRingModeQ(j, t));
      const Kq = applyCirculantK(q);
      let fluxSum = 0;

      for (let j = 0; j < N_VESSELS; j++) {
        // Exact equation of motion: M qDDot_j + (K q)_j = 0
        const residual = RING_MASS_M * evalRingModeQDDot(j, t) + Kq[j];
        expect(Math.abs(residual)).toBeLessThan(1e-13);

        // Discrete channel divergence: (K q)_j - k_0 q_j = J_j - J_{j-1}
        const jOut = evalChannelFlux(j, t);
        const jIn = evalChannelFlux((j - 1 + N_VESSELS) % N_VESSELS, t);
        expect(Math.abs(jOut - jIn - (Kq[j] - RING_K0 * q[j]))).toBeLessThan(1e-13);
        expect(Math.abs(jOut)).toBeLessThanOrEqual(MAX_CHANNEL_FLUX + 1e-14);
        fluxSum += jOut;
      }

      // Closed ring conservation: sum_j J_j(t) = 0
      expect(Math.abs(fluxSum)).toBeLessThan(1e-13);
      // Conserved modal energy E(t) = E(0)
      expect(Math.abs(evalRingEnergy(t) - e0)).toBeLessThan(1e-13);
    }
  });

  it('matches float32 GPU formula within 5e-6 across all 12 vessels and channels', () => {
    const f = Math.fround;
    let maxErr = 0;
    for (let step = 0; step < 30; step++) {
      const t = step * 1.013;
      for (let j = 0; j < N_VESSELS; j++) {
        const ph = f(f(f(RING_OMEGA_1) * f(t)) - f((f(TAU) * j) / N_VESSELS));
        const q32 = f(Math.cos(ph));
        const phN = f(f(f(RING_OMEGA_1) * f(t)) - f((f(TAU) * ((j + 1) % N_VESSELS)) / N_VESSELS));
        const qN32 = f(Math.cos(phN));
        const flux32 = f(f(RING_KAPPA) * f(q32 - qN32));

        maxErr = Math.max(
          maxErr,
          Math.abs(q32 - evalRingModeQ(j, t)),
          Math.abs(flux32 - evalChannelFlux(j, t))
        );
      }
    }
    expect(maxErr).toBeLessThan(5e-6);
  });
});
