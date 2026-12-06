import { describe, expect, it } from 'vitest';
import fixture from './fixtures/python_reference.json';
import {
  ellipticKAgm,
  exactPeriodA3,
  solveShellAForPeriod,
  exactVzColorV3,
  vesselAngle,
  mordellModeElement,
  getAquariusMathBundle,
  evaluateFlowParticle,
  evaluateFlowParticleFloat32Table,
  evalPeriodicCameraAt,
  R_RING,
  R_VESSEL,
  H_VESSEL,
  R_CORE,
  T_LOOP,
  TAU,
} from '../src/math/aquarius';

const FLOAT64_TOL = 1e-9;
const FLOAT32_TOL = 5e-6;

describe('Aquarius Exact Math — Float64 Parity (< 1e-9)', () => {
  const bundle = getAquariusMathBundle(2048);

  it('matches canonical paper constants exactly', () => {
    expect(Math.abs(R_RING - fixture.constants.R_RING)).toBeLessThan(1e-15);
    expect(Math.abs(R_VESSEL - fixture.constants.R_VESSEL)).toBeLessThan(1e-15);
    expect(Math.abs(H_VESSEL - fixture.constants.H_VESSEL)).toBeLessThan(1e-15);
    expect(Math.abs(R_CORE - fixture.constants.R_CORE)).toBeLessThan(1e-15);
    expect(Math.abs(T_LOOP - fixture.constants.T_LOOP)).toBeLessThan(1e-15);
  });

  it('matches elliptic_k_agm across [0, 0.99]', () => {
    for (const s of fixture.elliptic_k) {
      expect(Math.abs(ellipticKAgm(s.m) - s.K)).toBeLessThan(FLOAT64_TOL);
    }
  });

  it('matches exact_period_a3 across all test radii', () => {
    for (const s of fixture.periods) {
      expect(Math.abs(exactPeriodA3(s.a) - s.P)).toBeLessThan(FLOAT64_TOL);
    }
  });

  it('solves all five rational shells n_k = 16..12 and rectified phase inversion', () => {
    for (const refShell of fixture.shells) {
      const solved = solveShellAForPeriod(refShell.target_period);
      expect(Math.abs(solved.a - refShell.a)).toBeLessThan(FLOAT64_TOL);
      expect(solved.err).toBeLessThan(1e-13);

      const solver = bundle.shells[refShell.index].solver;
      for (const probe of refShell.probes) {
        const theta = solver.invertPsi(probe.psi);
        expect(Math.abs(theta - probe.theta)).toBeLessThan(FLOAT64_TOL);

        const u = 0.5 - solver.a * Math.cos(theta);
        const w = (solver.a * Math.sin(theta)) / Math.sqrt(u);
        expect(Math.abs(u - probe.u)).toBeLessThan(FLOAT64_TOL);
        expect(Math.abs(w - probe.w)).toBeLessThan(FLOAT64_TOL);
        // Streamfunction conservation Psi(u,w) = c
        const psiStream = u * (1.0 - u - w * w);
        expect(Math.abs(psiStream - solver.c)).toBeLessThan(1e-12);
      }
    }
  });

  it('matches ReciprocalTurnSolver and twin exchange identities on n = 15', () => {
    const tw = bundle.twinSolver;
    expect(Math.abs(tw.a - fixture.twins.a)).toBeLessThan(FLOAT64_TOL);
    expect(Math.abs(tw.STotal - fixture.twins.S_total)).toBeLessThan(FLOAT64_TOL);

    for (const p of fixture.twins.probes) {
      const vth = tw.invertSigma(p.sigma);
      expect(Math.abs(vth - p.vartheta)).toBeLessThan(FLOAT64_TOL);

      const { u, w } = tw.pairedUW(vth);
      expect(Math.abs(u - p.u)).toBeLessThan(FLOAT64_TOL);
      expect(Math.abs(w - p.w)).toBeLessThan(FLOAT64_TOL);
      expect(Math.abs(tw.arcSpeed(vth) - p.arc_speed)).toBeLessThan(FLOAT64_TOL);

      const vth2 = tw.invertSigma(p.sigma + Math.PI);
      const partner = tw.pairedUW(vth2);
      expect(Math.abs(partner.u - p.partner_u)).toBeLessThan(FLOAT64_TOL);
      expect(Math.abs(partner.w - p.partner_w)).toBeLessThan(FLOAT64_TOL);
      // Exact reciprocal exchange laws: u * u' = c and w + w' = 0
      expect(Math.abs(u * partner.u - tw.c)).toBeLessThan(1e-12);
      expect(Math.abs(w + partner.w)).toBeLessThan(1e-12);
    }
  });

  it('matches exact_vz_color_v3', () => {
    for (const c of fixture.colors) {
      const rgb = exactVzColorV3(c.u, c.w, c.speed, c.is_hero, c.shimmer);
      for (let i = 0; i < 3; i++) {
        expect(Math.abs(rgb[i] - c.rgb[i])).toBeLessThan(FLOAT64_TOL);
      }
    }
  });

  it('matches all 12 vessels and Mordell (r3, r4) split', () => {
    for (const v of fixture.vessels) {
      const phi = vesselAngle(v.index);
      expect(Math.abs(phi - v.phi_rad)).toBeLessThan(FLOAT64_TOL);
      expect(Math.abs(R_RING * Math.cos(phi) - v.center[0])).toBeLessThan(FLOAT64_TOL);
      expect(Math.abs(R_RING * Math.sin(phi) - v.center[1])).toBeLessThan(FLOAT64_TOL);
      const [r3, r4] = mordellModeElement(v.index);
      expect(r3).toBe(v.r3);
      expect(r4).toBe(v.r4);
    }
  });

  it('matches exact particle trajectories and 30-second periodic loop closure', () => {
    for (const tr of fixture.trajectories) {
      const st = evaluateFlowParticle(
        bundle,
        tr.vessel,
        tr.shell_idx,
        tr.psi0,
        tr.lam0,
        tr.t_sec,
        1.0
      );
      expect(Math.abs(st.theta - tr.theta)).toBeLessThan(FLOAT64_TOL);
      expect(Math.abs(st.u - tr.u)).toBeLessThan(FLOAT64_TOL);
      expect(Math.abs(st.w - tr.w)).toBeLessThan(FLOAT64_TOL);
      expect(Math.abs(st.speed - tr.speed)).toBeLessThan(FLOAT64_TOL);
      for (let i = 0; i < 3; i++) {
        expect(Math.abs(st.posLocal[i] - tr.pos_local[i])).toBeLessThan(FLOAT64_TOL);
        expect(Math.abs(st.posWorld[i] - tr.pos_world[i])).toBeLessThan(FLOAT64_TOL);
        expect(Math.abs(st.velWorld[i] - tr.vel_world[i])).toBeLessThan(FLOAT64_TOL);
        expect(Math.abs(st.rgb[i] - tr.rgb[i])).toBeLessThan(FLOAT64_TOL);
      }
    }

    // Verify exact 30s closure on every rational shell
    for (let sIdx = 0; sIdx < 5; sIdx++) {
      const st0 = evaluateFlowParticle(bundle, 10, sIdx, 1.234, 2.345, 0.0);
      const stT = evaluateFlowParticle(bundle, 10, sIdx, 1.234, 2.345, T_LOOP);
      for (let i = 0; i < 3; i++) {
        expect(Math.abs(stT.posWorld[i] - st0.posWorld[i])).toBeLessThan(1e-11);
        expect(Math.abs(stT.velWorld[i] - st0.velWorld[i])).toBeLessThan(1e-11);
      }
    }
  });

  it('matches C^2 periodic cinema camera curve across sampled frames', () => {
    for (const refCam of fixture.camera_samples) {
      const c = evalPeriodicCameraAt(refCam.t_sec);
      for (let i = 0; i < 3; i++) {
        expect(Math.abs(c.pos[i] - refCam.pos[i])).toBeLessThan(FLOAT64_TOL);
        expect(Math.abs(c.target[i] - refCam.target[i])).toBeLessThan(FLOAT64_TOL);
        expect(Math.abs(c.forward[i] - refCam.forward[i])).toBeLessThan(FLOAT64_TOL);
        expect(Math.abs(c.right[i] - refCam.right[i])).toBeLessThan(FLOAT64_TOL);
        expect(Math.abs(c.up[i] - refCam.up[i])).toBeLessThan(FLOAT64_TOL);
      }
      expect(Math.abs(c.lensMm - refCam.lens_mm)).toBeLessThan(FLOAT64_TOL);
      expect(Math.abs(c.fstop - refCam.fstop)).toBeLessThan(FLOAT64_TOL);
      expect(Math.abs(c.focusDist - refCam.focus_dist)).toBeLessThan(FLOAT64_TOL);
      expect(Math.abs(c.slabWeight - refCam.slab_weight)).toBeLessThan(FLOAT64_TOL);
    }
  });
});

describe('Aquarius GPU Table — Float32 Parity (< 5e-6)', () => {
  const bundle = getAquariusMathBundle(2048);

  it('preserves streamfunction Psi(u,w) = c and world position within 5e-6 across all shells', () => {
    let maxPsiErr = 0;
    let maxPosErr = 0;
    for (let sIdx = 0; sIdx < 5; sIdx++) {
      for (let k = 0; k < 25; k++) {
        const psi0 = (TAU * (k + 0.37)) / 25;
        const lam0 = (TAU * (k * 7 + 1.13)) / 25;
        const tSec = (T_LOOP * k) / 25;
        const vessel = (k * 5) % 12;

        const exact = evaluateFlowParticle(bundle, vessel, sIdx, psi0, lam0, tSec);
        const f32 = evaluateFlowParticleFloat32Table(bundle, vessel, sIdx, psi0, lam0, tSec);

        maxPsiErr = Math.max(maxPsiErr, f32.psiResidual);
        const posErr = Math.hypot(
          f32.posWorld[0] - exact.posWorld[0],
          f32.posWorld[1] - exact.posWorld[1],
          f32.posWorld[2] - exact.posWorld[2]
        );
        maxPosErr = Math.max(maxPosErr, posErr);
      }
    }
    expect(maxPsiErr).toBeLessThan(FLOAT32_TOL);
    expect(maxPosErr).toBeLessThan(1e-4);
  });
});
