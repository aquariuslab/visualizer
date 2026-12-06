import { describe, expect, it } from 'vitest';
import {
  ExplodeSpring,
  computeCadLayerExplode,
  computeRingVesselTransform,
  computeSapphireLayerExplode,
  computeVesselExplode,
  type CadExplodeLayer,
  type SapphireExplodeLayer,
} from '../src/scene/ExplodeSystem';
import { AQUARIUS_INDEX, N_VESSELS, R_RING, Z_GROUND, H_VESSEL } from '../src/math/aquarius';

describe('ExplodeSystem kinematics', () => {
  it('converges critically-damped spring smoothly from 0 to 1', () => {
    const sp = new ExplodeSpring();
    for (let i = 0; i < 120; i++) {
      sp.step(1.0, 1 / 60);
    }
    expect(Math.abs(sp.value - 1.0)).toBeLessThan(1e-3);
  });

  it('mirrors upper and lower glass hemispheres cleanly across the midplane', () => {
    const v0 = computeVesselExplode(0);
    expect(v0.upperGlassZ).toBeCloseTo(0, 12);
    expect(v0.lowerGlassZ).toBeCloseTo(0, 12);

    const v1 = computeVesselExplode(1);
    expect(v1.upperGlassZ).toBeGreaterThan(0.5);
    expect(v1.lowerGlassZ).toBe(-v1.upperGlassZ);
    // Stream tori separate cleanly while core stays lit
    expect(v1.torusZ[1]).toBeGreaterThan(0);
    expect(v1.torusZ[2]).toBe(-v1.torusZ[1]);
    expect(v1.coreBoost).toBeGreaterThan(1.0);
  });

  it('expands all 12 vessels radially into a staggered wheel above the floor', () => {
    for (let i = 0; i < N_VESSELS; i++) {
      const t0 = computeRingVesselTransform(i, 0, 'ring');
      const t1 = computeRingVesselTransform(i, 1, 'ring');
      const r0 = Math.hypot(t0.center[0], t0.center[1]);
      const r1 = Math.hypot(t1.center[0], t1.center[1]);
      expect(Math.abs(r0 - R_RING)).toBeLessThan(1e-9);
      expect(r1).toBeGreaterThan(R_RING * 1.3);
      if (i === AQUARIUS_INDEX) {
        expect(t1.center[2]).toBe(0);
      } else {
        expect(t1.center[2]).toBeGreaterThan(0);
      }
      // Never clips floor at Z_GROUND
      expect(t1.center[2] - H_VESSEL).toBeGreaterThan(Z_GROUND);
    }
  });

  it('choreographs 8-layer mechanical CAD explode monotonically with strict ordering and guide visibility', () => {
    const s0 = computeCadLayerExplode(0);
    const sTiny = computeCadLayerExplode(0.015);
    const sMid = computeCadLayerExplode(0.65);
    const sFull = computeCadLayerExplode(1.0);

    // At assembled state (0), every layer offset is zero and technical guides are hidden
    const layers: CadExplodeLayer[] = [-4, -3, -2, -1, 0, 1, 2, 3];
    for (const l of layers) {
      expect(s0.layerOffsets[l]).toBe(0);
    }
    expect(s0.showGuides).toBe(false);
    expect(s0.guideOpacity).toBe(0);
    expect(sTiny.showGuides).toBe(false);
    expect(s0.cameraPullback).toBeCloseTo(1.0, 9);

    // Guides appear cleanly above 0.02 and ramp to 1.0
    expect(sMid.showGuides).toBe(true);
    expect(sMid.guideOpacity).toBeGreaterThan(0.9);
    expect(sFull.showGuides).toBe(true);
    expect(sFull.guideOpacity).toBeCloseTo(1.0, 6);

    // Core datum layer 0 stays stationary while upper/lower layers separate strictly in order
    expect(sMid.layerOffsets[0]).toBe(0);
    expect(sFull.layerOffsets[0]).toBe(0);
    for (const s of [sMid, sFull]) {
      expect(s.layerOffsets[3]).toBeGreaterThan(s.layerOffsets[2]);
      expect(s.layerOffsets[2]).toBeGreaterThan(s.layerOffsets[1]);
      expect(s.layerOffsets[1]).toBeGreaterThan(s.layerOffsets[0]);
      expect(s.layerOffsets[0]).toBeGreaterThan(s.layerOffsets[-1]);
      expect(s.layerOffsets[-1]).toBeGreaterThan(s.layerOffsets[-2]);
      expect(s.layerOffsets[-2]).toBeGreaterThan(s.layerOffsets[-3]);
      expect(s.layerOffsets[-3]).toBeGreaterThan(s.layerOffsets[-4]);
    }

    // At full explode, upper plate bottom (+2.05) cleanly clears fluid core apex (+0.766)
    // and lower plate top (-1.92) cleanly clears fluid core nadir (-0.766)
    expect(sFull.layerOffsets[2]).toBeGreaterThan(0.766 + 1.0);
    expect(sFull.layerOffsets[-2]).toBeLessThan(-0.766 - 1.0);
    expect(sFull.cameraPullback).toBeGreaterThan(1.4);
  });

  it('choreographs 7-layer monocrystalline sapphire crystal explode monotonically with guide visibility', () => {
    const s0 = computeSapphireLayerExplode(0);
    const sMid = computeSapphireLayerExplode(0.65);
    const sFull = computeSapphireLayerExplode(1.0);
    const layers: SapphireExplodeLayer[] = [-3, -2, -1, 0, 1, 2, 3];

    for (const l of layers) {
      expect(s0.layerOffsets[l]).toBe(0);
    }
    expect(s0.showGuides).toBe(false);
    expect(sMid.showGuides).toBe(true);
    expect(sFull.guideOpacity).toBeCloseTo(1.0, 6);

    for (const s of [sMid, sFull]) {
      expect(s.layerOffsets[3]).toBeGreaterThan(s.layerOffsets[2]);
      expect(s.layerOffsets[2]).toBeGreaterThan(s.layerOffsets[1]);
      expect(s.layerOffsets[1]).toBeGreaterThan(s.layerOffsets[0]);
      expect(s.layerOffsets[0]).toBe(0);
      expect(s.layerOffsets[0]).toBeGreaterThan(s.layerOffsets[-1]);
      expect(s.layerOffsets[-1]).toBeGreaterThan(s.layerOffsets[-2]);
      expect(s.layerOffsets[-2]).toBeGreaterThan(s.layerOffsets[-3]);
    }
    expect(sFull.cameraPullback).toBeGreaterThan(1.6);
  });
});
