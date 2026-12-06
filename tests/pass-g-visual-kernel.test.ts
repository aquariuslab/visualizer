import { describe, expect, it } from 'vitest';
import {
  PASS_G_BITS_PER_PARTICLE,
  PASS_G_VESSEL_LOCAL_WGSL,
  PASS_H_BITS_PER_PARTICLE,
  PassGVisualKernel,
  verifyVesselLocalPassG,
} from '../src/scene/PassGVisualKernel';

describe('PassGVisualKernel (vessel-local Pass G / Pass H visual computer coupling)', () => {
  it('round-trips 4,096 vessel-local Pass G (52.00 b/p) and Pass H EFT (57.585 b/p) states with 0 mismatches', () => {
    const gAudit = verifyVesselLocalPassG(4096, 'pass-g-52b');
    expect(gAudit.passed).toBe(true);
    expect(gAudit.mismatches).toBe(0);
    expect(gAudit.bitsPerParticle).toBe(PASS_G_BITS_PER_PARTICLE);
    expect(gAudit.minMarginRatio).toBeGreaterThanOrEqual(8.61);

    const hAudit = verifyVesselLocalPassG(4096, 'pass-h-57.585b');
    expect(hAudit.passed).toBe(true);
    expect(hAudit.mismatches).toBe(0);
    expect(hAudit.bitsPerParticle).toBeCloseTo(PASS_H_BITS_PER_PARTICLE, 5);
    expect(hAudit.minMarginRatio).toBeGreaterThanOrEqual(9.51);
    expect(PASS_G_VESSEL_LOCAL_WGSL).toContain('@compute');
  });

  it('couples live shell byte writes into decaying Pass D phase and 12-vessel spectral shifts', () => {
    const kernel = new PassGVisualKernel();
    const idle = kernel.step(0.1, 0);
    expect(idle.shellEnergy).toBe(0);

    const burst = kernel.step(0.116, 24);
    expect(burst.shellEnergy).toBeGreaterThan(0.5);
    expect(burst.totalByteTransitions).toBe(24);
    expect(burst.vesselSpectralOffsets).toHaveLength(12);
    expect(Math.max(...burst.vesselSpectralOffsets)).toBeGreaterThan(0.5);

    const decayed = kernel.step(0.35, 0);
    expect(decayed.shellEnergy).toBeLessThan(burst.shellEnergy);
  });
});
