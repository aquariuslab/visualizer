import { describe, expect, it } from 'vitest';
import rawIndexHtml from '../index.html?raw';
import rawLlmsTxt from '../public/llms.txt?raw';
import rawBenchLedger from '../bench-ledger.csv?raw';
import rawPublicBenchLedger from '../public/bench-ledger.csv?raw';
import rawInspectorTsx from '../src/ui/Inspector.tsx?raw';
import {
  AQUARIUS_BENCHTOP_PARAMS,
  AQUARIUS_DEVICE_PARAMS,
  AQUARIUS_SAPPHIRE_PARAMS,
  BUNDLED_BENCH_LEDGER,
  ellipsoidCellVolumeMm3,
  nullControlCylinderVolumeMm3,
} from '../src/cad/benchLedger';

describe('Aquarius D12 Split-Stack Device CAD & Ledger Parity', () => {
  it('matches exact parametric plate, cavity, torus, tap & bolt dimensions (mm)', () => {
    const P = AQUARIUS_DEVICE_PARAMS;
    expect(P.outerRadiusMm).toBe(120.0);
    expect(P.bodyDiameterMm).toBe(240.0);
    expect(P.plateThicknessMm).toBe(18.0);
    expect(P.bodyHeightMm).toBe(36.0);
    expect(P.cellRadiusMm).toBe(15.0);
    expect(P.cellGamma).toBe(0.75);
    expect(P.cellHeightMm).toBeCloseTo(11.25, 12);
    expect(P.coreRingRadiusMm).toBeCloseTo(10.6066017178, 8);
    expect(P.nCells).toBe(12);
    expect(P.d12RingRadiusMm).toBe(90.0);
    expect(P.channelDiameterMm).toBe(4.0);
    expect(P.pressureTapDiameterMm).toBe(1.5);
    expect(P.outerBoltRadiusMm).toBe(112.0);
    expect(P.innerBoltRadiusMm).toBe(60.0);
    expect(P.boltHoleDiameterMm).toBe(4.3);
    expect(P.nBoltHoles).toBe(24);
  });

  it('matches K=0 null-control cylinder volume identically to an active ellipsoidal cavity (< 1e-12)', () => {
    expect(AQUARIUS_DEVICE_PARAMS.nullCylinderRadiusMm).toBeCloseTo(12.2474487139, 8);
    expect(AQUARIUS_DEVICE_PARAMS.nullCylinderHeightMm).toBeCloseTo(22.5, 12);
    const vCell = ellipsoidCellVolumeMm3();
    const vNull = nullControlCylinderVolumeMm3();
    expect(Math.abs(vCell - vNull) / vCell).toBeLessThan(1e-12);
  });

  it('places all 12 cavities, 4 mm torus, 12 r* taps, K=0 bore & 24 M4 bolt holes cleanly without wall collision', () => {
    const P = AQUARIUS_DEVICE_PARAMS;
    // Outer cavity rim stays inside outer bolt circle
    expect(P.d12RingRadiusMm + P.cellRadiusMm).toBeLessThan(P.outerBoltRadiusMm - P.boltHoleDiameterMm * 0.5);
    // Inner cavity rim stays outside inner bolt circle
    expect(P.d12RingRadiusMm - P.cellRadiusMm).toBeGreaterThan(P.innerBoltRadiusMm + P.boltHoleDiameterMm * 0.5);
    // Adjacent cavities separated by clean continuous 4 mm toroidal bridge
    const chord = 2 * P.d12RingRadiusMm * Math.sin(Math.PI / P.nCells);
    expect(chord).toBeGreaterThan(2 * P.cellRadiusMm + 12);
    // r* pressure tap pierces lower ellipsoid wall at z = -H/sqrt(2) = -7.955 mm inside 18 mm half-plate
    const tapTopZ = -P.cellHeightMm * Math.SQRT1_2;
    expect(Math.abs(tapTopZ)).toBeCloseTo(7.9549512883, 6);
    expect(P.plateThicknessMm - Math.abs(tapTopZ)).toBeGreaterThan(10.0);
  });

  it('parses all 11 gate rows (G1..G4) and 8 BOM rows from bench-ledger.csv', () => {
    expect(BUNDLED_BENCH_LEDGER.gates.length).toBe(11);
    expect(BUNDLED_BENCH_LEDGER.pendingCount).toBe(11);
    expect(BUNDLED_BENCH_LEDGER.bom.length).toBe(8);
    const g101 = BUNDLED_BENCH_LEDGER.gates.find((r) => r.gateId === 'G1-01');
    expect(g101?.targetThreshold).toBeCloseTo(10.607, 3);
  });

  it('matches aquarius_benchtop.scad 240x80mm prototype dimensions, volume parity, and clearances', () => {
    const B = AQUARIUS_BENCHTOP_PARAMS;
    expect(B.bodyDiameterMm).toBe(240.0);
    expect(B.bodyHeightMm).toBe(80.0);
    expect(B.plateHalfThicknessMm).toBe(40.0);
    expect(B.rEffMm).toBe(15.0);
    expect(B.rCutMm).toBeCloseTo(15.32, 6);
    expect(B.gammaAr).toBe(2.0);
    expect(B.hCutMm).toBeCloseTo(30.64, 6);
    expect(B.dChanMm).toBe(3.0);
    expect(B.nBoltsTotal).toBe(30);

    // Central K=0 null cylinder volume matches milled ellipsoidal cavity volume identically (< 1e-12)
    const vEll = ellipsoidCellVolumeMm3(B.rCutMm, B.hCutMm);
    const vNull = nullControlCylinderVolumeMm3(B.rRefNullMm, B.hRefNullMm);
    expect(Math.abs(vEll - vNull) / vEll).toBeLessThan(1e-12);

    // Outer Viton seal sits strictly between outer cavity rim (105.32 mm) and outer bolt bore at z=0 (114 - 2.15 = 111.85 mm)
    expect(B.rSealOutMm).toBeGreaterThan(B.rRingMm + B.rCutMm + B.wOringMm * 0.5);
    expect(B.rSealOutMm + B.wOringMm * 0.5).toBeLessThan(B.rBoltOutMm - B.dM4ClearMm * 0.5);

    // Inner Viton seal sits strictly between inner bolt bore at z=0 (60 + 2.15 = 62.15 mm) and inner cavity rim (74.68 mm)
    expect(B.rSealInMm - B.wOringMm * 0.5).toBeGreaterThan(B.rBoltInMm + B.dM4ClearMm * 0.5);
    expect(B.rSealInMm + B.wOringMm * 0.5).toBeLessThan(B.rRingMm - B.rCutMm);

    // Triodos junction (R=42 mm, 300 deg) clears all 3 alignment dowels (15, 135, 240 deg)
    for (const dAng of B.dowelAnglesDeg) {
      const diff = Math.abs(B.angTriodosDeg - dAng);
      const minDeg = Math.min(diff, 360 - diff);
      expect(minDeg).toBeGreaterThanOrEqual(60);
    }
  });

  it('matches sapphire_shadow_core.scad Section 19 monocrystalline alpha-Al2O3 optical parameters', () => {
    const S = AQUARIUS_SAPPHIRE_PARAMS;
    expect(S.flatToFlatMm).toBe(30.0);
    expect(S.prismRadiusMm).toBeCloseTo(30.0 / Math.sqrt(3), 8);
    expect(S.prismHeightMm).toBe(15.0);
    expect(S.iorOrdinary).toBeCloseTo(1.768, 6);
    expect(S.iorExtraordinary).toBeCloseTo(1.760, 6);
    expect(S.probeWavelengthNm).toBe(532.0);
    // Exact h_pi = lambda / (2 |Delta_n_fs|) = 532 nm / (2 * 1.5e-3) = 177.333 um
    expect(S.piVoxelDepthUm).toBeCloseTo(532.0e-3 / (2 * Math.abs(S.deltaNfs)), 2);
    // Exact h_{2pi/3} = (2/3) * h_pi = 118.222 um
    expect(S.tritVoxelDepthUm).toBeCloseTo((2 / 3) * S.piVoxelDepthUm, 2);
    expect(S.qMechanical).toBe(2.0e8);
    expect(S.wdmChannels).toBe(460);
    expect(S.snr10Photons).toBe(399);
    expect(S.fullContrastPhotons).toBe(100);
  });

  it('has zero stale 240x36mm or Kovach Enterprises provenance references across shipped files', () => {
    const texts = [
      rawIndexHtml,
      rawLlmsTxt,
      rawBenchLedger,
      rawPublicBenchLedger,
      rawInspectorTsx,
    ];
    for (const txt of texts) {
      expect(txt.toLowerCase()).not.toContain('kovach');
      expect(txt).not.toMatch(/240\s*[×x]\s*36/i);
      expect(txt).not.toMatch(/240mm\s+dia\s+x\s+36mm/i);
    }
  });
});
