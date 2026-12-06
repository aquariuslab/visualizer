import rawBenchLedgerCsv from '../../bench-ledger.csv?raw';
import type { BenchLedgerRow, BenchLedgerSnapshot } from './types';

/**
 * Exact parametric dimensions of the Aquarius D12 split-stack fluidic body (in mm).
 * Strictly limited to the features defined by the parametric CAD geometry —
 * zero unmodeled external hardware positions are invented.
 */
export const AQUARIUS_DEVICE_PARAMS = {
  /** World scale: 1 scene unit = 40 mm (240 mm disc = 6.00 scene units diameter). */
  mmToScene: 0.025,
  /** Outer plate radius R_outer (mm) -> 240.0 mm diameter. */
  outerRadiusMm: 120.0,
  /** Outer disc diameter (mm). */
  bodyDiameterMm: 240.0,
  /** Half-plate thickness (mm); two halves form the 36.0 mm stack. */
  plateThicknessMm: 18.0,
  /** Total split-stack height (mm). */
  bodyHeightMm: 36.0,
  /** Ellipsoidal cavity equatorial radius R_cav (mm). */
  cellRadiusMm: 15.0,
  /** Ellipsoidal cavity aspect ratio gamma = H_cav / R_cav. */
  cellGamma: 0.75,
  /** Ellipsoidal cavity semi-height H_cav = gamma * R_cav = 11.25 mm (2H = 22.50 mm). */
  cellHeightMm: 15.0 * 0.75,
  /** Exact midplane pressure minimum ring radius r* = R_cav / sqrt(2) = 10.6066 mm. */
  coreRingRadiusMm: 15.0 / Math.SQRT2,
  /** Volume-matched K = 0 null-control cylinder radius R_ref = R_cav * sqrt(2/3) = 12.24745 mm. */
  nullCylinderRadiusMm: 15.0 * Math.sqrt(2 / 3),
  /** Volume-matched K = 0 null-control cylinder height = 2 * H_cav = 22.50 mm. */
  nullCylinderHeightMm: 2 * 15.0 * 0.75,
  /** Number of ellipsoidal cavities on the D_12 ring. */
  nCells: 12,
  /** D_12 ring pitch radius R_ring (mm). */
  d12RingRadiusMm: 90.0,
  /** Continuous corner-free toroidal coupling channel diameter d_chan (mm). */
  channelDiameterMm: 4.0,
  /** Micro pressure tap diameter at r* under each cavity (mm). */
  pressureTapDiameterMm: 1.5,
  /** Non-magnetic M4 clearance hole diameter (mm). */
  boltHoleDiameterMm: 4.3,
  /** Outer M4 bolt hole circle radius R_outer - 8 (mm). */
  outerBoltRadiusMm: 112.0,
  /** Inner M4 bolt hole circle radius R_ring - 30 (mm). */
  innerBoltRadiusMm: 60.0,
  /** Total M4 clearance holes (12 outer + 12 inner, half-pitch offset). */
  nBoltHoles: 24,
} as const;

/**
 * Authoritative Benchtop Prototype Parametric Dimensions (mm) matching
 * `aquariuslab/aquarius prototype/cad/aquarius_benchtop.scad` & `DESIGN.md`
 * (Re_R = 3500, gamma = 2.00, c = 0.10, K = 936.50, 240.0 x 80.0 mm cast PMMA split stack).
 */
export const AQUARIUS_BENCHTOP_PARAMS = {
  /** World scale: 1 scene unit = 40 mm (240 mm OD = 6.00 scene units diameter). */
  mmToScene: 0.025,
  /** Outer plate radius R_outer (mm) -> 240.0 mm OD. */
  outerRadiusMm: 120.0,
  bodyDiameterMm: 240.0,
  /** Half-plate thickness (mm): two 40.0 mm cast PMMA slabs form the 80.0 mm stack. */
  plateHalfThicknessMm: 40.0,
  bodyHeightMm: 80.0,
  /** Outer perimeter bevel chamfer on cast PMMA plates (mm). */
  plateChamferMm: 1.6,
  /** Target inviscid Prandtl-Batchelor core semi-axis R_eff (mm). */
  rEffMm: 15.0,
  /** Equatorial boundary-layer displacement compensation delta_comp (mm). */
  deltaCompMm: 0.32,
  /** Milled cavity equatorial semi-axis R_cut = 15.32 mm. */
  rCutMm: 15.32,
  /** Cavity aspect ratio gamma = H/R = 2.00. */
  gammaAr: 2.0,
  /** Milled cavity polar semi-height H_cut = 30.64 mm (2H = 61.28 mm). */
  hCutMm: 30.64,
  /** Inviscid core semi-height H_eff = 30.00 mm. */
  hEffMm: 30.0,
  /** Midplane equal-area ring radius r* = R_eff / sqrt(2) = 10.6066 mm. */
  rStarMm: 15.0 / Math.SQRT2,
  /** Shell c = 0.10 crossings on z = 0 (mm). */
  rShellInMm: 15.0 * Math.sqrt(0.5 - Math.sqrt(0.15)),
  rShellOutMm: 15.0 * Math.sqrt(0.5 + Math.sqrt(0.15)),
  /** Number of active prolate ellipsoidal cells on D_12 ring. */
  nCells: 12,
  /** D_12 cavity pitch radius R_ring (mm). */
  rRingMm: 90.0,
  /** Corner-free toroidal coupling channel diameter d_chan (mm). */
  dChanMm: 3.0,
  /** Central K = 0 volume-matched null-control cylinder radius R_ref = R_cut * sqrt(2/3) (mm). */
  rRefNullMm: 15.32 * Math.sqrt(2 / 3),
  /** Central K = 0 cylinder total height = 2 * H_cut = 61.28 mm. */
  hRefNullMm: 61.28,
  /** Sensor port bore & counterbore (mm). */
  dPortBoreMm: 1.0,
  dPortCboreMm: 3.2,
  hPortCboreMm: 5.0,
  /** Upper sapphire optical/thermal window pocket (mm). */
  dSapphireWinMm: 22.0,
  hSapphirePktMm: 7.5,
  /** Quadrupole AC Lorentz ferrite pole-shoe pockets (mm). */
  rPoleInMm: 17.2,
  rPoleOutMm: 20.2,
  wPoleShoeMm: 6.0,
  zPoleGapMm: 2.0,
  /** Viton face-seal O-ring grooves & radii (mm). */
  wOringMm: 2.5,
  hOringMm: 1.8,
  rSealOutMm: 109.0,
  rSealInMm: 68.0,
  rSealNullMm: 16.5,
  /** 30 Non-magnetic 316SS M4 fasteners (12 outer + 12 inner + 6 null-clamp). */
  dM4ClearMm: 4.3,
  dM4CboreMm: 7.6,
  hM4CboreMm: 4.5,
  rBoltOutMm: 114.0,
  rBoltInMm: 60.0,
  rBoltNullMm: 24.0,
  nBoltsTotal: 30,
  /** 3 Asymmetric precision stainless alignment dowels (mm, deg). */
  rDowelMm: 42.0,
  dDowelMm: 4.0,
  dowelAnglesDeg: [15.0, 135.0, 240.0] as const,
  /** Integrated Gate G2 Triodos 3-branch carry-trit junction (mm, deg). */
  rTriodosMm: 42.0,
  angTriodosDeg: 300.0,
  lTriBranchMm: 11.0,
  dTriChanMm: 2.0,
  dTriNodeMm: 3.0,
  dTriCoilMm: 12.0,
  rTriSealMm: 15.5,
  /** Machined black-anodized 6061-T6 laboratory optical baseplate (mm). */
  baseplateRadiusMm: 134.0,
  baseplateHeightMm: 12.0,
  baseplateFootHeightMm: 8.0,
  /** Section 19.1 commensurate odd-harmonic D12 ring modes (99.2% 3D transfer). */
  commensurateHarmonics: [1, 3, 5, 7, 9, 11, 13] as const,
} as const;

/**
 * Authoritative Section 19 / Theorem A18 Monocrystalline Sapphire Shadow-Hologram Core
 * parametric dimensions matching `aquariuslab/aquarius prototype/cad/sapphire_shadow_core.scad`
 * and Section 19.2 / 19.5 of `aquariuslab/aquarius prototype/REPORT.md`.
 */
export const AQUARIUS_SAPPHIRE_PARAMS = {
  /** Macro optical-bench display scale: 1 scene unit = 6.25 mm (30 mm crystal = 4.80 u across). */
  mmToScene: 0.16,
  /** Hexagonal c-plane alpha-Al2O3 flat-to-flat diameter (mm). */
  flatToFlatMm: 30.0,
  /** Hexagonal prism circumradius = 30 / sqrt(3) = 17.3205 mm. */
  prismRadiusMm: 30.0 / Math.sqrt(3),
  /** Prism axial c-axis height (mm). */
  prismHeightMm: 15.0,
  /** 3bar-m alignment bevel chamfer on 3 alternating basal faces (mm). */
  chamferMm: 0.4,
  /** Optical ordinary & extraordinary refractive indices at 532 nm. */
  iorOrdinary: 1.768,
  iorExtraordinary: 1.760,
  /** Coherent emerald probe wavelength (nm). */
  probeWavelengthNm: 532.0,
  /** Femtosecond direct-write index shift Delta n_fs. */
  deltaNfs: -1.5e-3,
  /** Exact pi-phase seam voxel depth h_pi = lambda / (2 |Delta n_fs|) (um). */
  piVoxelDepthUm: 177.333,
  /** Exact 2pi/3 carry-trit blade depth h_{2pi/3} (um). */
  tritVoxelDepthUm: 118.222,
  /** Birefringence beat length L_beat = lambda / |n_o - n_e| (um). */
  birefBeatUm: 66.5,
  /** Mechanical quality factor Q_m of monocrystalline alpha-Al2O3. */
  qMechanical: 2.0e8,
  /** Stage 1 fs-inscribed 12-sector basal vortex ring radius (mm). */
  stage1RingRadiusMm: 10.5,
  /** Number of active vessels / sectors. */
  vesselNum: 12,
  /** Stage 1 stacked volume Bragg parallax planes z-offsets (mm). */
  braggZOffsetsMm: [-4.0, -2.0, 2.0, 4.0] as const,
  /** Stage 2 SLE-etched micro-core nominal dimensions (um, visualized at macro inspection scale). */
  sleCavityRadiusUm: 100.0,
  sleCavityHeightUm: 200.0,
  sleSeptumUm: 15.0,
  sleRingRadiusUm: 850.0,
  sleNullRadiusUm: 83.4,
  /** Optical WDM photoelastic readout grid (Section 19.5). */
  wdmChannels: 460,
  wdmGridGHz: 25,
  /** Dark-port readout photon budgets (Section 19.5). */
  snr10Photons: 399,
  snr10EnergyAj: 148.9,
  fullContrastPhotons: 100,
  fullContrastEnergyAj: 37.34,
} as const;

/** Exact ellipsoid volume (mm^3): (4/3) * pi * R^2 * H. */
export function ellipsoidCellVolumeMm3(
  rMm: number = AQUARIUS_DEVICE_PARAMS.cellRadiusMm,
  hMm: number = AQUARIUS_DEVICE_PARAMS.cellHeightMm
): number {
  return (4 / 3) * Math.PI * rMm * rMm * hMm;
}

/** Exact K = 0 null-control cylinder volume (mm^3): pi * R_ref^2 * (2H). */
export function nullControlCylinderVolumeMm3(
  rRefMm: number = AQUARIUS_DEVICE_PARAMS.nullCylinderRadiusMm,
  heightMm: number = AQUARIUS_DEVICE_PARAMS.nullCylinderHeightMm
): number {
  return Math.PI * rRefMm * rRefMm * heightMm;
}

function splitCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      out.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out;
}

/** Parse `bench-ledger.csv` into structured Gate (G1..G4) and BOM rows for live telemetry readiness. */
export function parseBenchLedgerCsv(csvText: string): BenchLedgerSnapshot {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  const gates: BenchLedgerRow[] = [];
  const bom: BenchLedgerRow[] = [];

  for (let i = 1; i < lines.length; i++) {
    const cols = splitCsvLine(lines[i]);
    if (cols.length < 8) continue;
    const row: BenchLedgerRow = {
      gateId: cols[0],
      testName: cols[1],
      physicalMetric: cols[2],
      targetThreshold: Number(cols[3]) || 0,
      measuredValue: Number(cols[4]) || 0,
      nullControlValue: Number(cols[5]) || 0,
      deltaActiveVsNull: Number(cols[6]) || 0,
      status: cols[7],
      digestRef: cols[8] ?? 'TBD',
      notes: cols[9] ?? '',
    };
    if (row.gateId.startsWith('G')) {
      gates.push(row);
    } else {
      bom.push(row);
    }
  }

  let pendingCount = 0;
  let passedCount = 0;
  let failedCount = 0;
  for (const g of gates) {
    const st = g.status.toUpperCase();
    if (st.includes('PASS')) passedCount++;
    else if (st.includes('FAIL')) failedCount++;
    else pendingCount++;
  }

  return { gates, bom, pendingCount, passedCount, failedCount };
}

export const BUNDLED_BENCH_LEDGER: BenchLedgerSnapshot = parseBenchLedgerCsv(rawBenchLedgerCsv);

export async function loadLiveBenchLedger(): Promise<BenchLedgerSnapshot> {
  try {
    const res = await fetch('/bench-ledger.csv', { cache: 'no-store' });
    if (!res.ok) return BUNDLED_BENCH_LEDGER;
    const txt = await res.text();
    const parsed = parseBenchLedgerCsv(txt);
    return parsed.gates.length > 0 ? parsed : BUNDLED_BENCH_LEDGER;
  } catch {
    return BUNDLED_BENCH_LEDGER;
  }
}
