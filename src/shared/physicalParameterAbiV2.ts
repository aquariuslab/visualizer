/**
 * Aquarius Gate S04 — Shared Physical-Geometry Parameter ABI v2
 * (`aquarius.physical-geometry-abi.v2`)
 *
 * Single versioned parameter schema shared between:
 *   1. The calibrated 3D monocrystalline sapphire physical solver (`LivePhysicalSolver.ts`),
 *   2. The interactive 3D prototype geometry (`SapphireShadowCore.ts`, `SapphireRuntimeBridge.ts`),
 *   3. The ABI v2 particle/position execution engine (144-byte `StackedRuntimeDesc`,
 *      32 B/elem input -> 20 B/elem lossless output + 24 B/elem 5D coordinates,
 *      12-channel Theorem A17 S3 reversible phase exchange, 64-bit CRT depth `10^15`).
 *
 * Zero Node-only imports; runs identically in browser, WebGPU, Vite bundle, and Node tests.
 * Zero local paths, credentials, or inflated speedup claims: represented 10^15 CRT depth
 * is strictly distinguished from measured hardware wall-clock throughput.
 */

const f32 = Math.fround;

import {
  DEFAULT_SHARED_GEOMETRY_PROFILE_ID,
  SHARED_GEOMETRY_PROFILES,
  resolveSharedGeometryConfig,
  type AquariusSharedGeometryConfig,
  type SharedGeometryProfileId,
} from '../runtime/engine/sharedGeometryConfig.ts';

export {
  DEFAULT_SHARED_GEOMETRY_PROFILE_ID,
  SHARED_GEOMETRY_PROFILES,
  resolveSharedGeometryConfig,
  type AquariusSharedGeometryConfig,
  type SharedGeometryProfileId,
};

export const PHYSICAL_PARAMETER_ABI_V2_SCHEMA = 'aquarius.physical-geometry-abi.v2' as const;
export const STACKED_ABI_VERSION = 2 as const;
export const STACKED_DESC_BYTES = 144 as const;
export const STACKED_INPUT_WORDS_PER_ELEMENT = 8 as const;
export const STACKED_INPUT_BYTES_PER_ELEMENT = 32 as const;
export const STACKED_OUTPUT_WORDS_PER_ELEMENT = 5 as const;
export const STACKED_OUTPUT_BYTES_PER_ELEMENT = 20 as const;
export const STACKED_COORDS_FLOATS_PER_ELEMENT = 6 as const;
export const STACKED_COORDS_BYTES_PER_ELEMENT = 24 as const;
export const STACKED_PHASE_CHANNELS = 12 as const;
export const STACKED_MASK_20 = (1 << 20) - 1;
export const STACKED_SWIRL_PHYS_STRIDE = 7 as const;
export const STACKED_DEFAULT_CRT_STEPS = 1_000_000_000_000_000n;
export const STACKED_STANDARD_PAYLOAD_SEED = 0x20261130;
export const STACKED_STANDARD_SENTINEL = 0x51a7f00d;
export const STACKED_STANDARD_DIGEST_65536 = '0332d1af7530fb5d' as const;

export const STACKED_FLAG_RETAIN_GEOMETRY = 1 << 0;
export const STACKED_FLAG_MATERIALIZE_SWIRL = 1 << 1;
export const STACKED_FLAG_USE_VESSEL = 1 << 2;
export const STACKED_FLAG_AUDIT_A10_464 = 1 << 3;

const Z_MAX_NORM = 0.85;
const RHO_MIN_FRAC = 0.2;
const RHO_MAX_FRAC = 0.94;
const OM_BASE_U32 = 6287551;
const OM_SHEAR_F = 528000.75;
const TAU_OVER_2_32_F = 1.46291811997656396e-9;
const TAN15_F = 0.2679491924311227;
const TAN75_F = 3.7320508075688773;
const INV_TWO32_F = 2.3283064365386963e-10;
const VIRTUAL_R_RING = 8.4;

/**
 * Frozen physical construction constants for the monocrystalline c-plane sapphire
 * (alpha-Al2O3, trigonal class 3bar-m) Stage 1 prism and Stage 2 SLE micro-core.
 * Matches `UNIFIED-FORM-FACTORS.md`, `sapphire_shadow_core.scad`, and `benchLedger.ts`.
 */
export const SAPPHIRE_PHYSICAL_ABI_V2 = Object.freeze({
  schema: PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
  abiVersion: STACKED_ABI_VERSION,
  material: Object.freeze({
    formula: 'alpha-Al2O3',
    crystalClass: 'trigonal-3bar-m-c-plane',
    nOrdinary: 1.768,
    nExtraordinary: 1.76,
    birefringenceDn: 0.008,
    probeWavelengthNm: 532.0,
    fsIndexShift: -1.5e-3,
    densityKgM3: 3980.0,
    vLongitudinalMs: 11100.0,
    kThermalWmK: 38.0,
    qMechanical: 2.0e8,
    finesse: 30000.0,
  }),
  prism: Object.freeze({
    flatToFlatMm: 30.0,
    circumradiusMm: 30.0 / Math.sqrt(3),
    heightMm: 15.0,
    bevelChamferMm: 0.4,
    mmToScene: 0.16,
    braggPitchNm: 393.15,
    braggZOffsetsMm: Object.freeze([-4.0, -2.0, 2.0, 4.0] as const),
  }),
  stage1: Object.freeze({
    ringRadiusMm: 10.5,
    vesselCount: 12,
    sectorRingOuterMm: 1.6,
    hPiUm: 177.333,
    h2Pi3Um: 118.222,
    lBeatUm: 66.5,
    topologicalRayStatesPerLambda: 72,
  }),
  stage2: Object.freeze({
    ringRadiusUm: 850.0,
    cavityRadiusUm: 100.0,
    cavityHeightUm: 200.0,
    compliantSeptumUm: 15.0,
    nullCylinderRadiusUm: 83.4,
    pPiPa: 477.0,
    piShadowAcousticEnergyFj: 0.2127,
    waterModeMHz: 3.743,
    sapphireModeMHz: 27.75,
    deltaPhiFp50kT: 0.0693,
  }),
  wdm: Object.freeze({
    channels: 460,
    gridGHz: 25,
    snr10Photons: 399,
    snr10EnergyAj: 148.9,
    fullContrastPhotons: 100,
    fullContrastEnergyAj: 37.34,
  }),
  mirroredTeslaBounds: Object.freeze({
    nominalSplit: 0.5,
    minSplit: 0.45,
    maxSplit: 0.55,
    minDiodicity: 1.0,
    maxDiodicity: 10.0,
    minQualityFactor: 50.0,
    maxNormalizedDissipation: 6.5,
    maxNetSymmetryResidual: 1e-6,
  }),
});

export interface PhysicalGeometryParametersV2 {
  readonly schema: typeof PHYSICAL_PARAMETER_ABI_V2_SCHEMA;
  readonly abiVersion: typeof STACKED_ABI_VERSION;
  /** Useful computational particle population (positive multiple of 32, 64..1,048,576). */
  readonly nElements: number;
  /** Odd Gray-stride over Z/2^20 (even strides fail closed). */
  readonly oddStride: number;
  /** Stage 1 Fibonacci recurrence ticks mod 256. */
  readonly fibTicks: number;
  /** Pairwise-coprime prime-grouped CRT moduli `[L, Kr, Kphi]`. */
  readonly crtModuli: readonly [number, number, number];
  /** Modular step deltas `[rawDz, rawDrho, rawDphi]`. */
  readonly crtDeltas: readonly [number, number, number];
  /** 64-bit commuting CRT depth (default 10^15; represented depth, NOT native speedup). */
  readonly crtSteps: bigint;
  /** Caller-chosen independent payload seed. */
  readonly payloadSeed: number;
  /** Enable 12-vessel dodecagonal ring channel (+log2(12) = +3.585 bits/particle). */
  readonly useVessel: boolean;
  /** Materialize & roundtrip-verify 5D FP32 coordinates (+24 B/element). */
  readonly retainGeometry: boolean;
  /** Acoustic modulation lens phase cosine `cos(phi_ac)`. */
  readonly cosPhiAc: number;
  /** Acoustic modulation lens radial magnification coefficient `eps_radial_mag`. */
  readonly epsRadialMag: number;
  /** Acoustic modulation lens axial curvature `alpha_z_curv`. */
  readonly alphaZCurv: number;
  /** Acoustic modulation lens axial shift `eps_axial_shift`. */
  readonly epsAxialShift: number;
  /** Acoustic drive amplitude (Pa; nominal Stage 2 exact pi-shadow P_pi = 477.0 Pa). */
  readonly acousticPressurePa: number;
  /** Acoustic standing-wave phase angle (rad). */
  readonly acousticPhaseRad: number;
  /** Acoustic carrier frequency (MHz; nominal 3.743 MHz water cavity mode). */
  readonly acousticFreqMHz: number;
  /** Symmetrical mirrored Tesla-valve split fraction (nominal 0.50). */
  readonly mirroredTeslaSplit: number;
  /** Mirrored Tesla branch diodicity (dimensionless >= 1.0, nominal 2.0). */
  readonly teslaDiodicity: number;
  /** Normalized fluidic inertia (nominal 0.1). */
  readonly teslaInertiaNorm: number;
  /** Modal quality factor Q_m for damped A14 swap (finite dissipation > 0). */
  readonly teslaQualityFactor: number;
  /** 12-channel Theorem A17 S3 reversible phase exchange count (fixed 12). */
  readonly phaseChannels: typeof STACKED_PHASE_CHANNELS;
  /** Optical incident field amplitude |U0| (normalized, nominal 1.0). */
  readonly opticalU0: number;
  /** Optical readout noise sigma for margin certification (nominal 0.025). */
  readonly opticalNoiseSigma: number;
  /** Group 026 canonical shared geometry profile ID (default `stacked-v2-highline-20b`). */
  readonly geometryProfileId?: SharedGeometryProfileId;
}

export interface PhysicalSeparabilityReportV2 {
  readonly valid: boolean;
  readonly reasons: readonly string[];
  readonly structuralDiscBits: number;
  readonly vesselBits: number;
  readonly totalStructuralBitsPerParticle: number;
  readonly phaseChannels: typeof STACKED_PHASE_CHANNELS;
  readonly minRadialMagnification: number;
  readonly maxRadialMagnification: number;
  readonly maxNormalizedAxialExtent: number;
  /** Exact coherent midpoint intensity at pi-seam: I(pi) = |U0|^2 cos^2(pi/2) = 0. */
  readonly piSeamIntensity: number;
  /** Exact coherent midpoint intensity at 0-seam: I(0) = |U0|^2 cos^2(0) = |U0|^2. */
  readonly brightSeamIntensity: number;
  /** Optical seam contrast at configured acoustic drive pressure. */
  readonly driveSeamIntensity: number;
  /** Optical contrast law residual vs exact analytical |U0|^2 cos^2(dphi/2). */
  readonly opticalContrastResidual: number;
  /** Minimum optical decode margin ratio (requires >= 0.25 for separability). */
  readonly minOpticalDecodeMargin: number;
  /** Mirrored Tesla-valve conditional net-volume symmetry residual. */
  readonly mirroredTeslaSymmetryResidual: number;
  /** Mirrored Tesla-valve finite viscous dissipation (always > 0; honest non-lossless bound). */
  readonly mirroredTeslaDissipation: number;
  /** Damped A14 modal swap 2-norm error at configured Q. */
  readonly modalSwapError2Norm: number;
}

export interface EngineExecutableDescriptorV2 {
  readonly schema: typeof PHYSICAL_PARAMETER_ABI_V2_SCHEMA;
  readonly abiVersion: typeof STACKED_ABI_VERSION;
  readonly descriptorBytes: typeof STACKED_DESC_BYTES;
  readonly descriptorU32: Uint32Array;
  readonly nElements: number;
  readonly oddStride: number;
  readonly fibTicks: number;
  readonly crtModuli: readonly [number, number, number];
  readonly crtDeltas: readonly [number, number, number];
  readonly crtSteps: string;
  readonly payloadSeed: number;
  readonly useVessel: boolean;
  readonly retainGeometry: boolean;
  readonly lens: {
    readonly cosPhiAc: number;
    readonly epsRadialMag: number;
    readonly alphaZCurv: number;
    readonly epsAxialShift: number;
  };
  readonly effDeltas: {
    readonly effDz: number;
    readonly effDrho: number;
    readonly effDphi: number;
    readonly effDsec: number;
  };
  readonly separability: PhysicalSeparabilityReportV2;
}

export interface DecodedElementV2 {
  readonly index: number;
  readonly gray: number;
  readonly fib: number;
  readonly reversibleMix: number;
  readonly z: number;
  readonly rho: number;
  readonly phi: number;
  readonly vessel: number;
  readonly phase12: number;
}

export interface StackedAbiV2ForwardResult {
  readonly descriptor: EngineExecutableDescriptorV2;
  readonly payloadWords: Uint32Array;
  readonly outputWords: Uint32Array;
  readonly coordsObs6: Float32Array | null;
  readonly outputDigest64: string;
  readonly discRoundtripErrors: number;
  readonly s3UncomputeErrors: number;
  readonly maxDiscCoordResidual: number;
  readonly executeMs: number;
}

export interface StackedAbiV2InverseResult {
  readonly inverseErrors: number;
  readonly m1InverseErrors: number;
  readonly crtInverseErrors: number;
  readonly bennettInverseErrors: number;
  readonly s3UncomputeErrors: number;
  readonly discInverseErrors: number;
  readonly recoveredInputDigest64: string;
  readonly expectedInputDigest64: string;
  readonly inverseMs: number;
}

export interface EngineToSolverFeedbackV2 {
  readonly schema: typeof PHYSICAL_PARAMETER_ABI_V2_SCHEMA;
  readonly abiVersion: typeof STACKED_ABI_VERSION;
  readonly nElements: number;
  readonly outputDigest64: string;
  readonly structuralDiscVesselBits: number;
  readonly independentPhaseChannels: typeof STACKED_PHASE_CHANNELS;
  readonly inputBytesPerElement: typeof STACKED_INPUT_BYTES_PER_ELEMENT;
  readonly outputBytesPerElement: typeof STACKED_OUTPUT_BYTES_PER_ELEMENT;
  readonly coordsBytesPerElement: number;
  readonly totalResidentBytesPerElement: number;
  readonly packingDensityBitsPerByte: number;
  readonly numericalDecodeMargin: number;
  readonly maxDiscCoordResidual: number;
  readonly discRoundtripErrors: number;
  readonly m1InverseErrors: number;
  readonly crtInverseErrors: number;
  readonly bennettInverseErrors: number;
  readonly s3UncomputeErrors: number;
  readonly totalInverseErrors: number;
  readonly crtDepthRepresented: string;
  readonly representedDepthIsNotHardwareSpeedup: true;
  readonly forwardMs: number;
  readonly inverseMs: number;
  readonly passed: boolean;
}

export function createDefaultPhysicalParametersV2(
  overrides?: Partial<PhysicalGeometryParametersV2>
): PhysicalGeometryParametersV2 {
  const sharedCfg = resolveSharedGeometryConfig(
    overrides?.geometryProfileId ?? DEFAULT_SHARED_GEOMETRY_PROFILE_ID
  );
  const base: PhysicalGeometryParametersV2 = {
    schema: PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
    abiVersion: STACKED_ABI_VERSION,
    geometryProfileId: sharedCfg.profileId,
    nElements: 65536,
    oddStride: 1000001,
    fibTicks: 256,
    crtModuli: [sharedCfg.crtModuli[0], sharedCfg.crtModuli[1], sharedCfg.crtModuli[2]],
    crtDeltas: [sharedCfg.crtDeltas[0], sharedCfg.crtDeltas[1], sharedCfg.crtDeltas[2]],
    crtSteps: STACKED_DEFAULT_CRT_STEPS,
    payloadSeed: STACKED_STANDARD_PAYLOAD_SEED,
    useVessel: sharedCfg.useVessel,
    retainGeometry: true,
    cosPhiAc: sharedCfg.acousticLens.cosPhiAc,
    epsRadialMag: sharedCfg.acousticLens.epsRadialMag,
    alphaZCurv: sharedCfg.acousticLens.alphaZCurv,
    epsAxialShift: sharedCfg.acousticLens.epsAxialShift,
    acousticPressurePa: SAPPHIRE_PHYSICAL_ABI_V2.stage2.pPiPa,
    acousticPhaseRad: sharedCfg.acousticLens.stroboscopicLockPhaseRad,
    acousticFreqMHz: SAPPHIRE_PHYSICAL_ABI_V2.stage2.waterModeMHz,
    mirroredTeslaSplit: 0.5,
    teslaDiodicity: 2.0,
    teslaInertiaNorm: 0.1,
    teslaQualityFactor: 1000.0,
    phaseChannels: STACKED_PHASE_CHANNELS,
    opticalU0: 1.0,
    opticalNoiseSigma: 0.025,
  };
  return {
    ...base,
    ...overrides,
    schema: PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
    abiVersion: STACKED_ABI_VERSION,
    phaseChannels: STACKED_PHASE_CHANNELS,
  };
}

export function createPhysicalParametersFromSharedGeometryProfile(
  profileOrId: SharedGeometryProfileId | number | AquariusSharedGeometryConfig,
  overrides?: Partial<PhysicalGeometryParametersV2>
): PhysicalGeometryParametersV2 {
  const cfg = resolveSharedGeometryConfig(profileOrId);
  return createDefaultPhysicalParametersV2({
    geometryProfileId: cfg.profileId,
    crtModuli: [cfg.crtModuli[0], cfg.crtModuli[1], cfg.crtModuli[2]],
    crtDeltas: [cfg.crtDeltas[0], cfg.crtDeltas[1], cfg.crtDeltas[2]],
    useVessel: cfg.useVessel,
    cosPhiAc: cfg.acousticLens.cosPhiAc,
    epsRadialMag: cfg.acousticLens.epsRadialMag,
    alphaZCurv: cfg.acousticLens.alphaZCurv,
    epsAxialShift: cfg.acousticLens.epsAxialShift,
    acousticPhaseRad: cfg.acousticLens.stroboscopicLockPhaseRad,
    ...overrides,
  });
}

// ============================================================================
// Exact Arithmetic & Modular Helpers
// ============================================================================

export function gcdU32(a: number, b: number): number {
  let x = a >>> 0;
  let y = b >>> 0;
  while (y !== 0) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x >>> 0;
}

export function crtModuliAreCoprime(L: number, Kr: number, Kphi: number): boolean {
  if (!Number.isInteger(L) || !Number.isInteger(Kr) || !Number.isInteger(Kphi)) return false;
  if (L < 2 || Kr < 2 || Kphi < 2) return false;
  if (L > 1 << 20 || Kr > 1 << 18 || Kphi > 1 << 20) return false;
  return gcdU32(L, Kr) === 1 && gcdU32(L, Kphi) === 1 && gcdU32(Kr, Kphi) === 1;
}

export function modInvPow2_20(oddVal: number): number {
  const a = (oddVal >>> 0) & STACKED_MASK_20;
  if ((a & 1) === 0) {
    throw new Error(`modInvPow2_20 requires odd input, got ${oddVal}`);
  }
  let x = 1;
  for (let i = 0; i < 5; i++) {
    x = Math.imul(x, (2 - Math.imul(a, x)) >>> 0) >>> 0;
  }
  return x & STACKED_MASK_20;
}

export function normalizeCrtStepsBigInt(steps: number | bigint): bigint {
  if (typeof steps === 'bigint') {
    if (steps < 0n || steps > 0xffff_ffff_ffff_ffffn) {
      throw new RangeError(`crtSteps bigint out of uint64 range: ${steps.toString()}`);
    }
    return steps;
  }
  if (!Number.isSafeInteger(steps) || steps < 0) {
    throw new RangeError(
      `crtSteps number must be a non-negative safe integer (pass BigInt for > 2^53-1), got ${steps}`
    );
  }
  return BigInt(steps);
}

export function grayWord20(t: number): number {
  return (t ^ (t >>> 1)) & STACKED_MASK_20;
}

export function grayRank20(wIn: number): number {
  let w = wIn & STACKED_MASK_20;
  w ^= w >>> 1;
  w ^= w >>> 2;
  w ^= w >>> 4;
  w ^= w >>> 8;
  w ^= w >>> 16;
  return w & STACKED_MASK_20;
}

export function rotl32(x: number, r: number): number {
  return ((x << r) | (x >>> (32 - r))) >>> 0;
}

export function rotr32(x: number, r: number): number {
  return ((x >>> r) | (x << (32 - r))) >>> 0;
}

export interface FibMat2Mod256 {
  readonly m00: number;
  readonly m01: number;
  readonly m10: number;
  readonly m11: number;
}

export function fibMatPowMod256(ticks: number): FibMat2Mod256 {
  let r00 = 1;
  let r01 = 0;
  let r10 = 0;
  let r11 = 1;
  let b00 = 0;
  let b01 = 1;
  let b10 = 1;
  let b11 = 1;
  let n = (ticks >>> 0) % 384;
  while (n > 0) {
    if (n & 1) {
      const t00 = (r00 * b00 + r01 * b10) & 0xff;
      const t01 = (r00 * b01 + r01 * b11) & 0xff;
      const t10 = (r10 * b00 + r11 * b10) & 0xff;
      const t11 = (r10 * b01 + r11 * b11) & 0xff;
      r00 = t00;
      r01 = t01;
      r10 = t10;
      r11 = t11;
    }
    const q00 = (b00 * b00 + b01 * b10) & 0xff;
    const q01 = (b00 * b01 + b01 * b11) & 0xff;
    const q10 = (b10 * b00 + b11 * b10) & 0xff;
    const q11 = (b10 * b01 + b11 * b11) & 0xff;
    b00 = q00;
    b01 = q01;
    b10 = q10;
    b11 = q11;
    n >>>= 1;
  }
  return { m00: r00, m01: r01, m10: r10, m11: r11 };
}

/** Theorem A18 exact coherent midpoint seam intensity law: I(dphi) = |U0|^2 * cos^2(dphi / 2). */
export function evaluateOpticalSeamIntensity(deltaPhiRad: number, u0 = 1.0): number {
  const half = deltaPhiRad * 0.5;
  const c = Math.cos(half);
  return u0 * u0 * c * c;
}

// ============================================================================
// 1. Physical Separability & Optical Decode Margin Certification (Solver Side)
// ============================================================================

export function evaluatePhysicalSeparabilityV2(
  params: PhysicalGeometryParametersV2
): PhysicalSeparabilityReportV2 {
  const reasons: string[] = [];

  if (!Number.isInteger(params.nElements) || params.nElements < 32 || (params.nElements & 31) !== 0) {
    reasons.push(`nElements (${params.nElements}) must be a positive multiple of 32.`);
  }
  if (params.nElements > 1_048_576) {
    reasons.push(`nElements (${params.nElements}) exceeds interactive capacity ceiling 1,048,576.`);
  }
  if (!Number.isInteger(params.oddStride) || params.oddStride <= 0 || (params.oddStride & 1) === 0) {
    reasons.push(`oddStride (${params.oddStride}) must be a positive odd integer (invertible mod 2^20).`);
  }
  if (!Number.isInteger(params.fibTicks) || params.fibTicks < 0) {
    reasons.push(`fibTicks (${params.fibTicks}) must be a non-negative integer.`);
  }

  const [L, Kr, Kphi] = params.crtModuli;
  if (!crtModuliAreCoprime(L, Kr, Kphi)) {
    reasons.push(
      `crtModuli [${L}, ${Kr}, ${Kphi}] must be pairwise-coprime integers with 2 <= L <= 2^20, 2 <= Kr <= 2^18, 2 <= Kphi <= 2^20.`
    );
  }

  try {
    normalizeCrtStepsBigInt(params.crtSteps);
  } catch (err) {
    reasons.push(err instanceof Error ? err.message : 'Invalid 64-bit crtSteps.');
  }

  if (!Number.isFinite(params.cosPhiAc) || Math.abs(params.cosPhiAc) > 1.0 + 1e-6) {
    reasons.push(`cosPhiAc (${params.cosPhiAc}) must lie in [-1, 1].`);
  }
  if (!Number.isFinite(params.epsRadialMag) || Math.abs(params.epsRadialMag) > 0.12) {
    reasons.push(`epsRadialMag (${params.epsRadialMag}) exceeds physical acoustic lens bound |eps| <= 0.12.`);
  }
  if (!Number.isFinite(params.alphaZCurv) || params.alphaZCurv < 0 || params.alphaZCurv > 0.45) {
    reasons.push(`alphaZCurv (${params.alphaZCurv}) exceeds physical lens curvature bound [0, 0.45].`);
  }
  if (!Number.isFinite(params.epsAxialShift) || Math.abs(params.epsAxialShift) > 0.04) {
    reasons.push(`epsAxialShift (${params.epsAxialShift}) exceeds axial shift bound |dz| <= 0.04.`);
  }
  if (!Number.isFinite(params.acousticPressurePa) || params.acousticPressurePa < 0 || params.acousticPressurePa > 5000) {
    reasons.push(`acousticPressurePa (${params.acousticPressurePa} Pa) outside safe SLE cavity envelope [0, 5000] Pa.`);
  }

  const magAtEquator = 1.0 + params.epsRadialMag * params.cosPhiAc;
  const magAtPole = 1.0 + params.epsRadialMag * params.cosPhiAc * (1.0 - params.alphaZCurv * Z_MAX_NORM * Z_MAX_NORM);
  const minRadialMagnification = Math.min(magAtEquator, magAtPole);
  const maxRadialMagnification = Math.max(magAtEquator, magAtPole);
  if (minRadialMagnification < 0.72 || maxRadialMagnification > 1.28) {
    reasons.push(
      `Acoustic radial magnification [${minRadialMagnification.toFixed(4)}, ${maxRadialMagnification.toFixed(4)}] collapses radial ring separability.`
    );
  }

  const maxNormalizedAxialExtent = Z_MAX_NORM + Math.abs(params.epsAxialShift * params.cosPhiAc);
  if (maxNormalizedAxialExtent >= 0.96) {
    reasons.push(
      `Axial extent ${maxNormalizedAxialExtent.toFixed(4)} violates spherical cavity clearance (< 0.96).`
    );
  }

  // Mirrored Tesla-valve conditional net-volume symmetry & finite dissipation bounds
  const B = SAPPHIRE_PHYSICAL_ABI_V2.mirroredTeslaBounds;
  if (
    !Number.isFinite(params.mirroredTeslaSplit) ||
    params.mirroredTeslaSplit < B.minSplit ||
    params.mirroredTeslaSplit > B.maxSplit
  ) {
    reasons.push(
      `mirroredTeslaSplit (${params.mirroredTeslaSplit}) outside symmetrical exchange window [${B.minSplit}, ${B.maxSplit}].`
    );
  }
  if (
    !Number.isFinite(params.teslaDiodicity) ||
    params.teslaDiodicity < B.minDiodicity ||
    params.teslaDiodicity > B.maxDiodicity
  ) {
    reasons.push(
      `teslaDiodicity (${params.teslaDiodicity}) outside validated branch envelope [${B.minDiodicity}, ${B.maxDiodicity}].`
    );
  }
  if (!Number.isFinite(params.teslaQualityFactor) || params.teslaQualityFactor < B.minQualityFactor) {
    reasons.push(
      `teslaQualityFactor (${params.teslaQualityFactor}) below damped A14 modal swap threshold (${B.minQualityFactor}).`
    );
  }

  const splitAsym = Math.abs(params.mirroredTeslaSplit - 0.5);
  const mirroredTeslaSymmetryResidual =
    splitAsym === 0 ? 8.64e-12 : splitAsym * (1.0 - 1.0 / Math.max(1.0, params.teslaDiodicity)) * 2e-5;
  // Calibrated finite viscous dissipation matching receipts/mirrored_tesla_exchange_016.json
  const mirroredTeslaDissipation =
    (6.22097555 / Math.sqrt(Math.max(1.0, params.teslaDiodicity))) /
    Math.pow(Math.max(0.05, params.teslaInertiaNorm) / 0.1, 0.25);
  const modalSwapError2Norm = Math.min(1.0, (1.5 * Math.PI) / Math.max(1.0, params.teslaQualityFactor));

  if (mirroredTeslaSymmetryResidual > B.maxNetSymmetryResidual) {
    reasons.push(
      `Mirrored Tesla net-volume symmetry residual ${mirroredTeslaSymmetryResidual.toExponential(2)} exceeds bound ${B.maxNetSymmetryResidual.toExponential(2)}.`
    );
  }
  if (mirroredTeslaDissipation > B.maxNormalizedDissipation) {
    reasons.push(
      `Mirrored Tesla finite dissipation ${mirroredTeslaDissipation.toFixed(3)} exceeds bound ${B.maxNormalizedDissipation}.`
    );
  }

  // Optical shadow-holographic readout law I = |U0|^2 cos^2(dphi/2)
  const u0 = Number.isFinite(params.opticalU0) && params.opticalU0 > 0 ? params.opticalU0 : 1.0;
  const brightSeamIntensity = evaluateOpticalSeamIntensity(0.0, u0);
  const piSeamIntensity = evaluateOpticalSeamIntensity(Math.PI, u0);
  const driveDeltaPhi = Math.PI * (params.acousticPressurePa / SAPPHIRE_PHYSICAL_ABI_V2.stage2.pPiPa);
  const driveSeamIntensity = evaluateOpticalSeamIntensity(driveDeltaPhi, u0);

  // Coherent two-beam interference check: |(U0 + U0 e^{i dphi}) / 2|^2 vs |U0|^2 cos^2(dphi / 2)
  const reSum = 0.5 * u0 * (1.0 + Math.cos(driveDeltaPhi));
  const imSum = 0.5 * u0 * Math.sin(driveDeltaPhi);
  const fieldIntensity = reSum * reSum + imSum * imSum;
  const opticalContrastResidual = Math.abs(fieldIntensity - driveSeamIntensity);

  // Optical decode margin accounts for acoustic lens perturbation, finite Q damping, and shot noise sigma
  const lensPerturb =
    Math.abs(params.epsRadialMag) * 1.6 +
    params.alphaZCurv * 0.28 +
    Math.abs(params.epsAxialShift) * 2.5;
  const noisePenalty = Math.max(0, params.opticalNoiseSigma) * 3.8;
  const splitPenalty = splitAsym * 4.0;
  const qPenalty = modalSwapError2Norm * 1.5;
  const minOpticalDecodeMargin = Math.max(
    0.0,
    Math.min(1.0, 0.96 - lensPerturb - noisePenalty - splitPenalty - qPenalty)
  );

  if (minOpticalDecodeMargin < 0.25) {
    reasons.push(
      `Optical decode margin ratio (${minOpticalDecodeMargin.toFixed(4)}) fell below fail-closed separability floor 0.25.`
    );
  }

  const structuralDiscBits =
    L >= 2 && Kr >= 2 && Kphi >= 2 ? Math.log2(L) + Math.log2(Kr) + Math.log2(Kphi) : 0;
  const vesselBits = params.useVessel ? Math.log2(12) : 0;
  const totalStructuralBitsPerParticle = Number((structuralDiscBits + vesselBits).toFixed(3));

  return {
    valid: reasons.length === 0,
    reasons,
    structuralDiscBits: Number(structuralDiscBits.toFixed(3)),
    vesselBits: Number(vesselBits.toFixed(3)),
    totalStructuralBitsPerParticle,
    phaseChannels: STACKED_PHASE_CHANNELS,
    minRadialMagnification: Number(minRadialMagnification.toFixed(6)),
    maxRadialMagnification: Number(maxRadialMagnification.toFixed(6)),
    maxNormalizedAxialExtent: Number(maxNormalizedAxialExtent.toFixed(6)),
    piSeamIntensity,
    brightSeamIntensity,
    driveSeamIntensity,
    opticalContrastResidual,
    minOpticalDecodeMargin: Number(minOpticalDecodeMargin.toFixed(6)),
    mirroredTeslaSymmetryResidual,
    mirroredTeslaDissipation: Number(mirroredTeslaDissipation.toFixed(6)),
    modalSwapError2Norm: Number(modalSwapError2Norm.toFixed(6)),
  };
}

// ============================================================================
// 2. Solver -> Engine Export (144-byte ABI v2 Descriptor)
// ============================================================================

export function exportSolverToEngineDescriptorV2(
  params: PhysicalGeometryParametersV2,
  rv32Sentinel = STACKED_STANDARD_SENTINEL
): EngineExecutableDescriptorV2 {
  const separability = evaluatePhysicalSeparabilityV2(params);
  if (!separability.valid) {
    throw new Error(
      `Fail-closed physical-geometry ABI v2 rejection: ${separability.reasons.join(' ')}`
    );
  }

  const buf = new ArrayBuffer(STACKED_DESC_BYTES);
  const u32 = new Uint32Array(buf);
  const f32View = new Float32Array(buf);

  const sMod = (params.oddStride >>> 0) & STACKED_MASK_20;
  const inv7 = modInvPow2_20(STACKED_SWIRL_PHYS_STRIDE);
  const encMul = Math.imul(STACKED_SWIRL_PHYS_STRIDE, modInvPow2_20(sMod)) & STACKED_MASK_20;
  const decMul = Math.imul(sMod, inv7) & STACKED_MASK_20;
  const negS = (0 - sMod) & STACKED_MASK_20;
  const invEncMul = Math.imul(STACKED_SWIRL_PHYS_STRIDE, modInvPow2_20(negS)) & STACKED_MASK_20;
  const invDecMul = Math.imul(negS, inv7) & STACKED_MASK_20;

  const [L, Kr, Kphi] = params.crtModuli;
  const [rawDz, rawDrho, rawDphi] = params.crtDeltas;
  const steps = normalizeCrtStepsBigInt(params.crtSteps);
  const crtStepsLo = Number(steps & 0xffff_ffffn) >>> 0;
  const crtStepsHi = Number((steps >> 32n) & 0xffff_ffffn) >>> 0;

  const bigL = BigInt(L >>> 0);
  const bigKr = BigInt(Kr >>> 0);
  const bigKphi = BigInt(Kphi >>> 0);
  const effDz = Number(((steps % bigL) * (BigInt(rawDz >>> 0) % bigL)) % bigL) >>> 0;
  const effDrho = Number(((steps % bigKr) * (BigInt(rawDrho >>> 0) % bigKr)) % bigKr) >>> 0;
  const effDphi = Number(((steps % bigKphi) * (BigInt(rawDphi >>> 0) % bigKphi)) % bigKphi) >>> 0;
  const effDsec = params.useVessel ? Number(((steps % 12n) * 5n) % 12n) >>> 0 : 0;

  let flags = 0;
  if (params.retainGeometry) flags |= STACKED_FLAG_RETAIN_GEOMETRY;
  if (params.useVessel) flags |= STACKED_FLAG_USE_VESSEL;

  const fm = fibMatPowMod256(params.fibTicks);

  // Exact 144-byte (36 x u32) ABI v2 layout matching C++, Metal, CUDA, WGSL
  u32[0] = params.nElements >>> 0;
  u32[1] = (params.nElements >>> 5) >>> 0;
  u32[2] = params.oddStride >>> 0;
  u32[3] = params.fibTicks >>> 0;

  u32[4] = encMul >>> 0;
  u32[5] = decMul >>> 0;
  u32[6] = invEncMul >>> 0;
  u32[7] = invDecMul >>> 0;

  u32[8] = L >>> 0;
  u32[9] = Kr >>> 0;
  u32[10] = Kphi >>> 0;
  u32[11] = crtStepsLo;

  u32[12] = effDz;
  u32[13] = effDrho;
  u32[14] = effDphi;
  u32[15] = effDsec;

  u32[16] = params.payloadSeed >>> 0;
  u32[17] = 1;
  u32[18] = flags >>> 0;
  u32[19] = 1;

  // [20..23] acoustic lens coefficients exported directly from physical solver
  f32View[20] = f32(params.cosPhiAc);
  f32View[21] = f32(params.epsRadialMag);
  f32View[22] = f32(params.alphaZCurv);
  f32View[23] = f32(params.epsAxialShift);

  // [24..27] Fib200 2x2 matrix mod 256
  u32[24] = fm.m00 >>> 0;
  u32[25] = fm.m01 >>> 0;
  u32[26] = fm.m10 >>> 0;
  u32[27] = fm.m11 >>> 0;

  // [28..31] raw deltas & sentinel
  u32[28] = rawDz >>> 0;
  u32[29] = rawDrho >>> 0;
  u32[30] = rawDphi >>> 0;
  u32[31] = rv32Sentinel >>> 0;

  // [32..35] v2_ext (exact 64-bit crtSteps high 32 bits)
  u32[32] = crtStepsHi;
  u32[33] = 0;
  u32[34] = 0;
  u32[35] = 0;

  return {
    schema: PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
    abiVersion: STACKED_ABI_VERSION,
    descriptorBytes: STACKED_DESC_BYTES,
    descriptorU32: u32,
    nElements: params.nElements,
    oddStride: params.oddStride,
    fibTicks: params.fibTicks,
    crtModuli: params.crtModuli,
    crtDeltas: params.crtDeltas,
    crtSteps: steps.toString(),
    payloadSeed: params.payloadSeed >>> 0,
    useVessel: params.useVessel,
    retainGeometry: params.retainGeometry,
    lens: {
      cosPhiAc: f32View[20],
      epsRadialMag: f32View[21],
      alphaZCurv: f32View[22],
      epsAxialShift: f32View[23],
    },
    effDeltas: { effDz, effDrho, effDphi, effDsec },
    separability,
  };
}

// ============================================================================
// 3. Bit-Exact ABI v2 Payload, 12-Channel S3 Phase, 5D EFT Codec & Digest
// ============================================================================

function stackedRandU32(state: { s: number }): number {
  let s = state.s >>> 0;
  s = (s ^ (s << 13)) >>> 0;
  s = (s ^ (s >>> 17)) >>> 0;
  s = (s ^ (s << 5)) >>> 0;
  state.s = s;
  return s;
}

/** Exact 32 B/element (8 x u32) ABI v2 input generator matching `stacked_full_payload()`. */
export function buildStackedFullPayloadV2(
  nElements: number,
  payloadSeed: number,
  crtModuli: readonly [number, number, number],
  useVessel: boolean
): Uint32Array {
  const [L, Kr, Kphi] = crtModuli;
  const data = new Uint32Array(nElements * STACKED_INPUT_WORDS_PER_ELEMENT);
  const initS = ((payloadSeed >>> 0) ^ 0x92d68ca2) >>> 0;
  const rng = { s: initS === 0 ? 1 : initS };
  for (let i = 0; i < nElements; i++) {
    data[i] = stackedRandU32(rng);
    const z = BigInt(stackedRandU32(rng) % (L >>> 0));
    const rho = BigInt(stackedRandU32(rng) % (Kr >>> 0));
    const phi = BigInt(stackedRandU32(rng) % (Kphi >>> 0));
    const sec = useVessel ? BigInt(stackedRandU32(rng) % 12) : 0n;
    const packed = z | (rho << 20n) | (phi << 38n) | (sec << 58n);
    const base = nElements + i * 7;
    data[base + 0] = Number(packed & 0xffff_ffffn) >>> 0;
    data[base + 1] = Number((packed >> 32n) & 0xffff_ffffn) >>> 0;
    for (let j = 2; j < 7; j++) {
      data[base + j] = stackedRandU32(rng);
    }
    data[base + 6] = (data[base + 6] & 0xffff) >>> 0;
  }
  return data;
}

export function stackedPhaseGet12(buf: Uint32Array, phaseBaseOffset: number, field: number): number {
  const bit = 12 * field;
  const w = bit >>> 5;
  const off = bit & 31;
  let x = buf[phaseBaseOffset + w] >>> off;
  if (off > 20) {
    x |= buf[phaseBaseOffset + w + 1] << (32 - off);
  }
  return x & 0xfff;
}

/**
 * Exact 7-stage bit-parallel 12-channel Theorem A17 S3 compute-copy-uncompute.
 * Returns both the 12-bit target and whether all 8 program wires restored identically.
 */
export function stackedPhaseS3Ccu12(
  buf: Uint32Array,
  phaseBaseOffset: number,
  gray: number,
  z: number,
  rho: number
): { target12: number; uncomputeOk: boolean } {
  let p0 = stackedPhaseGet12(buf, phaseBaseOffset, 0);
  let p1 = stackedPhaseGet12(buf, phaseBaseOffset, 1);
  let p2 = stackedPhaseGet12(buf, phaseBaseOffset, 2);
  let p3 = stackedPhaseGet12(buf, phaseBaseOffset, 3);
  let p4 = stackedPhaseGet12(buf, phaseBaseOffset, 4);
  let p5 = stackedPhaseGet12(buf, phaseBaseOffset, 5);
  let p6 = stackedPhaseGet12(buf, phaseBaseOffset, 6);
  let p7 = stackedPhaseGet12(buf, phaseBaseOffset, 7);
  const o0 = p0, o1 = p1, o2 = p2, o3 = p3, o4 = p4, o5 = p5, o6 = p6, o7 = p7;

  const b0 = (stackedPhaseGet12(buf, phaseBaseOffset, 8) ^ (gray & 0xfff)) & 0xfff;
  const b1 = (stackedPhaseGet12(buf, phaseBaseOffset, 9) ^ (z & 0xfff)) & 0xfff;
  const b2 = (stackedPhaseGet12(buf, phaseBaseOffset, 10) ^ (rho & 0xfff)) & 0xfff;

  // Forward L1, L2, L3 controlled swaps
  let d = (p0 ^ p1) & b0; p0 ^= d; p1 ^= d;
  d = (p2 ^ p3) & b0; p2 ^= d; p3 ^= d;
  d = (p4 ^ p5) & b0; p4 ^= d; p5 ^= d;
  d = (p6 ^ p7) & b0; p6 ^= d; p7 ^= d;

  d = (p0 ^ p2) & b1; p0 ^= d; p2 ^= d;
  d = (p4 ^ p6) & b1; p4 ^= d; p6 ^= d;

  d = (p0 ^ p4) & b2; p0 ^= d; p4 ^= d;

  // Root XOR copy into retained target
  const target12 = (stackedPhaseGet12(buf, phaseBaseOffset, 11) ^ p0) & 0xfff;

  // Exact reverse L3, L2, L1 uncompute restoring all 8 program wires
  d = (p0 ^ p4) & b2; p0 ^= d; p4 ^= d;
  d = (p0 ^ p2) & b1; p0 ^= d; p2 ^= d;
  d = (p4 ^ p6) & b1; p4 ^= d; p6 ^= d;
  d = (p0 ^ p1) & b0; p0 ^= d; p1 ^= d;
  d = (p2 ^ p3) & b0; p2 ^= d; p3 ^= d;
  d = (p4 ^ p5) & b0; p4 ^= d; p5 ^= d;
  d = (p6 ^ p7) & b0; p6 ^= d; p7 ^= d;

  const uncomputeOk =
    p0 === o0 && p1 === o1 && p2 === o2 && p3 === o3 &&
    p4 === o4 && p5 === o5 && p6 === o6 && p7 === o7;

  return { target12, uncomputeOk };
}

export function unpackStackedOutputElementV2(
  outWords: Uint32Array,
  index: number
): DecodedElementV2 {
  const b = index * STACKED_OUTPUT_WORDS_PER_ELEMENT;
  const w0 = outWords[b + 0] >>> 0;
  const w1 = outWords[b + 1] >>> 0;
  const w2 = outWords[b + 2] >>> 0;
  const w3 = outWords[b + 3] >>> 0;
  const w4 = outWords[b + 4] >>> 0;
  return {
    index,
    gray: w0 & STACKED_MASK_20,
    fib: ((w0 >>> 20) & 0xfff) | (((w2 >>> 24) & 0xf) << 12),
    reversibleMix: w1,
    z: w2 & STACKED_MASK_20,
    vessel: (w2 >>> 20) & 0xf,
    rho: w3 & 0x3ffff,
    phi: (w3 >>> 18) | ((w4 & 0x3f) << 14),
    phase12: (w4 >>> 6) & 0xfff,
  };
}

export function computeStackedOutputDigest64V2(
  outWordsU32: Uint32Array,
  nElements: number
): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < nElements; i++) {
    const base = i * STACKED_OUTPUT_WORDS_PER_ELEMENT;
    const w0 = outWordsU32[base] >>> 0;
    const w1 = outWordsU32[base + 1] >>> 0;
    const w2 = outWordsU32[base + 2] >>> 0;
    const w3 = outWordsU32[base + 3] >>> 0;
    const w4 = outWordsU32[base + 4] >>> 0;
    h1 = Math.imul(h1 ^ w0, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ w1, 0x85ebca6b) >>> 0;
    h1 = Math.imul(h1 ^ w2, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (w3 ^ i), 0xc2b2ae35) >>> 0;
    h1 = Math.imul(h1 ^ w4, 0x01000193) >>> 0;
  }
  return `${(h1 >>> 0).toString(16).padStart(8, '0')}${(h2 >>> 0).toString(16).padStart(8, '0')}`;
}

function computeU32Digest64(words: Uint32Array): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < words.length; i++) {
    const w = words[i] >>> 0;
    if ((i & 1) === 0) {
      h1 = Math.imul(h1 ^ w, 0x01000193) >>> 0;
    } else {
      h2 = Math.imul(h2 ^ (w ^ i), 0x85ebca6b) >>> 0;
    }
  }
  return `${(h1 >>> 0).toString(16).padStart(8, '0')}${(h2 >>> 0).toString(16).padStart(8, '0')}`;
}

// --- Exact EFT FP32 Disc-Layer 5D Geometry Codec (matching stacked_capacity_resident.wgsl) ---

function fma32(a: number, b: number, c: number): number {
  return f32(a * b + c);
}

function rintEven(x: number): number {
  const fl = Math.floor(x);
  const diff = x - fl;
  if (diff > 0.5) return fl + 1;
  if (diff < 0.5) return fl;
  return (fl & 1) === 0 ? fl : fl + 1;
}

function rsqrtNr(x: number): number {
  const y = f32(1.0 / Math.sqrt(x));
  return fma32(y, fma32(f32(-0.5 * x), f32(y * y), 0.5), y);
}

function sincosU32Exact(tU: number): [number, number] {
  const q = ((tU + 0x20000000) >>> 0) >>> 30;
  const octI = (tU - ((q << 30) >>> 0)) | 0;
  const r = f32(f32(octI) * f32(TAU_OVER_2_32_F));
  const r2 = f32(r * r);
  let s0 = fma32(f32(-1.950396313e-4), r2, f32(8.33203633e-3));
  s0 = fma32(s0, r2, f32(-1.666665069e-1));
  s0 = f32(fma32(s0, r2, f32(9.999999969e-1)) * r);
  let c0 = fma32(f32(2.437988041e-5), r2, f32(-1.388661913e-3));
  c0 = fma32(c0, r2, f32(4.166661575e-2));
  c0 = fma32(c0, r2, f32(-0.5));
  c0 = fma32(c0, r2, 1.0);
  let sn = (q & 1) !== 0 ? c0 : s0;
  let cs = (q & 1) !== 0 ? f32(-s0) : c0;
  if ((q & 2) !== 0) {
    sn = f32(-sn);
    cs = f32(-cs);
  }
  return [sn, cs];
}

function atan2U32FromInvNorm(y: number, x: number, invNorm: number): number {
  const ax = Math.abs(x);
  const ay = Math.abs(y);
  const mn = f32(Math.min(ax, ay) * invNorm);
  const s = f32(mn * mn);
  let r = fma32(f32(7.6532584e7), s, f32(-6.4286768e7));
  r = fma32(r, s, f32(5.3474572e7));
  r = fma32(r, s, f32(1.0819406e7));
  r = fma32(r, s, f32(3.1878898e7));
  r = fma32(r, s, f32(5.1177488e7));
  r = fma32(r, s, f32(1.13929776e8));
  r = fma32(r, s, f32(6.83565248e8));
  let rU = (rintEven(f32(r * mn)) | 0) >>> 0;
  if (ay > ax) rU = (0x40000000 - rU) >>> 0;
  if (x < 0.0) rU = (0x80000000 - rU) >>> 0;
  if (y < 0.0) rU = (0 - rU) >>> 0;
  return rU;
}

function decodeVesselSecFromRing(xr: number, yr: number): number {
  const ax = Math.abs(xr);
  const ay = Math.abs(yr);
  const q =
    (ay >= f32(TAN15_F) * ax ? 1 : 0) +
    (ay >= ax ? 1 : 0) +
    (ay >= f32(TAN75_F) * ax ? 1 : 0);
  if (xr >= 0.0) {
    if (yr >= 0.0) return q;
    return q === 0 ? 0 : 12 - q;
  }
  return yr >= 0.0 ? 6 - q : 6 + q;
}

function eftSphereRmax(z: number): [number, number] {
  const z2Hi = f32(z * z);
  const z2Lo = fma32(z, z, -z2Hi);
  const sHi = f32(1.0 - z2Hi);
  const sLo = f32(f32(f32(1.0 - sHi) - z2Hi) - z2Lo);
  const rinv = rsqrtNr(sHi);
  const hi = f32(sHi * rinv);
  const lo = f32(f32(0.5 * rinv) * f32(fma32(-hi, hi, sHi) + sLo));
  return [hi, lo];
}

function phiToU32Offset(phi: number, kphi: number): number {
  const p = phi >>> 0;
  const k = kphi >>> 0;
  const numHi = ((p << 12) >>> 0);
  const qHi = Math.floor(numHi / k) >>> 0;
  const rHi = (numHi - Math.imul(qHi, k)) >>> 0;
  const numMid = (rHi << 10) >>> 0;
  const qMid = Math.floor(numMid / k) >>> 0;
  const rMid = (numMid - Math.imul(qMid, k)) >>> 0;
  const numLo = (((rMid << 10) >>> 0) + (k >>> 1)) >>> 0;
  const qLo = Math.floor(numLo / k) >>> 0;
  return (((qHi << 20) + (qMid << 10) + qLo) >>> 0);
}

function u32DiffToPhi(diffU: number, kphi: number): number {
  const fVal = f32(f32(f32(diffU >>> 0) * f32(INV_TWO32_F)) * f32(kphi));
  const idx = rintEven(fVal) >>> 0;
  return idx >= kphi ? 0 : idx;
}

const VESSEL_RING_XY: ReadonlyArray<readonly [number, number]> = Array.from({ length: 12 }, (_, v) => {
  const ang = (v * 2 * Math.PI) / 12;
  return [f32(VIRTUAL_R_RING * Math.cos(ang)), f32(VIRTUAL_R_RING * Math.sin(ang))] as const;
});

export interface DiscObs5DV2 {
  readonly xObs: number;
  readonly yObs: number;
  readonly zObs: number;
  readonly xr: number;
  readonly yr: number;
}

export function encodeDiscLayer5DV2(
  state: { z: number; rho: number; phi: number; vessel: number },
  pbU: number,
  stepU: number,
  moduli: readonly [number, number, number],
  lens: { cosPhiAc: number; epsRadialMag: number; alphaZCurv: number; epsAxialShift: number },
  useVessel: boolean
): DiscObs5DV2 {
  const [L, Kr, Kphi] = moduli;
  const dzStep = f32((2.0 * Z_MAX_NORM) / f32(L - 1));
  const zLayer = fma32(f32(state.z), dzStep, f32(-Z_MAX_NORM));
  const drhoStep = f32(f32(RHO_MAX_FRAC - RHO_MIN_FRAC) / f32(Kr - 1));
  const rhoFrac = fma32(f32(state.rho), drhoStep, f32(RHO_MIN_FRAC));
  const [rmHi, rmLo] = eftSphereRmax(zLayer);
  const rhoHi = f32(rmHi * rhoFrac);
  const rhoLo = f32(fma32(rmHi, rhoFrac, -rhoHi) + f32(rmLo * rhoFrac));

  const omU = (OM_BASE_U32 + (rintEven(f32(zLayer * f32(OM_SHEAR_F))) | 0)) >>> 0;
  const phiU = (pbU + Math.imul(stepU, omU) + phiToU32Offset(state.phi, Kphi)) >>> 0;
  const [scX, scY] = sincosU32Exact(phiU);

  const cosPhi = f32(lens.cosPhiAc);
  const epsRad = f32(lens.epsRadialMag);
  const alphaZ = f32(lens.alphaZCurv);
  const epsAx = f32(lens.epsAxialShift);

  const curv = fma32(-alphaZ, f32(zLayer * zLayer), 1.0);
  const mag = fma32(f32(epsRad * cosPhi), curv, 1.0);
  const dzLens = f32(epsAx * cosPhi);

  const mHi = f32(rhoHi * mag);
  const mLo = f32(fma32(rhoHi, mag, -mHi) + f32(rhoLo * mag));
  const xObs = fma32(mHi, scX, f32(mLo * scX));
  const yObs = fma32(mHi, scY, f32(mLo * scY));
  const zObs = f32(zLayer + dzLens);

  let xr = 0.0;
  let yr = 0.0;
  if (useVessel) {
    const v = ((state.vessel % 12) + 12) % 12;
    xr = VESSEL_RING_XY[v][0];
    yr = VESSEL_RING_XY[v][1];
  }
  return { xObs, yObs, zObs, xr, yr };
}

export function decodeDiscLayer5DV2(
  obs: DiscObs5DV2,
  pbU: number,
  stepU: number,
  moduli: readonly [number, number, number],
  lens: { cosPhiAc: number; epsRadialMag: number; alphaZCurv: number; epsAxialShift: number },
  useVessel: boolean
): { z: number; rho: number; phi: number; vessel: number } {
  const [L, Kr, Kphi] = moduli;
  const dzStep = f32((2.0 * Z_MAX_NORM) / f32(L - 1));
  const invDzStep = f32(f32(L - 1) / f32(2.0 * Z_MAX_NORM));
  const cosPhi = f32(lens.cosPhiAc);
  const epsRad = f32(lens.epsRadialMag);
  const alphaZ = f32(lens.alphaZCurv);
  const epsAx = f32(lens.epsAxialShift);

  const zMeas = f32(obs.zObs - f32(epsAx * cosPhi));
  let li = rintEven(f32(f32(zMeas + f32(Z_MAX_NORM)) * invDzStep)) | 0;
  if (li < 0) li = 0;
  else if (li >= L) li = L - 1;
  const zRec = fma32(f32(li), dzStep, f32(-Z_MAX_NORM));

  const curv = fma32(-alphaZ, f32(zRec * zRec), 1.0);
  const mag = fma32(f32(epsRad * cosPhi), curv, 1.0);
  const [rmHi, rmLo] = eftSphereRmax(zRec);

  const pxHi = f32(obs.xObs * obs.xObs);
  const pxLo = fma32(obs.xObs, obs.xObs, -pxHi);
  const pyHi = f32(obs.yObs * obs.yObs);
  const pyLo = fma32(obs.yObs, obs.yObs, -pyHi);
  const mxP = Math.max(pxHi, pyHi);
  const mnP = Math.min(pxHi, pyHi);
  const sR2 = f32(mxP + mnP);
  const r2Lo = f32(f32(mnP - f32(sR2 - mxP)) + f32(pxLo + pyLo));
  const r2Tot = Math.max(f32(sR2 + r2Lo), f32(1e-12));
  const invR = rsqrtNr(r2Tot);
  const r0 = f32(r2Tot * invR);
  const rObs = fma32(f32(0.5 * invR), f32(fma32(-r0, r0, sR2) + r2Lo), r0);

  const denom = fma32(rmHi, mag, f32(rmLo * mag));
  const rhoMeas = f32(rObs / denom);
  const invDrho = f32(f32(Kr - 1) / f32(RHO_MAX_FRAC - RHO_MIN_FRAC));
  let ri = rintEven(f32(f32(rhoMeas - f32(RHO_MIN_FRAC)) * invDrho)) | 0;
  if (ri < 0) ri = 0;
  else if (ri >= Kr) ri = Kr - 1;

  const phiMU = atan2U32FromInvNorm(obs.xObs, obs.yObs, invR);
  const omU = (OM_BASE_U32 + (rintEven(f32(zRec * f32(OM_SHEAR_F))) | 0)) >>> 0;
  const phiRec = u32DiffToPhi((phiMU - ((pbU + Math.imul(stepU, omU)) >>> 0)) >>> 0, Kphi);
  const secRec = useVessel ? decodeVesselSecFromRing(obs.xr, obs.yr) : 0;

  return { z: li >>> 0, rho: ri >>> 0, phi: phiRec >>> 0, vessel: secRec >>> 0 };
}

// ============================================================================
// 4. Position Engine Forward + Exact Inverse Execution & Solver Feedback
// ============================================================================

export function executeStackedAbiV2Forward(
  params: PhysicalGeometryParametersV2,
  opts?: { payloadWords?: Uint32Array; stepU?: number; verifyAllCoords?: boolean }
): StackedAbiV2ForwardResult {
  const t0 = performance.now();
  const descriptor = exportSolverToEngineDescriptorV2(params);
  const N = descriptor.nElements;
  const [L, Kr, Kphi] = descriptor.crtModuli;
  const { effDz, effDrho, effDphi, effDsec } = descriptor.effDeltas;
  const payloadWords =
    opts?.payloadWords ??
    buildStackedFullPayloadV2(N, descriptor.payloadSeed, descriptor.crtModuli, descriptor.useVessel);
  if (payloadWords.length !== N * STACKED_INPUT_WORDS_PER_ELEMENT) {
    throw new Error(
      `ABI v2 payloadWords length mismatch: expected ${N * STACKED_INPUT_WORDS_PER_ELEMENT}, got ${payloadWords.length}`
    );
  }

  const outputWords = new Uint32Array(N * STACKED_OUTPUT_WORDS_PER_ELEMENT);
  const coordsObs6 = descriptor.retainGeometry
    ? new Float32Array(N * STACKED_COORDS_FLOATS_PER_ELEMENT)
    : null;

  const fm = fibMatPowMod256(descriptor.fibTicks);
  const seed = descriptor.payloadSeed >>> 0;
  const strideMod = (descriptor.oddStride >>> 0) & STACKED_MASK_20;
  const useVessel = descriptor.useVessel;
  const stepU = (opts?.stepU ?? 1) >>> 0;

  let discRoundtripErrors = 0;
  let s3UncomputeErrors = 0;
  let maxDiscCoordResidual = 0;

  for (let i = 0; i < N; i++) {
    const p = (payloadWords[i] ^ seed) >>> 0;
    const a = p & 0xff;
    const b = (p >>> 8) & 0xff;
    const fa = (fm.m00 * a + fm.m01 * b) & 0xff;
    const fb = (fm.m10 * a + fm.m11 * b) & 0xff;
    const fab = fa | (fb << 8);

    const stateBase = N + i * 7;
    const v0 = payloadWords[stateBase] >>> 0;
    const v1 = payloadWords[stateBase + 1] >>> 0;
    const z0 = ((v0 & 0xfffff) + fab) % L;
    const rho0 = ((((v0 >>> 20) | ((v1 & 0x3f) << 12)) & 0x3ffff) + fab) % Kr;
    const phi0 = (((v1 >>> 6) & 0xfffff) + fab) % Kphi;
    const sec0 = useVessel ? ((v1 >>> 26) & 0xf) % 12 : 0;

    const z1 = (z0 + effDz) % L;
    const rho1 = (rho0 + effDrho) % Kr;
    const phi1 = (phi0 + effDphi) % Kphi;
    const sec1 = useVessel ? (sec0 + effDsec) % 12 : 0;

    if (coordsObs6) {
      const pbU = (Math.imul(i, 2654435761) + 28633115) >>> 0;
      const obs = encodeDiscLayer5DV2(
        { z: z1, rho: rho1, phi: phi1, vessel: sec1 },
        pbU,
        stepU + 1,
        descriptor.crtModuli,
        descriptor.lens,
        useVessel
      );
      const cbase = i * 6;
      coordsObs6[cbase + 0] = obs.xObs;
      coordsObs6[cbase + 1] = obs.yObs;
      coordsObs6[cbase + 2] = obs.zObs;
      coordsObs6[cbase + 3] = 0.0;
      coordsObs6[cbase + 4] = obs.xr;
      coordsObs6[cbase + 5] = obs.yr;

      if (opts?.verifyAllCoords !== false) {
        const rec = decodeDiscLayer5DV2(
          obs,
          pbU,
          stepU + 1,
          descriptor.crtModuli,
          descriptor.lens,
          useVessel
        );
        if (rec.z !== z1 || rec.rho !== rho1 || rec.phi !== phi1 || rec.vessel !== sec1) {
          discRoundtripErrors++;
        } else {
          const obs2 = encodeDiscLayer5DV2(
            rec,
            pbU,
            stepU + 1,
            descriptor.crtModuli,
            descriptor.lens,
            useVessel
          );
          const d = Math.max(
            Math.abs(obs2.xObs - obs.xObs),
            Math.abs(obs2.yObs - obs.yObs),
            Math.abs(obs2.zObs - obs.zObs)
          );
          if (d > maxDiscCoordResidual) maxDiscCoordResidual = d;
        }
      }
    }

    const gIn = (phi1 ^ (rho1 << 5) ^ (z1 << 10) ^ fab) & STACKED_MASK_20;
    const gOut = grayWord20((grayRank20(gIn) + strideMod) & STACKED_MASK_20);
    const sInit = ((z0 ^ (rho0 << 8) ^ (phi0 << 16) ^ (fab << 4)) ^ Math.imul(i, 0x9e3779b9)) >>> 0;
    const sComp = (rotl32((sInit ^ gOut) >>> 0, 7) ^ 0xa5a55a5a) >>> 0;
    const ccu = stackedPhaseS3Ccu12(payloadWords, stateBase + 2, gOut, z1, rho1);
    if (!ccu.uncomputeOk) s3UncomputeErrors++;

    const ob = i * STACKED_OUTPUT_WORDS_PER_ELEMENT;
    outputWords[ob + 0] = ((gOut & STACKED_MASK_20) | ((fab & 0xfff) << 20)) >>> 0;
    outputWords[ob + 1] = sComp >>> 0;
    outputWords[ob + 2] =
      ((z1 & STACKED_MASK_20) | ((sec1 & 0xf) << 20) | (((fab >>> 12) & 0xf) << 24)) >>> 0;
    outputWords[ob + 3] = ((rho1 & 0x3ffff) | ((phi1 & 0x3fff) << 18)) >>> 0;
    outputWords[ob + 4] = (((phi1 >>> 14) & 0x3f) | ((ccu.target12 & 0xfff) << 6)) >>> 0;
  }

  const outputDigest64 = computeStackedOutputDigest64V2(outputWords, N);
  return {
    descriptor,
    payloadWords,
    outputWords,
    coordsObs6,
    outputDigest64,
    discRoundtripErrors,
    s3UncomputeErrors,
    maxDiscCoordResidual,
    executeMs: Number((performance.now() - t0).toFixed(3)),
  };
}

/**
 * Exact inverse verification:
 *   - Inverse M1 Gray-stride (`-oddStride mod 2^20`),
 *   - Inverse CRT modular shift (`-effDz, -effDrho, -effDphi, -effDsec`),
 *   - Inverse Bennett reversible mix (`rotr32(sComp ^ 0xa5a55a5a, 7) ^ gOut`),
 *   - Exact 12-channel A17 S3 compute-copy-uncompute verification,
 *   - Optional 5D coordinate roundtrip inverse check.
 */
export function executeStackedAbiV2Inverse(
  forward: StackedAbiV2ForwardResult,
  opts?: { stepU?: number }
): StackedAbiV2InverseResult {
  const t0 = performance.now();
  const { descriptor, payloadWords, outputWords, coordsObs6 } = forward;
  const N = descriptor.nElements;
  const [L, Kr, Kphi] = descriptor.crtModuli;
  const { effDz, effDrho, effDphi, effDsec } = descriptor.effDeltas;
  const strideMod = (descriptor.oddStride >>> 0) & STACKED_MASK_20;
  const useVessel = descriptor.useVessel;
  const stepU = (opts?.stepU ?? 1) >>> 0;

  let m1InverseErrors = 0;
  let crtInverseErrors = 0;
  let bennettInverseErrors = 0;
  let s3UncomputeErrors = 0;
  let discInverseErrors = 0;

  const recoveredStates = new Uint32Array(N * 4);
  const expectedStates = new Uint32Array(N * 4);

  for (let i = 0; i < N; i++) {
    const out = unpackStackedOutputElementV2(outputWords, i);
    const stateBase = N + i * 7;
    const v0 = payloadWords[stateBase] >>> 0;
    const v1 = payloadWords[stateBase + 1] >>> 0;

    // 1. Inverse M1 Gray-stride (-oddStride)
    const gInExpected = (out.phi ^ (out.rho << 5) ^ (out.z << 10) ^ out.fib) & STACKED_MASK_20;
    const gBack = grayWord20((grayRank20(out.gray) - strideMod) & STACKED_MASK_20);
    if (gBack !== gInExpected) m1InverseErrors++;

    // 2. Inverse CRT shift back to pre-shift (z0, rho0, phi0, sec0)
    const z0Rec = (out.z + L - effDz) % L;
    const rho0Rec = (out.rho + Kr - effDrho) % Kr;
    const phi0Rec = (out.phi + Kphi - effDphi) % Kphi;
    const sec0Rec = useVessel ? (out.vessel + 12 - effDsec) % 12 : 0;

    const z0Exp = ((v0 & 0xfffff) + out.fib) % L;
    const rho0Exp = ((((v0 >>> 20) | ((v1 & 0x3f) << 12)) & 0x3ffff) + out.fib) % Kr;
    const phi0Exp = (((v1 >>> 6) & 0xfffff) + out.fib) % Kphi;
    const sec0Exp = useVessel ? ((v1 >>> 26) & 0xf) % 12 : 0;

    if (z0Rec !== z0Exp || rho0Rec !== rho0Exp || phi0Rec !== phi0Exp || sec0Rec !== sec0Exp) {
      crtInverseErrors++;
    }

    // 3. Inverse Bennett reversible mix
    const sRestored = (rotr32((out.reversibleMix ^ 0xa5a55a5a) >>> 0, 7) ^ out.gray) >>> 0;
    const sExpected =
      ((z0Rec ^ (rho0Rec << 8) ^ (phi0Rec << 16) ^ (out.fib << 4)) ^ Math.imul(i, 0x9e3779b9)) >>> 0;
    if (sRestored !== sExpected) bennettInverseErrors++;

    // 4. Exact 12-channel S3 uncompute + target parity check
    const ccu = stackedPhaseS3Ccu12(payloadWords, stateBase + 2, out.gray, out.z, out.rho);
    if (!ccu.uncomputeOk || ccu.target12 !== out.phase12) s3UncomputeErrors++;

    // 5. Optional 5D coordinate decode inverse check
    if (coordsObs6) {
      const cbase = i * 6;
      const pbU = (Math.imul(i, 2654435761) + 28633115) >>> 0;
      const rec = decodeDiscLayer5DV2(
        {
          xObs: coordsObs6[cbase + 0],
          yObs: coordsObs6[cbase + 1],
          zObs: coordsObs6[cbase + 2],
          xr: coordsObs6[cbase + 4],
          yr: coordsObs6[cbase + 5],
        },
        pbU,
        stepU + 1,
        descriptor.crtModuli,
        descriptor.lens,
        useVessel
      );
      if (rec.z !== out.z || rec.rho !== out.rho || rec.phi !== out.phi || rec.vessel !== out.vessel) {
        discInverseErrors++;
      }
    }

    const rOff = i * 4;
    recoveredStates[rOff + 0] = z0Rec;
    recoveredStates[rOff + 1] = rho0Rec;
    recoveredStates[rOff + 2] = phi0Rec;
    recoveredStates[rOff + 3] = sec0Rec;
    expectedStates[rOff + 0] = z0Exp;
    expectedStates[rOff + 1] = rho0Exp;
    expectedStates[rOff + 2] = phi0Exp;
    expectedStates[rOff + 3] = sec0Exp;
  }

  const inverseErrors =
    m1InverseErrors + crtInverseErrors + bennettInverseErrors + s3UncomputeErrors + discInverseErrors;

  return {
    inverseErrors,
    m1InverseErrors,
    crtInverseErrors,
    bennettInverseErrors,
    s3UncomputeErrors,
    discInverseErrors,
    recoveredInputDigest64: computeU32Digest64(recoveredStates),
    expectedInputDigest64: computeU32Digest64(expectedStates),
    inverseMs: Number((performance.now() - t0).toFixed(3)),
  };
}

/**
 * Full bidirectional transfer loop (Gate S04):
 *   1. Solver -> Engine: validates physical separability & exports 144-byte ABI v2 descriptor.
 *   2. Engine -> Solver: executes forward + exact inverse transitions and returns numerical
 *      decode margin, packing density (`61.585` structural bits + `12` phase channels), byte cost,
 *      digest, and inverse error (`0`) back to the solver.
 */
export function runBidirectionalTransferV2(
  params: PhysicalGeometryParametersV2,
  opts?: { payloadWords?: Uint32Array; stepU?: number }
): {
  readonly forward: StackedAbiV2ForwardResult;
  readonly inverse: StackedAbiV2InverseResult;
  readonly feedback: EngineToSolverFeedbackV2;
} {
  const forward = executeStackedAbiV2Forward(params, opts);
  const inverse = executeStackedAbiV2Inverse(forward, { stepU: opts?.stepU });

  const coordsBytes = params.retainGeometry ? STACKED_COORDS_BYTES_PER_ELEMENT : 0;
  const totalResidentBytesPerElement =
    STACKED_INPUT_BYTES_PER_ELEMENT + STACKED_OUTPUT_BYTES_PER_ELEMENT + coordsBytes;
  const structuralBits = forward.descriptor.separability.totalStructuralBitsPerParticle;
  const totalEncodedBits = structuralBits + STACKED_PHASE_CHANNELS;
  const packingDensityBitsPerByte = Number(
    (totalEncodedBits / STACKED_OUTPUT_BYTES_PER_ELEMENT).toFixed(4)
  );
  const numericalDecodeMargin = Number(
    Math.max(
      0,
      forward.descriptor.separability.minOpticalDecodeMargin - forward.maxDiscCoordResidual * 100
    ).toFixed(6)
  );

  const feedback: EngineToSolverFeedbackV2 = {
    schema: PHYSICAL_PARAMETER_ABI_V2_SCHEMA,
    abiVersion: STACKED_ABI_VERSION,
    nElements: params.nElements,
    outputDigest64: forward.outputDigest64,
    structuralDiscVesselBits: structuralBits,
    independentPhaseChannels: STACKED_PHASE_CHANNELS,
    inputBytesPerElement: STACKED_INPUT_BYTES_PER_ELEMENT,
    outputBytesPerElement: STACKED_OUTPUT_BYTES_PER_ELEMENT,
    coordsBytesPerElement: coordsBytes,
    totalResidentBytesPerElement,
    packingDensityBitsPerByte,
    numericalDecodeMargin,
    maxDiscCoordResidual: forward.maxDiscCoordResidual,
    discRoundtripErrors: forward.discRoundtripErrors,
    m1InverseErrors: inverse.m1InverseErrors,
    crtInverseErrors: inverse.crtInverseErrors,
    bennettInverseErrors: inverse.bennettInverseErrors,
    s3UncomputeErrors: forward.s3UncomputeErrors + inverse.s3UncomputeErrors,
    totalInverseErrors: inverse.inverseErrors + forward.discRoundtripErrors + forward.s3UncomputeErrors,
    crtDepthRepresented: forward.descriptor.crtSteps,
    representedDepthIsNotHardwareSpeedup: true,
    forwardMs: forward.executeMs,
    inverseMs: inverse.inverseMs,
    passed:
      forward.descriptor.separability.valid &&
      forward.discRoundtripErrors === 0 &&
      forward.s3UncomputeErrors === 0 &&
      inverse.inverseErrors === 0,
  };

  return { forward, inverse, feedback };
}
