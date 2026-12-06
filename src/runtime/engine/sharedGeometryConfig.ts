/**
 * Aquarius Group 026 — Shared Geometry, Acoustic Lens & Cross-Medium Quotient Configuration
 * (`runtime/src/sharedGeometryConfig.ts`)
 *
 * Zero Node.js built-in imports: executes identically in Node.js, browser WebGPU,
 * Web Workers, and the 3D visualizer.
 *
 * Unifies the canonical geometry & theorem parameters across:
 *   - `runtime/fixtures/geometry/tables_manifest.json` (Pass D / G / H virtual vessel ring R_ring = 8.4)
 *   - `runtime/fixtures/disc-layer-015/disc_layer_phase_abi.v1.json` (57b disc-layer + 100-domain prime carriers)
 *   - `receipts/SIM-POSITION-LOOP-016.json` ({3, 5, 7} 105-state equatorial CRT transfer loop)
 *   - `paper/lean/Aquarius/SapphireFormFactors.lean` Theorem A18(c) (72-state sapphire ray & quotient spine)
 *   - `data/s19_3_micro_s3_network.json` (2,048/2,048 deterministic A17 7-stage S_3 compute-copy-uncompute)
 *   - `runtime/src/stackedNativeService.ts` & `runtime/src/aquariusCompiler.ts` & `runtime/src/guestResidentBridge.ts`
 *
 * Strictly distinguishes:
 *   - Physical model / simulated 300 K sapphire-fluid parameters (`simulated_300K_in_silico`)
 *   - Digital GPU / host execution costs (`measured-host-silicon`)
 *   - Represented logical CRT depth (`10^15`) vs native-relative hardware speedup
 */

export const SHARED_GEOMETRY_CONFIG_SCHEMA = "aquarius.shared-geometry-config.v1" as const;

export type SharedGeometryProfileId =
  | "stacked-v2-highline-20b"
  | "disc-layer-abi-v1-57b"
  | "sim-position-loop-105"
  | "sapphire-s3-a17-72";

export const DEFAULT_SHARED_GEOMETRY_PROFILE_ID: SharedGeometryProfileId =
  "stacked-v2-highline-20b";

export interface AcousticLensParams {
  /** Acoustic stroboscopic lock cosine `cos(phi_ac)` (default `0.8660254` = cos(30 deg)). */
  readonly cosPhiAc: number;
  /** Radial magnification perturbation epsilon (default `0.015` highline; `0.018` disc-layer ABI v1). */
  readonly epsRadialMag: number;
  /** Axial curvature coupling `alpha_z_curv` (default `0.12`). */
  readonly alphaZCurv: number;
  /** Axial shift perturbation `eps_axial_shift` (default `0.002` highline; `0.012` disc-layer ABI v1). */
  readonly epsAxialShift: number;
  /** Calibrated stroboscopic lock phase in radians. */
  readonly stroboscopicLockPhaseRad: number;
}

export interface SapphirePhysicalQuotientAnchor {
  readonly material: "alpha-Al2O3 (c-plane, trigonal 3bar-m)";
  readonly fluid: "pentane" | "water";
  readonly cavityRadiusUm: number;
  readonly sleRingRadiusUm: number;
  readonly probeWavelengthNm: 532;
  readonly rayTopologicalStatesPerLambda: 72;
  readonly s3DeterministicCases: 2048;
  readonly s3EnsembleCycles300K: 409600;
  readonly physicalCostRegime: "simulated_300K_in_silico";
  readonly wetBenchFabricated: false;
}

export interface AquariusSharedGeometryConfig {
  readonly schema: typeof SHARED_GEOMETRY_CONFIG_SCHEMA;
  readonly profileId: SharedGeometryProfileId;
  readonly numericId: 0 | 1 | 2 | 3;
  readonly label: string;
  readonly provenance: readonly string[];
  readonly crtModuli: readonly [number, number, number];
  readonly crtDeltas: readonly [number, number, number];
  readonly useVessel: boolean;
  readonly vesselCount: 12;
  readonly vesselRingRadiusVirtual: number;
  readonly discStateAlphabetBitsPerParticle: number;
  readonly independentPhaseChannels: 12;
  readonly domainCarrierPrimes: readonly number[];
  readonly acousticLens: AcousticLensParams;
  readonly sapphirePhysicalAnchor: SapphirePhysicalQuotientAnchor;
  readonly digitalCostRegime: "measured-host-silicon";
  readonly logicalDepthIsNotHardwareSpeedup: true;
  readonly unrelatedRatiosMultiplied: false;
}

function calcAlphabetBits(moduli: readonly [number, number, number], useVessel: boolean): number {
  return Number(
    (
      Math.log2(moduli[0]) +
      Math.log2(moduli[1]) +
      Math.log2(moduli[2]) +
      (useVessel ? Math.log2(12) : 0)
    ).toFixed(6)
  );
}

export const DEFAULT_ACOUSTIC_LENS_HIGHLINE: AcousticLensParams = Object.freeze({
  cosPhiAc: 0.8660254,
  epsRadialMag: 0.015,
  alphaZCurv: 0.12,
  epsAxialShift: 0.002,
  stroboscopicLockPhaseRad: Math.PI / 6,
});

export const SHARED_GEOMETRY_PROFILES: Readonly<
  Record<SharedGeometryProfileId, AquariusSharedGeometryConfig>
> = Object.freeze({
  "stacked-v2-highline-20b": Object.freeze({
    schema: SHARED_GEOMETRY_CONFIG_SCHEMA,
    profileId: "stacked-v2-highline-20b",
    numericId: 0,
    label: "Stacked-Capacity ABI v2 Highline (20/18/20+12 vessel + 12ch A17 phase)",
    provenance: Object.freeze([
      "runtime/kernels/common/stacked_capacity_abi.h",
      "runtime/fixtures/geometry/tables_manifest.json",
      "receipts/DISC-LAYER-DEPTH-021.json",
      "receipts/STACKED-METAL-FUSED-022.json",
      "receipts/STACKED-CUDA-V2-023.json",
    ]),
    crtModuli: Object.freeze([1_048_571, 262_139, 1_048_573] as const),
    crtDeltas: Object.freeze([17, 29, 43] as const),
    useVessel: true,
    vesselCount: 12,
    vesselRingRadiusVirtual: 8.4,
    discStateAlphabetBitsPerParticle: calcAlphabetBits([1_048_571, 262_139, 1_048_573], true),
    independentPhaseChannels: 12,
    domainCarrierPrimes: Object.freeze([3, 5, 7, 11, 13]),
    acousticLens: DEFAULT_ACOUSTIC_LENS_HIGHLINE,
    sapphirePhysicalAnchor: Object.freeze({
      material: "alpha-Al2O3 (c-plane, trigonal 3bar-m)",
      fluid: "pentane",
      cavityRadiusUm: 100.0,
      sleRingRadiusUm: 850.0,
      probeWavelengthNm: 532,
      rayTopologicalStatesPerLambda: 72,
      s3DeterministicCases: 2048,
      s3EnsembleCycles300K: 409600,
      physicalCostRegime: "simulated_300K_in_silico",
      wetBenchFabricated: false,
    }),
    digitalCostRegime: "measured-host-silicon",
    logicalDepthIsNotHardwareSpeedup: true,
    unrelatedRatiosMultiplied: false,
  }),

  "disc-layer-abi-v1-57b": Object.freeze({
    schema: SHARED_GEOMETRY_CONFIG_SCHEMA,
    profileId: "disc-layer-abi-v1-57b",
    numericId: 1,
    label: "Disc-Layer Phase ABI v1 (524287 x 262139 x 1048573 + 100-domain prime carriers)",
    provenance: Object.freeze([
      "runtime/fixtures/disc-layer-015/disc_layer_phase_abi.v1.json",
      "runtime/src/discLayerOptics.ts",
      "runtime/src/physicalProjection.ts",
    ]),
    crtModuli: Object.freeze([524_287, 262_139, 1_048_573] as const),
    crtDeltas: Object.freeze([17, 29, 43] as const),
    useVessel: true,
    vesselCount: 12,
    vesselRingRadiusVirtual: 8.4,
    discStateAlphabetBitsPerParticle: calcAlphabetBits([524_287, 262_139, 1_048_573], true),
    independentPhaseChannels: 12,
    domainCarrierPrimes: Object.freeze([3, 5, 7, 11, 13]),
    acousticLens: Object.freeze({
      cosPhiAc: Math.fround(Math.cos(0.35)),
      epsRadialMag: 0.018,
      alphaZCurv: 0.12,
      epsAxialShift: 0.012,
      stroboscopicLockPhaseRad: 0.35,
    }),
    sapphirePhysicalAnchor: Object.freeze({
      material: "alpha-Al2O3 (c-plane, trigonal 3bar-m)",
      fluid: "pentane",
      cavityRadiusUm: 100.0,
      sleRingRadiusUm: 850.0,
      probeWavelengthNm: 532,
      rayTopologicalStatesPerLambda: 72,
      s3DeterministicCases: 2048,
      s3EnsembleCycles300K: 409600,
      physicalCostRegime: "simulated_300K_in_silico",
      wetBenchFabricated: false,
    }),
    digitalCostRegime: "measured-host-silicon",
    logicalDepthIsNotHardwareSpeedup: true,
    unrelatedRatiosMultiplied: false,
  }),

  "sim-position-loop-105": Object.freeze({
    schema: SHARED_GEOMETRY_CONFIG_SCHEMA,
    profileId: "sim-position-loop-105",
    numericId: 2,
    label: "SIM-POSITION-LOOP-016 Bidirectional Transfer Anchor ({3, 5, 7} CRT = 105 states)",
    provenance: Object.freeze([
      "SIM-POSITION-LOOP-016.md",
      "receipts/SIM-POSITION-LOOP-016.json",
      "runtime/src/discLayerOptics.ts",
    ]),
    crtModuli: Object.freeze([3, 5, 7] as const),
    crtDeltas: Object.freeze([1, 2, 3] as const),
    useVessel: false,
    vesselCount: 12,
    vesselRingRadiusVirtual: 8.4,
    discStateAlphabetBitsPerParticle: calcAlphabetBits([3, 5, 7], false),
    independentPhaseChannels: 12,
    domainCarrierPrimes: Object.freeze([3, 5, 7]),
    acousticLens: DEFAULT_ACOUSTIC_LENS_HIGHLINE,
    sapphirePhysicalAnchor: Object.freeze({
      material: "alpha-Al2O3 (c-plane, trigonal 3bar-m)",
      fluid: "pentane",
      cavityRadiusUm: 100.0,
      sleRingRadiusUm: 850.0,
      probeWavelengthNm: 532,
      rayTopologicalStatesPerLambda: 72,
      s3DeterministicCases: 2048,
      s3EnsembleCycles300K: 409600,
      physicalCostRegime: "simulated_300K_in_silico",
      wetBenchFabricated: false,
    }),
    digitalCostRegime: "measured-host-silicon",
    logicalDepthIsNotHardwareSpeedup: true,
    unrelatedRatiosMultiplied: false,
  }),

  "sapphire-s3-a17-72": Object.freeze({
    schema: SHARED_GEOMETRY_CONFIG_SCHEMA,
    profileId: "sapphire-s3-a17-72",
    numericId: 3,
    label: "Theorem A17/A18(c) Sapphire S_3 12-Mode Common-Clock & 72-Ray Shadow Core",
    provenance: Object.freeze([
      "paper/lean/Aquarius/SapphireFormFactors.lean#A18_cross_medium_transfer",
      "aquarius-prototype-design/UNIFIED-FORM-FACTORS.md",
      "aquarius-prototype-design/data/s19_3_micro_s3_network.json",
      "aquarius-prototype-design/data/sapphire_shadow_unifier.json",
    ]),
    crtModuli: Object.freeze([1_048_571, 262_139, 1_048_573] as const),
    crtDeltas: Object.freeze([17, 29, 43] as const),
    useVessel: true,
    vesselCount: 12,
    vesselRingRadiusVirtual: 8.4,
    discStateAlphabetBitsPerParticle: calcAlphabetBits([1_048_571, 262_139, 1_048_573], true),
    independentPhaseChannels: 12,
    domainCarrierPrimes: Object.freeze([3, 5, 7, 11, 13]),
    acousticLens: DEFAULT_ACOUSTIC_LENS_HIGHLINE,
    sapphirePhysicalAnchor: Object.freeze({
      material: "alpha-Al2O3 (c-plane, trigonal 3bar-m)",
      fluid: "pentane",
      cavityRadiusUm: 10.0,
      sleRingRadiusUm: 85.0,
      probeWavelengthNm: 532,
      rayTopologicalStatesPerLambda: 72,
      s3DeterministicCases: 2048,
      s3EnsembleCycles300K: 409600,
      physicalCostRegime: "simulated_300K_in_silico",
      wetBenchFabricated: false,
    }),
    digitalCostRegime: "measured-host-silicon",
    logicalDepthIsNotHardwareSpeedup: true,
    unrelatedRatiosMultiplied: false,
  }),
});

export function sharedGeometryProfileIdFromNumeric(id: number): SharedGeometryProfileId {
  switch (id >>> 0) {
    case 0:
      return "stacked-v2-highline-20b";
    case 1:
      return "disc-layer-abi-v1-57b";
    case 2:
      return "sim-position-loop-105";
    case 3:
      return "sapphire-s3-a17-72";
    default:
      throw new RangeError(
        `Unknown shared geometry profile numericId ${String(id)} (expected 0..3)`
      );
  }
}

export function sharedGeometryNumericId(profileId: SharedGeometryProfileId): 0 | 1 | 2 | 3 {
  return SHARED_GEOMETRY_PROFILES[profileId].numericId;
}

export interface SharedGeometryOverrides {
  readonly crtModuli?: readonly [number, number, number];
  readonly crtDeltas?: readonly [number, number, number];
  readonly useVessel?: boolean;
  readonly acousticLens?: Partial<AcousticLensParams>;
}

/**
 * Resolve a concrete `AquariusSharedGeometryConfig` from a profile ID, numeric ID,
 * or full config object, optionally applying validated overrides.
 */
export function resolveSharedGeometryConfig(
  profileOrId?: SharedGeometryProfileId | number | AquariusSharedGeometryConfig,
  overrides?: SharedGeometryOverrides
): AquariusSharedGeometryConfig {
  let base: AquariusSharedGeometryConfig;
  if (profileOrId === undefined) {
    base = SHARED_GEOMETRY_PROFILES[DEFAULT_SHARED_GEOMETRY_PROFILE_ID];
  } else if (typeof profileOrId === "number") {
    base = SHARED_GEOMETRY_PROFILES[sharedGeometryProfileIdFromNumeric(profileOrId)];
  } else if (typeof profileOrId === "string") {
    const found = SHARED_GEOMETRY_PROFILES[profileOrId];
    if (!found) {
      throw new RangeError(`Unknown shared geometry profile "${profileOrId}"`);
    }
    base = found;
  } else {
    base = profileOrId;
  }

  if (!overrides) return base;

  const crtModuli = overrides.crtModuli ?? base.crtModuli;
  const crtDeltas = overrides.crtDeltas ?? base.crtDeltas;
  const useVessel = overrides.useVessel !== undefined ? Boolean(overrides.useVessel) : base.useVessel;
  const acousticLens: AcousticLensParams = overrides.acousticLens
    ? {
        cosPhiAc: overrides.acousticLens.cosPhiAc ?? base.acousticLens.cosPhiAc,
        epsRadialMag: overrides.acousticLens.epsRadialMag ?? base.acousticLens.epsRadialMag,
        alphaZCurv: overrides.acousticLens.alphaZCurv ?? base.acousticLens.alphaZCurv,
        epsAxialShift: overrides.acousticLens.epsAxialShift ?? base.acousticLens.epsAxialShift,
        stroboscopicLockPhaseRad:
          overrides.acousticLens.stroboscopicLockPhaseRad ??
          base.acousticLens.stroboscopicLockPhaseRad,
      }
    : base.acousticLens;

  return {
    ...base,
    crtModuli: [crtModuli[0], crtModuli[1], crtModuli[2]],
    crtDeltas: [crtDeltas[0], crtDeltas[1], crtDeltas[2]],
    useVessel,
    discStateAlphabetBitsPerParticle: calcAlphabetBits(crtModuli, useVessel),
    acousticLens,
  };
}

/**
 * Merge a parsed `runtime/fixtures/disc-layer-015/disc_layer_phase_abi.v1.json` document
 * directly into a live `AquariusSharedGeometryConfig` without duplicating physical schemas.
 */
export function mergeDiscLayerAbiJsonIntoGeometryConfig(
  rawAbi: Record<string, any>,
  baseProfile: SharedGeometryProfileId = "disc-layer-abi-v1-57b"
): AquariusSharedGeometryConfig {
  const base = SHARED_GEOMETRY_PROFILES[baseProfile];
  const pg = rawAbi?.phase_domains_prime_grouping?.prime_groups;
  const lens = rawAbi?.acoustic_lens_drive;
  const cav = rawAbi?.cavity_geometry;

  const rawModuli = Array.isArray(pg?.single_particle_coprime_moduli)
    ? pg.single_particle_coprime_moduli
    : null;
  const crtModuli: readonly [number, number, number] =
    rawModuli && rawModuli.length === 3
      ? [Number(rawModuli[0]) >>> 0, Number(rawModuli[1]) >>> 0, Number(rawModuli[2]) >>> 0]
      : base.crtModuli;

  const lockRad =
    typeof lens?.stroboscopic_phase_lock_rad === "number"
      ? lens.stroboscopic_phase_lock_rad
      : base.acousticLens.stroboscopicLockPhaseRad;

  const acousticLens: AcousticLensParams = {
    cosPhiAc: Math.fround(Math.cos(lockRad)),
    epsRadialMag:
      typeof lens?.radial_magnification_epsilon === "number"
        ? Math.fround(lens.radial_magnification_epsilon)
        : base.acousticLens.epsRadialMag,
    alphaZCurv: base.acousticLens.alphaZCurv,
    epsAxialShift:
      typeof lens?.axial_shift_norm === "number"
        ? Math.fround(lens.axial_shift_norm)
        : base.acousticLens.epsAxialShift,
    stroboscopicLockPhaseRad: lockRad,
  };

  const carrierPrimes = Array.isArray(pg?.domain_carrier_primes)
    ? pg.domain_carrier_primes.map((p: unknown) => Number(p) >>> 0)
    : [...base.domainCarrierPrimes];

  return {
    ...base,
    crtModuli,
    discStateAlphabetBitsPerParticle: calcAlphabetBits(crtModuli, base.useVessel),
    domainCarrierPrimes: carrierPrimes,
    acousticLens,
    sapphirePhysicalAnchor: {
      ...base.sapphirePhysicalAnchor,
      cavityRadiusUm:
        typeof cav?.radius_um === "number" ? cav.radius_um : base.sapphirePhysicalAnchor.cavityRadiusUm,
    },
  };
}
