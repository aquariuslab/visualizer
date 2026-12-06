/**
 * Aquarius Substrate-First Contract — Deterministic Capacity & Budget Math
 * (`runtime/src/substrateCapacityContract.ts`)
 *
 * Pure, deterministic, zero-Node-dependency contract shared across:
 *   - `aquarius-engine/runtime/src/contract.ts`
 *   - `computer.aquariuslab.org` (`particleSubstrateManager.ts`, `unifiedComputerBridge.ts`, UI strip)
 *   - `visualizer.aquariuslab.org` (`PrototypeLiveMachine.ts`, `viewerRuntimeBinding.ts`, HUD)
 *
 * Core Invariants:
 *   1. Strictly separates real active/maximum particle-backed RAM (`activeGuestRamBytes` /
 *      `maxGuestRamBytes`, honoring Shannon entropy at 56-bit / 7-byte full-state Pass H
 *      packing: 586 particles per 4 KiB page, 14,064 B coordinate storage per 4 KiB page)
 *      from the derived potential capacity envelope (`E_max`, `N_max`, `J_max`,
 *      `derivedFlopsCeiling`, and `10^15` exact CRT encoded state depth across 12
 *      independent Theorem A17 channels).
 *   2. Never treats WebGPU per-buffer limits (`maxBufferSize`, `maxStorageBufferBindingSize`)
 *      as total device VRAM; bounds every pool by BOTH single-buffer limits AND total
 *      usable device memory minus safety headroom.
 *   3. Never fakes GPU execution or labels CPU FP32 / WebGL2 / SwiftShader software fallback
 *      as hardware WebGPU.
 *   4. Fail-closed budget guards reject requests exceeding physical memory, single-buffer
 *      bindings, calibration parity (`decodeMismatches > 0`), or WebGPU 1.0 minimums.
 */

export const SUBSTRATE_CAPACITY_CONTRACT_SCHEMA = "aquarius.substrate-capacity.v1" as const;

export const SUBSTRATE_KIB = 1024 as const;
export const SUBSTRATE_MIB = 1024 * 1024;
export const SUBSTRATE_GIB = 1024 * SUBSTRATE_MIB;
export const SUBSTRATE_PAGE_BYTES = 4096 as const;

/** Architectural RV32 RAM bounds matching `browser/bootMemory.ts`. */
export const SUBSTRATE_BOOT_RESERVE_BYTES = 8192 as const;
export const SUBSTRATE_MIN_LINUX_RAM_BYTES = 16 * SUBSTRATE_MIB;
export const SUBSTRATE_MAX_RV32_RAM_BYTES = 2 * SUBSTRATE_GIB;

/** Pass H 5D EFT geometric constants (4 independent physical channels: kp[18], kl[20], sh[15..16], sec[Z/12]). */
export const PASS_H_RESEARCH_BITS_PER_PARTICLE = 57.584962500721156;
export const PASS_H_GPU_RV32_BITS_PER_PARTICLE = 56.584962500721156;
export const PASS_H_FULL_STATE_USABLE_BITS_PER_PARTICLE = 56 as const;
export const PASS_H_FULL_STATE_USABLE_BYTES_PER_PARTICLE = 7 as const;
export const PASS_H_PARTICLES_PER_4K_PAGE = 586 as const; // ceil(4096 / 7)
export const PASS_H_COORD_BYTES_PER_PARTICLE = 24 as const; // 6 x f32 persistent 5D coordinates
export const PASS_H_STEP_STATE_BYTES_PER_PARTICLE = 4 as const; // 1 x u32 evolution step counter
export const PASS_H_TOTAL_BYTES_PER_PARTICLE = 28 as const; // 24 B coords + 4 B step state
export const PASS_H_PAGE_COORD_BYTES = 14064 as const; // 586 * 24 B
export const PASS_H_PAGE_TOTAL_BYTES = 16408 as const; // 586 * (24 + 4) B
export const PASS_H_LEGACY_WORD32_PARTICLES_PER_PAGE = 1024 as const;
export const PASS_H_LEGACY_WORD32_PAGE_COORD_BYTES = 24576 as const; // 1024 * 24 B
export const PASS_H_LEGACY_WORD32_PAGE_TOTAL_BYTES = 28672 as const; // 1024 * 28 B
export const PASS_H_MIN_SAFETY_MARGIN = 11.84;

/** Exact Pass H 57.585 b/p per-particle discrete state alphabet: 2^18 * 2^20 * 2^16 * 12 = 2^54 * 12. */
export const PASS_H_PER_PARTICLE_STATE_ALPHABET = 216_172_782_113_783_808n;

/** Pass D 3D fallback constants (16 b/p, 2 particles per 32-bit word). */
export const PASS_D_BITS_PER_PARTICLE = 16.0;
export const PASS_D_USABLE_BYTES_PER_PARTICLE = 2 as const;
export const PASS_D_PARTICLES_PER_4K_PAGE = 2048 as const;
export const PASS_D_TOTAL_BYTES_PER_PARTICLE = 16 as const;

/** Canonical Aquarius processor logical junction and core particle counts. */
export const RV32_CORE_LOGICAL_JUNCTIONS = 41_667 as const;
export const RV32_CORE_ALLOCATED_PARTICLES = 51 as const;
export const AQ8R_MONITOR_LOGICAL_JUNCTIONS = 180_737 as const;
export const THEOREM_A13_16MIB_RAM_LOGICAL_JUNCTIONS = 671_088_512n;

/** Theorem A17 & exact 64-bit CRT encoded depth constants (`stackedCapacityAbi.ts`). */
export const THEOREM_A17_INDEPENDENT_CHANNELS = 12 as const;
export const ENCODED_CRT_STATE_DEPTH = 1_000_000_000_000_000n; // 10^15 exact
export const ENCODED_CRT_STATE_DEPTH_NUMBER = 1e15 as const;

/** Calibration pulse defaults & transparent FLOP accounting constants. */
export const PASS_H_CALIBRATION_WINDOW_MS = 50 as const;
export const PASS_H_CALIBRATION_FP32_OPS_PER_PARTICLE = 64 as const;
export const THEOREM_A10_FP32_OPS_PER_JUNCTION_EVAL = 8 as const;

/** Portable WebGPU 1.0 minimums required by Aquarius RV32 WGSL compute kernels. */
export const WEBGPU_MIN_SUBSTRATE_LIMITS = Object.freeze({
  maxStorageBuffersPerShaderStage: 8,
  maxComputeWorkgroupStorageSize: 4096,
  maxComputeInvocationsPerWorkgroup: 256,
  maxBufferSize: 16 * SUBSTRATE_MIB,
  maxStorageBufferBindingSize: 16 * SUBSTRATE_MIB,
  maxComputeWorkgroupsPerDimension: 1,
});

/** Default per-engine fixed GPU + staging control footprint (excluding variable RAM slab). */
export const DEFAULT_PER_ENGINE_CONTROL_BYTES = 131_072 as const; // 128 KiB (uniforms, core coords, UART, staging, metadata)
export const DEFAULT_SHARED_TABLES_BYTES = 2 * SUBSTRATE_MIB; // Shared IR + Pass H geometry tables (allocated once)
export const DEFAULT_INITIAL_SLAB_PAGES = 64 as const; // 256 KiB guest RAM initial GPU slab per auxiliary engine
export const DEFAULT_SAFETY_HEADROOM_FRACTION = 0.25;
export const DEFAULT_HARDWARE_GPU_MAX_ENGINES_CAP = 4096 as const;
export const DEFAULT_CPU_OR_FALLBACK_MAX_ENGINES_CAP = 256 as const;

export type SubstrateBackendTier =
  | "hardware-webgpu"
  | "software-webgpu-fallback"
  | "cpu-fp32-particle"
  | "cpu-ir-reference";

export type SubstratePackingMode =
  | "full-state-56bit-7byte"
  | "word32-legacy";

export type SubstrateDeviceMemorySource =
  | "caller-specified-budget"
  | "known-device-spec-vram"
  | "known-device-spec-unified"
  | "navigator.deviceMemory-approx"
  | "conservative-bootstrap";

export type SubstrateBudgetErrorCode =
  | "PHYSICAL_BUDGET_EXCEEDED"
  | "BUFFER_LIMIT_EXCEEDED"
  | "INVALID_CALIBRATION"
  | "INSUFFICIENT_WEBGPU_LIMITS";

export class SubstrateBudgetError extends Error {
  readonly code: SubstrateBudgetErrorCode;
  readonly details: Readonly<Record<string, unknown>>;

  constructor(
    code: SubstrateBudgetErrorCode,
    message: string,
    details: Readonly<Record<string, unknown>> = {}
  ) {
    super(`[${code}] ${message}`);
    this.name = "SubstrateBudgetError";
    this.code = code;
    this.details = Object.freeze({ ...details });
  }
}

/** Portable subset of WebGPU `GPUSupportedLimits` (zero `@webgpu/types` dependency). */
export interface WebGpuSubstrateLimits {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
  readonly maxComputeInvocationsPerWorkgroup?: number;
  readonly maxComputeWorkgroupStorageSize?: number;
  readonly maxStorageBuffersPerShaderStage?: number;
  readonly maxUniformBufferBindingSize?: number;
}

export interface WebGpuLimitValidationResult {
  readonly ok: boolean;
  readonly failures: readonly string[];
}

/** Result of a live ~50 ms Pass H calibration pulse on the active compute backend. */
export interface PassHCalibrationPulse {
  /** Measured wall-clock pulse window in milliseconds (nominal 50 ms). */
  readonly windowMs: number;
  /** Number of Pass H particles encoded, evolved, and decoded during the pulse. */
  readonly particlesProcessed: number;
  /** Number of Theorem A10 / A13 junction evaluations completed during the pulse. */
  readonly junctionEvalsExecuted: number;
  /** Number of decode/parity mismatches observed (MUST be 0 for verified calibration). */
  readonly decodeMismatches: number;
  /** Number of concurrent particle engines active during the pulse (default 1). */
  readonly calibratedEngines?: number;
  /** Explicit FP32 ops per Pass H particle roundtrip (default 64). */
  readonly fp32OpsPerParticle?: number;
  /** Explicit FP32 ops per Theorem A10 junction evaluation (default 8). */
  readonly fp32OpsPerJunctionEval?: number;
  /** Observed minimum geometric safety margin (Pass H nominal 11.84). */
  readonly minSafetyMargin?: number;
  /** True only when the calibration pulse executed on real hardware WebGPU compute shaders. */
  readonly executedOnHardwareWebGpu: boolean;
}

export interface SubstrateCapacityInput {
  readonly backendTier: SubstrateBackendTier;
  readonly deviceName?: string;
  readonly isFallbackAdapter?: boolean;
  readonly limits: WebGpuSubstrateLimits;
  readonly calibration: PassHCalibrationPulse;
  readonly packingMode?: SubstratePackingMode;
  /** Total device/host memory in bytes (NEVER populated from `maxBufferSize`). */
  readonly totalDeviceMemoryBytes?: number | null;
  readonly totalDeviceMemorySource?: SubstrateDeviceMemorySource;
  /** Approximate browser `navigator.deviceMemory` in GiB (used only when totalDeviceMemoryBytes omitted). */
  readonly navigatorDeviceMemoryGb?: number | null;
  /** Active particle engines currently allocated (default 0 at Layer-0 probe). */
  readonly activeEngines?: number;
  /** Active guest RAM currently committed to the primary engine in bytes (default 0 at Layer-0 probe). */
  readonly activeGuestRamBytes?: number;
  /** Active GPU-allocated particles across live engines (optional override; derived if omitted). */
  readonly activeAllocatedParticles?: number;
  /** Safety headroom reserved for OS/browser/compositor (default 0.25). */
  readonly safetyHeadroomFraction?: number;
  /** Shared IR + geometry tables allocated once per device session (default 2 MiB). */
  readonly sharedTablesBytes?: number;
  /** Fixed per-engine control/staging overhead in bytes (default 128 KiB). */
  readonly perEngineControlBytes?: number;
  /** Initial GPU RAM slab pages reserved per engine when sizing E_max (default 64 pages = 256 KiB guest). */
  readonly initialSlabPagesPerEngine?: number;
  /** Optional hard cap on E_max (default 4096 hardware GPU / 256 CPU or fallback). */
  readonly maxEnginesCap?: number;
}

export interface PotentialEncodedStateCapacity {
  /** Exact 64-bit commuting CRT depth (`10^15`). */
  readonly encodedCrtDepth: bigint;
  /** Number of independent Theorem A17 optical/phase channels (`12`). */
  readonly independentChannels: typeof THEOREM_A17_INDEPENDENT_CHANNELS;
  /** Research Pass H 5D alphabet density (`57.585 b/p`). */
  readonly researchBitsPerParticle: number;
  /** Usable integer full-state payload (`56 b/p` = `7 B/p`). */
  readonly usableFullStateBitsPerParticle: typeof PASS_H_FULL_STATE_USABLE_BITS_PER_PARTICLE;
  readonly usableFullStateBytesPerParticle: typeof PASS_H_FULL_STATE_USABLE_BYTES_PER_PARTICLE;
  /** Per-particle discrete state alphabet (`2^54 * 12 = 216,172,782,113,783,808`). */
  readonly perParticleStateAlphabet: bigint;
  /** Real usable full-state payload bits across `N_max` particles (`N_max * 56`). */
  readonly totalUsableFullStateBitsAtNMax: bigint;
  /** Real usable full-state payload bytes across `N_max` particles (`N_max * 7`). */
  readonly totalUsableFullStateBytesAtNMax: bigint;
  /** Derived commuting encoded state transitions across `N_max * 12 * 10^15`. */
  readonly crtEncodedTransitionsAtNMax: bigint;
  /** Explicit honesty guards preventing Shannon-entropy or speedup conflation. */
  readonly logicalDepthIsNotHardwareSpeedup: true;
  readonly encodedDepthIsNotCompressedRam: true;
  readonly formula: string;
}

export interface SubstrateCapacityFormulas {
  readonly eMax: string;
  readonly nMax: string;
  readonly jMax: string;
  readonly maxGuestRamBytes: string;
  readonly measuredJePerSec: string;
  readonly derivedFlopsCeiling: string;
  readonly potentialEncodedStateCapacity: string;
}

export interface SubstrateCapacityEnvelope {
  readonly schema: typeof SUBSTRATE_CAPACITY_CONTRACT_SCHEMA;
  readonly backendTier: SubstrateBackendTier;
  readonly isHardwareWebGpu: boolean;
  readonly isSoftwareWebGpuFallback: boolean;
  readonly deviceName: string;
  readonly packingMode: SubstratePackingMode;
  readonly bitsPerParticleResearch: number;
  readonly usablePayloadBitsPerParticle: number;
  readonly usablePayloadBytesPerParticle: number;
  readonly particlesPer4kPage: number;
  readonly pageCoordBytes: number;
  readonly pageBackingBytes: number;
  readonly bytesPerParticleTotal: number;
  /** Probed WebGPU limits (strictly distinct from total device memory). */
  readonly limits: WebGpuSubstrateLimits;
  readonly limitValidation: WebGpuLimitValidationResult;
  readonly totalDeviceMemoryBytes: number;
  readonly totalDeviceMemorySource: SubstrateDeviceMemorySource;
  readonly safetyHeadroomFraction: number;
  readonly usableDeviceMemoryBytes: number;
  readonly sharedTablesBytes: number;
  readonly netEnginePoolBudgetBytes: number;
  readonly perEngineFootprintBytes: number;
  /** Active vs Maximum particle engines. */
  readonly E_active: number;
  readonly E_max: number;
  /** Active vs Maximum physical resident particles. */
  readonly N_active: number;
  readonly N_max: number;
  /** Active vs Maximum Theorem A10 + A13 logical junctions. */
  readonly J_active: bigint;
  readonly J_max: bigint;
  readonly primaryEngineMaxLogicalJunctions: bigint;
  /** Real particle-backed guest RAM (`R_active / R_max`, never compressed below Shannon entropy). */
  readonly activeGuestRamBytes: number;
  readonly maxGuestRamBytes: number;
  readonly maxGuestRamFromSingleBufferBytes: number;
  readonly maxGuestRamFromTotalMemoryBytes: number;
  readonly canBootMinimumLinux: boolean;
  /** Live 50 ms Pass H calibration measurements & derived peak ceiling. */
  readonly calibrationVerified: boolean;
  readonly calibrationWindowMs: number;
  readonly calibrationDecodeMismatches: number;
  readonly measuredParticlesPerSec: number;
  readonly measuredJePerSec: number;
  readonly measuredFlops: number;
  readonly derivedFlopsCeiling: number;
  /** Exact 10^15 CRT / 12-channel Theorem A17 potential encoded state capacity. */
  readonly encodedCrtDepth: bigint;
  readonly independentA17Channels: typeof THEOREM_A17_INDEPENDENT_CHANNELS;
  readonly potentialEncodedStateCapacity: PotentialEncodedStateCapacity;
  /** Exact transparent symbolic + substituted formula strings for every derived figure. */
  readonly formulas: SubstrateCapacityFormulas;
}

export interface SubstrateBudgetRequest {
  readonly requestedEngines: number;
  readonly requestedGuestRamBytes: number;
  readonly requestedSingleBufferBytes?: number;
  readonly requestedAdditionalBytes?: number;
}

export interface SubstrateScalingDemand {
  readonly activeGuestRamBytes: number;
  readonly queuedIndependentJobs: number;
  readonly idleEnginesCount?: number;
  readonly targetUtilizationPerEngine?: number;
}

export interface SubstrateScalingPlan {
  readonly action: "acquire" | "reclaim" | "hold";
  readonly currentEngines: number;
  readonly targetEngines: number;
  readonly deltaEngines: number;
  readonly estimatedTotalBytes: number;
  readonly withinBudget: boolean;
  readonly reason: string;
}

/**
 * Classifies compute backend tier with strict honesty:
 * never labels SwiftShader, llvmpipe, WebGL2, or CPU FP32 as hardware WebGPU.
 */
export function classifySubstrateBackendTier(input: {
  hasWebGpuDevice: boolean;
  isFallbackAdapter?: boolean;
  adapterDescription?: string;
  adapterArchitecture?: string;
  isReferenceOnly?: boolean;
}): SubstrateBackendTier {
  if (!input.hasWebGpuDevice) {
    return input.isReferenceOnly ? "cpu-ir-reference" : "cpu-fp32-particle";
  }
  const desc = (input.adapterDescription ?? "").toLowerCase();
  const arch = (input.adapterArchitecture ?? "").toLowerCase();
  const looksSoftware =
    Boolean(input.isFallbackAdapter) ||
    desc.includes("swiftshader") ||
    desc.includes("llvmpipe") ||
    desc.includes("software") ||
    desc.includes("microsoft basic render") ||
    arch.includes("swiftshader") ||
    arch.includes("llvmpipe");
  return looksSoftware ? "software-webgpu-fallback" : "hardware-webgpu";
}

/**
 * Exact Theorem A13 addressed-path RAM logical junction count (`32 * (5 * wordCount - 4)`).
 * Matches `ParticleMemory.logicalRamJunctions` in `memory.ts` (16 MiB = `671,088,512n`).
 */
export function computeTheoremA13RamJunctions(guestRamBytes: number): bigint {
  if (!Number.isFinite(guestRamBytes) || guestRamBytes <= 0) {
    return 0n;
  }
  const wordCount = BigInt(Math.floor(guestRamBytes / 4));
  if (wordCount <= 0n) return 0n;
  return 32n * (5n * wordCount - 4n);
}

/**
 * Exact Theorem A13 evaluations per 32-bit word read (`32 * (2 + 4 * addrBits)`).
 * At 16 MiB (`addrBits = 22`), returns `2,880n`.
 */
export function computeTheoremA13EvalsPerWordRead(guestRamBytes: number): bigint {
  if (!Number.isFinite(guestRamBytes) || guestRamBytes < 4) return 0n;
  const words = Math.max(1, Math.floor(guestRamBytes / 4));
  const addrBits = Math.ceil(Math.log2(words));
  return BigInt(32 * (2 + addrBits * 4));
}

/**
 * Validates WebGPU `GPUSupportedLimits` against Aquarius portable WGSL minimums.
 */
export function validateWebGpuLimitsForSubstrate(
  limits: WebGpuSubstrateLimits
): WebGpuLimitValidationResult {
  const failures: string[] = [];
  if (!Number.isFinite(limits.maxBufferSize) || limits.maxBufferSize < WEBGPU_MIN_SUBSTRATE_LIMITS.maxBufferSize) {
    failures.push(
      `maxBufferSize=${limits.maxBufferSize} < required ${WEBGPU_MIN_SUBSTRATE_LIMITS.maxBufferSize}`
    );
  }
  if (
    !Number.isFinite(limits.maxStorageBufferBindingSize) ||
    limits.maxStorageBufferBindingSize < WEBGPU_MIN_SUBSTRATE_LIMITS.maxStorageBufferBindingSize
  ) {
    failures.push(
      `maxStorageBufferBindingSize=${limits.maxStorageBufferBindingSize} < required ${WEBGPU_MIN_SUBSTRATE_LIMITS.maxStorageBufferBindingSize}`
    );
  }
  if (
    !Number.isFinite(limits.maxComputeWorkgroupsPerDimension) ||
    limits.maxComputeWorkgroupsPerDimension < WEBGPU_MIN_SUBSTRATE_LIMITS.maxComputeWorkgroupsPerDimension
  ) {
    failures.push(
      `maxComputeWorkgroupsPerDimension=${limits.maxComputeWorkgroupsPerDimension} < required ${WEBGPU_MIN_SUBSTRATE_LIMITS.maxComputeWorkgroupsPerDimension}`
    );
  }
  if (
    typeof limits.maxStorageBuffersPerShaderStage === "number" &&
    limits.maxStorageBuffersPerShaderStage < WEBGPU_MIN_SUBSTRATE_LIMITS.maxStorageBuffersPerShaderStage
  ) {
    failures.push(
      `maxStorageBuffersPerShaderStage=${limits.maxStorageBuffersPerShaderStage} < required ${WEBGPU_MIN_SUBSTRATE_LIMITS.maxStorageBuffersPerShaderStage}`
    );
  }
  if (
    typeof limits.maxComputeWorkgroupStorageSize === "number" &&
    limits.maxComputeWorkgroupStorageSize < WEBGPU_MIN_SUBSTRATE_LIMITS.maxComputeWorkgroupStorageSize
  ) {
    failures.push(
      `maxComputeWorkgroupStorageSize=${limits.maxComputeWorkgroupStorageSize} < required ${WEBGPU_MIN_SUBSTRATE_LIMITS.maxComputeWorkgroupStorageSize}`
    );
  }
  if (
    typeof limits.maxComputeInvocationsPerWorkgroup === "number" &&
    limits.maxComputeInvocationsPerWorkgroup < WEBGPU_MIN_SUBSTRATE_LIMITS.maxComputeInvocationsPerWorkgroup
  ) {
    failures.push(
      `maxComputeInvocationsPerWorkgroup=${limits.maxComputeInvocationsPerWorkgroup} < required ${WEBGPU_MIN_SUBSTRATE_LIMITS.maxComputeInvocationsPerWorkgroup}`
    );
  }
  return { ok: failures.length === 0, failures };
}

function floorToPage(bytes: number): number {
  if (!Number.isFinite(bytes) || bytes <= 0) return 0;
  return Math.floor(bytes / SUBSTRATE_PAGE_BYTES) * SUBSTRATE_PAGE_BYTES;
}

function resolveTotalDeviceMemory(input: SubstrateCapacityInput): {
  bytes: number;
  source: SubstrateDeviceMemorySource;
} {
  if (
    typeof input.totalDeviceMemoryBytes === "number" &&
    Number.isFinite(input.totalDeviceMemoryBytes) &&
    input.totalDeviceMemoryBytes > 0
  ) {
    return {
      bytes: Math.floor(input.totalDeviceMemoryBytes),
      source: input.totalDeviceMemorySource ?? "caller-specified-budget",
    };
  }
  if (
    typeof input.navigatorDeviceMemoryGb === "number" &&
    Number.isFinite(input.navigatorDeviceMemoryGb) &&
    input.navigatorDeviceMemoryGb > 0
  ) {
    return {
      bytes: Math.floor(input.navigatorDeviceMemoryGb * SUBSTRATE_GIB),
      source: "navigator.deviceMemory-approx",
    };
  }
  // Conservative bootstrap when browser hides total RAM (never uses maxBufferSize as VRAM).
  return {
    bytes: 2 * SUBSTRATE_GIB,
    source: "conservative-bootstrap",
  };
}

/**
 * Pure deterministic calculation of the complete Aquarius Layer-0 Substrate Capacity Envelope
 * from WebGPU `GPUSupportedLimits` and a live ~50 ms Pass H calibration pulse.
 */
export function computeSubstrateCapacityEnvelope(
  input: SubstrateCapacityInput
): SubstrateCapacityEnvelope {
  const { limits, calibration } = input;
  if (!Number.isFinite(calibration.windowMs) || calibration.windowMs <= 0) {
    throw new SubstrateBudgetError(
      "INVALID_CALIBRATION",
      `Pass H calibration windowMs must be > 0, got ${calibration.windowMs}`,
      { windowMs: calibration.windowMs }
    );
  }
  if (!Number.isFinite(calibration.particlesProcessed) || calibration.particlesProcessed < 0) {
    throw new SubstrateBudgetError(
      "INVALID_CALIBRATION",
      `Pass H calibration particlesProcessed must be >= 0, got ${calibration.particlesProcessed}`,
      { particlesProcessed: calibration.particlesProcessed }
    );
  }
  if (!Number.isFinite(calibration.junctionEvalsExecuted) || calibration.junctionEvalsExecuted < 0) {
    throw new SubstrateBudgetError(
      "INVALID_CALIBRATION",
      `Pass H calibration junctionEvalsExecuted must be >= 0, got ${calibration.junctionEvalsExecuted}`,
      { junctionEvalsExecuted: calibration.junctionEvalsExecuted }
    );
  }

  const limitValidation = validateWebGpuLimitsForSubstrate(limits);
  const packingMode: SubstratePackingMode = input.packingMode ?? "full-state-56bit-7byte";
  const isFullState = packingMode === "full-state-56bit-7byte";

  const usablePayloadBitsPerParticle = isFullState
    ? PASS_H_FULL_STATE_USABLE_BITS_PER_PARTICLE
    : 32;
  const usablePayloadBytesPerParticle = isFullState
    ? PASS_H_FULL_STATE_USABLE_BYTES_PER_PARTICLE
    : 4;
  const particlesPer4kPage = isFullState
    ? PASS_H_PARTICLES_PER_4K_PAGE
    : PASS_H_LEGACY_WORD32_PARTICLES_PER_PAGE;
  const pageCoordBytes = isFullState
    ? PASS_H_PAGE_COORD_BYTES
    : PASS_H_LEGACY_WORD32_PAGE_COORD_BYTES;
  const pageBackingBytes = isFullState
    ? PASS_H_PAGE_TOTAL_BYTES
    : PASS_H_LEGACY_WORD32_PAGE_TOTAL_BYTES;
  const bytesPerParticleTotal = PASS_H_TOTAL_BYTES_PER_PARTICLE;

  const safetyHeadroomFraction = Math.min(
    0.75,
    Math.max(0.05, input.safetyHeadroomFraction ?? DEFAULT_SAFETY_HEADROOM_FRACTION)
  );
  const sharedTablesBytes = Math.max(0, Math.floor(input.sharedTablesBytes ?? DEFAULT_SHARED_TABLES_BYTES));
  const perEngineControlBytes = Math.max(
    4096,
    Math.floor(input.perEngineControlBytes ?? DEFAULT_PER_ENGINE_CONTROL_BYTES)
  );
  const initialSlabPages = Math.max(
    1,
    Math.floor(input.initialSlabPagesPerEngine ?? DEFAULT_INITIAL_SLAB_PAGES)
  );
  const perEngineFootprintBytes = perEngineControlBytes + initialSlabPages * pageBackingBytes;

  const memResolved = resolveTotalDeviceMemory(input);
  const totalDeviceMemoryBytes = memResolved.bytes;
  const usableDeviceMemoryBytes = Math.floor(
    totalDeviceMemoryBytes * (1 - safetyHeadroomFraction)
  );
  const netEnginePoolBudgetBytes = Math.max(0, usableDeviceMemoryBytes - sharedTablesBytes);

  const isHardwareWebGpu =
    input.backendTier === "hardware-webgpu" &&
    !input.isFallbackAdapter &&
    calibration.executedOnHardwareWebGpu;
  const isSoftwareWebGpuFallback =
    input.backendTier === "software-webgpu-fallback" ||
    (input.backendTier === "hardware-webgpu" && Boolean(input.isFallbackAdapter));

  const defaultCap = isHardwareWebGpu
    ? DEFAULT_HARDWARE_GPU_MAX_ENGINES_CAP
    : DEFAULT_CPU_OR_FALLBACK_MAX_ENGINES_CAP;
  const maxEnginesCap = Math.max(1, Math.floor(input.maxEnginesCap ?? defaultCap));

  // Single-buffer bound on guest RAM per engine (never conflated with total VRAM)
  const effectiveSingleBufferBytes = Math.max(
    0,
    Math.min(
      Math.floor(limits.maxBufferSize),
      Math.floor(limits.maxStorageBufferBindingSize)
    )
  );
  const maxPagesFromSingleBuffer = Math.floor(effectiveSingleBufferBytes / pageBackingBytes);
  const maxGuestRamFromSingleBufferBytes = floorToPage(
    maxPagesFromSingleBuffer * SUBSTRATE_PAGE_BYTES
  );

  // Total device memory bound on single-engine guest RAM
  const singleEngineRamBudgetBytes = Math.max(0, netEnginePoolBudgetBytes - perEngineControlBytes);
  const maxPagesFromTotalMemory = Math.floor(singleEngineRamBudgetBytes / pageBackingBytes);
  const maxGuestRamFromTotalMemoryBytes = floorToPage(
    maxPagesFromTotalMemory * SUBSTRATE_PAGE_BYTES
  );

  const maxGuestRamBytes = Math.min(
    SUBSTRATE_MAX_RV32_RAM_BYTES,
    maxGuestRamFromSingleBufferBytes,
    maxGuestRamFromTotalMemoryBytes
  );
  const canBootMinimumLinux =
    limitValidation.ok && maxGuestRamBytes >= SUBSTRATE_MIN_LINUX_RAM_BYTES;

  // E_max: bounded simultaneously by memory pool, WebGPU workgroup dimension, and policy cap
  const eMaxFromMemory = Math.floor(netEnginePoolBudgetBytes / perEngineFootprintBytes);
  const eMaxFromDispatch = Math.max(0, Math.floor(limits.maxComputeWorkgroupsPerDimension));
  const E_max = Math.max(0, Math.min(eMaxFromMemory, eMaxFromDispatch, maxEnginesCap));

  const E_active = Math.max(0, Math.min(E_max, Math.floor(input.activeEngines ?? 0)));
  const activeGuestRamBytes = Math.max(
    0,
    Math.min(maxGuestRamBytes, floorToPage(input.activeGuestRamBytes ?? 0))
  );

  // Particle counts (N_active / N_max) strictly bounded by physical storage and per-buffer limits
  const maxRamParticlesPerEngine =
    Math.floor(maxGuestRamBytes / SUBSTRATE_PAGE_BYTES) * particlesPer4kPage;
  const nMaxByMemory = Math.floor(
    Math.max(0, netEnginePoolBudgetBytes - E_max * perEngineControlBytes) / bytesPerParticleTotal
  );
  const nMaxByEngines = E_max * (RV32_CORE_ALLOCATED_PARTICLES + maxRamParticlesPerEngine);
  const N_max = Math.max(0, Math.min(nMaxByMemory, nMaxByEngines));

  const derivedActiveRamParticles =
    Math.ceil(activeGuestRamBytes / SUBSTRATE_PAGE_BYTES) * particlesPer4kPage;
  const N_active =
    typeof input.activeAllocatedParticles === "number" &&
    Number.isFinite(input.activeAllocatedParticles) &&
    input.activeAllocatedParticles >= 0
      ? Math.min(N_max, Math.floor(input.activeAllocatedParticles))
      : Math.min(
          N_max,
          E_active * RV32_CORE_ALLOCATED_PARTICLES +
            (E_active > 0 ? derivedActiveRamParticles : 0)
        );

  // Theorem A10 + A13 logical junctions (J_active / J_max) without exceeding physical backing
  const totalBackableGuestRamBytes = floorToPage(
    Math.floor(
      Math.max(0, netEnginePoolBudgetBytes - E_max * perEngineControlBytes) / pageBackingBytes
    ) * SUBSTRATE_PAGE_BYTES
  );
  const perEngineUniformMaxRamBytes =
    E_max > 0
      ? Math.min(maxGuestRamBytes, floorToPage(Math.floor(totalBackableGuestRamBytes / E_max)))
      : 0;
  const primaryEngineMaxLogicalJunctions =
    maxGuestRamBytes > 0
      ? BigInt(RV32_CORE_LOGICAL_JUNCTIONS) + computeTheoremA13RamJunctions(maxGuestRamBytes)
      : 0n;
  const J_max =
    E_max > 0
      ? BigInt(E_max) *
        (BigInt(RV32_CORE_LOGICAL_JUNCTIONS) +
          computeTheoremA13RamJunctions(perEngineUniformMaxRamBytes))
      : 0n;
  const J_active =
    E_active > 0
      ? BigInt(E_active) * BigInt(RV32_CORE_LOGICAL_JUNCTIONS) +
        computeTheoremA13RamJunctions(activeGuestRamBytes)
      : 0n;

  // Live 50 ms Pass H calibration math
  const windowSec = calibration.windowMs / 1000;
  const calibratedEngines = Math.max(1, Math.floor(calibration.calibratedEngines ?? 1));
  const fp32OpsPerParticle = Math.max(
    1,
    Math.floor(calibration.fp32OpsPerParticle ?? PASS_H_CALIBRATION_FP32_OPS_PER_PARTICLE)
  );
  const fp32OpsPerJunctionEval = Math.max(
    1,
    Math.floor(calibration.fp32OpsPerJunctionEval ?? THEOREM_A10_FP32_OPS_PER_JUNCTION_EVAL)
  );
  const calibrationVerified =
    calibration.decodeMismatches === 0 &&
    (calibration.particlesProcessed > 0 || calibration.junctionEvalsExecuted > 0);

  const measuredParticlesPerSec = calibration.particlesProcessed / windowSec;
  const measuredJePerSec = calibration.junctionEvalsExecuted / windowSec;
  const totalPulseFp32Ops =
    calibration.particlesProcessed * fp32OpsPerParticle +
    calibration.junctionEvalsExecuted * fp32OpsPerJunctionEval;
  const measuredFlops = totalPulseFp32Ops / windowSec;
  const perEngineMeasuredFlops = measuredFlops / calibratedEngines;
  const derivedFlopsCeiling = calibrationVerified ? perEngineMeasuredFlops * E_max : 0;

  // Potential encoded state capacity (10^15 CRT x 12 Theorem A17 channels)
  const totalUsableFullStateBitsAtNMax =
    BigInt(N_max) * BigInt(PASS_H_FULL_STATE_USABLE_BITS_PER_PARTICLE);
  const totalUsableFullStateBytesAtNMax =
    BigInt(N_max) * BigInt(PASS_H_FULL_STATE_USABLE_BYTES_PER_PARTICLE);
  const crtEncodedTransitionsAtNMax =
    BigInt(N_max) * BigInt(THEOREM_A17_INDEPENDENT_CHANNELS) * ENCODED_CRT_STATE_DEPTH;

  const potentialFormula =
    `CRT_transitions = N_max(${N_max}) * A17_channels(${THEOREM_A17_INDEPENDENT_CHANNELS}) * CRT_depth(10^15) = ${crtEncodedTransitionsAtNMax.toString()}; ` +
    `usable_full_state = N_max(${N_max}) * 56 b/p (7 B/p) = ${totalUsableFullStateBytesAtNMax.toString()} B; ` +
    `per_particle_alphabet = 2^54 * 12 = ${PASS_H_PER_PARTICLE_STATE_ALPHABET.toString()} states (57.585 b/p)`;

  const potentialEncodedStateCapacity: PotentialEncodedStateCapacity = {
    encodedCrtDepth: ENCODED_CRT_STATE_DEPTH,
    independentChannels: THEOREM_A17_INDEPENDENT_CHANNELS,
    researchBitsPerParticle: PASS_H_RESEARCH_BITS_PER_PARTICLE,
    usableFullStateBitsPerParticle: PASS_H_FULL_STATE_USABLE_BITS_PER_PARTICLE,
    usableFullStateBytesPerParticle: PASS_H_FULL_STATE_USABLE_BYTES_PER_PARTICLE,
    perParticleStateAlphabet: PASS_H_PER_PARTICLE_STATE_ALPHABET,
    totalUsableFullStateBitsAtNMax,
    totalUsableFullStateBytesAtNMax,
    crtEncodedTransitionsAtNMax,
    logicalDepthIsNotHardwareSpeedup: true,
    encodedDepthIsNotCompressedRam: true,
    formula: potentialFormula,
  };

  const formulas: SubstrateCapacityFormulas = {
    eMax:
      `E_max = min(floor(netBudget(${netEnginePoolBudgetBytes} B) / perEngineFootprint(${perEngineFootprintBytes} B))=${eMaxFromMemory}, ` +
      `maxWorkgroups(${eMaxFromDispatch}), cap(${maxEnginesCap})) = ${E_max}`,
    nMax:
      `N_max = min(floor((netBudget(${netEnginePoolBudgetBytes} B) - E_max(${E_max}) * ctrl(${perEngineControlBytes} B)) / ${bytesPerParticleTotal} B/p)=${nMaxByMemory}, ` +
      `E_max(${E_max}) * (51 + ${maxRamParticlesPerEngine})=${nMaxByEngines}) = ${N_max}`,
    jMax:
      `J_max = E_max(${E_max}) * (RV32_core(${RV32_CORE_LOGICAL_JUNCTIONS}) + A13_ram(${perEngineUniformMaxRamBytes} B)) = ${J_max.toString()}`,
    maxGuestRamBytes:
      `R_max = min(RV32_arch(${SUBSTRATE_MAX_RV32_RAM_BYTES} B), ` +
      `singleBufFloor(min(maxBufferSize=${limits.maxBufferSize}, maxStorageBinding=${limits.maxStorageBufferBindingSize}) / ${pageBackingBytes} B/page * 4096)=${maxGuestRamFromSingleBufferBytes} B, ` +
      `memFloor((netBudget=${netEnginePoolBudgetBytes} - ctrl=${perEngineControlBytes}) / ${pageBackingBytes} * 4096)=${maxGuestRamFromTotalMemoryBytes} B) = ${maxGuestRamBytes} B`,
    measuredJePerSec:
      `measuredJePerSec = junctionEvals(${calibration.junctionEvalsExecuted}) / (windowMs(${calibration.windowMs}) / 1000) = ${measuredJePerSec.toFixed(2)} je/s`,
    derivedFlopsCeiling:
      `derivedFlopsCeiling = ((particles(${calibration.particlesProcessed})*${fp32OpsPerParticle} + je(${calibration.junctionEvalsExecuted})*${fp32OpsPerJunctionEval}) / (${calibration.windowMs}/1000) / calEngines(${calibratedEngines})) * E_max(${E_max}) = ${derivedFlopsCeiling.toExponential(3)} FLOP/s`,
    potentialEncodedStateCapacity: potentialFormula,
  };

  return {
    schema: SUBSTRATE_CAPACITY_CONTRACT_SCHEMA,
    backendTier: input.backendTier,
    isHardwareWebGpu,
    isSoftwareWebGpuFallback,
    deviceName: input.deviceName ?? "Unknown Compute Device",
    packingMode,
    bitsPerParticleResearch: PASS_H_RESEARCH_BITS_PER_PARTICLE,
    usablePayloadBitsPerParticle,
    usablePayloadBytesPerParticle,
    particlesPer4kPage,
    pageCoordBytes,
    pageBackingBytes,
    bytesPerParticleTotal,
    limits,
    limitValidation,
    totalDeviceMemoryBytes,
    totalDeviceMemorySource: memResolved.source,
    safetyHeadroomFraction,
    usableDeviceMemoryBytes,
    sharedTablesBytes,
    netEnginePoolBudgetBytes,
    perEngineFootprintBytes,
    E_active,
    E_max,
    N_active,
    N_max,
    J_active,
    J_max,
    primaryEngineMaxLogicalJunctions,
    activeGuestRamBytes,
    maxGuestRamBytes,
    maxGuestRamFromSingleBufferBytes,
    maxGuestRamFromTotalMemoryBytes,
    canBootMinimumLinux,
    calibrationVerified,
    calibrationWindowMs: calibration.windowMs,
    calibrationDecodeMismatches: calibration.decodeMismatches,
    measuredParticlesPerSec,
    measuredJePerSec,
    measuredFlops,
    derivedFlopsCeiling,
    encodedCrtDepth: ENCODED_CRT_STATE_DEPTH,
    independentA17Channels: THEOREM_A17_INDEPENDENT_CHANNELS,
    potentialEncodedStateCapacity,
    formulas,
  };
}

/**
 * Fail-closed guard validating any engine/RAM allocation request against a probed envelope.
 * Throws `SubstrateBudgetError` if any physical, buffer, or calibration invariant is violated.
 */
export function assertSubstrateBudget(
  envelope: SubstrateCapacityEnvelope,
  request: SubstrateBudgetRequest
): void {
  if (!envelope.limitValidation.ok) {
    throw new SubstrateBudgetError(
      "INSUFFICIENT_WEBGPU_LIMITS",
      `WebGPU limits below Aquarius substrate minimum: ${envelope.limitValidation.failures.join("; ")}`,
      { failures: envelope.limitValidation.failures }
    );
  }
  if (!envelope.calibrationVerified) {
    throw new SubstrateBudgetError(
      "INVALID_CALIBRATION",
      `Pass H calibration unverified (decodeMismatches=${envelope.calibrationDecodeMismatches})`,
      { decodeMismatches: envelope.calibrationDecodeMismatches }
    );
  }
  if (
    !Number.isInteger(request.requestedEngines) ||
    request.requestedEngines < 0 ||
    request.requestedEngines > envelope.E_max
  ) {
    throw new SubstrateBudgetError(
      "PHYSICAL_BUDGET_EXCEEDED",
      `Requested engines (${request.requestedEngines}) exceeds E_max (${envelope.E_max})`,
      { requestedEngines: request.requestedEngines, E_max: envelope.E_max }
    );
  }
  if (
    !Number.isFinite(request.requestedGuestRamBytes) ||
    request.requestedGuestRamBytes < 0 ||
    request.requestedGuestRamBytes > envelope.maxGuestRamBytes
  ) {
    throw new SubstrateBudgetError(
      "PHYSICAL_BUDGET_EXCEEDED",
      `Requested guest RAM (${request.requestedGuestRamBytes} B) exceeds R_max (${envelope.maxGuestRamBytes} B)`,
      {
        requestedGuestRamBytes: request.requestedGuestRamBytes,
        maxGuestRamBytes: envelope.maxGuestRamBytes,
      }
    );
  }

  const singleBufCap = Math.min(
    envelope.limits.maxBufferSize,
    envelope.limits.maxStorageBufferBindingSize
  );
  const ramPoolBytes =
    Math.ceil(request.requestedGuestRamBytes / SUBSTRATE_PAGE_BYTES) * envelope.pageBackingBytes;
  const checkedSingleBuf = Math.max(ramPoolBytes, request.requestedSingleBufferBytes ?? 0);
  if (checkedSingleBuf > singleBufCap) {
    throw new SubstrateBudgetError(
      "BUFFER_LIMIT_EXCEEDED",
      `Single storage buffer (${checkedSingleBuf} B) exceeds WebGPU binding limit (${singleBufCap} B)`,
      { requestedSingleBufferBytes: checkedSingleBuf, singleBufCap }
    );
  }

  const auxEngines = Math.max(0, request.requestedEngines - (request.requestedGuestRamBytes > 0 ? 1 : 0));
  const primaryBytes =
    request.requestedGuestRamBytes > 0
      ? ramPoolBytes + DEFAULT_PER_ENGINE_CONTROL_BYTES
      : 0;
  const totalEstimatedBytes =
    primaryBytes +
    auxEngines * envelope.perEngineFootprintBytes +
    Math.max(0, request.requestedAdditionalBytes ?? 0);

  if (totalEstimatedBytes > envelope.netEnginePoolBudgetBytes) {
    throw new SubstrateBudgetError(
      "PHYSICAL_BUDGET_EXCEEDED",
      `Total substrate allocation (${totalEstimatedBytes} B) exceeds net device pool budget (${envelope.netEnginePoolBudgetBytes} B)`,
      {
        totalEstimatedBytes,
        netEnginePoolBudgetBytes: envelope.netEnginePoolBudgetBytes,
      }
    );
  }
}

/**
 * Pure elastic scaling planner for `particleSubstrateManager.ts`:
 * scales particle engines up with real OS/job demand and reclaims idle slabs cleanly,
 * never exceeding `E_max` or `netEnginePoolBudgetBytes`.
 */
export function planElasticEngineScaling(
  envelope: SubstrateCapacityEnvelope,
  demand: SubstrateScalingDemand
): SubstrateScalingPlan {
  const currentEngines = envelope.E_active;
  const ramPages = Math.ceil(Math.max(0, demand.activeGuestRamBytes) / SUBSTRATE_PAGE_BYTES);
  const primaryRamBytes = ramPages * envelope.pageBackingBytes + DEFAULT_PER_ENGINE_CONTROL_BYTES;
  const remainingForAux = Math.max(0, envelope.netEnginePoolBudgetBytes - primaryRamBytes);
  const maxAuxFromBudget = Math.floor(remainingForAux / envelope.perEngineFootprintBytes);
  const maxTotalFromDemandBudget = Math.min(
    envelope.E_max,
    (demand.activeGuestRamBytes > 0 ? 1 : 0) + maxAuxFromBudget
  );

  // Demand-driven target: 1 primary engine + queued independent jobs (capped by budget)
  const desiredFromLoad =
    (demand.activeGuestRamBytes > 0 ? 1 : 0) + Math.max(0, Math.floor(demand.queuedIndependentJobs));
  const idleEngines = Math.max(0, Math.floor(demand.idleEnginesCount ?? 0));

  let targetEngines = Math.min(maxTotalFromDemandBudget, Math.max(1, desiredFromLoad));
  if (desiredFromLoad === 0 && demand.activeGuestRamBytes === 0) {
    targetEngines = 0;
  } else if (idleEngines > 0 && currentEngines > targetEngines) {
    // Reclaim idle slabs smoothly down to target
    targetEngines = Math.max(targetEngines, currentEngines - idleEngines);
  }

  const deltaEngines = targetEngines - currentEngines;
  const auxCount = Math.max(0, targetEngines - (demand.activeGuestRamBytes > 0 ? 1 : 0));
  const estimatedTotalBytes =
    (demand.activeGuestRamBytes > 0 ? primaryRamBytes : 0) +
    auxCount * envelope.perEngineFootprintBytes;
  const withinBudget =
    targetEngines <= envelope.E_max &&
    estimatedTotalBytes <= envelope.netEnginePoolBudgetBytes &&
    demand.activeGuestRamBytes <= envelope.maxGuestRamBytes;

  const action: SubstrateScalingPlan["action"] =
    deltaEngines > 0 ? "acquire" : deltaEngines < 0 ? "reclaim" : "hold";

  const reason =
    action === "acquire"
      ? `Scaling up by +${deltaEngines} particle engine(s) for ${demand.queuedIndependentJobs} queued job(s) within ${envelope.netEnginePoolBudgetBytes} B budget.`
      : action === "reclaim"
        ? `Reclaiming ${Math.abs(deltaEngines)} idle particle engine slab(s) to preserve device headroom.`
        : `Holding at ${currentEngines}/${envelope.E_max} active particle engine(s).`;

  return {
    action,
    currentEngines,
    targetEngines,
    deltaEngines,
    estimatedTotalBytes,
    withinBudget,
    reason,
  };
}
