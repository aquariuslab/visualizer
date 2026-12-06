/**
 * Aquarius Wave 022 — Compatible Runtime `submit()` ABI for Resident Stacked Capacity (ABI v2)
 * (`stacked-capacity-021/src/stackedCapacityAbi.ts`)
 *
 * Exact binary parity with supervisor-verified `kernels/common/stacked_capacity_abi.h`,
 * `kernels/metal/stacked_capacity_resident.metal`, `kernels/wgsl/stacked_capacity_resident.wgsl`,
 * and `kernels/cuda/stacked_capacity_resident.cuh`:
 *   - `STACKED_ABI_VERSION = 2`
 *   - 144-byte `StackedRuntimeDesc` (36 x u32, exact offsets including `crt_steps_hi` at word 32)
 *   - 32-byte/element `user_payload` (N prefix words + N * 7 state words: 64-bit initial
 *     `(z20, rho18, phi20, vessel4)` + 5 words = 144 independent phase bits across 12 channels)
 *   - 20-byte/element `StackedElementOutput` (lossless full 20/18/20+4 + 16b fib + 20b Gray
 *     + 32b Bennett mix + 12 independent A17 phase target bits)
 *   - Exact 64-bit CRT depth via `BigInt` (`10^15` supported with zero `>>> 0` truncation)
 *   - Independent full-state + 12-channel A17 phase oracle (`verifyStackedOutputsAgainstIndependentOracle`)
 */

import type {
  EligibleTransformFamily,
  StackedEligibilityAudit,
} from "./commutationRegistry.ts";
import type { MidpointCapacityPlan } from "./stackedMidpointPlanner.ts";

export const STACKED_ABI_VERSION = 2 as const;
export const STACKED_CAPACITY_ABI_SCHEMA = "aquarius.stacked-capacity-022.abi.v2" as const;
export const STACKED_DESC_BYTES = 144 as const;
export const STACKED_INPUT_WORDS_PER_ELEMENT = 8 as const;
export const STACKED_INPUT_BYTES_PER_ELEMENT = 32 as const;
export const STACKED_OUTPUT_WORDS_PER_ELEMENT = 5 as const;
export const STACKED_OUTPUT_BYTES_PER_ELEMENT = 20 as const;
export const STACKED_PHASE_CHANNELS = 12 as const;

export const STACKED_MASK_20 = (1 << 20) - 1;
export const STACKED_SWIRL_PHYS_STRIDE = 7;
export const STACKED_DEFAULT_CRT_STEPS = 1_000_000_000_000_000n;

export const STACKED_FLAG_RETAIN_GEOMETRY = 1 << 0;
export const STACKED_FLAG_MATERIALIZE_SWIRL = 1 << 1;
export const STACKED_FLAG_USE_VESSEL = 1 << 2;
export const STACKED_FLAG_AUDIT_A10_464 = 1 << 3;

export type StackedExecutionMode =
  | "fused-common-spine"
  | "literal-reversible-network";

export type StackedGuestExecutionSource =
  | "rv32-a0-guest-program"
  | "host-encoded-descriptor";

export interface ResidentStackedCapacityConfig {
  /** Number of useful elements in batch (must be positive multiple of 32). */
  readonly nElements: number;
  /** Independent odd Gray-stride over Z/2^20 (even strides rejected fail-closed). */
  readonly oddStride: number;
  /** Independent Fibonacci ticks for Stage 1 recurrence. */
  readonly fibTicks: number;
  /** Pairwise-coprime CRT moduli `[L, Kr, Kphi]` (L <= 2^20, Kr <= 2^18, Kphi <= 2^20). */
  readonly crtModuli: readonly [number, number, number];
  /**
   * 64-bit commuting CRT depth (e.g. `1_000_000_000_000_000n` or safe integer up to 2^53-1).
   * Validated fail-closed; NEVER truncated via `>>> 0`.
   */
  readonly crtSteps: number | bigint;
  /** Raw modular increments `[rawDz, rawDrho, rawDphi]` (default `[17, 29, 43]`). */
  readonly crtDeltas?: readonly [number, number, number];
  /** Caller-chosen independent seed. */
  readonly payloadSeed: number;
  /**
   * Optional caller-provided full ABI v2 input buffer of length `8 * nElements` uint32 words
   * (`N` prefix words followed by `7` state words per element = 32 B/element).
   */
  readonly payloadWords?: Uint32Array;
  /** Execution mode: default `"fused-common-spine"` or `"literal-reversible-network"`. */
  readonly executionMode?: StackedExecutionMode;
  /** Materialize & verify full 5D FP32 disc-layer geometry (+24 B/elem). Default false. */
  readonly retainGeometry?: boolean;
  /** Materialize full 2^20 M1 swirl lookup table in GPU memory (+4 MiB; literal mode only). */
  readonly materializeSwirl1M?: boolean;
  /** Enable 4th dodecagonal vessel-ring channel (`*12` states, +3.585 bits/particle). */
  readonly useVessel?: boolean;
  /** Optional shared geometry acoustic-lens parameters (defaults match ABI v2 highline). */
  readonly acousticLens?: {
    readonly cosPhiAc?: number;
    readonly epsRadialMag?: number;
    readonly alphaZCurv?: number;
    readonly epsAxialShift?: number;
  };
  /** Execute BOTH matched strongest native GPU counterparts (`algebraic` + `bitsliced`). */
  readonly runNativeCounterparts?: boolean;
  /** Number of warm GPU iterations for sustained throughput measurement (`0` in production single-pass mode). */
  readonly warmIters?: number;
  /** Production single-pass mode: executes 1 Aquarius dispatch with 0 warm loops & 0 comparator loops. */
  readonly productionSinglePass?: boolean;
  /**
   * Explicit GPU coordination guard:
   * Must be `true` after supervisor confirms no competing GPU E2E or large compute lease.
   */
  readonly confirmGpuCoordinated?: boolean;
}

export interface StackedRuntimeWorkloadRequestExtension {
  readonly kind: "composed-capacity-workload";
  readonly residentGpuConfig?: ResidentStackedCapacityConfig;
  readonly m1LogicalStride?: number;
  readonly fibWordGroups32?: number;
  readonly fibTicks?: number;
  readonly reversibleWords?: number;
}

export interface StackedChargedTimingsMs {
  readonly shaderCompileMs: number;
  readonly bufferAllocMs: number;
  readonly hostToDeviceMs: number;
  readonly coldGpuDispatchMs: number;
  readonly warmGpuMeanMs: number;
  readonly warmGpuMedianMs: number;
  readonly deviceToHostMs: number;
  readonly verifyMs: number;
  readonly coldTotalChargedMs: number;
}

export interface StackedNativeCounterpartMetrics {
  readonly implementation:
    | "native-gpu-algebraic-fib-mat2-mod256"
    | "native-gpu-bitsliced-ripple-adder";
  readonly exactOutputContractMatched: boolean;
  readonly mismatchesVsAquarius: number;
  readonly outputDigest64: string;
  readonly timings: StackedChargedTimingsMs;
  readonly residentGpuBytes: number;
  readonly bytesPerElement: number;
  /** `nativeWarmMs / aquariusWarmMs` (>1 means Aquarius faster; <1 means native faster). Honest, unmultiplied. */
  readonly warmWallRatioVsAquarius: number | null;
  readonly coldWallRatioVsAquarius: number | null;
}

export interface StackedSeparateStructuralCounts {
  readonly discStateAlphabetBitsPerParticle: number;
  readonly independentPhaseChannels: 12;
  readonly m1LogicalTransitionsPerSweep: number;
  readonly crtComposedSteps: string;
  readonly fib200Lut3OpsPerWordTick: 16;
  readonly fib200RawNandsPerTick: 464;
  readonly rv32BarriersPerCycleContracted: 33;
  readonly rv32BarriersPerCycleRaw: 503;
  readonly logicalDepthIsNotHardwareSpeedup: true;
}

export interface ResidentStackedCapacityResult {
  readonly schema: typeof STACKED_CAPACITY_ABI_SCHEMA;
  readonly abiVersion: typeof STACKED_ABI_VERSION;
  readonly descriptorBytes: typeof STACKED_DESC_BYTES;
  readonly inputBytesPerElement: typeof STACKED_INPUT_BYTES_PER_ELEMENT;
  readonly outputBytesPerElement: typeof STACKED_OUTPUT_BYTES_PER_ELEMENT;
  readonly independentPhaseChannels: typeof STACKED_PHASE_CHANNELS;
  readonly executionMode: StackedExecutionMode;
  readonly guestExecutionSource: StackedGuestExecutionSource;
  readonly backend:
    | "metal-resident-gpu"
    | "webgpu-resident-gpu"
    | "cuda-resident-gpu"
    | "cpu-c++17-reference";
  readonly deviceName: string;
  readonly gpuExecuted: boolean;
  readonly allPassed: boolean;
  readonly unrelatedRatiosMultiplied: false;
  readonly researchTargetNote: "10^14 remains a research target, not a measured hardware speedup ratio";
  readonly energyJoules: number | null;
  readonly eligibility: StackedEligibilityAudit;
  readonly appliedCommutationFamilies: readonly EligibleTransformFamily[];
  readonly nElements: number;
  readonly oddStride: number;
  readonly fibTicks: number;
  readonly crtModuli: readonly [number, number, number];
  /** Full 64-bit CRT depth serialized as exact decimal string (never truncated). */
  readonly crtSteps: string;
  readonly retainGeometry: boolean;
  readonly materializeSwirl1M: boolean;
  readonly useVessel: boolean;
  readonly singleCommandSubmissionZeroHostRoundtrips: boolean;
  readonly rv32Stage0: {
    readonly executedOnDevice: boolean;
    readonly guestExecutionSource: StackedGuestExecutionSource;
    readonly paramWords: 0 | 9;
    readonly instructions: number;
    readonly cycles: number;
    readonly x10Stride: number | null;
    readonly x11SentinelHex: string | null;
    readonly uartOutput: string;
    readonly sysconHex: string | null;
    readonly upperRamGrowth16To32MiBOk: boolean | null;
  };
  readonly aquariusTimings: StackedChargedTimingsMs;
  readonly aquariusResidentGpuBytes: number;
  readonly aquariusBytesPerElement: number;
  readonly parity: {
    readonly outputDigest64: string;
    readonly independentFullStateErrors: number;
    readonly discRoundtripErrors: number;
    readonly m1InverseErrors: number;
    readonly crtInverseErrors: number;
    readonly bennettUncomputeErrors: number;
    readonly a10AuditErrors: number;
    readonly discardedBits: 0;
    readonly retainedAncillaBits: 0;
  };
  readonly nativeAlgebraic: StackedNativeCounterpartMetrics | null;
  readonly nativeBitsliced: StackedNativeCounterpartMetrics | null;
  readonly midpointPlan?: MidpointCapacityPlan;
  /** Full real 20 B/element (`5 * nElements` uint32) device output buffer. */
  readonly outputWords?: Uint32Array;
  readonly separateStructuralAndDepthCounts: StackedSeparateStructuralCounts;
}

export interface StackedDecodedElementOutputV2 {
  readonly gray: number;
  readonly fib: number;
  readonly reversibleMix: number;
  readonly z: number;
  readonly vessel: number;
  readonly rho: number;
  readonly phi: number;
  readonly phase12: number;
}

/**
 * Validate and normalize 64-bit CRT depth strictly without `>>> 0` truncation.
 * Rejects non-integer, negative, unsafe IEEE-754 floats (> 2^53-1), or values >= 2^64.
 */
export function normalizeCrtStepsBigInt(steps: number | bigint): bigint {
  if (typeof steps === "bigint") {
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

/** Exact xorshift32 matching `stacked_rand()` in `stacked_capacity_abi.h`. */
function stackedRandU32(state: { s: number }): number {
  let s = state.s >>> 0;
  s = (s ^ (s << 13)) >>> 0;
  s = (s ^ (s >>> 17)) >>> 0;
  s = (s ^ (s << 5)) >>> 0;
  state.s = s;
  return s;
}

/**
 * Exact 32-byte/element (8 x u32) ABI v2 full payload generator matching
 * `stacked_full_payload()` in `kernels/common/stacked_capacity_abi.h` bit-for-bit!
 * Layout: `[0 .. N-1]` prefix words, then `[N + i*7 .. N + i*7 + 6]` per-element 7 state words.
 */
export function buildStackedFullPayload(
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

/** Exact 12-bit cross-word extractor matching `stacked_phase_get()` in `stacked_capacity_abi.h`. */
export function stackedPhaseGet(buf: Uint32Array, phaseBaseOffset: number, field: number): number {
  const bit = 12 * field;
  const w = bit >>> 5;
  const off = bit & 31;
  let x = buf[phaseBaseOffset + w] >>> off;
  if (off > 20) {
    x |= buf[phaseBaseOffset + w + 1] << (32 - off);
  }
  return x & 0xfff;
}

/** Exact independent 12-channel A17 phase oracle matching `stacked_phase_reference()` in `stacked_capacity_abi.h`. */
export function stackedPhaseReference(
  buf: Uint32Array,
  phaseBaseOffset: number,
  gray: number,
  z: number,
  rho: number
): number {
  const b0 = stackedPhaseGet(buf, phaseBaseOffset, 8) ^ (gray & 0xfff);
  const b1 = stackedPhaseGet(buf, phaseBaseOffset, 9) ^ (z & 0xfff);
  const b2 = stackedPhaseGet(buf, phaseBaseOffset, 10) ^ (rho & 0xfff);
  let target = stackedPhaseGet(buf, phaseBaseOffset, 11);
  for (let c = 0; c < 12; c++) {
    const a = ((b0 >>> c) & 1) | (((b1 >>> c) & 1) << 1) | (((b2 >>> c) & 1) << 2);
    target ^= ((stackedPhaseGet(buf, phaseBaseOffset, a) >>> c) & 1) << c;
  }
  return target & 0xfff;
}

/** Unpack 5-word (20-byte) ABI v2 `StackedElementOutput`. */
export function unpackStackedElementOutputV2(
  outWordsU32: Uint32Array,
  elementIndex: number
): StackedDecodedElementOutputV2 {
  const b = elementIndex * STACKED_OUTPUT_WORDS_PER_ELEMENT;
  const w0 = outWordsU32[b] >>> 0;
  const w1 = outWordsU32[b + 1] >>> 0;
  const w2 = outWordsU32[b + 2] >>> 0;
  const w3 = outWordsU32[b + 3] >>> 0;
  const w4 = outWordsU32[b + 4] >>> 0;
  return {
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

/**
 * Exact 64-bit dual-lane FNV-1a output digest over 5-word (20-byte) ABI v2 outputs,
 * matching `stacked_digest_outputs()` in `kernels/common/stacked_capacity_abi.h` bit-for-bit!
 */
export function computeStackedOutputDigest64(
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
  return `${(h1 >>> 0).toString(16).padStart(8, "0")}${(h2 >>> 0).toString(16).padStart(8, "0")}`;
}

export interface FibMat2Mod256 {
  readonly m00: number;
  readonly m01: number;
  readonly m10: number;
  readonly m11: number;
}

export function fibMatPowMod256(ticks: number): FibMat2Mod256 {
  let r00 = 1, r01 = 0, r10 = 0, r11 = 1;
  let b00 = 0, b01 = 1, b10 = 1, b11 = 1;
  let n = (ticks >>> 0) % 384;
  while (n > 0) {
    if (n & 1) {
      const t00 = (r00 * b00 + r01 * b10) & 0xff;
      const t01 = (r00 * b01 + r01 * b11) & 0xff;
      const t10 = (r10 * b00 + r11 * b10) & 0xff;
      const t11 = (r10 * b01 + r11 * b11) & 0xff;
      r00 = t00; r01 = t01; r10 = t10; r11 = t11;
    }
    const q00 = (b00 * b00 + b01 * b10) & 0xff;
    const q01 = (b00 * b01 + b01 * b11) & 0xff;
    const q10 = (b10 * b00 + b11 * b10) & 0xff;
    const q11 = (b10 * b01 + b11 * b11) & 0xff;
    b00 = q00; b01 = q01; b10 = q10; b11 = q11;
    n >>>= 1;
  }
  return { m00: r00, m01: r01, m10: r10, m11: r11 };
}

/**
 * Exact 144-byte (36 x u32) ABI v2 `StackedRuntimeDesc` serializer matching
 * `stacked_capacity_abi.h`, `stacked_capacity_resident.metal`, `stacked_capacity_resident.wgsl`,
 * and `stacked_capacity_resident.cuh` at EVERY SINGLE BYTE OFFSET!
 */
export function encodeStackedRuntimeDescU32(
  cfg: ResidentStackedCapacityConfig,
  modInv: (odd: number) => number,
  rv32Sentinel = 0x51a7f00d
): Uint32Array {
  const buf = new ArrayBuffer(STACKED_DESC_BYTES);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);

  const sMod = (cfg.oddStride >>> 0) & STACKED_MASK_20;
  const inv7 = modInv(STACKED_SWIRL_PHYS_STRIDE);
  const encMul = Math.imul(STACKED_SWIRL_PHYS_STRIDE, modInv(sMod)) & STACKED_MASK_20;
  const decMul = Math.imul(sMod, inv7) & STACKED_MASK_20;
  const negS = (0 - sMod) & STACKED_MASK_20;
  const invEncMul = Math.imul(STACKED_SWIRL_PHYS_STRIDE, modInv(negS)) & STACKED_MASK_20;
  const invDecMul = Math.imul(negS, inv7) & STACKED_MASK_20;

  const [L, Kr, Kphi] = cfg.crtModuli;
  const [rawDz, rawDrho, rawDphi] = cfg.crtDeltas ?? [17, 29, 43];
  const steps = normalizeCrtStepsBigInt(cfg.crtSteps);
  const crtStepsLo = Number(steps & 0xffff_ffffn) >>> 0;
  const crtStepsHi = Number((steps >> 32n) & 0xffff_ffffn) >>> 0;

  const bigL = BigInt(L >>> 0);
  const bigKr = BigInt(Kr >>> 0);
  const bigKphi = BigInt(Kphi >>> 0);
  const effDz = Number(((steps % bigL) * (BigInt(rawDz >>> 0) % bigL)) % bigL) >>> 0;
  const effDrho = Number(((steps % bigKr) * (BigInt(rawDrho >>> 0) % bigKr)) % bigKr) >>> 0;
  const effDphi = Number(((steps % bigKphi) * (BigInt(rawDphi >>> 0) % bigKphi)) % bigKphi) >>> 0;
  const effDsec = cfg.useVessel ? Number(((steps % 12n) * 5n) % 12n) >>> 0 : 0;

  const isLiteral = cfg.executionMode === "literal-reversible-network";
  let flags = 0;
  if (cfg.retainGeometry) flags |= STACKED_FLAG_RETAIN_GEOMETRY;
  if (cfg.materializeSwirl1M && isLiteral) flags |= STACKED_FLAG_MATERIALIZE_SWIRL;
  if (cfg.useVessel) flags |= STACKED_FLAG_USE_VESSEL;
  if (isLiteral) flags |= STACKED_FLAG_AUDIT_A10_464;

  const fm = fibMatPowMod256(cfg.fibTicks);

  // [0..3] w0
  u32[0] = cfg.nElements >>> 0;
  u32[1] = (cfg.nElements >>> 5) >>> 0;
  u32[2] = cfg.oddStride >>> 0;
  u32[3] = cfg.fibTicks >>> 0;
  // [4..7] w1
  u32[4] = encMul >>> 0;
  u32[5] = decMul >>> 0;
  u32[6] = invEncMul >>> 0;
  u32[7] = invDecMul >>> 0;
  // [8..11] w2
  u32[8] = L >>> 0;
  u32[9] = Kr >>> 0;
  u32[10] = Kphi >>> 0;
  u32[11] = crtStepsLo;
  // [12..15] w3
  u32[12] = effDz;
  u32[13] = effDrho;
  u32[14] = effDphi;
  u32[15] = effDsec;
  // [16..19] w4
  u32[16] = cfg.payloadSeed >>> 0;
  u32[17] = 1;
  u32[18] = flags >>> 0;
  u32[19] = 1;
  // [20..23] lens (f32 — exact match with C++/Metal/CUDA/WGSL offsets 80..95!)
  f32[20] = cfg.acousticLens?.cosPhiAc ?? 0.8660254;
  f32[21] = cfg.acousticLens?.epsRadialMag ?? 0.015;
  f32[22] = cfg.acousticLens?.alphaZCurv ?? 0.12;
  f32[23] = cfg.acousticLens?.epsAxialShift ?? 0.002;
  // [24..27] fib_mat (offsets 96..111)
  u32[24] = fm.m00 >>> 0;
  u32[25] = fm.m01 >>> 0;
  u32[26] = fm.m10 >>> 0;
  u32[27] = fm.m11 >>> 0;
  // [28..31] raw_meta (offsets 112..127)
  u32[28] = rawDz >>> 0;
  u32[29] = rawDrho >>> 0;
  u32[30] = rawDphi >>> 0;
  u32[31] = rv32Sentinel >>> 0;
  // [32..35] v2_ext (offsets 128..143)
  u32[32] = crtStepsHi;
  u32[33] = 0;
  u32[34] = 0;
  u32[35] = 0;

  return u32;
}

/**
 * Independent full-state + 12-channel A17 phase oracle matching supervisor's Metal host oracle.
 * Recomputes Fib recurrence, BigInt 64-bit CRT shifts, full 20/18/20+4 residues, Gray-stride,
 * Bennett reversible mix, and all 12 independent A17 phase channels directly from raw inputs.
 */
export function verifyStackedOutputsAgainstIndependentOracle(
  cfg: ResidentStackedCapacityConfig,
  payloadU32: Uint32Array,
  outWordsU32: Uint32Array
): { errors: number; firstErrorDetail: string | null } {
  const N = cfg.nElements;
  const [L, Kr, Kphi] = cfg.crtModuli;
  const [rawDz, rawDrho, rawDphi] = cfg.crtDeltas ?? [17, 29, 43];
  const steps = normalizeCrtStepsBigInt(cfg.crtSteps);
  const bigL = BigInt(L >>> 0);
  const bigKr = BigInt(Kr >>> 0);
  const bigKphi = BigInt(Kphi >>> 0);
  const ez = Number(((steps % bigL) * (BigInt(rawDz >>> 0) % bigL)) % bigL);
  const er = Number(((steps % bigKr) * (BigInt(rawDrho >>> 0) % bigKr)) % bigKr);
  const ep = Number(((steps % bigKphi) * (BigInt(rawDphi >>> 0) % bigKphi)) % bigKphi);
  const es = cfg.useVessel ? Number(((steps % 12n) * 5n) % 12n) : 0;

  // Independent iterative Fibonacci matrix column computation mod 256
  let oa0 = 1, ob0 = 0, oa1 = 0, ob1 = 1;
  const ticksMod = (cfg.fibTicks >>> 0) % 384;
  for (let j = 0; j < ticksMod; j++) {
    const t0 = (oa0 + ob0) & 255; oa0 = ob0; ob0 = t0;
    const t1 = (oa1 + ob1) & 255; oa1 = ob1; ob1 = t1;
  }

  const seed = cfg.payloadSeed >>> 0;
  const strideMod = (cfg.oddStride >>> 0) & STACKED_MASK_20;
  const useVessel = Boolean(cfg.useVessel);
  let errors = 0;
  let firstErrorDetail: string | null = null;

  for (let i = 0; i < N; i++) {
    const stateBase = N + i * 7;
    const v0 = payloadU32[stateBase] >>> 0;
    const v1 = payloadU32[stateBase + 1] >>> 0;
    const initW = (payloadU32[i] ^ seed) >>> 0;
    const aa = initW & 255;
    const bb = (initW >>> 8) & 255;
    const fa = (oa0 * aa + oa1 * bb) & 255;
    const fb = (ob0 * aa + ob1 * bb) & 255;
    const fab = fa | (fb << 8);

    const z0 = ((v0 & 0xfffff) + fab) % L;
    const rho0 = ((((v0 >>> 20) | ((v1 & 0x3f) << 12)) & 0x3ffff) + fab) % Kr;
    const phi0 = (((v1 >>> 6) & 0xfffff) + fab) % Kphi;
    const sec0 = useVessel ? ((v1 >>> 26) & 0xf) % 12 : 0;

    const z1 = (z0 + ez) % L;
    const rho1 = (rho0 + er) % Kr;
    const phi1 = (phi0 + ep) % Kphi;
    const sec1 = useVessel ? (sec0 + es) % 12 : 0;

    const gIn = (phi1 ^ (rho1 << 5) ^ (z1 << 10) ^ fab) & STACKED_MASK_20;
    const gOut = grayWord20((grayRank20(gIn) + strideMod) & STACKED_MASK_20);
    const sInit = ((z0 ^ (rho0 << 8) ^ (phi0 << 16) ^ (fab << 4)) ^ Math.imul(i, 0x9e3779b9)) >>> 0;
    const sComp = (rotl32((sInit ^ gOut) >>> 0, 7) ^ 0xa5a55a5a) >>> 0;
    const phase12 = stackedPhaseReference(payloadU32, stateBase + 2, gOut, z1, rho1);

    const got = unpackStackedElementOutputV2(outWordsU32, i);
    if (
      got.z !== z1 ||
      got.rho !== rho1 ||
      got.phi !== phi1 ||
      got.vessel !== sec1 ||
      got.fib !== fab ||
      got.gray !== gOut ||
      got.reversibleMix !== sComp ||
      got.phase12 !== phase12
    ) {
      errors++;
      if (!firstErrorDetail) {
        firstErrorDetail = `Element ${i}: got=${JSON.stringify(got)} expected=${JSON.stringify({
          z: z1, rho: rho1, phi: phi1, vessel: sec1, fib: fab, gray: gOut, reversibleMix: sComp, phase12,
        })}`;
      }
    }
  }
  return { errors, firstErrorDetail };
}
