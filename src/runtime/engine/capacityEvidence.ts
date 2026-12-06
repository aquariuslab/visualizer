/**
 * Aquarius Unified Runtime — Passive Native Reference, Typed Comparator Audit,
 * Lowline/Highline Native Realization & 4-Dimension Capacity Evidence Contract
 * (`runtime/src/capacityEvidence.ts`)
 *
 * Implements OWNER-NATIVE-CAPACITY-014.md, FULL-CAPACITY-007.md §3–§5, and CAPACITY-GLYPH.md:
 *   1. Strict Typed Native Comparator Provenance (`validateRv32NativeComparator`,
 *      `validateComposedNativeComparator`, `validateFib200NativeComparator`):
 *      - Rejects loose numeric comparators lacking device, workload, and input/stride identity.
 *      - Rejects stale comparators after any `logicalStride`, `inputsChecked`, or `inputDigest` change.
 *      - Rejects sampled/extrapolated sequential projections (`modeled`) from measured hardware ratios.
 *      - Rejects internal Aquarius-to-Aquarius schedule contractions (Metal `3.086x`, CUDA `4.641x`)
 *        from substituting for the same-device native denominator.
 *      - Strictly separates:
 *          (a) `O(1)` matched algebraic native endpoint (`grayRank + stride -> grayWord`),
 *          (b) full sequential transition trace (`scaleFactor === 1` only), and
 *          (c) mathematical logical transition depth (`1,000,001` steps/sweep, never hardware speedup).
 *   2. First-Class `nativeCapacityRealization: { lowline, highline }`:
 *      - `lowline`: fixed complete useful workload, correctness, latency & output contract ->
 *        absolute physical resident host/GPU bytes, allocated GPU pool bytes, shared tables,
 *        workgroup SRAM, device memory utilization fraction, `24 B/word` Pass H vs `4 B/word`
 *        packed `uint32` physical byte accounting, and explicit `"missing-same-device-native-rv32-gpu-lowline"`
 *        when a same-device native GPU RV32 lowline receipt is not yet established.
 *      - `highline`: fixed physical device, power/time/VRAM budget & output contract ->
 *        all established A0–A19 native receipts at full magnitude and exact denominator (`u8` DRAM,
 *        packed `u32` DRAM, on-chip registers, LUT-6 gates, NVML net bits/J & ticks/J, independent
 *        saturated engines with zero idle particles, fracture/layering realization, and simulated
 *        monocrystalline sapphire core), never multiplying unrelated ratios.
 *   3. Passive Native Reference Registry (`resolvePassiveNativeReferences`) & Symbolic Glyph
 *      Projection (`projectCapacityGlyphState`).
 *
 * Zero Node.js built-in imports: executes identically in Node.js, Web Workers, and browsers.
 */
import {
  M1_NATIVE_HIGHLINE_018_REPORT,
  M1_NATIVE_HIGHLINE_019_J8_REPORT,
  NATIVE_COMPARATIVE_REGISTRY,
  buildNativeCapacityHeadlineSummary,
  buildPassiveNativeReferenceEntriesForCarbon,
  getInternalAquariusContractions,
  getMemoryFootprintComparisons,
  getNativeDenominatorComparisons,
  getNextArchitecturalChanges,
  getSeparateUnitResults,
  type HighlineGpuComparatorReport,
  type MemoryFootprintComparison,
  type NativeCapacityHeadlineSummary,
  type NativeComparisonEntry,
  type SeparateUnitResult,
} from "./nativeComparativeRegistry.ts";

export type EvidenceProvenanceStatus =
  | "measured-live"
  | "measured-receipt"
  | "theoretical-peak"
  | "device-spec"
  | "modeled"
  | "simulated";

export type ComparatorRole =
  | "same-device-native-denominator"
  | "cpu-compiled-netlist-reference"
  | "internal-aquarius-contraction"
  | "hardware-peak-envelope"
  | "logical-transition-depth"
  | "physical-simulation";

export interface PassiveNativeReferenceEntry {
  readonly id: string;
  readonly devicePattern: string;
  readonly deviceLabel: string;
  readonly dimension:
    | "memory"
    | "rv32-sequential"
    | "elastic-array"
    | "composed-subgraph"
    | "compiled-logic"
    | "state-density"
    | "energy";
  readonly comparatorRole: ComparatorRole;
  readonly operation: string;
  readonly precision: string;
  readonly value: number;
  readonly unit: string;
  readonly nativeDenominatorValue?: number | null;
  readonly nativeDenominatorUnit?: string | null;
  readonly ratioVsNativeDenominator?: number | null;
  readonly status: EvidenceProvenanceStatus;
  readonly sameDevice: boolean;
  readonly source: string;
  readonly assumptions: string;
}

export interface KnownHardwareDeviceSpec {
  readonly id: string;
  readonly label: string;
  readonly matchRegex: RegExp;
  readonly memoryBandwidthBytesPerSec: number | null;
  readonly fp32PeakFlopsPerSec: number | null;
  readonly defaultMemoryCapacityBytes: number | null;
  readonly measuredMetalRv32InsnsPerSec?: number;
  readonly measuredCudaRv32InsnsPerSec?: number;
  readonly measuredHostCpuParticleRv32InsnsPerSec?: number;
  readonly measuredNativeCBitwiseRv32InsnsPerSec?: number;
  readonly source: string;
}

const KNOWN_DEVICE_SPECS: readonly KnownHardwareDeviceSpec[] = [
  {
    id: "apple-m1",
    label: "Apple M1 (8-core CPU / 8-core GPU)",
    matchRegex: /\bApple M1\b|apple metal-3|Host FP32 \(arm64\)/i,
    memoryBandwidthBytesPerSec: 68.25e9,
    fp32PeakFlopsPerSec: 2.6e12,
    defaultMemoryCapacityBytes: 8 * 1024 * 1024 * 1024,
    measuredMetalRv32InsnsPerSec: 16022.9, // Wave 008 verified Apple M1 Metal A0 LUT5 (internal 3.086x over 5,192.0 503-stage baseline; 202,280.5 insns/s @ 16 engines)
    measuredHostCpuParticleRv32InsnsPerSec: 2731, // R06.json single-machine Pass H receipt
    measuredNativeCBitwiseRv32InsnsPerSec: 126417, // aquarius-rv32/boot/receipt.json: 47,804,055 insns / 378.146 s (CPU compiled C netlist)
    source:
      "Apple M1 hardware specification + runtime/receipts/A0-METAL-HARDWARE-008.json + receipts/R04.json + receipts/R06.json + aquarius-rv32/boot/receipt.json",
  },
  {
    id: "nvidia-l4",
    label: "NVIDIA L4 (Ada Lovelace, 24 GiB GDDR6)",
    matchRegex: /\bNVIDIA L4\b|\bL4\b/i,
    memoryBandwidthBytesPerSec: 300e9,
    fp32PeakFlopsPerSec: 30.3e12,
    defaultMemoryCapacityBytes: 23034 * 1024 * 1024,
    source: "NVIDIA L4 datasheet + STORAGE-CUTOVER.md verified 23,034 MiB VRAM",
  },
  {
    id: "nvidia-tesla-t4",
    label: "NVIDIA Tesla T4 (Turing, 16 GiB GDDR6)",
    matchRegex: /\bTesla T4\b|\bT4\b/i,
    memoryBandwidthBytesPerSec: 320e9,
    fp32PeakFlopsPerSec: 8.1e12,
    defaultMemoryCapacityBytes: 15360 * 1024 * 1024,
    measuredCudaRv32InsnsPerSec: 19821.84, // Wave 013 verified Tesla T4 CUDA A0 LUT5 2,000-insn cold boot (internal 4.641x over 4,271.07 503-stage baseline)
    source:
      "NVIDIA Tesla T4 specification + runtime/receipts/cuda_a0_t4_verify_013.json + aquarius-engine-opt/REPORT.md + aquarius-energy-bench/REPORT.md",
  },
  {
    id: "nvidia-v100",
    label: "NVIDIA Tesla V100 (Volta, 16/32 GiB HBM2)",
    matchRegex: /\bV100\b/i,
    memoryBandwidthBytesPerSec: 900e9,
    fp32PeakFlopsPerSec: 15.7e12,
    defaultMemoryCapacityBytes: 16 * 1024 * 1024 * 1024,
    source: "NVIDIA V100 specification + receipts/R14.json",
  },
];

export interface TypedNativeRv32Comparator {
  readonly schema: "aquarius.native-rv32-comparator.v1";
  readonly comparatorKind: "same-device-native-rv32";
  readonly deviceName: string;
  readonly executionClass: "gpu" | "cpu";
  readonly workloadId: string;
  readonly instructionsRetired: string | number;
  readonly outputDigestSha256: string;
  readonly exactOutputParityVerified: boolean;
  readonly setupAndTransferCharged: boolean;
  readonly measurementScope: "measured-same-device-full-workload";
  readonly measuredInsnsPerSec: number;
  readonly physicalResidentBytes?: number | null;
  readonly allocatedPoolBytes?: number | null;
  readonly source: string;
}

export interface TypedNativeComposedComparator {
  readonly schema: "aquarius.native-composed-comparator.v1";
  readonly comparatorKind:
    | "same-device-matched-algebraic-native-endpoint"
    | "same-device-measured-full-sequential-trace";
  readonly deviceName: string;
  readonly eligibleSubgraphClass: "z2n-odd-stride-gray-bijection";
  readonly implementation?: string;
  readonly nBits: 20;
  readonly logicalStride: number;
  readonly inputsChecked: number;
  readonly inputDigest: string;
  readonly exactOutputParityVerified: boolean;
  readonly setupAndTransferCharged: boolean;
  readonly measurementScope:
    | "measured-same-device-endpoint"
    | "measured-full-sequential-trace";
  readonly nativeTotalChargedMs: number;
  readonly source: string;
}

export interface TypedNativeFib200Comparator {
  readonly schema: "aquarius.native-fib200-comparator.v1";
  readonly comparatorKind: "same-device-native-bitwise-fib200";
  readonly deviceName: string;
  readonly machines: number;
  readonly ticks: number;
  readonly exactOutputParityVerified: boolean;
  readonly setupAndParticleCharged: boolean;
  readonly measurementScope: "measured-same-device-full-workload";
  readonly aquariusTotalChargedMs: number;
  readonly aquariusChargedMachineTicksPerSec: number;
  readonly nativeBitwiseMs: number;
  readonly nativeBitwiseMachineTicksPerSec: number;
  readonly chargedSpeedupVsNativeBitwise: number;
  readonly source: string;
}

export type ComparatorValidationStatus =
  | "not-provided"
  | "accepted-same-device-typed"
  | "rejected-untyped-loose-number"
  | "rejected-internal-aquarius-contraction"
  | "rejected-device-mismatch"
  | "rejected-backend-class-mismatch"
  | "rejected-workload-or-parity-mismatch"
  | "rejected-stale-input-or-stride-mismatch"
  | "rejected-untyped-or-extrapolated-baseline";

export interface ComparatorValidationAudit<T> {
  readonly accepted: boolean;
  readonly status: ComparatorValidationStatus;
  readonly reason: string;
  readonly comparator: T | null;
}

export interface CapacityObservationInput {
  backend: string;
  adapter: string;
  deviceName: string;
  actualMode: string;
  bufferOwnership: string;
  promptReached: boolean;
  fallbackReason: string | null;
  allocation: {
    isa: string;
    independentEngines: number;
    intraMachineWorkgroups: number;
  };
  counts: {
    coreLogicalJunctions: number;
    ramLogicalJunctions: bigint | string | number;
    totalLogicalJunctions: bigint | string | number;
    dagCriticalPathLevels: number;
    instructions: bigint | string | number;
    cycles: bigint | string | number;
    coreAllocatedParticles: number;
    totalAllocatedParticles: number;
    totalParticleOps: bigint | string | number;
    coreDiscardedBits: bigint | string | number;
  };
  memory: {
    requestedGuestBytes: number;
    committedGuestBytes: number;
    availableGuestBytes: number;
    guestMeminfoTotalKb: number | null;
    guestMeminfoAvailableKb: number | null;
    allocatedPages: number;
    dirtyPages: number;
    allocatedParticles: number;
    bitsPerParticle: number;
    usableIntegerBitsPerParticle: number;
    logicalEncodedBits: number;
    logicalRamJunctions: bigint | string | number;
    evalsPerWordRead: bigint | string | number;
    measuredResidentHostBytes: number;
    measuredGpuBufferBytes: number;
    allocatedGpuPoolBytes?: number;
    sharedTableBytes: number;
    erasureMode: string;
    retainedAncillaBits: bigint | string | number;
    discardedBits: bigint | string | number;
    bandwidthBytesPerSec: number | null;
  };
  timings: {
    fetchMs: number;
    compileMs: number;
    allocateMs: number;
    loadMs: number;
    resetMs: number;
    resetToPrefixMs: number;
    resetToPromptMs: number | null;
    syncOverheadMs: number;
    clickToPrefixMs: number;
    clickToPromptMs: number | null;
    totalExecMs: number;
  };
  errorMargin: {
    minSafetyMargin: number;
    observedErrors: number;
  };
  schedule?:
    | {
        mode: string;
        rawBarriersPerCycle: number;
        contractedBarriersPerCycle: number;
        barrierReductionRatio: number;
        setupCompileMs: number;
        scheduleTableBytes: number;
        rawCombGates?: number;
        contractedLut3Count?: number;
        workgroupSramBytes?: number;
      }
    | {
        scheduleMode: string;
        combOpsPerCycle: number;
        combLevelsPerCycle: number;
        combBarriersPerCycle: number;
        baselineRawBarriers: number;
        barrierReductionVs503: number;
        workgroupSize?: number;
        workgroupSramBytes?: number;
        zeroAtomicSram?: boolean;
        isSoftwareFallback?: boolean;
        measurementClass?: string;
        setupCompileMs?: number;
        scheduleTableBytes?: number;
      };
}

export interface PassiveReferenceContext {
  /** Optional safe device/host memory budget in bytes (`null` if unknown). */
  hostSafeBudgetBytes?: number | null;
  /** Optional physical GPU pool reservation bytes (when larger than active dirty resident bytes). */
  allocatedGpuPoolBytes?: number | null;
  /** Optional max independent engines supported by device policy (`null` if unbounded/unknown). */
  maxDeviceEngines?: number | null;
  /** Optional measured aggregate RV32 throughput across elastic engine population. */
  elasticAggregateInsnsPerSec?: number | null;
  /** Optional single-engine RV32 throughput baseline on the same device for elastic speedup ratio. */
  singleEngineBaselineInsnsPerSec?: number | null;
  /** Optional expected architectural SHA-256 digest of the live RV32 workload for comparator parity verification. */
  expectedRv32StateSha256?: string | null;
  /** Typed, provenance-verified same-device native RV32 comparator (required to populate `matchedWorkRatio`). */
  typedSameDeviceRv32Comparator?: TypedNativeRv32Comparator | null;
  /**
   * Deprecated loose numeric RV32 comparator field: rejected unless accompanied by a matching
   * `typedSameDeviceRv32Comparator` (audit records `"rejected-untyped-loose-number"`).
   */
  sameDeviceMatchedNativeInsnsPerSec?: number | null;
  sameDeviceMatchedNativeSource?: string | null;
  /** Optional live composed subgraph measurements from the same runtime session or opt-in AquariusMark. */
  composedMeasurements?: {
    m1LogicalStride?: number;
    m1InputsChecked?: number;
    m1InputDigest?: string | null;
    m1ElapsedMs?: number;
    m1SetupAndDataMs?: number;
    /** Typed same-device `O(1)` algebraic native endpoint comparator (`grayRank + stride -> grayWord`). */
    typedM1EndpointComparator?: TypedNativeComposedComparator | null;
    /** Typed same-device full sequential transition trace comparator (`scaleFactor === 1` only). */
    typedM1SequentialTraceComparator?: TypedNativeComposedComparator | null;
    /** Modeled sampled/extrapolated sequential projection ratio (never promoted to measured hardware speedup). */
    m1ExtrapolatedSequentialProjectionRatio?: number | null;
    /**
     * Deprecated loose numeric M1 baseline ms: rejected unless backed by a validated typed comparator
     * matching `(m1LogicalStride, m1InputsChecked, m1InputDigest)`.
     */
    m1UncomposedNativeMs?: number | null;
    fib200Lut3TicksPerSec?: number | null;
    fib200NativeBitwiseTicksPerSec?: number | null;
    typedFib200Comparator?: TypedNativeFib200Comparator | null;
    reversibleUncomputeZeroErasure?: boolean;
    reversibleUncomputeZeroErasureVerified?: boolean;
  };
  /** Hardware power telemetry (must remain `null` unless read from real hardware counters). */
  hostBoardWatts?: number | null;
  idleSubtractedJoulesPerInstruction?: number | null;
}

export interface NativeCapacityRealizationContract {
  readonly lowline: {
    readonly definition: string;
    readonly operationalDemonstration: "rv32ima-linux-cold-boot";
    readonly physicalFootprint: {
      readonly residentHostBytes: number;
      readonly activeResidentGpuBytes: number;
      readonly allocatedGpuPoolBytes: number;
      readonly sharedScheduleAndTableBytes: number;
      readonly workgroupSramBytes: number;
      readonly totalPhysicalResidentBytes: number;
      readonly totalPhysicalReservedBytes: number;
      readonly deviceMemoryCapacityBytes: number | null;
      readonly activeDeviceMemoryUtilizationFraction: number | null;
      readonly reservedPoolDeviceMemoryUtilizationFraction: number | null;
    };
    readonly guestWordPhysicalByteAccounting: {
      readonly codecFamily: "pass_h" | "pass_d" | "reference";
      readonly logicalParticlesPerGuestWord32: number;
      readonly aquariusPhysicalBytesPerDirtyWord32: number;
      readonly packedNativeU32BytesPerWord32: 4;
      readonly physicalBytesRatioVsPackedNativeU32: number;
      readonly particleCountConnectedToPhysicalBytes: true;
      readonly disclosure: string;
    };
    readonly sameDeviceNativeLowlineComparison: {
      readonly comparatorStatus:
        | "measured-same-device-native-rv32"
        | "missing-same-device-native-rv32-gpu-lowline";
      readonly verifiedHardwareMemorySavingsRatio: number | null;
      readonly verifiedHardwareSpeedRatio: number | null;
      readonly cpuCompiledNetlistReference: {
        readonly device: "Apple M1 CPU (1 core)";
        readonly insnsPerSec: 126417;
        readonly source: "aquarius-rv32/boot/receipt.json";
        readonly isSameDeviceGpuNativeDenominator: false;
      };
      readonly internalScheduleContractionReceipts: ReadonlyArray<{
        readonly id: string;
        readonly device: string;
        readonly baseline503InsnsPerSec: number;
        readonly contractedA0InsnsPerSec: number;
        readonly internalSpeedupRatio: number;
        readonly activeGpuResidentBytes: number;
        readonly allocatedGpuPoolBytes: number | null;
        readonly workgroupSramBytes: number;
        readonly isNativeDenominator: false;
        readonly source: string;
      }>;
    };
  };
  readonly highline: {
    readonly definition: string;
    readonly unrelatedRatiosMultiplied: false;
    readonly idleParticlesExcludedFromCompletedWork: true;
    readonly compiledLogicVsNative: {
      readonly epflLut6StructuralContraction: {
        readonly sixteen: {
          readonly benchmark: "EPFL sixteen (16M gates)";
          readonly baselineLut6Gates: 5255686;
          readonly a0Lut6Gates: 17070;
          readonly gateReductionRatio: 307.89;
          readonly depthLevels: 40;
          readonly unit: "lut6-gates";
          readonly exactEquivalenceVerified: true;
          readonly status: "measured-receipt";
          readonly source: "lsils/benchmarks#97 + aquariuslab-shared/research.json";
        };
        readonly twenty: {
          readonly benchmark: "EPFL twenty (20M gates)";
          readonly baselineLut6Gates: 6816769;
          readonly a0Lut6Gates: 16818;
          readonly gateReductionRatio: 405.33;
          readonly depthLevels: 39;
          readonly unit: "lut6-gates";
          readonly exactEquivalenceVerified: true;
          readonly status: "measured-receipt";
          readonly source: "lsils/benchmarks#101 + aquariuslab-shared/research.json";
        };
      };
      readonly fib200Lut3VsNativeBitwiseGpu: {
        readonly singleT4: {
          readonly device: "NVIDIA Tesla T4 (1x)";
          readonly sameDevice: boolean;
          readonly aquariusTicksPerSec: number;
          readonly nativeBitwiseTicksPerSec: number;
          readonly speedRatioVsNativeBitwise: number;
          readonly aquariusNetTicksPerJoule: number;
          readonly nativeNetTicksPerJoule: number;
          readonly energyRatioVsNativeBitwise: number;
          readonly lop3OpsPerTick: 16;
          readonly registerSpills: 0;
          readonly mismatches: 0;
          readonly status: "measured-receipt";
          readonly source: string;
        };
        readonly dualT4: {
          readonly device: "NVIDIA Tesla T4 (2x)";
          readonly sameDevice: boolean;
          readonly aquariusTicksPerSec: number;
          readonly nativeBitwiseTicksPerSec: number;
          readonly speedRatioVsNativeBitwise: number;
          readonly aquariusNetTicksPerJoule: number;
          readonly nativeNetTicksPerJoule: number;
          readonly energyRatioVsNativeBitwise: number;
          readonly lop3OpsPerTick: 16;
          readonly registerSpills: 0;
          readonly mismatches: 0;
          readonly status: "measured-receipt";
          readonly source: string;
        };
      };
      readonly aq8r180kSaturatedArray: {
        readonly junctionsPerMachine: 180737;
        readonly singleT4JunctionEvalsPerSec: number;
        readonly dualT4JunctionEvalsPerSec: number;
        readonly dualT4NetJunctionEvalsPerJoule: number;
        readonly status: "measured-receipt";
        readonly source: string;
      };
      readonly liveSessionFib200: {
        readonly measuredTicksPerSec: number | null;
        readonly sameDeviceChargedSpeedupVsNativeBitwise: number | null;
        readonly status: "measured-live" | "unmeasured";
      };
    };
    readonly multiChannelStateDensityVsNative: {
      readonly passG52bpEfficiencyPeak: {
        readonly bitsPerParticle: 52.0;
        readonly channels: 3;
        readonly singleT4NetBitsPerJoule: number;
        readonly dualT4NetBitsPerJoule: number;
        readonly ratioVsMatchedNativeUint8Dram1xT4: number;
        readonly ratioVsMatchedNativeUint8Dram2xT4: number;
        readonly ratioVsPackedNativeUint32Dram1xT4: number;
        readonly ratioVsPackedNativeUint32Dram2xT4: number;
        readonly ratioVsPackedNativeUint32Registers1xT4: number;
        readonly ratioVsOriginal1BitParticleBaseline: number;
        readonly verifiedChecks: number;
        readonly observedErrors: 0;
        readonly status: "measured-receipt";
        readonly source: string;
      };
      readonly passH57_585bpAlphabetCeiling: {
        readonly bitsPerParticle: number;
        readonly statesPerParticle: "216172782113783808";
        readonly channels: 4;
        readonly singleT4NetBitsPerJoule: number;
        readonly dualT4NetBitsPerJoule: number;
        readonly ratioVsMatchedNativeUint8Dram1xT4: number;
        readonly ratioVsMatchedNativeUint8Dram2xT4: number;
        readonly ratioVsPackedNativeUint32Dram1xT4: number;
        readonly ratioVsPackedNativeUint32Dram2xT4: number;
        readonly minSafetyMarginT4: number;
        readonly minSafetyMarginM1Metal: number;
        readonly verifiedChecks: number;
        readonly observedErrors: 0;
        readonly status: "measured-receipt";
        readonly source: string;
      };
      readonly dualT4VramMachineSaturation: {
        readonly aquarius200JunctionMachines: 134217728;
        readonly aquariusTotalJunctions: 26843545600;
        readonly nativePacked8BitFibMachines: 8589934592;
        readonly aquariusToNative8BitMachineCountRatio: 0.015625;
        readonly status: "measured-receipt";
        readonly source: string;
      };
    };
    readonly eligibleComposedEndpointVsNative: {
      readonly eligibleSubgraphClass: "z2n-odd-stride-gray-bijection";
      readonly logicalTransitionDepthPerSweep: number;
      readonly logicalDepthIsNotHardwareSpeedup: true;
      readonly appleM1MetalReceipt: {
        readonly statesVerified: 3145728;
        readonly stridesVerified: readonly [1, 1001, 1000001];
        readonly inverseErrors: 0;
        readonly source: "aquarius-engine-opt/repro/reversible-depth-m1/swirl-result.json";
      };
      readonly theoremA14ReversibleNetworkReceipt: {
        readonly widthBits: 20;
        readonly controlledSwaps: 2097150;
        readonly ancillaRestoredErrors: 0;
        readonly source: "aquarius-engine-opt/repro/reversible-depth-m1/network-result.json";
      };
      readonly appleM1MetalNativeComparatorReceipt: HighlineGpuComparatorReport;
      readonly appleM1MetalNativeComparatorJ8Receipt: HighlineGpuComparatorReport;
      readonly midpointEndpointLoadScalingReceipt: {
        readonly source: "runtime/receipts/MIDPOINT-PERFORMANCE-019.json";
        readonly jobsJ4KernelRate: 1499840514.9;
        readonly jobsJ8KernelRate: 1670272186.1;
        readonly aquariusKernelThroughputGainFraction: 0.1136;
        readonly jobsJ4KernelRatioVsNative: 0.248212;
        readonly jobsJ8KernelRatioVsNative: 0.267068;
        readonly jobsJ4TotalChargedRatioVsNative: 0.362684;
        readonly jobsJ8TotalChargedRatioVsNative: 0.725804;
        readonly scope: "Independent endpoint batch jobs, not RV32 engine occupancy; no proof of global optimum, energy advantage, or superiority to optimized native endpoint";
      };
      readonly stackedResidentV2AppleM1Receipt?: {
        readonly source: "runtime/receipts/STACKED-METAL-FUSED-022.json";
        readonly literalSource: "runtime/receipts/STACKED-METAL-V2-022.json";
        readonly abiVersion: 2;
        readonly inputBytesPerElement: 32;
        readonly outputBytesPerElement: 20;
        readonly independentPhaseChannels: 12;
        readonly crtRepresentedDepth: 1000000000000000;
        readonly logicalDepthIsNotHardwareSpeedup: true;
        readonly plateauElements: 1048576;
        readonly aquariusWarmGpuMs: 1.5528;
        readonly nativeAlgebraicWarmGpuMs: 0.9499;
        readonly nativeBitslicedWarmGpuMs: 2.6337;
        readonly warmRatioVsNativeAlgebraic: 0.611712;
        readonly warmRatioVsNativeBitsliced: 1.696076;
        readonly aquariusResidentGpuBytes: 87033036;
        readonly nativeResidentGpuBytes: 54526096;
        readonly outputDigest64At1M: "cc7d806687d95b82";
        readonly outputDigest64At65k: "0332d1af7530fb5d";
        readonly errors: 0;
      };
      readonly vsMatchedAlgebraicNativeEndpointRatio: number | null;
      readonly vsMeasuredFullSequentialTraceRatio: number | null;
      readonly modeledSampledSequentialProjectionRatio: number | null;
      readonly gpuNativeEndpointComparatorStatus:
        | "measured-same-device-gpu-endpoint"
        | "measured-apple-m1-metal-endpoint-receipt"
        | "pending-same-device-gpu-endpoint-receipt";
    };
    readonly independentMachinePopulation: {
      readonly activeUsefulEngines: number;
      readonly maxSupportedEngines: number | null;
      readonly aggregateUsefulInsnsPerSec: number | null;
      readonly speedupVsSingleEngine: number | null;
      readonly idleParticlesExcluded: true;
      readonly fakeSeedWorkExcluded: true;
      readonly appleM1Metal16EngineReceipt: {
        readonly engines: 16;
        readonly aggregateInsnsPerSec: 202280.5;
        readonly singleEngineInsnsPerSec: 16022.9;
        readonly scalingSpeedup: 12.624;
        readonly perEngineEfficiency: 0.789;
        readonly source: "receipts/A0-METAL-HARDWARE-008.json";
      };
      readonly sameDeviceNativePopulationComparatorStatus: "missing-same-device-native-rv32-population-comparator";
    };
    readonly fractureLayeringRealization: {
      readonly verifiedLayersImplemented: readonly string[];
      readonly interlayerMaterializationAccounted: true;
      readonly candidateCodecAndPhysicalModels: {
        readonly discLayerCodec: {
          readonly status: "candidate-codec-bounded-gpu-correctness-only";
          readonly cpuScalarRepresentationBytesPerParticle: {
            readonly threeChannel: 12;
            readonly fourChannel: 20;
            readonly sharedConstantsBytes: 128;
          };
          readonly metalWgslGpuBufferLayoutBytesPerParticle: {
            readonly coordinateBufferBytes: 24;
            readonly phaseBaseBytes: 4;
            readonly totalAllocatedBytesPerParticle: 28;
            readonly parametersBufferBytes: 152;
            readonly cpuAndGpuRepresentationsEquated: false;
          };
          readonly nativePackedU32BytesPerWord: 4;
          readonly gpuDispatchesVerified: 12;
          readonly checksVerified: 24576;
          readonly errors: 0;
          readonly nativeSpeedOrDensityClaimEstablished: false;
          readonly source: "runtime/receipts/DISC-LAYER-NATIVE-017.json";
        };
        readonly positionLoopOpticalModel: {
          readonly status: "candidate-research-simulation";
          readonly document: "SIM-POSITION-LOOP-016.md";
          readonly wetBenchFabricated: false;
          readonly nativeRuntimeClaimEstablished: false;
        };
        readonly mirroredTeslaValveExchange: {
          readonly status: "candidate-dimensionless-reference-model";
          readonly receipt: "runtime/receipts/mirrored_tesla_exchange_016.json";
          readonly physicalGeometryValidated: false;
          readonly nativeRuntimeClaimEstablished: false;
        };
      };
      readonly researchHypothesisStatus: string;
    };
    readonly physicalSapphireCoreSimulation: {
      readonly formFactor: "1 L monocrystalline Al2O3 3-um neckless cells @ 300 K";
      readonly simulatedCswapPerJoule: number;
      readonly measuredT4PackedNandOpsPerJoule: number;
      readonly simulatedVsSiliconGpuEnergyRatio: number;
      readonly status: "simulated";
      readonly source: "aquarius-engine-opt/REPORT.md §9 + receipts/R11.json";
    };
    readonly fixedCostAndMidpointCapacityAnalysis: {
      readonly schema: "aquarius.fixed-cost-capacity-analysis.v1";
      readonly source: "runtime/receipts/FIXED-COST-CAPACITY-020.json";
      readonly m1IndependentRv32Scaling: {
        readonly midlineEngines: 8;
        readonly measuredPeakGpuEngines: 16;
        readonly peakTestedEngines: 32;
        readonly singleEngineWallIps: 12711.45;
        readonly midline8EngineWallIps: 100146.05;
        readonly peak16EngineWallIps: 197798.54;
        readonly gpuHoursPerBillionWallInstructionsAt1Engine: 21.852564;
        readonly gpuHoursPerBillionWallInstructionsAtMidline8: 2.773727;
        readonly gpuHoursPerBillionWallInstructionsAtPeak16: 1.404347;
        readonly scope: "130 instructions per independent RV32 program, 16-page pool each; not full Linux instances or native comparison";
      };
      readonly t4PoolOnlyMemoryCeilings: {
        readonly availableMiB: 15360;
        readonly fullLinuxPoolMiB: 96;
        readonly logicalGuestMiB: 16;
        readonly peakReferenceResidentBytes: 40060614;
        readonly absolutePoolOnlyCount: 160;
        readonly illustrative75PercentPoolOnlyCount: 120;
        readonly illustrativeMidpointPoolOnlyCount: 60;
        readonly fullBootRecoveredCumulativeHours: 0.775323;
        readonly scope: "memory-only ceilings, not observed concurrency; exclude other GPU buffers, driver, overhead and reserve";
      };
      readonly matchedT4FixedWorkCost: {
        readonly workload: "A10 LUT3 200-junction 8-bit Fibonacci vs matched-width native bitwise CUDA bs64; 1,048,576 machines";
        readonly speedRatioVsNative: 1.142977;
        readonly log10OrdersAdvantage: 0.058038;
        readonly relativeFixedWorkCost: 0.874908;
        readonly fixedCostSavingsFraction: 0.125092;
        readonly netEnergyEfficiencyRatio: 1.128;
      };
      readonly discLayerPhaseDensity: {
        readonly priorAlphabetBits: 57.584963;
        readonly discAlphabetBits: 61.584924;
        readonly nativeGpuBytesPerParticle: 28;
        readonly discBitsPerPhysicalByte: 2.199462;
        readonly ratioToRawPackedBits: 0.274933;
        readonly simulated100DomainAlphabetBits: 277.4823;
        readonly minimumBinaryBytesFor100DomainAlphabet: 35;
        readonly scope: "sampled GPU correctness, not full alphabet enumeration or independent physical optical payload; 100 domain full-rank model requires actual joint decoding and new storage layout";
      };
      readonly conclusion: "For current matched T4 computational work the measured advantage is order 10^0, not 10^1+. M1 internal population gain is order 10^1; T4 pool-only count is order 10^2 relative to one, not matched native capacity. Actual full-Linux concurrent throughput and fixed-cost native denominator remain unmeasured.";
    };
  };
}

export interface CapacityEvidenceReport {
  readonly schema: "aquarius.capacity-evidence.v1";
  readonly passiveReferenceContract: {
    readonly parallelNativeWorkloadLaunched: false;
    readonly unrelatedRatiosMultiplied: false;
    readonly deviceMatchedSpecId: string | null;
    readonly deviceMatchedLabel: string | null;
    readonly references: PassiveNativeReferenceEntry[];
  };
  readonly comparatorAudit: {
    readonly rv32Sequential: ComparatorValidationAudit<TypedNativeRv32Comparator>;
    readonly m1MatchedEndpoint: ComparatorValidationAudit<TypedNativeComposedComparator>;
    readonly m1SequentialTrace: ComparatorValidationAudit<TypedNativeComposedComparator>;
    readonly fib200Bitwise: ComparatorValidationAudit<TypedNativeFib200Comparator>;
  };
  readonly nativeComparativeEvidence: {
    readonly schema: string;
    readonly headline: NativeCapacityHeadlineSummary;
    readonly matchedNativeComparisons: readonly NativeComparisonEntry[];
    readonly internalAquariusContractions: readonly NativeComparisonEntry[];
    readonly memoryFootprintComparisons: readonly MemoryFootprintComparison[];
    readonly separateUnitResults: readonly SeparateUnitResult[];
    readonly nextArchitecturalChanges: ReturnType<typeof getNextArchitecturalChanges>;
  };
  readonly nativeCapacityRealization: NativeCapacityRealizationContract;
  readonly dimensions: {
    readonly stateSpace: {
      readonly codecFamily: "pass_h" | "pass_d" | "reference";
      /** Research alphabet ceiling for Pass H 4ch Kv=12 (`57.585 b/p`), kept distinct from active kernel profile and 32-bit guest word payload. */
      readonly researchAlphabetBitsPerParticle: number;
      readonly activeProfileBitsPerParticle: number;
      readonly bitsPerParticle: number;
      readonly usableIntegerBitsPerParticle: number;
      readonly guestWordPayloadBits: number;
      readonly alphabetStatesPerParticle: number;
      readonly particlesPerWord32: number;
      readonly coreAllocatedParticles: number;
      readonly ramAllocatedParticles: number;
      readonly totalAllocatedParticles: number;
      readonly logicalEncodedBits: number;
      readonly minSafetyMargin: number;
      readonly observedDecodeErrors: number;
      readonly unusedStateBitsNeverAdvertisedAsGuestRam: true;
      readonly notAddressableByteMultiplier: true;
      readonly notApplicationSpeedMultiplier: true;
    };
    readonly usableMemory: {
      readonly physicalResidentHostBytes: number;
      readonly physicalResidentGpuBytes: number;
      readonly allocatedGpuPoolBytes: number;
      readonly sharedTableBytes: number;
      readonly totalPhysicalResidentBytes: number;
      readonly totalPhysicalReservedBytes: number;
      readonly hostEnvelopeBudgetBytes: number | null;
      readonly requestedGuestBytes: number;
      readonly committedGuestBytes: number;
      readonly uncommittedGuestBytes: number;
      readonly guestMeminfoTotalBytes: number | null;
      readonly guestMeminfoUsableBytes: number | null;
      readonly allocatedPages: number;
      readonly dirtyPages: number;
      readonly logicalA13RamJunctions: string;
      readonly isLogicalCircuitCountNotBytes: true;
      readonly committedToPhysicalByteRatio: number | null;
      readonly measuredBandwidthBytesPerSec: number | null;
      readonly erasureAccounting: {
        readonly mode: string;
        readonly retainedAncillaBits: string;
        readonly discardedBits: string;
      };
    };
    readonly equivalentWork: {
      readonly rv32Sequential: {
        readonly backend: string;
        readonly actualMode: string;
        readonly bufferOwnership: string;
        readonly instructionsRetired: string;
        readonly cyclesExecuted: string;
        readonly promptReached: boolean;
        readonly resetToPrefixMs: number;
        readonly resetToPromptMs: number | null;
        readonly clickToPrefixMs: number;
        readonly clickToPromptMs: number | null;
        readonly measuredInsnsPerSec: number | null;
        readonly schedule: {
          readonly mode: string;
          readonly rawBarriersPerCycle: number;
          readonly contractedBarriersPerCycle: number;
          readonly barrierReductionRatio: number;
          readonly setupCompileMs: number;
          readonly scheduleTableBytes: number;
          readonly isInternalScheduleContractionNotNativeRatio: true;
        };
        readonly sameDeviceNativeComparatorInsnsPerSec: number | null;
        readonly sameDeviceNativeComparatorSource: string | null;
        /** `null` whenever a validated typed same-device RV32 native measurement is not established. */
        readonly matchedWorkRatio: number | null;
      };
      readonly elasticPopulation: {
        readonly activeEngines: number;
        readonly maxDeviceEngines: number | null;
        readonly aggregateInsnsPerSec: number | null;
        readonly speedupVsSingleEngine: number | null;
        readonly idleParticlesExcluded: true;
      };
      readonly composedSubgraphs: {
        readonly endpointJumpRestrictedToEligibleMaps: true;
        readonly m1GrayStride: {
          readonly nBits: 20;
          readonly stateCount: 1048576;
          readonly logicalStride: number;
          readonly physicalSweeps: 1;
          readonly logicalStepsCollapsedRatio: number;
          readonly logicalDepthIsNotHardwareSpeedup: true;
          readonly measuredInputsChecked: number | null;
          readonly inputDigest: string | null;
          readonly measuredElapsedMs: number | null;
          readonly setupAndDataMs: number | null;
          readonly equivalentLogicalStepsPerSec: number | null;
          /** Flagship composed comparison: Aquarius single-sweep vs strong `O(1)` algebraic native endpoint. */
          readonly measuredWallSpeedupVsMatchedNativeEndpoint: number | null;
          /** Full sequential transition trace speedup (`scaleFactor === 1` only; never sampled projection). */
          readonly measuredWallSpeedupVsFullSequentialTrace: number | null;
          /** Sampled/extrapolated sequential projection (`status: "modeled"`, never promoted to measured speedup). */
          readonly extrapolatedSequentialProjectionRatio: number | null;
          /** Preserved alias: populated ONLY when `measuredWallSpeedupVsFullSequentialTrace !== null`. */
          readonly measuredWallSpeedupVsUncomposedNative: number | null;
          readonly status: EvidenceProvenanceStatus;
          readonly source: string;
        };
        readonly fib200A10Lut3: {
          readonly rawNandEvalsPerTick: 464;
          readonly contractedLut3OpsPerTick: 15;
          readonly opContractionRatio: number;
          readonly measuredTicksPerSec: number | null;
          readonly sameDeviceLut3VsBitwiseSpeedup: number | null;
          readonly status: EvidenceProvenanceStatus;
          readonly source: string;
        };
      };
    };
    readonly energyAndQuotient: {
      readonly hostPowerCountersAvailable: boolean;
      readonly measuredHostBoardWatts: number | null;
      readonly measuredIdleSubtractedJoulesPerInstruction: number | null;
      readonly reversibleUncomputeZeroErasureVerified: boolean;
      readonly passiveGpuPowerReceipts: Array<{
        readonly id: string;
        readonly device: string;
        readonly sameDevice: boolean;
        readonly grossWatts: number;
        readonly idleSubtractedNetWatts: number;
        readonly ratePerSec: number;
        readonly netNanojoulesPerOp: number;
        readonly status: "measured-receipt";
        readonly source: string;
      }>;
      readonly physicalSapphireProjection: {
        readonly formFactor: "SapphireShadowCore";
        readonly theorem: "A18(c) quotient across virtual and physical media";
        readonly status: "simulated";
        readonly sourceReceipt: "receipts/R11.json";
      };
    };
  };
}

export interface CapacityGlyphState {
  readonly schema: "aquarius.capacity-glyph.v1";
  /** Left: fixed host resource envelope; filled cells track allocated memory, NEVER fabricated watts. */
  readonly hostEnvelope: {
    readonly totalCells: number;
    readonly filledCells: number;
    readonly allocatedFraction: number | null;
    readonly physicalResidentBytes: number;
    readonly hostBudgetBytes: number | null;
  };
  /** Centre: live particle engine population + nested payload/alphabet contours. */
  readonly enginePopulation: {
    readonly liveEngines: number;
    readonly renderedGlyphMarks: number;
    readonly enginesPerMark: number;
    readonly payloadSubdivisionsFilled: number;
    readonly payloadSubdivisionsTotal: number;
    /** Distinct nested contour for log2(alphabet) density (`57.585 b/p` vs `16 b/p`), never drawn as free RAM. */
    readonly alphabetContourNormalized: number;
    readonly committedMemoryContourNormalized: number;
  };
  /** Right: equivalent completed work field + adaptive orders-of-magnitude scale (never clamped at 2x). */
  readonly equivalentWorkField: {
    readonly scaleMode: "empty-unverified" | "linear" | "log10-orders-of-magnitude";
    readonly ordersOfMagnitudeSpan: number;
    readonly activeWorkUnits: number;
    readonly maxFieldUnits: number;
    readonly activeWorkExtentNormalized: number;
    readonly ratioAvailable: boolean;
    readonly passiveNativeOutlineUnit: number | null;
    readonly passiveNativeOutlineNormalized: number | null;
    readonly orderTickPositionsNormalized: number[];
    readonly exceedsPassiveNativeOutline: boolean;
    readonly matchedWorkRatio: number | null;
    readonly verifiedComposedWorkRatio: number | null;
  };
  /** Raw numeric quantities with conventional unit symbols only (`B`, `MiB`, `b/p`, `op/s`, `×`), zero prose labels. */
  readonly rawNumericQuantities: {
    readonly residentMemory: string;
    readonly committedGuestMemory: string;
    readonly usableGuestMemory: string | null;
    readonly engineCount: string;
    readonly particleDensity: string;
    readonly rv32Throughput: string | null;
    readonly matchedWorkRatio: string | null;
  };
  readonly animateDeltas: {
    readonly allocationChanged: boolean;
    readonly memoryChanged: boolean;
    readonly executionChanged: boolean;
  };
  readonly accessibleDetail: {
    readonly backendSummary: string;
    readonly memorySummary: string;
    readonly workSummary: string;
    readonly passiveReferenceDisclosure: string;
    readonly aquariusMarkHref: string;
  };
}

function toBigIntSafe(v: bigint | string | number): bigint {
  if (typeof v === "bigint") return v;
  if (typeof v === "number") return BigInt(Math.trunc(v));
  return BigInt(v);
}

function formatCompactBytesSymbol(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "0 B";
  if (bytes >= 1024 * 1024 * 1024) {
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
  }
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
  }
  if (bytes >= 1024) {
    return `${(bytes / 1024).toFixed(1)} KiB`;
  }
  return `${Math.round(bytes)} B`;
}

function formatCompactRateSymbol(rate: number, unit: string): string {
  if (rate >= 1e9) return `${(rate / 1e9).toFixed(2)} G${unit}`;
  if (rate >= 1e6) return `${(rate / 1e6).toFixed(2)} M${unit}`;
  if (rate >= 1e3) return `${(rate / 1e3).toFixed(2)} k${unit}`;
  return `${Math.round(rate)} ${unit}`;
}

export function matchKnownDeviceSpec(deviceName: string): KnownHardwareDeviceSpec | null {
  for (const spec of KNOWN_DEVICE_SPECS) {
    if (spec.matchRegex.test(deviceName)) {
      return spec;
    }
  }
  return null;
}

function isCpuBackendName(backend: string): boolean {
  const b = backend.toLowerCase();
  return b.startsWith("cpu-") || b === "reference";
}

function devicesMatchForComparator(
  obsBackend: string,
  obsDeviceName: string,
  comparatorDeviceName: string
): boolean {
  const compTrim = (comparatorDeviceName ?? "").trim();
  if (!compTrim) return false;
  if (compTrim === "same-session-host") {
    return isCpuBackendName(obsBackend);
  }
  const obsSpec = matchKnownDeviceSpec(obsDeviceName);
  const compSpec = matchKnownDeviceSpec(compTrim);
  if (obsSpec && compSpec) {
    return obsSpec.id === compSpec.id;
  }
  const a = obsDeviceName.trim().toLowerCase();
  const b = compTrim.toLowerCase();
  return Boolean(a && b && (a === b || a.includes(b) || b.includes(a)));
}

function looksLikeInternalAquariusContraction(source: string): boolean {
  const s = (source ?? "").toLowerCase();
  return (
    s.includes("internal-aquarius-contraction") ||
    s.includes("503-stage") ||
    s.includes("vs 503") ||
    s.includes("3.086x") ||
    s.includes("4.641x")
  );
}

/**
 * Validate a typed same-device native RV32 comparator against live observation provenance.
 * Rejects loose numbers, internal Aquarius contractions, CPU-vs-GPU mismatches, and unverified parity.
 */
export function validateRv32NativeComparator(
  obs: Pick<CapacityObservationInput, "backend" | "deviceName" | "counts">,
  ctx: Pick<
    PassiveReferenceContext,
    | "typedSameDeviceRv32Comparator"
    | "sameDeviceMatchedNativeInsnsPerSec"
    | "sameDeviceMatchedNativeSource"
    | "expectedRv32StateSha256"
  >
): ComparatorValidationAudit<TypedNativeRv32Comparator> {
  const typed = ctx.typedSameDeviceRv32Comparator ?? null;
  if (!typed) {
    if (
      ctx.sameDeviceMatchedNativeInsnsPerSec !== undefined &&
      ctx.sameDeviceMatchedNativeInsnsPerSec !== null
    ) {
      if (looksLikeInternalAquariusContraction(ctx.sameDeviceMatchedNativeSource ?? "")) {
        return {
          accepted: false,
          status: "rejected-internal-aquarius-contraction",
          reason:
            "Rejected internal Aquarius schedule contraction ratio; headline denominator requires native execution on the same device.",
          comparator: null,
        };
      }
      return {
        accepted: false,
        status: "rejected-untyped-loose-number",
        reason:
          "Rejected untyped numeric sameDeviceMatchedNativeInsnsPerSec lacking device, workload, and output-digest provenance.",
        comparator: null,
      };
    }
    return {
      accepted: false,
      status: "not-provided",
      reason: "No same-device native RV32 comparator provided for this session.",
      comparator: null,
    };
  }

  if (
    typed.schema !== "aquarius.native-rv32-comparator.v1" ||
    typed.comparatorKind !== "same-device-native-rv32"
  ) {
    return {
      accepted: false,
      status: "rejected-workload-or-parity-mismatch",
      reason: "Invalid RV32 comparator schema or comparatorKind.",
      comparator: null,
    };
  }

  if (looksLikeInternalAquariusContraction(typed.source)) {
    return {
      accepted: false,
      status: "rejected-internal-aquarius-contraction",
      reason:
        "Comparator source describes an internal Aquarius schedule contraction rather than native execution.",
      comparator: null,
    };
  }

  const obsIsCpu = isCpuBackendName(obs.backend);
  if ((obsIsCpu && typed.executionClass !== "cpu") || (!obsIsCpu && typed.executionClass !== "gpu")) {
    return {
      accepted: false,
      status: "rejected-backend-class-mismatch",
      reason: `Comparator executionClass (${typed.executionClass}) does not match active backend (${obs.backend}).`,
      comparator: null,
    };
  }

  if (!devicesMatchForComparator(obs.backend, obs.deviceName, typed.deviceName)) {
    return {
      accepted: false,
      status: "rejected-device-mismatch",
      reason: `Comparator device (${typed.deviceName}) does not match active device (${obs.deviceName}).`,
      comparator: null,
    };
  }

  if (
    !typed.exactOutputParityVerified ||
    !typed.setupAndTransferCharged ||
    typed.measurementScope !== "measured-same-device-full-workload" ||
    !typed.workloadId ||
    !typed.outputDigestSha256 ||
    !(typed.measuredInsnsPerSec > 0)
  ) {
    return {
      accepted: false,
      status: "rejected-workload-or-parity-mismatch",
      reason:
        "Comparator requires exactOutputParityVerified=true, setupAndTransferCharged=true, non-empty workloadId/outputDigestSha256, and measured-same-device-full-workload scope.",
      comparator: null,
    };
  }

  const obsInsns = toBigIntSafe(obs.counts.instructions).toString();
  const compInsns = toBigIntSafe(typed.instructionsRetired).toString();
  if (obsInsns !== "0" && compInsns !== obsInsns) {
    return {
      accepted: false,
      status: "rejected-workload-or-parity-mismatch",
      reason: `Comparator retired instructions (${compInsns}) do not match live workload (${obsInsns}).`,
      comparator: null,
    };
  }

  if (
    ctx.expectedRv32StateSha256 &&
    typed.outputDigestSha256.toLowerCase() !== ctx.expectedRv32StateSha256.toLowerCase()
  ) {
    return {
      accepted: false,
      status: "rejected-workload-or-parity-mismatch",
      reason: "Comparator outputDigestSha256 does not match live architectural state SHA-256.",
      comparator: null,
    };
  }

  return {
    accepted: true,
    status: "accepted-same-device-typed",
    reason: "Verified same-device native RV32 comparator with matched instructions and output digest.",
    comparator: typed,
  };
}

/**
 * Validate a typed same-device composed M1 Gray-stride comparator (either matched algebraic endpoint
 * or measured full sequential trace). Prevents stale comparators after input/stride changes and
 * rejects sampled/extrapolated projections.
 */
export function validateComposedNativeComparator(
  obs: Pick<CapacityObservationInput, "backend" | "deviceName">,
  expectedKind:
    | "same-device-matched-algebraic-native-endpoint"
    | "same-device-measured-full-sequential-trace",
  cm: PassiveReferenceContext["composedMeasurements"] | undefined,
  candidate: TypedNativeComposedComparator | null | undefined
): ComparatorValidationAudit<TypedNativeComposedComparator> {
  if (!candidate) {
    if (
      expectedKind === "same-device-measured-full-sequential-trace" &&
      cm?.m1UncomposedNativeMs !== undefined &&
      cm.m1UncomposedNativeMs !== null
    ) {
      return {
        accepted: false,
        status: "rejected-untyped-or-extrapolated-baseline",
        reason:
          "Rejected loose numeric m1UncomposedNativeMs; requires TypedNativeComposedComparator with exact stride/inputs/inputDigest match and full measured scope.",
        comparator: null,
      };
    }
    return {
      accepted: false,
      status: "not-provided",
      reason: `No typed ${expectedKind} comparator provided.`,
      comparator: null,
    };
  }

  if (
    candidate.schema !== "aquarius.native-composed-comparator.v1" ||
    candidate.comparatorKind !== expectedKind ||
    candidate.eligibleSubgraphClass !== "z2n-odd-stride-gray-bijection" ||
    candidate.nBits !== 20
  ) {
    return {
      accepted: false,
      status: "rejected-workload-or-parity-mismatch",
      reason: `Comparator schema/kind mismatch for ${expectedKind}.`,
      comparator: null,
    };
  }

  const expectedScope =
    expectedKind === "same-device-matched-algebraic-native-endpoint"
      ? "measured-same-device-endpoint"
      : "measured-full-sequential-trace";
  if (candidate.measurementScope !== expectedScope) {
    return {
      accepted: false,
      status: "rejected-untyped-or-extrapolated-baseline",
      reason: `Comparator measurementScope (${candidate.measurementScope}) is not ${expectedScope}.`,
      comparator: null,
    };
  }

  if (!devicesMatchForComparator(obs.backend, obs.deviceName, candidate.deviceName)) {
    return {
      accepted: false,
      status: "rejected-device-mismatch",
      reason: `Comparator device (${candidate.deviceName}) does not match active session device (${obs.deviceName}, backend=${obs.backend}).`,
      comparator: null,
    };
  }

  const liveStride = cm?.m1LogicalStride;
  const liveInputs = cm?.m1InputsChecked;
  const liveDigest = cm?.m1InputDigest ?? null;
  if (
    liveStride === undefined ||
    liveInputs === undefined ||
    !liveDigest ||
    candidate.logicalStride !== liveStride ||
    candidate.inputsChecked !== liveInputs ||
    candidate.inputDigest !== liveDigest
  ) {
    return {
      accepted: false,
      status: "rejected-stale-input-or-stride-mismatch",
      reason:
        "Comparator (logicalStride, inputsChecked, inputDigest) does not match current M1 workload; stale comparator invalidated.",
      comparator: null,
    };
  }

  if (
    !candidate.exactOutputParityVerified ||
    !candidate.setupAndTransferCharged ||
    !(candidate.nativeTotalChargedMs > 0)
  ) {
    return {
      accepted: false,
      status: "rejected-workload-or-parity-mismatch",
      reason:
        "Comparator requires exactOutputParityVerified=true, setupAndTransferCharged=true, and positive nativeTotalChargedMs.",
      comparator: null,
    };
  }

  return {
    accepted: true,
    status: "accepted-same-device-typed",
    reason: `Verified ${expectedKind} on matching device, stride (${liveStride}), inputs (${liveInputs}), and inputDigest (${liveDigest}).`,
    comparator: candidate,
  };
}

/**
 * Validate a typed same-device Fib200 LUT-3 vs native bitwise comparator.
 */
export function validateFib200NativeComparator(
  obs: Pick<CapacityObservationInput, "backend" | "deviceName">,
  candidate: TypedNativeFib200Comparator | null | undefined
): ComparatorValidationAudit<TypedNativeFib200Comparator> {
  if (!candidate) {
    return {
      accepted: false,
      status: "not-provided",
      reason: "No typed same-device Fib200 native comparator provided.",
      comparator: null,
    };
  }
  if (
    candidate.schema !== "aquarius.native-fib200-comparator.v1" ||
    candidate.comparatorKind !== "same-device-native-bitwise-fib200" ||
    candidate.measurementScope !== "measured-same-device-full-workload"
  ) {
    return {
      accepted: false,
      status: "rejected-workload-or-parity-mismatch",
      reason: "Invalid Fib200 native comparator schema or scope.",
      comparator: null,
    };
  }
  if (!devicesMatchForComparator(obs.backend, obs.deviceName, candidate.deviceName)) {
    return {
      accepted: false,
      status: "rejected-device-mismatch",
      reason: `Fib200 comparator device (${candidate.deviceName}) does not match active device (${obs.deviceName}).`,
      comparator: null,
    };
  }
  if (
    !candidate.exactOutputParityVerified ||
    !candidate.setupAndParticleCharged ||
    !(candidate.machines > 0) ||
    !(candidate.ticks > 0) ||
    !(candidate.chargedSpeedupVsNativeBitwise > 0)
  ) {
    return {
      accepted: false,
      status: "rejected-workload-or-parity-mismatch",
      reason: "Fib200 comparator requires exact output parity and charged setup/particle timing.",
      comparator: null,
    };
  }
  return {
    accepted: true,
    status: "accepted-same-device-typed",
    reason: `Verified same-device Fib200 comparator (${candidate.machines} machines × ${candidate.ticks} ticks).`,
    comparator: candidate,
  };
}

/**
 * Resolve passive native reference entries from known hardware specs and established A0–A19 receipts
 * without running any parallel native benchmark loop.
 */
export function resolvePassiveNativeReferences(
  deviceName: string
): { matchedSpec: KnownHardwareDeviceSpec | null; entries: PassiveNativeReferenceEntry[] } {
  const matchedSpec = matchKnownDeviceSpec(deviceName);
  const entries: PassiveNativeReferenceEntry[] = [];

  if (matchedSpec) {
    if (matchedSpec.memoryBandwidthBytesPerSec !== null) {
      entries.push({
        id: `${matchedSpec.id}-mem-bw-peak`,
        devicePattern: matchedSpec.id,
        deviceLabel: matchedSpec.label,
        dimension: "memory",
        comparatorRole: "hardware-peak-envelope",
        operation: "DRAM peak memory bandwidth",
        precision: "bytes",
        value: matchedSpec.memoryBandwidthBytesPerSec,
        unit: "B/s",
        status: "theoretical-peak",
        sameDevice: true,
        source: matchedSpec.source,
        assumptions: "Advertised hardware memory bus peak; not an application workload measurement.",
      });
    }
    if (matchedSpec.fp32PeakFlopsPerSec !== null) {
      entries.push({
        id: `${matchedSpec.id}-fp32-peak`,
        devicePattern: matchedSpec.id,
        deviceLabel: matchedSpec.label,
        dimension: "elastic-array",
        comparatorRole: "hardware-peak-envelope",
        operation: "GPU FP32 arithmetic peak",
        precision: "FP32",
        value: matchedSpec.fp32PeakFlopsPerSec,
        unit: "FLOP/s",
        status: "theoretical-peak",
        sameDevice: true,
        source: matchedSpec.source,
        assumptions: "Theoretical shader FMA peak; distinct from retired RV32 instructions.",
      });
    }
    if (matchedSpec.measuredNativeCBitwiseRv32InsnsPerSec !== undefined) {
      entries.push({
        id: `${matchedSpec.id}-rv32-native-c-netlist`,
        devicePattern: matchedSpec.id,
        deviceLabel: matchedSpec.label,
        dimension: "rv32-sequential",
        comparatorRole: "cpu-compiled-netlist-reference",
        operation: "Compiled C bitwise RV32IMA 41,667-junction netlist cold boot (1 CPU core)",
        precision: "uint32/uint64 bitwise",
        value: matchedSpec.measuredNativeCBitwiseRv32InsnsPerSec,
        unit: "insns/s",
        status: "measured-receipt",
        sameDevice: true,
        source: "aquarius-rv32/boot/receipt.json (47,804,055 insns in 378.146 s)",
        assumptions:
          "Single-core native C compiled Theorem A10 netlist on CPU; distinct from same-device GPU native RV32 execution.",
      });
    }
    if (matchedSpec.measuredMetalRv32InsnsPerSec !== undefined) {
      entries.push({
        id: `${matchedSpec.id}-rv32-metal-pass-h`,
        devicePattern: matchedSpec.id,
        deviceLabel: matchedSpec.label,
        dimension: "rv32-sequential",
        comparatorRole: "internal-aquarius-contraction",
        operation: "Metal GPU Pass H A0 LUT5 RV32IMA Linux boot prefix (2,000 insns, 35 barriers)",
        precision: "FP32 EFT 5D particle",
        value: matchedSpec.measuredMetalRv32InsnsPerSec,
        unit: "insns/s",
        nativeDenominatorValue: 5192.0,
        nativeDenominatorUnit: "insns/s (503-barrier Aquarius baseline)",
        ratioVsNativeDenominator: null,
        status: "measured-receipt",
        sameDevice: true,
        source: "runtime/receipts/A0-METAL-HARDWARE-008.json",
        assumptions:
          "Internal Aquarius 3.086x A0 contraction over 5,192.0 insns/s 503-barrier Metal baseline; NOT a native denominator.",
      });
    }
    if (matchedSpec.measuredCudaRv32InsnsPerSec !== undefined) {
      entries.push({
        id: `${matchedSpec.id}-rv32-cuda-a0-pass-h`,
        devicePattern: matchedSpec.id,
        deviceLabel: matchedSpec.label,
        dimension: "rv32-sequential",
        comparatorRole: "internal-aquarius-contraction",
        operation: "CUDA GPU Pass H A0 LUT5 RV32IMA Linux boot prefix (2,000 insns, 35 barriers)",
        precision: "FP32 EFT 5D particle",
        value: matchedSpec.measuredCudaRv32InsnsPerSec,
        unit: "insns/s",
        nativeDenominatorValue: 4271.07,
        nativeDenominatorUnit: "insns/s (503-barrier Aquarius baseline)",
        ratioVsNativeDenominator: null,
        status: "measured-receipt",
        sameDevice: true,
        source: "runtime/receipts/cuda_a0_t4_verify_013.json",
        assumptions:
          "Internal Aquarius 4.641x A0 contraction over 4,271.07 insns/s 503-barrier CUDA baseline; NOT a native denominator.",
      });
    }
  }

  const isT4 = matchedSpec?.id === "nvidia-tesla-t4";
  const isM1 = matchedSpec?.id === "apple-m1";

  entries.push(
    {
      id: "epfl-twenty-a0-lut6-contraction",
      devicePattern: "circuit-synthesis",
      deviceLabel: "EPFL Combinational Benchmark (twenty)",
      dimension: "compiled-logic",
      comparatorRole: "same-device-native-denominator",
      operation: "Theorem A0 LUT-6 cone synthesis vs baseline LUT-6 mapping (6,816,769 -> 16,818 LUT-6)",
      precision: "exact boolean equivalence",
      value: 16_818,
      unit: "lut6-gates",
      nativeDenominatorValue: 6_816_769,
      nativeDenominatorUnit: "lut6-gates",
      ratioVsNativeDenominator: 405.33,
      status: "measured-receipt",
      sameDevice: false,
      source: "lsils/benchmarks#101 + aquariuslab-shared/research.json",
      assumptions: "Structural LUT-6 gate count reduction (405.33x fewer LUT-6, 307.89x on sixteen); unit is LUT-6 gates, not runtime wall speedup.",
    },
    {
      id: "t4-fib200-lut3-vs-native-bitwise-1gpu",
      devicePattern: "nvidia-tesla-t4",
      deviceLabel: "NVIDIA Tesla T4 (1 GPU)",
      dimension: "compiled-logic",
      comparatorRole: "same-device-native-denominator",
      operation: "200-junction Fib 16-LOP3 LUT-3 vs matched-width native C bitwise ripple adder",
      precision: "32-lane bit-sliced exact",
      value: 5.425e12,
      unit: "machine-ticks/s",
      nativeDenominatorValue: 4.883e12,
      nativeDenominatorUnit: "machine-ticks/s",
      ratioVsNativeDenominator: 1.111,
      status: "measured-receipt",
      sameDevice: isT4,
      source: "aquarius-engine-opt/REPORT.md §3.1 + aquarius-energy-bench/REPORT.md",
      assumptions: "Same-device T4 GPU saturated shootout (1.111x speed, 1.091x net ticks/J on 1x T4; 1.143x speed, 1.134x net ticks/J on 2x T4; 0 spills, 0 mismatches).",
    },
    {
      id: "t4-pass-g-52bp-vs-native-dram-1gpu",
      devicePattern: "nvidia-tesla-t4",
      deviceLabel: "NVIDIA Tesla T4 (1 GPU)",
      dimension: "state-density",
      comparatorRole: "same-device-native-denominator",
      operation: "Pass G 52.00 b/p 3-channel roundtrip net bits/J vs native uint8 & packed uint32 GPU DRAM",
      precision: "FP32 3-channel (52.00 b/p)",
      value: 1.841e10,
      unit: "net-bits/J",
      nativeDenominatorValue: 2.368e10,
      nativeDenominatorUnit: "net-bits/J (packed uint32 GPU DRAM)",
      ratioVsNativeDenominator: 0.777,
      status: "measured-receipt",
      sameDevice: isT4,
      source: "aquarius-engine-opt/REPORT.md §3.2–§3.3",
      assumptions:
        "2.095x (1x T4) / 2.293x (2x T4) vs matched uint8 K=12 GPU DRAM (8.788e9 / 8.037e9 net b/J); 0.777x / 0.746x vs packed uint32 GPU DRAM (2.368e10 / 2.471e10 net b/J); 0.0281x vs packed uint32 registers (6.560e11 net b/J); 0 errors across 8.437e13 checks.",
    },
    {
      id: "t4-pass-h-57.6bp-1gpu",
      devicePattern: "nvidia-tesla-t4",
      deviceLabel: "NVIDIA Tesla T4 (1 GPU)",
      dimension: "energy",
      comparatorRole: "same-device-native-denominator",
      operation: "Pass H 57.585 b/p 4-channel Kv=12 EFT particle roundtrip (1.483e10 net bits/J)",
      precision: "FP32 EFT 5D (57.585 b/p)",
      value: 9_294_891_718,
      unit: "particles/s",
      nativeDenominatorValue: 2.368e10,
      nativeDenominatorUnit: "net-bits/J (packed uint32 GPU DRAM)",
      ratioVsNativeDenominator: 0.626,
      status: "measured-receipt",
      sameDevice: isT4,
      source: "runtime/fixtures/geometry/historical_baselines.json + aquarius-engine-opt/REPORT.md §3.2",
      assumptions:
        "Idle-subtracted NVML board power on Tesla T4 (67.03 W gross, 36.26 W net; 1.687x vs uint8 GPU DRAM, 0.626x vs packed uint32 GPU DRAM, min_margin=9.51x, 0 errors across 8.357e13 checks).",
    },
    {
      id: "m1-gray-stride-1m-receipt",
      devicePattern: "apple-m1",
      deviceLabel: "Apple M1 Metal GPU",
      dimension: "composed-subgraph",
      comparatorRole: "logical-transition-depth",
      operation: "M1 single-sweep Gray-stride bijection (stride 1,000,001 across 1,048,576 states)",
      precision: "20-bit reversible ring",
      value: 1_000_001,
      unit: "steps/sweep",
      status: "measured-receipt",
      sameDevice: isM1,
      source: "aquarius-engine-opt/repro/reversible-depth-m1/swirl-result.json",
      assumptions:
        "Logical transition depth collapsed into 1 modular sweep on Z/2^20; never reported as hardware wall speedup without matched same-device native endpoint timing.",
    },
    {
      id: "m1-a14-reversible-network-receipt",
      devicePattern: "apple-m1",
      deviceLabel: "Apple M1 Metal GPU",
      dimension: "composed-subgraph",
      comparatorRole: "logical-transition-depth",
      operation: "Theorem A14 compute-copy-uncompute reversible network (2,097,150 controlled swaps)",
      precision: "20-bit reversible network",
      value: 2_097_150,
      unit: "controlled-swaps",
      status: "measured-receipt",
      sameDevice: isM1,
      source: "aquarius-engine-opt/repro/reversible-depth-m1/network-result.json",
      assumptions: "Exact ancilla restoration verified (0 errors); structural reversible depth receipt.",
    },
    {
      id: "sapphire-1l-core-simulation",
      devicePattern: "monocrystalline-sapphire-300k",
      deviceLabel: "1 L Monocrystalline Sapphire Core (3-um cells @ 300 K)",
      dimension: "energy",
      comparatorRole: "physical-simulation",
      operation: "Theorem A18(c) neckless acoustic CSWAP vs measured Tesla T4 packed NAND",
      precision: "physical acoustic simulation",
      value: 1.165e19,
      unit: "CSWAP/J",
      nativeDenominatorValue: 1.731e12,
      nativeDenominatorUnit: "NAND-ops/J (measured Tesla T4)",
      ratioVsNativeDenominator: 6.73e6,
      status: "simulated",
      sameDevice: false,
      source: "aquarius-engine-opt/REPORT.md §9 + receipts/R11.json",
      assumptions: "Physical sapphire simulation (status=simulated); kept strictly distinct from silicon GPU execution.",
    }
  );

  // Append matched-denominator entries (both positive and negative) from nativeComparativeRegistry
  const existingIds = new Set(entries.map((e) => e.id));
  for (const regEntry of buildPassiveNativeReferenceEntriesForCarbon(deviceName)) {
    if (!existingIds.has(regEntry.id)) {
      entries.push({
        ...regEntry,
        comparatorRole: "same-device-native-denominator",
      });
      existingIds.add(regEntry.id);
    }
  }

  return { matchedSpec, entries };
}

/**
 * Build the complete 4-dimension `CapacityEvidenceReport` + `nativeCapacityRealization`
 * (`lowline` & `highline`) from a live `RuntimeObservation` and passive reference context
 * without launching any competing workload.
 */
export function buildCapacityEvidenceReport(
  obs: CapacityObservationInput,
  ctx: PassiveReferenceContext = {}
): CapacityEvidenceReport {
  const { matchedSpec, entries } = resolvePassiveNativeReferences(obs.deviceName);

  const codecFamily: "pass_h" | "pass_d" | "reference" =
    obs.memory.bitsPerParticle > 30
      ? "pass_h"
      : obs.memory.bitsPerParticle > 0
        ? "pass_d"
        : "reference";
  const particlesPerWord32 =
    codecFamily === "pass_h" ? 1 : codecFamily === "pass_d" ? 2 : 0;
  const alphabetStatesPerParticle =
    obs.memory.bitsPerParticle > 0 ? Math.pow(2, obs.memory.bitsPerParticle) : 1;

  const activeGpuBytes = obs.memory.measuredGpuBufferBytes;
  const allocatedGpuPoolBytes = Math.max(
    activeGpuBytes,
    ctx.allocatedGpuPoolBytes ?? obs.memory.allocatedGpuPoolBytes ?? activeGpuBytes
  );
  const totalPhysicalResidentBytes =
    obs.memory.measuredResidentHostBytes + activeGpuBytes + obs.memory.sharedTableBytes;
  const totalPhysicalReservedBytes =
    obs.memory.measuredResidentHostBytes + allocatedGpuPoolBytes + obs.memory.sharedTableBytes;

  const hostBudget =
    ctx.hostSafeBudgetBytes !== undefined
      ? ctx.hostSafeBudgetBytes
      : matchedSpec?.defaultMemoryCapacityBytes ?? null;

  const committedToPhysicalByteRatio =
    obs.memory.committedGuestBytes > 0 && totalPhysicalResidentBytes > 0
      ? Number((obs.memory.committedGuestBytes / totalPhysicalResidentBytes).toFixed(4))
      : null;

  const insnsBig = toBigIntSafe(obs.counts.instructions);
  const cyclesBig = toBigIntSafe(obs.counts.cycles);
  const insnsNum = Number(insnsBig);
  const measuredInsnsPerSec =
    insnsNum > 0 && obs.timings.totalExecMs > 0.05
      ? Math.round((insnsNum / obs.timings.totalExecMs) * 1000)
      : null;

  // Strict typed validation for RV32 sequential comparator
  const rv32Audit = validateRv32NativeComparator(obs, ctx);
  const sameDeviceComp = rv32Audit.accepted
    ? rv32Audit.comparator!.measuredInsnsPerSec
    : null;
  const sameDeviceCompSource = rv32Audit.accepted
    ? rv32Audit.comparator!.source
    : null;
  const matchedWorkRatio =
    measuredInsnsPerSec !== null && sameDeviceComp !== null && sameDeviceComp > 0
      ? Number((measuredInsnsPerSec / sameDeviceComp).toFixed(4))
      : null;

  const activeEngines = Math.max(1, obs.allocation.independentEngines);
  const elasticAgg =
    ctx.elasticAggregateInsnsPerSec ??
    (activeEngines === 1 ? measuredInsnsPerSec : null);
  const singleBase = ctx.singleEngineBaselineInsnsPerSec ?? measuredInsnsPerSec;
  const speedupVs1 =
    elasticAgg !== null && singleBase !== null && singleBase > 0
      ? Number((elasticAgg / singleBase).toFixed(3))
      : activeEngines === 1 && measuredInsnsPerSec !== null
        ? 1
        : null;

  // Strict typed validation for composed M1 Gray-stride & Fib200 subgraphs
  const cm = ctx.composedMeasurements;
  const m1Stride = cm?.m1LogicalStride ?? 1_000_001;
  const m1Inputs = cm?.m1InputsChecked ?? null;
  const m1InputDigest = cm?.m1InputDigest ?? null;
  const m1ElapsedMs = cm?.m1ElapsedMs ?? null;
  const m1SetupMs = cm?.m1SetupAndDataMs ?? null;
  const m1TotalChargedMs =
    m1ElapsedMs !== null ? m1ElapsedMs + (m1SetupMs ?? 0) : null;
  const m1EquivStepsPerSec =
    m1Inputs !== null && m1TotalChargedMs !== null && m1TotalChargedMs > 0.001
      ? Math.round(((m1Inputs * m1Stride) / m1TotalChargedMs) * 1000)
      : null;

  const m1EndpointAudit = validateComposedNativeComparator(
    obs,
    "same-device-matched-algebraic-native-endpoint",
    cm,
    cm?.typedM1EndpointComparator
  );
  const m1SeqAudit = validateComposedNativeComparator(
    obs,
    "same-device-measured-full-sequential-trace",
    cm,
    cm?.typedM1SequentialTraceComparator
  );

  const m1WallSpeedupVsEndpoint =
    m1EndpointAudit.accepted &&
    m1TotalChargedMs !== null &&
    m1TotalChargedMs > 0.001
      ? Number((m1EndpointAudit.comparator!.nativeTotalChargedMs / m1TotalChargedMs).toFixed(3))
      : null;

  const m1WallSpeedupVsFullSeq =
    m1SeqAudit.accepted &&
    m1TotalChargedMs !== null &&
    m1TotalChargedMs > 0.001
      ? Number((m1SeqAudit.comparator!.nativeTotalChargedMs / m1TotalChargedMs).toFixed(2))
      : null;

  const m1ExtrapolatedProjRatio =
    cm?.m1ExtrapolatedSequentialProjectionRatio !== undefined &&
    cm.m1ExtrapolatedSequentialProjectionRatio !== null &&
    cm.m1ExtrapolatedSequentialProjectionRatio > 0
      ? Number(cm.m1ExtrapolatedSequentialProjectionRatio.toFixed(2))
      : null;

  const fib200Audit = validateFib200NativeComparator(obs, cm?.typedFib200Comparator);
  const fibLut3Rate = fib200Audit.accepted
    ? fib200Audit.comparator!.aquariusChargedMachineTicksPerSec
    : cm?.fib200Lut3TicksPerSec ?? null;
  const fibSpeedup = fib200Audit.accepted
    ? fib200Audit.comparator!.chargedSpeedupVsNativeBitwise
    : null;

  const isT4 = matchedSpec?.id === "nvidia-tesla-t4";
  const schedAny = obs.schedule as Record<string, any> | undefined;
  const rawBarriers = Number(
    schedAny?.rawBarriersPerCycle ??
      schedAny?.baselineRawBarriers ??
      obs.counts.dagCriticalPathLevels
  );
  const contractedBarriers = Number(
    schedAny?.contractedBarriersPerCycle ??
      schedAny?.combBarriersPerCycle ??
      rawBarriers
  );
  const barrierRatio = Number(
    schedAny?.barrierReductionRatio ??
      schedAny?.barrierReductionVs503 ??
      Number((rawBarriers / Math.max(1, contractedBarriers)).toFixed(3))
  );
  const workgroupSramBytes = Number(schedAny?.workgroupSramBytes ?? 0);

  const promptReached = Boolean(obs.promptReached);
  const aquariusBytesPerWord32 =
    codecFamily === "pass_h"
      ? 24
      : codecFamily === "pass_d"
        ? isCpuBackendName(obs.backend)
          ? 32
          : 28
        : 4;
  const activeUtilFrac =
    hostBudget !== null && hostBudget > 0
      ? Number((totalPhysicalResidentBytes / hostBudget).toFixed(6))
      : null;
  const reservedUtilFrac =
    hostBudget !== null && hostBudget > 0
      ? Number((totalPhysicalReservedBytes / hostBudget).toFixed(6))
      : null;
  const lowlineMemSavingsRatio =
    rv32Audit.accepted &&
    rv32Audit.comparator?.physicalResidentBytes !== undefined &&
    rv32Audit.comparator.physicalResidentBytes !== null &&
    rv32Audit.comparator.physicalResidentBytes > 0 &&
    totalPhysicalResidentBytes > 0
      ? Number((rv32Audit.comparator.physicalResidentBytes / totalPhysicalResidentBytes).toFixed(4))
      : null;

  const revZeroErasure = Boolean(
    cm?.reversibleUncomputeZeroErasure ??
      cm?.reversibleUncomputeZeroErasureVerified ??
      obs.memory.erasureMode === "reversible-log"
  );

  return {
    schema: "aquarius.capacity-evidence.v1",
    passiveReferenceContract: {
      parallelNativeWorkloadLaunched: false,
      unrelatedRatiosMultiplied: false,
      deviceMatchedSpecId: matchedSpec?.id ?? null,
      deviceMatchedLabel: matchedSpec?.label ?? null,
      references: entries,
    },
    comparatorAudit: {
      rv32Sequential: rv32Audit,
      m1MatchedEndpoint: m1EndpointAudit,
      m1SequentialTrace: m1SeqAudit,
      fib200Bitwise: fib200Audit,
    },
    nativeComparativeEvidence: {
      schema: NATIVE_COMPARATIVE_REGISTRY.schema,
      headline: buildNativeCapacityHeadlineSummary(),
      matchedNativeComparisons: getNativeDenominatorComparisons(),
      internalAquariusContractions: getInternalAquariusContractions(),
      memoryFootprintComparisons: getMemoryFootprintComparisons(),
      separateUnitResults: getSeparateUnitResults(),
      nextArchitecturalChanges: getNextArchitecturalChanges(),
    },
    nativeCapacityRealization: {
      lowline: {
        definition:
          "Hold complete useful workload, correctness, latency, and output contract fixed; measure minimum physical GPU/host allocation, resident bytes, pool reservation, time, and energy vs strong same-device native equivalent.",
        operationalDemonstration: "rv32ima-linux-cold-boot",
        physicalFootprint: {
          residentHostBytes: obs.memory.measuredResidentHostBytes,
          activeResidentGpuBytes: activeGpuBytes,
          allocatedGpuPoolBytes,
          sharedScheduleAndTableBytes: obs.memory.sharedTableBytes,
          workgroupSramBytes,
          totalPhysicalResidentBytes,
          totalPhysicalReservedBytes,
          deviceMemoryCapacityBytes: hostBudget,
          activeDeviceMemoryUtilizationFraction: activeUtilFrac,
          reservedPoolDeviceMemoryUtilizationFraction: reservedUtilFrac,
        },
        guestWordPhysicalByteAccounting: {
          codecFamily,
          logicalParticlesPerGuestWord32: particlesPerWord32,
          aquariusPhysicalBytesPerDirtyWord32: aquariusBytesPerWord32,
          packedNativeU32BytesPerWord32: 4,
          physicalBytesRatioVsPackedNativeU32: Number((aquariusBytesPerWord32 / 4).toFixed(2)),
          particleCountConnectedToPhysicalBytes: true,
          disclosure:
            "Logical particle volume is connected directly to allocated physical bytes: Pass H uses 1 particle/word stored as 5 FP32 coordinates + uint32 step (24 B/dirty word) vs 4 B/word in packed native uint32 (6.0x physical bytes per dirty guest word). Logical particle count is never claimed as physical RAM byte savings without direct byte comparison.",
        },
        sameDeviceNativeLowlineComparison: {
          comparatorStatus: rv32Audit.accepted
            ? "measured-same-device-native-rv32"
            : "missing-same-device-native-rv32-gpu-lowline",
          verifiedHardwareMemorySavingsRatio: lowlineMemSavingsRatio,
          verifiedHardwareSpeedRatio: matchedWorkRatio,
          cpuCompiledNetlistReference: {
            device: "Apple M1 CPU (1 core)",
            insnsPerSec: 126417,
            source: "aquarius-rv32/boot/receipt.json",
            isSameDeviceGpuNativeDenominator: false,
          },
          internalScheduleContractionReceipts: [
            {
              id: "apple-m1-metal-a0-lut5",
              device: "Apple M1 Metal GPU",
              baseline503InsnsPerSec: 5192.0,
              contractedA0InsnsPerSec: 16022.9,
              internalSpeedupRatio: 3.086,
              activeGpuResidentBytes: 13887174,
              allocatedGpuPoolBytes: 37748736,
              workgroupSramBytes: 8931,
              isNativeDenominator: false,
              source: "runtime/receipts/A0-METAL-HARDWARE-008.json",
            },
            {
              id: "tesla-t4-cuda-a0-lut5",
              device: "NVIDIA Tesla T4 CUDA GPU",
              baseline503InsnsPerSec: 4271.07,
              contractedA0InsnsPerSec: 19821.84,
              internalSpeedupRatio: 4.641,
              activeGpuResidentBytes: 13887174,
              allocatedGpuPoolBytes: 37748736,
              workgroupSramBytes: 8931,
              isNativeDenominator: false,
              source: "runtime/receipts/cuda_a0_t4_verify_013.json",
            },
          ],
        },
      },
      highline: {
        definition:
          "Hold physical device, power/time/VRAM budget, and output contract fixed; fill device with saturated useful particle computation using adaptive density and eligible mathematical composition vs strong saturated native equivalent.",
        unrelatedRatiosMultiplied: false,
        idleParticlesExcludedFromCompletedWork: true,
        compiledLogicVsNative: {
          epflLut6StructuralContraction: {
            sixteen: {
              benchmark: "EPFL sixteen (16M gates)",
              baselineLut6Gates: 5255686,
              a0Lut6Gates: 17070,
              gateReductionRatio: 307.89,
              depthLevels: 40,
              unit: "lut6-gates",
              exactEquivalenceVerified: true,
              status: "measured-receipt",
              source: "lsils/benchmarks#97 + aquariuslab-shared/research.json",
            },
            twenty: {
              benchmark: "EPFL twenty (20M gates)",
              baselineLut6Gates: 6816769,
              a0Lut6Gates: 16818,
              gateReductionRatio: 405.33,
              depthLevels: 39,
              unit: "lut6-gates",
              exactEquivalenceVerified: true,
              status: "measured-receipt",
              source: "lsils/benchmarks#101 + aquariuslab-shared/research.json",
            },
          },
          fib200Lut3VsNativeBitwiseGpu: {
            singleT4: {
              device: "NVIDIA Tesla T4 (1x)",
              sameDevice: isT4,
              aquariusTicksPerSec: 5.425e12,
              nativeBitwiseTicksPerSec: 4.883e12,
              speedRatioVsNativeBitwise: 1.111,
              aquariusNetTicksPerJoule: 1.432e11,
              nativeNetTicksPerJoule: 1.312e11,
              energyRatioVsNativeBitwise: 1.091,
              lop3OpsPerTick: 16,
              registerSpills: 0,
              mismatches: 0,
              status: "measured-receipt",
              source: "aquarius-engine-opt/REPORT.md §3.1 + aquarius-energy-bench/REPORT.md",
            },
            dualT4: {
              device: "NVIDIA Tesla T4 (2x)",
              sameDevice: false,
              aquariusTicksPerSec: 1.084e13,
              nativeBitwiseTicksPerSec: 9.484e12,
              speedRatioVsNativeBitwise: 1.143,
              aquariusNetTicksPerJoule: 1.456e11,
              nativeNetTicksPerJoule: 1.284e11,
              energyRatioVsNativeBitwise: 1.134,
              lop3OpsPerTick: 16,
              registerSpills: 0,
              mismatches: 0,
              status: "measured-receipt",
              source: "aquarius-engine-opt/REPORT.md §3.1 + aquarius-energy-bench/REPORT.md",
            },
          },
          aq8r180kSaturatedArray: {
            junctionsPerMachine: 180737,
            singleT4JunctionEvalsPerSec: 4.811e13,
            dualT4JunctionEvalsPerSec: 9.62e13,
            dualT4NetJunctionEvalsPerJoule: 1.246e12,
            status: "measured-receipt",
            source: "aquarius-engine-opt/REPORT.md §8",
          },
          liveSessionFib200: {
            measuredTicksPerSec: fibLut3Rate,
            sameDeviceChargedSpeedupVsNativeBitwise: fibSpeedup,
            status: fibSpeedup !== null ? "measured-live" : "unmeasured",
          },
        },
        multiChannelStateDensityVsNative: {
          passG52bpEfficiencyPeak: {
            bitsPerParticle: 52.0,
            channels: 3,
            singleT4NetBitsPerJoule: 1.841e10,
            dualT4NetBitsPerJoule: 1.843e10,
            ratioVsMatchedNativeUint8Dram1xT4: 2.095,
            ratioVsMatchedNativeUint8Dram2xT4: 2.293,
            ratioVsPackedNativeUint32Dram1xT4: 0.777,
            ratioVsPackedNativeUint32Dram2xT4: 0.746,
            ratioVsPackedNativeUint32Registers1xT4: 0.0281,
            ratioVsOriginal1BitParticleBaseline: 269.1,
            verifiedChecks: 8.437e13,
            observedErrors: 0,
            status: "measured-receipt",
            source: "aquarius-engine-opt/REPORT.md §3.2–§3.3",
          },
          passH57_585bpAlphabetCeiling: {
            bitsPerParticle: 57.584962500721156,
            statesPerParticle: "216172782113783808",
            channels: 4,
            singleT4NetBitsPerJoule: 1.483e10,
            dualT4NetBitsPerJoule: 1.464e10,
            ratioVsMatchedNativeUint8Dram1xT4: 1.687,
            ratioVsMatchedNativeUint8Dram2xT4: 1.822,
            ratioVsPackedNativeUint32Dram1xT4: 0.626,
            ratioVsPackedNativeUint32Dram2xT4: 0.592,
            minSafetyMarginT4: 9.51,
            minSafetyMarginM1Metal: 11.84,
            verifiedChecks: 8.357e13,
            observedErrors: 0,
            status: "measured-receipt",
            source: "aquarius-engine-opt/REPORT.md §3.2 + bench_pass_h_results.json",
          },
          dualT4VramMachineSaturation: {
            aquarius200JunctionMachines: 134217728,
            aquariusTotalJunctions: 26843545600,
            nativePacked8BitFibMachines: 8589934592,
            aquariusToNative8BitMachineCountRatio: 0.015625,
            status: "measured-receipt",
            source: "aquarius-energy-bench/REPORT.md",
          },
        },
        eligibleComposedEndpointVsNative: {
          eligibleSubgraphClass: "z2n-odd-stride-gray-bijection",
          logicalTransitionDepthPerSweep: m1Stride,
          logicalDepthIsNotHardwareSpeedup: true,
          appleM1MetalReceipt: {
            statesVerified: 3145728,
            stridesVerified: [1, 1001, 1000001],
            inverseErrors: 0,
            source: "aquarius-engine-opt/repro/reversible-depth-m1/swirl-result.json",
          },
          theoremA14ReversibleNetworkReceipt: {
            widthBits: 20,
            controlledSwaps: 2097150,
            ancillaRestoredErrors: 0,
            source: "aquarius-engine-opt/repro/reversible-depth-m1/network-result.json",
          },
          appleM1MetalNativeComparatorReceipt: M1_NATIVE_HIGHLINE_018_REPORT,
          appleM1MetalNativeComparatorJ8Receipt: M1_NATIVE_HIGHLINE_019_J8_REPORT,
          midpointEndpointLoadScalingReceipt: {
            source: "runtime/receipts/MIDPOINT-PERFORMANCE-019.json",
            jobsJ4KernelRate: 1499840514.9,
            jobsJ8KernelRate: 1670272186.1,
            aquariusKernelThroughputGainFraction: 0.1136,
            jobsJ4KernelRatioVsNative: 0.248212,
            jobsJ8KernelRatioVsNative: 0.267068,
            jobsJ4TotalChargedRatioVsNative: 0.362684,
            jobsJ8TotalChargedRatioVsNative: 0.725804,
            scope:
              "Independent endpoint batch jobs, not RV32 engine occupancy; no proof of global optimum, energy advantage, or superiority to optimized native endpoint",
          },
          stackedResidentV2AppleM1Receipt: {
            source: "runtime/receipts/STACKED-METAL-FUSED-022.json",
            literalSource: "runtime/receipts/STACKED-METAL-V2-022.json",
            abiVersion: 2,
            inputBytesPerElement: 32,
            outputBytesPerElement: 20,
            independentPhaseChannels: 12,
            crtRepresentedDepth: 1000000000000000,
            logicalDepthIsNotHardwareSpeedup: true,
            plateauElements: 1048576,
            aquariusWarmGpuMs: 1.5528,
            nativeAlgebraicWarmGpuMs: 0.9499,
            nativeBitslicedWarmGpuMs: 2.6337,
            warmRatioVsNativeAlgebraic: 0.611712,
            warmRatioVsNativeBitsliced: 1.696076,
            aquariusResidentGpuBytes: 87033036,
            nativeResidentGpuBytes: 54526096,
            outputDigest64At1M: "cc7d806687d95b82",
            outputDigest64At65k: "0332d1af7530fb5d",
            errors: 0,
          },
          vsMatchedAlgebraicNativeEndpointRatio: m1WallSpeedupVsEndpoint,
          vsMeasuredFullSequentialTraceRatio: m1WallSpeedupVsFullSeq,
          modeledSampledSequentialProjectionRatio: m1ExtrapolatedProjRatio,
          gpuNativeEndpointComparatorStatus:
            m1WallSpeedupVsEndpoint !== null && !isCpuBackendName(obs.backend)
              ? "measured-same-device-gpu-endpoint"
              : matchedSpec?.id === "apple-m1"
                ? "measured-apple-m1-metal-endpoint-receipt"
                : "pending-same-device-gpu-endpoint-receipt",
        },
        independentMachinePopulation: {
          activeUsefulEngines: activeEngines,
          maxSupportedEngines: ctx.maxDeviceEngines ?? null,
          aggregateUsefulInsnsPerSec: elasticAgg,
          speedupVsSingleEngine: speedupVs1,
          idleParticlesExcluded: true,
          fakeSeedWorkExcluded: true,
          appleM1Metal16EngineReceipt: {
            engines: 16,
            aggregateInsnsPerSec: 202280.5,
            singleEngineInsnsPerSec: 16022.9,
            scalingSpeedup: 12.624,
            perEngineEfficiency: 0.789,
            source: "receipts/A0-METAL-HARDWARE-008.json",
          },
          sameDeviceNativePopulationComparatorStatus:
            "missing-same-device-native-rv32-population-comparator",
        },
        fractureLayeringRealization: {
          verifiedLayersImplemented: [
            "Candidate Disc-Layer & Prime-CRT Position Codec (Waves 015-017, candidate codec — bounded correctness only, no native speed/density claim): CPU scalar model uses 12 B (3-ch, 57.0-58.0 b/p) or 20 B (4-ch, 60.585-61.585 b/p) + 128 B constants, whereas actual Metal/WGSL GPU shader buffers in DISC-LAYER-NATIVE-017.json allocate 24 B coordinate buffer (float4 xyz + float2 ring) + 4 B phaseBase = 28 B/particle + 152 B parameters (12 GPU dispatches, 24,576 checks, 0 errors)",
            "Candidate Physical Optical & Mirrored Valve Research Models (Waves 015-016, simulated/dimensionless models — wetBenchFabricated=false): SIM-POSITION-LOOP-016 optical cavity position loop & mirrored_tesla_exchange_016 dimensionless branch/A14 damped modal map; D=100 liquid bubbles in R=100 um sapphire simulated in silico (Pass H EFT reduces 19,020-pass FP drift 4.53e8x)",
            "Theorem A0 Structural DAG & Algebraic Ring Layers (separate structural/depth units, never multiplied with runtime ratios): 41,667 RV32 gates -> 11,488 LUT-5 cones (503 -> 35 barriers/cycle internal contraction); EPFL sixteen 308x / twenty 405x LUT-6 gates; Z/2^20 odd-stride Gray bijection (1,000,001 logical transitions -> 1 sweep; measured M1 Metal endpoint vs native O(1) integer is 0.362684x total / 0.248212x kernel in M1-NATIVE-HIGHLINE-018.json)",
          ],
          interlayerMaterializationAccounted: true,
          candidateCodecAndPhysicalModels: {
            discLayerCodec: {
              status: "candidate-codec-bounded-gpu-correctness-only",
              cpuScalarRepresentationBytesPerParticle: {
                threeChannel: 12,
                fourChannel: 20,
                sharedConstantsBytes: 128,
              },
              metalWgslGpuBufferLayoutBytesPerParticle: {
                coordinateBufferBytes: 24,
                phaseBaseBytes: 4,
                totalAllocatedBytesPerParticle: 28,
                parametersBufferBytes: 152,
                cpuAndGpuRepresentationsEquated: false,
              },
              nativePackedU32BytesPerWord: 4,
              gpuDispatchesVerified: 12,
              checksVerified: 24576,
              errors: 0,
              nativeSpeedOrDensityClaimEstablished: false,
              source: "runtime/receipts/DISC-LAYER-NATIVE-017.json",
            },
            positionLoopOpticalModel: {
              status: "candidate-research-simulation",
              document: "SIM-POSITION-LOOP-016.md",
              wetBenchFabricated: false,
              nativeRuntimeClaimEstablished: false,
            },
            mirroredTeslaValveExchange: {
              status: "candidate-dimensionless-reference-model",
              receipt: "runtime/receipts/mirrored_tesla_exchange_016.json",
              physicalGeometryValidated: false,
              nativeRuntimeClaimEstablished: false,
            },
          },
          researchHypothesisStatus:
            "Candidate disc-layer GPU buffers allocate 28 B/particle (24 B coordinates + 4 B phaseBase, distinct from 12 B / 20 B CPU scalar coordinates) and Pass H RV32 words allocate 24 B/word vs 4 B packed native uint32 on CMOS GPUs; structural gate reductions (308x/405x) and reversible stride depth (1,000,001) are distinct non-multipliable units rather than native GPU runtime speedups. Coordinate-free interior quotient waves and future fabricated optical/acoustic cavities remain candidate research directions.",
        },
        physicalSapphireCoreSimulation: {
          formFactor: "1 L monocrystalline Al2O3 3-um neckless cells @ 300 K",
          simulatedCswapPerJoule: 1.165e19,
          measuredT4PackedNandOpsPerJoule: 1.731e12,
          simulatedVsSiliconGpuEnergyRatio: 6.73e6,
          status: "simulated",
          source: "aquarius-engine-opt/REPORT.md §9 + receipts/R11.json",
        },
        fixedCostAndMidpointCapacityAnalysis: {
          schema: "aquarius.fixed-cost-capacity-analysis.v1",
          source: "runtime/receipts/FIXED-COST-CAPACITY-020.json",
          m1IndependentRv32Scaling: {
            midlineEngines: 8,
            measuredPeakGpuEngines: 16,
            peakTestedEngines: 32,
            singleEngineWallIps: 12711.45,
            midline8EngineWallIps: 100146.05,
            peak16EngineWallIps: 197798.54,
            gpuHoursPerBillionWallInstructionsAt1Engine: 21.852564,
            gpuHoursPerBillionWallInstructionsAtMidline8: 2.773727,
            gpuHoursPerBillionWallInstructionsAtPeak16: 1.404347,
            scope:
              "130 instructions per independent RV32 program, 16-page pool each; not full Linux instances or native comparison",
          },
          t4PoolOnlyMemoryCeilings: {
            availableMiB: 15360,
            fullLinuxPoolMiB: 96,
            logicalGuestMiB: 16,
            peakReferenceResidentBytes: 40060614,
            absolutePoolOnlyCount: 160,
            illustrative75PercentPoolOnlyCount: 120,
            illustrativeMidpointPoolOnlyCount: 60,
            fullBootRecoveredCumulativeHours: 0.775323,
            scope:
              "memory-only ceilings, not observed concurrency; exclude other GPU buffers, driver, overhead and reserve",
          },
          matchedT4FixedWorkCost: {
            workload:
              "A10 LUT3 200-junction 8-bit Fibonacci vs matched-width native bitwise CUDA bs64; 1,048,576 machines",
            speedRatioVsNative: 1.142977,
            log10OrdersAdvantage: 0.058038,
            relativeFixedWorkCost: 0.874908,
            fixedCostSavingsFraction: 0.125092,
            netEnergyEfficiencyRatio: 1.128,
          },
          discLayerPhaseDensity: {
            priorAlphabetBits: 57.584963,
            discAlphabetBits: 61.584924,
            nativeGpuBytesPerParticle: 28,
            discBitsPerPhysicalByte: 2.199462,
            ratioToRawPackedBits: 0.274933,
            simulated100DomainAlphabetBits: 277.4823,
            minimumBinaryBytesFor100DomainAlphabet: 35,
            scope:
              "sampled GPU correctness, not full alphabet enumeration or independent physical optical payload; 100 domain full-rank model requires actual joint decoding and new storage layout",
          },
          conclusion:
            "For current matched T4 computational work the measured advantage is order 10^0, not 10^1+. M1 internal population gain is order 10^1; T4 pool-only count is order 10^2 relative to one, not matched native capacity. Actual full-Linux concurrent throughput and fixed-cost native denominator remain unmeasured.",
        },
      },
    },
    dimensions: {
      stateSpace: {
        codecFamily,
        researchAlphabetBitsPerParticle: 57.584962500721156,
        activeProfileBitsPerParticle: obs.memory.bitsPerParticle,
        bitsPerParticle: obs.memory.bitsPerParticle,
        usableIntegerBitsPerParticle: obs.memory.usableIntegerBitsPerParticle,
        guestWordPayloadBits: 32,
        alphabetStatesPerParticle,
        particlesPerWord32,
        coreAllocatedParticles: obs.counts.coreAllocatedParticles,
        ramAllocatedParticles: obs.memory.allocatedParticles,
        totalAllocatedParticles: obs.counts.totalAllocatedParticles,
        logicalEncodedBits: obs.memory.logicalEncodedBits,
        minSafetyMargin: obs.errorMargin.minSafetyMargin,
        observedDecodeErrors: obs.errorMargin.observedErrors,
        unusedStateBitsNeverAdvertisedAsGuestRam: true,
        notAddressableByteMultiplier: true,
        notApplicationSpeedMultiplier: true,
      },
      usableMemory: {
        physicalResidentHostBytes: obs.memory.measuredResidentHostBytes,
        physicalResidentGpuBytes: activeGpuBytes,
        allocatedGpuPoolBytes,
        sharedTableBytes: obs.memory.sharedTableBytes,
        totalPhysicalResidentBytes,
        totalPhysicalReservedBytes,
        hostEnvelopeBudgetBytes: hostBudget,
        requestedGuestBytes: obs.memory.requestedGuestBytes,
        committedGuestBytes: obs.memory.committedGuestBytes,
        uncommittedGuestBytes: Math.max(
          0,
          obs.memory.requestedGuestBytes - obs.memory.committedGuestBytes
        ),
        guestMeminfoTotalBytes:
          obs.memory.guestMeminfoTotalKb !== null
            ? obs.memory.guestMeminfoTotalKb * 1024
            : null,
        guestMeminfoUsableBytes:
          obs.memory.guestMeminfoAvailableKb !== null
            ? obs.memory.guestMeminfoAvailableKb * 1024
            : null,
        allocatedPages: obs.memory.allocatedPages,
        dirtyPages: obs.memory.dirtyPages,
        logicalA13RamJunctions: toBigIntSafe(obs.memory.logicalRamJunctions).toString(),
        isLogicalCircuitCountNotBytes: true,
        committedToPhysicalByteRatio,
        measuredBandwidthBytesPerSec: obs.memory.bandwidthBytesPerSec,
        erasureAccounting: {
          mode: obs.memory.erasureMode,
          retainedAncillaBits: toBigIntSafe(obs.memory.retainedAncillaBits).toString(),
          discardedBits: (
            toBigIntSafe(obs.memory.discardedBits) + toBigIntSafe(obs.counts.coreDiscardedBits)
          ).toString(),
        },
      },
      equivalentWork: {
        rv32Sequential: {
          backend: obs.backend,
          actualMode: obs.actualMode,
          bufferOwnership: obs.bufferOwnership,
          instructionsRetired: insnsBig.toString(),
          cyclesExecuted: cyclesBig.toString(),
          promptReached,
          resetToPrefixMs: Number(obs.timings.resetToPrefixMs.toFixed(3)),
          resetToPromptMs:
            promptReached && obs.timings.resetToPromptMs !== null
              ? Number(obs.timings.resetToPromptMs.toFixed(3))
              : null,
          clickToPrefixMs: Number(obs.timings.clickToPrefixMs.toFixed(3)),
          clickToPromptMs:
            promptReached && obs.timings.clickToPromptMs !== null
              ? Number(obs.timings.clickToPromptMs.toFixed(3))
              : null,
          measuredInsnsPerSec,
          schedule: {
            mode: String(schedAny?.mode ?? schedAny?.scheduleMode ?? "levelized-nand"),
            rawBarriersPerCycle: rawBarriers,
            contractedBarriersPerCycle: contractedBarriers,
            barrierReductionRatio: barrierRatio,
            setupCompileMs: Number(
              Number(schedAny?.setupCompileMs ?? obs.timings.compileMs).toFixed(3)
            ),
            scheduleTableBytes: Number(schedAny?.scheduleTableBytes ?? 0),
            isInternalScheduleContractionNotNativeRatio: true,
          },
          sameDeviceNativeComparatorInsnsPerSec: sameDeviceComp,
          sameDeviceNativeComparatorSource: sameDeviceCompSource,
          matchedWorkRatio,
        },
        elasticPopulation: {
          activeEngines,
          maxDeviceEngines: ctx.maxDeviceEngines ?? null,
          aggregateInsnsPerSec: elasticAgg,
          speedupVsSingleEngine: speedupVs1,
          idleParticlesExcluded: true,
        },
        composedSubgraphs: {
          endpointJumpRestrictedToEligibleMaps: true,
          m1GrayStride: {
            nBits: 20,
            stateCount: 1_048_576,
            logicalStride: m1Stride,
            physicalSweeps: 1,
            logicalStepsCollapsedRatio: m1Stride,
            logicalDepthIsNotHardwareSpeedup: true,
            measuredInputsChecked: m1Inputs,
            inputDigest: m1InputDigest,
            measuredElapsedMs: m1ElapsedMs !== null ? Number(m1ElapsedMs.toFixed(3)) : null,
            setupAndDataMs: m1SetupMs !== null ? Number(m1SetupMs.toFixed(3)) : null,
            equivalentLogicalStepsPerSec: m1EquivStepsPerSec,
            measuredWallSpeedupVsMatchedNativeEndpoint: m1WallSpeedupVsEndpoint,
            measuredWallSpeedupVsFullSequentialTrace: m1WallSpeedupVsFullSeq,
            extrapolatedSequentialProjectionRatio: m1ExtrapolatedProjRatio,
            measuredWallSpeedupVsUncomposedNative: m1WallSpeedupVsFullSeq,
            status: m1Inputs !== null ? "measured-live" : "measured-receipt",
            source:
              m1Inputs !== null
                ? "Unified runtime submit(m1-composed-gray-stride) with setup/data movement charged and typed comparator validation"
                : "aquarius-engine-opt/repro/reversible-depth-m1/swirl-result.json",
          },
          fib200A10Lut3: {
            rawNandEvalsPerTick: 464,
            contractedLut3OpsPerTick: 15,
            opContractionRatio: Number((464 / 15).toFixed(2)),
            measuredTicksPerSec: fibLut3Rate,
            sameDeviceLut3VsBitwiseSpeedup: fibSpeedup,
            status: fibSpeedup !== null ? "measured-live" : "measured-receipt",
            source:
              fibSpeedup !== null
                ? fib200Audit.comparator!.source
                : "aquarius-engine-opt/REPORT.md §3.1 + lanes/geometry/pinned/compile_fib.py",
          },
        },
      },
      energyAndQuotient: {
        hostPowerCountersAvailable:
          ctx.hostBoardWatts !== undefined && ctx.hostBoardWatts !== null,
        measuredHostBoardWatts: ctx.hostBoardWatts ?? null,
        measuredIdleSubtractedJoulesPerInstruction:
          ctx.idleSubtractedJoulesPerInstruction ?? null,
        reversibleUncomputeZeroErasureVerified: revZeroErasure,
        passiveGpuPowerReceipts: [
          {
            id: "t4-pass-h-57.6bp-1gpu",
            device: "NVIDIA Tesla T4 (1 GPU)",
            sameDevice: isT4,
            grossWatts: 67.03,
            idleSubtractedNetWatts: 36.26,
            ratePerSec: 9_294_891_718,
            netNanojoulesPerOp: Number(((36.26 / 9_294_891_718) * 1e9).toFixed(3)),
            status: "measured-receipt",
            source: "runtime/fixtures/geometry/historical_baselines.json",
          },
          {
            id: "t4-pass-d-fib200-p13-2gpu",
            device: "NVIDIA Tesla T4 (2 GPU)",
            sameDevice: isT4,
            grossWatts: 131.31,
            idleSubtractedNetWatts: 71.79,
            ratePerSec: 1_853_713_139,
            netNanojoulesPerOp: Number(((71.79 / 1_853_713_139) * 1e9).toFixed(3)),
            status: "measured-receipt",
            source: "runtime/fixtures/geometry/historical_baselines.json",
          },
        ],
        physicalSapphireProjection: {
          formFactor: "SapphireShadowCore",
          theorem: "A18(c) quotient across virtual and physical media",
          status: "simulated",
          sourceReceipt: "receipts/R11.json",
        },
      },
    },
  };
}

export interface PreviousGlyphSnapshot {
  liveEngines: number;
  committedGuestBytes: number;
  instructionsRetired: string;
  m1InputsChecked?: number | null;
}

/**
 * Project a `CapacityEvidenceReport` into the label-free symbolic `CapacityGlyphState`
 * contract (`CAPACITY-GLYPH.md`). Prioritizes validated same-device native comparisons and
 * leaves unsupported dimensions explicitly unmeasured (`empty-unverified`).
 */
export function projectCapacityGlyphState(
  report: CapacityEvidenceReport,
  prev?: PreviousGlyphSnapshot | CapacityEvidenceReport,
  aquariusMarkHref = "/bench"
): CapacityGlyphState {
  const st = report.dimensions.stateSpace;
  const mem = report.dimensions.usableMemory;
  const ew = report.dimensions.equivalentWork;

  const totalCells = 16;
  const allocatedFraction =
    mem.hostEnvelopeBudgetBytes !== null && mem.hostEnvelopeBudgetBytes > 0
      ? Math.min(1, Math.max(0, mem.totalPhysicalResidentBytes / mem.hostEnvelopeBudgetBytes))
      : null;
  const filledCells =
    allocatedFraction !== null
      ? Math.max(
          mem.totalPhysicalResidentBytes > 0 ? 1 : 0,
          Math.min(totalCells, Math.round(allocatedFraction * totalCells))
        )
      : mem.totalPhysicalResidentBytes > 0
        ? 1
        : 0;

  const liveEngines = ew.elasticPopulation.activeEngines;
  const maxMarks = 16;
  const renderedGlyphMarks = Math.min(maxMarks, liveEngines);
  const enginesPerMark = Math.max(1, Math.ceil(liveEngines / Math.max(1, renderedGlyphMarks)));

  const payloadSubdivisionsTotal = 8;
  const committedFrac =
    mem.requestedGuestBytes > 0
      ? Math.min(1, Math.max(0, mem.committedGuestBytes / mem.requestedGuestBytes))
      : 0;
  const payloadSubdivisionsFilled = Math.max(
    mem.committedGuestBytes > 0 ? 1 : 0,
    Math.round(committedFrac * payloadSubdivisionsTotal)
  );
  const alphabetContourNormalized = Number(
    Math.min(1, Math.max(0, st.bitsPerParticle / 64)).toFixed(4)
  );

  // Equivalent work field: ONLY validated same-device native endpoint/work ratios are projected!
  // Sampled extrapolations, logical transition depths (1,000,001), and internal contractions are excluded.
  const maxFieldUnits = 24;
  const rv32Ratio = ew.rv32Sequential.matchedWorkRatio;
  const composedRatio =
    ew.composedSubgraphs.m1GrayStride.measuredWallSpeedupVsMatchedNativeEndpoint ??
    ew.composedSubgraphs.fib200A10Lut3.sameDeviceLut3VsBitwiseSpeedup ??
    null;
  const primaryVerifiedRatio = rv32Ratio ?? composedRatio;
  const ratioAvailable =
    primaryVerifiedRatio !== null &&
    Number.isFinite(primaryVerifiedRatio) &&
    primaryVerifiedRatio > 0;

  let scaleMode: CapacityGlyphState["equivalentWorkField"]["scaleMode"] = "empty-unverified";
  let ordersOfMagnitudeSpan = 1;
  let activeWorkUnits = 0;
  let activeWorkExtentNormalized = 0;
  let passiveNativeOutlineUnit: number | null = null;
  let passiveNativeOutlineNormalized: number | null = null;
  let orderTickPositionsNormalized: number[] = [];
  let exceedsPassiveNativeOutline = false;

  if (ratioAvailable && primaryVerifiedRatio !== null) {
    exceedsPassiveNativeOutline = primaryVerifiedRatio > 1.0;
    if (primaryVerifiedRatio <= 2.0 && primaryVerifiedRatio >= 0.1) {
      scaleMode = "linear";
      ordersOfMagnitudeSpan = 1;
      passiveNativeOutlineNormalized = 0.5;
      passiveNativeOutlineUnit = 12;
      activeWorkExtentNormalized = Number(
        Math.min(1, Math.max(0.02, primaryVerifiedRatio * 0.5)).toFixed(4)
      );
      activeWorkUnits = Math.min(
        maxFieldUnits,
        Math.max(1, Math.round(activeWorkExtentNormalized * maxFieldUnits))
      );
      orderTickPositionsNormalized = [0.5, 1.0];
    } else {
      scaleMode = "log10-orders-of-magnitude";
      const logR = Math.log10(Math.max(1e-6, primaryVerifiedRatio));
      const minDecade = Math.min(-1, Math.floor(logR));
      const maxDecade = Math.max(1, Math.ceil(logR));
      ordersOfMagnitudeSpan = Math.max(2, maxDecade - minDecade);
      passiveNativeOutlineNormalized = Number(
        ((0 - minDecade) / ordersOfMagnitudeSpan).toFixed(4)
      );
      activeWorkExtentNormalized = Number(
        Math.min(1, Math.max(0.02, (logR - minDecade) / ordersOfMagnitudeSpan)).toFixed(4)
      );
      passiveNativeOutlineUnit = Math.min(
        maxFieldUnits,
        Math.max(1, Math.round(passiveNativeOutlineNormalized * maxFieldUnits))
      );
      activeWorkUnits = Math.min(
        maxFieldUnits,
        Math.max(1, Math.round(activeWorkExtentNormalized * maxFieldUnits))
      );
      const ticks: number[] = [];
      for (let d = minDecade; d <= maxDecade; d++) {
        ticks.push(Number(((d - minDecade) / ordersOfMagnitudeSpan).toFixed(4)));
      }
      orderTickPositionsNormalized = ticks;
    }
  } else {
    scaleMode = "empty-unverified";
    const insns = Number(ew.rv32Sequential.instructionsRetired);
    activeWorkUnits =
      insns > 0 ? Math.min(maxFieldUnits, Math.max(1, Math.ceil(Math.log2(insns + 1)))) : 0;
    activeWorkExtentNormalized = Number((activeWorkUnits / maxFieldUnits).toFixed(4));
    passiveNativeOutlineUnit = null;
    passiveNativeOutlineNormalized = null;
    exceedsPassiveNativeOutline = false;
  }

  const prevSnap: PreviousGlyphSnapshot | undefined = prev
    ? "dimensions" in prev
      ? {
          liveEngines: prev.dimensions.equivalentWork.elasticPopulation.activeEngines,
          committedGuestBytes: prev.dimensions.usableMemory.committedGuestBytes,
          instructionsRetired: prev.dimensions.equivalentWork.rv32Sequential.instructionsRetired,
          m1InputsChecked:
            prev.dimensions.equivalentWork.composedSubgraphs.m1GrayStride.measuredInputsChecked,
        }
      : prev
    : undefined;

  const allocationChanged = prevSnap ? prevSnap.liveEngines !== liveEngines : liveEngines > 0;
  const memoryChanged = prevSnap
    ? prevSnap.committedGuestBytes !== mem.committedGuestBytes
    : mem.committedGuestBytes > 0;
  const curM1Inputs = ew.composedSubgraphs.m1GrayStride.measuredInputsChecked;
  const executionChanged = prevSnap
    ? prevSnap.instructionsRetired !== ew.rv32Sequential.instructionsRetired ||
      (prevSnap.m1InputsChecked !== undefined && prevSnap.m1InputsChecked !== curM1Inputs)
    : ew.rv32Sequential.instructionsRetired !== "0" || curM1Inputs !== null;

  const rateForSymbol =
    ew.elasticPopulation.aggregateInsnsPerSec ?? ew.rv32Sequential.measuredInsnsPerSec;

  return {
    schema: "aquarius.capacity-glyph.v1",
    hostEnvelope: {
      totalCells,
      filledCells,
      allocatedFraction: allocatedFraction !== null ? Number(allocatedFraction.toFixed(4)) : null,
      physicalResidentBytes: mem.totalPhysicalResidentBytes,
      hostBudgetBytes: mem.hostEnvelopeBudgetBytes,
    },
    enginePopulation: {
      liveEngines,
      renderedGlyphMarks,
      enginesPerMark,
      payloadSubdivisionsFilled,
      payloadSubdivisionsTotal,
      alphabetContourNormalized,
      committedMemoryContourNormalized: Number(committedFrac.toFixed(4)),
    },
    equivalentWorkField: {
      scaleMode,
      ordersOfMagnitudeSpan,
      activeWorkUnits,
      maxFieldUnits,
      activeWorkExtentNormalized,
      ratioAvailable,
      passiveNativeOutlineUnit,
      passiveNativeOutlineNormalized,
      orderTickPositionsNormalized,
      exceedsPassiveNativeOutline,
      matchedWorkRatio: rv32Ratio,
      verifiedComposedWorkRatio: composedRatio,
    },
    rawNumericQuantities: {
      residentMemory: formatCompactBytesSymbol(mem.totalPhysicalResidentBytes),
      committedGuestMemory: formatCompactBytesSymbol(mem.committedGuestBytes),
      usableGuestMemory:
        mem.guestMeminfoUsableBytes !== null
          ? formatCompactBytesSymbol(mem.guestMeminfoUsableBytes)
          : null,
      engineCount: `${liveEngines}×`,
      particleDensity: st.bitsPerParticle > 0 ? `${st.bitsPerParticle.toFixed(2)} b/p` : "0 b/p",
      rv32Throughput:
        rateForSymbol !== null ? formatCompactRateSymbol(rateForSymbol, "op/s") : null,
      matchedWorkRatio:
        primaryVerifiedRatio !== null
          ? primaryVerifiedRatio >= 100
            ? `${primaryVerifiedRatio.toExponential(2)}×`
            : `${primaryVerifiedRatio.toFixed(2)}×`
          : null,
    },
    animateDeltas: {
      allocationChanged,
      memoryChanged,
      executionChanged,
    },
    accessibleDetail: {
      backendSummary: `Active backend ${ew.rv32Sequential.backend} (${ew.rv32Sequential.actualMode}, ${ew.rv32Sequential.bufferOwnership}); internal schedule ${ew.rv32Sequential.schedule.mode} (${ew.rv32Sequential.schedule.rawBarriersPerCycle} to ${ew.rv32Sequential.schedule.contractedBarriersPerCycle} barriers/cycle).`,
      memorySummary: `Lowline physical resident ${formatCompactBytesSymbol(mem.totalPhysicalResidentBytes)} (pool reserved ${formatCompactBytesSymbol(mem.totalPhysicalReservedBytes)}); committed guest RAM ${formatCompactBytesSymbol(mem.committedGuestBytes)} of ${formatCompactBytesSymbol(mem.requestedGuestBytes)} requested; ${st.totalAllocatedParticles.toLocaleString("en-US")} particles at ${st.bitsPerParticle.toFixed(3)} b/p (${st.usableIntegerBitsPerParticle} usable integer bits/particle, 32-bit guest word payload); logical A13 circuit count ${mem.logicalA13RamJunctions} junctions (not physical bytes).`,
      workSummary: `Retired ${ew.rv32Sequential.instructionsRetired} RV32 instructions across ${liveEngines} useful engine(s) (idle particles excluded); promptReached=${ew.rv32Sequential.promptReached}.${rv32Ratio !== null ? ` Matched same-device RV32 native ratio ${rv32Ratio.toFixed(3)}x.` : " Same-device native RV32 lowline comparator missing in this session."}${composedRatio !== null ? ` Verified same-device composed endpoint/logic ratio ${composedRatio.toFixed(3)}x.` : ""}`,
      passiveReferenceDisclosure:
        "Passive native references come from device specifications and verified A0-A19 receipts; loose/extrapolated numbers and internal Aquarius contractions are excluded from native ratios.",
      aquariusMarkHref,
    },
  };
}
