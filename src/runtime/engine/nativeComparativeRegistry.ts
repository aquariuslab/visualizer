/**
 * Aquarius Native Comparative Evidence Registry (`nativeComparativeRegistry.ts`)
 *
 * Implements OWNER-NATIVE-CAPACITY-014.md & INBOX-014-NATIVE.md:
 *   - Recovers raw historical native-denominator benchmark receipts from
 *     `aquarius-engine-opt`, `aquarius-energy-bench`, `repro/reversible-depth-m1`,
 *     `aquariuslab-shared`, and `runtime/receipts/`.
 *   - Exposes BOTH positive and negative matched-denominator native results.
 *   - Strictly isolates Aquarius-to-Aquarius internal contraction ratios
 *     (Metal 3.086x, CUDA 4.641x) with `isNativeDenominator: false`.
 *   - Preserves structural A0 reductions (308x/405x EPFL LUT-6), reversible depth
 *     (1,000,001 logical transitions/sweep), validated alphabet (57.585 b/p), and
 *     simulated physical sapphire core (1.17e19 swaps/J) in separate non-multipliable units.
 *   - Explicitly quantifies Pass H physical resident bytes (24 B/word RV32, 20 B/particle 5D)
 *     against packed native representations (4 B/word uint32, 7.20 B bit-packed).
 *   - Identifies concrete executable next architectural changes rather than manufacturing
 *     an unsupported orders-of-magnitude silicon claim.
 *
 * Zero Node.js built-in imports: executes identically in Node.js, Web Workers, and browsers.
 * Canonical JSON mirror: `native_reference_registry.json` (verified in unit tests).
 */

export type NativeComparisonCategory =
  | "compute-logic"
  | "particle-state-memory"
  | "in-particle-compute"
  | "reversible-depth"
  | "rv32-execution"
  | "fluid-lbm";

export type NativeRegime = "lowline" | "highline";

export type NativeProvenanceStatus =
  | "measured-same-device"
  | "measured-residence-asymmetric"
  | "measured-same-device-cross-engine"
  | "measured-concurrency-asymmetric"
  | "measured-internal-aquarius"
  | "verified-correctness-timing-pending-opt-in";

export type NativeComparisonPolarity =
  | "positive"
  | "negative"
  | "parity"
  | "non-comparable-internal"
  | "pending-opt-in-gpu-run";

export type SeparateUnitProvenanceStatus =
  | "structural-submitted"
  | "proved-and-hardware-verified"
  | "measured-same-device"
  | "simulated";

export interface MetricSnapshot {
  readonly label: string;
  readonly throughput: number | null;
  readonly throughputUnit: string;
  readonly netEnergyEfficiency: number | null;
  readonly grossEnergyEfficiency: number | null;
  readonly energyUnit: string;
}

export interface ComparisonRatioSnapshot {
  readonly throughputRatio: number | null;
  readonly netEnergyRatio: number | null;
  readonly grossEnergyRatio: number | null;
}

export interface NativeComparisonSource {
  readonly file: string;
  readonly nativeFile?: string;
  readonly reportFile?: string;
  readonly comparatorSource?: string;
  readonly aquariusKey: string;
  readonly nativeKey: string;
}

export interface NativeComparisonEntry {
  readonly id: string;
  readonly category: NativeComparisonCategory;
  readonly regime: NativeRegime;
  readonly provenanceStatus: NativeProvenanceStatus;
  /** True ONLY when the denominator is a native (non-Aquarius) implementation. */
  readonly isNativeDenominator: boolean;
  readonly polarity: NativeComparisonPolarity;
  readonly device: string;
  readonly widthOrConfig: string;
  readonly outputContract: string;
  readonly measurementScope: string;
  readonly source: NativeComparisonSource;
  readonly aquariusMetric: MetricSnapshot;
  readonly nativeComparator: MetricSnapshot;
  readonly matchedDenominatorRatio: ComparisonRatioSnapshot;
  readonly errors: number;
  readonly notes: string;
}

export interface MemoryFootprintComparison {
  readonly id: string;
  readonly aquariusRepresentation: string;
  readonly aquariusPhysicalBytesPerUnit: number;
  readonly logicalPayloadBitsPerUnit: number;
  readonly validatedAlphabetBitsPerParticle: number;
  readonly nativeRepresentation: string;
  readonly nativePhysicalBytesPerUnit: number;
  readonly physicalByteExpansionVsNative: number;
  readonly polarity: "positive" | "negative" | "parity";
  readonly source: string;
  readonly notes: string;
}

export interface SeparateUnitResult {
  readonly id: string;
  readonly unit: string;
  readonly provenanceStatus: SeparateUnitProvenanceStatus;
  readonly baselineValue: number;
  readonly aquariusValue: number;
  readonly reductionRatio: number | null;
  readonly alphabetStatesPerParticle?: number;
  readonly usableIntegerBitsPerParticle?: number;
  readonly minSafetyMarginT4?: number;
  readonly minSafetyMarginM1?: number;
  readonly checksVerified?: number;
  readonly errors?: number;
  readonly source: string;
  readonly canMultiplyWithRuntimeRatio: false;
  readonly notes: string;
}

export interface NextArchitecturalChange {
  readonly id: string;
  readonly priority: number;
  readonly title: string;
  readonly bottleneckAddressed: string;
  readonly executableChange: string;
  readonly falsifiableTarget: string;
}

export interface NativeComparativeRegistry {
  readonly schema: "aquarius.native-comparative-registry.v1";
  readonly generatedAt: string;
  readonly ownerDirection: string;
  readonly policyReferences: readonly string[];
  readonly invariants: {
    readonly unrelatedRatiosMultiplied: false;
    readonly aquariusInternalContractionSubstitutedForNative: false;
    readonly alphabetBitsEquatedToGuestRam: false;
    readonly cpuSampleProjectionCalledGpuSpeedup: false;
    readonly includesBothPositiveAndNegativeResults: true;
    readonly ordersOfMagnitudeMatchedSiliconGainCurrentlyEstablished: false;
  };
  readonly regimeDefinitions: {
    readonly lowline: { readonly label: string; readonly definition: string; readonly source: string };
    readonly highline: { readonly label: string; readonly definition: string; readonly source: string };
    readonly fractureLayering: { readonly label: string; readonly definition: string; readonly source: string };
  };
  readonly headlineVerdict: {
    readonly strongestVerifiedMatchedSameDeviceSiliconRatio: {
      readonly comparisonId: string;
      readonly ratio: number;
      readonly unit: string;
      readonly energyRatio: number;
      readonly energyUnit: string;
      readonly polarity: "positive";
      readonly explanation: string;
    };
    readonly strongestResidenceAsymmetricParticleRatio: {
      readonly comparisonId: string;
      readonly ratio: number;
      readonly unit: string;
      readonly polarity: "positive";
      readonly caveat: string;
    };
    readonly ordersOfMagnitudeSiliconStatus: "not-yet-achieved-on-general-gpu";
    readonly summary: string;
  };
  readonly comparisons: readonly NativeComparisonEntry[];
  readonly memoryFootprintComparisons: readonly MemoryFootprintComparison[];
  readonly separateUnitResults: readonly SeparateUnitResult[];
  readonly nextArchitecturalChanges: readonly NextArchitecturalChange[];
}

/**
 * Exact Carbon `PassiveNativeReferenceEntry` ABI mirror (`runtime/src/capacityEvidence.ts`).
 */
export interface CarbonPassiveNativeReferenceEntry {
  readonly id: string;
  readonly devicePattern: string;
  readonly deviceLabel: string;
  readonly dimension: "memory" | "rv32-sequential" | "elastic-array" | "composed-subgraph" | "energy";
  readonly operation: string;
  readonly precision: string;
  readonly value: number;
  readonly unit: string;
  readonly status: "measured-live" | "measured-receipt" | "theoretical-peak" | "device-spec" | "modeled" | "simulated";
  readonly sameDevice: boolean;
  readonly source: string;
  readonly assumptions: string;
}

/**
 * Schema emitted by the opt-in Highline GPU Comparators (Metal, WebGPU, CUDA).
 */
export interface HighlineGpuComparatorReport {
  readonly schema: "aquarius.highline-native-gpu-comparator.v1";
  readonly backend: "metal" | "webgpu" | "cuda";
  readonly mode: "plan-only" | "measured-gpu";
  readonly gpuExecuted: boolean;
  readonly deviceName: string;
  readonly ringSize: 1048576;
  readonly strides: readonly number[];
  readonly saturatedJobs: number;
  readonly sequentialContractSteps: number;
  readonly contracts: {
    readonly endpointMap: {
      readonly description: string;
      readonly aquariusParticleSwirl: HighlineTimingAndMemoryBreakdown | null;
      readonly nativeIntegerEndpoint: HighlineTimingAndMemoryBreakdown | null;
      readonly aquariusVsNativeTotalTimeRatio: number | null;
      readonly aquariusVsNativeKernelOnlyRatio: number | null;
      readonly exactParityMismatches: number | null;
    };
    readonly sequentialTransition: {
      readonly description: string;
      readonly separateFromEndpointContract: true;
      readonly stepsExecutedPerElement: number;
      readonly nativeSequentialKernel: HighlineTimingAndMemoryBreakdown | null;
      readonly exactParityMismatches: number | null;
    };
    readonly passHMemoryFootprint: {
      readonly description: string;
      readonly aquariusParticleBytesPerWord: 24;
      readonly nativePackedU32BytesPerWord: 4;
      readonly physicalByteExpansionRatio: 6.0;
      readonly aquariusPassHSweep: HighlineTimingAndMemoryBreakdown | null;
      readonly nativePackedU32Sweep: HighlineTimingAndMemoryBreakdown | null;
      readonly exactParityMismatches: number | null;
    };
  };
  readonly policyChecks: {
    readonly cpuSampleProjectionUsed: false;
    readonly setupAndTransferCharged: true;
    readonly fullRingVerified: true;
    readonly concurrentWithColdBoot: false;
  };
}

export interface HighlineTimingAndMemoryBreakdown {
  readonly compileMs: number;
  readonly allocMs: number;
  readonly h2dTransferMs: number;
  readonly gpuKernelMs: number;
  readonly d2hTransferMs: number;
  readonly verifyMs: number;
  readonly totalChargedMs: number;
  readonly residentGpuBytes: number;
  readonly nonresidentStagingBytes: number;
  readonly logicalPayloadBytes: number;
  readonly elementsProcessed: number;
  readonly mismatches: number;
}

export interface NativeCapacityHeadlineSummary {
  readonly schema: "aquarius.native-capacity-headline.v1";
  readonly matchedSameDeviceNativeCount: number;
  readonly positiveNativeCount: number;
  readonly negativeNativeCount: number;
  readonly internalAquariusNonNativeCount: number;
  readonly strongestMatchedSameDeviceSiliconRatio: number;
  readonly strongestMatchedSameDeviceComparisonId: string;
  readonly ordersOfMagnitudeSiliconEstablished: false;
  readonly passHRv32BytesPerWord: 24;
  readonly nativePackedU32BytesPerWord: 4;
  readonly passHPhysicalByteExpansionVsPackedU32: 6.0;
  readonly separateUnits: {
    readonly epflLut6SixteenReduction: 308.49;
    readonly epflLut6TwentyReduction: 405.06;
    readonly m1LogicalTransitionsPerSweep: 1000001;
    readonly passHValidatedAlphabetBitsPerParticle: 57.5849625;
    readonly sapphireSimulatedSwapsPerJoule: 1.17e19;
  };
  readonly topNextArchitecturalChangeId: string;
}

export const NATIVE_COMPARATIVE_REGISTRY: NativeComparativeRegistry = {
  schema: "aquarius.native-comparative-registry.v1",
  generatedAt: "2026-11-30T19:05:00-08:00",
  ownerDirection: "OWNER-NATIVE-CAPACITY-014.md",
  policyReferences: [
    "OWNER-NATIVE-CAPACITY-014.md",
    "FULL-CAPACITY-007.md",
    "PERFORMANCE-POLICY-007.md",
    "lanes/distribute-bench/INBOX-014-NATIVE.md",
  ],
  invariants: {
    unrelatedRatiosMultiplied: false,
    aquariusInternalContractionSubstitutedForNative: false,
    alphabetBitsEquatedToGuestRam: false,
    cpuSampleProjectionCalledGpuSpeedup: false,
    includesBothPositiveAndNegativeResults: true,
    ordersOfMagnitudeMatchedSiliconGainCurrentlyEstablished: false,
  },
  regimeDefinitions: {
    lowline: {
      label: "Lowline (minimum physical resources for fixed useful workload)",
      definition:
        "Hold complete useful workload, correctness, latency, and output contract fixed; measure minimum physical GPU allocation/occupancy, resident bytes, GPU time, and energy needed by Aquarius vs a strong native equivalent on the same physical GPU. Full Linux RV32 machine is the operational lowline demonstration.",
      source: "OWNER-NATIVE-CAPACITY-014.md#L6",
    },
    highline: {
      label: "Highline (maximum useful capacity within fixed device/budget)",
      definition:
        "Hold the same physical device, resource/power/time budget, and output contract fixed; fill the device with useful particle computation using adaptive highest-throughput allocation, density, and eligible mathematical composition. Measure maximum useful capacity against a strong saturated native equivalent; exclude idle particles from completed work.",
      source: "OWNER-NATIVE-CAPACITY-014.md#L7",
    },
    fractureLayering: {
      label: "Fracture layering (hierarchical composable subgraph contraction)",
      definition:
        "Partition the mathematical workload into exact composable subgraphs, contract each layer (e.g., A0 LUT-k/conjugacy), preserve boundary state and dependencies, then compose eligible layers on the particle substrate while accounting for interlayer materialization, physical memory, mapping, and output obligations.",
      source: "OWNER-NATIVE-CAPACITY-014.md#L9-L10",
    },
  },
  headlineVerdict: {
    strongestVerifiedMatchedSameDeviceSiliconRatio: {
      comparisonId: "t4-1gpu-fib200-lut3-vs-native-bs64",
      ratio: 1.143,
      unit: "ticks/s (same-device Tesla T4, 1x GPU, bs64)",
      energyRatio: 1.128,
      energyUnit: "net ticks/J (NVML idle-subtracted)",
      polarity: "positive",
      explanation:
        "Aquarius LUT-3 contraction (16 lop3/tick, 64 regs, 100% occupancy) beats hand-written native bitwise CUDA (20.4 lop3/tick, 74 regs, 75% occupancy) by 1.11x-1.14x in throughput and 1.09x-1.13x in net ticks/J across 1x and 2x Tesla T4.",
    },
    strongestResidenceAsymmetricParticleRatio: {
      comparisonId: "t4-2gpu-pass-g-onchip-vs-native-dram-u8",
      ratio: 2.293,
      unit: "net bits_rw/J (on-chip Pass G N=983,040 vs DRAM native u8 N=536.9M)",
      polarity: "positive",
      caveat:
        "Residence-asymmetric: when compared against DRAM packed u32 (0.746x) or matched on-chip native packed u32 (0.058x smem, 0.028x reg), Pass G/H are slower and less energy-efficient on Tesla T4.",
    },
    ordersOfMagnitudeSiliconStatus: "not-yet-achieved-on-general-gpu",
    summary:
      "No orders-of-magnitude matched-hardware native speedup is established today on general-purpose silicon GPUs. Verified structural reductions (308x/405x EPFL LUT-6), reversible Gray-stride depth (1,000,001 logical transitions per sweep), and Pass H state-space alphabet (57.585 b/p) are real in their own units and must not be multiplied or conflated with matched native GPU execution ratios.",
  },
  comparisons: [
    {
      id: "t4-1gpu-fib200-lut3-vs-native-bs32",
      category: "compute-logic",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "positive",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "M=1,048,576 machines/GPU, bs=32, 200-junction 8-bit Fibonacci, 3 repeats x >=62s",
      outputContract: "Exact 200-junction 8-bit Fibonacci register state after full batch tick schedule (0 errors)",
      measurementScope:
        "NVML idle-subtracted GPU board power + CUDA event/wall throughput across 3 interleaved repeats; excludes host compile",
      source: {
        file: "aquarius-engine-opt/jobs/bench_t4x2/bench_full_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "lut3_bs32_1gpu",
        nativeKey: "native_bs32_1gpu",
      },
      aquariusMetric: {
        label: "Aquarius A10 LUT-3 (16 lop3/tick, 64 regs, 100% occ)",
        throughput: 5.223e12,
        throughputUnit: "ticks/s",
        netEnergyEfficiency: 1.445e11,
        grossEnergyEfficiency: 7.669e10,
        energyUnit: "ticks/J",
      },
      nativeComparator: {
        label: "Native CUDA bitwise adder (20.4 lop3/tick, 74 regs, 75% occ)",
        throughput: 4.701e12,
        throughputUnit: "ticks/s",
        netEnergyEfficiency: 1.298e11,
        grossEnergyEfficiency: 6.912e10,
        energyUnit: "ticks/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 1.111,
        netEnergyRatio: 1.113,
        grossEnergyRatio: 1.11,
      },
      errors: 0,
      notes: "Genuine same-device, same-workload positive native win from A10 LUT-3 register/occupancy contraction.",
    },
    {
      id: "t4-1gpu-fib200-lut3-vs-native-bs64",
      category: "compute-logic",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "positive",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "M=1,048,576 machines/GPU, bs=64, 200-junction 8-bit Fibonacci, 3 repeats x >=62s",
      outputContract: "Exact 200-junction 8-bit Fibonacci register state after full batch tick schedule (0 errors)",
      measurementScope: "NVML idle-subtracted GPU board power + wall throughput across 3 interleaved repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_t4x2/bench_full_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "lut3_bs64_1gpu",
        nativeKey: "native_bs64_1gpu",
      },
      aquariusMetric: {
        label: "Aquarius A10 LUT-3 (bs=64)",
        throughput: 5.428e12,
        throughputUnit: "ticks/s",
        netEnergyEfficiency: 1.41e11,
        grossEnergyEfficiency: 7.878e10,
        energyUnit: "ticks/J",
      },
      nativeComparator: {
        label: "Native CUDA bitwise adder (bs=64)",
        throughput: 4.749e12,
        throughputUnit: "ticks/s",
        netEnergyEfficiency: 1.25e11,
        grossEnergyEfficiency: 6.912e10,
        energyUnit: "ticks/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 1.143,
        netEnergyRatio: 1.128,
        grossEnergyRatio: 1.14,
      },
      errors: 0,
      notes: "Peak verified same-device matched-denominator throughput win on 1x Tesla T4.",
    },
    {
      id: "t4-1gpu-fib200-lut3-vs-native-bs128",
      category: "compute-logic",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "positive",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "M=1,048,576 machines/GPU, bs=128, 200-junction 8-bit Fibonacci, 3 repeats x >=62s",
      outputContract: "Exact 200-junction 8-bit Fibonacci register state after full batch tick schedule (0 errors)",
      measurementScope: "NVML idle-subtracted GPU board power + wall throughput across 3 interleaved repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_t4x2/bench_full_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "lut3_bs128_1gpu",
        nativeKey: "native_bs128_1gpu",
      },
      aquariusMetric: {
        label: "Aquarius A10 LUT-3 (bs=128)",
        throughput: 5.416e12,
        throughputUnit: "ticks/s",
        netEnergyEfficiency: 1.418e11,
        grossEnergyEfficiency: 7.902e10,
        energyUnit: "ticks/J",
      },
      nativeComparator: {
        label: "Native CUDA bitwise adder (bs=128)",
        throughput: 4.79e12,
        throughputUnit: "ticks/s",
        netEnergyEfficiency: 1.25e11,
        grossEnergyEfficiency: 6.956e10,
        energyUnit: "ticks/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 1.131,
        netEnergyRatio: 1.134,
        grossEnergyRatio: 1.136,
      },
      errors: 0,
      notes: "Consistent 1.13x speed and 1.13x net energy advantage over native CUDA bitwise at bs=128.",
    },
    {
      id: "t4-2gpu-fib200-lut3-vs-native-bs64",
      category: "compute-logic",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "positive",
      device: "2x NVIDIA Tesla T4 (Turing sm_75, 2x16 GiB GDDR6)",
      widthOrConfig: "M=2,097,152 total (1,048,576/GPU), bs=64, 200-junction 8-bit Fibonacci, 3 repeats x >=62s",
      outputContract: "Exact 200-junction 8-bit Fibonacci register state across 2 GPUs (0 errors)",
      measurementScope: "Dual-GPU NVML idle-subtracted power + aggregate throughput across 3 interleaved repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_t4x2/bench_full_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "lut3_bs64_2gpu",
        nativeKey: "native_bs64_2gpu",
      },
      aquariusMetric: {
        label: "Aquarius A10 LUT-3 (2x T4, bs=64)",
        throughput: 1.083e13,
        throughputUnit: "ticks/s",
        netEnergyEfficiency: 1.406e11,
        grossEnergyEfficiency: 7.89e10,
        energyUnit: "ticks/J",
      },
      nativeComparator: {
        label: "Native CUDA bitwise adder (2x T4, bs=64)",
        throughput: 9.476e12,
        throughputUnit: "ticks/s",
        netEnergyEfficiency: 1.246e11,
        grossEnergyEfficiency: 6.89e10,
        energyUnit: "ticks/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 1.143,
        netEnergyRatio: 1.128,
        grossEnergyRatio: 1.145,
      },
      errors: 0,
      notes: "Near-linear 2.00x dual-GPU scaling preserving 1.14x speed / 1.13x net energy win vs native.",
    },
    {
      id: "t4-2gpu-fib200-lut3-vs-native-bs128",
      category: "compute-logic",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "positive",
      device: "2x NVIDIA Tesla T4 (Turing sm_75, 2x16 GiB GDDR6)",
      widthOrConfig: "M=2,097,152 total (1,048,576/GPU), bs=128, 200-junction 8-bit Fibonacci, 3 repeats x >=62s",
      outputContract: "Exact 200-junction 8-bit Fibonacci register state across 2 GPUs (0 errors)",
      measurementScope: "Dual-GPU NVML idle-subtracted power + aggregate throughput across 3 interleaved repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_t4x2/bench_full_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "lut3_bs128_2gpu",
        nativeKey: "native_bs128_2gpu",
      },
      aquariusMetric: {
        label: "Aquarius A10 LUT-3 (2x T4, bs=128)",
        throughput: 1.084e13,
        throughputUnit: "ticks/s",
        netEnergyEfficiency: 1.405e11,
        grossEnergyEfficiency: 7.898e10,
        energyUnit: "ticks/J",
      },
      nativeComparator: {
        label: "Native CUDA bitwise adder (2x T4, bs=128)",
        throughput: 9.599e12,
        throughputUnit: "ticks/s",
        netEnergyEfficiency: 1.243e11,
        grossEnergyEfficiency: 6.96e10,
        energyUnit: "ticks/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 1.129,
        netEnergyRatio: 1.13,
        grossEnergyRatio: 1.135,
      },
      errors: 0,
      notes: "2x T4 peak raw throughput 1.084e13 ticks/s vs 9.599e12 native bitwise (1.13x).",
    },
    {
      id: "t4-1gpu-fib200-compiled-o3-vs-native-bs32",
      category: "compute-logic",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "negative",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "M=1,048,576 machines/GPU, bs=32, 200-junction 8-bit Fibonacci",
      outputContract: "Exact 200-junction 8-bit Fibonacci register state (0 errors)",
      measurementScope: "NVML idle-subtracted GPU board power + wall throughput across 3 repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_t4x2/bench_full_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "compiled_o3_bs32_1gpu",
        nativeKey: "native_bs32_1gpu",
      },
      aquariusMetric: {
        label: "Aquarius Compiled-O3 bit-sliced netlist (without LUT-3 contraction)",
        throughput: 3.553e12,
        throughputUnit: "ticks/s",
        netEnergyEfficiency: 9.622e10,
        grossEnergyEfficiency: 5.206e10,
        energyUnit: "ticks/J",
      },
      nativeComparator: {
        label: "Native CUDA bitwise adder (bs=32)",
        throughput: 4.701e12,
        throughputUnit: "ticks/s",
        netEnergyEfficiency: 1.298e11,
        grossEnergyEfficiency: 6.912e10,
        energyUnit: "ticks/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.756,
        netEnergyRatio: 0.741,
        grossEnergyRatio: 0.753,
      },
      errors: 0,
      notes: "Negative matched-denominator result: compiled NAND netlist without LUT-3 trails native bitwise by 24%.",
    },
    {
      id: "t4-1gpu-fib200-strict464-vs-native-bs32",
      category: "compute-logic",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "negative",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "M=1,048,576 machines/GPU, bs=32, strict 464-NAND evaluation/tick",
      outputContract: "Exact 200-junction 8-bit Fibonacci register state evaluating all 464 raw NAND gates/tick (0 errors)",
      measurementScope: "NVML idle-subtracted GPU board power + wall throughput across 3 repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_t4x2/bench_full_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "strict_464_bs32_1gpu",
        nativeKey: "native_bs32_1gpu",
      },
      aquariusMetric: {
        label: "Aquarius Strict-464 uncontracted NAND evaluator",
        throughput: 2.23e11,
        throughputUnit: "ticks/s",
        netEnergyEfficiency: 6.1e9,
        grossEnergyEfficiency: 3.285e9,
        energyUnit: "ticks/J",
      },
      nativeComparator: {
        label: "Native CUDA bitwise adder (bs=32)",
        throughput: 4.701e12,
        throughputUnit: "ticks/s",
        netEnergyEfficiency: 1.298e11,
        grossEnergyEfficiency: 6.912e10,
        energyUnit: "ticks/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.0474,
        netEnergyRatio: 0.047,
        grossEnergyRatio: 0.0475,
      },
      errors: 0,
      notes: "Negative matched-denominator result: raw uncontracted 464-NAND evaluation is 21x slower than native bitwise.",
    },
    {
      id: "t4-1gpu-pass-g-onchip-vs-native-dram-u8",
      category: "particle-state-memory",
      regime: "highline",
      provenanceStatus: "measured-residence-asymmetric",
      isNativeDenominator: true,
      polarity: "positive",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "Pass G 3-ch 52.00 b/p on-chip N=983,040 vs Native DRAM u8 1-pass K=12 N=536,870,912",
      outputContract: "Exact multi-channel state decode/advance/verify (min_margin=9.10x, 0 errors across 8.437e13 Pass G checks)",
      measurementScope:
        "NVML idle-subtracted bits_rw/J across 3 repeats x >=62s; RESIDENCE ASYMMETRIC (on-chip register/smem vs GDDR6 DRAM)",
      source: {
        file: "aquarius-engine-opt/jobs/bench_pass_g/bench_pass_g_results.json",
        nativeFile: "aquarius-engine-opt/jobs/bench_dram_537m/bench_dram_537m_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "pass_g_52b_1gpu",
        nativeKey: "native_dram_u8_1pass_K12_1gpu",
      },
      aquariusMetric: {
        label: "Pass G 3-ch 52.00 b/p on-chip (N=983,040)",
        throughput: 6.193e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 1.841e10,
        grossEnergyEfficiency: 9.399e9,
        energyUnit: "bits_rw/J",
      },
      nativeComparator: {
        label: "Native DRAM u8 1-pass K=12 (N=536,870,912)",
        throughput: 3.36e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 8.789e9,
        grossEnergyEfficiency: 4.983e9,
        energyUnit: "bits_rw/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 1.843,
        netEnergyRatio: 2.095,
        grossEnergyRatio: 1.886,
      },
      errors: 0,
      notes:
        "Positive only under residence asymmetry (on-chip 983k vs DRAM 536.9M u8). Fails against DRAM u32 (0.777x) and matched on-chip native (0.028x-0.058x).",
    },
    {
      id: "t4-2gpu-pass-g-onchip-vs-native-dram-u8",
      category: "particle-state-memory",
      regime: "highline",
      provenanceStatus: "measured-residence-asymmetric",
      isNativeDenominator: true,
      polarity: "positive",
      device: "2x NVIDIA Tesla T4 (Turing sm_75, 2x16 GiB GDDR6)",
      widthOrConfig: "Pass G 3-ch 52.00 b/p on-chip N=1,966,080 vs Native DRAM u8 1-pass K=12 N=1,073,741,824",
      outputContract: "Exact multi-channel state decode/advance/verify (min_margin=8.61x, 0 errors)",
      measurementScope: "Dual-GPU NVML idle-subtracted bits_rw/J across 3 repeats; RESIDENCE ASYMMETRIC",
      source: {
        file: "aquarius-engine-opt/jobs/bench_pass_g/bench_pass_g_results.json",
        nativeFile: "aquarius-engine-opt/jobs/bench_dram_537m/bench_dram_537m_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "pass_g_52b_2gpu",
        nativeKey: "native_dram_u8_1pass_K12_2gpu",
      },
      aquariusMetric: {
        label: "Pass G 3-ch 52.00 b/p on-chip (2x T4)",
        throughput: 1.238e12,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 1.843e10,
        grossEnergyEfficiency: 9.407e9,
        energyUnit: "bits_rw/J",
      },
      nativeComparator: {
        label: "Native DRAM u8 1-pass K=12 (2x T4)",
        throughput: 6.72e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 8.036e9,
        grossEnergyEfficiency: 4.96e9,
        energyUnit: "bits_rw/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 1.842,
        netEnergyRatio: 2.293,
        grossEnergyRatio: 1.897,
      },
      errors: 0,
      notes: "Residence-asymmetric 2.293x net bits/J vs unaligned u8 DRAM; trails DRAM packed u32 (0.746x).",
    },
    {
      id: "t4-1gpu-pass-g-onchip-vs-native-dram-u32",
      category: "particle-state-memory",
      regime: "highline",
      provenanceStatus: "measured-residence-asymmetric",
      isNativeDenominator: true,
      polarity: "negative",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "Pass G 3-ch 52.00 b/p on-chip N=983,040 vs Native DRAM u32 packed 1-pass",
      outputContract: "Exact state read/advance/write verification (0 errors)",
      measurementScope: "NVML idle-subtracted bits_rw/J across 3 repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_pass_g/bench_pass_g_results.json",
        nativeFile: "aquarius-engine-opt/jobs/bench_dram_537m/bench_dram_537m_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "pass_g_52b_1gpu",
        nativeKey: "native_dram_u32_1pass_1gpu",
      },
      aquariusMetric: {
        label: "Pass G 3-ch 52.00 b/p on-chip (1x T4)",
        throughput: 6.193e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 1.841e10,
        grossEnergyEfficiency: 9.399e9,
        energyUnit: "bits_rw/J",
      },
      nativeComparator: {
        label: "Native DRAM u32 packed 1-pass (1x T4)",
        throughput: 9.1e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 2.368e10,
        grossEnergyEfficiency: 1.352e10,
        energyUnit: "bits_rw/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.681,
        netEnergyRatio: 0.777,
        grossEnergyRatio: 0.695,
      },
      errors: 0,
      notes: "Negative result: even with on-chip residence advantage, Pass G trails packed 32-bit DRAM native.",
    },
    {
      id: "t4-2gpu-pass-g-onchip-vs-native-dram-u32",
      category: "particle-state-memory",
      regime: "highline",
      provenanceStatus: "measured-residence-asymmetric",
      isNativeDenominator: true,
      polarity: "negative",
      device: "2x NVIDIA Tesla T4 (Turing sm_75, 2x16 GiB GDDR6)",
      widthOrConfig: "Pass G 3-ch 52.00 b/p on-chip vs Native DRAM u32 packed 1-pass (2x T4)",
      outputContract: "Exact state read/advance/write verification (0 errors)",
      measurementScope: "Dual-GPU NVML idle-subtracted bits_rw/J across 3 repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_pass_g/bench_pass_g_results.json",
        nativeFile: "aquarius-engine-opt/jobs/bench_dram_537m/bench_dram_537m_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "pass_g_52b_2gpu",
        nativeKey: "native_dram_u32_1pass_2gpu",
      },
      aquariusMetric: {
        label: "Pass G 3-ch 52.00 b/p on-chip (2x T4)",
        throughput: 1.238e12,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 1.843e10,
        grossEnergyEfficiency: 9.407e9,
        energyUnit: "bits_rw/J",
      },
      nativeComparator: {
        label: "Native DRAM u32 packed 1-pass (2x T4)",
        throughput: 1.82e12,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 2.471e10,
        grossEnergyEfficiency: 1.352e10,
        energyUnit: "bits_rw/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.68,
        netEnergyRatio: 0.746,
        grossEnergyRatio: 0.696,
      },
      errors: 0,
      notes: "Negative result: Pass G on-chip trails 2x T4 DRAM packed u32 by 25.4%.",
    },
    {
      id: "t4-1gpu-pass-g-onchip-vs-native-smem-u32-matched",
      category: "particle-state-memory",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "negative",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "Matched on-chip N=983,040: Pass G 52.00 b/p vs Native shared-memory packed u32",
      outputContract: "Exact on-chip state read/advance/write verification (0 errors)",
      measurementScope: "Matched on-chip residence, NVML idle-subtracted bits_rw/J across 3 repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_pass_g/bench_pass_g_results.json",
        nativeFile: "aquarius-engine-opt/jobs/bench_onchip_native/bench_onchip_native_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "pass_g_52b_1gpu",
        nativeKey: "native_smem_u32_K2_1gpu",
      },
      aquariusMetric: {
        label: "Pass G 3-ch 52.00 b/p on-chip (N=983,040)",
        throughput: 6.193e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 1.841e10,
        grossEnergyEfficiency: 9.399e9,
        energyUnit: "bits_rw/J",
      },
      nativeComparator: {
        label: "Native shared-memory packed u32 (N=983,040)",
        throughput: 1.09e13,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 3.175e11,
        grossEnergyEfficiency: 1.63e11,
        energyUnit: "bits_rw/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.0568,
        netEnergyRatio: 0.058,
        grossEnergyRatio: 0.0577,
      },
      errors: 0,
      notes: "Critical matched-residence negative result: Pass G achieves 5.8% of native on-chip shared-memory packed u32 efficiency.",
    },
    {
      id: "t4-1gpu-pass-g-onchip-vs-native-reg-u32-matched",
      category: "particle-state-memory",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "negative",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "Matched on-chip N=983,040: Pass G 52.00 b/p vs Native register-file packed u32",
      outputContract: "Exact on-chip state read/advance/write verification (0 errors)",
      measurementScope: "Matched on-chip residence, NVML idle-subtracted bits_rw/J across 3 repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_pass_g/bench_pass_g_results.json",
        nativeFile: "aquarius-engine-opt/jobs/bench_onchip_native/bench_onchip_native_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "pass_g_52b_1gpu",
        nativeKey: "native_reg_u32_K2_1gpu",
      },
      aquariusMetric: {
        label: "Pass G 3-ch 52.00 b/p on-chip (N=983,040)",
        throughput: 6.193e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 1.841e10,
        grossEnergyEfficiency: 9.399e9,
        energyUnit: "bits_rw/J",
      },
      nativeComparator: {
        label: "Native register-file packed u32 (N=983,040)",
        throughput: 2.26e13,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 6.56e11,
        grossEnergyEfficiency: 3.38e11,
        energyUnit: "bits_rw/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.0274,
        netEnergyRatio: 0.0281,
        grossEnergyRatio: 0.0278,
      },
      errors: 0,
      notes: "Critical matched-residence negative result: Pass G achieves 2.8% of native register-file packed u32 efficiency.",
    },
    {
      id: "t4-1gpu-pass-h-onchip-vs-native-dram-u8",
      category: "particle-state-memory",
      regime: "highline",
      provenanceStatus: "measured-residence-asymmetric",
      isNativeDenominator: true,
      polarity: "positive",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "Pass H 4-ch EFT 57.585 b/p (262144,1048576,65536,Z/12) on-chip N=983,040 vs Native DRAM u8 K=12 N=536.9M",
      outputContract: "Exact 57.585 b/p EFT decode/advance/verify (min_margin=9.51x, 0 errors across 8.357e13 checks)",
      measurementScope: "NVML idle-subtracted bits_rw/J across 3 repeats; RESIDENCE ASYMMETRIC",
      source: {
        file: "aquarius-engine-opt/jobs/bench_pass_h/bench_pass_h_results.json",
        nativeFile: "aquarius-engine-opt/jobs/bench_dram_537m/bench_dram_537m_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "pass_h_57.6b_1gpu",
        nativeKey: "native_dram_u8_1pass_K12_1gpu",
      },
      aquariusMetric: {
        label: "Pass H 4-ch EFT 57.585 b/p on-chip (1x T4)",
        throughput: 5.357e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 1.483e10,
        grossEnergyEfficiency: 7.986e9,
        energyUnit: "bits_rw/J",
      },
      nativeComparator: {
        label: "Native DRAM u8 1-pass K=12 (1x T4)",
        throughput: 3.36e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 8.789e9,
        grossEnergyEfficiency: 4.983e9,
        energyUnit: "bits_rw/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 1.594,
        netEnergyRatio: 1.687,
        grossEnergyRatio: 1.603,
      },
      errors: 0,
      notes: "Residence-asymmetric positive vs DRAM u8; trails DRAM u32 (0.626x) and matched on-chip u32 (0.047x smem / 0.023x reg).",
    },
    {
      id: "t4-2gpu-pass-h-onchip-vs-native-dram-u8",
      category: "particle-state-memory",
      regime: "highline",
      provenanceStatus: "measured-residence-asymmetric",
      isNativeDenominator: true,
      polarity: "positive",
      device: "2x NVIDIA Tesla T4 (Turing sm_75, 2x16 GiB GDDR6)",
      widthOrConfig: "Pass H 4-ch EFT 57.585 b/p on-chip (2x T4) vs Native DRAM u8 K=12 (2x T4)",
      outputContract: "Exact 57.585 b/p EFT decode/advance/verify (0 errors)",
      measurementScope: "Dual-GPU NVML idle-subtracted bits_rw/J across 3 repeats; RESIDENCE ASYMMETRIC",
      source: {
        file: "aquarius-engine-opt/jobs/bench_pass_h/bench_pass_h_results.json",
        nativeFile: "aquarius-engine-opt/jobs/bench_dram_537m/bench_dram_537m_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "pass_h_57.6b_2gpu",
        nativeKey: "native_dram_u8_1pass_K12_2gpu",
      },
      aquariusMetric: {
        label: "Pass H 4-ch EFT 57.585 b/p on-chip (2x T4)",
        throughput: 1.065e12,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 1.464e10,
        grossEnergyEfficiency: 7.973e9,
        energyUnit: "bits_rw/J",
      },
      nativeComparator: {
        label: "Native DRAM u8 1-pass K=12 (2x T4)",
        throughput: 6.72e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 8.036e9,
        grossEnergyEfficiency: 4.96e9,
        energyUnit: "bits_rw/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 1.585,
        netEnergyRatio: 1.822,
        grossEnergyRatio: 1.607,
      },
      errors: 0,
      notes: "Residence-asymmetric 1.822x net bits/J vs unaligned u8 DRAM; trails DRAM packed u32 (0.592x).",
    },
    {
      id: "t4-1gpu-pass-h-onchip-vs-native-dram-u32",
      category: "particle-state-memory",
      regime: "highline",
      provenanceStatus: "measured-residence-asymmetric",
      isNativeDenominator: true,
      polarity: "negative",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "Pass H 4-ch EFT 57.585 b/p on-chip vs Native DRAM u32 packed 1-pass (1x T4)",
      outputContract: "Exact state read/advance/write verification (0 errors)",
      measurementScope: "NVML idle-subtracted bits_rw/J across 3 repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_pass_h/bench_pass_h_results.json",
        nativeFile: "aquarius-engine-opt/jobs/bench_dram_537m/bench_dram_537m_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "pass_h_57.6b_1gpu",
        nativeKey: "native_dram_u32_1pass_1gpu",
      },
      aquariusMetric: {
        label: "Pass H 4-ch EFT 57.585 b/p on-chip (1x T4)",
        throughput: 5.357e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 1.483e10,
        grossEnergyEfficiency: 7.986e9,
        energyUnit: "bits_rw/J",
      },
      nativeComparator: {
        label: "Native DRAM u32 packed 1-pass (1x T4)",
        throughput: 9.1e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 2.368e10,
        grossEnergyEfficiency: 1.352e10,
        energyUnit: "bits_rw/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.589,
        netEnergyRatio: 0.626,
        grossEnergyRatio: 0.591,
      },
      errors: 0,
      notes: "Negative result: Pass H 4-ch trails DRAM packed u32 by 37.4% in net bits/J.",
    },
    {
      id: "t4-2gpu-pass-h-onchip-vs-native-dram-u32",
      category: "particle-state-memory",
      regime: "highline",
      provenanceStatus: "measured-residence-asymmetric",
      isNativeDenominator: true,
      polarity: "negative",
      device: "2x NVIDIA Tesla T4 (Turing sm_75, 2x16 GiB GDDR6)",
      widthOrConfig: "Pass H 4-ch EFT 57.585 b/p on-chip vs Native DRAM u32 packed 1-pass (2x T4)",
      outputContract: "Exact state read/advance/write verification (0 errors)",
      measurementScope: "Dual-GPU NVML idle-subtracted bits_rw/J across 3 repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_pass_h/bench_pass_h_results.json",
        nativeFile: "aquarius-engine-opt/jobs/bench_dram_537m/bench_dram_537m_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "pass_h_57.6b_2gpu",
        nativeKey: "native_dram_u32_1pass_2gpu",
      },
      aquariusMetric: {
        label: "Pass H 4-ch EFT 57.585 b/p on-chip (2x T4)",
        throughput: 1.065e12,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 1.464e10,
        grossEnergyEfficiency: 7.973e9,
        energyUnit: "bits_rw/J",
      },
      nativeComparator: {
        label: "Native DRAM u32 packed 1-pass (2x T4)",
        throughput: 1.82e12,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 2.471e10,
        grossEnergyEfficiency: 1.352e10,
        energyUnit: "bits_rw/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.585,
        netEnergyRatio: 0.592,
        grossEnergyRatio: 0.59,
      },
      errors: 0,
      notes: "Negative result: 2x T4 Pass H trails DRAM packed u32 by 40.8%.",
    },
    {
      id: "t4-1gpu-pass-h-onchip-vs-native-smem-u32-matched",
      category: "particle-state-memory",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "negative",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "Matched on-chip N=983,040: Pass H 57.585 b/p vs Native shared-memory packed u32",
      outputContract: "Exact on-chip state read/advance/write verification (0 errors)",
      measurementScope: "Matched on-chip residence, NVML idle-subtracted bits_rw/J across 3 repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_pass_h/bench_pass_h_results.json",
        nativeFile: "aquarius-engine-opt/jobs/bench_onchip_native/bench_onchip_native_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "pass_h_57.6b_1gpu",
        nativeKey: "native_smem_u32_K2_1gpu",
      },
      aquariusMetric: {
        label: "Pass H 4-ch EFT 57.585 b/p on-chip (N=983,040)",
        throughput: 5.357e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 1.483e10,
        grossEnergyEfficiency: 7.986e9,
        energyUnit: "bits_rw/J",
      },
      nativeComparator: {
        label: "Native shared-memory packed u32 (N=983,040)",
        throughput: 1.09e13,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 3.175e11,
        grossEnergyEfficiency: 1.63e11,
        energyUnit: "bits_rw/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.0491,
        netEnergyRatio: 0.0467,
        grossEnergyRatio: 0.049,
      },
      errors: 0,
      notes: "Matched on-chip negative result: Pass H achieves 4.7% of native smem packed u32 net bits/J.",
    },
    {
      id: "t4-1gpu-pass-h-onchip-vs-native-reg-u32-matched",
      category: "particle-state-memory",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "negative",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "Matched on-chip N=983,040: Pass H 57.585 b/p vs Native register-file packed u32",
      outputContract: "Exact on-chip state read/advance/write verification (0 errors)",
      measurementScope: "Matched on-chip residence, NVML idle-subtracted bits_rw/J across 3 repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_pass_h/bench_pass_h_results.json",
        nativeFile: "aquarius-engine-opt/jobs/bench_onchip_native/bench_onchip_native_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "pass_h_57.6b_1gpu",
        nativeKey: "native_reg_u32_K2_1gpu",
      },
      aquariusMetric: {
        label: "Pass H 4-ch EFT 57.585 b/p on-chip (N=983,040)",
        throughput: 5.357e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 1.483e10,
        grossEnergyEfficiency: 7.986e9,
        energyUnit: "bits_rw/J",
      },
      nativeComparator: {
        label: "Native register-file packed u32 (N=983,040)",
        throughput: 2.26e13,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 6.56e11,
        grossEnergyEfficiency: 3.38e11,
        energyUnit: "bits_rw/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.0237,
        netEnergyRatio: 0.0226,
        grossEnergyRatio: 0.0236,
      },
      errors: 0,
      notes: "Matched on-chip negative result: Pass H achieves 2.3% of native register-file packed u32 net bits/J.",
    },
    {
      id: "t4-1gpu-fused-dram-k12-vs-native-dram-u8-matched",
      category: "particle-state-memory",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "negative",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "Matched DRAM streaming N=536,870,912: Fused 1-ch K=12 (10 B/p) vs Native DRAM u8 K=12 (2 B/elem)",
      outputContract: "Exact Z/12 streaming state update across 536.9M elements in GDDR6 DRAM (0 errors)",
      measurementScope: "Matched DRAM residence, NVML idle-subtracted bits_rw/J across 3 repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_dram_537m/bench_dram_537m_results.json",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "fused_state_K12_1gpu",
        nativeKey: "native_dram_u8_1pass_K12_1gpu",
      },
      aquariusMetric: {
        label: "Aquarius Fused DRAM State K=12 (10 B/particle, N=536.9M)",
        throughput: 4.72e10,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 1.235e9,
        grossEnergyEfficiency: 6.98e8,
        energyUnit: "bits_rw/J",
      },
      nativeComparator: {
        label: "Native DRAM u8 1-pass K=12 (2 B/elem, N=536.9M)",
        throughput: 3.36e11,
        throughputUnit: "bits_rw/s",
        netEnergyEfficiency: 8.789e9,
        grossEnergyEfficiency: 4.983e9,
        energyUnit: "bits_rw/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.14,
        netEnergyRatio: 0.1405,
        grossEnergyRatio: 0.14,
      },
      errors: 0,
      notes:
        "Matched DRAM negative result: 1-channel particle streaming is 7.1x worse than native DRAM u8 and 19.2x worse than native DRAM u32 (0.052x) due to 5x-10x physical byte traffic.",
    },
    {
      id: "t4-1gpu-pass-d-fib200-13p-vs-native-8bit-scalar",
      category: "in-particle-compute",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "negative",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "Pass D 13-particle packed Fibonacci (N=122,880 machines) vs Native 8-bit scalar Fibonacci",
      outputContract: "Exact 8-bit Fibonacci recurrence step (0 errors)",
      measurementScope: "NVML idle-subtracted net steps/J across 3 repeats",
      source: {
        file: "aquarius-engine-opt/jobs/bench_pass_d/bench_pass_d_results.json",
        nativeFile: "aquarius-energy-bench/REPORT.md",
        reportFile: "aquarius-engine-opt/REPORT.md",
        aquariusKey: "fib200_packed13_1gpu",
        nativeKey: "native_8bit_scalar_t4",
      },
      aquariusMetric: {
        label: "Pass D 13-particle Fibonacci (36.04 nJ/step net)",
        throughput: 9.81e8,
        throughputUnit: "steps/s",
        netEnergyEfficiency: 2.776e7,
        grossEnergyEfficiency: 1.49e7,
        energyUnit: "steps/J",
      },
      nativeComparator: {
        label: "Native 8-bit scalar CUDA Fibonacci (11.55 pJ/step net)",
        throughput: 3.45e12,
        throughputUnit: "steps/s",
        netEnergyEfficiency: 8.658e10,
        grossEnergyEfficiency: 4.95e10,
        energyUnit: "steps/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.000284,
        netEnergyRatio: 0.000321,
        grossEnergyRatio: 0.000301,
      },
      errors: 0,
      notes:
        "Negative result vs native scalar (3,120x worse in net energy/step), though 219x better than legacy streaming particles (7.891 uJ/step) and 4.16x better than Way 2 Junction (149.9 nJ/step).",
    },
    {
      id: "t4-1gpu-fluid-lbm-d8-vs-native-8bit-scalar",
      category: "fluid-lbm",
      regime: "lowline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "negative",
      device: "1x NVIDIA Tesla T4 (Turing sm_75, 16 GiB GDDR6)",
      widthOrConfig: "3D D3Q19 Lattice-Boltzmann Fluid d=8 batched vs Native 8-bit scalar CUDA",
      outputContract: "Exact 8-bit Fibonacci step via 3D fluid vortex logic",
      measurementScope: "NVML measured energy per logical step",
      source: {
        file: "aquarius-energy-bench/REPORT.md",
        aquariusKey: "fluid_lbm_d8_batched",
        nativeKey: "native_8bit_scalar_t4",
      },
      aquariusMetric: {
        label: "3D Fluid LBM d=8 batched (3,573 J/step; unbatched 12.92 kJ/step)",
        throughput: 0.019,
        throughputUnit: "steps/s",
        netEnergyEfficiency: 0.0002799,
        grossEnergyEfficiency: 0.0002799,
        energyUnit: "steps/J",
      },
      nativeComparator: {
        label: "Native 8-bit scalar CUDA Fibonacci (11.55 pJ/step net)",
        throughput: 3.45e12,
        throughputUnit: "steps/s",
        netEnergyEfficiency: 8.658e10,
        grossEnergyEfficiency: 4.95e10,
        energyUnit: "steps/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 5.51e-15,
        netEnergyRatio: 3.23e-15,
        grossEnergyRatio: 5.65e-15,
      },
      errors: 0,
      notes: "Extreme negative silicon baseline for direct 3D CFD simulation of fluid logic (~3.09e14x worse than native silicon).",
    },
    {
      id: "m1-rv32-metal-a0-1engine-vs-native-c-bitwise-netlist",
      category: "rv32-execution",
      regime: "lowline",
      provenanceStatus: "measured-same-device-cross-engine",
      isNativeDenominator: true,
      polarity: "negative",
      device: "Apple M1 (8-core CPU / 8-core GPU, 8 GiB unified)",
      widthOrConfig: "1 RV32IMA Linux boot engine: Metal Pass H A0 LUT5 (35 barriers) vs M1 CPU native C bitwise netlist",
      outputContract: "Bit-exact RV32IMA+Zicsr+M+MMIO instruction retirement matching SHA-256 insn 0 & insn 200 (0 errors)",
      measurementScope:
        "Apple M1 Metal GPU single-engine wall-clock vs Apple M1 CPU single-core native C bitwise netlist (boot/receipt.json)",
      source: {
        file: "runtime/receipts/a0_metal_hardware_verify.json",
        nativeFile: "BUILD.md",
        aquariusKey: "metal_a0_lut5_1engine",
        nativeKey: "boot_receipt_c_bitwise_netlist",
      },
      aquariusMetric: {
        label: "Aquarius Apple M1 Metal A0 LUT5 (1 engine, 35 barriers, Pass H 24 B/word)",
        throughput: 16022.9,
        throughputUnit: "insns/s",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "insns/J",
      },
      nativeComparator: {
        label: "Apple M1 CPU native C bitwise RV32 netlist (47,804,055 insns / 378.146 s)",
        throughput: 126417,
        throughputUnit: "insns/s",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "insns/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.1267,
        netEnergyRatio: null,
        grossEnergyRatio: null,
      },
      errors: 0,
      notes:
        "Negative single-machine ratio (0.127x even vs bit-level C netlist; native RV32 ISA emulator/JIT is >10,000x faster). Do NOT substitute the 3.086x internal Aquarius Metal contraction ratio for this native denominator.",
    },
    {
      id: "m1-rv32-metal-a0-16engines-vs-native-c-bitwise-1core",
      category: "rv32-execution",
      regime: "highline",
      provenanceStatus: "measured-concurrency-asymmetric",
      isNativeDenominator: true,
      polarity: "positive",
      device: "Apple M1 (8-core CPU / 8-core GPU, 8 GiB unified)",
      widthOrConfig: "16 independent RV32IMA Metal GPU engines (97.3% scaling) vs 1-core M1 CPU native C bitwise netlist",
      outputContract: "Bit-exact independent RV32IMA execution across 16 engines (32/32 parity verified)",
      measurementScope:
        "CONCURRENCY-ASYMMETRIC: 16 GPU engines aggregate vs 1 CPU core netlist; not comparable to 8-core native C or native ISA emulator",
      source: {
        file: "runtime/receipts/a0_metal_hardware_verify.json",
        nativeFile: "BUILD.md",
        aquariusKey: "metal_a0_lut5_16engines",
        nativeKey: "boot_receipt_c_bitwise_netlist",
      },
      aquariusMetric: {
        label: "Aquarius Apple M1 Metal A0 LUT5 (16 independent engines aggregate)",
        throughput: 202280.5,
        throughputUnit: "insns/s",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "insns/J",
      },
      nativeComparator: {
        label: "Apple M1 CPU native C bitwise RV32 netlist (1 core)",
        throughput: 126417,
        throughputUnit: "insns/s",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "insns/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 1.6,
        netEnergyRatio: null,
        grossEnergyRatio: null,
      },
      errors: 0,
      notes:
        "Concurrency-asymmetric only (16 independent GPU machines vs 1 CPU core netlist). An 8-core native C bitwise netlist (~1.0M insns/s) or native GPU bitwise kernel still outperforms Pass H particle RV32.",
    },
    {
      id: "m1-rv32-host-cpu-particle-vs-native-c-bitwise",
      category: "rv32-execution",
      regime: "lowline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "negative",
      device: "Apple M1 CPU (arm64, single-machine host FP32)",
      widthOrConfig: "1 RV32IMA engine: Host CPU Pass H particle vs Host CPU native C bitwise netlist",
      outputContract: "Bit-exact RV32IMA Linux cold-boot execution",
      measurementScope: "Same Apple M1 CPU, single machine",
      source: {
        file: "runtime/src/capacityEvidence.ts",
        aquariusKey: "R06_host_cpu_pass_h",
        nativeKey: "boot_receipt_c_bitwise_netlist",
      },
      aquariusMetric: {
        label: "Aquarius Host CPU Pass H particle RV32 (R06)",
        throughput: 2731,
        throughputUnit: "insns/s",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "insns/J",
      },
      nativeComparator: {
        label: "Apple M1 CPU native C bitwise RV32 netlist",
        throughput: 126417,
        throughputUnit: "insns/s",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "insns/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.0216,
        netEnergyRatio: null,
        grossEnergyRatio: null,
      },
      errors: 0,
      notes: "Negative same-CPU result: software FP32 particle codec is 46.3x slower than native C bitwise netlist.",
    },
    {
      id: "m1-rv32-metal-a0-vs-aquarius-503-internal",
      category: "rv32-execution",
      regime: "lowline",
      provenanceStatus: "measured-internal-aquarius",
      isNativeDenominator: false,
      polarity: "non-comparable-internal",
      device: "Apple M1 GPU (Metal)",
      widthOrConfig: "1 RV32IMA engine: Metal A0 LUT5 (35 barriers) vs Aquarius 503-barrier Metal baseline",
      outputContract: "Bit-exact RV32IMA execution (32/32 verified)",
      measurementScope: "INTERNAL AQUARIUS-TO-AQUARIUS CONTRACTION ONLY — NOT A NATIVE DENOMINATOR",
      source: {
        file: "runtime/receipts/a0_metal_hardware_verify.json",
        aquariusKey: "metal_a0_lut5_1engine",
        nativeKey: "aquarius_r04_503_barrier_metal",
      },
      aquariusMetric: {
        label: "Aquarius Metal A0 LUT5 (35 barriers)",
        throughput: 16022.9,
        throughputUnit: "insns/s",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "insns/J",
      },
      nativeComparator: {
        label: "Aquarius internal R04 Metal baseline (503 barriers) — NOT NATIVE",
        throughput: 5192,
        throughputUnit: "insns/s",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "insns/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 3.086,
        netEnergyRatio: null,
        grossEnergyRatio: null,
      },
      errors: 0,
      notes:
        "OWNER-NATIVE-CAPACITY-014 explicitly prohibits presenting this 3.086x internal engineering receipt as a native architecture advantage.",
    },
    {
      id: "cuda-rv32-a0-vs-aquarius-raw-internal",
      category: "rv32-execution",
      regime: "lowline",
      provenanceStatus: "measured-internal-aquarius",
      isNativeDenominator: false,
      polarity: "non-comparable-internal",
      device: "NVIDIA CUDA GPU (A0 parity bench)",
      widthOrConfig: "RV32IMA CUDA A0-contracted schedule vs uncontracted Aquarius CUDA baseline",
      outputContract: "Bit-exact RV32IMA parity",
      measurementScope: "INTERNAL AQUARIUS-TO-AQUARIUS CONTRACTION ONLY — NOT A NATIVE DENOMINATOR",
      source: {
        file: "OWNER-NATIVE-CAPACITY-014.md",
        aquariusKey: "cuda_a0_contracted",
        nativeKey: "aquarius_cuda_uncontracted",
      },
      aquariusMetric: {
        label: "Aquarius CUDA A0 contracted",
        throughput: null,
        throughputUnit: "insns/s",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "insns/J",
      },
      nativeComparator: {
        label: "Aquarius CUDA uncontracted baseline — NOT NATIVE",
        throughput: null,
        throughputUnit: "insns/s",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "insns/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 4.641,
        netEnergyRatio: null,
        grossEnergyRatio: null,
      },
      errors: 0,
      notes:
        "OWNER-NATIVE-CAPACITY-014 explicitly prohibits substituting this 4.641x internal Aquarius contraction ratio for the native denominator.",
    },
    {
      id: "m1-gray-stride-2p20-endpoint-vs-native-metal",
      category: "reversible-depth",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "negative",
      device: "Apple M1 GPU (Metal, 8-core GPU, 8 GiB unified)",
      widthOrConfig: "Full ring N=1,048,576 (2^20), stride 1,000,001, J=4 saturated jobs (4,194,304 elements)",
      outputContract:
        "Endpoint map Gray((rank(w)+1000001) mod 2^20) with full compile + alloc + H2D + GPU kernel + D2H + full-ring verification charged (0 parity mismatches); bounded 256-step sequential transition contract measured strictly separately (86.2516 ms total / 23.4330 ms kernel)",
      measurementScope:
        "Paired same-GPU Apple M1 Metal execution (M1-NATIVE-HIGHLINE-018.json): total-charged wall time 180.4204 ms vs 65.4356 ms (0.362684x); kernel-only GPU time 2.7965 ms vs 0.6941 ms (0.248212x); resident GPU bytes 46,137,344 B vs 33,554,432 B",
      source: {
        file: "runtime/receipts/M1-NATIVE-HIGHLINE-018.json",
        comparatorSource: "lanes/distribute-bench/native-evidence/gpu-comparator/m1_native_highline_comparator.mm",
        aquariusKey: "contracts.endpointMap.aquariusParticleSwirl",
        nativeKey: "contracts.endpointMap.nativeIntegerEndpoint",
      },
      aquariusMetric: {
        label: "Aquarius M1 swirl float2 Gray-stride (180.4204 ms total charged, 2.7965 ms GPU kernel, 46.14 MB resident GPU)",
        throughput: 23247393.3,
        throughputUnit: "elements/s (total charged)",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "elements/J",
      },
      nativeComparator: {
        label: "Strong native Metal integer endpoint (65.4356 ms total charged, 0.6941 ms GPU kernel, 33.55 MB resident GPU)",
        throughput: 64098197.3,
        throughputUnit: "elements/s (total charged)",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "elements/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.362684,
        netEnergyRatio: null,
        grossEnergyRatio: null,
      },
      errors: 0,
      notes:
        "Measured Apple M1 Metal endpoint comparison: Aquarius swirl float2 achieves 0.362684x total-charged speed (0.248212x GPU kernel-only speed) and uses 1.375x resident GPU buffer bytes (46.14 MB vs 33.55 MB) relative to strong O(1) native integer endpoint code (grayRank + stride + grayWord). Separate bounded 256-step sequential transition contract measured independently at 86.2516 ms total / 23.4330 ms GPU kernel (0 mismatches).",
    },
    {
      id: "m1-gray-stride-2p20-endpoint-j8-vs-native-metal",
      category: "reversible-depth",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "negative",
      device: "Apple M1 GPU (Metal, 8-core GPU, 8 GiB unified)",
      widthOrConfig: "Full ring N=1,048,576 (2^20), stride 1,000,001, J=8 saturated jobs (8,388,608 elements)",
      outputContract:
        "Endpoint map Gray((rank(w)+1000001) mod 2^20) with full compile + alloc + H2D + GPU kernel + D2H + full-ring verification charged across J=8 independent endpoint jobs (0 parity mismatches); bounded 256-step sequential transition contract measured strictly separately (58.8149 ms total / 41.1348 ms kernel)",
      measurementScope:
        "Paired same-GPU Apple M1 Metal execution (M1-NATIVE-HIGHLINE-019-J8.json & MIDPOINT-PERFORMANCE-019.json): total-charged wall time 33.2288 ms vs 24.1176 ms (0.725804x); kernel-only GPU time 5.0223 ms vs 1.3413 ms (0.267068x); resident GPU bytes 79,691,776 B vs 67,108,864 B. Scoped strictly to independent endpoint batch jobs, NOT RV32 engine occupancy",
      source: {
        file: "runtime/receipts/M1-NATIVE-HIGHLINE-019-J8.json",
        reportFile: "runtime/receipts/MIDPOINT-PERFORMANCE-019.json",
        aquariusKey: "contracts.endpointMap.aquariusParticleSwirl",
        nativeKey: "contracts.endpointMap.nativeIntegerEndpoint",
      },
      aquariusMetric: {
        label: "Aquarius M1 swirl float2 Gray-stride J=8 (33.2288 ms total charged, 5.0223 ms GPU kernel, 79.69 MB resident GPU)",
        throughput: 252449923.0,
        throughputUnit: "elements/s (total charged)",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "elements/J",
      },
      nativeComparator: {
        label: "Strong native Metal integer endpoint J=8 (24.1176 ms total charged, 1.3413 ms GPU kernel, 67.11 MB resident GPU)",
        throughput: 347820927.5,
        throughputUnit: "elements/s (total charged)",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "elements/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.725804,
        netEnergyRatio: null,
        grossEnergyRatio: null,
      },
      errors: 0,
      notes:
        "Higher useful endpoint batch load (J=8 vs J=4) increased Aquarius aggregate GPU kernel rate by +11.36% (1.500e9 -> 1.670e9 elements/s; kernel ratio 0.248212x -> 0.267068x; total-charged ratio 0.362684x -> 0.725804x with cached Metal shader amortizing compileMs). Strictly scoped to independent endpoint batch jobs — NOT RV32 engine occupancy, NOT proof of global optimum or energy advantage, and remains negative vs optimized O(1) native integer endpoint.",
    },
    {
      id: "m1-stacked-v2-fused-1m-vs-native-algebraic-metal",
      category: "reversible-depth",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "negative",
      device: "Apple M1 GPU (Metal, 8-core GPU, 8 GiB unified, MTLMathModeSafe)",
      widthOrConfig:
        "ABI v2 N=1,048,576, 32 B/elem independent input -> 20 B/elem full output, 12 phase channels, 10^15 64-bit CRT depth, retainGeometry=true, useVessel=true",
      outputContract:
        "Exact 20 B/element StackedElementOutput (20b Gray, 16b Fib, 32b Bennett mix, 20/18/20+4 disc residues, 12b A17 phase target; outputDigest64 cc7d806687d95b82; 0 errors across all 8 independent & inverse checks)",
      measurementScope:
        "Paired same-GPU Apple M1 Metal execution (STACKED-METAL-FUSED-022.json): warm GPU 1.5528 ms vs 0.9499 ms closed-form algebraic native (0.611712x); cold with Stage-0 RV32 guest 9.1908 ms; resident GPU bytes 87,033,036 B vs 54,526,096 B",
      source: {
        file: "runtime/receipts/STACKED-METAL-FUSED-022.json",
        reportFile: "runtime/receipts/STACKED-METAL-V2-022.json",
        aquariusKey: "plateauSweep[4].aquariusWarmGpuMs",
        nativeKey: "plateauSweep[4].nativeAlgebraicWarmGpuMs",
      },
      aquariusMetric: {
        label: "Aquarius v2 fused common-spine resident Metal (1.5528 ms warm GPU, 87.03 MB resident GPU)",
        throughput: 675280783.1,
        throughputUnit: "elements/s (warm GPU)",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "elements/J",
      },
      nativeComparator: {
        label: "Strongest native Metal algebraic O(log ticks) 2x2 Fib + uint32 CRT + O(1) Gray (0.9499 ms warm GPU, 54.53 MB resident GPU)",
        throughput: 1103880408.5,
        throughputUnit: "elements/s (warm GPU)",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "elements/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.611712,
        netEnergyRatio: null,
        grossEnergyRatio: null,
      },
      errors: 0,
      notes:
        "Fused common-spine v2 achieves 0.611712x warm GPU speed relative to strongest closed-form algebraic native GPU at N=1,048,576 (peak 0.698101x at N=262,144) while retaining 5D FP32 disc geometry roundtrip. 10^15 CRT depth is logical represented depth, NEVER claimed as native speedup.",
    },
    {
      id: "m1-stacked-v2-fused-1m-vs-native-bitsliced-metal",
      category: "compute-logic",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "positive",
      device: "Apple M1 GPU (Metal, 8-core GPU, 8 GiB unified, MTLMathModeSafe)",
      widthOrConfig:
        "ABI v2 N=1,048,576, 32 B/elem independent input -> 20 B/elem full output, 12 phase channels, 10^15 64-bit CRT depth, retainGeometry=true, useVessel=true",
      outputContract:
        "Exact 20 B/element StackedElementOutput (outputDigest64 cc7d806687d95b82; 0 mismatches vs native bit-sliced & independent oracle)",
      measurementScope:
        "Paired same-GPU Apple M1 Metal execution (STACKED-METAL-FUSED-022.json): warm GPU 1.5528 ms vs 2.6337 ms matched bit-sliced ripple-adder native (1.696076x across N=1,048,576; >1.10x across all 5 batches 65,536..1,048,576)",
      source: {
        file: "runtime/receipts/STACKED-METAL-FUSED-022.json",
        aquariusKey: "plateauSweep[4].aquariusWarmGpuMs",
        nativeKey: "plateauSweep[4].nativeBitslicedWarmGpuMs",
      },
      aquariusMetric: {
        label: "Aquarius v2 fused common-spine resident Metal (1.5528 ms warm GPU)",
        throughput: 675280783.1,
        throughputUnit: "elements/s (warm GPU)",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "elements/J",
      },
      nativeComparator: {
        label: "Matched native Metal 32-lane bit-sliced 8-bit ripple Fib + uint32 CRT + O(1) Gray (2.6337 ms warm GPU)",
        throughput: 398137980.8,
        throughputUnit: "elements/s (warm GPU)",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "elements/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 1.696076,
        netEnergyRatio: null,
        grossEnergyRatio: null,
      },
      errors: 0,
      notes:
        "Positive vs step-by-step bit-sliced native GPU (1.696076x at N=1,048,576) because Stage-0 RV32 bridges the composed 2x2 Fib matrix mod 256 into the GPU descriptor; remains 0.611712x vs closed-form algebraic native GPU.",
    },
    {
      id: "m1-pass-h-sweep-vs-native-packed-u32-metal",
      category: "particle-state-memory",
      regime: "highline",
      provenanceStatus: "measured-same-device",
      isNativeDenominator: true,
      polarity: "negative",
      device: "Apple M1 GPU (Metal, 8-core GPU, 8 GiB unified)",
      widthOrConfig: "N=1,048,576 32-bit words: Pass H ParticleWordH (24 B/word) vs packed native uint32 (4 B/word)",
      outputContract: "Exact 1,048,576-word roundtrip sweep with compile + alloc + H2D + GPU kernel + D2H + verification charged (0 mismatches)",
      measurementScope:
        "Paired same-GPU Apple M1 Metal execution (M1-NATIVE-HIGHLINE-018.json): 111.4648 ms vs 55.8048 ms total charged (0.5006x); 1.1835 ms vs 0.1483 ms GPU kernel-only (0.1253x); 33,554,432 B vs 8,388,608 B resident GPU",
      source: {
        file: "runtime/receipts/M1-NATIVE-HIGHLINE-018.json",
        aquariusKey: "contracts.passHMemoryFootprint.aquariusPassHSweep",
        nativeKey: "contracts.passHMemoryFootprint.nativePackedU32Sweep",
      },
      aquariusMetric: {
        label: "Aquarius Pass H ParticleWordH sweep (24 B/word, 111.4648 ms total, 1.1835 ms kernel)",
        throughput: 9407238.9,
        throughputUnit: "words/s (total charged)",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "words/J",
      },
      nativeComparator: {
        label: "Native Metal packed uint32 sweep (4 B/word, 55.8048 ms total, 0.1483 ms kernel)",
        throughput: 18789996.6,
        throughputUnit: "words/s (total charged)",
        netEnergyEfficiency: null,
        grossEnergyEfficiency: null,
        energyUnit: "words/J",
      },
      matchedDenominatorRatio: {
        throughputRatio: 0.5006,
        netEnergyRatio: null,
        grossEnergyRatio: null,
      },
      errors: 0,
      notes:
        "Measured Apple M1 Metal Pass H footprint & sweep comparison: 6.0x word byte expansion (24 B vs 4 B; 33.55 MB vs 8.39 MB resident GPU buffers including tables), 0.5006x total-charged throughput, and 0.1253x kernel-only throughput.",
    },
  ],
  memoryFootprintComparisons: [
    {
      id: "pass-h-rv32-word-vs-packed-u32",
      aquariusRepresentation: "Pass H GPU-private RV32 ParticleWordH (5x f32 coords xv,yv,zv,xr,yr + 1x u32 step)",
      aquariusPhysicalBytesPerUnit: 24,
      logicalPayloadBitsPerUnit: 32,
      validatedAlphabetBitsPerParticle: 57.585,
      nativeRepresentation: "Packed native uint32 word",
      nativePhysicalBytesPerUnit: 4,
      physicalByteExpansionVsNative: 6.0,
      polarity: "negative",
      source: "runtime/src/memory.ts + rv32_metal_host_a0.mm",
      notes: "Physical resident footprint is 6.0x larger than packed uint32 despite 57.585-bit research alphabet per particle.",
    },
    {
      id: "pass-h-5d-particle-vs-information-theoretic-57p6b",
      aquariusRepresentation: "Pass H 5D materialized particle coordinates (xv,yv,zv,xr,yr as 5x f32)",
      aquariusPhysicalBytesPerUnit: 20,
      logicalPayloadBitsPerUnit: 57.585,
      validatedAlphabetBitsPerParticle: 57.585,
      nativeRepresentation: "Minimum bit-packed binary storage for 57.585 bits (7.198 B)",
      nativePhysicalBytesPerUnit: 7.198125,
      physicalByteExpansionVsNative: 2.7785,
      polarity: "negative",
      source: "runtime/kernels/wgsl/pass_h.wgsl (LocalCoords5DH)",
      notes:
        "Even at full 57.585 b/p alphabet utilization, 5x f32 physical coordinates use 2.78x more bytes than bit-packed binary and 2.50x more than a single 8-byte uint64.",
    },
    {
      id: "pass-h-3d-local-vs-u64",
      aquariusRepresentation: "Pass H 3D local coordinates only (xv,yv,zv as 3x f32, without separate 2D ring vec2)",
      aquariusPhysicalBytesPerUnit: 12,
      logicalPayloadBitsPerUnit: 54,
      validatedAlphabetBitsPerParticle: 54,
      nativeRepresentation: "Packed uint64 holding 54 usable integer bits",
      nativePhysicalBytesPerUnit: 8,
      physicalByteExpansionVsNative: 1.5,
      polarity: "negative",
      source: "runtime/kernels/metal/pass_gh.metal",
      notes: "3x f32 local coordinates require 12 bytes vs 8 bytes for native uint64 (1.5x expansion).",
    },
    {
      id: "pass-d-rv32-word-vs-packed-u32",
      aquariusRepresentation: "Pass D ParticleWordD (2 particles x 3x f32 + 1x u32 step)",
      aquariusPhysicalBytesPerUnit: 28,
      logicalPayloadBitsPerUnit: 32,
      validatedAlphabetBitsPerParticle: 16,
      nativeRepresentation: "Packed native uint32 word",
      nativePhysicalBytesPerUnit: 4,
      physicalByteExpansionVsNative: 7.0,
      polarity: "negative",
      source: "runtime/src/memory.ts",
      notes: "Pass D physical resident footprint is 7.0x packed uint32.",
    },
    {
      id: "m1-swirl-float2-vs-packed-u32",
      aquariusRepresentation: "M1 swirl materialized float2 position + next_q u32 (8 B pos + 4 B next_q = 12 B/state)",
      aquariusPhysicalBytesPerUnit: 12,
      logicalPayloadBitsPerUnit: 20,
      validatedAlphabetBitsPerParticle: 20,
      nativeRepresentation: "Packed uint32 Gray word (4 B/state; or 2.5 B/state bit-packed 20-bit)",
      nativePhysicalBytesPerUnit: 4,
      physicalByteExpansionVsNative: 3.0,
      polarity: "negative",
      source: "runtime/kernels/metal/m1_swirl.metal",
      notes:
        "Materialized float2 positions + next_q require 12 B/state (3.0x uint32) for 20-bit ring states; native integer Gray-stride needs 0 intermediate position buffer.",
    },
    {
      id: "fused-dram-k12-vs-native-u8-dram",
      aquariusRepresentation: "Aquarius Fused 1-ch DRAM particle (10 B/particle in GDDR6)",
      aquariusPhysicalBytesPerUnit: 10,
      logicalPayloadBitsPerUnit: 3.585,
      validatedAlphabetBitsPerParticle: 3.585,
      nativeRepresentation: "Native DRAM u8 1-pass (2 B/elem read+write footprint)",
      nativePhysicalBytesPerUnit: 2,
      physicalByteExpansionVsNative: 5.0,
      polarity: "negative",
      source: "aquarius-engine-opt/jobs/bench_dram_537m/bench_dram_537m_results.json",
      notes: "Directly explains the 0.140x DRAM throughput ratio: 5x physical byte traffic plus trig decode overhead.",
    },
    {
      id: "disc-layer-metal-gpu-28b-vs-cpu-12b-20b",
      aquariusRepresentation:
        "Candidate Disc-Layer Metal/WGSL GPU buffers (24 B coordinate buffer float4 xyz + float2 ring + 4 B phaseBase = 28 B/particle + 152 B parameters; vs 12 B 3-ch / 20 B 4-ch CPU scalar model)",
      aquariusPhysicalBytesPerUnit: 28,
      logicalPayloadBitsPerUnit: 32,
      validatedAlphabetBitsPerParticle: 57.585,
      nativeRepresentation: "Packed native uint32 word (4 B/word; or 8 B/word uint64)",
      nativePhysicalBytesPerUnit: 4,
      physicalByteExpansionVsNative: 7.0,
      polarity: "negative",
      source: "runtime/receipts/DISC-LAYER-NATIVE-017.json + runtime/kernels/metal/disc_layer_codec.metal",
      notes:
        "Candidate codec GPU buffer layout allocates 24 B coordinates + 4 B phaseBase = 28 B/particle (+ 152 B constant parameters) across all 3 verified profiles (including 3-channel mode), which must NOT be equated to the 12 B (3x f32) / 20 B (5x f32) CPU scalar representation. Bounded GPU correctness verified (12 dispatches, 24,576 checks, 0 errors); no native speed or density superiority claimed.",
    },
  ],
  separateUnitResults: [
    {
      id: "epfl-lut6-sixteen-structural-a0",
      unit: "LUT-6 count (structural gate-count contraction)",
      provenanceStatus: "structural-submitted",
      baselineValue: 3282958,
      aquariusValue: 10642,
      reductionRatio: 308.49,
      source: "EPFL Combinational Benchmark Suite lsils/benchmarks#97 (sixteen)",
      canMultiplyWithRuntimeRatio: false,
      notes:
        "Legitimate structural A0 contraction reducing 3,282,958 LUT-6 to 10,642 LUT-6 (308x). Structural gate count is a separate unit from runtime GPU throughput.",
    },
    {
      id: "epfl-lut6-twenty-structural-a0",
      unit: "LUT-6 count (structural gate-count contraction)",
      provenanceStatus: "structural-submitted",
      baselineValue: 4166467,
      aquariusValue: 10286,
      reductionRatio: 405.06,
      source: "EPFL Combinational Benchmark Suite lsils/benchmarks#101 (twenty)",
      canMultiplyWithRuntimeRatio: false,
      notes: "Legitimate structural A0 contraction reducing 4,166,467 LUT-6 to 10,286 LUT-6 (405x). Separate unit from runtime speedup.",
    },
    {
      id: "m1-gray-stride-logical-transitions-per-sweep",
      unit: "logical transitions per physical sweep (reversible conjugacy depth)",
      provenanceStatus: "proved-and-hardware-verified",
      baselineValue: 1,
      aquariusValue: 1000001,
      reductionRatio: 1000001,
      source: "aquarius-engine-opt/repro/reversible-depth-m1/swirl-result.json",
      canMultiplyWithRuntimeRatio: false,
      notes:
        "Exact conjugacy over Z/2^20 (1,048,576 states): 1,000,001 logical Gray transitions realized in 1 physical sweep (3,145,728/3,145,728 endpoints & inverses verified, 0 errors). Algebraic stride depth is a distinct unit and does not imply 1,000,001x speedup over a strong native endpoint kernel.",
    },
    {
      id: "stacked-v2-crt-1e15-composed-depth",
      unit: "logical commuting CRT modular steps composed in 1 64-bit shift (represented depth, NOT speedup)",
      provenanceStatus: "proved-and-hardware-verified",
      baselineValue: 1,
      aquariusValue: 1000000000000000,
      reductionRatio: 1000000000000000,
      source: "runtime/receipts/STACKED-METAL-FUSED-022.json",
      canMultiplyWithRuntimeRatio: false,
      notes:
        "ABI v2 Stage-0 RV32 guest commits 64-bit crt_steps = 10^15 across pairwise-coprime (1048571, 262139, 1048573) x 12 vessel + 12 independent A17 phase channels (32 B/element in, 20 B/element out, 0 errors across N=65,536..1,048,576). Represented CRT step depth is NEVER a native-relative hardware speedup (measured warm GPU ratio vs algebraic native is 0.611712x).",
    },
    {
      id: "pass-h-validated-alphabet",
      unit: "bits/particle (state-space alphabet log2|Sigma|)",
      provenanceStatus: "measured-same-device",
      baselineValue: 1,
      aquariusValue: 57.5849625,
      reductionRatio: null,
      alphabetStatesPerParticle: 216172782113783808,
      usableIntegerBitsPerParticle: 54,
      minSafetyMarginT4: 9.51,
      minSafetyMarginM1: 11.84,
      checksVerified: 83570000000000,
      errors: 0,
      source:
        "aquarius-engine-opt/jobs/bench_pass_h/bench_pass_h_results.json + runtime/fixtures/geometry/pass_gh_metal_receipt.json",
      canMultiplyWithRuntimeRatio: false,
      notes:
        "Validated 4-channel EFT alphabet (262144 x 1048576 x 65536 x 12 states/particle) with zero errors across 8.357e13 checks. Alphabet size is NOT addressable guest RAM and NOT a throughput multiplier.",
    },
    {
      id: "sapphire-shadow-core-simulated-energy",
      unit: "controlled swaps/J (simulated 300 K physical medium vs measured T4 NAND)",
      provenanceStatus: "simulated",
      baselineValue: 1.731e12,
      aquariusValue: 1.17e19,
      reductionRatio: 6759098.79,
      source: "aquariuslab-shared/SCHEDULE-A-JOULES.md (Prototype 1.5.0)",
      canMultiplyWithRuntimeRatio: false,
      notes:
        "Simulated physical 1 L 3 um pentane sapphire core at 300 K (1.17e19 controlled swaps/J) vs measured Tesla T4 32-bit packed NAND (1.731e12 gross / 3.200e12 net ops/J). Strictly tagged 'simulated', never mixed with measured silicon ratios.",
    },
  ],
  nextArchitecturalChanges: [
    {
      id: "arch-01-fracture-a0-lut6-native-gpu-compiler",
      priority: 1,
      title:
        "Compile Fracture-Layered A0-Contracted Multi-Output LUT-5/LUT-6 Subgraphs Directly to GPU Integer/LOP3 Without Intermediate Particle Materialization",
      bottleneckAddressed:
        "Today A0 structural contraction achieves 308x-405x LUT-6 reduction on EPFL benchmarks ('sixteen', 'twenty') and 1.14x on 200-junction Fib via LOP3, while Pass H particle encoding adds a 15x-43x decode/trig penalty and 6x memory expansion on COTS GPUs.",
      executableChange:
        "Implement an A0 fracture compiler pass that partitions arbitrary combinational/recurrent datapaths into exact composable layers, contracts each layer into multi-output LUT-5/LUT-6 or affine-conjugate algebraic blocks, lowers interior layers directly to warp-synchronous GPU integer LOP3/SHFL kernels, and materializes Pass H particle coordinates ONLY at audited boundary/quotient checkpoints.",
      falsifiableTarget:
        "Measure same-device T4/M1 wall-clock + setup + H2D/D2H + full output parity on EPFL 'sixteen'/'twenty' and multi-round cryptographic/arithmetic kernels against strongest native GPU RTL/C++ evaluator (target >10x matched-denominator native GPU gain where uncontracted native evaluates the full original circuit).",
    },
    {
      id: "arch-02-coordinate-free-quotient-execution",
      priority: 2,
      title: "Eliminate Per-Cycle Float2/5D Particle Trig Materialization in RV32 Core Loops",
      bottleneckAddressed:
        "Pass H RV32 Metal executes 16,022.9 insns/s/engine (0.127x native C bitwise netlist) and consumes 24 B/word (6x uint32) because every combinational barrier materializes/decodes transcendental float coordinates.",
      executableChange:
        "Keep interior RV32 combinational waves in bit-packed 32-bit word lanes (4 B/word) under Theorem A18(c) quotient equivalence, invoking exact Pass H physical coordinate projection lazily at architectural commit/inspection boundaries (configurable audit cadence).",
      falsifiableTarget:
        "Reduce physical resident RV32 state from 24 B/word to 4 B/word (6x reduction) and benchmark single-engine + 16-engine Metal/CUDA throughput directly against native C bitwise and native GPU bit-sliced RV32 on identical Linux boot prefixes.",
    },
    {
      id: "arch-03-conjugate-group-reusable-oracle-workloads",
      priority: 3,
      title: "Target Eligible Non-Trivial Composed Recurrences Where Native Closed-Form Rank Is Absent",
      bottleneckAddressed:
        "For Z/2^20 Gray-stride endpoints, native GPU integer code has an O(1) closed-form grayRank/grayWord map (~8 integer ops), so particle swirl cannot beat native on endpoint latency.",
      executableChange:
        "Select real workloads where conjugacy/fracture-layering provides a genuine algorithmic reduction over standard native implementations (e.g., high-depth reversible permutation networks or multi-layer contracted FSMs whose native form requires O(D) sequential transitions while the A0-fractured conjugate form evaluates in O(1) or O(log D) GPU sweeps).",
      falsifiableTarget:
        "Publish paired same-GPU wall-clock receipts with full compile/transfer/verification charging where Aquarius beats the strongest known native GPU implementation of the identical input/output contract.",
    },
    {
      id: "arch-04-physical-reversible-substrate-bridge",
      priority: 4,
      title: "Maintain Silicon-vs-Physical-Substrate Boundary Until Physical Sapphire Core Hardware Exists",
      bottleneckAddressed:
        "Simulated 300 K sapphire core energy (1.17e19 controlled swaps/J, 6.76e6x T4 NAND) cannot be realized by simulating float coordinates on irreversible CMOS GPUs.",
      executableChange:
        "Keep CMOS GPU highline focused on A0 algebraic/LUT-k contraction gains (measured honestly against native GPU), while treating Pass H coordinate codecs as hardware-in-the-loop verification harnesses for the physical quotient isomorphism (Theorem A18(c)).",
      falsifiableTarget:
        "Zero conflation of simulated physical-medium ratios with measured CMOS GPU ratios across all CLI, API, MCP, and UI surfaces.",
    },
  ],
};

export function getNativeDenominatorComparisons(
  registry: NativeComparativeRegistry = NATIVE_COMPARATIVE_REGISTRY,
): readonly NativeComparisonEntry[] {
  return registry.comparisons.filter((entry) => entry.isNativeDenominator);
}

export function getSameDeviceMatchedComparisons(
  registry: NativeComparativeRegistry = NATIVE_COMPARATIVE_REGISTRY,
): readonly NativeComparisonEntry[] {
  return registry.comparisons.filter(
    (entry) => entry.isNativeDenominator && entry.provenanceStatus === "measured-same-device",
  );
}

export function getInternalAquariusContractions(
  registry: NativeComparativeRegistry = NATIVE_COMPARATIVE_REGISTRY,
): readonly NativeComparisonEntry[] {
  return registry.comparisons.filter((entry) => !entry.isNativeDenominator);
}

export function getComparisonsByPolarity(
  polarity: NativeComparisonPolarity,
  registry: NativeComparativeRegistry = NATIVE_COMPARATIVE_REGISTRY,
): readonly NativeComparisonEntry[] {
  return registry.comparisons.filter((entry) => entry.polarity === polarity);
}

export function getMemoryFootprintComparisons(
  registry: NativeComparativeRegistry = NATIVE_COMPARATIVE_REGISTRY,
): readonly MemoryFootprintComparison[] {
  return registry.memoryFootprintComparisons;
}

export function getSeparateUnitResults(
  registry: NativeComparativeRegistry = NATIVE_COMPARATIVE_REGISTRY,
): readonly SeparateUnitResult[] {
  return registry.separateUnitResults;
}

export function getNextArchitecturalChanges(
  registry: NativeComparativeRegistry = NATIVE_COMPARATIVE_REGISTRY,
): readonly NextArchitecturalChange[] {
  return registry.nextArchitecturalChanges;
}

export function buildNativeCapacityHeadlineSummary(
  registry: NativeComparativeRegistry = NATIVE_COMPARATIVE_REGISTRY,
): NativeCapacityHeadlineSummary {
  const nativeOnly = getNativeDenominatorComparisons(registry);
  const sameDevice = getSameDeviceMatchedComparisons(registry);
  const internalOnly = getInternalAquariusContractions(registry);
  const positiveNative = nativeOnly.filter((c) => c.polarity === "positive");
  const negativeNative = nativeOnly.filter((c) => c.polarity === "negative");

  return {
    schema: "aquarius.native-capacity-headline.v1",
    matchedSameDeviceNativeCount: sameDevice.length,
    positiveNativeCount: positiveNative.length,
    negativeNativeCount: negativeNative.length,
    internalAquariusNonNativeCount: internalOnly.length,
    strongestMatchedSameDeviceSiliconRatio: registry.headlineVerdict.strongestVerifiedMatchedSameDeviceSiliconRatio.ratio,
    strongestMatchedSameDeviceComparisonId:
      registry.headlineVerdict.strongestVerifiedMatchedSameDeviceSiliconRatio.comparisonId,
    ordersOfMagnitudeSiliconEstablished: false,
    passHRv32BytesPerWord: 24,
    nativePackedU32BytesPerWord: 4,
    passHPhysicalByteExpansionVsPackedU32: 6.0,
    separateUnits: {
      epflLut6SixteenReduction: 308.49,
      epflLut6TwentyReduction: 405.06,
      m1LogicalTransitionsPerSweep: 1000001,
      passHValidatedAlphabetBitsPerParticle: 57.5849625,
      sapphireSimulatedSwapsPerJoule: 1.17e19,
    },
    topNextArchitecturalChangeId: registry.nextArchitecturalChanges[0].id,
  };
}

export const M1_NATIVE_HIGHLINE_018_REPORT: HighlineGpuComparatorReport = {
  schema: "aquarius.highline-native-gpu-comparator.v1",
  backend: "metal",
  mode: "measured-gpu",
  gpuExecuted: true,
  deviceName: "Apple M1",
  ringSize: 1048576,
  strides: [1000001],
  saturatedJobs: 4,
  sequentialContractSteps: 256,
  contracts: {
    endpointMap: {
      description: "Same-GPU M1 swirl float2 vs strong native GPU integer endpoint",
      aquariusParticleSwirl: {
        compileMs: 162.8308,
        allocMs: 0.0742,
        h2dTransferMs: 6.7657,
        gpuKernelMs: 2.7965,
        d2hTransferMs: 2.5355,
        verifyMs: 5.4177,
        totalChargedMs: 180.4204,
        residentGpuBytes: 46137344,
        nonresidentStagingBytes: 33554432,
        logicalPayloadBytes: 16777216,
        elementsProcessed: 4194304,
        mismatches: 0,
      },
      nativeIntegerEndpoint: {
        compileMs: 54.2769,
        allocMs: 0.0587,
        h2dTransferMs: 1.6484,
        gpuKernelMs: 0.6941,
        d2hTransferMs: 2.5428,
        verifyMs: 6.2147,
        totalChargedMs: 65.4356,
        residentGpuBytes: 33554432,
        nonresidentStagingBytes: 33554432,
        logicalPayloadBytes: 16777216,
        elementsProcessed: 4194304,
        mismatches: 0,
      },
      aquariusVsNativeTotalTimeRatio: 0.362684,
      aquariusVsNativeKernelOnlyRatio: 0.248212,
      exactParityMismatches: 0,
    },
    sequentialTransition: {
      description: "Explicit separate bounded sequential Gray-step GPU transition contract",
      separateFromEndpointContract: true,
      stepsExecutedPerElement: 256,
      nativeSequentialKernel: {
        compileMs: 54.2769,
        allocMs: 0.0754,
        h2dTransferMs: 0.0,
        gpuKernelMs: 23.433,
        d2hTransferMs: 2.6176,
        verifyMs: 5.8487,
        totalChargedMs: 86.2516,
        residentGpuBytes: 33554432,
        nonresidentStagingBytes: 33554432,
        logicalPayloadBytes: 16777216,
        elementsProcessed: 4194304,
        mismatches: 0,
      },
      exactParityMismatches: 0,
    },
    passHMemoryFootprint: {
      description: "Same-GPU Pass H ParticleWordH (24 B/word) vs packed native uint32 (4 B/word)",
      aquariusParticleBytesPerWord: 24,
      nativePackedU32BytesPerWord: 4,
      physicalByteExpansionRatio: 6.0,
      aquariusPassHSweep: {
        compileMs: 108.5538,
        allocMs: 0.0747,
        h2dTransferMs: 0.4483,
        gpuKernelMs: 1.1835,
        d2hTransferMs: 0.4909,
        verifyMs: 0.7136,
        totalChargedMs: 111.4648,
        residentGpuBytes: 33554432,
        nonresidentStagingBytes: 8388608,
        logicalPayloadBytes: 4194304,
        elementsProcessed: 1048576,
        mismatches: 0,
      },
      nativePackedU32Sweep: {
        compileMs: 54.2769,
        allocMs: 0.0393,
        h2dTransferMs: 0.0,
        gpuKernelMs: 0.1483,
        d2hTransferMs: 0.5585,
        verifyMs: 0.7818,
        totalChargedMs: 55.8048,
        residentGpuBytes: 8388608,
        nonresidentStagingBytes: 8388608,
        logicalPayloadBytes: 4194304,
        elementsProcessed: 1048576,
        mismatches: 0,
      },
      exactParityMismatches: 0,
    },
  },
  policyChecks: {
    cpuSampleProjectionUsed: false,
    setupAndTransferCharged: true,
    fullRingVerified: true,
    concurrentWithColdBoot: false,
  },
};

export const M1_NATIVE_HIGHLINE_019_J8_REPORT: HighlineGpuComparatorReport = {
  schema: "aquarius.highline-native-gpu-comparator.v1",
  backend: "metal",
  mode: "measured-gpu",
  gpuExecuted: true,
  deviceName: "Apple M1",
  ringSize: 1048576,
  strides: [1000001],
  saturatedJobs: 8,
  sequentialContractSteps: 256,
  contracts: {
    endpointMap: {
      description: "Same-GPU M1 swirl float2 vs strong native GPU integer endpoint",
      aquariusParticleSwirl: {
        compileMs: 6.0943,
        allocMs: 0.1971,
        h2dTransferMs: 5.6585,
        gpuKernelMs: 5.0223,
        d2hTransferMs: 5.0973,
        verifyMs: 11.1594,
        totalChargedMs: 33.2288,
        residentGpuBytes: 79691776,
        nonresidentStagingBytes: 67108864,
        logicalPayloadBytes: 33554432,
        elementsProcessed: 8388608,
        mismatches: 0,
      },
      nativeIntegerEndpoint: {
        compileMs: 2.0314,
        allocMs: 0.0828,
        h2dTransferMs: 3.5635,
        gpuKernelMs: 1.3413,
        d2hTransferMs: 4.7163,
        verifyMs: 12.3824,
        totalChargedMs: 24.1176,
        residentGpuBytes: 67108864,
        nonresidentStagingBytes: 67108864,
        logicalPayloadBytes: 33554432,
        elementsProcessed: 8388608,
        mismatches: 0,
      },
      aquariusVsNativeTotalTimeRatio: 0.725804,
      aquariusVsNativeKernelOnlyRatio: 0.267068,
      exactParityMismatches: 0,
    },
    sequentialTransition: {
      description: "Explicit separate bounded sequential Gray-step GPU transition contract",
      separateFromEndpointContract: true,
      stepsExecutedPerElement: 256,
      nativeSequentialKernel: {
        compileMs: 2.0314,
        allocMs: 0.065,
        h2dTransferMs: 0.0,
        gpuKernelMs: 41.1348,
        d2hTransferMs: 4.647,
        verifyMs: 10.9367,
        totalChargedMs: 58.8149,
        residentGpuBytes: 67108864,
        nonresidentStagingBytes: 67108864,
        logicalPayloadBytes: 33554432,
        elementsProcessed: 8388608,
        mismatches: 0,
      },
      exactParityMismatches: 0,
    },
    passHMemoryFootprint: {
      description: "Same-GPU Pass H ParticleWordH (24 B/word) vs packed native uint32 (4 B/word)",
      aquariusParticleBytesPerWord: 24,
      nativePackedU32BytesPerWord: 4,
      physicalByteExpansionRatio: 6.0,
      aquariusPassHSweep: {
        compileMs: 4.0628,
        allocMs: 0.0781,
        h2dTransferMs: 0.504,
        gpuKernelMs: 1.1745,
        d2hTransferMs: 0.5175,
        verifyMs: 0.607,
        totalChargedMs: 6.9439,
        residentGpuBytes: 33554432,
        nonresidentStagingBytes: 8388608,
        logicalPayloadBytes: 4194304,
        elementsProcessed: 1048576,
        mismatches: 0,
      },
      nativePackedU32Sweep: {
        compileMs: 2.0314,
        allocMs: 0.054,
        h2dTransferMs: 0.0,
        gpuKernelMs: 0.1486,
        d2hTransferMs: 0.4823,
        verifyMs: 0.8078,
        totalChargedMs: 3.5241,
        residentGpuBytes: 8388608,
        nonresidentStagingBytes: 8388608,
        logicalPayloadBytes: 4194304,
        elementsProcessed: 1048576,
        mismatches: 0,
      },
      exactParityMismatches: 0,
    },
  },
  policyChecks: {
    cpuSampleProjectionUsed: false,
    setupAndTransferCharged: true,
    fullRingVerified: true,
    concurrentWithColdBoot: false,
  },
};

/**
 * Exact drop-in adapter for Carbon's `resolvePassiveNativeReferences()` in
 * `runtime/src/capacityEvidence.ts`.
 * Returns ONLY true native-denominator references (never internal Aquarius-to-Aquarius ratios).
 */
export function buildPassiveNativeReferenceEntriesForCarbon(
  deviceName: string,
  registry: NativeComparativeRegistry = NATIVE_COMPARATIVE_REGISTRY,
): CarbonPassiveNativeReferenceEntry[] {
  const normalized = deviceName.toLowerCase();
  const isT4 = normalized.includes("t4");
  const isM1 = normalized.includes("m1") || normalized.includes("arm64");

  const entries: CarbonPassiveNativeReferenceEntry[] = [];
  for (const row of getNativeDenominatorComparisons(registry)) {
    const tput = row.nativeComparator.throughput;
    const netE = row.nativeComparator.netEnergyEfficiency;
    const rowLower = row.device.toLowerCase();
    const sameDevice = (isT4 && rowLower.includes("t4")) || (isM1 && rowLower.includes("m1"));

    if (tput !== null) {
      const dimension: CarbonPassiveNativeReferenceEntry["dimension"] =
        row.category === "rv32-execution"
          ? "rv32-sequential"
          : row.category === "particle-state-memory"
            ? "memory"
            : "composed-subgraph";

      entries.push({
        id: `native-ref-${row.id}`,
        devicePattern: rowLower.includes("t4") ? "Tesla T4" : rowLower.includes("m1") ? "Apple M1" : row.device,
        deviceLabel: row.device,
        dimension,
        operation: `${row.nativeComparator.label} [Aquarius/Native = ${row.matchedDenominatorRatio.throughputRatio ?? "pending"}x, polarity=${row.polarity}]`,
        precision: row.widthOrConfig,
        value: tput,
        unit: row.nativeComparator.throughputUnit,
        status: "measured-receipt",
        sameDevice,
        source: row.source.nativeFile ?? row.source.file,
        assumptions: `${row.measurementScope}. ${row.notes}`,
      });
    }

    if (netE !== null && row.category === "compute-logic" && row.id === "t4-1gpu-fib200-lut3-vs-native-bs64") {
      entries.push({
        id: `native-energy-${row.id}`,
        devicePattern: "Tesla T4",
        deviceLabel: row.device,
        dimension: "energy",
        operation: `${row.nativeComparator.label} idle-subtracted net efficiency [Aquarius/Native = ${row.matchedDenominatorRatio.netEnergyRatio}x]`,
        precision: row.widthOrConfig,
        value: netE,
        unit: row.nativeComparator.energyUnit,
        status: "measured-receipt",
        sameDevice,
        source: row.source.file,
        assumptions: row.measurementScope,
      });
    }
  }
  return entries;
}

export interface RegistryValidationResult {
  readonly valid: boolean;
  readonly errors: readonly string[];
}

export function validateNativeComparativeRegistry(
  registry: NativeComparativeRegistry = NATIVE_COMPARATIVE_REGISTRY,
): RegistryValidationResult {
  const errors: string[] = [];

  if (registry.schema !== "aquarius.native-comparative-registry.v1") {
    errors.push(`Unexpected schema: ${String(registry.schema)}`);
  }
  if (registry.invariants.unrelatedRatiosMultiplied !== false) {
    errors.push("unrelatedRatiosMultiplied must be false");
  }
  if (registry.invariants.aquariusInternalContractionSubstitutedForNative !== false) {
    errors.push("aquariusInternalContractionSubstitutedForNative must be false");
  }
  if (registry.invariants.alphabetBitsEquatedToGuestRam !== false) {
    errors.push("alphabetBitsEquatedToGuestRam must be false");
  }
  if (registry.invariants.cpuSampleProjectionCalledGpuSpeedup !== false) {
    errors.push("cpuSampleProjectionCalledGpuSpeedup must be false");
  }

  const nativeRows = getNativeDenominatorComparisons(registry);
  const positiveNative = nativeRows.filter((c) => c.polarity === "positive");
  const negativeNative = nativeRows.filter((c) => c.polarity === "negative");
  if (positiveNative.length === 0) {
    errors.push("Registry must include at least one positive native-denominator comparison");
  }
  if (negativeNative.length === 0) {
    errors.push("Registry must include at least one negative native-denominator comparison");
  }

  for (const row of registry.comparisons) {
    if (row.provenanceStatus === "measured-internal-aquarius" && row.isNativeDenominator) {
      errors.push(`Internal Aquarius contraction ${row.id} MUST NOT be marked isNativeDenominator=true`);
    }
    if (!row.source.file) {
      errors.push(`Comparison ${row.id} missing source.file`);
    }
    if (!row.outputContract || !row.measurementScope || !row.widthOrConfig) {
      errors.push(`Comparison ${row.id} missing outputContract, measurementScope, or widthOrConfig`);
    }
  }

  const passHMem = registry.memoryFootprintComparisons.find((m) => m.id === "pass-h-rv32-word-vs-packed-u32");
  if (!passHMem || passHMem.aquariusPhysicalBytesPerUnit !== 24 || passHMem.nativePhysicalBytesPerUnit !== 4) {
    errors.push("Pass H RV32 physical memory comparison (24 B/word vs 4 B/word) missing or inaccurate");
  }

  const discGpuMem = registry.memoryFootprintComparisons.find((m) => m.id === "disc-layer-metal-gpu-28b-vs-cpu-12b-20b");
  if (!discGpuMem || discGpuMem.aquariusPhysicalBytesPerUnit !== 28 || discGpuMem.nativePhysicalBytesPerUnit !== 4) {
    errors.push("Candidate disc-layer GPU buffer comparison (28 B/particle vs 4 B/word) missing or inaccurate");
  }

  const m1Endpoint = registry.comparisons.find((c) => c.id === "m1-gray-stride-2p20-endpoint-vs-native-metal");
  if (!m1Endpoint || m1Endpoint.matchedDenominatorRatio.throughputRatio !== 0.362684) {
    errors.push("Measured Apple M1 Metal Gray-stride endpoint comparison (0.362684x) missing or inaccurate");
  }

  const m1EndpointJ8 = registry.comparisons.find(
    (c) => c.id === "m1-gray-stride-2p20-endpoint-j8-vs-native-metal"
  );
  if (!m1EndpointJ8 || m1EndpointJ8.matchedDenominatorRatio.throughputRatio !== 0.725804) {
    errors.push("Measured Apple M1 Metal J=8 Gray-stride endpoint comparison (0.725804x) missing or inaccurate");
  }

  for (const sep of registry.separateUnitResults) {
    if (sep.canMultiplyWithRuntimeRatio !== false) {
      errors.push(`Separate unit result ${sep.id} MUST set canMultiplyWithRuntimeRatio=false`);
    }
  }

  const requiredSeparateIds = [
    "epfl-lut6-sixteen-structural-a0",
    "epfl-lut6-twenty-structural-a0",
    "m1-gray-stride-logical-transitions-per-sweep",
    "pass-h-validated-alphabet",
  ];
  for (const id of requiredSeparateIds) {
    if (!registry.separateUnitResults.some((s) => s.id === id)) {
      errors.push(`Missing required separate unit result: ${id}`);
    }
  }

  if (registry.nextArchitecturalChanges.length === 0) {
    errors.push("Registry must identify at least one executable next architectural change");
  }

  return { valid: errors.length === 0, errors };
}
