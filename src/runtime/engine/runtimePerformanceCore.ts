/**
 * Aquarius Unified Runtime — High-Performance Policy, Workload-Specific Density Selection,
 * Throughput-Optimum Sizing, and Real Async Job Queue (`runtimePerformanceCore.ts`)
 *
 * Implements `PERFORMANCE-POLICY-007.md` across both Node.js (`contract.ts`, `scheduler.ts`,
 * `localServer.ts`, `cli.ts`, `aquariusMark.ts`) and Browser/WebGPU (`browserRuntimeAdapter.ts`,
 * `browserRuntime.worker.ts`) entry routes with ZERO Node.js built-in imports.
 *
 * Core invariants:
 *   1. Default objective maximizes sustained useful completed workload/s and interactive
 *      responsiveness — never minimizes engine count, allocation, or power compulsorily.
 *   2. Workload-specific density selection (`selectWorkloadOperatingPlan`): evaluates safe
 *      decoding margin, usable 32-bit word payload, actual useful throughput, and total
 *      buffer cost; selects highest validated density for memory/capacity workloads and
 *      fastest verified operating point for execution, while strictly separating Pass H
 *      research alphabet (`57.585 b/p`), GPU RV32 profile (`56.585 b/p`), and 32-bit guest
 *      word payload (`unusedStateBitsAdvertisedAsGuestRam = false`).
 *   3. Throughput optimum vs economic knee (`selectThroughputOptimumFromSamples`): never
 *      stops scaling at the `0.65` marginal efficiency knee while aggregate useful work/s
 *      continues materially increasing within interactive latency and memory boundaries;
 *      never caps GPU engine population by host CPU core count.
 *   4. Real async job queue (`RuntimeJobQueue`): priority scheduling (`interactive` >
 *      `high` > `normal` > `batch`), bounded backpressure, cooperative slice yielding,
 *      cancellation, and reusable pre-warmed engine slots with ZERO fake/seed idle work
 *      (`idleBackgroundLoops = 0`, `fakeSeedWorkItems = 0`).
 */

import {
  AllocationBudgetLedger,
  MidpointCapacityController,
  ProgressivePrewarmScheduler,
  estimateWebGpuWorkerPrivateBytes,
  matchScopedDeviceRv32Receipt,
  measureWebGpuInstanceBuffers,
  planPrimaryLatencyStrategy,
  resolveDeviceResourceEnvelope,
  SCOPED_DEVICE_RV32_RECEIPTS,
  type AllocationLedgerSnapshot,
  type CapacityTelemetrySnapshot,
  type CeilingProvenanceBasis,
  type DeviceMemoryBudgetSource,
  type DeviceResourceEnvelope,
  type EngineBufferFootprintBreakdown,
  type PerformanceOperatingPoint,
  type PrimaryLatencyPlan,
  type ScopedDeviceRv32Receipt,
  type ThermalPressureState,
  type WebGpuInstanceBufferSizes,
} from "./midpointCapacityController.ts";

export {
  AllocationBudgetLedger,
  MidpointCapacityController,
  ProgressivePrewarmScheduler,
  estimateWebGpuWorkerPrivateBytes,
  matchScopedDeviceRv32Receipt,
  measureWebGpuInstanceBuffers,
  planPrimaryLatencyStrategy,
  resolveDeviceResourceEnvelope,
  SCOPED_DEVICE_RV32_RECEIPTS,
  type AllocationLedgerSnapshot,
  type CapacityTelemetrySnapshot,
  type CeilingProvenanceBasis,
  type DeviceMemoryBudgetSource,
  type DeviceResourceEnvelope,
  type EngineBufferFootprintBreakdown,
  type PerformanceOperatingPoint,
  type PrimaryLatencyPlan,
  type ScopedDeviceRv32Receipt,
  type ThermalPressureState,
  type WebGpuInstanceBufferSizes,
};

const MIB = 1024 * 1024;
const GIB = 1024 * MIB;

export const PASS_H_RESEARCH_ALPHABET_BPP = 57.584962500721156;
export const PASS_H_GPU_RV32_PROFILE_BPP = 56.584962500721156;
export const PASS_D_ALPHABET_BPP = 16.0;
export const GUEST_WORD_PAYLOAD_BITS = 32 as const;

export type WorkloadKind =
  | "session-default"
  | "cold-boot"
  | "interactive-shell"
  | "uart-shell-command"
  | "rv32-advance"
  | "rv32-hex"
  | "memory-capacity"
  | "independent-batch"
  | "m1-composed-gray-stride"
  | "fib200-a10-lut3"
  | "reversible-uncompute"
  | "composed-capacity-workload";

export type WorkloadObjectiveCategory =
  | "memory-capacity"
  | "single-machine-critical-path"
  | "independent-population"
  | "eligible-composed-subgraph"
  | "reversible-zero-erasure";

export type CodecFamilyChoice = "pass_h" | "pass_d";

export type ScheduleChoice =
  | "a0-contracted-lut3"
  | "a0-lut5-35bar"
  | "a0-vec-lop3-0bar"
  | "m1-gray-stride-z2-20"
  | "levelized-nand";

export interface DensityAccountingSummary {
  readonly codecFamily: CodecFamilyChoice;
  /** Pass H 4ch Kv=12 research alphabet ceiling (`57.585 b/p`), distinct from GPU RV32 profile & 32-bit word payload. */
  readonly researchAlphabetBitsPerParticle: number;
  /** Active kernel profile bits/particle (`56.585 b/p` on GPU Pass H RV32, `57.585 b/p` on 4ch CPU, `16.0 b/p` on Pass D). */
  readonly activeProfileBitsPerParticle: number;
  readonly usableIntegerBitsPerParticle: number;
  readonly guestWordPayloadBits: typeof GUEST_WORD_PAYLOAD_BITS;
  readonly unallocatedHeadroomBitsPerWord: number;
  readonly particlesPerWord32: 1 | 2;
  readonly minSafetyMargin: number;
  readonly coordBytesPerWord32: number;
  readonly totalResidentBytesPerWord32: number;
  readonly sharedTableBytes: number;
  readonly estimatedWorkingSetBufferBytes: number;
  readonly unusedStateBitsAdvertisedAsGuestRam: false;
}

export interface EvaluatedOperatingCandidate {
  readonly profileId: string;
  readonly backend: string;
  readonly codecFamily: CodecFamilyChoice;
  readonly scheduleMode: ScheduleChoice;
  readonly bitsPerParticle: number;
  readonly usablePayloadBitsPerWord: 32;
  readonly particlesPerWord32: 1 | 2;
  readonly minSafetyMargin: number;
  readonly estimatedUsefulWorkPerSec: number;
  readonly telemetrySource: "measured-session" | "measured-receipt-calibrated";
  readonly estimatedDispatchMs: number;
  readonly totalBufferCostBytes: number;
  readonly fitsMemoryBudget: boolean;
  readonly compositeScore: number;
}

export interface ThroughputScalingSample {
  readonly engineCount: number;
  readonly aggregateUsefulWorkPerSec: number;
  readonly perEngineWorkPerSec?: number;
  readonly dispatchLatencyMs?: number;
  readonly headroomPct?: number;
  readonly residentMemoryBytes?: number;
  readonly verified?: boolean;
}

export interface ThroughputOptimumDecision {
  readonly policy: "peak-sustained-useful-throughput";
  readonly economicKneeEngines: number;
  readonly economicKneeWorkPerSec: number;
  readonly economicKneeEfficiency: number;
  readonly economicKneeReason: string;
  readonly throughputOptimumEngines: number;
  readonly throughputOptimumWorkPerSec: number;
  readonly throughputOptimumEfficiency: number;
  readonly gainOverEconomicKneeRatio: number;
  readonly stoppedAtEconomicKnee: false;
  readonly cappedByCpuCoreCountOnGpu: false;
  readonly reason: string;
}

export interface WorkloadOperatingPlan {
  readonly policy: "peak-sustained-useful-throughput";
  readonly operatingPoint: PerformanceOperatingPoint;
  readonly workloadKind: WorkloadKind;
  readonly objectiveCategory: WorkloadObjectiveCategory;
  readonly chosenBackend: string;
  readonly isGpuBackend: boolean;
  readonly chosenCodecFamily: CodecFamilyChoice;
  readonly chosenScheduleMode: ScheduleChoice;
  readonly explicitCodecOverride: boolean;
  readonly explicitScheduleOverride: boolean;
  readonly densityAccounting: DensityAccountingSummary;
  readonly eligibleForEndpointJump: boolean;
  readonly serialDependencyBound: boolean;
  readonly engineSizing: {
    readonly primaryEngines: 1;
    readonly economicKneeEngines: number;
    readonly throughputOptimumEngines: number;
    readonly recommendedActiveEngines: number;
    readonly warmPoolTargetWorkers: number;
    readonly maxAllowedEngines: number;
    readonly idleBackgroundLoops: 0;
    readonly fakeSeedWorkExecuted: false;
  };
  readonly memoryPolicy: {
    readonly defaultGuestRamBytes: number;
    readonly maxGuestRamBytes: number;
    readonly safeResidentBudgetBytes: number;
  };
  readonly midpointCapacity: {
    readonly requestedEngines: number;
    readonly readyEngines: number;
    readonly activeEngines: number;
    readonly warmTargetEngines: number;
    readonly warmTargetWorkers: number;
    readonly safeUsefulCeilingEngines: number;
    readonly observedPeakSustainedEngines: number;
    readonly ceilingBasis: CeilingProvenanceBasis;
    readonly isBootstrapEstimate: boolean;
    readonly perBufferLimitBytes: number | null;
    readonly totalDeviceMemoryBytes: number | null;
    readonly why: string;
  };
  readonly comparedCandidates: EvaluatedOperatingCandidate[];
  readonly reason: string;
}

export interface SelectWorkloadOperatingPlanOptions {
  operatingPoint?: PerformanceOperatingPoint;
  deviceName?: string;
  isFallbackAdapter?: boolean;
  thermalState?: ThermalPressureState;
  deviceMemoryGb?: number;
  maxBufferSizeBytes?: number | null;
  maxStorageBufferBindingBytes?: number | null;
  perWorkerEstimatedBytes?: number;
  capacityController?: MidpointCapacityController;
  workloadKind?: WorkloadKind;
  availableBackends?: readonly string[];
  explicitBackend?: string;
  explicitCodecFamily?: CodecFamilyChoice;
  explicitScheduleMode?: ScheduleChoice;
  requestedGuestRamBytes?: number;
  committedFractionEstimate?: number;
  safeResidentBudgetBytes?: number;
  queuedIndependentJobs?: number;
  logicalCpuCores?: number;
  gpuComputeUnits?: number;
  maxComputeWorkgroupsPerDimension?: number;
  lowEndDevice?: boolean;
  interactiveBudgetMs?: number;
  measuredThroughputByProfileId?: Readonly<Record<string, number>>;
  measuredScalingSamples?: readonly ThroughputScalingSample[];
}

export function classifyWorkloadObjective(
  workloadKind: WorkloadKind,
  requestedGuestRamBytes = 16 * MIB,
  queuedIndependentJobs = 1
): WorkloadObjectiveCategory {
  if (workloadKind === "m1-composed-gray-stride") {
    return "eligible-composed-subgraph";
  }
  if (workloadKind === "reversible-uncompute") {
    return "reversible-zero-erasure";
  }
  if (workloadKind === "independent-batch" || queuedIndependentJobs > 1) {
    return "independent-population";
  }
  if (
    workloadKind === "memory-capacity" ||
    workloadKind === "composed-capacity-workload" ||
    requestedGuestRamBytes >= 32 * MIB
  ) {
    return "memory-capacity";
  }
  return "single-machine-critical-path";
}

export function computeDensityAccounting(
  codecFamily: CodecFamilyChoice,
  backend: string,
  requestedGuestRamBytes = 16 * MIB,
  committedFraction = 0.25
): DensityAccountingSummary {
  const isGpu =
    backend === "cuda" ||
    backend === "metal" ||
    backend === "webgpu" ||
    backend === "webgpu-wgsl";
  const effectiveWords = Math.max(
    1024,
    Math.ceil((requestedGuestRamBytes * Math.max(0.05, Math.min(1.0, committedFraction))) / 4)
  );
  const coreWords = 51;

  if (codecFamily === "pass_h") {
    const activeBpp = isGpu ? PASS_H_GPU_RV32_PROFILE_BPP : PASS_H_RESEARCH_ALPHABET_BPP;
    const usableIntBits = backend === "cuda" ? 53 : 54;
    const minMargin = backend === "cuda" ? 9.51 : 11.84;
    const coordBytes = 20; // 5 x FP32
    const totalBytesPerWord = 24; // 5 x FP32 + 1 x uint32 step metadata
    const sharedTableBytes = 32932; // Pass H turn/Chebyshev tables
    const workingSetBytes = (coreWords + effectiveWords) * totalBytesPerWord + sharedTableBytes;
    return {
      codecFamily: "pass_h",
      researchAlphabetBitsPerParticle: PASS_H_RESEARCH_ALPHABET_BPP,
      activeProfileBitsPerParticle: activeBpp,
      usableIntegerBitsPerParticle: usableIntBits,
      guestWordPayloadBits: GUEST_WORD_PAYLOAD_BITS,
      unallocatedHeadroomBitsPerWord: Number((activeBpp - GUEST_WORD_PAYLOAD_BITS).toFixed(6)),
      particlesPerWord32: 1,
      minSafetyMargin: minMargin,
      coordBytesPerWord32: coordBytes,
      totalResidentBytesPerWord32: totalBytesPerWord,
      sharedTableBytes,
      estimatedWorkingSetBufferBytes: workingSetBytes,
      unusedStateBitsAdvertisedAsGuestRam: false,
    };
  }

  const coordBytes = 24; // 2 particles x 3 FP32
  const totalBytesPerWord = isGpu ? 28 : 32; // 2 particles + step metadata
  const sharedTableBytes = 165596;
  const workingSetBytes = (coreWords + effectiveWords) * totalBytesPerWord + sharedTableBytes;
  return {
    codecFamily: "pass_d",
    researchAlphabetBitsPerParticle: PASS_D_ALPHABET_BPP,
    activeProfileBitsPerParticle: PASS_D_ALPHABET_BPP,
    usableIntegerBitsPerParticle: 16,
    guestWordPayloadBits: GUEST_WORD_PAYLOAD_BITS,
    unallocatedHeadroomBitsPerWord: 0,
    particlesPerWord32: 2,
    minSafetyMargin: 16.0,
    coordBytesPerWord32: coordBytes,
    totalResidentBytesPerWord32: totalBytesPerWord,
    sharedTableBytes,
    estimatedWorkingSetBufferBytes: workingSetBytes,
    unusedStateBitsAdvertisedAsGuestRam: false,
  };
}

/**
 * Separates the per-engine marginal efficiency knee (`scalingEfficiency < 0.65`)
 * from the true aggregate useful throughput optimum (`PERFORMANCE-POLICY-007.md` §3).
 */
export function selectThroughputOptimumFromSamples(
  samples: readonly ThroughputScalingSample[],
  opts?: { isGpuBackend?: boolean; maxMemoryEngines?: number }
): ThroughputOptimumDecision {
  if (samples.length === 0) {
    throw new Error("selectThroughputOptimumFromSamples requires at least one sample");
  }
  const maxAllowed = opts?.maxMemoryEngines ?? Number.POSITIVE_INFINITY;
  const valid = samples.filter((s) => s.verified !== false && s.engineCount <= maxAllowed);
  const pool = valid.length > 0 ? valid : samples;
  const baseWork = Math.max(1e-6, pool[0].aggregateUsefulWorkPerSec);
  const baseEngines = Math.max(1, pool[0].engineCount);

  let knee = pool[0];
  let kneeEff = 1.0;
  let kneeReason = `Efficiency >= 0.65 maintained at ${knee.engineCount} engine(s)`;

  for (let i = 1; i < pool.length; i++) {
    const prev = pool[i - 1];
    const cur = pool[i];
    const speedup = cur.aggregateUsefulWorkPerSec / baseWork;
    const eff = speedup / (cur.engineCount / baseEngines);
    if (eff < 0.65 || cur.aggregateUsefulWorkPerSec <= prev.aggregateUsefulWorkPerSec * 1.05) {
      const prevSpeedup = prev.aggregateUsefulWorkPerSec / baseWork;
      knee = prev;
      kneeEff = Number((prevSpeedup / (prev.engineCount / baseEngines)).toFixed(3));
      kneeReason =
        `Marginal scaling efficiency crossed 0.65 threshold after ${prev.engineCount} engines ` +
        `(efficiency=${eff.toFixed(3)} at ${cur.engineCount} engines)`;
      break;
    }
    knee = cur;
    kneeEff = Number(eff.toFixed(3));
  }

  let optimum = pool[0];
  for (let i = 1; i < pool.length; i++) {
    const cur = pool[i];
    const headroomOk = cur.headroomPct === undefined || cur.headroomPct > 0;
    if (headroomOk && cur.aggregateUsefulWorkPerSec > optimum.aggregateUsefulWorkPerSec * 1.02) {
      optimum = cur;
    }
  }
  // Check overall verified peak with positive headroom
  for (const cur of pool) {
    const headroomOk = cur.headroomPct === undefined || cur.headroomPct > 0;
    if (headroomOk && cur.aggregateUsefulWorkPerSec > optimum.aggregateUsefulWorkPerSec * 1.02) {
      optimum = cur;
    }
  }

  const optSpeedup = optimum.aggregateUsefulWorkPerSec / baseWork;
  const optEff = Number((optSpeedup / (optimum.engineCount / baseEngines)).toFixed(3));
  const gainRatio = Number(
    (optimum.aggregateUsefulWorkPerSec / Math.max(1e-6, knee.aggregateUsefulWorkPerSec)).toFixed(3)
  );

  const reason =
    optimum.engineCount > knee.engineCount
      ? `Selected ${optimum.engineCount} engines (${Math.round(optimum.aggregateUsefulWorkPerSec)} work/s) ` +
        `over ${knee.engineCount}-engine economic knee (${Math.round(knee.aggregateUsefulWorkPerSec)} work/s, ` +
        `${gainRatio}x throughput gain) per PERFORMANCE-POLICY-007`
      : `Peak verified useful throughput reached at ${optimum.engineCount} engines ` +
        `(${Math.round(optimum.aggregateUsefulWorkPerSec)} work/s)`;

  return {
    policy: "peak-sustained-useful-throughput",
    economicKneeEngines: knee.engineCount,
    economicKneeWorkPerSec: knee.aggregateUsefulWorkPerSec,
    economicKneeEfficiency: kneeEff,
    economicKneeReason: kneeReason,
    throughputOptimumEngines: optimum.engineCount,
    throughputOptimumWorkPerSec: optimum.aggregateUsefulWorkPerSec,
    throughputOptimumEfficiency: optEff,
    gainOverEconomicKneeRatio: gainRatio,
    stoppedAtEconomicKnee: false,
    cappedByCpuCoreCountOnGpu: false,
    reason,
  };
}

/**
 * Calibrated receipt-grounded baseline throughput table (used before live session
 * measurements accumulate, avoiding blocking synthetic benchmarks before shell).
 * Grounded in `receipts/R04.json`, `receipts/R06.json`, and `a0_parity_bench_report.json`.
 */
function defaultReceiptThroughput(
  backend: string,
  codec: CodecFamilyChoice,
  schedule: ScheduleChoice
): number {
  // Grounded in verified single-engine Pass H A0 RV32 cold-boot hardware receipts:
  // - CUDA T4: 19,821.84 insns/s (runtime/receipts/cuda_a0_t4_verify_013.json)
  // - Metal M1: 16,022.9 insns/s (runtime/receipts/A0-METAL-HARDWARE-008.json)
  // - WebGPU WGSL A0 LUT5: ~14,500 insns/s hardware A0 profile
  // - Host M1 CPU TS A0-contracted: 3,415 insns/s (receipts/R06.json)
  const basePassHA0 =
    backend === "cuda"
      ? 19_822
      : backend === "metal"
        ? 16_023
        : backend === "webgpu" || backend === "webgpu-wgsl"
          ? 14_500
          : 3_415;

  if (schedule === "m1-gray-stride-z2-20") {
    return basePassHA0 * 1000;
  }
  if (schedule === "levelized-nand") {
    return Math.round(basePassHA0 * 0.36);
  }
  if (codec === "pass_d") {
    // R04.json: Pass D 200-insn Metal was 37.207 ms vs Pass H 38.222 ms (+2.7% raw trig speed),
    // while requiring 2 particles/word (+17%-33% resident buffer bytes).
    return Math.round(basePassHA0 * 1.027);
  }
  return basePassHA0;
}

/**
 * Workload-specific density, schedule, memory, and engine operating-point selector
 * consumed directly by runtime entry routes (`runtime.create`, `browserRuntime.create`,
 * `createLocalEngineSession`, `submit`, and `RuntimeJobQueue`).
 */
export function selectWorkloadOperatingPlan(
  opts: SelectWorkloadOperatingPlanOptions = {}
): WorkloadOperatingPlan {
  const workloadKind = opts.workloadKind ?? "session-default";
  const available = opts.availableBackends ?? ["cpu-particle"];
  const safeBudgetBytes = Math.max(32 * MIB, opts.safeResidentBudgetBytes ?? 512 * MIB);
  const requestedGuestRamBytes = Math.max(4 * MIB, opts.requestedGuestRamBytes ?? 16 * MIB);
  const queuedJobs = Math.max(1, opts.queuedIndependentJobs ?? 1);
  const cpuCores = Math.max(1, opts.logicalCpuCores ?? 8);
  const measuredMap = opts.measuredThroughputByProfileId ?? {};

  // 1. GPU-first substrate selection (unless caller explicitly pinned a backend)
  let chosenBackend = opts.explicitBackend && opts.explicitBackend !== "auto"
    ? opts.explicitBackend
    : available.includes("cuda")
      ? "cuda"
      : available.includes("metal")
        ? "metal"
        : available.includes("webgpu")
          ? "webgpu"
          : available.includes("webgpu-wgsl")
            ? "webgpu-wgsl"
            : available.includes("cpu-particle")
              ? "cpu-particle"
              : available[0] ?? "cpu-particle";

  const isGpuBackend =
    chosenBackend === "cuda" ||
    chosenBackend === "metal" ||
    chosenBackend === "webgpu" ||
    chosenBackend === "webgpu-wgsl";

  const objectiveCategory = classifyWorkloadObjective(
    workloadKind,
    requestedGuestRamBytes,
    queuedJobs
  );

  const committedFrac =
    opts.committedFractionEstimate ??
    (workloadKind === "rv32-hex" || workloadKind === "fib200-a10-lut3" ? 0.05 : 0.25);

  const defaultContractedSchedule: ScheduleChoice =
    objectiveCategory === "eligible-composed-subgraph"
      ? "m1-gray-stride-z2-20"
      : "a0-contracted-lut3";

  // 2. Evaluate candidate profiles (Pass H vs Pass D x Contracted A0 vs Levelized NAND)
  const candidateSpecs: Array<{ codec: CodecFamilyChoice; schedule: ScheduleChoice }> = [
    { codec: "pass_h", schedule: defaultContractedSchedule },
    { codec: "pass_d", schedule: defaultContractedSchedule },
  ];
  if (defaultContractedSchedule !== "m1-gray-stride-z2-20") {
    candidateSpecs.push({ codec: "pass_h", schedule: "levelized-nand" });
  }

  const comparedCandidates: EvaluatedOperatingCandidate[] = candidateSpecs.map((spec) => {
    const profileId = `${chosenBackend}:${spec.codec}:${spec.schedule}`;
    const density = computeDensityAccounting(
      spec.codec,
      chosenBackend,
      requestedGuestRamBytes,
      committedFrac
    );
    const hasLive = Object.prototype.hasOwnProperty.call(measuredMap, profileId);
    const estWork = hasLive
      ? measuredMap[profileId]!
      : defaultReceiptThroughput(chosenBackend, spec.codec, spec.schedule);
    const fitsMemoryBudget =
      density.minSafetyMargin >= 8.0 &&
      density.estimatedWorkingSetBufferBytes <= safeBudgetBytes;

    // Objective-aware composite score:
    // - Memory/capacity, reversible, composed, and boot/multi-engine pools weight resident buffer efficiency + 1-particle/word packing alongside throughput.
    // - Pure small-footprint compute microkernels weight raw throughput primary, switching to Pass D only if it delivers >= 10% measured speedup within budget.
    const byteEfficiencyFactor = 24 / Math.max(20, density.totalResidentBytesPerWord32);
    const particlePackingBonus = density.particlesPerWord32 === 1 ? 1.08 : 1.0;
    const score =
      objectiveCategory === "memory-capacity" || objectiveCategory === "reversible-zero-erasure"
        ? estWork * Math.pow(byteEfficiencyFactor, 2) * (density.activeProfileBitsPerParticle / 16)
        : objectiveCategory === "independent-population"
          ? estWork * byteEfficiencyFactor * particlePackingBonus
          : estWork * (requestedGuestRamBytes >= 16 * MIB ? particlePackingBonus : 1.02);

    return {
      profileId,
      backend: chosenBackend,
      codecFamily: spec.codec,
      scheduleMode: spec.schedule,
      bitsPerParticle: density.activeProfileBitsPerParticle,
      usablePayloadBitsPerWord: 32,
      particlesPerWord32: density.particlesPerWord32,
      minSafetyMargin: density.minSafetyMargin,
      estimatedUsefulWorkPerSec: estWork,
      telemetrySource: hasLive ? "measured-session" : "measured-receipt-calibrated",
      estimatedDispatchMs: isGpuBackend ? 4.0 : 8.5,
      totalBufferCostBytes: density.estimatedWorkingSetBufferBytes,
      fitsMemoryBudget,
      compositeScore: Number(score.toFixed(2)),
    };
  });

  const fitting = comparedCandidates.filter((c) => c.fitsMemoryBudget);
  const viable = fitting.length > 0 ? fitting : [comparedCandidates[0]];

  let bestCandidate = viable[0];
  for (const cand of viable) {
    if (cand.compositeScore > bestCandidate.compositeScore) {
      bestCandidate = cand;
    }
  }

  const chosenCodecFamily: CodecFamilyChoice = opts.explicitCodecFamily ?? bestCandidate.codecFamily;
  const chosenScheduleMode: ScheduleChoice =
    opts.explicitScheduleMode ?? bestCandidate.scheduleMode;
  const densityAccounting = computeDensityAccounting(
    chosenCodecFamily,
    chosenBackend,
    requestedGuestRamBytes,
    committedFrac
  );

  // 3. Engine population sizing: Midpoint-019/020 capacity controller separates serial critical-path work
  // from parallel independent population, provisions ~half validated useful ceiling warm by default
  // (with selectable 'lowline'), and NEVER equates WebGPU maxBufferSize with total device memory.
  const serialDependencyBound =
    workloadKind === "cold-boot" ||
    workloadKind === "interactive-shell" ||
    workloadKind === "uart-shell-command" ||
    workloadKind === "rv32-advance" ||
    workloadKind === "rv32-hex";

  const operatingPoint: PerformanceOperatingPoint = opts.operatingPoint ?? "midpoint-elastic";
  const envelope = resolveDeviceResourceEnvelope({
    backend: chosenBackend,
    isGpuBackend,
    isFallbackAdapter: opts.isFallbackAdapter,
    deviceName: opts.deviceName,
    logicalCpuCores: cpuCores,
    gpuComputeUnits: opts.gpuComputeUnits,
    deviceMemoryGb: opts.deviceMemoryGb,
    callerBudgetBytes: opts.safeResidentBudgetBytes ?? null,
    maxBufferSizeBytes: opts.maxBufferSizeBytes ?? null,
    maxStorageBufferBindingBytes: opts.maxStorageBufferBindingBytes ?? null,
    thermalState: opts.thermalState ?? (opts.lowEndDevice ? "serious" : "nominal"),
  });

  // Codec-aware per-worker all-buffer footprint (24 B/word Pass H vs 28/32 B/word Pass D)
  const workerPoolWords = isGpuBackend ? 64 * 1024 : 32 * 1024;
  const workerOverheadBytes = isGpuBackend ? 2 * MIB : Math.round(1.5 * MIB);
  const defaultPerWorkerBytes =
    (51 + workerPoolWords) * densityAccounting.totalResidentBytesPerWord32 + workerOverheadBytes;
  const defaultPrimaryReserveBytes = Math.max(
    24 * MIB,
    Math.round(densityAccounting.estimatedWorkingSetBufferBytes * 1.25)
  );
  const hwDispatchCeiling = isGpuBackend
    ? Math.max(1, opts.maxComputeWorkgroupsPerDimension ?? 65535)
    : 256;

  const controller =
    opts.capacityController ??
    new MidpointCapacityController({
      envelope,
      operatingPoint,
      primaryWorkingSetReserveBytes: defaultPrimaryReserveBytes,
      perWorkerEstimatedBytes: opts.perWorkerEstimatedBytes ?? defaultPerWorkerBytes,
      sharedTablesBytes: densityAccounting.sharedTableBytes,
      targetInteractiveChunkMs: opts.interactiveBudgetMs ?? 16,
      maxHardEnginesGuard: Math.min(256, hwDispatchCeiling),
    });

  if (opts.capacityController && opts.operatingPoint !== undefined && opts.capacityController.getOperatingPoint() !== opts.operatingPoint) {
    opts.capacityController.setOperatingPoint(opts.operatingPoint);
  }

  if (opts.measuredScalingSamples && opts.measuredScalingSamples.length > 0 && !opts.capacityController) {
    for (const s of opts.measuredScalingSamples) {
      if (s.verified !== false && s.aggregateUsefulWorkPerSec > 0) {
        const durMs = Math.max(0.5, s.dispatchLatencyMs ?? 10);
        controller.recordUsefulWorkObservation({
          engineCount: s.engineCount,
          usefulWorkUnits: Math.max(1, Math.round((s.aggregateUsefulWorkPerSec * durMs) / 1000)),
          elapsedMs: durMs,
          allocatedBytes: s.residentMemoryBytes ?? 0,
          verified: true,
        });
      }
    }
  }

  const capSnap = controller.snapshot();
  const effectiveSafeBudgetBytes = capSnap.allocation.effectiveUsableBudgetBytes;
  const safeCeilingEngines = Math.min(hwDispatchCeiling, capSnap.safeUsefulCeilingEngines);

  let economicKneeEngines: number;
  let throughputOptimumEngines: number;
  if (opts.measuredScalingSamples && opts.measuredScalingSamples.length > 0) {
    const dec = selectThroughputOptimumFromSamples(opts.measuredScalingSamples, {
      isGpuBackend,
      maxMemoryEngines: safeCeilingEngines,
    });
    economicKneeEngines = dec.economicKneeEngines;
    throughputOptimumEngines = dec.throughputOptimumEngines;
  } else {
    economicKneeEngines = Math.max(1, Math.min(safeCeilingEngines, Math.floor(safeCeilingEngines / 4) || 1));
    throughputOptimumEngines = Math.min(
      hwDispatchCeiling,
      Math.max(capSnap.observedPeakSustainedEngines, safeCeilingEngines)
    );
  }

  const dispatchPlan = controller.planElasticDispatch(serialDependencyBound ? 0 : queuedJobs);
  const recommendedActiveEngines = serialDependencyBound
    ? 1
    : Math.max(1, dispatchPlan.boundedBatchConcurrency);

  const warmPoolTargetWorkers = capSnap.warmTargetWorkers;

  const maxGuestRamBytes = Math.min(
    GIB,
    Math.max(
      64 * MIB,
      envelope.maxBufferSizeBytes !== null
        ? Math.min(envelope.maxBufferSizeBytes, Math.floor(effectiveSafeBudgetBytes * 2))
        : Math.floor(Math.max(safeBudgetBytes, effectiveSafeBudgetBytes) * 2)
    )
  );

  const reason =
    `Policy=peak-sustained-useful-throughput (${capSnap.policy}) workload=${workloadKind} (${objectiveCategory}): ` +
    `chose ${chosenBackend}:${chosenCodecFamily}:${chosenScheduleMode} ` +
    `(${densityAccounting.activeProfileBitsPerParticle.toFixed(3)} b/p profile, ` +
    `${densityAccounting.particlesPerWord32} particle/word32, margin=${densityAccounting.minSafetyMargin}x, ` +
    `estBuffer=${Math.round(densityAccounting.estimatedWorkingSetBufferBytes / 1024)} KiB); ` +
    `serialBound=${serialDependencyBound}, activeEngines=${recommendedActiveEngines}, ` +
    `warmTarget=${capSnap.warmTargetEngines}/${safeCeilingEngines} ` +
    `(optimum=${throughputOptimumEngines} vs knee=${economicKneeEngines}, basis=${capSnap.ceilingBasis}, idleLoops=0); ${capSnap.why}`;

  return {
    policy: "peak-sustained-useful-throughput",
    operatingPoint,
    workloadKind,
    objectiveCategory,
    chosenBackend,
    isGpuBackend,
    chosenCodecFamily,
    chosenScheduleMode,
    explicitCodecOverride: opts.explicitCodecFamily !== undefined,
    explicitScheduleOverride: opts.explicitScheduleMode !== undefined,
    densityAccounting,
    eligibleForEndpointJump: workloadKind === "m1-composed-gray-stride",
    serialDependencyBound,
    engineSizing: {
      primaryEngines: 1,
      economicKneeEngines,
      throughputOptimumEngines,
      recommendedActiveEngines,
      warmPoolTargetWorkers,
      maxAllowedEngines: safeCeilingEngines,
      idleBackgroundLoops: 0,
      fakeSeedWorkExecuted: false,
    },
    memoryPolicy: {
      defaultGuestRamBytes: requestedGuestRamBytes,
      maxGuestRamBytes,
      safeResidentBudgetBytes: effectiveSafeBudgetBytes,
    },
    midpointCapacity: {
      requestedEngines: capSnap.requestedEngines,
      readyEngines: capSnap.readyEngines,
      activeEngines: capSnap.activeEngines,
      warmTargetEngines: capSnap.warmTargetEngines,
      warmTargetWorkers: capSnap.warmTargetWorkers,
      safeUsefulCeilingEngines: safeCeilingEngines,
      observedPeakSustainedEngines: capSnap.observedPeakSustainedEngines,
      ceilingBasis: capSnap.ceilingBasis,
      isBootstrapEstimate: capSnap.isBootstrapEstimate,
      perBufferLimitBytes: envelope.maxBufferSizeBytes,
      totalDeviceMemoryBytes: envelope.totalDeviceMemoryBytes,
      why: capSnap.why,
    },
    comparedCandidates,
    reason,
  };
}

// ============================================================================
// Live Passive Telemetry Tracker (Refines on Real Work — Zero Synthetic Stress)
// ============================================================================

export interface RecordedWorkloadObservation {
  readonly profileId: string;
  readonly workloadKind: WorkloadKind;
  readonly engineCount: number;
  readonly usefulWorkUnits: number;
  readonly elapsedMs: number;
  readonly workPerSec: number;
  readonly residentBytes: number;
  readonly timestampMs: number;
}

export class AdaptiveTelemetryTracker {
  private readonly throughputEma = new Map<string, number>();
  private readonly scalingByEngines = new Map<number, ThroughputScalingSample>();
  private readonly history: RecordedWorkloadObservation[] = [];
  private readonly maxHistory: number;

  constructor(maxHistory = 64) {
    this.maxHistory = maxHistory;
  }

  recordRealWork(obs: {
    backend: string;
    codecFamily: CodecFamilyChoice;
    scheduleMode: string;
    workloadKind: WorkloadKind;
    engineCount: number;
    usefulWorkUnits: number;
    elapsedMs: number;
    residentBytes?: number;
    headroomPct?: number;
  }): RecordedWorkloadObservation | null {
    if (obs.usefulWorkUnits <= 0 || !Number.isFinite(obs.elapsedMs) || obs.elapsedMs <= 0) {
      return null;
    }
    const workPerSec = (obs.usefulWorkUnits / Math.max(0.05, obs.elapsedMs)) * 1000;
    const profileId = `${obs.backend}:${obs.codecFamily}:${obs.scheduleMode}`;
    const prev = this.throughputEma.get(profileId);
    const nextEma = prev === undefined ? workPerSec : prev * 0.35 + workPerSec * 0.65;
    this.throughputEma.set(profileId, Math.round(nextEma));

    if (obs.workloadKind === "independent-batch" && obs.engineCount >= 1) {
      const prevSample = this.scalingByEngines.get(obs.engineCount);
      const agg =
        prevSample === undefined
          ? workPerSec
          : prevSample.aggregateUsefulWorkPerSec * 0.35 + workPerSec * 0.65;
      this.scalingByEngines.set(obs.engineCount, {
        engineCount: obs.engineCount,
        aggregateUsefulWorkPerSec: Math.round(agg),
        perEngineWorkPerSec: Math.round(agg / obs.engineCount),
        dispatchLatencyMs: Number(obs.elapsedMs.toFixed(3)),
        headroomPct: obs.headroomPct ?? 85,
        residentMemoryBytes: obs.residentBytes ?? 0,
        verified: true,
      });
    }

    const rec: RecordedWorkloadObservation = {
      profileId,
      workloadKind: obs.workloadKind,
      engineCount: obs.engineCount,
      usefulWorkUnits: obs.usefulWorkUnits,
      elapsedMs: Number(obs.elapsedMs.toFixed(3)),
      workPerSec: Math.round(workPerSec),
      residentBytes: obs.residentBytes ?? 0,
      timestampMs: Date.now(),
    };
    this.history.push(rec);
    if (this.history.length > this.maxHistory) {
      this.history.shift();
    }
    return rec;
  }

  getMeasuredThroughputMap(): Record<string, number> {
    const out: Record<string, number> = {};
    for (const [k, v] of this.throughputEma.entries()) {
      out[k] = v;
    }
    return out;
  }

  getMeasuredScalingSamples(): ThroughputScalingSample[] {
    return Array.from(this.scalingByEngines.values()).sort(
      (a, b) => a.engineCount - b.engineCount
    );
  }

  getRecentObservations(limit = 16): RecordedWorkloadObservation[] {
    return this.history.slice(-limit);
  }
}

// ============================================================================
// Real Priority & Backpressure Async Job Queue (`RuntimeJobQueue`)
// ============================================================================

export type JobPriority = "interactive" | "high" | "normal" | "batch";

export type QueuedJobState = "queued" | "running" | "completed" | "cancelled" | "failed";

export interface RuntimeQueueJobSpec<TPayload = unknown> {
  id?: string;
  workloadKind: WorkloadKind;
  priority?: JobPriority;
  /** True when the job mutates authoritative primary Linux state and must run in-order on engine 0. */
  serialPrimaryState?: boolean;
  estimatedWorkUnits?: number;
  payload: TPayload;
  signal?: AbortSignal;
}

export interface RuntimeQueueExecutionOutcome<TResult = unknown> {
  result: TResult;
  usefulWorkUnits: number;
  cycles?: number;
  engineIndex: number;
  residentBytes?: number;
  selectedProfileId?: string;
}

export interface RuntimeQueueJobRecord<TResult = unknown> {
  readonly jobId: string;
  readonly workloadKind: WorkloadKind;
  readonly priority: JobPriority;
  readonly serialPrimaryState: boolean;
  state: QueuedJobState;
  engineIndex: number | null;
  selectedProfileId: string | null;
  enqueuedAtMs: number;
  startedAtMs: number | null;
  completedAtMs: number | null;
  queueWaitMs: number;
  execMs: number;
  usefulWorkUnits: number;
  cycles: number;
  result?: TResult;
  error?: string;
}

export interface RuntimeJobQueueStats {
  readonly policy: "peak-sustained-useful-throughput";
  readonly queuedCount: number;
  readonly maxQueueDepth: number;
  readonly runningCount: number;
  readonly completedCount: number;
  readonly cancelledCount: number;
  readonly failedCount: number;
  readonly backpressureEvents: number;
  readonly warmPoolEngines: number;
  readonly peakConcurrentEngines: number;
  readonly throughputOptimumEngines: number;
  readonly economicKneeEngines: number;
  readonly coldInitializationsAvoided: number;
  readonly sustainedUsefulWorkPerSec: number;
  readonly avgQueueWaitMs: number;
  readonly avgExecMs: number;
  readonly idleBackgroundLoops: 0;
  readonly fakeSeedWorkItems: 0;
}

export class JobQueueBackpressureError extends Error {
  readonly code = "JOB_QUEUE_BACKPRESSURE";
  readonly queuedCount: number;
  readonly maxQueueDepth: number;

  constructor(queuedCount: number, maxQueueDepth: number) {
    super(
      `RuntimeJobQueue backpressure limit reached (${queuedCount}/${maxQueueDepth} queued jobs)`
    );
    this.name = "JobQueueBackpressureError";
    this.queuedCount = queuedCount;
    this.maxQueueDepth = maxQueueDepth;
  }
}

export class JobCancelledError extends Error {
  readonly cancelled = true;
  constructor(jobId: string) {
    super(`Job '${jobId}' was cancelled`);
    this.name = "JobCancelledError";
  }
}

const PRIORITY_RANK: Readonly<Record<JobPriority, number>> = {
  interactive: 0,
  high: 1,
  normal: 2,
  batch: 3,
};

interface InternalQueueEntry<TPayload, TResult> {
  seq: number;
  spec: RuntimeQueueJobSpec<TPayload>;
  record: RuntimeQueueJobRecord<TResult>;
  abortController: AbortController;
  resolve: (rec: RuntimeQueueJobRecord<TResult>) => void;
  reject: (err: Error) => void;
}

export interface RuntimeJobQueueOptions<TPayload, TResult> {
  maxQueueDepth?: number;
  backpressureMode?: "reject" | "await";
  interactiveSliceBudgetMs?: number;
  throughputOptimumEngines?: number;
  economicKneeEngines?: number;
  capacityController?: MidpointCapacityController;
  getWarmPoolSize?: () => number;
  ensureWarmPool?: (targetWorkers: number) => Promise<number> | number;
  reclaimIdleWorkers?: (count: number, reason: string) => Promise<number> | number;
  executeJob: (
    job: RuntimeQueueJobSpec<TPayload>,
    ctx: { jobId: string; slotIndex: number; signal: AbortSignal }
  ) => Promise<RuntimeQueueExecutionOutcome<TResult>> | RuntimeQueueExecutionOutcome<TResult>;
}

/**
 * Real asynchronous job queue with priority ordering (`interactive` shell ahead of
 * background batches), bounded backpressure, cooperative slice yielding, cancellation,
 * and reusable warm engine slots (`idleBackgroundLoops = 0`, `fakeSeedWorkItems = 0`).
 */
export class RuntimeJobQueue<TPayload = unknown, TResult = unknown> {
  private readonly maxQueueDepth: number;
  private readonly backpressureMode: "reject" | "await";
  private readonly interactiveSliceBudgetMs: number;
  private throughputOptimumEngines: number;
  private economicKneeEngines: number;
  private readonly capacityController?: MidpointCapacityController;
  private readonly getWarmPoolSizeFn?: () => number;
  private readonly ensureWarmPoolFn?: (targetWorkers: number) => Promise<number> | number;
  private readonly reclaimIdleWorkersFn?: (count: number, reason: string) => Promise<number> | number;
  private readonly executeJobFn: RuntimeJobQueueOptions<TPayload, TResult>["executeJob"];

  private readonly pending: Array<InternalQueueEntry<TPayload, TResult>> = [];
  private readonly running = new Map<string, InternalQueueEntry<TPayload, TResult>>();
  private readonly records = new Map<string, RuntimeQueueJobRecord<TResult>>();
  private readonly recordOrder: string[] = [];
  private readonly capacityWaiters: Array<() => void> = [];

  private nextSeq = 1;
  private pumpActive = false;
  private serialPrimaryBusy = false;
  private activeWorkerSlots = new Set<number>();
  private peakConcurrentEngines = 1;
  private completedCount = 0;
  private cancelledCount = 0;
  private failedCount = 0;
  private backpressureEvents = 0;
  private coldInitializationsAvoided = 0;
  private totalUsefulWork = 0;
  private totalExecMs = 0;
  private totalQueueWaitMs = 0;
  private disposed = false;

  constructor(opts: RuntimeJobQueueOptions<TPayload, TResult>) {
    this.maxQueueDepth = Math.max(1, opts.maxQueueDepth ?? 1024);
    this.backpressureMode = opts.backpressureMode ?? "reject";
    this.interactiveSliceBudgetMs = Math.max(1, opts.interactiveSliceBudgetMs ?? 12);
    this.throughputOptimumEngines = Math.max(1, opts.throughputOptimumEngines ?? 8);
    this.economicKneeEngines = Math.max(1, opts.economicKneeEngines ?? 2);
    this.capacityController = opts.capacityController;
    this.getWarmPoolSizeFn = opts.getWarmPoolSize;
    this.ensureWarmPoolFn = opts.ensureWarmPool;
    this.reclaimIdleWorkersFn = opts.reclaimIdleWorkers;
    this.executeJobFn = opts.executeJob;
  }

  isPrimaryOrInteractiveBusy(): boolean {
    if (this.serialPrimaryBusy) return true;
    for (const p of this.pending) {
      if (p.record.serialPrimaryState || p.record.priority === "interactive") {
        return true;
      }
    }
    return false;
  }

  updateOperatingLimits(limits: {
    throughputOptimumEngines?: number;
    economicKneeEngines?: number;
  }): void {
    if (limits.throughputOptimumEngines !== undefined) {
      this.throughputOptimumEngines = Math.max(1, Math.floor(limits.throughputOptimumEngines));
    }
    if (limits.economicKneeEngines !== undefined) {
      this.economicKneeEngines = Math.max(1, Math.floor(limits.economicKneeEngines));
    }
  }

  async enqueue(spec: RuntimeQueueJobSpec<TPayload>): Promise<{
    jobId: string;
    ticket: Promise<RuntimeQueueJobRecord<TResult>>;
  }> {
    if (this.disposed) {
      throw new Error("RuntimeJobQueue has been disposed");
    }
    if (this.pending.length >= this.maxQueueDepth) {
      this.backpressureEvents++;
      if (this.backpressureMode === "reject") {
        throw new JobQueueBackpressureError(this.pending.length, this.maxQueueDepth);
      }
      await new Promise<void>((resolveWait) => {
        this.capacityWaiters.push(resolveWait);
      });
      if (this.disposed) {
        throw new Error("RuntimeJobQueue disposed while awaiting backpressure");
      }
    }

    const seq = this.nextSeq++;
    const jobId = spec.id ?? `aq-job-${seq}`;
    const priority: JobPriority = spec.priority ?? (spec.serialPrimaryState ? "interactive" : "normal");
    const serialPrimaryState =
      spec.serialPrimaryState ??
      (spec.workloadKind === "uart-shell-command" ||
        spec.workloadKind === "interactive-shell" ||
        spec.workloadKind === "cold-boot");

    const now = performance.now();
    const record: RuntimeQueueJobRecord<TResult> = {
      jobId,
      workloadKind: spec.workloadKind,
      priority,
      serialPrimaryState,
      state: "queued",
      engineIndex: null,
      selectedProfileId: null,
      enqueuedAtMs: now,
      startedAtMs: null,
      completedAtMs: null,
      queueWaitMs: 0,
      execMs: 0,
      usefulWorkUnits: 0,
      cycles: 0,
    };
    this.storeRecord(record);

    const abortController = new AbortController();
    if (spec.signal) {
      if (spec.signal.aborted) {
        abortController.abort();
      } else {
        spec.signal.addEventListener("abort", () => abortController.abort(), { once: true });
      }
    }

    let resolveTicket!: (rec: RuntimeQueueJobRecord<TResult>) => void;
    let rejectTicket!: (err: Error) => void;
    const ticket = new Promise<RuntimeQueueJobRecord<TResult>>((res, rej) => {
      resolveTicket = res;
      rejectTicket = rej;
    });

    if (abortController.signal.aborted) {
      record.state = "cancelled";
      record.completedAtMs = now;
      this.cancelledCount++;
      rejectTicket(new JobCancelledError(jobId));
      return { jobId, ticket };
    }

    const entry: InternalQueueEntry<TPayload, TResult> = {
      seq,
      spec: { ...spec, id: jobId, priority, serialPrimaryState },
      record,
      abortController,
      resolve: resolveTicket,
      reject: rejectTicket,
    };

    this.insertByPriority(entry);
    void this.pump();
    return { jobId, ticket };
  }

  async enqueueAndWait(
    spec: RuntimeQueueJobSpec<TPayload>
  ): Promise<RuntimeQueueJobRecord<TResult>> {
    const { ticket } = await this.enqueue(spec);
    return await ticket;
  }

  async submitBatch(
    specs: readonly RuntimeQueueJobSpec<TPayload>[]
  ): Promise<{
    records: RuntimeQueueJobRecord<TResult>[];
    elapsedMs: number;
    aggregateUsefulWorkPerSec: number;
    peakConcurrentEngines: number;
    throughputOptimumEngines: number;
    economicKneeEngines: number;
  }> {
    if (specs.length === 0) {
      return {
        records: [],
        elapsedMs: 0,
        aggregateUsefulWorkPerSec: 0,
        peakConcurrentEngines: this.peakConcurrentEngines,
        throughputOptimumEngines: this.throughputOptimumEngines,
        economicKneeEngines: this.economicKneeEngines,
      };
    }

    // Elastically expand reusable worker engines from midpoint up to validated safe useful ceiling + budget
    const parallelDemand = specs.filter((s) => !s.serialPrimaryState).length;
    if (parallelDemand > 0 && this.ensureWarmPoolFn) {
      const targetWorkers = this.capacityController
        ? Math.min(
            this.throughputOptimumEngines,
            this.capacityController.planElasticDispatch(parallelDemand).boundedBatchConcurrency
          )
        : Math.min(parallelDemand, this.throughputOptimumEngines);
      const prevWarm = this.getWarmPoolSizeFn ? this.getWarmPoolSizeFn() : 0;
      await this.ensureWarmPoolFn(targetWorkers);
      if (prevWarm > 0) {
        this.coldInitializationsAvoided += Math.min(prevWarm, targetWorkers);
      }
    }

    const t0 = performance.now();
    const enqueued = await Promise.all(specs.map((s) => this.enqueue(s)));
    const records = await Promise.all(enqueued.map((e) => e.ticket));
    const elapsedMs = Math.max(0.05, performance.now() - t0);
    const totalWork = records.reduce((acc, r) => acc + r.usefulWorkUnits, 0);

    // Reclaim temporary elastic surge workers above midpoint warm target when queue returns to idle
    if (
      this.pending.length === 0 &&
      this.activeWorkerSlots.size === 0 &&
      this.capacityController &&
      this.reclaimIdleWorkersFn &&
      this.getWarmPoolSizeFn
    ) {
      const idleNow = this.getWarmPoolSizeFn();
      this.capacityController.setLiveCounts({ activeWorkers: 0, readyWorkers: idleNow });
      const rec = this.capacityController.computeIdleReclaimCount(idleNow);
      if (rec.reclaimCount > 0) {
        await this.reclaimIdleWorkersFn(rec.reclaimCount, rec.reason);
      }
    }

    return {
      records,
      elapsedMs: Number(elapsedMs.toFixed(3)),
      aggregateUsefulWorkPerSec: Math.round((totalWork / elapsedMs) * 1000),
      peakConcurrentEngines: this.peakConcurrentEngines,
      throughputOptimumEngines: this.throughputOptimumEngines,
      economicKneeEngines: this.economicKneeEngines,
    };
  }

  getJob(jobId: string): RuntimeQueueJobRecord<TResult> | null {
    const rec = this.records.get(jobId);
    return rec ? { ...rec } : null;
  }

  listJobs(limit = 32): RuntimeQueueJobRecord<TResult>[] {
    return this.recordOrder
      .slice(-limit)
      .map((id) => this.records.get(id)!)
      .filter(Boolean)
      .map((r) => ({ ...r }));
  }

  cancelJob(jobId: string): boolean {
    const pIdx = this.pending.findIndex((e) => e.record.jobId === jobId);
    if (pIdx >= 0) {
      const [entry] = this.pending.splice(pIdx, 1);
      entry.abortController.abort();
      entry.record.state = "cancelled";
      entry.record.completedAtMs = performance.now();
      this.cancelledCount++;
      this.notifyCapacityWaiter();
      entry.reject(new JobCancelledError(jobId));
      return true;
    }
    const runningEntry = this.running.get(jobId);
    if (runningEntry) {
      runningEntry.abortController.abort();
      return true;
    }
    return false;
  }

  cancelAll(): number {
    let count = 0;
    while (this.pending.length > 0) {
      const entry = this.pending.shift()!;
      entry.abortController.abort();
      entry.record.state = "cancelled";
      entry.record.completedAtMs = performance.now();
      this.cancelledCount++;
      entry.reject(new JobCancelledError(entry.record.jobId));
      count++;
    }
    for (const entry of this.running.values()) {
      entry.abortController.abort();
      count++;
    }
    while (this.capacityWaiters.length > 0) {
      this.capacityWaiters.shift()!();
    }
    return count;
  }

  stats(): RuntimeJobQueueStats {
    const warmPoolEngines = this.getWarmPoolSizeFn ? this.getWarmPoolSizeFn() : 0;
    const completed = Math.max(1, this.completedCount);
    const sustainedUsefulWorkPerSec =
      this.totalExecMs > 0.05
        ? Math.round((this.totalUsefulWork / this.totalExecMs) * 1000)
        : 0;
    return {
      policy: "peak-sustained-useful-throughput",
      queuedCount: this.pending.length,
      maxQueueDepth: this.maxQueueDepth,
      runningCount: this.running.size,
      completedCount: this.completedCount,
      cancelledCount: this.cancelledCount,
      failedCount: this.failedCount,
      backpressureEvents: this.backpressureEvents,
      warmPoolEngines,
      peakConcurrentEngines: this.peakConcurrentEngines,
      throughputOptimumEngines: this.throughputOptimumEngines,
      economicKneeEngines: this.economicKneeEngines,
      coldInitializationsAvoided: this.coldInitializationsAvoided,
      sustainedUsefulWorkPerSec,
      avgQueueWaitMs:
        this.completedCount > 0 ? Number((this.totalQueueWaitMs / completed).toFixed(3)) : 0,
      avgExecMs:
        this.completedCount > 0 ? Number((this.totalExecMs / completed).toFixed(3)) : 0,
      idleBackgroundLoops: 0,
      fakeSeedWorkItems: 0,
    };
  }

  dispose(): void {
    this.disposed = true;
    this.cancelAll();
  }

  private storeRecord(rec: RuntimeQueueJobRecord<TResult>): void {
    this.records.set(rec.jobId, rec);
    this.recordOrder.push(rec.jobId);
    if (this.recordOrder.length > 256) {
      const oldest = this.recordOrder.shift()!;
      if (!this.running.has(oldest)) {
        this.records.delete(oldest);
      }
    }
  }

  private insertByPriority(entry: InternalQueueEntry<TPayload, TResult>): void {
    const rank = PRIORITY_RANK[entry.record.priority];
    let idx = this.pending.length;
    for (let i = 0; i < this.pending.length; i++) {
      const other = this.pending[i];
      const otherRank = PRIORITY_RANK[other.record.priority];
      if (rank < otherRank || (rank === otherRank && entry.seq < other.seq)) {
        idx = i;
        break;
      }
    }
    this.pending.splice(idx, 0, entry);
  }

  private allocateWorkerSlot(): number | null {
    const parallelDemand =
      this.activeWorkerSlots.size + this.pending.filter((e) => !e.record.serialPrimaryState).length;
    const slotLimit = this.capacityController
      ? Math.min(
          this.throughputOptimumEngines,
          this.capacityController.planElasticDispatch(Math.max(1, parallelDemand)).boundedBatchConcurrency
        )
      : this.throughputOptimumEngines;
    for (let s = 1; s <= slotLimit; s++) {
      if (!this.activeWorkerSlots.has(s)) {
        this.activeWorkerSlots.add(s);
        this.capacityController?.setLiveCounts({ activeWorkers: this.activeWorkerSlots.size });
        return s;
      }
    }
    return null;
  }

  private notifyCapacityWaiter(): void {
    if (this.pending.length < this.maxQueueDepth && this.capacityWaiters.length > 0) {
      const w = this.capacityWaiters.shift()!;
      w();
    }
  }

  private async pump(): Promise<void> {
    if (this.pumpActive || this.disposed) return;
    this.pumpActive = true;
    let sliceStart = performance.now();

    try {
      while (!this.disposed && this.pending.length > 0) {
        // Cooperative responsiveness yield when slice budget is exceeded
        if (performance.now() - sliceStart >= this.interactiveSliceBudgetMs) {
          await new Promise<void>((r) => setTimeout(r, 0));
          sliceStart = performance.now();
        }

        let chosenIdx = -1;
        let slotIndex = 0;

        for (let i = 0; i < this.pending.length; i++) {
          const cand = this.pending[i];
          if (cand.record.serialPrimaryState) {
            if (!this.serialPrimaryBusy) {
              chosenIdx = i;
              slotIndex = 0;
              this.serialPrimaryBusy = true;
              break;
            }
          } else {
            const slot = this.allocateWorkerSlot();
            if (slot !== null) {
              chosenIdx = i;
              slotIndex = slot;
              break;
            }
          }
        }

        if (chosenIdx < 0) {
          // All eligible engine slots are currently saturated; pump resumes as slots complete.
          break;
        }

        const [entry] = this.pending.splice(chosenIdx, 1);
        this.notifyCapacityWaiter();
        this.launchEntry(entry, slotIndex);
      }
    } finally {
      this.pumpActive = false;
    }
  }

  private launchEntry(entry: InternalQueueEntry<TPayload, TResult>, slotIndex: number): void {
    const startMs = performance.now();
    entry.record.state = "running";
    entry.record.startedAtMs = startMs;
    entry.record.queueWaitMs = Number(Math.max(0, startMs - entry.record.enqueuedAtMs).toFixed(3));
    entry.record.engineIndex = slotIndex;
    this.running.set(entry.record.jobId, entry);

    const concurrentNow = (this.serialPrimaryBusy ? 1 : 0) + this.activeWorkerSlots.size;
    if (concurrentNow > this.peakConcurrentEngines) {
      this.peakConcurrentEngines = concurrentNow;
    }

    const warmCount = this.getWarmPoolSizeFn ? this.getWarmPoolSizeFn() : 0;
    if (slotIndex > 0 && slotIndex <= warmCount) {
      this.coldInitializationsAvoided++;
    }

    Promise.resolve()
      .then(() =>
        this.executeJobFn(entry.spec, {
          jobId: entry.record.jobId,
          slotIndex,
          signal: entry.abortController.signal,
        })
      )
      .then(
        (outcome) => {
          const endMs = performance.now();
          if (entry.abortController.signal.aborted) {
            entry.record.state = "cancelled";
            entry.record.completedAtMs = endMs;
            entry.record.execMs = Number(Math.max(0, endMs - startMs).toFixed(3));
            this.cancelledCount++;
            entry.reject(new JobCancelledError(entry.record.jobId));
            return;
          }
          const execMs = Math.max(0.01, endMs - startMs);
          entry.record.state = "completed";
          entry.record.completedAtMs = endMs;
          entry.record.execMs = Number(execMs.toFixed(3));
          entry.record.usefulWorkUnits = outcome.usefulWorkUnits;
          entry.record.cycles = outcome.cycles ?? outcome.usefulWorkUnits;
          entry.record.engineIndex = outcome.engineIndex;
          entry.record.selectedProfileId = outcome.selectedProfileId ?? null;
          entry.record.result = outcome.result;

          this.completedCount++;
          this.totalUsefulWork += outcome.usefulWorkUnits;
          this.totalExecMs += execMs;
          this.totalQueueWaitMs += entry.record.queueWaitMs;
          entry.resolve({ ...entry.record });
        },
        (err: unknown) => {
          const endMs = performance.now();
          entry.record.completedAtMs = endMs;
          entry.record.execMs = Number(Math.max(0, endMs - startMs).toFixed(3));
          const isCancel =
            entry.abortController.signal.aborted ||
            err instanceof JobCancelledError ||
            (typeof err === "object" &&
              err !== null &&
              ((err as { cancelled?: boolean }).cancelled === true ||
                (err as { name?: string }).name === "AbortError"));
          if (isCancel) {
            entry.record.state = "cancelled";
            this.cancelledCount++;
            entry.reject(
              err instanceof Error ? err : new JobCancelledError(entry.record.jobId)
            );
          } else {
            entry.record.state = "failed";
            entry.record.error = err instanceof Error ? err.message : String(err);
            this.failedCount++;
            entry.reject(err instanceof Error ? err : new Error(String(err)));
          }
        }
      )
      .finally(() => {
        this.running.delete(entry.record.jobId);
        if (entry.record.serialPrimaryState) {
          this.serialPrimaryBusy = false;
          this.capacityController?.setLiveCounts({ primaryActive: false });
        } else {
          this.activeWorkerSlots.delete(slotIndex);
          this.capacityController?.setLiveCounts({ activeWorkers: this.activeWorkerSlots.size });
        }
        if (!this.disposed && this.pending.length > 0) {
          void this.pump();
        }
      });
  }
}
