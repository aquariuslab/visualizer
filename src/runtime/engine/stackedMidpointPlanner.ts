/**
 * Aquarius Wave 022 — Midpoint-to-Plateau Elastic Capacity Planner (ABI v2)
 * (`stacked-capacity-021/src/stackedMidpointPlanner.ts`)
 *
 * Updated to exact ABI v2 buffer footprints:
 *   - 32 B/element input payload (`8 * N` uint32 words; largest single buffer!)
 *   - 20 B/element output (`5 * N` uint32 words)
 *   - 4 B/element `fib_ab` ONLY in `literal-reversible-network` mode (0 B/elem in fused default)
 *   - 24 B/element 5D geometry ONLY when `retainGeometry: true`
 *   - 144 B `StackedRuntimeDesc` + 32 B `StackedAuditCounters`
 */

export interface DeviceGpuMemoryEnvelope {
  readonly deviceName: string;
  readonly backend: "metal" | "webgpu" | "cuda" | "cpu-ref";
  /** Largest single GPU buffer allowed (`MTLDevice.maxBufferLength` or `device.limits.maxBufferSize`). */
  readonly maxSingleBufferBytes: number;
  /** Largest single storage binding (`device.limits.maxStorageBufferBindingSize` or `maxSingleBufferBytes`). */
  readonly maxStorageBindingBytes: number;
  /** Total GPU working-set budget (`recommendedMaxWorkingSetSize` or VRAM). */
  readonly totalWorkingSetBytes: number;
  /** Safety headroom fraction reserved for OS/compositor/other apps (default 0.65 usable). */
  readonly usableWorkingSetFraction?: number;
  /** Optional validated hardware plateau anchor (useful elements/batch) from prior receipt. */
  readonly validatedAnchorPlateauElements?: number | null;
}

export interface StackedMemoryFootprintOptions {
  readonly retainGeometry: boolean;
  readonly materializeSwirl1M: boolean;
  readonly includeNativeCounterparts: boolean;
  readonly literalMode?: boolean;
  readonly includeRv32Stage0PoolBytes?: number;
}

export interface StackedBufferBudget {
  readonly nElements: number;
  readonly aquariusBytesPerElement: number;
  readonly nativeBytesPerElement: number;
  readonly fixedOverheadBytes: number;
  readonly largestSingleBufferBytes: number;
  readonly aquariusTotalBytes: number;
  readonly nativeTotalBytes: number;
  readonly combinedResidentBytes: number;
  readonly fitsSingleBufferLimit: boolean;
  readonly fitsWorkingSetBudget: boolean;
  readonly fitsAllLimits: boolean;
}

export type OperatingRegime =
  | "midpoint-provisioned"
  | "elastic-expanding"
  | "throughput-plateau"
  | "thermal-or-memory-backpressure"
  | "idle-reclaimed";

export interface MidpointCapacityPlan {
  readonly deviceName: string;
  readonly backend: DeviceGpuMemoryEnvelope["backend"];
  readonly anchorSource: "validated-device-anchor" | "conservative-unanchored-bootstrap";
  readonly hardFeasibleMaxElements: number;
  readonly plateauTargetElements: number;
  readonly midpointInitialElements: number;
  readonly sweepLadderElements: readonly number[];
  readonly midpointBudget: StackedBufferBudget;
  readonly plateauBudget: StackedBufferBudget;
  readonly idleBackgroundLoops: 0;
  readonly fakeSeedWorkItems: 0;
}

export interface ThroughputSample {
  readonly nElements: number;
  readonly warmKernelMs: number;
  readonly coldTotalChargedMs: number;
  readonly residentBytes: number;
  readonly verified: boolean;
}

export interface PlateauDecision {
  readonly regime: OperatingRegime;
  readonly recommendedElements: number;
  readonly peakUsefulElementsPerSec: number;
  readonly plateauReached: boolean;
  readonly reason: string;
}

const BYTES_INPUT_PER_ELEMENT = 32; // ABI v2: N prefix + 7N state words
const BYTES_OUTPUT_PER_ELEMENT = 20; // ABI v2: StackedElementOutput (5 x u32)
const BYTES_FIB_PER_ELEMENT = 4; // Literal mode Stage 1->2 fib_ab boundary
const BYTES_PBU_PER_ELEMENT = 4; // u32 disc circulation phase base
const BYTES_RETAINED_GEOM_PER_ELEMENT = 24; // 6 x f32 (x,y,z,step,xr,yr)
const BYTES_M1_SWIRL_TABLE = (1 << 20) * 4; // 4 MiB optional materialized Z/2^20 table
const BYTES_DESCRIPTOR_AND_AUDIT = 144 + 32 + 96; // 144B desc + 32B audit + 24*4 vring

export function alignDown32(n: number): number {
  if (!Number.isFinite(n) || n < 32) return 0;
  return Math.floor(n / 32) * 32;
}

export function alignUp32(n: number): number {
  if (!Number.isFinite(n) || n <= 0) return 32;
  return Math.ceil(n / 32) * 32;
}

export function computeStackedBufferBudget(
  nElements: number,
  env: DeviceGpuMemoryEnvelope,
  opts: StackedMemoryFootprintOptions
): StackedBufferBudget {
  const n = alignDown32(nElements);
  const literal = Boolean(opts.literalMode);
  const aqPerElem =
    BYTES_INPUT_PER_ELEMENT +
    BYTES_OUTPUT_PER_ELEMENT +
    BYTES_PBU_PER_ELEMENT +
    (literal ? BYTES_FIB_PER_ELEMENT : 0) +
    (opts.retainGeometry ? BYTES_RETAINED_GEOM_PER_ELEMENT : 0);

  // Native counterparts share 32B/elem input payload, allocate two 20B/elem output buffers
  const natExtraPerElem = opts.includeNativeCounterparts
    ? BYTES_OUTPUT_PER_ELEMENT * 2
    : 0;

  const fixedOverhead =
    BYTES_DESCRIPTOR_AND_AUDIT +
    (opts.materializeSwirl1M && literal ? BYTES_M1_SWIRL_TABLE : 0) +
    (opts.includeRv32Stage0PoolBytes ?? 0);

  const aquariusTotal = fixedOverhead + n * aqPerElem;
  const nativeTotal = opts.includeNativeCounterparts
    ? BYTES_DESCRIPTOR_AND_AUDIT + n * (BYTES_INPUT_PER_ELEMENT + BYTES_OUTPUT_PER_ELEMENT)
    : 0;
  const combinedResident = aquariusTotal + n * natExtraPerElem;

  // Largest single buffer is the 32B/elem input payload buffer (or 4 MiB M1 table for small N)
  const largestSingle = Math.max(
    n * BYTES_INPUT_PER_ELEMENT,
    opts.materializeSwirl1M && literal ? BYTES_M1_SWIRL_TABLE : 0
  );
  const singleLimit = Math.min(env.maxSingleBufferBytes, env.maxStorageBindingBytes);
  const usableFrac = env.usableWorkingSetFraction ?? 0.65;
  const workingSetLimit = Math.floor(env.totalWorkingSetBytes * usableFrac);

  const fitsSingle = largestSingle <= singleLimit;
  const fitsWorking = combinedResident <= workingSetLimit;

  return {
    nElements: n,
    aquariusBytesPerElement: aqPerElem,
    nativeBytesPerElement: BYTES_INPUT_PER_ELEMENT + BYTES_OUTPUT_PER_ELEMENT,
    fixedOverheadBytes: fixedOverhead,
    largestSingleBufferBytes: largestSingle,
    aquariusTotalBytes: aquariusTotal,
    nativeTotalBytes: nativeTotal,
    combinedResidentBytes: combinedResident,
    fitsSingleBufferLimit: fitsSingle,
    fitsWorkingSetBudget: fitsWorking,
    fitsAllLimits: fitsSingle && fitsWorking && n >= 32,
  };
}

export function planMidpointToPlateau(
  env: DeviceGpuMemoryEnvelope,
  opts: StackedMemoryFootprintOptions
): MidpointCapacityPlan {
  const usableFrac = env.usableWorkingSetFraction ?? 0.65;
  const workingSetLimit = Math.floor(env.totalWorkingSetBytes * usableFrac);
  const singleLimit = Math.min(env.maxSingleBufferBytes, env.maxStorageBindingBytes);
  const literal = Boolean(opts.literalMode);

  const fixedOverhead =
    BYTES_DESCRIPTOR_AND_AUDIT +
    (opts.materializeSwirl1M && literal ? BYTES_M1_SWIRL_TABLE : 0) +
    (opts.includeRv32Stage0PoolBytes ?? 0);

  const combinedPerElem =
    BYTES_INPUT_PER_ELEMENT +
    BYTES_OUTPUT_PER_ELEMENT +
    BYTES_PBU_PER_ELEMENT +
    (literal ? BYTES_FIB_PER_ELEMENT : 0) +
    (opts.retainGeometry ? BYTES_RETAINED_GEOM_PER_ELEMENT : 0) +
    (opts.includeNativeCounterparts ? BYTES_OUTPUT_PER_ELEMENT * 2 : 0);

  const maxBySingleBuf = alignDown32(Math.floor(singleLimit / BYTES_INPUT_PER_ELEMENT));
  const maxByWorkingSet = alignDown32(
    Math.floor(Math.max(0, workingSetLimit - fixedOverhead) / Math.max(1, combinedPerElem))
  );
  const hardFeasibleMax = Math.max(32, Math.min(maxBySingleBuf, maxByWorkingSet));

  const hasAnchor =
    typeof env.validatedAnchorPlateauElements === "number" &&
    Number.isFinite(env.validatedAnchorPlateauElements) &&
    env.validatedAnchorPlateauElements >= 64;

  const plateauTarget = hasAnchor
    ? Math.min(hardFeasibleMax, alignDown32(env.validatedAnchorPlateauElements!))
    : Math.max(64, alignDown32(Math.floor(hardFeasibleMax / 8)));

  const midpointInitial = Math.max(32, alignDown32(Math.floor(plateauTarget / 2)));

  const ladderSet = new Set<number>();
  const start = Math.max(32, alignDown32(Math.floor(midpointInitial / 2)));
  for (let cur = start; cur <= plateauTarget; cur = alignDown32(cur * 2)) {
    if (cur >= 32 && cur <= hardFeasibleMax) ladderSet.add(cur);
    if (cur === 0) break;
  }
  ladderSet.add(midpointInitial);
  ladderSet.add(plateauTarget);
  const sweepLadder = Array.from(ladderSet).sort((a, b) => a - b);

  return {
    deviceName: env.deviceName,
    backend: env.backend,
    anchorSource: hasAnchor ? "validated-device-anchor" : "conservative-unanchored-bootstrap",
    hardFeasibleMaxElements: hardFeasibleMax,
    plateauTargetElements: plateauTarget,
    midpointInitialElements: midpointInitial,
    sweepLadderElements: sweepLadder,
    midpointBudget: computeStackedBufferBudget(midpointInitial, env, opts),
    plateauBudget: computeStackedBufferBudget(plateauTarget, env, opts),
    idleBackgroundLoops: 0,
    fakeSeedWorkItems: 0,
  };
}

export function evaluateMidpointToPlateau(
  samples: readonly ThroughputSample[],
  plan: MidpointCapacityPlan,
  opts?: { queuedRealJobs?: number; thermalPressure?: "nominal" | "fair" | "serious" | "critical" }
): PlateauDecision {
  const thermal = opts?.thermalPressure ?? "nominal";
  const queued = opts?.queuedRealJobs ?? 0;

  if (thermal === "critical" || thermal === "serious") {
    return {
      regime: "thermal-or-memory-backpressure",
      recommendedElements: Math.max(32, alignDown32(Math.floor(plan.midpointInitialElements / 2))),
      peakUsefulElementsPerSec: 0,
      plateauReached: false,
      reason: `Backpressure active under ${thermal} thermal state; clamping below midpoint.`,
    };
  }
  if (queued === 0 && samples.length === 0) {
    return {
      regime: "idle-reclaimed",
      recommendedElements: plan.midpointInitialElements,
      peakUsefulElementsPerSec: 0,
      plateauReached: false,
      reason: "No queued real load; zero idle background loops; resting at midpoint reservation.",
    };
  }

  const verified = samples.filter((s) => s.verified && s.warmKernelMs > 0);
  if (verified.length === 0) {
    return {
      regime: "midpoint-provisioned",
      recommendedElements: plan.midpointInitialElements,
      peakUsefulElementsPerSec: 0,
      plateauReached: false,
      reason: "Awaiting first verified GPU sample at midpoint population.",
    };
  }

  const scored = verified.map((s) => ({
    sample: s,
    eps: (s.nElements * 1000) / s.warmKernelMs,
  }));
  scored.sort((a, b) => a.sample.nElements - b.sample.nElements);

  let best = scored[0];
  for (const item of scored) {
    if (item.eps > best.eps) best = item;
  }

  const last = scored[scored.length - 1];
  const prev = scored.length >= 2 ? scored[scored.length - 2] : null;
  const marginalGain = prev && prev.eps > 0 ? (last.eps - prev.eps) / prev.eps : 1;

  if (prev && marginalGain < 0.05) {
    return {
      regime: "throughput-plateau",
      recommendedElements: best.sample.nElements,
      peakUsefulElementsPerSec: Number(best.eps.toFixed(1)),
      plateauReached: true,
      reason: `Throughput plateau reached at ${best.sample.nElements} elements (marginal gain ${(marginalGain * 100).toFixed(1)}% < 5%).`,
    };
  }

  if (queued > 0 && last.sample.nElements < plan.hardFeasibleMaxElements) {
    const nextN = Math.min(plan.hardFeasibleMaxElements, alignDown32(last.sample.nElements * 2));
    return {
      regime: "elastic-expanding",
      recommendedElements: nextN,
      peakUsefulElementsPerSec: Number(best.eps.toFixed(1)),
      plateauReached: false,
      reason: `Throughput still scaling (+${(marginalGain * 100).toFixed(1)}%) with ${queued} real queued jobs; expanding to ${nextN}.`,
    };
  }

  return {
    regime: "midpoint-provisioned",
    recommendedElements: best.sample.nElements,
    peakUsefulElementsPerSec: Number(best.eps.toFixed(1)),
    plateauReached: last.sample.nElements >= plan.hardFeasibleMaxElements,
    reason: `Holding at highest verified throughput point (${best.sample.nElements} elements).`,
  };
}
