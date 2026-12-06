/**
 * Aquarius Midpoint-019/020 — Shared Capacity Controller, Allocation Ledger,
 * Progressive Prewarm Scheduler, All-Buffer Accounting, and Primary Latency Policy
 * (`midpointCapacityController.ts`)
 *
 * Implements `OWNER-MIDPOINT-PERFORMANCE-019.md` in the authoritative common runtime:
 *   - Default operating point `'midpoint-elastic'`: provisions reusable warm capacity at
 *     approximately half of the validated safe useful engine population, then elastically
 *     expands under real queued workload demand up to measured sustained useful peak.
 *   - Selectable `'lowline'` operating point for energy-economy / minimal warm retention
 *     (never the default).
 *   - Distinguishes per-buffer WebGPU limits (`maxBufferSize`, `maxStorageBufferBindingSize`)
 *     from total device/host memory envelope; NEVER treats `maxBufferSize` as total VRAM.
 *   - Starts from scoped device-specific measured receipts where matched (never extrapolating
 *     endpoint-batch receipts into RV32 engine occupancy) and uses explicitly labeled
 *     conservative bootstrap estimates elsewhere, refined continuously from bounded useful-work
 *     samples, allocation failures, and thermal/latency feedback.
 *   - Reserves primary machine working set + safety/thermal/latency headroom, tracks actual
 *     all-buffer allocation reservations across live + warm + in-flight engines, supports
 *     progressive asynchronous prewarm off the critical boot path (abort-safe & `.unref()`-clean),
 *     idle reclamation under pressure, and zero fake/idle computation
 *     (`idleBackgroundLoops = 0`, `fakeSeedWorkInstructions = 0`).
 *   - Separates single-machine serial dependency latency (optimized via intra-machine
 *     parallelism, resident batched execution, and eligible composed transforms) from
 *     independent multi-engine throughput.
 *
 * Zero Node.js built-in imports: runs identically in browsers, Web Workers, and Node.js.
 */

export const MIB = 1024 * 1024;
export const GIB = 1024 * MIB;

export type PerformanceOperatingPoint = "midpoint-elastic" | "lowline";

export type ThermalPressureState = "nominal" | "fair" | "serious" | "critical";

export type CeilingProvenanceBasis =
  | "measured-device-receipt"
  | "measured-session"
  | "measured-device-receipt-refined"
  | "bootstrap-estimate"
  | "allocation-bounded"
  | "thermal-bounded";

export type DeviceMemoryBudgetSource =
  | "known-device-spec-vram"
  | "known-device-spec-unified"
  | "navigator.deviceMemory-approx"
  | "caller-specified-budget"
  | "unknown-conservative-bootstrap";

export interface DeviceResourceEnvelope {
  readonly backend: string;
  readonly isGpuBackend: boolean;
  readonly isFallbackAdapter: boolean;
  readonly deviceName: string;
  readonly logicalCpuCores: number;
  readonly gpuComputeUnits?: number;
  /** Total device/host memory budget in bytes (`null` if unknown; NEVER set from `maxBufferSize`). */
  readonly totalDeviceMemoryBytes: number | null;
  readonly totalMemorySource: DeviceMemoryBudgetSource;
  /** Per-buffer WebGPU limits kept strictly distinct from total device memory. */
  readonly maxBufferSizeBytes: number | null;
  readonly maxStorageBufferBindingBytes: number | null;
  readonly thermalState: ThermalPressureState;
}

export interface EngineBufferFootprintBreakdown {
  readonly storageBufferBytes: number;
  readonly uniformBufferBytes: number;
  readonly transferBufferBytes: number;
  readonly stagingHostBytes: number;
  readonly hostMetadataBytes: number;
  readonly totalPrivateBytes: number;
  readonly sharedTableBytesOnce: number;
}

export interface WebGpuInstanceBufferSizes {
  readonly cfgBufBytes: number;
  readonly codecUniformBufBytes: number;
  readonly coreCoordsBufBytes: number;
  readonly pageMetaBufBytes: number;
  readonly ramPoolBufBytes: number;
  readonly uartIoBufBytes: number;
  readonly stateBufBytes: number;
  readonly snapTransferBufBytes: number;
  readonly warmTransferBufBytes?: number;
  readonly warmRamExportBufBytes?: number;
  readonly stateStageBufBytes: number;
  readonly uartTxStageBufBytes: number;
  readonly snapStageBufBytes: number;
  readonly coreCoordsStageBufBytes: number;
  readonly warmTransferStageBufBytes?: number;
  readonly warmRamExportStageBufBytes?: number;
  readonly cachedStateHostBytes: number;
  readonly sharedIrTablesBufBytes: number;
  readonly sharedGeomTablesBufBytes: number;
}

/**
 * Exact all-buffer accounting for one `WebGpuUnifiedRuntimeInstance`.
 * Private per-engine bytes (including `snapTransferBuf` + warm transfer/export + host staging)
 * are charged per engine in `AllocationBudgetLedger`; shared table bytes (`irTablesBuf + geomTablesBuf`)
 * are charged ONCE per shared device session.
 */
export function measureWebGpuInstanceBuffers(
  sizes: WebGpuInstanceBufferSizes
): EngineBufferFootprintBreakdown & {
  readonly privateGpuBufferBytes: number;
  readonly largestPrivateStorageBufferBytes: number;
} {
  const uniformBufferBytes = sizes.cfgBufBytes + sizes.codecUniformBufBytes;
  const storageBufferBytes =
    sizes.coreCoordsBufBytes +
    sizes.pageMetaBufBytes +
    sizes.ramPoolBufBytes +
    sizes.uartIoBufBytes +
    sizes.stateBufBytes;
  const transferBufferBytes =
    sizes.snapTransferBufBytes +
    (sizes.warmTransferBufBytes ?? 0) +
    (sizes.warmRamExportBufBytes ?? 0);
  const stagingHostBytes =
    sizes.stateStageBufBytes +
    sizes.uartTxStageBufBytes +
    sizes.snapStageBufBytes +
    sizes.coreCoordsStageBufBytes +
    (sizes.warmTransferStageBufBytes ?? 0) +
    (sizes.warmRamExportStageBufBytes ?? 0);
  const hostMetadataBytes = sizes.cachedStateHostBytes;
  const privateGpuBufferBytes = uniformBufferBytes + storageBufferBytes + transferBufferBytes;
  const totalPrivateBytes = privateGpuBufferBytes + stagingHostBytes + hostMetadataBytes;
  const sharedTableBytesOnce = sizes.sharedIrTablesBufBytes + sizes.sharedGeomTablesBufBytes;
  const largestPrivateStorageBufferBytes = Math.max(
    sizes.coreCoordsBufBytes,
    sizes.pageMetaBufBytes,
    sizes.ramPoolBufBytes,
    sizes.uartIoBufBytes,
    sizes.stateBufBytes,
    sizes.snapTransferBufBytes,
    sizes.warmTransferBufBytes ?? 0,
    sizes.warmRamExportBufBytes ?? 0
  );

  return {
    storageBufferBytes,
    uniformBufferBytes,
    transferBufferBytes,
    stagingHostBytes,
    hostMetadataBytes,
    totalPrivateBytes,
    sharedTableBytesOnce,
    privateGpuBufferBytes,
    largestPrivateStorageBufferBytes,
  };
}

export function estimateWebGpuWorkerPrivateBytes(opts: {
  codecFamily: "pass_h" | "pass_d";
  guestRamBytes?: number;
  initialPoolPages?: number;
}): EngineBufferFootprintBreakdown & {
  readonly privateGpuBufferBytes: number;
  readonly largestPrivateStorageBufferBytes: number;
} {
  const wordBytes = opts.codecFamily === "pass_h" ? 24 : 28;
  const ramBytes = Math.max(4 * MIB, opts.guestRamBytes ?? 16 * MIB);
  const numGuestPages = Math.max(1024, Math.ceil(ramBytes / 4096));
  const poolPages = Math.max(16, opts.initialPoolPages ?? 64);
  return measureWebGpuInstanceBuffers({
    cfgBufBytes: 256,
    codecUniformBufBytes: 256,
    coreCoordsBufBytes: 51 * wordBytes,
    pageMetaBufBytes: numGuestPages * 8,
    ramPoolBufBytes: poolPages * 1024 * wordBytes,
    uartIoBufBytes: 32768,
    stateBufBytes: 256,
    snapTransferBufBytes: 256,
    stateStageBufBytes: 256,
    uartTxStageBufBytes: 16384,
    snapStageBufBytes: 256,
    coreCoordsStageBufBytes: 51 * wordBytes,
    cachedStateHostBytes: 256,
    sharedIrTablesBufBytes: 0,
    sharedGeomTablesBufBytes: 0,
  });
}

export interface ScopedDeviceRv32Receipt {
  readonly id: string;
  readonly label: string;
  readonly matchRegex: RegExp;
  readonly backends: readonly string[];
  readonly validatedUsefulEngines: number;
  readonly observedSingleEngineInsnsPerSec: number;
  readonly observedPeakAggregateInsnsPerSec: number;
  readonly deviceMemoryBytes: number;
  readonly memorySource: "known-device-spec-vram" | "known-device-spec-unified";
  readonly source: string;
  readonly scopeNote: string;
}

/**
 * Device-specific measured RV32 engine occupancy receipts.
 * Strictly scoped to verified RV32 engine occupancy only — NEVER extrapolates independent
 * M1 Gray-ring endpoint batch jobs (`M1-NATIVE-HIGHLINE-018/019`) or memory-only arithmetic
 * (`FIXED-COST-CAPACITY-020` T4 15,360 MiB / 96 MiB = 160 pool quotient) into RV32 engine ceilings.
 */
export const SCOPED_DEVICE_RV32_RECEIPTS: readonly ScopedDeviceRv32Receipt[] = [
  {
    id: "apple-m1-metal-rv32",
    label: "Apple M1 (8-core GPU / 8 GiB unified)",
    matchRegex: /\bApple M1\b/i,
    backends: ["metal", "webgpu", "webgpu-wgsl"],
    validatedUsefulEngines: 16,
    observedSingleEngineInsnsPerSec: 16022.9,
    observedPeakAggregateInsnsPerSec: 202280.5,
    deviceMemoryBytes: 8 * GIB,
    memorySource: "known-device-spec-unified",
    source: "runtime/receipts/a0_metal_hardware_verify.json (Wave 008 verified 16-engine Apple M1 RV32 A0 LUT5)",
    scopeNote:
      "Scoped strictly to Apple M1 RV32 A0 LUT5 occupancy (16 validated useful engines at 202,280.5 insns/s; midpoint=8); does not extrapolate Gray-ring endpoint batch jobs.",
  },
  {
    id: "apple-m1-cpu-rv32",
    label: "Apple M1 (8-core CPU host particle)",
    matchRegex: /\bApple M1\b|Host FP32 \(arm64\)/i,
    backends: ["cpu-particle", "cpu-fp32-particle", "cpu-reference"],
    validatedUsefulEngines: 8,
    observedSingleEngineInsnsPerSec: 2731,
    observedPeakAggregateInsnsPerSec: 16400,
    deviceMemoryBytes: 8 * GIB,
    memorySource: "known-device-spec-unified",
    source: "receipts/R06.json + A0 C++ 8-core M1 scaling receipts",
    scopeNote: "Scoped strictly to Apple M1 host CPU FP32 particle RV32 occupancy (8 logical cores).",
  },
];

export function matchScopedDeviceRv32Receipt(
  deviceName: string,
  backend: string,
  isFallbackAdapter = false
): ScopedDeviceRv32Receipt | null {
  if (isFallbackAdapter) return null;
  for (const r of SCOPED_DEVICE_RV32_RECEIPTS) {
    if (r.matchRegex.test(deviceName) && r.backends.includes(backend)) {
      return r;
    }
  }
  return null;
}

/**
 * Resolves total device/host memory envelope WITHOUT ever confusing WebGPU `maxBufferSize`
 * (single-buffer cap) for total device memory.
 */
export function resolveDeviceResourceEnvelope(input: {
  backend: string;
  isGpuBackend: boolean;
  isFallbackAdapter?: boolean;
  deviceName?: string;
  logicalCpuCores?: number;
  gpuComputeUnits?: number;
  deviceMemoryGb?: number;
  callerBudgetBytes?: number | null;
  maxBufferSizeBytes?: number | null;
  maxStorageBufferBindingBytes?: number | null;
  thermalState?: ThermalPressureState;
}): DeviceResourceEnvelope {
  const deviceName = input.deviceName ?? "unknown-device";
  const isFallbackAdapter = Boolean(input.isFallbackAdapter);
  const cores = Math.max(1, Math.floor(input.logicalCpuCores ?? 4));
  const thermalState: ThermalPressureState = input.thermalState ?? "nominal";
  const maxBufferSizeBytes =
    typeof input.maxBufferSizeBytes === "number" && input.maxBufferSizeBytes > 0
      ? Math.floor(input.maxBufferSizeBytes)
      : null;
  const maxStorageBufferBindingBytes =
    typeof input.maxStorageBufferBindingBytes === "number" && input.maxStorageBufferBindingBytes > 0
      ? Math.floor(input.maxStorageBufferBindingBytes)
      : null;

  let totalDeviceMemoryBytes: number | null = null;
  let totalMemorySource: DeviceMemoryBudgetSource = "unknown-conservative-bootstrap";

  if (typeof input.callerBudgetBytes === "number" && input.callerBudgetBytes > 0) {
    totalDeviceMemoryBytes = Math.floor(input.callerBudgetBytes);
    totalMemorySource = "caller-specified-budget";
  } else {
    const matched = matchScopedDeviceRv32Receipt(deviceName, input.backend, isFallbackAdapter);
    if (matched) {
      totalDeviceMemoryBytes = matched.deviceMemoryBytes;
      totalMemorySource = matched.memorySource;
    } else if (typeof input.deviceMemoryGb === "number" && input.deviceMemoryGb > 0) {
      totalDeviceMemoryBytes = Math.round(input.deviceMemoryGb * GIB);
      totalMemorySource = "navigator.deviceMemory-approx";
    } else if (/\bNVIDIA L4\b/i.test(deviceName)) {
      totalDeviceMemoryBytes = 23034 * MIB;
      totalMemorySource = "known-device-spec-vram";
    } else if (/\bTesla T4\b|\bV100\b/i.test(deviceName)) {
      totalDeviceMemoryBytes = 15360 * MIB;
      totalMemorySource = "known-device-spec-vram";
    }
  }

  return {
    backend: input.backend,
    isGpuBackend: input.isGpuBackend,
    isFallbackAdapter,
    deviceName,
    logicalCpuCores: cores,
    gpuComputeUnits: input.gpuComputeUnits,
    totalDeviceMemoryBytes,
    totalMemorySource,
    maxBufferSizeBytes,
    maxStorageBufferBindingBytes,
    thermalState,
  };
}

// ============================================================================
// Allocation Reservation Ledger (All-Buffer Accounting Across All Live/Warm Engines)
// ============================================================================

export interface AllocationReservationRecord {
  readonly engineId: string;
  readonly role: "primary" | "warm-worker" | "active-worker" | "shared-tables";
  reservedBytes: number;
  actualBytes: number;
  readonly singleBufferMaxBytes: number;
  readonly reservedAtMs: number;
}

export interface AllocationLedgerSnapshot {
  readonly totalDeviceMemoryBytes: number | null;
  readonly totalMemorySource: DeviceMemoryBudgetSource;
  readonly effectiveUsableBudgetBytes: number;
  readonly safetyHeadroomBytes: number;
  readonly primaryReservedBytes: number;
  readonly sharedTablesBytes: number;
  readonly totalReservedBytes: number;
  readonly totalActualBytes: number;
  readonly availableForWorkersBytes: number;
  readonly maxSingleBufferBytes: number | null;
  readonly maxStorageBindingBytes: number | null;
  readonly reservationCount: number;
  readonly oomFailures: number;
  readonly lastOomAttemptedBytes: number | null;
}

export interface AllocationReservationAttempt {
  readonly granted: boolean;
  readonly engineId: string;
  readonly requestedBytes: number;
  readonly remainingWorkerBytes: number;
  readonly reason: string;
}

/**
 * Tracks all reserved & committed bytes across shared GPU tables, primary engine 0,
 * warm-ready workers, and active workers — strictly separating per-buffer limits from
 * total usable memory budget.
 */
export class AllocationBudgetLedger {
  private readonly reservations = new Map<string, AllocationReservationRecord>();
  private totalDeviceMemoryBytes: number | null;
  private totalMemorySource: DeviceMemoryBudgetSource;
  private maxSingleBufferBytes: number | null;
  private maxStorageBindingBytes: number | null;
  private primaryWorkingSetReserveBytes: number;
  private safetyHeadroomFraction: number;
  private dynamicBudgetCapBytes: number | null = null;
  private oomFailures = 0;
  private lastOomAttemptedBytes: number | null = null;

  constructor(opts: {
    envelope: DeviceResourceEnvelope;
    primaryWorkingSetReserveBytes: number;
    safetyHeadroomFraction?: number;
  }) {
    this.totalDeviceMemoryBytes = opts.envelope.totalDeviceMemoryBytes;
    this.totalMemorySource = opts.envelope.totalMemorySource;
    this.maxSingleBufferBytes = opts.envelope.maxBufferSizeBytes;
    this.maxStorageBindingBytes = opts.envelope.maxStorageBufferBindingBytes;
    this.primaryWorkingSetReserveBytes = Math.max(8 * MIB, Math.floor(opts.primaryWorkingSetReserveBytes));
    this.safetyHeadroomFraction = Math.max(0.15, Math.min(0.65, opts.safetyHeadroomFraction ?? 0.3));
  }

  updateEnvelope(envelope: DeviceResourceEnvelope, safetyHeadroomFraction?: number): void {
    this.totalDeviceMemoryBytes = envelope.totalDeviceMemoryBytes;
    this.totalMemorySource = envelope.totalMemorySource;
    this.maxSingleBufferBytes = envelope.maxBufferSizeBytes;
    this.maxStorageBindingBytes = envelope.maxStorageBufferBindingBytes;
    if (safetyHeadroomFraction !== undefined) {
      this.safetyHeadroomFraction = Math.max(0.15, Math.min(0.75, safetyHeadroomFraction));
    }
  }

  setPrimaryWorkingSetReserve(bytes: number): void {
    this.primaryWorkingSetReserveBytes = Math.max(8 * MIB, Math.floor(bytes));
  }

  /**
   * Computes total safe usable budget across all engines.
   * When device memory is unknown, uses a labeled conservative bootstrap budget (512 MiB)
   * NEVER derived by equating `maxBufferSize` with total VRAM.
   */
  getEffectiveUsableBudgetBytes(): {
    effectiveUsableBudgetBytes: number;
    safetyHeadroomBytes: number;
    nominalBaseBytes: number;
  } {
    const nominalBaseBytes =
      this.totalDeviceMemoryBytes !== null && this.totalDeviceMemoryBytes > 0
        ? this.totalDeviceMemoryBytes
        : 512 * MIB; // Labeled conservative bootstrap when OS/browser hides total memory
    const fractionUsable =
      this.totalMemorySource === "known-device-spec-unified" ||
      this.totalMemorySource === "navigator.deviceMemory-approx"
        ? Math.min(0.55, 1 - this.safetyHeadroomFraction)
        : Math.min(0.75, 1 - this.safetyHeadroomFraction);
    let usable = Math.max(
      Math.min(16 * MIB, nominalBaseBytes),
      Math.floor(nominalBaseBytes * fractionUsable)
    );
    if (this.dynamicBudgetCapBytes !== null) {
      usable = Math.min(usable, this.dynamicBudgetCapBytes);
    }
    const safetyHeadroomBytes = Math.max(0, nominalBaseBytes - usable);
    return { effectiveUsableBudgetBytes: usable, safetyHeadroomBytes, nominalBaseBytes };
  }

  validateSingleBufferSize(singleBufferBytes: number, isStorageBinding = true): {
    ok: boolean;
    limitBytes: number | null;
    reason: string;
  } {
    if (this.maxSingleBufferBytes !== null && singleBufferBytes > this.maxSingleBufferBytes) {
      return {
        ok: false,
        limitBytes: this.maxSingleBufferBytes,
        reason: `Single buffer ${singleBufferBytes} B exceeds device maxBufferSize ${this.maxSingleBufferBytes} B`,
      };
    }
    if (
      isStorageBinding &&
      this.maxStorageBindingBytes !== null &&
      singleBufferBytes > this.maxStorageBindingBytes
    ) {
      return {
        ok: false,
        limitBytes: this.maxStorageBindingBytes,
        reason: `Storage buffer ${singleBufferBytes} B exceeds device maxStorageBufferBindingSize ${this.maxStorageBindingBytes} B`,
      };
    }
    return {
      ok: true,
      limitBytes: isStorageBinding ? this.maxStorageBindingBytes : this.maxSingleBufferBytes,
      reason: "ok",
    };
  }

  tryReserve(spec: {
    engineId: string;
    role: "primary" | "warm-worker" | "active-worker" | "shared-tables";
    bytes: number;
    largestSingleBufferBytes?: number;
  }): AllocationReservationAttempt {
    const bytes = Math.max(0, Math.floor(spec.bytes));
    const singleBuf = Math.max(0, Math.floor(spec.largestSingleBufferBytes ?? 0));
    if (singleBuf > 0) {
      const check = this.validateSingleBufferSize(singleBuf, true);
      if (!check.ok) {
        return {
          granted: false,
          engineId: spec.engineId,
          requestedBytes: bytes,
          remainingWorkerBytes: this.snapshot().availableForWorkersBytes,
          reason: check.reason,
        };
      }
    }

    const existing = this.reservations.get(spec.engineId);
    const prevBytes = existing ? existing.reservedBytes : 0;
    const delta = bytes - prevBytes;
    const snap = this.snapshot();

    if (spec.role !== "primary" && spec.role !== "shared-tables" && delta > snap.availableForWorkersBytes) {
      return {
        granted: false,
        engineId: spec.engineId,
        requestedBytes: bytes,
        remainingWorkerBytes: snap.availableForWorkersBytes,
        reason:
          `Worker reservation ${Math.round(bytes / MIB)} MiB (delta ${Math.round(delta / MIB)} MiB) ` +
          `exceeds remaining safe worker budget ${Math.round(snap.availableForWorkersBytes / MIB)} MiB ` +
          `(total usable ${Math.round(snap.effectiveUsableBudgetBytes / MIB)} MiB, ` +
          `primary reserve ${Math.round(snap.primaryReservedBytes / MIB)} MiB)`,
      };
    }

    this.reservations.set(spec.engineId, {
      engineId: spec.engineId,
      role: spec.role,
      reservedBytes: bytes,
      actualBytes: existing ? existing.actualBytes : bytes,
      singleBufferMaxBytes: singleBuf,
      reservedAtMs: Date.now(),
    });
    const after = this.snapshot();
    return {
      granted: true,
      engineId: spec.engineId,
      requestedBytes: bytes,
      remainingWorkerBytes: after.availableForWorkersBytes,
      reason: "reserved",
    };
  }

  commitActual(engineId: string, actualBytes: number): void {
    const rec = this.reservations.get(engineId);
    if (!rec) return;
    const clean = Math.max(0, Math.floor(actualBytes));
    rec.actualBytes = clean;
    rec.reservedBytes = Math.max(clean, rec.reservedBytes);
  }

  hasReservation(engineId: string): boolean {
    return this.reservations.has(engineId);
  }

  release(engineId: string): number {
    const rec = this.reservations.get(engineId);
    if (!rec) return 0;
    this.reservations.delete(engineId);
    return rec.reservedBytes;
  }

  /**
   * Records a real OOM / allocation failure and ratchets down the usable budget ceiling
   * so future expansions stay below the observed failing watermark.
   */
  recordAllocationFailure(attemptedAdditionalBytes: number): void {
    this.oomFailures += 1;
    this.lastOomAttemptedBytes = Math.max(0, Math.floor(attemptedAdditionalBytes));
    const snap = this.snapshot();
    const safePostOom = Math.max(
      this.primaryWorkingSetReserveBytes + 16 * MIB,
      Math.floor((snap.totalReservedBytes + Math.max(0, attemptedAdditionalBytes * 0.5)) * 0.85)
    );
    this.dynamicBudgetCapBytes =
      this.dynamicBudgetCapBytes === null
        ? safePostOom
        : Math.min(this.dynamicBudgetCapBytes, safePostOom);
  }

  computeBudgetFeasibleWorkers(perWorkerBytes: number): number {
    const unit = Math.max(256 * 1024, Math.floor(perWorkerBytes));
    const snap = this.snapshot();
    const currentWorkerBytes = this.getWorkerReservedBytes();
    const totalWorkerPoolBudget = snap.availableForWorkersBytes + currentWorkerBytes;
    return Math.max(0, Math.floor(totalWorkerPoolBudget / unit));
  }

  private getWorkerReservedBytes(): number {
    let sum = 0;
    for (const r of this.reservations.values()) {
      if (r.role === "warm-worker" || r.role === "active-worker") {
        sum += r.reservedBytes;
      }
    }
    return sum;
  }

  snapshot(): AllocationLedgerSnapshot {
    const { effectiveUsableBudgetBytes, safetyHeadroomBytes } = this.getEffectiveUsableBudgetBytes();
    let totalReservedBytes = 0;
    let totalActualBytes = 0;
    let primaryCommitted = 0;
    let sharedTablesBytes = 0;
    let workerReserved = 0;
    for (const r of this.reservations.values()) {
      totalReservedBytes += r.reservedBytes;
      totalActualBytes += r.actualBytes;
      if (r.role === "primary") primaryCommitted += r.reservedBytes;
      else if (r.role === "shared-tables") sharedTablesBytes += r.reservedBytes;
      else workerReserved += r.reservedBytes;
    }
    const primaryReservedBytes = Math.max(this.primaryWorkingSetReserveBytes, primaryCommitted);
    const availableForWorkersBytes = Math.max(
      0,
      effectiveUsableBudgetBytes - primaryReservedBytes - sharedTablesBytes - workerReserved
    );
    return {
      totalDeviceMemoryBytes: this.totalDeviceMemoryBytes,
      totalMemorySource: this.totalMemorySource,
      effectiveUsableBudgetBytes,
      safetyHeadroomBytes,
      primaryReservedBytes,
      sharedTablesBytes,
      totalReservedBytes,
      totalActualBytes,
      availableForWorkersBytes,
      maxSingleBufferBytes: this.maxSingleBufferBytes,
      maxStorageBindingBytes: this.maxStorageBindingBytes,
      reservationCount: this.reservations.size,
      oomFailures: this.oomFailures,
      lastOomAttemptedBytes: this.lastOomAttemptedBytes,
    };
  }
}

// ============================================================================
// Primary Single-Machine Latency Policy (Truthful Intra-Machine vs Multi-Engine)
// ============================================================================

export interface PrimaryLatencyPlan {
  readonly independentEnginesAccelerateSerialChain: false;
  readonly interactivePriorityPreemptsBatch: true;
  readonly prewarmPausedDuringPrimaryCriticalWork: true;
  readonly preferredScheduleMode: "a0-lut5" | "a0-lut3" | "a0-contracted-lut3" | "levelized-nand";
  readonly recommendedWorkgroupSize: 32 | 64 | 128 | 256;
  readonly targetInteractiveChunkMs: number;
  readonly residentBatchedInsns: number;
  readonly eligibleComposedTransform: "m1-gray-stride-z2-20" | null;
  readonly perFrameFullRamShaDisabled: true;
  readonly rationale: string;
}

export function planPrimaryLatencyStrategy(opts: {
  isGpuBackend: boolean;
  isFallbackAdapter: boolean;
  hasA0Lut5?: boolean;
  hasA0Lut3?: boolean;
  deviceName?: string;
  thermalState?: ThermalPressureState;
  observedEmaDispatchMs?: number | null;
  currentAdaptiveBatchInsns?: number;
  targetInteractiveChunkMs?: number;
  eligibleForComposedTransform?: boolean;
}): PrimaryLatencyPlan {
  const thermal = opts.thermalState ?? "nominal";
  const targetChunkMs =
    opts.targetInteractiveChunkMs ??
    (thermal === "critical" ? 28 : thermal === "serious" ? 22 : 16);

  const preferredScheduleMode = opts.isGpuBackend
    ? opts.hasA0Lut5 !== false
      ? "a0-lut5"
      : opts.hasA0Lut3
        ? "a0-lut3"
        : "levelized-nand"
    : "a0-contracted-lut3";

  // Match intra-machine combinational epoch width to hardware SIMD width without oversubscribing
  const isAppleGpu = /apple|metal/i.test(opts.deviceName ?? "");
  const recommendedWorkgroupSize: 32 | 64 | 128 | 256 = !opts.isGpuBackend
    ? 64
    : opts.isFallbackAdapter
      ? 64
      : isAppleGpu
        ? 64
        : 128;

  const baseBatch =
    opts.currentAdaptiveBatchInsns ??
    (opts.isGpuBackend ? (opts.isFallbackAdapter ? 128 : 512) : 64);

  let residentBatchedInsns = Math.max(16, Math.floor(baseBatch));
  if (typeof opts.observedEmaDispatchMs === "number" && opts.observedEmaDispatchMs > 0) {
    if (opts.observedEmaDispatchMs < targetChunkMs * 0.5) {
      residentBatchedInsns = Math.min(65536, Math.round(residentBatchedInsns * 1.5));
    } else if (opts.observedEmaDispatchMs > targetChunkMs * 1.4) {
      residentBatchedInsns = Math.max(16, Math.floor(residentBatchedInsns * 0.7));
    }
  }

  const eligibleComposedTransform = opts.eligibleForComposedTransform ? "m1-gray-stride-z2-20" : null;

  return {
    independentEnginesAccelerateSerialChain: false,
    interactivePriorityPreemptsBatch: true,
    prewarmPausedDuringPrimaryCriticalWork: true,
    preferredScheduleMode,
    recommendedWorkgroupSize,
    targetInteractiveChunkMs: targetChunkMs,
    residentBatchedInsns,
    eligibleComposedTransform,
    perFrameFullRamShaDisabled: true,
    rationale:
      `Primary machine serial RV32 latency is accelerated via intra-machine ${preferredScheduleMode} ` +
      `(wg=${recommendedWorkgroupSize}) + resident batched execution (${residentBatchedInsns} insns/submit, ` +
      `target <= ${targetChunkMs} ms) + interactive priority preemption` +
      (eligibleComposedTransform ? ` + verified ${eligibleComposedTransform} transform` : "") +
      `; independent worker engines accelerate parallel queued jobs only, never a serial dependency chain.`,
  };
}

// ============================================================================
// Shared Midpoint Capacity Controller
// ============================================================================

export interface UsefulScalingObservation {
  readonly engineCount: number;
  readonly aggregateUsefulWorkPerSec: number;
  readonly dispatchLatencyMs: number;
  readonly allocatedBytes: number;
  readonly verified: boolean;
  readonly timestampMs: number;
}

export interface CapacityTelemetrySnapshot {
  readonly policy: "midpoint-elastic-highline" | "lowline-energy-economy";
  readonly operatingPoint: PerformanceOperatingPoint;
  readonly requestedEngines: number;
  readonly readyEngines: number;
  readonly activeEngines: number;
  readonly idleReadyWorkers: number;
  readonly warmTargetEngines: number;
  readonly warmTargetWorkers: number;
  readonly safeUsefulCeilingEngines: number;
  readonly observedPeakSustainedEngines: number;
  readonly observedPeakUsefulWorkPerSec: number | null;
  readonly ceilingBasis: CeilingProvenanceBasis;
  readonly matchedDeviceReceiptId: string | null;
  readonly isBootstrapEstimate: boolean;
  readonly thermalState: ThermalPressureState;
  readonly pressureActive: boolean;
  readonly allocation: AllocationLedgerSnapshot;
  readonly prewarmState: "idle" | "running" | "paused-interactive" | "paused-pressure" | "completed" | "cancelled";
  readonly primaryLatency: PrimaryLatencyPlan;
  readonly idleBackgroundLoops: 0;
  readonly fakeSeedWorkInstructions: 0;
  readonly why: string;
}

export interface MidpointCapacityControllerOptions {
  readonly envelope: DeviceResourceEnvelope;
  readonly operatingPoint?: PerformanceOperatingPoint;
  readonly primaryWorkingSetReserveBytes?: number;
  readonly perWorkerEstimatedBytes?: number;
  readonly sharedTablesBytes?: number;
  readonly targetInteractiveChunkMs?: number;
  readonly maxHardEnginesGuard?: number;
}

export class MidpointCapacityController {
  private envelope: DeviceResourceEnvelope;
  private operatingPoint: PerformanceOperatingPoint;
  private readonly ledger: AllocationBudgetLedger;
  private perWorkerEstimatedBytes: number;
  private targetInteractiveChunkMs: number;
  private readonly maxHardEnginesGuard: number;

  private readonly matchedReceipt: ScopedDeviceRv32Receipt | null;
  private readonly sessionSamples = new Map<number, UsefulScalingObservation>();
  private observedPeakSustainedEngines = 1;
  private observedPeakUsefulWorkPerSec: number | null = null;
  private observedEmaPrimaryDispatchMs: number | null = null;
  private currentPrimaryBatchInsns: number;
  private allocationBoundedCeiling: number | null = null;
  private latencyBackoffCeiling: number | null = null;

  private requestedEngines = 1;
  private readyWorkers = 0;
  private activeWorkers = 0;
  private primaryActive = false;
  private prewarmState: CapacityTelemetrySnapshot["prewarmState"] = "idle";

  constructor(opts: MidpointCapacityControllerOptions) {
    this.envelope = opts.envelope;
    this.operatingPoint = opts.operatingPoint ?? "midpoint-elastic";
    this.perWorkerEstimatedBytes = Math.max(
      512 * 1024,
      Math.floor(opts.perWorkerEstimatedBytes ?? (opts.envelope.isGpuBackend ? 8 * MIB : 4 * MIB))
    );
    this.targetInteractiveChunkMs = Math.max(8, Math.floor(opts.targetInteractiveChunkMs ?? 16));
    this.maxHardEnginesGuard = Math.max(4, Math.floor(opts.maxHardEnginesGuard ?? 256));
    this.currentPrimaryBatchInsns = opts.envelope.isGpuBackend
      ? opts.envelope.isFallbackAdapter
        ? 128
        : 512
      : 64;

    this.matchedReceipt = matchScopedDeviceRv32Receipt(
      opts.envelope.deviceName,
      opts.envelope.backend,
      opts.envelope.isFallbackAdapter
    );

    const primaryReserve = Math.max(
      24 * MIB,
      Math.floor(opts.primaryWorkingSetReserveBytes ?? (opts.envelope.isGpuBackend ? 64 * MIB : 32 * MIB))
    );
    this.ledger = new AllocationBudgetLedger({
      envelope: opts.envelope,
      primaryWorkingSetReserveBytes: primaryReserve,
      safetyHeadroomFraction: this.thermalHeadroomFraction(opts.envelope.thermalState),
    });

    if (opts.sharedTablesBytes && opts.sharedTablesBytes > 0) {
      this.ledger.tryReserve({
        engineId: "shared-tables",
        role: "shared-tables",
        bytes: opts.sharedTablesBytes,
      });
    }
    this.ledger.tryReserve({
      engineId: "engine-0-primary",
      role: "primary",
      bytes: primaryReserve,
    });

    if (this.matchedReceipt) {
      this.observedPeakSustainedEngines = this.matchedReceipt.validatedUsefulEngines;
      this.observedPeakUsefulWorkPerSec = this.matchedReceipt.observedPeakAggregateInsnsPerSec;
    }
  }

  private thermalHeadroomFraction(thermal: ThermalPressureState): number {
    switch (thermal) {
      case "critical":
        return 0.65;
      case "serious":
        return 0.45;
      case "fair":
        return 0.35;
      default:
        return 0.25;
    }
  }

  getLedger(): AllocationBudgetLedger {
    return this.ledger;
  }

  getOperatingPoint(): PerformanceOperatingPoint {
    return this.operatingPoint;
  }

  setOperatingPoint(point: PerformanceOperatingPoint): CapacityTelemetrySnapshot {
    this.operatingPoint = point;
    return this.snapshot();
  }

  setThermalState(thermalState: ThermalPressureState): CapacityTelemetrySnapshot {
    this.envelope = { ...this.envelope, thermalState };
    this.ledger.updateEnvelope(this.envelope, this.thermalHeadroomFraction(thermalState));
    return this.snapshot();
  }

  setPerWorkerEstimatedBytes(bytes: number): void {
    this.perWorkerEstimatedBytes = Math.max(512 * 1024, Math.floor(bytes));
  }

  setLiveCounts(counts: {
    requestedEngines?: number;
    readyWorkers?: number;
    activeWorkers?: number;
    primaryActive?: boolean;
    prewarmState?: CapacityTelemetrySnapshot["prewarmState"];
  }): void {
    if (counts.requestedEngines !== undefined) {
      this.requestedEngines = Math.max(1, Math.floor(counts.requestedEngines));
    }
    if (counts.readyWorkers !== undefined) {
      this.readyWorkers = Math.max(0, Math.floor(counts.readyWorkers));
    }
    if (counts.activeWorkers !== undefined) {
      this.activeWorkers = Math.max(0, Math.floor(counts.activeWorkers));
    }
    if (counts.primaryActive !== undefined) {
      this.primaryActive = counts.primaryActive;
    }
    if (counts.prewarmState !== undefined) {
      this.prewarmState = counts.prewarmState;
    }
  }

  /**
   * Computes the current safe useful engine ceiling (total engines including primary) and
   * honest provenance basis. Never hardcodes `lowEnd=1`, never caps GPU population by CPU
   * core count, and never uses a guessed optimum as an immutable hard cap.
   */
  computeSafeUsefulCeiling(): {
    safeUsefulCeilingEngines: number;
    ceilingBasis: CeilingProvenanceBasis;
    isBootstrapEstimate: boolean;
    budgetFeasibleTotalEngines: number;
    why: string;
  } {
    const budgetFeasibleWorkers = this.ledger.computeBudgetFeasibleWorkers(this.perWorkerEstimatedBytes);
    const budgetFeasibleTotal = Math.max(1, 1 + budgetFeasibleWorkers);

    let baselineUsefulCeiling: number;
    let basis: CeilingProvenanceBasis;
    let isBootstrapEstimate = false;
    let basisDetail: string;

    if (this.sessionSamples.size > 0) {
      const validated = this.selectValidatedPeakFromSession();
      if (this.matchedReceipt) {
        baselineUsefulCeiling = Math.max(this.matchedReceipt.validatedUsefulEngines, validated.peakEngines);
        if (validated.saturationCapEngines !== null) {
          baselineUsefulCeiling = Math.min(baselineUsefulCeiling, validated.saturationCapEngines);
        }
        basis = "measured-device-receipt-refined";
        basisDetail =
          `Device receipt '${this.matchedReceipt.id}' (${this.matchedReceipt.validatedUsefulEngines} engines) ` +
          `refined with ${this.sessionSamples.size} live useful-work sample(s) (peak=${validated.peakEngines})`;
      } else {
        baselineUsefulCeiling = validated.peakEngines;
        if (validated.headroomSuggestsHigherProbe) {
          // Allow controlled step-up probing under real load rather than freezing at first sample
          baselineUsefulCeiling = Math.min(
            budgetFeasibleTotal,
            Math.max(validated.peakEngines + 2, Math.ceil(validated.peakEngines * 1.5))
          );
        }
        basis = "measured-session";
        basisDetail = `Refined from ${this.sessionSamples.size} live useful-work sample(s) (observed peak=${validated.peakEngines})`;
      }
    } else if (this.matchedReceipt) {
      baselineUsefulCeiling = this.matchedReceipt.validatedUsefulEngines;
      basis = "measured-device-receipt";
      basisDetail = `Matched verified device receipt '${this.matchedReceipt.id}' (${this.matchedReceipt.source})`;
    } else {
      // Labeled conservative bootstrap estimate (NO fake optimum hard cap, NO maxBufferSize-as-VRAM, NO CPU-core cap on GPU)
      isBootstrapEstimate = true;
      basis = "bootstrap-estimate";
      if (this.envelope.isGpuBackend && !this.envelope.isFallbackAdapter) {
        const explicitCu = this.envelope.gpuComputeUnits;
        const cu = Math.max(2, explicitCu ?? 12);
        const bootstrapCap = explicitCu !== undefined && explicitCu > 8 ? 64 : 24;
        baselineUsefulCeiling = Math.max(4, Math.min(bootstrapCap, cu * 2));
        basisDetail =
          `Labeled conservative GPU bootstrap estimate (cu=${cu}, memorySource=${this.envelope.totalMemorySource}); ` +
          `will refine on real useful-work samples`;
      } else if (this.envelope.isFallbackAdapter) {
        baselineUsefulCeiling = Math.max(2, Math.min(4, Math.ceil(this.envelope.logicalCpuCores / 2)));
        basisDetail = `Labeled conservative software-WebGPU fallback bootstrap estimate (cores=${this.envelope.logicalCpuCores})`;
      } else {
        baselineUsefulCeiling = Math.max(2, Math.min(16, this.envelope.logicalCpuCores));
        basisDetail = `Labeled conservative CPU particle bootstrap estimate (cores=${this.envelope.logicalCpuCores})`;
      }
    }

    let ceiling = Math.min(this.maxHardEnginesGuard, baselineUsefulCeiling, budgetFeasibleTotal);
    const reasons: string[] = [basisDetail];

    if (budgetFeasibleTotal < baselineUsefulCeiling) {
      basis = "allocation-bounded";
      reasons.push(
        `capped to ${budgetFeasibleTotal} engines by actual allocation budget ` +
          `(${Math.round(this.ledger.snapshot().effectiveUsableBudgetBytes / MIB)} MiB usable, ` +
          `~${(this.perWorkerEstimatedBytes / MIB).toFixed(2)} MiB/worker)`
      );
    }

    if (this.allocationBoundedCeiling !== null && this.allocationBoundedCeiling < ceiling) {
      ceiling = Math.max(1, this.allocationBoundedCeiling);
      basis = "allocation-bounded";
      reasons.push(`ratcheted to ${ceiling} after observed allocation failure`);
    }

    if (this.latencyBackoffCeiling !== null && this.latencyBackoffCeiling < ceiling) {
      ceiling = Math.max(1, this.latencyBackoffCeiling);
      reasons.push(`bounded to ${ceiling} to preserve interactive latency <= ${this.targetInteractiveChunkMs} ms`);
    }

    if (this.envelope.thermalState === "critical") {
      const thermalCap = Math.max(1, Math.min(ceiling, Math.max(1, Math.floor(ceiling * 0.25))));
      if (thermalCap < ceiling) {
        ceiling = thermalCap;
        basis = "thermal-bounded";
        reasons.push(`reduced to ${ceiling} under critical thermal pressure`);
      }
    } else if (this.envelope.thermalState === "serious") {
      const thermalCap = Math.max(2, Math.floor(ceiling * 0.6));
      if (thermalCap < ceiling) {
        ceiling = thermalCap;
        basis = "thermal-bounded";
        reasons.push(`scaled to ${ceiling} under serious thermal pressure`);
      }
    }

    ceiling = Math.max(1, ceiling);
    return {
      safeUsefulCeilingEngines: ceiling,
      ceilingBasis: basis,
      isBootstrapEstimate,
      budgetFeasibleTotalEngines: budgetFeasibleTotal,
      why: reasons.join("; "),
    };
  }

  /**
   * Computes initial reusable warm readiness target:
   * - `'midpoint-elastic'` (default): approximately HALF of the validated safe useful population.
   * - `'lowline'` (selectable): primary engine only (`1` total, `0` warm workers).
   */
  computeWarmTarget(): {
    warmTargetEngines: number;
    warmTargetWorkers: number;
    safeUsefulCeilingEngines: number;
    ceilingBasis: CeilingProvenanceBasis;
    isBootstrapEstimate: boolean;
    why: string;
  } {
    const c = this.computeSafeUsefulCeiling();
    if (this.operatingPoint === "lowline") {
      return {
        warmTargetEngines: 1,
        warmTargetWorkers: 0,
        safeUsefulCeilingEngines: c.safeUsefulCeilingEngines,
        ceilingBasis: c.ceilingBasis,
        isBootstrapEstimate: c.isBootstrapEstimate,
        why: `Operating point=lowline (explicit energy-economy selection: 0 warm workers; ceiling=${c.safeUsefulCeilingEngines} via ${c.why})`,
      };
    }

    // Midpoint = approximately half of validated feasible useful population (including primary)
    const rawMidpoint =
      c.safeUsefulCeilingEngines <= 1
        ? 1
        : Math.max(2, Math.min(c.safeUsefulCeilingEngines, Math.round(c.safeUsefulCeilingEngines / 2)));

    const thermalAdjusted =
      this.envelope.thermalState === "critical"
        ? 1
        : this.envelope.thermalState === "serious"
          ? Math.max(1, Math.floor(rawMidpoint * 0.5))
          : rawMidpoint;

    const warmTargetEngines = Math.max(1, Math.min(c.safeUsefulCeilingEngines, thermalAdjusted));
    const warmTargetWorkers = Math.max(0, warmTargetEngines - 1);

    return {
      warmTargetEngines,
      warmTargetWorkers,
      safeUsefulCeilingEngines: c.safeUsefulCeilingEngines,
      ceilingBasis: c.ceilingBasis,
      isBootstrapEstimate: c.isBootstrapEstimate,
      why:
        `Operating point=midpoint-elastic: warm target ${warmTargetEngines}/${c.safeUsefulCeilingEngines} engines ` +
        `(~${Math.round((warmTargetEngines / Math.max(1, c.safeUsefulCeilingEngines)) * 100)}% validated midpoint, ` +
        `${warmTargetWorkers} reusable warm workers; basis=${c.ceilingBasis}: ${c.why})`,
    };
  }

  /**
   * Plans elastic dispatch concurrency for real queued independent jobs.
   * Expands beyond the warm midpoint up to the safe useful ceiling when queue depth warrants it,
   * and strictly bounds batch size by both allocation budget and safe useful ceiling.
   */
  planElasticDispatch(queuedIndependentJobs: number): {
    targetActiveWorkers: number;
    boundedBatchConcurrency: number;
    expandBeyondMidpoint: boolean;
    safeUsefulCeilingWorkers: number;
    warmTargetWorkers: number;
    why: string;
  } {
    const demand = Math.max(0, Math.floor(queuedIndependentJobs));
    const wt = this.computeWarmTarget();
    const safeWorkers = Math.max(0, wt.safeUsefulCeilingEngines - 1);
    if (demand === 0) {
      return {
        targetActiveWorkers: 0,
        boundedBatchConcurrency: 0,
        expandBeyondMidpoint: false,
        safeUsefulCeilingWorkers: safeWorkers,
        warmTargetWorkers: wt.warmTargetWorkers,
        why: "No queued independent jobs; idle workers perform zero computation.",
      };
    }

    const maxUsableWorkers = Math.max(1, safeWorkers);
    const budgetWorkers = Math.max(1, this.ledger.computeBudgetFeasibleWorkers(this.perWorkerEstimatedBytes));
    const boundedBatchConcurrency = Math.max(1, Math.min(demand, maxUsableWorkers, budgetWorkers));
    const expandBeyondMidpoint = boundedBatchConcurrency > wt.warmTargetWorkers;

    this.requestedEngines = 1 + demand;

    return {
      targetActiveWorkers: boundedBatchConcurrency,
      boundedBatchConcurrency,
      expandBeyondMidpoint,
      safeUsefulCeilingWorkers: safeWorkers,
      warmTargetWorkers: wt.warmTargetWorkers,
      why:
        `Queued demand=${demand} -> bounded active workers=${boundedBatchConcurrency} ` +
        `(midpoint warm=${wt.warmTargetWorkers}, safe ceiling workers=${safeWorkers}, ` +
        `budget feasible=${budgetWorkers}, elasticExpansion=${expandBeyondMidpoint})`,
    };
  }

  /**
   * Computes how many idle warm workers should be reclaimed under pressure or operating-point change.
   */
  computeIdleReclaimCount(currentIdleWorkers: number, opts?: { idlePressure?: boolean }): {
    reclaimCount: number;
    targetRetainedWorkers: number;
    reason: string;
  } {
    const idle = Math.max(0, Math.floor(currentIdleWorkers));
    if (idle === 0) {
      return { reclaimCount: 0, targetRetainedWorkers: 0, reason: "no idle workers to reclaim" };
    }
    const wt = this.computeWarmTarget();
    const totalNow = Math.max(idle, this.readyWorkers);
    const budgetFeasibleWorkers = this.ledger.computeBudgetFeasibleWorkers(this.perWorkerEstimatedBytes);
    const maxRetain = Math.min(wt.warmTargetWorkers, budgetFeasibleWorkers);

    if (this.operatingPoint === "lowline") {
      return {
        reclaimCount: idle,
        targetRetainedWorkers: 0,
        reason: "lowline operating point drains idle warm workers",
      };
    }
    if (this.envelope.thermalState === "critical" || this.ledger.snapshot().oomFailures > 0 || opts?.idlePressure) {
      const target = Math.min(
        maxRetain,
        this.envelope.thermalState === "critical" ? 0 : Math.max(0, Math.floor(maxRetain / 2))
      );
      const excess = Math.max(0, totalNow - target);
      const reclaimCount = Math.min(idle, excess);
      return {
        reclaimCount,
        targetRetainedWorkers: target,
        reason: `pressure reclamation (thermal=${this.envelope.thermalState}, oom=${this.ledger.snapshot().oomFailures})`,
      };
    }
    if (totalNow > maxRetain) {
      const reclaimCount = Math.min(idle, totalNow - maxRetain);
      return {
        reclaimCount,
        targetRetainedWorkers: maxRetain,
        reason: `reclaiming ${reclaimCount} idle elastic worker(s) above midpoint warm target ${maxRetain}`,
      };
    }
    return {
      reclaimCount: 0,
      targetRetainedWorkers: maxRetain,
      reason: `warm pool (${totalNow}) within midpoint target (${maxRetain})`,
    };
  }

  /**
   * Feeds real completed useful-work observations back into the controller (zero synthetic probes).
   */
  recordUsefulWorkObservation(obs: {
    engineCount: number;
    usefulWorkUnits: number;
    elapsedMs: number;
    allocatedBytes: number;
    isPrimarySerial?: boolean;
    verified?: boolean;
  }): CapacityTelemetrySnapshot {
    if (obs.usefulWorkUnits <= 0 || !Number.isFinite(obs.elapsedMs) || obs.elapsedMs <= 0) {
      return this.snapshot();
    }

    if (obs.isPrimarySerial) {
      this.observedEmaPrimaryDispatchMs =
        this.observedEmaPrimaryDispatchMs === null
          ? obs.elapsedMs
          : this.observedEmaPrimaryDispatchMs * 0.7 + obs.elapsedMs * 0.3;
      // Only attribute interactive latency backoff to worker contention when workers are actually active.
      if (this.activeWorkers > 0 && this.observedEmaPrimaryDispatchMs > this.targetInteractiveChunkMs * 1.8) {
        this.latencyBackoffCeiling = Math.max(2, Math.floor((1 + this.activeWorkers) * 0.75));
      } else if (this.observedEmaPrimaryDispatchMs < this.targetInteractiveChunkMs * 0.8) {
        this.latencyBackoffCeiling = null;
      }
      return this.snapshot();
    }

    const n = Math.max(1, Math.floor(obs.engineCount));
    const rate = (obs.usefulWorkUnits / Math.max(0.05, obs.elapsedMs)) * 1000;
    const prev = this.sessionSamples.get(n);
    const smoothedRate = prev ? prev.aggregateUsefulWorkPerSec * 0.35 + rate * 0.65 : rate;

    this.sessionSamples.set(n, {
      engineCount: n,
      aggregateUsefulWorkPerSec: Number(smoothedRate.toFixed(1)),
      dispatchLatencyMs: Number(obs.elapsedMs.toFixed(3)),
      allocatedBytes: Math.max(0, Math.floor(obs.allocatedBytes)),
      verified: obs.verified !== false,
      timestampMs: Date.now(),
    });

    const peak = this.selectValidatedPeakFromSession();
    this.observedPeakSustainedEngines = peak.peakEngines;
    this.observedPeakUsefulWorkPerSec = peak.peakWorkPerSec;

    return this.snapshot();
  }

  recordAllocationFailure(attemptedBytes: number, currentLiveTotalEngines: number): CapacityTelemetrySnapshot {
    this.ledger.recordAllocationFailure(attemptedBytes);
    this.allocationBoundedCeiling = Math.max(1, Math.floor(currentLiveTotalEngines));
    return this.snapshot();
  }

  private selectValidatedPeakFromSession(): {
    peakEngines: number;
    peakWorkPerSec: number;
    saturationCapEngines: number | null;
    headroomSuggestsHigherProbe: boolean;
  } {
    const samples = Array.from(this.sessionSamples.values())
      .filter((s) => s.verified)
      .sort((a, b) => a.engineCount - b.engineCount);

    if (samples.length === 0) {
      return {
        peakEngines: this.observedPeakSustainedEngines,
        peakWorkPerSec: this.observedPeakUsefulWorkPerSec ?? 0,
        saturationCapEngines: null,
        headroomSuggestsHigherProbe: false,
      };
    }

    let best = samples[0];
    let saturationCapEngines: number | null = null;

    // Never stop at the 0.65 marginal efficiency knee: follow rising aggregate useful work/s
    for (let i = 1; i < samples.length; i++) {
      const cur = samples[i];
      if (cur.aggregateUsefulWorkPerSec > best.aggregateUsefulWorkPerSec * 1.02) {
        best = cur;
      } else if (
        cur.engineCount > best.engineCount &&
        cur.aggregateUsefulWorkPerSec < best.aggregateUsefulWorkPerSec * 0.95
      ) {
        saturationCapEngines = best.engineCount;
      }
    }

    const highest = samples[samples.length - 1];
    const headroomSuggestsHigherProbe =
      best.engineCount === highest.engineCount &&
      saturationCapEngines === null &&
      highest.dispatchLatencyMs < this.targetInteractiveChunkMs * 2.5;

    return {
      peakEngines: best.engineCount,
      peakWorkPerSec: best.aggregateUsefulWorkPerSec,
      saturationCapEngines,
      headroomSuggestsHigherProbe,
    };
  }

  snapshot(): CapacityTelemetrySnapshot {
    const wt = this.computeWarmTarget();
    const alloc = this.ledger.snapshot();
    const readyEngines = 1 + this.readyWorkers;
    const activeEngines = (this.primaryActive ? 1 : 0) + this.activeWorkers;
    const idleReadyWorkers = Math.max(0, this.readyWorkers - this.activeWorkers);
    const pressureActive =
      this.envelope.thermalState === "serious" ||
      this.envelope.thermalState === "critical" ||
      alloc.oomFailures > 0 ||
      this.latencyBackoffCeiling !== null;

    const primaryLatency = planPrimaryLatencyStrategy({
      isGpuBackend: this.envelope.isGpuBackend,
      isFallbackAdapter: this.envelope.isFallbackAdapter,
      deviceName: this.envelope.deviceName,
      thermalState: this.envelope.thermalState,
      observedEmaDispatchMs: this.observedEmaPrimaryDispatchMs,
      currentAdaptiveBatchInsns: this.currentPrimaryBatchInsns,
      targetInteractiveChunkMs: this.targetInteractiveChunkMs,
    });

    return {
      policy: this.operatingPoint === "lowline" ? "lowline-energy-economy" : "midpoint-elastic-highline",
      operatingPoint: this.operatingPoint,
      requestedEngines: this.requestedEngines,
      readyEngines,
      activeEngines,
      idleReadyWorkers,
      warmTargetEngines: wt.warmTargetEngines,
      warmTargetWorkers: wt.warmTargetWorkers,
      safeUsefulCeilingEngines: wt.safeUsefulCeilingEngines,
      observedPeakSustainedEngines: Math.max(1, this.observedPeakSustainedEngines),
      observedPeakUsefulWorkPerSec: this.observedPeakUsefulWorkPerSec,
      ceilingBasis: wt.ceilingBasis,
      matchedDeviceReceiptId: this.matchedReceipt?.id ?? null,
      isBootstrapEstimate: wt.isBootstrapEstimate,
      thermalState: this.envelope.thermalState,
      pressureActive,
      allocation: alloc,
      prewarmState: this.prewarmState,
      primaryLatency,
      idleBackgroundLoops: 0,
      fakeSeedWorkInstructions: 0,
      why: wt.why,
    };
  }
}

// ============================================================================
// Progressive Asynchronous Prewarm Scheduler (Off Critical Boot Path)
// ============================================================================

export interface ProgressivePrewarmOptions {
  readonly controller: MidpointCapacityController;
  readonly batchSize?: number;
  readonly yieldDelayMs?: number;
  readonly getReadyWorkerCount: () => number;
  readonly isInteractivePrimaryBusy: () => boolean;
  readonly allocateOneWarmWorker: (signal: AbortSignal) => Promise<{ ok: boolean; reason?: string }>;
  readonly onProgress?: (snap: CapacityTelemetrySnapshot) => void;
}

/**
 * Initializes reusable warm midpoint engines asynchronously in small cooperative batches
 * AFTER primary engine 0 is ready. Never blocks cold boot, yields to interactive work,
 * stops immediately on cancellation/pressure/lowline with abort-safe `.unref()` timers,
 * and executes ZERO fake/seed instructions.
 */
export class ProgressivePrewarmScheduler {
  private readonly opts: ProgressivePrewarmOptions;
  private readonly batchSize: number;
  private readonly yieldDelayMs: number;
  private abortController: AbortController | null = null;
  private activePromise: Promise<{ allocated: number; state: CapacityTelemetrySnapshot["prewarmState"] }> | null = null;

  constructor(opts: ProgressivePrewarmOptions) {
    this.opts = opts;
    this.batchSize = Math.max(1, Math.min(4, opts.batchSize ?? 2));
    this.yieldDelayMs = Math.max(0, opts.yieldDelayMs ?? 0);
  }

  start(): Promise<{ allocated: number; state: CapacityTelemetrySnapshot["prewarmState"] }> {
    if (this.activePromise) return this.activePromise;

    const ac = new AbortController();
    this.abortController = ac;
    this.opts.controller.setLiveCounts({ prewarmState: "running" });

    const run = async (): Promise<{ allocated: number; state: CapacityTelemetrySnapshot["prewarmState"] }> => {
      let allocated = 0;
      try {
        // Yield immediately so cold boot returns before the first background worker initializes
        await this.yieldTurn(this.yieldDelayMs, ac.signal);

        while (!ac.signal.aborted) {
          const wt = this.opts.controller.computeWarmTarget();
          const currentReady = this.opts.getReadyWorkerCount();
          if (this.opts.controller.getOperatingPoint() === "lowline" || currentReady >= wt.warmTargetWorkers) {
            this.opts.controller.setLiveCounts({ readyWorkers: currentReady, prewarmState: "completed" });
            this.opts.onProgress?.(this.opts.controller.snapshot());
            return { allocated, state: "completed" };
          }

          if (this.opts.controller.snapshot().pressureActive) {
            this.opts.controller.setLiveCounts({ readyWorkers: currentReady, prewarmState: "paused-pressure" });
            this.opts.onProgress?.(this.opts.controller.snapshot());
            return { allocated, state: "paused-pressure" };
          }

          if (this.opts.isInteractivePrimaryBusy()) {
            this.opts.controller.setLiveCounts({ prewarmState: "paused-interactive" });
            await this.yieldTurn(Math.max(4, this.yieldDelayMs), ac.signal);
            if (ac.signal.aborted) break;
            this.opts.controller.setLiveCounts({ prewarmState: "running" });
            continue;
          }

          const remaining = wt.warmTargetWorkers - currentReady;
          const stepCount = Math.min(this.batchSize, remaining);
          for (let i = 0; i < stepCount; i++) {
            if (ac.signal.aborted) break;
            if (this.opts.isInteractivePrimaryBusy()) break;
            const res = await this.opts.allocateOneWarmWorker(ac.signal);
            if (!res.ok) {
              this.opts.controller.setLiveCounts({
                readyWorkers: this.opts.getReadyWorkerCount(),
                prewarmState: ac.signal.aborted ? "cancelled" : "paused-pressure",
              });
              this.opts.onProgress?.(this.opts.controller.snapshot());
              return { allocated, state: ac.signal.aborted ? "cancelled" : "paused-pressure" };
            }
            allocated += 1;
            this.opts.controller.setLiveCounts({ readyWorkers: this.opts.getReadyWorkerCount() });
          }

          this.opts.onProgress?.(this.opts.controller.snapshot());
          await this.yieldTurn(this.yieldDelayMs, ac.signal);
        }

        this.opts.controller.setLiveCounts({
          readyWorkers: this.opts.getReadyWorkerCount(),
          prewarmState: "cancelled",
        });
        this.opts.onProgress?.(this.opts.controller.snapshot());
        return { allocated, state: "cancelled" };
      } finally {
        if (this.abortController === ac) {
          this.abortController = null;
          this.activePromise = null;
        }
      }
    };

    this.activePromise = run();
    return this.activePromise;
  }

  cancel(): void {
    if (this.abortController) {
      this.abortController.abort();
      this.opts.controller.setLiveCounts({
        readyWorkers: this.opts.getReadyWorkerCount(),
        prewarmState: "cancelled",
      });
    }
  }

  isRunning(): boolean {
    return this.activePromise !== null;
  }

  private yieldTurn(ms = this.yieldDelayMs, signal?: AbortSignal): Promise<void> {
    if (signal?.aborted) return Promise.resolve();
    return new Promise((resolve) => {
      let settled = false;
      const finish = () => {
        if (settled) return;
        settled = true;
        signal?.removeEventListener("abort", onAbort);
        resolve();
      };
      const onAbort = () => {
        clearTimeout(timer);
        finish();
      };
      const timer = setTimeout(finish, ms);
      (timer as unknown as { unref?: () => void })?.unref?.();
      signal?.addEventListener("abort", onAbort, { once: true });
    });
  }
}
