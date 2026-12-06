/**
 * Aquarius Browser Runtime Adapter (`aquarius.runtime.v1`)
 *
 * Implements the exact staged runtime contract (`runtime/src/contract.ts`) with ZERO
 * Node.js dependencies (`node:fs`, `node:crypto`, `Buffer` free) so it executes directly
 * inside browser main threads, Web Workers, and Vitest/Node test harnesses.
 *
 * Reuses:
 *   - Canonical `aquarius.rv32ima-ir.v1` 41,667-junction levelized NAND IR + AQ-8R latches
 *   - R02 exact FP32 Pass H (57.585 b/p 5D) & Pass D (16 b/p 3D) particle codecs + M1 transform
 *   - R03 Theorem A13 addressed-path `ParticleMemory` (demand pages + 16->32->64 MiB grow + erasure accounting)
 *   - R04 `ParticleRv32Machine` single authoritative coordinate state
 *   - Exact canonical SHA-256 checkpoint hashing byte-identical to `boot_linux.c`
 *
 * Strict Backend Honesty Rule:
 *   - Never labels CPU FP32 particle execution or CPU IR reference execution as GPU (`webgpu`).
 *   - Distinguishes compute backend (`webgpu-wgsl` ONLY when a live GPUDevice RV32 compute driver
 *     executes GPU storage buffers vs `cpu-fp32-particle` vs `cpu-ir-reference`) from canvas
 *     rendering backend (`webgpu` / `webgl2` / `none`).
 */

import { configureAquariusBootDtb } from './bootMemory.ts';
import {
  computeBrowserCanonicalStateSha256,
  sha256HexBytes,
} from './browserSha256.ts';
import {
  createBrowserGrayStrideTransform,
  createBrowserPassDWordCodec,
  createBrowserPassHWordCodec,
  parseGeometryFixturesFromBuffers,
  type BrowserGeometryFixtures,
  type BrowserParticleWordCodec,
  type GeometryTablesManifest,
} from './browserGeometryCodec.ts';
import {
  createWebGpuRv32Driver,
  packA0ScheduleForWgsl,
  parseA0ScheduleBinary,
  probeWebGpuRv32Capabilities,
  WebGpuUnifiedRuntimeInstance,
  type PackedA0WgslSchedule,
  type ParsedA0Schedule,
  type WebGpuAdaptiveOperatingPoint,
  type WebGpuOccupancyComparisonEntry,
  type WebGpuOperatingPointComparison,
  type WebGpuRv32ProbeResult,
  type WebGpuScheduleComparisonEntry,
  type WebGpuScheduleMode,
} from './webgpuRv32Driver.ts';
import {
  AdaptiveTelemetryTracker,
  AllocationBudgetLedger,
  JobCancelledError,
  JobQueueBackpressureError,
  MidpointCapacityController,
  ProgressivePrewarmScheduler,
  RuntimeJobQueue,
  computeDensityAccounting,
  estimateWebGpuWorkerPrivateBytes,
  matchScopedDeviceRv32Receipt,
  measureWebGpuInstanceBuffers,
  planPrimaryLatencyStrategy,
  resolveDeviceResourceEnvelope,
  selectThroughputOptimumFromSamples,
  selectWorkloadOperatingPlan,
  type AllocationLedgerSnapshot,
  type CapacityTelemetrySnapshot,
  type CeilingProvenanceBasis,
  type DensityAccountingSummary,
  type DeviceMemoryBudgetSource,
  type DeviceResourceEnvelope,
  type EngineBufferFootprintBreakdown,
  type JobPriority,
  type PerformanceOperatingPoint,
  type PrimaryLatencyPlan,
  type RuntimeJobQueueStats,
  type RuntimeQueueJobRecord,
  type ThermalPressureState,
  type WebGpuInstanceBufferSizes,
  type WorkloadKind,
  type WorkloadOperatingPlan,
} from './runtimePerformanceCore.ts';
import {
  auditStackedCompositionEligibility,
  type StackedEligibilityAudit,
} from './commutationRegistry.ts';
import {
  STACKED_ABI_VERSION,
  STACKED_DEFAULT_CRT_STEPS,
  STACKED_DESC_BYTES,
  STACKED_INPUT_BYTES_PER_ELEMENT,
  STACKED_OUTPUT_BYTES_PER_ELEMENT,
  STACKED_PHASE_CHANNELS,
  buildStackedFullPayload,
  computeStackedOutputDigest64,
  normalizeCrtStepsBigInt,
  unpackStackedElementOutputV2,
  verifyStackedOutputsAgainstIndependentOracle,
  type ResidentStackedCapacityConfig,
  type ResidentStackedCapacityResult,
  type StackedDecodedElementOutputV2,
  type StackedExecutionMode,
} from './stackedCapacityAbi.ts';
import { WebGpuStackedCapacityExecutor } from './webgpuStackedExecutor.ts';

export {
  AdaptiveTelemetryTracker,
  AllocationBudgetLedger,
  JobCancelledError,
  JobQueueBackpressureError,
  MidpointCapacityController,
  ProgressivePrewarmScheduler,
  RuntimeJobQueue,
  computeDensityAccounting,
  createBrowserGrayStrideTransform,
  createWebGpuRv32Driver,
  estimateWebGpuWorkerPrivateBytes,
  matchScopedDeviceRv32Receipt,
  measureWebGpuInstanceBuffers,
  packA0ScheduleForWgsl,
  parseA0ScheduleBinary,
  planPrimaryLatencyStrategy,
  probeWebGpuRv32Capabilities,
  resolveDeviceResourceEnvelope,
  selectThroughputOptimumFromSamples,
  selectWorkloadOperatingPlan,
  WebGpuStackedCapacityExecutor,
  WebGpuUnifiedRuntimeInstance,
  auditStackedCompositionEligibility,
  buildStackedFullPayload,
  computeStackedOutputDigest64,
  normalizeCrtStepsBigInt,
  unpackStackedElementOutputV2,
  verifyStackedOutputsAgainstIndependentOracle,
  STACKED_ABI_VERSION,
  STACKED_DEFAULT_CRT_STEPS,
  STACKED_DESC_BYTES,
  STACKED_INPUT_BYTES_PER_ELEMENT,
  STACKED_OUTPUT_BYTES_PER_ELEMENT,
  STACKED_PHASE_CHANNELS,
  type AllocationLedgerSnapshot,
  type ResidentStackedCapacityConfig,
  type ResidentStackedCapacityResult,
  type StackedDecodedElementOutputV2,
  type StackedEligibilityAudit,
  type StackedExecutionMode,
  type CapacityTelemetrySnapshot,
  type CeilingProvenanceBasis,
  type DensityAccountingSummary,
  type DeviceMemoryBudgetSource,
  type DeviceResourceEnvelope,
  type EngineBufferFootprintBreakdown,
  type JobPriority,
  type PackedA0WgslSchedule,
  type ParsedA0Schedule,
  type PerformanceOperatingPoint,
  type PrimaryLatencyPlan,
  type RuntimeJobQueueStats,
  type RuntimeQueueJobRecord,
  type ThermalPressureState,
  type WebGpuAdaptiveOperatingPoint,
  type WebGpuInstanceBufferSizes,
  type WebGpuOccupancyComparisonEntry,
  type WebGpuOperatingPointComparison,
  type WebGpuRv32ProbeResult,
  type WebGpuScheduleComparisonEntry,
  type WebGpuScheduleMode,
  type WorkloadKind,
  type WorkloadOperatingPlan,
};

export type MaybePromise<T> = T | Promise<T>;

export const AQUARIUS_RUNTIME_CONTRACT_VERSION = 'aquarius.runtime.v1' as const;
export const RV32_IR_SCHEMA = 'aquarius.rv32ima-ir.v1' as const;

export const RV32_RAM_BASE = 0x80000000;
export const RV32_UART_BASE = 0x10000000;
export const RV32_CLINT_BASE = 0x11000000;
export const RV32_SYSCON_ADDR = 0x11100000;

const MSTATUS_MIE_BIT = 1 << 3;
const MSTATUS_MPIE_BIT = 1 << 7;
const MSTATUS_MPP_MASK = 3 << 11;
const MIP_MSIP_BIT = 1 << 3;
const MIP_MTIP_BIT = 1 << 7;
const MIP_MEIP_BIT = 1 << 11;

export type RuntimeMode =
  | 'coordinate'
  | 'packed-coordinate-roundtrip'
  | 'bit-sliced-reference'
  | 'exact-float-reference';

export type ComputeBackendKind =
  | 'webgpu-wgsl'
  | 'cpu-fp32-particle'
  | 'cpu-ir-reference';

export type RenderBackendHint = 'webgpu' | 'webgl2' | 'none';

export type BufferOwnership = 'gpu-device-buffer' | 'host-typed-array';

export type BootPhase =
  | 'fetch'
  | 'compile'
  | 'allocate'
  | 'load'
  | 'reset'
  | 'guest-execution-to-prompt'
  | 'interactive';

export type ErasureMode = 'reversible-log' | 'discard-labeled';

export interface IrBlobMeta {
  bytes: number;
  sha256: string;
  format: string;
  count: number;
}

export interface IrPhaseLevels {
  num_gates: number;
  num_levels: number;
  max_level_width: number;
  levels: [number, number][];
}

export interface IrLevelsFile {
  comb_fetch: IrPhaseLevels;
  comb_pre: IrPhaseLevels;
  comb_post: IrPhaseLevels;
}

export interface IrFieldSlice {
  latch_offset: number;
  width: number;
  shift_left?: number;
}

export interface Rv32CanonicalIrManifest {
  schema: string;
  isa: string;
  source_commit: string;
  external_wires: {
    const0: number;
    const1: number;
    phi1: number;
    phi2: number;
    instr_base: number;
    instr_width: number;
    mem_in_base: number;
    mem_in_width: number;
    meip: number;
    count: number;
  };
  counts: {
    total_signals: number;
    total_core_junctions: number;
    total_latches: number;
    latch_junctions: number;
    combinational_junctions: number;
    comb_fetch: number;
    comb_pre: number;
    comb_post: number;
    dag_depth: number;
    core_structural_evals_per_cycle: number;
    core_relax_evals_per_cycle: number;
    blocks: Record<string, number>;
  };
  memory: {
    scheme: string;
    ram_base: number;
    ram_addr_bits: number;
    ram_bytes: number;
    ram_words: number;
    ram_mb: number;
    tree_junctions: number;
    total_ram_junctions: number;
    evals_per_word_read: number;
    mmio: {
      uart: { base: number; size: number };
      clint: { base: number; size: number };
      syscon: { base: number; size: number };
    };
  };
  bus_io: {
    need_fetch: number;
    mem_read_ram: number;
    mem_read_uart: number;
    mem_write_ram: number;
    mem_write_uart: number;
    mem_write_syscon: number;
    mem_size: [number, number];
    mem_addr: number[];
    mem_wdata: number[];
    m_active: number;
  };
  arch_state: {
    regs: IrFieldSlice;
    pc: IrFieldSlice;
    priv: IrFieldSlice;
    wfi: IrFieldSlice;
    mstatus: { mie: IrFieldSlice; mpie: IrFieldSlice; mpp: IrFieldSlice };
    mie: { msie: IrFieldSlice; mtie: IrFieldSlice; meie: IrFieldSlice };
    mtvec: { base: IrFieldSlice; mode: IrFieldSlice };
    mcounteren: IrFieldSlice;
    mcountinhibit: { cy: IrFieldSlice; ir: IrFieldSlice };
    mscratch: IrFieldSlice;
    mepc: IrFieldSlice;
    mcause: IrFieldSlice;
    mtval: IrFieldSlice;
    mcycle: IrFieldSlice;
    minstret: IrFieldSlice;
    mtime: IrFieldSlice;
    mtimecmp: IrFieldSlice;
    msip: IrFieldSlice;
    lr_valid: IrFieldSlice;
    lr_addr: IrFieldSlice;
  };
  blobs: Record<string, IrBlobMeta>;
  levels_sha256?: string;
}

export interface LoadedRv32Ir {
  manifest: Rv32CanonicalIrManifest;
  levels: IrLevelsFile;
  gatesFetch: Uint16Array;
  gatesPre: Uint16Array;
  gatesPost: Uint16Array;
  latches: Uint16Array;
}

export interface Rv32ArchState {
  x: Uint32Array;
  pc: number;
  priv: number;
  wfi: number;
  mstatus: number;
  mie: number;
  mtvec: number;
  mcounteren: number;
  mcountinhibit: number;
  mscratch: number;
  mepc: number;
  mcause: number;
  mtval: number;
  mcycle: bigint;
  minstret: bigint;
  mtime: bigint;
  mtimecmp: bigint;
  msip: number;
  lr_valid: number;
  lr_addr: number;
  ext_meip: number;
  uart_rx_valid: number;
  uart_rx_byte: number;
  uart_tx_valid: number;
  uart_tx_byte: number;
  syscon_val: number;
  syscon_written: number;
}

export interface RuntimeBudget {
  maxInstructions?: number;
  maxCycles?: number;
  maxWallMs?: number;
  stopAtPrompt?: boolean;
  stopOnSyscon?: boolean;
  batchSize?: number;
}

export interface AdvanceResult {
  instructions: number;
  cycles: number;
  elapsedMs: number;
  uartTxBytes: Uint8Array;
  sysconWritten: boolean;
  sysconVal: number;
  cancelled: boolean;
}

export interface BrowserAssetLoader {
  loadBytes(relativePath: string): Promise<Uint8Array>;
  loadJson<T = unknown>(relativePath: string): Promise<T>;
}

export interface A0ScheduleManifestSummary {
  schema?: string;
  lut5_wavefront?: {
    total_ops: number;
    total_levels: number;
    total_tg_barriers: number;
    compact_wires: number;
    file?: string;
    sha256?: string;
  };
  lut3_lop3_wavefront?: {
    total_ops: number;
    total_levels: number;
    total_tg_barriers: number;
    compact_wires: number;
    file?: string;
    sha256?: string;
  };
}

export interface PreloadedA0Schedules {
  lut5Bytes?: Uint8Array;
  lut3Bytes?: Uint8Array;
  manifest?: A0ScheduleManifestSummary;
}

export interface PreloadedRuntimeAssets {
  ir: LoadedRv32Ir;
  geometry: BrowserGeometryFixtures;
  a0Schedules?: PreloadedA0Schedules;
  bootImage?: Uint8Array;
  bootDtb?: Uint8Array;
  fetchMs?: number;
}

export interface RuntimeScheduleTelemetry {
  readonly scheduleMode: 'a0-lut5' | 'a0-lut3' | 'levelized-nand';
  readonly combOpsPerCycle: number;
  readonly combLevelsPerCycle: number;
  readonly combBarriersPerCycle: number;
  readonly baselineRawBarriers: 503;
  readonly barrierReductionVs503: number;
  readonly workgroupSize: number;
  readonly workgroupSramBytes: number;
  readonly zeroAtomicSram: boolean;
  readonly isSoftwareFallback: boolean;
  readonly measurementClass: 'hardware-webgpu' | 'software-fallback-webgpu' | 'cpu-reference';
  readonly warmBufferReuseHits: number;
  readonly warmBufferAllocations: number;
}

export interface BrowserRuntimeDeviceSpec {
  /** Requested substrate; `auto` uses registered WebGPU RV32 driver when active, else verified CPU FP32 particle. */
  backend?: 'auto' | 'webgpu' | 'cpu-particle' | 'cpu-reference';
  codecFamily?: 'pass_h' | 'pass_d';
  workloadKind?: WorkloadKind;
  mode?: RuntimeMode;
  /** WebGPU contracted schedule selection (`auto` prefers `a0-lut5` -> `a0-lut3` -> `levelized-nand`). */
  scheduleMode?: 'auto' | 'a0-lut5' | 'a0-lut3' | 'levelized-nand';
  /** Optional A0 compiled schedules (overrides `preloadedAssets.a0Schedules`). */
  a0Schedules?: PreloadedA0Schedules;
  /** Optional WebGPU workgroup occupancy override for A0 kernels (`32 | 64 | 128 | 256`, default adaptive `64`). */
  webgpuWorkgroupSize?: 32 | 64 | 128 | 256;
  baseUrl?: string;
  assetLoader?: BrowserAssetLoader;
  preloadedAssets?: PreloadedRuntimeAssets;
  verifyIrHashes?: boolean;
  gpuDevice?: unknown;
  renderBackendHint?: RenderBackendHint;
  /** Explicitly permit software/fallback WebGPU adapters (e.g. SwiftShader in headless CI). */
  allowSoftwareWebGpu?: boolean;
  /** Optional fallback adapter flag when passing an injected `gpuDevice`. */
  isFallbackAdapter?: boolean;
  /** Optional display name when passing an injected `gpuDevice`. */
  webgpuDeviceName?: string;
  /** Optional initial GPU-private page pool size (default adaptive up to 2048 pages, auto-grows). */
  webgpuPoolPages?: number;
  /** Optional custom WGSL overrides for testing or alternate shaders. */
  wgslSources?: { passH?: string; passD?: string; a0PassH?: string; a0PassD?: string; m1?: string };
}

export interface RuntimePolicy {
  erasureMode?: ErasureMode;
  defaultGuestRamBytes?: number;
  maxGuestRamBytes?: number;
  maxIndependentEngines?: number;
  stepBudgetMs?: number;
  allowFallback?: boolean;
  allowLabeledRestore?: boolean;
  maxQueueDepth?: number;
  backpressureMode?: 'reject' | 'await';
  /** Explicit worker prewarm override; when omitted, defaults to midpoint progressive prewarm off boot path. */
  prewarmWorkers?: number;
  /** Default `'midpoint-elastic'` (~half validated useful capacity warm + elastic load scaling); `'lowline'` is opt-in. */
  operatingPoint?: PerformanceOperatingPoint;
  /** Run midpoint prewarm asynchronously off the critical boot path (default true when prewarmWorkers is omitted). */
  progressivePrewarm?: boolean;
  /** Optional explicit total resident budget override in bytes (`null` uses device envelope / labeled bootstrap). */
  callerBudgetBytes?: number;
}

export interface MachineSpec {
  isa: 'rv32ima' | 'aq8r' | 'fib200' | 'm1-gray-stride';
  independentEngines?: number;
  intraMachineWorkgroups?: number;
  pageWords?: number;
}

export interface BootPhaseTimings {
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
}

export interface BrowserMemoryCapacityAccounting {
  packingMode: 'full-state-56bit-7byte' | 'full-state-48bit-6byte' | 'word32-legacy';
  usableGuestPayloadBitsPerParticle: number;
  usableGuestPayloadBytesPerParticle: number;
  particlesPerPage: number;
  bytesPerParticleRecord: number;
  coordinateBytes: number;
  phaseStepStateBytes: number;
  allocatedPoolBytes: number;
  pageTableBytes: number;
  coreStateBytes: number;
  scratchAndIoBytes: number;
  retentionAncillaBytes: number;
  sharedTableBytes: number;
  totalCommittedDeviceBytes: number;
  totalAllocatedDeviceBytes: number;
  physicalBudgetBytes: number;
  physicalBudgetUtilization: number;
}

export interface RuntimeMemoryReport {
  requestedGuestBytes: number;
  committedGuestBytes: number;
  availableGuestBytes: number;
  guestMeminfoTotalKb: number | null;
  guestMeminfoAvailableKb: number | null;
  addrBits: number;
  allocatedPages: number;
  dirtyPages: number;
  allocatedParticles: number;
  particlesPerPage?: number;
  packingMode?: string;
  bitsPerParticle: number;
  usableIntegerBitsPerParticle: number;
  usableGuestPayloadBitsPerParticle?: number;
  usableGuestPayloadBytesPerParticle?: number;
  effectiveParticlesPerWord32?: number;
  logicalEncodedBits: number;
  logicalRamJunctions: bigint;
  evalsPerWordRead: bigint;
  measuredResidentHostBytes: number;
  measuredGpuBufferBytes: number;
  allocatedGpuPoolBytes?: number;
  sharedTableBytes: number;
  erasureMode: ErasureMode;
  retainedAncillaBits: bigint;
  discardedBits: bigint;
  bandwidthBytesPerSec: number | null;
  accounting?: BrowserMemoryCapacityAccounting;
}

export interface RuntimeErrorMargin {
  minSafetyMargin: number;
  marginPsi: number;
  marginLam: number;
  marginShell: number;
  observedErrors: number;
}

export interface BrowserBackendReport {
  /** Authoritative compute backend actually executing RV32 transitions. */
  computeBackend: ComputeBackendKind;
  /** True ONLY when actual RV32 compute runs on GPU buffers (never true for CPU FP32 or reference). */
  isGpuCompute: boolean;
  /** Separate rendering context hint (WebGPU or WebGL2 canvas, never conflated with compute). */
  renderBackendHint: RenderBackendHint;
  /** Human-readable accurate label obeying BUILD.md backend truth rules. */
  label: string;
  deviceName: string;
  actualMode: RuntimeMode;
  bufferOwnership: BufferOwnership;
  fallbackReason: string | null;
}

export interface StateSha256Freshness {
  /** Last computed canonical state SHA-256 hex digest, or `null` before first hash on this instance. */
  readonly sha256: string | null;
  /** True iff no architectural, UART RX, or guest RAM mutation has occurred since `sha256` was computed. */
  readonly isFresh: boolean;
  /** Retired guest instruction cursor at which `sha256` was computed (`null` before first hash). */
  readonly computedAtInstructions: bigint | null;
  /** Current retired guest instruction cursor on this instance. */
  readonly currentInstructions: bigint;
  /** Monotonic per-instance mutation epoch (incremented on every state/RAM/memory-size mutation). */
  readonly mutationEpoch: number;
  /** Mutation epoch at which `sha256` was computed (`null` before first hash). */
  readonly computedAtEpoch: number | null;
}

export interface RuntimeObservation {
  contractVersion: typeof AQUARIUS_RUNTIME_CONTRACT_VERSION;
  adapter: string;
  backend: ComputeBackendKind;
  isGpuCompute: boolean;
  renderBackendHint: RenderBackendHint;
  deviceName: string;
  actualMode: RuntimeMode;
  bufferOwnership: BufferOwnership;
  bootPhase: BootPhase;
  coldBootDefault: true;
  promptReached: boolean;
  fallbackReason: string | null;
  allocation: {
    isa: MachineSpec['isa'];
    independentEngines: number;
    intraMachineWorkgroups: number;
  };
  counts: {
    coreLogicalJunctions: number;
    ramLogicalJunctions: bigint;
    totalLogicalJunctions: bigint;
    dagCriticalPathLevels: number;
    instructions: bigint;
    cycles: bigint;
    coreStructuralEvals: bigint;
    coreRelaxEvals: bigint;
    ramJunctionEvals: bigint;
    coreAllocatedParticles: number;
    totalAllocatedParticles: number;
    particleEncodeOps: bigint;
    particleDecodeOps: bigint;
    particleRoundtripOps: bigint;
    totalParticleOps: bigint;
    coreDiscardedBits: bigint;
  };
  memory: RuntimeMemoryReport;
  timings: BootPhaseTimings & {
    totalExecMs: number;
  };
  errorMargin: RuntimeErrorMargin;
  sampleCoords: Float32Array | null;
  stateSha256Status?: StateSha256Freshness;
  schedule?: RuntimeScheduleTelemetry;
  operatingPolicy?: {
    policy: 'peak-sustained-useful-throughput';
    workloadKind: WorkloadKind;
    chosenProfileId: string;
    codecFamily: 'pass_h' | 'pass_d';
    economicKneeEngines: number;
    throughputOptimumEngines: number;
    warmPoolWorkers: number;
    idleBackgroundLoops: 0;
    fakeSeedWorkItems: 0;
    densitySelectionReason: string;
    queueStats: RuntimeJobQueueStats;
    capacityTelemetry?: CapacityTelemetrySnapshot;
  };
}

export interface RuntimeWorkloadRequest {
  kind:
    | 'uart-shell-command'
    | 'rv32-advance'
    | 'm1-composed-gray-stride'
    | 'composed-capacity-workload'
    | 'independent-batch';
  command?: string;
  budget?: RuntimeBudget;
  promptPattern?: RegExp;
  m1LogicalStride?: number;
  m1Inputs?: Uint32Array;
  fibWordGroups32?: number;
  fibTicks?: number;
  residentGpuConfig?: ResidentStackedCapacityConfig;
  batchCommands?: string[];
  rv32Programs?: Array<{
    id: string;
    programBytes: Uint8Array;
    entryPc?: number;
    maxInstructions: number;
    expectedX10?: number;
  }>;
}

export interface RuntimeWorkloadResult {
  kind: RuntimeWorkloadRequest['kind'];
  elapsedMs: number;
  syncMs: number;
  instructions: number;
  cycles: number;
  uartOutput?: string;
  m1Outputs?: Uint32Array;
  stackedOutputs?: Uint32Array;
  residentStackedCapacity?: ResidentStackedCapacityResult;
  batchOutputs?: Array<{ index: number; command: string; output: string; elapsedMs: number }>;
  rv32BatchOutputs?: Array<{
    id: string;
    engineIndex: number;
    x10: number;
    instructions: number;
    cycles: number;
    elapsedMs: number;
    matchedExpectation: boolean;
    stateSha256: string;
  }>;
  stateSha256?: string;
}

export interface AuthoritativeCoreParticleExport {
  readonly codecFamily: 'pass_h' | 'pass_d';
  readonly actualMode: RuntimeMode;
  readonly computeBackend: ComputeBackendKind;
  readonly isGpuCompute: boolean;
  readonly floatsPerWord: number;
  readonly wordCount: number;
  readonly coreWords32: Uint32Array;
  readonly coreCoords: Float32Array;
  readonly coreWordSteps: Uint32Array;
  readonly instructions: bigint;
  readonly cycles: bigint;
  readonly pc: number;
  readonly x10: number;
  readonly stateMutationSeq: number;
  readonly codec: BrowserParticleWordCodec | null;
}

export interface BrowserAquariusEngineInstance {
  readonly contractVersion: typeof AQUARIUS_RUNTIME_CONTRACT_VERSION;
  allocate(
    machineSpec: MachineSpec,
    memoryBytes: number
  ): MaybePromise<{
    allocatedEngines: number;
    guestRamBytes: number;
    addrBits: number;
    allocateMs: number;
  }>;
  loadKernel(
    image: Uint8Array,
    dtb: Uint8Array,
    fetchMs?: number
  ): MaybePromise<{
    entryPc: number;
    dtbPa: number;
    loadMs: number;
  }>;
  resetCold(entryPc?: number): MaybePromise<void>;
  advance(budget: RuntimeBudget): MaybePromise<AdvanceResult>;
  submit(workload: RuntimeWorkloadRequest): Promise<RuntimeWorkloadResult>;
  readUart(): MaybePromise<Uint8Array>;
  writeUart(bytes: Uint8Array | string): MaybePromise<void>;
  readMemory(physAddr: number, length: number): MaybePromise<Uint8Array>;
  writeMemory(physAddr: number, data: Uint8Array): MaybePromise<void>;
  growMemory(
    newGuestBytes: number
  ): MaybePromise<{ oldBytes: number; newBytes: number; addrBits: number }>;
  snapshot(): MaybePromise<Rv32ArchState>;
  computeStateSha256(): MaybePromise<string>;
  getStateSha256Status?(): StateSha256Freshness;
  observe(): RuntimeObservation;
  exportAuthoritativeCoreParticles(): MaybePromise<AuthoritativeCoreParticleExport>;
  enqueueWorkload?(
    workload: RuntimeWorkloadRequest,
    opts?: { id?: string; priority?: JobPriority; signal?: AbortSignal }
  ): Promise<{ jobId: string; ticket: Promise<RuntimeQueueJobRecord<RuntimeWorkloadResult>> }>;
  getJobQueueStats?(): RuntimeJobQueueStats;
  getOperatingPlan?(workloadKind?: WorkloadKind, queuedJobs?: number): WorkloadOperatingPlan;
  getCapacityTelemetry?(): CapacityTelemetrySnapshot;
  setOperatingPoint?(point: PerformanceOperatingPoint): MaybePromise<CapacityTelemetrySnapshot>;
  setThermalState?(thermalState: ThermalPressureState): MaybePromise<CapacityTelemetrySnapshot>;
  reclaimIdleWorkers?(opts?: { idlePressure?: boolean }): MaybePromise<{
    reclaimed: number;
    remainingWarmWorkers: number;
    snapshot: CapacityTelemetrySnapshot;
  }>;
  cancel(): void;
  dispose(): MaybePromise<void>;
}

export interface SyncBrowserAquariusEngineInstance extends BrowserAquariusEngineInstance {
  allocate(
    machineSpec: MachineSpec,
    memoryBytes: number
  ): {
    allocatedEngines: number;
    guestRamBytes: number;
    addrBits: number;
    allocateMs: number;
  };
  loadKernel(
    image: Uint8Array,
    dtb: Uint8Array,
    fetchMs?: number
  ): {
    entryPc: number;
    dtbPa: number;
    loadMs: number;
  };
  resetCold(entryPc?: number): void;
  advance(budget: RuntimeBudget): AdvanceResult;
  readUart(): Uint8Array;
  writeUart(bytes: Uint8Array | string): void;
  readMemory(physAddr: number, length: number): Uint8Array;
  writeMemory(physAddr: number, data: Uint8Array): void;
  growMemory(newGuestBytes: number): { oldBytes: number; newBytes: number; addrBits: number };
  snapshot(): Rv32ArchState;
  computeStateSha256(): string;
  getStateSha256Status(): StateSha256Freshness;
  observe(): RuntimeObservation;
  exportAuthoritativeCoreParticles(): AuthoritativeCoreParticleExport;
  cancel(): void;
  dispose(): void;
}

export interface BrowserGpuRv32Driver {
  readonly name: string;
  readonly backend: 'webgpu-wgsl';
  readonly deviceName: string;
  readonly bufferOwnership: 'gpu-device-buffer';
  isSupported(device: BrowserRuntimeDeviceSpec): MaybePromise<boolean>;
  probeReason?(device: BrowserRuntimeDeviceSpec): string | null;
  createInstance(
    device: BrowserRuntimeDeviceSpec,
    policy: Required<RuntimePolicy>,
    ir: LoadedRv32Ir,
    geometry: BrowserGeometryFixtures,
    compileMs: number
  ): Promise<BrowserAquariusEngineInstance> | BrowserAquariusEngineInstance;
}

const registeredBrowserGpuDrivers: BrowserGpuRv32Driver[] = [];

export function registerBrowserGpuRv32Driver(driver: BrowserGpuRv32Driver): void {
  const idx = registeredBrowserGpuDrivers.findIndex((d) => d.name === driver.name);
  if (idx >= 0) registeredBrowserGpuDrivers[idx] = driver;
  else registeredBrowserGpuDrivers.push(driver);
}

export function listRegisteredBrowserGpuDrivers(): readonly BrowserGpuRv32Driver[] {
  return registeredBrowserGpuDrivers;
}

// ============================================================================
// Asset Loading & Offline Cache
// ============================================================================

export function createFetchAssetLoader(baseUrl = '/runtime/fixtures'): BrowserAssetLoader {
  const prefix = baseUrl.replace(/\/+$/, '');
  return {
    async loadBytes(relativePath: string): Promise<Uint8Array> {
      const clean = relativePath.replace(/^\/+/, '');
      const res = await fetch(`${prefix}/${clean}`);
      if (!res.ok) {
        throw new Error(`Failed to fetch runtime asset ${prefix}/${clean} (HTTP ${res.status})`);
      }
      return new Uint8Array(await res.arrayBuffer());
    },
    async loadJson<T = unknown>(relativePath: string): Promise<T> {
      const clean = relativePath.replace(/^\/+/, '');
      const res = await fetch(`${prefix}/${clean}`);
      if (!res.ok) {
        throw new Error(`Failed to fetch runtime JSON ${prefix}/${clean} (HTTP ${res.status})`);
      }
      return (await res.json()) as T;
    },
  };
}

function toUint16Copy(bytes: Uint8Array): Uint16Array {
  const ab = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(ab).set(bytes);
  return new Uint16Array(ab);
}

export function parseCanonicalIrFromBuffers(
  blobs: {
    manifest: Rv32CanonicalIrManifest;
    levelsBytes: Uint8Array;
    gatesFetch: Uint8Array;
    gatesPre: Uint8Array;
    gatesPost: Uint8Array;
    latches: Uint8Array;
  },
  verifyHashes = true
): LoadedRv32Ir {
  const manifest = blobs.manifest;
  if (manifest.schema !== RV32_IR_SCHEMA) {
    throw new Error(`Unsupported RV32 IR schema: ${manifest.schema}`);
  }
  if (verifyHashes && manifest.levels_sha256) {
    const h = sha256HexBytes(blobs.levelsBytes);
    if (h !== manifest.levels_sha256) {
      throw new Error(`levels.json SHA-256 mismatch: expected ${manifest.levels_sha256}, got ${h}`);
    }
  }
  const levels = JSON.parse(new TextDecoder().decode(blobs.levelsBytes)) as IrLevelsFile;

  const checkBin = (name: string, bytes: Uint8Array): Uint16Array => {
    const meta = manifest.blobs[name];
    if (!meta) throw new Error(`Missing blob metadata for ${name}`);
    if (bytes.byteLength !== meta.bytes) {
      throw new Error(`${name} byte length mismatch: expected ${meta.bytes}, got ${bytes.byteLength}`);
    }
    if (verifyHashes) {
      const h = sha256HexBytes(bytes);
      if (h !== meta.sha256) {
        throw new Error(`${name} SHA-256 mismatch: expected ${meta.sha256}, got ${h}`);
      }
    }
    return toUint16Copy(bytes);
  };

  return {
    manifest,
    levels,
    gatesFetch: checkBin('gates_fetch.bin', blobs.gatesFetch),
    gatesPre: checkBin('gates_pre.bin', blobs.gatesPre),
    gatesPost: checkBin('gates_post.bin', blobs.gatesPost),
    latches: checkBin('latches.bin', blobs.latches),
  };
}

export async function loadRuntimeFixturesViaLoader(
  loader: BrowserAssetLoader,
  opts?: { verifyIrHashes?: boolean; includeBootAssets?: boolean; includeA0Schedules?: boolean }
): Promise<PreloadedRuntimeAssets> {
  const t0 = performance.now();
  const [
    irManifest,
    levelsBytes,
    gatesFetch,
    gatesPre,
    gatesPost,
    latches,
    geomManifest,
    passDSigPsi,
    passDSigLam,
    passDTabThF2,
    passDTabPsiTF2,
    passHTabTh,
    passHTabPsi,
  ] = await Promise.all([
    loader.loadJson<Rv32CanonicalIrManifest>('rv32-ir/manifest.json'),
    loader.loadBytes('rv32-ir/levels.json'),
    loader.loadBytes('rv32-ir/gates_fetch.bin'),
    loader.loadBytes('rv32-ir/gates_pre.bin'),
    loader.loadBytes('rv32-ir/gates_post.bin'),
    loader.loadBytes('rv32-ir/latches.bin'),
    loader.loadJson<GeometryTablesManifest>('geometry/tables_manifest.json'),
    loader.loadBytes('geometry/pass_d_sig_psi.bin'),
    loader.loadBytes('geometry/pass_d_sig_lam.bin'),
    loader.loadBytes('geometry/pass_d_tab_th_f2.bin'),
    loader.loadBytes('geometry/pass_d_tab_psi_t_f2.bin'),
    loader.loadBytes('geometry/pass_h_tab_th.bin'),
    loader.loadBytes('geometry/pass_h_tab_psi.bin'),
  ]);

  const verify = opts?.verifyIrHashes ?? true;
  const ir = parseCanonicalIrFromBuffers(
    { manifest: irManifest, levelsBytes, gatesFetch, gatesPre, gatesPost, latches },
    verify
  );
  const geometry = parseGeometryFixturesFromBuffers({
    manifest: geomManifest,
    passDSigPsi,
    passDSigLam,
    passDTabThF2,
    passDTabPsiTF2,
    passHTabTh,
    passHTabPsi,
  });

  // Gracefully load compiled gpu-optimization A0 LUT5 & LUT3 schedules when present
  let a0Schedules: PreloadedA0Schedules | undefined;
  if (opts?.includeA0Schedules !== false) {
    const tryBytes = async (rel: string): Promise<Uint8Array | undefined> => {
      try {
        return await loader.loadBytes(rel);
      } catch {
        return undefined;
      }
    };
    const tryJson = async <T>(rel: string): Promise<T | undefined> => {
      try {
        return await loader.loadJson<T>(rel);
      } catch {
        return undefined;
      }
    };
    const [a0Manifest, lut5Bytes, lut3Bytes] = await Promise.all([
      tryJson<A0ScheduleManifestSummary>('a0-schedule/a0_schedule_manifest.json'),
      tryBytes('a0-schedule/a0_lut5_schedule.bin'),
      tryBytes('a0-schedule/a0_lut3_schedule.bin'),
    ]);
    if (verify && a0Manifest) {
      if (lut5Bytes && a0Manifest.lut5_wavefront?.sha256) {
        const h5 = sha256HexBytes(lut5Bytes);
        if (h5 !== a0Manifest.lut5_wavefront.sha256) {
          throw new Error(
            `a0_lut5_schedule.bin SHA-256 mismatch: expected ${a0Manifest.lut5_wavefront.sha256}, got ${h5}`
          );
        }
      }
      if (lut3Bytes && a0Manifest.lut3_lop3_wavefront?.sha256) {
        const h3 = sha256HexBytes(lut3Bytes);
        if (h3 !== a0Manifest.lut3_lop3_wavefront.sha256) {
          throw new Error(
            `a0_lut3_schedule.bin SHA-256 mismatch: expected ${a0Manifest.lut3_lop3_wavefront.sha256}, got ${h3}`
          );
        }
      }
    }
    if (lut5Bytes || lut3Bytes) {
      a0Schedules = { lut5Bytes, lut3Bytes, manifest: a0Manifest };
    }
  }

  let bootImage: Uint8Array | undefined;
  let bootDtb: Uint8Array | undefined;
  if (opts?.includeBootAssets) {
    [bootImage, bootDtb] = await Promise.all([
      loader.loadBytes('boot/Image'),
      loader.loadBytes('boot/aquarius_16mb.dtb'),
    ]);
  }

  return {
    ir,
    geometry,
    a0Schedules,
    bootImage,
    bootDtb,
    fetchMs: performance.now() - t0,
  };
}

// ============================================================================
// Accurate Backend Capability Probing (NEVER mislabels CPU/reference as GPU!)
// ============================================================================

export async function probeBrowserRenderBackendHint(): Promise<RenderBackendHint> {
  if (typeof navigator !== 'undefined' && (navigator as Navigator & { gpu?: { requestAdapter?: (o?: unknown) => Promise<unknown> } }).gpu?.requestAdapter) {
    try {
      const gpu = (navigator as Navigator & { gpu: { requestAdapter: (o?: unknown) => Promise<{ isFallbackAdapter?: boolean } | null> } }).gpu;
      const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (adapter && !adapter.isFallbackAdapter) return 'webgpu';
    } catch {
      // fall through
    }
  }
  if (typeof document !== 'undefined') {
    try {
      if (document.createElement('canvas').getContext('webgl2')) return 'webgl2';
    } catch {
      // fall through
    }
  }
  return 'none';
}

export async function probeBrowserComputeBackend(
  device: BrowserRuntimeDeviceSpec = {}
): Promise<BrowserBackendReport> {
  const pref = device.backend ?? 'auto';
  const mode: RuntimeMode =
    device.mode ?? (pref === 'cpu-reference' ? 'bit-sliced-reference' : 'coordinate');
  const renderHint = device.renderBackendHint ?? (await probeBrowserRenderBackendHint());

  // 1. Only report GPU compute when an actual registered WebGPU RV32 driver supports this device
  let gpuProbeDetail: string | null = null;
  if (pref === 'auto' || pref === 'webgpu') {
    for (const drv of registeredBrowserGpuDrivers) {
      let supported = false;
      try {
        supported = await drv.isSupported(device);
      } catch (err) {
        gpuProbeDetail = err instanceof Error ? err.message : String(err);
        supported = false;
      }
      if (supported) {
        return {
          computeBackend: 'webgpu-wgsl',
          isGpuCompute: true,
          renderBackendHint: 'webgpu',
          label: `WebGPU (WGSL GPU) · ${drv.deviceName}`,
          deviceName: drv.deviceName,
          actualMode: mode,
          bufferOwnership: 'gpu-device-buffer',
          fallbackReason: null,
        };
      }
      if (drv.probeReason) {
        const reason = drv.probeReason(device);
        if (reason) gpuProbeDetail = reason;
      }
    }
  }

  // 2. Reference CPU IR mode (explicitly requested)
  if (
    pref === 'cpu-reference' ||
    mode === 'bit-sliced-reference' ||
    mode === 'exact-float-reference'
  ) {
    const refMode: RuntimeMode =
      mode === 'exact-float-reference' ? 'exact-float-reference' : 'bit-sliced-reference';
    return {
      computeBackend: 'cpu-ir-reference',
      isGpuCompute: false,
      renderBackendHint: renderHint,
      label: `CPU IR Reference (${refMode})`,
      deviceName: 'Browser CPU IR Reference (host-typed-array)',
      actualMode: refMode,
      bufferOwnership: 'host-typed-array',
      fallbackReason:
        pref === 'webgpu'
          ? 'No active WebGPU RV32 compute driver; running CPU IR reference (not GPU)'
          : null,
    };
  }

  // 3. Verified CPU FP32 Particle Coordinate Runtime (honestly labeled as CPU FP32, NEVER GPU!)
  const codecMode: RuntimeMode =
    mode === 'packed-coordinate-roundtrip' ? 'packed-coordinate-roundtrip' : 'coordinate';
  const renderNote = gpuProbeDetail
    ? `${gpuProbeDetail}; executing verified CPU FP32 particle validation fallback`
    : renderHint === 'webgpu'
      ? 'WebGPU available for canvas render only; RV32 particle core executing on CPU FP32 validation fallback'
      : renderHint === 'webgl2'
        ? 'WebGL2 canvas render only; RV32 particle core executing on CPU FP32 validation fallback'
        : 'No WebGPU RV32 compute driver active; executing verified CPU FP32 particle validation fallback';

  return {
    computeBackend: 'cpu-fp32-particle',
    isGpuCompute: false,
    renderBackendHint: renderHint,
    label:
      renderHint === 'webgl2'
        ? 'CPU FP32 particle (WebGL2 render)'
        : renderHint === 'webgpu'
          ? 'CPU FP32 particle (WebGPU render)'
          : 'CPU FP32 particle',
    deviceName: 'Browser CPU FP32 (host-typed-array)',
    actualMode: codecMode,
    bufferOwnership: 'host-typed-array',
    fallbackReason: renderNote,
  };
}

// ============================================================================
// Browser ParticleMemory (R03 Theorem A13 addressed-path semantics, zero Node deps)
// ============================================================================

interface PageEntry {
  pageIdx: number;
  dirty: boolean;
  coords: Float32Array | null;
  words: Uint32Array | null;
  wordSteps: Uint32Array;
}

interface ReversibleWriteRecord {
  wordIdx: number;
  prevWord: number;
  byteMask: number;
  prevDirty: boolean;
}

function a13Mux4Bitsliced(sMask: number, x0: number, x1: number): number {
  const notS = ~(sMask & sMask);
  const g0 = ~(x0 & notS);
  const g1 = ~(x1 & sMask);
  return ~(g0 & g1);
}

export class BrowserParticleMemory {
  readonly codec: BrowserParticleWordCodec;
  readonly pageWords: number;
  readonly pageBytes: number;
  readonly erasureMode: ErasureMode;
  readonly floatsPerWord: number;
  readonly fullStatePacking: boolean;
  readonly payloadBytesPerParticle: number;
  readonly payloadBitsPerParticle: number;
  readonly particlesPerPage: number;
  readonly floatsPerParticle: number;
  readonly packingMode: string;
  readonly maxPhysicalBytes: number | null;

  private addrBits: number;
  private wordCount: number;
  private guestBytes: number;
  private pages = new Map<number, PageEntry>();
  private dirtySet = new Set<number>();
  private undoLog: ReversibleWriteRecord[] = [];
  private stepCounter: number;
  private readonly decPair = new Uint32Array(3);
  private readonly tmpCoords = new Float32Array(6);

  totalWordReads = 0n;
  totalWordWrites = 0n;
  totalJunctionEvals = 0n;
  particleEncodeOps = 0n;
  particleDecodeOps = 0n;
  particleRoundtripOps = 0n;
  retainedAncillaBits = 0n;
  discardedBits = 0n;
  lastCoords: Float32Array | null = null;

  constructor(opts: {
    codec: BrowserParticleWordCodec;
    addrBits?: number;
    pageWords?: number;
    erasureMode?: ErasureMode;
    stepSeed?: number;
    maxPhysicalBytes?: number | null;
  }) {
    this.codec = opts.codec;
    this.addrBits = opts.addrBits ?? 22;
    this.wordCount = 2 ** this.addrBits;
    this.guestBytes = this.wordCount * 4;
    this.pageWords = opts.pageWords ?? 1024;
    this.pageBytes = this.pageWords * 4;
    this.erasureMode = opts.erasureMode ?? 'discard-labeled';
    this.stepCounter = opts.stepSeed ?? 1;
    this.maxPhysicalBytes = opts.maxPhysicalBytes ?? null;
    this.floatsPerWord = this.codec.encodeWord32(0, 0, 1).length;
    const canFullState =
      this.codec.mode === 'coordinate' &&
      this.codec.family === 'pass_h' &&
      typeof this.codec.encodeFullStateInto === 'function' &&
      typeof this.codec.decodeFullStateFrom === 'function' &&
      (this.codec.payloadBytesPerParticle ?? 4) > 4;
    this.fullStatePacking = canFullState;
    this.payloadBytesPerParticle = canFullState
      ? (this.codec.payloadBytesPerParticle ?? 7)
      : this.codec.family === 'pass_d'
        ? 2
        : 4;
    this.payloadBitsPerParticle = this.payloadBytesPerParticle * 8;
    this.particlesPerPage = canFullState
      ? Math.ceil(this.pageBytes / this.payloadBytesPerParticle)
      : this.pageWords * this.codec.particlesPerWord32;
    this.floatsPerParticle = this.floatsPerWord;
    this.packingMode = canFullState
      ? (this.codec.packingMode ?? `full-state-${this.payloadBitsPerParticle}bit-${this.payloadBytesPerParticle}byte`)
      : 'word32-legacy';
  }

  get ramAddrBits(): number {
    return this.addrBits;
  }

  get ramWords(): number {
    return this.wordCount;
  }

  get ramBytes(): number {
    return this.guestBytes;
  }

  get logicalRamJunctions(): bigint {
    const treeJ = 5n * BigInt(this.wordCount) - 4n;
    return 32n * treeJ;
  }

  get evalsPerWordRead(): bigint {
    return BigInt(32 * (2 + this.addrBits * 4));
  }

  growGuestRam(newBytes: number): { oldBytes: number; newBytes: number; addrBits: number } {
    const oldBytes = this.guestBytes;
    if (newBytes <= oldBytes) {
      return { oldBytes, newBytes: this.guestBytes, addrBits: this.addrBits };
    }
    let bits = this.addrBits;
    while (2 ** bits * 4 < newBytes) bits++;
    if (bits > 29) {
      throw new Error(`Requested RAM size ${newBytes} exceeds 2 GiB RV32 addressing limit`);
    }
    this.addrBits = bits;
    this.wordCount = 2 ** bits;
    this.guestBytes = this.wordCount * 4;
    return { oldBytes, newBytes: this.guestBytes, addrBits: this.addrBits };
  }

  reset(): void {
    this.pages.clear();
    this.dirtySet.clear();
    this.undoLog.length = 0;
    this.totalWordReads = 0n;
    this.totalWordWrites = 0n;
    this.totalJunctionEvals = 0n;
    this.particleEncodeOps = 0n;
    this.particleDecodeOps = 0n;
    this.particleRoundtripOps = 0n;
    this.retainedAncillaBits = 0n;
    this.discardedBits = 0n;
    this.lastCoords = null;
  }

  private estimatePageBytes(): number {
    if (this.codec.mode === 'coordinate') {
      if (this.fullStatePacking) {
        return this.particlesPerPage * (this.floatsPerParticle * 4 + 4) + 64;
      }
      return this.pageWords * (this.floatsPerWord * 4 + 4) + 64;
    }
    return this.pageWords * 8 + 64;
  }

  private getOrAllocPage(pageIdx: number): PageEntry {
    let page = this.pages.get(pageIdx);
    if (page) return page;
    if (this.maxPhysicalBytes !== null && this.maxPhysicalBytes > 0) {
      const projected = this.stats().accounting.totalCommittedDeviceBytes + this.estimatePageBytes();
      if (projected > this.maxPhysicalBytes) {
        throw new Error(
          `PHYSICAL_BUDGET_EXCEEDED: projected browser particle memory ${projected} B exceeds budget ${this.maxPhysicalBytes} B`
        );
      }
    }
    const isCoord = this.codec.mode === 'coordinate';
    if (isCoord && this.fullStatePacking) {
      page = {
        pageIdx,
        dirty: false,
        coords: new Float32Array(this.particlesPerPage * this.floatsPerParticle),
        words: null,
        wordSteps: new Uint32Array(this.particlesPerPage),
      };
    } else {
      page = {
        pageIdx,
        dirty: false,
        coords: isCoord ? new Float32Array(this.pageWords * this.floatsPerWord) : null,
        words: isCoord ? null : new Uint32Array(this.pageWords),
        wordSteps: new Uint32Array(this.pageWords),
      };
    }
    this.pages.set(pageIdx, page);
    return page;
  }

  private readParticleFullState(pageIdx: number, page: PageEntry, localP: number): [number, number, number] {
    const gSlot = pageIdx * this.particlesPerPage + localP;
    const pStep = page.wordSteps[localP];
    const off = localP * this.floatsPerParticle;
    if (pStep === 0) {
      const step = this.stepCounter++;
      this.codec.encodeFullStateInto!(0, 0, gSlot, step, page.coords!, off, 0);
      page.wordSteps[localP] = step;
      this.codec.decodeFullStateFrom!(page.coords!, off, gSlot, step, this.decPair);
      this.particleEncodeOps++;
      this.particleDecodeOps++;
      this.lastCoords = page.coords!.subarray(off, off + this.floatsPerParticle);
      return [this.decPair[0] >>> 0, this.decPair[1] >>> 0, this.decPair[2] >>> 0];
    }
    this.codec.decodeFullStateFrom!(page.coords!, off, gSlot, pStep, this.decPair);
    this.particleDecodeOps++;
    this.lastCoords = page.coords!.subarray(off, off + this.floatsPerParticle);
    return [this.decPair[0] >>> 0, this.decPair[1] >>> 0, this.decPair[2] >>> 0];
  }

  private static getPairByte(lo: number, hi: number, lane: number): number {
    return lane < 4 ? (lo >>> (lane * 8)) & 0xff : (hi >>> ((lane - 4) * 8)) & 0xff;
  }

  private static setPairByte(pair: [number, number], lane: number, bval: number): void {
    if (lane < 4) {
      const sh = lane * 8;
      pair[0] = ((pair[0] & ~(0xff << sh)) | ((bval & 0xff) << sh)) >>> 0;
    } else {
      const sh = (lane - 4) * 8;
      pair[1] = ((pair[1] & ~(0xff << sh)) | ((bval & 0xff) << sh)) >>> 0;
    }
  }

  private readLeafRaw(wordIdx: number): number {
    const pageIdx = Math.floor(wordIdx / this.pageWords);
    const page = this.pages.get(pageIdx);
    if (!page) {
      if (this.fullStatePacking) {
        const localByte = (wordIdx - pageIdx * this.pageWords) * 4;
        const p0 = Math.floor(localByte / this.payloadBytesPerParticle);
        const lane = localByte - p0 * this.payloadBytesPerParticle;
        const gSlot = pageIdx * this.particlesPerPage + p0;
        const step = this.stepCounter++;
        this.codec.encodeFullStateInto!(0, 0, gSlot, step, this.tmpCoords, 0, 0);
        this.codec.decodeFullStateFrom!(this.tmpCoords, 0, gSlot, step, this.decPair);
        this.particleEncodeOps++;
        this.particleDecodeOps++;
        this.particleRoundtripOps++;
        this.lastCoords = this.tmpCoords.subarray(0, this.floatsPerParticle);
        let out = 0;
        for (let b = 0; b < 4; b++) {
          const lb = lane + b;
          const bv = lb < this.payloadBytesPerParticle
            ? BrowserParticleMemory.getPairByte(this.decPair[0], this.decPair[1], lb)
            : 0;
          out |= bv << (b * 8);
        }
        return out >>> 0;
      }
      const step = this.stepCounter++;
      const rt = this.codec.roundtripWord32(0, wordIdx, step);
      this.particleEncodeOps++;
      this.particleDecodeOps++;
      this.particleRoundtripOps++;
      this.lastCoords = rt.coords;
      return rt.word >>> 0;
    }
    if (this.fullStatePacking) {
      const localByte = (wordIdx - pageIdx * this.pageWords) * 4;
      const pb = this.payloadBytesPerParticle;
      const p0 = Math.floor(localByte / pb);
      const lane = localByte - p0 * pb;
      const [lo0, hi0] = this.readParticleFullState(pageIdx, page, p0);
      let lo1 = 0;
      let hi1 = 0;
      if (lane + 4 > pb) {
        [lo1, hi1] = this.readParticleFullState(pageIdx, page, p0 + 1);
      }
      let out = 0;
      for (let b = 0; b < 4; b++) {
        const lb = lane + b;
        const bv =
          lb < pb
            ? BrowserParticleMemory.getPairByte(lo0, hi0, lb)
            : BrowserParticleMemory.getPairByte(lo1, hi1, lb - pb);
        out |= bv << (b * 8);
      }
      return out >>> 0;
    }
    const localIdx = wordIdx - pageIdx * this.pageWords;
    if (this.codec.mode === 'coordinate') {
      const wStep = page.wordSteps[localIdx];
      if (wStep === 0) {
        const step = this.stepCounter++;
        const c = this.codec.encodeWord32(0, wordIdx, step);
        page.coords!.set(c, localIdx * this.floatsPerWord);
        page.wordSteps[localIdx] = step;
        const decoded = this.codec.decodeWord32(c, wordIdx, step);
        this.particleEncodeOps++;
        this.particleDecodeOps++;
        this.lastCoords = c;
        return decoded >>> 0;
      }
      const off = localIdx * this.floatsPerWord;
      const slice = page.coords!.subarray(off, off + this.floatsPerWord);
      const decoded = this.codec.decodeWord32(slice, wordIdx, wStep);
      this.particleDecodeOps++;
      this.lastCoords = slice;
      return decoded >>> 0;
    } else {
      const step = this.stepCounter++;
      const rt = this.codec.roundtripWord32(page.words![localIdx], wordIdx, step);
      this.particleEncodeOps++;
      this.particleDecodeOps++;
      this.particleRoundtripOps++;
      this.lastCoords = rt.coords;
      return rt.word >>> 0;
    }
  }

  private writeLeafMaskedFullState(wordIdx: number, val: number, byteMask: number): void {
    const pageIdx = Math.floor(wordIdx / this.pageWords);
    const page = this.getOrAllocPage(pageIdx);
    const localByte = (wordIdx - pageIdx * this.pageWords) * 4;
    const pb = this.payloadBytesPerParticle;
    const p0 = Math.floor(localByte / pb);
    const lane0 = localByte - p0 * pb;

    let touch0 = false;
    let touch1 = false;
    for (let b = 0; b < 4; b++) {
      if (((byteMask >>> b) & 1) === 0) continue;
      if (lane0 + b < pb) touch0 = true;
      else touch1 = true;
    }

    if (touch0) {
      const g0 = pageIdx * this.particlesPerPage + p0;
      const off0 = p0 * this.floatsPerParticle;
      const pair0: [number, number] = [0, 0];
      let spare0 = 0;
      if (page.wordSteps[p0] !== 0) {
        this.codec.decodeFullStateFrom!(page.coords!, off0, g0, page.wordSteps[p0], this.decPair);
        pair0[0] = this.decPair[0] >>> 0;
        pair0[1] = this.decPair[1] >>> 0;
        spare0 = this.decPair[2] >>> 0;
        this.particleDecodeOps++;
      }
      for (let b = 0; b < 4; b++) {
        if (((byteMask >>> b) & 1) === 0) continue;
        const lb = lane0 + b;
        if (lb < pb) {
          BrowserParticleMemory.setPairByte(pair0, lb, (val >>> (b * 8)) & 0xff);
        }
      }
      const step0 = this.stepCounter++;
      this.codec.encodeFullStateInto!(pair0[0], pair0[1], g0, step0, page.coords!, off0, spare0);
      page.wordSteps[p0] = step0;
      this.particleEncodeOps++;
      this.lastCoords = page.coords!.subarray(off0, off0 + this.floatsPerParticle);
    }

    if (touch1) {
      const p1 = p0 + 1;
      const g1 = pageIdx * this.particlesPerPage + p1;
      const off1 = p1 * this.floatsPerParticle;
      const pair1: [number, number] = [0, 0];
      let spare1 = 0;
      if (page.wordSteps[p1] !== 0) {
        this.codec.decodeFullStateFrom!(page.coords!, off1, g1, page.wordSteps[p1], this.decPair);
        pair1[0] = this.decPair[0] >>> 0;
        pair1[1] = this.decPair[1] >>> 0;
        spare1 = this.decPair[2] >>> 0;
        this.particleDecodeOps++;
      }
      for (let b = 0; b < 4; b++) {
        if (((byteMask >>> b) & 1) === 0) continue;
        if (lane0 + b >= pb) {
          BrowserParticleMemory.setPairByte(pair1, lane0 + b - pb, (val >>> (b * 8)) & 0xff);
        }
      }
      const step1 = this.stepCounter++;
      this.codec.encodeFullStateInto!(pair1[0], pair1[1], g1, step1, page.coords!, off1, spare1);
      page.wordSteps[p1] = step1;
      this.particleEncodeOps++;
      this.lastCoords = page.coords!.subarray(off1, off1 + this.floatsPerParticle);
    }

    if (!page.dirty) {
      page.dirty = true;
      this.dirtySet.add(pageIdx);
    }
  }

  private writeLeafRaw(wordIdx: number, val: number): void {
    if (this.fullStatePacking) {
      this.writeLeafMaskedFullState(wordIdx, val >>> 0, 0xf);
      return;
    }
    const pageIdx = Math.floor(wordIdx / this.pageWords);
    const page = this.getOrAllocPage(pageIdx);
    const localIdx = wordIdx - pageIdx * this.pageWords;
    const step = this.stepCounter++;
    if (this.codec.mode === 'coordinate') {
      const c = this.codec.encodeWord32(val >>> 0, wordIdx, step);
      page.coords!.set(c, localIdx * this.floatsPerWord);
      page.wordSteps[localIdx] = step;
      this.particleEncodeOps++;
      this.lastCoords = c;
    } else {
      const rt = this.codec.roundtripWord32(val >>> 0, wordIdx, step);
      page.words![localIdx] = rt.word >>> 0;
      page.wordSteps[localIdx] = step;
      this.particleEncodeOps++;
      this.particleDecodeOps++;
      this.particleRoundtripOps++;
      this.lastCoords = rt.coords;
    }
    if (!page.dirty) {
      page.dirty = true;
      this.dirtySet.add(pageIdx);
    }
  }

  readWord(wordIdx: number): number {
    const w = (wordIdx >>> 0) & (this.wordCount - 1);
    const selLeaf = this.readLeafRaw(w) | 0;
    const sibLeaf = this.readLeafRaw(w ^ 1) | 0;
    const s0Mask = w & 1 ? -1 : 0;
    let cur =
      w & 1
        ? a13Mux4Bitsliced(s0Mask, sibLeaf, selLeaf)
        : a13Mux4Bitsliced(s0Mask, selLeaf, sibLeaf);
    for (let lvl = 1; lvl < this.addrBits; lvl++) {
      const s = (w >>> lvl) & 1;
      const sMask = s ? -1 : 0;
      cur = s ? a13Mux4Bitsliced(sMask, 0, cur) : a13Mux4Bitsliced(sMask, cur, 0);
    }
    this.totalWordReads++;
    this.totalJunctionEvals += this.evalsPerWordRead;
    return cur >>> 0;
  }

  writeWordMasked(wordIdx: number, val: number, byteMask: number): void {
    const w = (wordIdx >>> 0) & (this.wordCount - 1);
    let bitMask = 0;
    let bitsWritten = 0n;
    if (byteMask & 1) { bitMask |= 0x000000ff; bitsWritten += 8n; }
    if (byteMask & 2) { bitMask |= 0x0000ff00; bitsWritten += 8n; }
    if (byteMask & 4) { bitMask |= 0x00ff0000; bitsWritten += 8n; }
    if (byteMask & 8) { bitMask |= 0xff000000; bitsWritten += 8n; }
    if (bitMask === 0) return;

    const pageIdx = Math.floor(w / this.pageWords);
    const prevDirty = this.pages.get(pageIdx)?.dirty ?? false;

    if (this.fullStatePacking) {
      if (this.erasureMode === 'reversible-log') {
        const prevWord = this.readLeafRaw(w);
        this.undoLog.push({ wordIdx: w, prevWord: prevWord >>> 0, byteMask, prevDirty });
        this.retainedAncillaBits += bitsWritten;
      } else {
        this.discardedBits += bitsWritten;
      }
      this.writeLeafMaskedFullState(w, val >>> 0, byteMask);
      this.totalWordWrites++;
      this.totalJunctionEvals += bitsWritten;
      return;
    }

    const prevWord =
      bitMask === -1 && this.erasureMode === 'discard-labeled' ? 0 : this.readLeafRaw(w);

    if (this.erasureMode === 'reversible-log') {
      this.undoLog.push({ wordIdx: w, prevWord: prevWord >>> 0, byteMask, prevDirty });
      this.retainedAncillaBits += bitsWritten;
    } else {
      this.discardedBits += bitsWritten;
    }

    const nextWord = (((prevWord & ~bitMask) | ((val >>> 0) & bitMask)) >>> 0);
    this.writeLeafRaw(w, nextWord);
    this.totalWordWrites++;
    this.totalJunctionEvals += bitsWritten;
  }

  loadBytes(ofs: number, size: number): number {
    if (ofs < 0 || ofs + size > this.guestBytes) {
      throw new Error(`ParticleMemory loadBytes out of bounds: ofs=0x${ofs.toString(16)} size=${size}`);
    }
    const widx = ofs >>> 2;
    const lane = ofs & 3;
    const w0 = this.readWord(widx);
    let val: number;
    if (lane + size <= 4) {
      val = w0 >>> (lane * 8);
    } else {
      const w1 = this.readWord(widx + 1);
      val = (w0 >>> (lane * 8)) | (w1 << ((4 - lane) * 8));
    }
    if (size === 1) return val & 0xff;
    if (size === 2) return val & 0xffff;
    return val >>> 0;
  }

  storeBytes(ofs: number, size: number, val: number): void {
    if (ofs < 0 || ofs + size > this.guestBytes) {
      throw new Error(`ParticleMemory storeBytes out of bounds: ofs=0x${ofs.toString(16)} size=${size}`);
    }
    const widx = ofs >>> 2;
    const lane = ofs & 3;
    const rawMask = size === 1 ? 0x1 : size === 2 ? 0x3 : 0xf;
    if (lane + size <= 4) {
      this.writeWordMasked(widx, (val << (lane * 8)) >>> 0, rawMask << lane);
    } else {
      const mask0 = (rawMask << lane) & 0xf;
      const mask1 = (rawMask >>> (4 - lane)) & 0xf;
      this.writeWordMasked(widx, (val << (lane * 8)) >>> 0, mask0);
      this.writeWordMasked(widx + 1, val >>> ((4 - lane) * 8), mask1);
    }
  }

  loadImageBytes(ofs: number, data: Uint8Array): void {
    if (ofs < 0 || ofs + data.byteLength > this.guestBytes) {
      throw new Error(`ParticleMemory loadImageBytes out of bounds: ofs=0x${ofs.toString(16)} len=${data.byteLength}`);
    }
    if (data.byteLength === 0) return;
    if (this.fullStatePacking) {
      const endOfs = ofs + data.byteLength;
      const firstPage = Math.floor(ofs / this.pageBytes);
      const lastPage = Math.floor((endOfs - 1) / this.pageBytes);
      const pb = this.payloadBytesPerParticle;
      for (let pageIdx = firstPage; pageIdx <= lastPage; pageIdx++) {
        const pageStart = pageIdx * this.pageBytes;
        const pageEnd = pageStart + this.pageBytes;
        const writeStart = Math.max(ofs, pageStart);
        const writeEnd = Math.min(endOfs, pageEnd);
        let hasNonZero = this.pages.has(pageIdx);
        if (!hasNonZero) {
          for (let pos = writeStart; pos < writeEnd; pos++) {
            if (data[pos - ofs] !== 0) {
              hasNonZero = true;
              break;
            }
          }
        }
        if (!hasNonZero) continue;
        const page = this.getOrAllocPage(pageIdx);
        const pStart = Math.floor((writeStart - pageStart) / pb);
        const pEnd = Math.floor((writeEnd - 1 - pageStart) / pb);
        for (let localP = pStart; localP <= pEnd; localP++) {
          const pByteStart = pageStart + localP * pb;
          const pByteEnd = Math.min(pByteStart + pb, pageEnd);
          const ovStart = Math.max(pByteStart, writeStart);
          const ovEnd = Math.min(pByteEnd, writeEnd);
          const gSlot = pageIdx * this.particlesPerPage + localP;
          const off = localP * this.floatsPerParticle;
          const fullOverwrite = ovStart === pByteStart && ovEnd === pByteEnd;
          const pair: [number, number] = [0, 0];
          let spare = 0;
          if (!fullOverwrite && page.wordSteps[localP] !== 0) {
            this.codec.decodeFullStateFrom!(page.coords!, off, gSlot, page.wordSteps[localP], this.decPair);
            pair[0] = this.decPair[0] >>> 0;
            pair[1] = this.decPair[1] >>> 0;
            spare = this.decPair[2] >>> 0;
            this.particleDecodeOps++;
          }
          for (let absB = ovStart; absB < ovEnd; absB++) {
            BrowserParticleMemory.setPairByte(pair, absB - pByteStart, data[absB - ofs]);
          }
          if (pair[0] !== 0 || pair[1] !== 0 || page.wordSteps[localP] !== 0) {
            const step = this.stepCounter++;
            this.codec.encodeFullStateInto!(pair[0], pair[1], gSlot, step, page.coords!, off, spare);
            page.wordSteps[localP] = step;
            this.particleEncodeOps++;
            this.lastCoords = page.coords!.subarray(off, off + this.floatsPerParticle);
          }
        }
        if (!page.dirty) {
          page.dirty = true;
          this.dirtySet.add(pageIdx);
        }
      }
      return;
    }
    let i = 0;
    while (i < data.byteLength && ((ofs + i) & 3) !== 0) {
      this.storeBytes(ofs + i, 1, data[i]);
      i++;
    }
    while (i + 4 <= data.byteLength) {
      const w =
        (data[i] | (data[i + 1] << 8) | (data[i + 2] << 16) | (data[i + 3] << 24)) >>> 0;
      const widx = (ofs + i) >>> 2;
      if (w !== 0 || this.pages.has(Math.floor(widx / this.pageWords))) {
        this.writeLeafRaw(widx, w);
      }
      i += 4;
    }
    while (i < data.byteLength) {
      this.storeBytes(ofs + i, 1, data[i]);
      i++;
    }
  }

  exportDenseWordsReadOnly(): Uint32Array {
    const out = new Uint32Array(this.wordCount);
    const outBytes = new Uint8Array(out.buffer);
    for (const [pageIdx, page] of this.pages.entries()) {
      if (this.fullStatePacking) {
        const pageBaseByte = pageIdx * this.pageBytes;
        const pageEndByte = Math.min(pageBaseByte + this.pageBytes, this.guestBytes);
        const pb = this.payloadBytesPerParticle;
        for (let localP = 0; localP < this.particlesPerPage; localP++) {
          const pStep = page.wordSteps[localP];
          if (pStep === 0) continue;
          const gSlot = pageIdx * this.particlesPerPage + localP;
          const off = localP * this.floatsPerParticle;
          this.codec.decodeFullStateFrom!(page.coords!, off, gSlot, pStep, this.decPair);
          const lo = this.decPair[0] >>> 0;
          const hi = this.decPair[1] >>> 0;
          const pByteStart = pageBaseByte + localP * pb;
          for (let b = 0; b < pb; b++) {
            const absB = pByteStart + b;
            if (absB >= pageEndByte) break;
            outBytes[absB] = BrowserParticleMemory.getPairByte(lo, hi, b);
          }
        }
        continue;
      }
      const baseWord = pageIdx * this.pageWords;
      for (let k = 0; k < this.pageWords; k++) {
        const widx = baseWord + k;
        if (widx >= this.wordCount) break;
        if (this.codec.mode === 'coordinate') {
          const wStep = page.wordSteps[k];
          if (wStep === 0) {
            out[widx] = 0;
          } else {
            const off = k * this.floatsPerWord;
            out[widx] =
              this.codec.decodeWord32(
                page.coords!.subarray(off, off + this.floatsPerWord),
                widx,
                wStep
              ) >>> 0;
          }
        } else {
          out[widx] = page.words![k] >>> 0;
        }
      }
    }
    return out;
  }

  stats() {
    const allocatedPages = this.pages.size;
    const allocatedWords = allocatedPages * this.pageWords;
    const allocatedParticles = allocatedPages * this.particlesPerPage;
    let coordinateBytes = 0;
    let phaseStepStateBytes = 0;
    for (const page of this.pages.values()) {
      phaseStepStateBytes += page.wordSteps.byteLength;
      if (page.coords) coordinateBytes += page.coords.byteLength;
      if (page.words) coordinateBytes += page.words.byteLength;
    }
    const allocatedPoolBytes = coordinateBytes + phaseStepStateBytes;
    const pageTableBytes = allocatedPages * 64 + this.dirtySet.size * 16;
    const retentionAncillaBytes = this.erasureMode === 'reversible-log' ? this.undoLog.length * 16 : 0;
    const sharedTableBytes =
      this.codec.footprint.sharedTableBytes + this.codec.footprint.sharedConstantBytes;
    const totalCommittedDeviceBytes =
      coordinateBytes +
      phaseStepStateBytes +
      pageTableBytes +
      retentionAncillaBytes +
      sharedTableBytes;
    const physicalBudgetBytes = this.maxPhysicalBytes ?? 0;
    const accounting: BrowserMemoryCapacityAccounting = {
      packingMode: this.packingMode as BrowserMemoryCapacityAccounting['packingMode'],
      usableGuestPayloadBitsPerParticle: this.payloadBitsPerParticle,
      usableGuestPayloadBytesPerParticle: this.payloadBytesPerParticle,
      particlesPerPage: this.particlesPerPage,
      bytesPerParticleRecord: this.floatsPerParticle * 4 + 4,
      coordinateBytes,
      phaseStepStateBytes,
      allocatedPoolBytes,
      pageTableBytes,
      coreStateBytes: 0,
      scratchAndIoBytes: 0,
      retentionAncillaBytes,
      sharedTableBytes,
      totalCommittedDeviceBytes,
      totalAllocatedDeviceBytes: totalCommittedDeviceBytes,
      physicalBudgetBytes,
      physicalBudgetUtilization:
        physicalBudgetBytes > 0 ? totalCommittedDeviceBytes / physicalBudgetBytes : 0,
    };
    return {
      codecFamily: this.codec.family,
      actualMode: this.codec.mode,
      erasureMode: this.erasureMode,
      addrBits: this.addrBits,
      logicalGuestBytes: this.guestBytes,
      allocatedPages,
      dirtyPages: this.dirtySet.size,
      allocatedWords,
      allocatedParticles,
      particlesPerPage: this.particlesPerPage,
      packingMode: this.packingMode,
      bitsPerParticle: this.codec.bitsPerParticle,
      usableIntegerBitsPerParticle: this.codec.footprint.usableIntegerBitsPerParticle,
      usableGuestPayloadBitsPerParticle: this.payloadBitsPerParticle,
      usableGuestPayloadBytesPerParticle: this.payloadBytesPerParticle,
      particlesPerWord32: this.codec.particlesPerWord32,
      effectiveParticlesPerWord32: this.particlesPerPage / this.pageWords,
      logicalRamJunctions: this.logicalRamJunctions,
      evalsPerWordRead: this.evalsPerWordRead,
      measuredResidentHostBytes: totalCommittedDeviceBytes,
      sharedTableBytes: this.codec.footprint.sharedTableBytes,
      accounting,
      totalWordReads: this.totalWordReads,
      totalWordWrites: this.totalWordWrites,
      totalJunctionEvals: this.totalJunctionEvals,
      particleEncodeOps: this.particleEncodeOps,
      particleDecodeOps: this.particleDecodeOps,
      particleRoundtripOps: this.particleRoundtripOps,
      retainedAncillaBits: this.retainedAncillaBits,
      discardedBits: this.discardedBits,
      lastCoords: this.lastCoords ? new Float32Array(this.lastCoords) : null,
    };
  }
}

// ============================================================================
// Browser ParticleRv32Machine (R04 exact 41,667-junction IR + ParticleMemory)
// ============================================================================

export class BrowserParticleRv32Machine {
  readonly ir: LoadedRv32Ir;
  readonly coreCodec: BrowserParticleWordCodec;
  readonly mem: BrowserParticleMemory;

  private readonly sig: Uint8Array;
  private readonly latchWords32: number;
  private readonly coreFloatsPerWord: number;
  private readonly coreLatchCoords: Float32Array | null;
  private readonly coreLatchPacked: Uint32Array | null;
  private readonly coreWordSteps: Uint32Array;
  private readonly busAddrWires: Uint16Array;
  private readonly busWdataWires: Uint16Array;

  private stepCounter = 1;
  private extMeip = 0;
  private uartRxQueue: number[] = [];
  private uartRxValid = 0;
  private uartRxByte = 0;
  private uartTxValid = 0;
  private uartTxByte = 0;
  private uartTxBuffer: number[] = [];
  private sysconVal = 0;
  private sysconWritten = 0;

  private loadedImage: Uint8Array | null = null;
  private loadedDtb: Uint8Array | null = null;
  private entryPc = RV32_RAM_BASE;
  private dtbPa = 0;
  private cancelled = false;
  private disposed = false;
  private stateMutationSeq = 0;

  totalCycles = 0n;
  totalInstructions = 0n;
  totalCoreStructuralEvals = 0n;
  totalCoreRelaxEvals = 0n;
  coreParticleEncodeOps = 0n;
  coreParticleDecodeOps = 0n;
  coreParticleRoundtripOps = 0n;
  coreDiscardedBits = 0n;
  lastCoreCoords: Float32Array | null = null;

  private loadMs = 0;
  private resetMs = 0;
  private execMs = 0;

  constructor(opts: {
    ir: LoadedRv32Ir;
    coreCodec: BrowserParticleWordCodec;
    memoryCodec?: BrowserParticleWordCodec;
    erasureMode?: ErasureMode;
    pageWords?: number;
  }) {
    this.ir = opts.ir;
    this.coreCodec = opts.coreCodec;
    this.mem = new BrowserParticleMemory({
      codec: opts.memoryCodec ?? opts.coreCodec,
      addrBits: opts.ir.manifest.memory.ram_addr_bits,
      pageWords: opts.pageWords ?? 1024,
      erasureMode: opts.erasureMode ?? 'discard-labeled',
    });

    this.sig = new Uint8Array(opts.ir.manifest.counts.total_signals);
    this.latchWords32 = Math.ceil(opts.ir.manifest.counts.total_latches / 32);
    this.coreFloatsPerWord = this.coreCodec.encodeWord32(0, 0, 1).length;

    const isCoord = this.coreCodec.mode === 'coordinate';
    this.coreLatchCoords = isCoord
      ? new Float32Array(this.latchWords32 * this.coreFloatsPerWord)
      : null;
    this.coreLatchPacked = isCoord ? null : new Uint32Array(this.latchWords32);
    this.coreWordSteps = new Uint32Array(this.latchWords32);

    this.busAddrWires = Uint16Array.from(opts.ir.manifest.bus_io.mem_addr);
    this.busWdataWires = Uint16Array.from(opts.ir.manifest.bus_io.mem_wdata);
  }

  private writeCoreWord(wordIdx: number, wordVal: number): void {
    const step = this.stepCounter++;
    const slot = 0x70000000 + wordIdx;
    const sec = wordIdx % 12;
    if (this.coreCodec.mode === 'coordinate') {
      const c = this.coreCodec.encodeWord32(wordVal >>> 0, slot, step, wordIdx & 0xffff, sec);
      this.coreLatchCoords!.set(c, wordIdx * this.coreFloatsPerWord);
      this.coreWordSteps[wordIdx] = step;
      this.coreParticleEncodeOps++;
      this.lastCoreCoords = c;
    } else {
      const rt = this.coreCodec.roundtripWord32(wordVal >>> 0, slot, step, wordIdx & 0xffff, sec);
      this.coreLatchPacked![wordIdx] = rt.word >>> 0;
      this.coreWordSteps[wordIdx] = step;
      this.coreParticleEncodeOps++;
      this.coreParticleDecodeOps++;
      this.coreParticleRoundtripOps++;
      this.lastCoreCoords = rt.coords;
    }
  }

  private readCoreWord(wordIdx: number): number {
    const slot = 0x70000000 + wordIdx;
    if (this.coreCodec.mode === 'coordinate') {
      const wStep = this.coreWordSteps[wordIdx];
      const off = wordIdx * this.coreFloatsPerWord;
      const slice = this.coreLatchCoords!.subarray(off, off + this.coreFloatsPerWord);
      const val = this.coreCodec.decodeWord32(slice, slot, wStep);
      this.coreParticleDecodeOps++;
      this.lastCoreCoords = slice;
      return val >>> 0;
    } else {
      const step = this.stepCounter++;
      const rt = this.coreCodec.roundtripWord32(
        this.coreLatchPacked![wordIdx],
        slot,
        step,
        wordIdx & 0xffff,
        wordIdx % 12
      );
      this.coreParticleEncodeOps++;
      this.coreParticleDecodeOps++;
      this.coreParticleRoundtripOps++;
      this.lastCoreCoords = rt.coords;
      return rt.word >>> 0;
    }
  }

  private decodeLatchesFromParticles(): void {
    const s = this.sig;
    const L = this.ir.latches;
    const nLatches = this.ir.manifest.counts.total_latches;
    for (let w = 0; w < this.latchWords32; w++) {
      const bits = this.readCoreWord(w);
      const baseLi = w * 32;
      const count = Math.min(32, nLatches - baseLi);
      for (let k = 0; k < count; k++) {
        const q = (bits >>> k) & 1;
        const qb = 1 - q;
        const off = (baseLi + k) * 10;
        s[L[off + 0]] = 1;
        s[L[off + 1]] = 1;
        s[L[off + 2]] = q;
        s[L[off + 3]] = qb;
        s[L[off + 4]] = 1;
        s[L[off + 5]] = 1;
        s[L[off + 6]] = q;
        s[L[off + 7]] = qb;
      }
    }
  }

  private encodeLatchesToParticles(): void {
    const s = this.sig;
    const L = this.ir.latches;
    const nLatches = this.ir.manifest.counts.total_latches;
    for (let w = 0; w < this.latchWords32; w++) {
      let bits = 0;
      const baseLi = w * 32;
      const count = Math.min(32, nLatches - baseLi);
      for (let k = 0; k < count; k++) {
        if (s[L[(baseLi + k) * 10 + 6]]) bits |= 1 << k;
      }
      this.writeCoreWord(w, bits >>> 0);
    }
    this.coreDiscardedBits += BigInt(nLatches);
  }

  loadKernel(image: Uint8Array, dtb: Uint8Array): { entryPc: number; dtbPa: number; loadMs: number } {
    this.ensureNotDisposed();
    const t0 = performance.now();
    const ramSize = this.mem.ramBytes;
    if (image.byteLength === 0 || image.byteLength > ramSize - 4096) {
      throw new Error(`Kernel image size ${image.byteLength} exceeds RAM ${ramSize}`);
    }
    this.loadedImage = new Uint8Array(image);
    this.loadedDtb = new Uint8Array(dtb);
    const dtbPtr = ((ramSize - dtb.byteLength - 256) & ~15) >>> 0;
    this.entryPc = RV32_RAM_BASE;
    this.dtbPa = (RV32_RAM_BASE + dtbPtr) >>> 0;
    this.loadMs = performance.now() - t0;
    return { entryPc: this.entryPc, dtbPa: this.dtbPa, loadMs: this.loadMs };
  }

  writeMemory(physAddr: number, data: Uint8Array): void {
    this.ensureNotDisposed();
    this.mem.loadImageBytes((physAddr >>> 0) - RV32_RAM_BASE, data);
    this.stateMutationSeq++;
  }

  resetCold(entryPc?: number): void {
    this.ensureNotDisposed();
    const t0 = performance.now();
    this.cancelled = false;
    this.sig.fill(0);
    const ext = this.ir.manifest.external_wires;
    this.sig[ext.const0] = 0;
    this.sig[ext.const1] = 1;
    this.sig[ext.phi1] = 0;
    this.sig[ext.phi2] = 0;

    this.extMeip = 0;
    this.uartRxQueue = [];
    this.uartRxValid = 0;
    this.uartRxByte = 0;
    this.uartTxValid = 0;
    this.uartTxByte = 0;
    this.uartTxBuffer = [];
    this.sysconVal = 0;
    this.sysconWritten = 0;
    this.totalCycles = 0n;
    this.totalInstructions = 0n;
    this.totalCoreStructuralEvals = 0n;
    this.totalCoreRelaxEvals = 0n;
    this.coreParticleEncodeOps = 0n;
    this.coreParticleDecodeOps = 0n;
    this.coreParticleRoundtripOps = 0n;
    this.coreDiscardedBits = 0n;

    const L = this.ir.latches;
    const nLatches = this.ir.manifest.counts.total_latches;
    const initWords = new Uint32Array(this.latchWords32);
    for (let i = 0; i < nLatches; i++) {
      if (L[i * 10 + 9]) initWords[i >>> 5] |= 1 << (i & 31);
    }

    const pc = (entryPc ?? this.entryPc) >>> 0;
    const pcOff = this.ir.manifest.arch_state.pc.latch_offset;
    for (let bit = 0; bit < 32; bit++) {
      const li = pcOff + bit;
      if ((pc >>> bit) & 1) initWords[li >>> 5] |= 1 << (li & 31);
      else initWords[li >>> 5] &= ~(1 << (li & 31));
    }

    if (this.loadedImage && this.loadedDtb) {
      this.mem.reset();
      this.mem.loadImageBytes(0, this.loadedImage);
      this.mem.loadImageBytes((this.dtbPa - RV32_RAM_BASE) >>> 0, this.loadedDtb);
      this.mem.totalWordReads = 0n;
      this.mem.totalWordWrites = 0n;
      this.mem.totalJunctionEvals = 0n;

      const a0Off = this.ir.manifest.arch_state.regs.latch_offset + 10 * 32;
      const a1Off = this.ir.manifest.arch_state.regs.latch_offset + 11 * 32;
      for (let bit = 0; bit < 32; bit++) {
        initWords[(a0Off + bit) >>> 5] &= ~(1 << ((a0Off + bit) & 31));
        if ((this.dtbPa >>> bit) & 1) initWords[(a1Off + bit) >>> 5] |= 1 << ((a1Off + bit) & 31);
        else initWords[(a1Off + bit) >>> 5] &= ~(1 << ((a1Off + bit) & 31));
      }
    }

    for (let w = 0; w < this.latchWords32; w++) {
      this.writeCoreWord(w, initWords[w]);
    }
    this.decodeLatchesFromParticles();
    this.stateMutationSeq++;
    this.resetMs = performance.now() - t0;
  }

  private evalLevelizedPhase(gates: Uint16Array, levels: [number, number][]): void {
    const s = this.sig;
    for (let lv = 0; lv < levels.length; lv++) {
      const [gateOff, count] = levels[lv];
      let idx = gateOff * 3;
      const end = idx + count * 3;
      for (; idx < end; idx += 3) {
        s[gates[idx]] = (s[gates[idx + 1]] & s[gates[idx + 2]]) ^ 1;
      }
    }
  }

  private settleLatches(phi1: number, phi2: number): void {
    const s = this.sig;
    const L = this.ir.latches;
    const ext = this.ir.manifest.external_wires;
    s[ext.phi1] = phi1;
    s[ext.phi2] = phi2;
    const len = L.length;
    for (let pass = 0; pass < 3; pass++) {
      for (let i = 0; i < len; i += 10) {
        const sm = L[i], rm = L[i + 1], qm = L[i + 2], qmb = L[i + 3];
        const ss = L[i + 4], rs = L[i + 5], q = L[i + 6], qb = L[i + 7], dIn = L[i + 8];
        s[sm] = (s[dIn] & phi1) ^ 1;
        s[rm] = (s[sm] & phi1) ^ 1;
        s[qm] = (s[sm] & s[qmb]) ^ 1;
        s[qmb] = (s[rm] & s[qm]) ^ 1;
        s[ss] = (s[qm] & phi2) ^ 1;
        s[rs] = (s[ss] & phi2) ^ 1;
        s[q] = (s[ss] & s[qb]) ^ 1;
        s[qb] = (s[rs] & s[q]) ^ 1;
      }
    }
  }

  private readWiresU32(wires: Uint16Array): number {
    const s = this.sig;
    let v = 0;
    for (let i = 0; i < wires.length; i++) {
      if (s[wires[i]]) v |= 1 << i;
    }
    return v >>> 0;
  }

  private readLatchBitsU32(latchOffset: number, width: number): number {
    const s = this.sig;
    const L = this.ir.latches;
    let v = 0;
    for (let i = 0; i < width; i++) {
      if (s[L[(latchOffset + i) * 10 + 6]]) v |= 1 << i;
    }
    return v >>> 0;
  }

  private readLatchBitsU64(latchOffset: number): bigint {
    const lo = BigInt(this.readLatchBitsU32(latchOffset, 32));
    const hi = BigInt(this.readLatchBitsU32(latchOffset + 32, 32));
    return (hi << 32n) | lo;
  }

  private readLatchBit(latchOffset: number): number {
    return this.sig[this.ir.latches[latchOffset * 10 + 6]];
  }

  private writeExt32(baseWire: number, val: number): void {
    const s = this.sig;
    const v = val >>> 0;
    for (let i = 0; i < 32; i++) s[baseWire + i] = (v >>> i) & 1;
  }

  stepCycle(): void {
    this.decodeLatchesFromParticles();

    const ext = this.ir.manifest.external_wires;
    const bus = this.ir.manifest.bus_io;
    const s = this.sig;

    if (!this.uartRxValid && this.uartRxQueue.length > 0) {
      this.uartRxByte = this.uartRxQueue.shift()! & 0xff;
      this.uartRxValid = 1;
    }
    s[ext.meip] = this.extMeip & 1;

    this.evalLevelizedPhase(this.ir.gatesFetch, this.ir.levels.comb_fetch.levels);

    if (s[bus.need_fetch]) {
      const pc = this.readLatchBitsU32(this.ir.manifest.arch_state.pc.latch_offset, 32);
      const irWord = this.mem.readWord(((pc - RV32_RAM_BASE) >>> 0) >>> 2);
      this.writeExt32(ext.instr_base, irWord);
    }

    this.evalLevelizedPhase(this.ir.gatesPre, this.ir.levels.comb_pre.levels);

    const addr = this.readWiresU32(this.busAddrWires);
    const szCode = s[bus.mem_size[0]] | (s[bus.mem_size[1]] << 1);
    const size = szCode === 0 ? 1 : szCode === 1 ? 2 : 4;

    let memVal = 0;
    if (s[bus.mem_read_ram]) {
      memVal = this.mem.loadBytes((addr - RV32_RAM_BASE) >>> 0, size);
    } else if (s[bus.mem_read_uart]) {
      if (addr === RV32_UART_BASE) {
        if (this.uartRxValid) {
          memVal = this.uartRxByte;
          this.uartRxValid = 0;
        }
      } else if (addr === RV32_UART_BASE + 5) {
        memVal = 0x60 | (this.uartRxValid ? 1 : 0);
      }
    }
    this.writeExt32(ext.mem_in_base, memVal);

    this.evalLevelizedPhase(this.ir.gatesPost, this.ir.levels.comb_post.levels);

    if (s[bus.mem_write_ram]) {
      const wdata = this.readWiresU32(this.busWdataWires);
      this.mem.storeBytes((addr - RV32_RAM_BASE) >>> 0, size, wdata);
    } else if (s[bus.mem_write_uart]) {
      const wdata = this.readWiresU32(this.busWdataWires);
      this.uartTxValid = 1;
      this.uartTxByte = wdata & 0xff;
      this.uartTxBuffer.push(this.uartTxByte);
    } else if (s[bus.mem_write_syscon]) {
      const wdata = this.readWiresU32(this.busWdataWires);
      this.sysconWritten = 1;
      this.sysconVal = wdata >>> 0;
    }

    this.settleLatches(1, 0);
    this.settleLatches(0, 0);
    this.settleLatches(0, 1);
    this.settleLatches(0, 0);
    this.encodeLatchesToParticles();

    this.totalCycles++;
    this.stateMutationSeq++;
    this.totalCoreStructuralEvals += BigInt(this.ir.manifest.counts.core_structural_evals_per_cycle);
    this.totalCoreRelaxEvals += BigInt(this.ir.manifest.counts.core_relax_evals_per_cycle);
  }

  stepInstruction(): number {
    this.uartTxValid = 0;
    this.sysconWritten = 0;
    const mActiveWire = this.ir.manifest.bus_io.m_active;
    let cyc = 0;
    do {
      this.stepCycle();
      cyc++;
    } while (this.sig[mActiveWire] && cyc < 64);
    this.totalInstructions++;
    return cyc;
  }

  advance(budget: RuntimeBudget): AdvanceResult {
    this.ensureNotDisposed();
    const t0 = performance.now();
    const maxInsns = budget.maxInstructions ?? Number.POSITIVE_INFINITY;
    const maxCycles = budget.maxCycles ?? Number.POSITIVE_INFINITY;
    const maxWallMs = budget.maxWallMs ?? Number.POSITIVE_INFINITY;
    const stopAtPrompt = Boolean(budget.stopAtPrompt);
    const txStart = this.uartTxBuffer.length;
    let insns = 0;
    let cycles = 0;
    let promptTail4 = 0;
    let promptNlHist = 0;
    let promptPrevNl = 1;
    let promptSeen = false;

    while (!this.cancelled && insns < maxInsns && cycles < maxCycles) {
      const txBeforeInsn = this.uartTxBuffer.length;
      const c = this.stepInstruction();
      insns++;
      cycles += c;
      if (stopAtPrompt && this.uartTxBuffer.length > txBeforeInsn) {
        for (let i = txBeforeInsn; i < this.uartTxBuffer.length; i++) {
          const ch = this.uartTxBuffer[i] & 0xff;
          if (ch !== 0) {
            promptNlHist = ((promptNlHist << 1) | promptPrevNl) & 0xf;
            promptTail4 = ((promptTail4 << 8) | ch) >>> 0;
            promptPrevNl = ch === 10 || ch === 13 ? 1 : 0;
            if (
              ((promptNlHist >>> 3) & 1) !== 0 &&
              (promptTail4 === 0x7e202320 || promptTail4 === 0x2f202320)
            ) {
              promptSeen = true;
            }
          }
        }
      }
      if (this.sysconWritten) break;
      if (stopAtPrompt && promptSeen) break;
      if (maxWallMs < Number.POSITIVE_INFINITY && (insns & 15) === 0) {
        if (performance.now() - t0 >= maxWallMs) break;
      }
    }

    const elapsedMs = performance.now() - t0;
    this.execMs += elapsedMs;
    return {
      instructions: insns,
      cycles,
      elapsedMs,
      uartTxBytes: Uint8Array.from(this.uartTxBuffer.slice(txStart)),
      sysconWritten: this.sysconWritten !== 0,
      sysconVal: this.sysconVal,
      cancelled: this.cancelled,
    };
  }

  readUart(): Uint8Array {
    const out = Uint8Array.from(this.uartTxBuffer);
    this.uartTxBuffer.length = 0;
    return out;
  }

  writeUart(bytes: Uint8Array): void {
    for (let i = 0; i < bytes.length; i++) {
      this.uartRxQueue.push(bytes[i]);
    }
  }

  snapshot(): Rv32ArchState {
    const a = this.ir.manifest.arch_state;
    const x = new Uint32Array(32);
    for (let r = 0; r < 32; r++) {
      x[r] = this.readLatchBitsU32(a.regs.latch_offset + r * 32, 32);
    }
    const mstatus =
      (this.readLatchBit(a.mstatus.mie.latch_offset) ? MSTATUS_MIE_BIT : 0) |
      (this.readLatchBit(a.mstatus.mpie.latch_offset) ? MSTATUS_MPIE_BIT : 0) |
      (this.readLatchBit(a.mstatus.mpp.latch_offset) ? MSTATUS_MPP_MASK : 0);
    const mie =
      (this.readLatchBit(a.mie.msie.latch_offset) ? MIP_MSIP_BIT : 0) |
      (this.readLatchBit(a.mie.mtie.latch_offset) ? MIP_MTIP_BIT : 0) |
      (this.readLatchBit(a.mie.meie.latch_offset) ? MIP_MEIP_BIT : 0);
    const mtvec =
      ((this.readLatchBitsU32(a.mtvec.base.latch_offset, a.mtvec.base.width) <<
        (a.mtvec.base.shift_left ?? 2)) |
        this.readLatchBit(a.mtvec.mode.latch_offset)) >>>
      0;
    const mcountinhibit =
      (this.readLatchBit(a.mcountinhibit.cy.latch_offset) ? 1 : 0) |
      (this.readLatchBit(a.mcountinhibit.ir.latch_offset) ? 4 : 0);

    return {
      x,
      pc: this.readLatchBitsU32(a.pc.latch_offset, 32),
      priv: this.readLatchBit(a.priv.latch_offset),
      wfi: this.readLatchBit(a.wfi.latch_offset),
      mstatus: mstatus >>> 0,
      mie: mie >>> 0,
      mtvec,
      mcounteren: this.readLatchBitsU32(a.mcounteren.latch_offset, a.mcounteren.width),
      mcountinhibit,
      mscratch: this.readLatchBitsU32(a.mscratch.latch_offset, 32),
      mepc:
        (this.readLatchBitsU32(a.mepc.latch_offset, a.mepc.width) <<
          (a.mepc.shift_left ?? 2)) >>>
        0,
      mcause: this.readLatchBitsU32(a.mcause.latch_offset, 32),
      mtval: this.readLatchBitsU32(a.mtval.latch_offset, 32),
      mcycle: this.readLatchBitsU64(a.mcycle.latch_offset),
      minstret: this.readLatchBitsU64(a.minstret.latch_offset),
      mtime: this.readLatchBitsU64(a.mtime.latch_offset),
      mtimecmp: this.readLatchBitsU64(a.mtimecmp.latch_offset),
      msip: this.readLatchBit(a.msip.latch_offset),
      lr_valid: this.readLatchBit(a.lr_valid.latch_offset),
      lr_addr:
        (this.readLatchBitsU32(a.lr_addr.latch_offset, a.lr_addr.width) <<
          (a.lr_addr.shift_left ?? 2)) >>>
        0,
      ext_meip: this.extMeip,
      uart_rx_valid: this.uartRxValid,
      uart_rx_byte: this.uartRxByte,
      uart_tx_valid: this.uartTxValid,
      uart_tx_byte: this.uartTxByte,
      syscon_val: this.sysconVal,
      syscon_written: this.sysconWritten,
    };
  }

  computeStateSha256(): string {
    return computeBrowserCanonicalStateSha256(this.snapshot(), this.mem.exportDenseWordsReadOnly());
  }

  /**
   * Read-only authoritative export of all 51 core latch particle coordinates (without mutating
   * state or advancing step counters) for R08 sapphire shadow-core Theorem A18(c) projection.
   */
  exportCoreParticlesReadOnly(): {
    floatsPerWord: number;
    wordCount: number;
    coreWords32: Uint32Array;
    coreCoords: Float32Array;
    coreWordSteps: Uint32Array;
    stateMutationSeq: number;
  } {
    const coreWords32 = new Uint32Array(this.latchWords32);
    const coreCoords = new Float32Array(this.latchWords32 * this.coreFloatsPerWord);
    const coreWordSteps = new Uint32Array(this.coreWordSteps);

    for (let w = 0; w < this.latchWords32; w++) {
      const slot = 0x70000000 + w;
      const wStep = this.coreWordSteps[w] || 1;
      if (this.coreCodec.mode === 'coordinate' && this.coreLatchCoords) {
        const off = w * this.coreFloatsPerWord;
        const slice = this.coreLatchCoords.subarray(off, off + this.coreFloatsPerWord);
        coreCoords.set(slice, off);
        coreWords32[w] = this.coreCodec.decodeWord32(slice, slot, wStep) >>> 0;
      } else if (this.coreLatchPacked) {
        const val = this.coreLatchPacked[w] >>> 0;
        coreWords32[w] = val;
        const c = this.coreCodec.encodeWord32(val, slot, wStep, w & 0xffff, w % 12);
        coreCoords.set(c, w * this.coreFloatsPerWord);
      }
    }

    return {
      floatsPerWord: this.coreFloatsPerWord,
      wordCount: this.latchWords32,
      coreWords32,
      coreCoords,
      coreWordSteps,
      stateMutationSeq: this.stateMutationSeq,
    };
  }

  observe() {
    const mStats = this.mem.stats();
    const coreJ = this.ir.manifest.counts.total_core_junctions;
    const totalParticleOps =
      this.coreParticleEncodeOps +
      this.coreParticleDecodeOps +
      mStats.particleEncodeOps +
      mStats.particleDecodeOps;
    return {
      adapter: `browser-particle-rv32-${this.coreCodec.family}-${this.coreCodec.mode}`,
      coreCodecFamily: this.coreCodec.family,
      memoryCodecFamily: this.mem.codec.family,
      actualMode: this.coreCodec.mode,
      erasureMode: this.mem.erasureMode,
      bufferOwnership: 'host-typed-array' as const,
      counts: {
        coreJunctions: coreJ,
        ramLogicalJunctions: mStats.logicalRamJunctions,
        totalLogicalJunctions: BigInt(coreJ) + mStats.logicalRamJunctions,
        instructions: this.totalInstructions,
        cycles: this.totalCycles,
        coreStructuralEvals: this.totalCoreStructuralEvals,
        coreRelaxEvals: this.totalCoreRelaxEvals,
        coreLatchWordCount: this.latchWords32,
        coreAllocatedParticles: this.latchWords32 * this.coreCodec.particlesPerWord32,
        coreParticleEncodeOps: this.coreParticleEncodeOps,
        coreParticleDecodeOps: this.coreParticleDecodeOps,
        coreParticleRoundtripOps: this.coreParticleRoundtripOps,
        totalParticleOps,
        coreDiscardedBits: this.coreDiscardedBits,
      },
      memory: mStats,
      lastCoreCoords: this.lastCoreCoords ? new Float32Array(this.lastCoreCoords) : null,
      time: {
        loadMs: this.loadMs,
        resetMs: this.resetMs,
        execMs: this.execMs,
      },
    };
  }

  cancel(): void {
    this.cancelled = true;
  }

  dispose(): void {
    this.disposed = true;
    this.loadedImage = null;
    this.loadedDtb = null;
    this.mem.reset();
  }

  private ensureNotDisposed(): void {
    if (this.disposed) {
      throw new Error('BrowserParticleRv32Machine has been disposed');
    }
  }
}

// ============================================================================
// Unified Browser Runtime Instance (`aquarius.runtime.v1`)
// ============================================================================

function lastRegexMatch(re: RegExp, text: string): RegExpExecArray | null {
  let match: RegExpExecArray | null = null;
  let cur: RegExpExecArray | null;
  while ((cur = re.exec(text)) !== null) {
    match = cur;
  }
  return match;
}

function parseGuestMeminfo(text: string): { totalKb: number | null; availKb: number | null } {
  const tot = lastRegexMatch(/MemTotal:\s+(\d+)\s+kB/gi, text);
  const avail = lastRegexMatch(/MemAvailable:\s+(\d+)\s+kB/gi, text);
  const free = lastRegexMatch(/MemFree:\s+(\d+)\s+kB/gi, text);
  if (tot || avail || free) {
    return {
      totalKb: tot ? Number(tot[1]) : null,
      availKb: avail ? Number(avail[1]) : free ? Number(free[1]) : null,
    };
  }
  const freeRow = lastRegexMatch(
    /(?:^|[\r\n])\s*Mem:\s+(\d+)\s+\d+\s+(\d+)(?:\s+\d+\s+\d+\s+(\d+))?/g,
    text
  );
  if (freeRow) {
    return {
      totalKb: Number(freeRow[1]),
      availKb: freeRow[3] !== undefined ? Number(freeRow[3]) : Number(freeRow[2]),
    };
  }
  return { totalKb: null, availKb: null };
}

let nextCpuWorkerLedgerSeq = 0;

class BrowserUnifiedRuntimeInstance implements SyncBrowserAquariusEngineInstance {
  readonly contractVersion = AQUARIUS_RUNTIME_CONTRACT_VERSION;

  private readonly ir: LoadedRv32Ir;
  private readonly policy: Required<RuntimePolicy>;
  private readonly codecFamily: 'pass_h' | 'pass_d';
  private readonly codec: BrowserParticleWordCodec;
  private readonly backendReport: BrowserBackendReport;
  private readonly telemetry = new AdaptiveTelemetryTracker();
  private readonly capacityController: MidpointCapacityController;
  private readonly prewarmScheduler: ProgressivePrewarmScheduler;
  private readonly perWorkerEstimatedBytes: number;
  private operatingPlan: WorkloadOperatingPlan;
  readonly jobQueue: RuntimeJobQueue<RuntimeWorkloadRequest, RuntimeWorkloadResult>;

  private machine: BrowserParticleRv32Machine;
  private workerPool: Array<{ machine: BrowserParticleRv32Machine; ledgerId: string }> = [];
  private spec: MachineSpec = { isa: 'rv32ima', independentEngines: 1, intraMachineWorkgroups: 1 };
  private bootPhase: BootPhase = 'compile';
  private primaryBusy = false;

  private fetchMs = 0;
  private compileMs = 0;
  private allocateMs = 0;
  private loadMs = 0;
  private resetMs = 0;
  private resetToPromptMs = 0;
  private syncOverheadMs = 0;
  private totalExecMs = 0;
  private promptReached = false;
  private guestMemTotalKb: number | null = null;
  private guestMemAvailKb: number | null = null;
  private uartTranscript = '';
  private hostMutationEpoch = 0;
  private cachedStateSha256: string | null = null;
  private cachedSha256Epoch: number | null = null;
  private cachedSha256Instructions: bigint | null = null;
  private disposed = false;

  constructor(opts: {
    ir: LoadedRv32Ir;
    codec: BrowserParticleWordCodec;
    codecFamily: 'pass_h' | 'pass_d';
    initialWorkloadKind?: WorkloadKind;
    operatingPlan?: WorkloadOperatingPlan;
    policy: Required<RuntimePolicy>;
    compileMs: number;
    fetchMs: number;
    backendReport: BrowserBackendReport;
  }) {
    this.ir = opts.ir;
    this.codec = opts.codec;
    this.codecFamily = opts.codecFamily;
    this.policy = opts.policy;
    this.compileMs = opts.compileMs;
    this.fetchMs = opts.fetchMs;
    this.backendReport = opts.backendReport;
    const hwCores =
      typeof navigator !== 'undefined' && navigator.hardwareConcurrency
        ? navigator.hardwareConcurrency
        : 8;
    const hostMemGb =
      typeof navigator !== 'undefined' && (navigator as Navigator & { deviceMemory?: number }).deviceMemory
        ? (navigator as Navigator & { deviceMemory?: number }).deviceMemory!
        : undefined;
    const density = computeDensityAccounting(
      opts.codecFamily,
      opts.backendReport.computeBackend,
      opts.policy.defaultGuestRamBytes,
      0.25
    );
    this.perWorkerEstimatedBytes =
      (51 + 32 * 1024) * density.totalResidentBytesPerWord32 + Math.round(1.5 * 1024 * 1024);
    const envelope = resolveDeviceResourceEnvelope({
      backend: opts.backendReport.computeBackend,
      isGpuBackend: opts.backendReport.isGpuCompute,
      deviceName: opts.backendReport.deviceName,
      logicalCpuCores: hwCores,
      deviceMemoryGb: hostMemGb,
      callerBudgetBytes: opts.policy.callerBudgetBytes > 0 ? opts.policy.callerBudgetBytes : null,
    });
    this.capacityController = new MidpointCapacityController({
      envelope,
      operatingPoint: opts.policy.operatingPoint,
      primaryWorkingSetReserveBytes: Math.max(
        24 * 1024 * 1024,
        Math.round(density.estimatedWorkingSetBufferBytes * 1.25)
      ),
      perWorkerEstimatedBytes: this.perWorkerEstimatedBytes,
      sharedTablesBytes: density.sharedTableBytes,
      targetInteractiveChunkMs: Math.min(16, opts.policy.stepBudgetMs),
    });
    this.operatingPlan =
      opts.operatingPlan ??
      selectWorkloadOperatingPlan({
        workloadKind: opts.initialWorkloadKind ?? 'session-default',
        operatingPoint: opts.policy.operatingPoint,
        availableBackends: [opts.backendReport.computeBackend],
        explicitCodecFamily: opts.codecFamily,
        requestedGuestRamBytes: opts.policy.defaultGuestRamBytes,
        logicalCpuCores: hwCores,
        deviceName: opts.backendReport.deviceName,
        deviceMemoryGb: hostMemGb,
        capacityController: this.capacityController,
      });

    this.machine = new BrowserParticleRv32Machine({
      ir: this.ir,
      coreCodec: this.codec,
      memoryCodec: this.codec,
      erasureMode: this.policy.erasureMode,
      pageWords: 1024,
    });
    // Critical boot path initializes ONLY primary engine 0; midpoint warm workers prewarm off boot path unless prewarmWorkers explicitly set.
    this.allocate(
      {
        isa: 'rv32ima',
        independentEngines: 1,
        intraMachineWorkgroups: 1,
      },
      this.policy.defaultGuestRamBytes
    );

    this.jobQueue = new RuntimeJobQueue<RuntimeWorkloadRequest, RuntimeWorkloadResult>({
      maxQueueDepth: this.policy.maxQueueDepth,
      backpressureMode: this.policy.backpressureMode,
      interactiveSliceBudgetMs: Math.min(12, this.policy.stepBudgetMs),
      throughputOptimumEngines: Math.min(
        this.policy.maxIndependentEngines,
        this.operatingPlan.engineSizing.throughputOptimumEngines
      ),
      economicKneeEngines: this.operatingPlan.engineSizing.economicKneeEngines,
      capacityController: this.capacityController,
      getWarmPoolSize: () => this.workerPool.length,
      ensureWarmPool: (targetWorkers) => {
        const capped = Math.min(targetWorkers, this.policy.maxIndependentEngines);
        while (this.workerPool.length < capped) {
          if (!this.tryAllocateOneWarmWorker()) break;
        }
        this.capacityController.setLiveCounts({ readyWorkers: this.workerPool.length });
        return this.workerPool.length;
      },
      reclaimIdleWorkers: (count) => {
        return this.reclaimWorkerCount(count);
      },
      executeJob: async (jobSpec, ctx) => {
        if (
          jobSpec.payload.kind === 'independent-batch' &&
          jobSpec.payload.rv32Programs &&
          jobSpec.payload.rv32Programs.length === 1
        ) {
          const p = jobSpec.payload.rv32Programs[0];
          const wIdx = Math.max(0, ctx.slotIndex - 1);
          while (this.workerPool.length <= wIdx) {
            if (!this.tryAllocateOneWarmWorker('active-worker')) {
              if (this.workerPool.length === 0) {
                throw new Error('Browser CPU worker allocation denied by memory budget');
              }
              break;
            }
          }
          const slotEntry = this.workerPool[Math.min(wIdx, this.workerPool.length - 1)];
          const wm = slotEntry.machine;
          const entryPc = (p.entryPc ?? RV32_RAM_BASE) >>> 0;
          wm.mem.reset();
          wm.writeMemory(entryPc, p.programBytes);
          wm.resetCold(entryPc);
          const tw0 = performance.now();
          const step = wm.advance({ maxInstructions: p.maxInstructions, stopOnSyscon: true });
          const wElapsed = Math.max(0.01, performance.now() - tw0);
          const actualBytes = wm.observe().memory.measuredResidentHostBytes;
          this.capacityController.getLedger().commitActual(slotEntry.ledgerId, actualBytes);
          const x10 = wm.snapshot().x[10] >>> 0;
          const outItem = {
            id: p.id,
            engineIndex: Math.min(wIdx, this.workerPool.length - 1) + 1,
            x10,
            instructions: step.instructions,
            cycles: step.cycles,
            elapsedMs: wElapsed,
            matchedExpectation: p.expectedX10 === undefined || x10 === (p.expectedX10 >>> 0),
            stateSha256: wm.computeStateSha256(),
          };
          return {
            result: {
              kind: 'independent-batch',
              elapsedMs: wElapsed,
              syncMs: 0,
              instructions: step.instructions,
              cycles: step.cycles,
              rv32BatchOutputs: [outItem],
              stateSha256: this.computeStateSha256(),
            },
            usefulWorkUnits: step.instructions,
            cycles: step.cycles,
            engineIndex: outItem.engineIndex,
            residentBytes: actualBytes,
            selectedProfileId: `${this.backendReport.computeBackend}:${this.codecFamily}:coordinate`,
          };
        }
        const res = await this.submit(jobSpec.payload);
        return {
          result: res,
          usefulWorkUnits: res.instructions,
          cycles: res.cycles,
          engineIndex: ctx.slotIndex,
          selectedProfileId: `${this.backendReport.computeBackend}:${this.codecFamily}:coordinate`,
        };
      },
    });

    this.prewarmScheduler = new ProgressivePrewarmScheduler({
      controller: this.capacityController,
      batchSize: 2,
      yieldDelayMs: 4,
      getReadyWorkerCount: () => this.workerPool.length,
      isInteractivePrimaryBusy: () =>
        this.primaryBusy || this.disposed || this.jobQueue.isPrimaryOrInteractiveBusy(),
      allocateOneWarmWorker: async (signal) => {
        if (this.disposed || signal.aborted) return { ok: false, reason: 'cancelled' };
        const ok = this.tryAllocateOneWarmWorker('warm-worker');
        if (!ok) return { ok: false, reason: 'budget_exhausted' };
        this.capacityController.setLiveCounts({ readyWorkers: this.workerPool.length });
        return { ok: true };
      },
    });

    if (this.policy.prewarmWorkers > 0) {
      for (let i = 0; i < this.policy.prewarmWorkers; i++) {
        if (!this.tryAllocateOneWarmWorker('warm-worker')) break;
      }
      this.spec = { ...this.spec, independentEngines: 1 + this.workerPool.length };
      this.capacityController.setLiveCounts({ readyWorkers: this.workerPool.length });
    } else if (this.policy.progressivePrewarm && this.policy.operatingPoint !== 'lowline') {
      void this.prewarmScheduler.start();
    }
  }

  private tryAllocateOneWarmWorker(
    role: 'warm-worker' | 'active-worker' = 'warm-worker',
    pageWords = 1024
  ): boolean {
    const ledgerId = `cpu-worker-${++nextCpuWorkerLedgerSeq}`;
    const res = this.capacityController.getLedger().tryReserve({
      engineId: ledgerId,
      role,
      bytes: this.perWorkerEstimatedBytes,
    });
    if (!res.granted) return false;
    try {
      const machine = new BrowserParticleRv32Machine({
        ir: this.ir,
        coreCodec: this.codec,
        memoryCodec: this.codec,
        erasureMode: this.policy.erasureMode,
        pageWords,
      });
      this.capacityController
        .getLedger()
        .commitActual(ledgerId, machine.observe().memory.measuredResidentHostBytes);
      this.workerPool.push({ machine, ledgerId });
      return true;
    } catch {
      this.capacityController.getLedger().release(ledgerId);
      this.capacityController.recordAllocationFailure(
        this.perWorkerEstimatedBytes,
        1 + this.workerPool.length
      );
      return false;
    }
  }

  private reclaimWorkerCount(count: number): number {
    let reclaimed = 0;
    while (this.workerPool.length > 0 && reclaimed < count) {
      const entry = this.workerPool.pop()!;
      this.capacityController.getLedger().release(entry.ledgerId);
      entry.machine.dispose();
      reclaimed += 1;
    }
    this.capacityController.setLiveCounts({ readyWorkers: this.workerPool.length });
    return reclaimed;
  }

  getOperatingPlan(
    workloadKind: WorkloadKind = 'session-default',
    queuedJobs = 1
  ): WorkloadOperatingPlan {
    const hwCores =
      typeof navigator !== 'undefined' && navigator.hardwareConcurrency
        ? navigator.hardwareConcurrency
        : 8;
    const hostMemGb =
      typeof navigator !== 'undefined' && (navigator as Navigator & { deviceMemory?: number }).deviceMemory
        ? (navigator as Navigator & { deviceMemory?: number }).deviceMemory!
        : undefined;
    this.operatingPlan = selectWorkloadOperatingPlan({
      workloadKind,
      operatingPoint: this.capacityController.getOperatingPoint(),
      availableBackends: [this.backendReport.computeBackend],
      explicitCodecFamily: this.codecFamily,
      requestedGuestRamBytes: this.machine.mem.ramBytes,
      queuedIndependentJobs: queuedJobs,
      logicalCpuCores: hwCores,
      deviceName: this.backendReport.deviceName,
      deviceMemoryGb: hostMemGb,
      capacityController: this.capacityController,
      measuredThroughputByProfileId: this.telemetry.getMeasuredThroughputMap(),
      measuredScalingSamples: this.telemetry.getMeasuredScalingSamples(),
    });
    this.jobQueue.updateOperatingLimits({
      throughputOptimumEngines: Math.min(
        this.policy.maxIndependentEngines,
        this.operatingPlan.engineSizing.throughputOptimumEngines
      ),
      economicKneeEngines: this.operatingPlan.engineSizing.economicKneeEngines,
    });
    return this.operatingPlan;
  }

  enqueueWorkload(
    workload: RuntimeWorkloadRequest,
    opts?: { id?: string; priority?: JobPriority; signal?: AbortSignal }
  ): Promise<{ jobId: string; ticket: Promise<RuntimeQueueJobRecord<RuntimeWorkloadResult>> }> {
    this.ensureLive();
    const wk: WorkloadKind = workload.kind;
    this.getOperatingPlan(wk, 1 + this.jobQueue.stats().queuedCount);
    const serialPrimaryState =
      workload.kind === 'uart-shell-command' || workload.kind === 'rv32-advance';
    return this.jobQueue.enqueue({
      id: opts?.id,
      workloadKind: wk,
      priority: opts?.priority ?? (serialPrimaryState ? 'interactive' : 'normal'),
      serialPrimaryState,
      estimatedWorkUnits: workload.budget?.maxInstructions ?? 256,
      payload: workload,
      signal: opts?.signal,
    });
  }

  getJobQueueStats(): RuntimeJobQueueStats {
    return this.jobQueue.stats();
  }

  allocate(
    machineSpec: MachineSpec,
    memoryBytes: number
  ): { allocatedEngines: number; guestRamBytes: number; addrBits: number; allocateMs: number } {
    this.ensureLive();
    const t0 = performance.now();
    const clampedBytes = Math.min(
      Math.max(4 * 1024 * 1024, memoryBytes),
      this.policy.maxGuestRamBytes
    );
    const engines = Math.min(
      Math.max(1, machineSpec.independentEngines ?? 1),
      this.policy.maxIndependentEngines
    );
    this.spec = {
      ...machineSpec,
      independentEngines: engines,
      intraMachineWorkgroups: Math.max(1, machineSpec.intraMachineWorkgroups ?? 1),
    };

    if (!this.machine || (machineSpec.pageWords !== undefined && machineSpec.pageWords !== this.machine.mem.pageWords)) {
      this.machine = new BrowserParticleRv32Machine({
        ir: this.ir,
        coreCodec: this.codec,
        memoryCodec: this.codec,
        erasureMode: this.policy.erasureMode,
        pageWords: machineSpec.pageWords ?? 1024,
      });
    }
    if (clampedBytes > this.machine.mem.ramBytes) {
      this.machine.mem.growGuestRam(clampedBytes);
    }
    const targetWorkers = Math.max(0, engines - 1);
    while (this.workerPool.length > targetWorkers) {
      const entry = this.workerPool.pop()!;
      this.capacityController.getLedger().release(entry.ledgerId);
      entry.machine.dispose();
    }
    while (this.workerPool.length < targetWorkers) {
      if (!this.tryAllocateOneWarmWorker('warm-worker', machineSpec.pageWords ?? 1024)) break;
    }
    this.capacityController.setLiveCounts({
      requestedEngines: engines,
      readyWorkers: this.workerPool.length,
    });
    this.allocateMs = performance.now() - t0;
    this.bootPhase = 'allocate';
    this.hostMutationEpoch += 1;
    return {
      allocatedEngines: 1 + this.workerPool.length,
      guestRamBytes: this.machine.mem.ramBytes,
      addrBits: this.machine.mem.ramAddrBits,
      allocateMs: this.allocateMs,
    };
  }

  loadKernel(
    image: Uint8Array,
    dtb: Uint8Array,
    fetchMs?: number
  ): { entryPc: number; dtbPa: number; loadMs: number } {
    this.ensureLive();
    if (fetchMs !== undefined) this.fetchMs = fetchMs;
    const res = this.machine.loadKernel(image, configureAquariusBootDtb(dtb, this.machine.mem.ramBytes));
    this.loadMs = res.loadMs;
    this.bootPhase = 'load';
    this.hostMutationEpoch += 1;
    return res;
  }

  resetCold(entryPc?: number): void {
    this.ensureLive();
    const t0 = performance.now();
    this.machine.resetCold(entryPc);
    this.resetMs = performance.now() - t0;
    this.resetToPromptMs = 0;
    this.syncOverheadMs = 0;
    this.totalExecMs = 0;
    this.promptReached = false;
    this.guestMemTotalKb = null;
    this.guestMemAvailKb = null;
    this.uartTranscript = '';
    this.bootPhase = 'reset';
    this.hostMutationEpoch += 1;
  }

  advance(budget: RuntimeBudget): AdvanceResult {
    this.ensureLive();
    if (this.bootPhase === 'reset' || this.bootPhase === 'load') {
      this.bootPhase = 'guest-execution-to-prompt';
    }
    this.primaryBusy = true;
    this.capacityController.setLiveCounts({ primaryActive: true });
    let res: AdvanceResult;
    try {
      res = this.machine.advance(budget);
    } finally {
      this.primaryBusy = false;
      this.capacityController.setLiveCounts({ primaryActive: false });
    }
    this.totalExecMs += res.elapsedMs;
    if (res.instructions > 0 && res.elapsedMs > 0) {
      this.capacityController.recordUsefulWorkObservation({
        engineCount: 1,
        usefulWorkUnits: res.instructions,
        elapsedMs: res.elapsedMs,
        allocatedBytes: this.machine.observe().memory.measuredResidentHostBytes,
        isPrimarySerial: true,
        verified: true,
      });
    }
    if (res.cycles > 0 || res.instructions > 0 || res.uartTxBytes.length > 0 || res.sysconWritten) {
      this.hostMutationEpoch += 1;
    }
    if (res.uartTxBytes.length > 0) {
      const chunk = new TextDecoder().decode(res.uartTxBytes);
      this.uartTranscript += chunk;
      const memParsed = parseGuestMeminfo(this.uartTranscript);
      if (memParsed.totalKb !== null) this.guestMemTotalKb = memParsed.totalKb;
      if (memParsed.availKb !== null) this.guestMemAvailKb = memParsed.availKb;
      if (!this.promptReached && /(?:^|[\r\n])(?:~|\/) # /.test(this.uartTranscript)) {
        this.promptReached = true;
        this.resetToPromptMs = this.totalExecMs;
        this.bootPhase = 'interactive';
      }
    }
    return res;
  }

  async submit(workload: RuntimeWorkloadRequest): Promise<RuntimeWorkloadResult> {
    this.ensureLive();
    const t0 = performance.now();
    if (workload.kind === 'm1-composed-gray-stride') {
      const stride = workload.m1LogicalStride ?? 1000001;
      const xform = createBrowserGrayStrideTransform(stride, 20, 1);
      const inputs = workload.m1Inputs ?? Uint32Array.from([0, 1, 42, 1048575]);
      const outputs = new Uint32Array(inputs.length);
      for (let i = 0; i < inputs.length; i++) {
        outputs[i] = xform.composeSingleSweep(inputs[i]) >>> 0;
      }
      return {
        kind: workload.kind,
        elapsedMs: performance.now() - t0,
        syncMs: 0,
        instructions: inputs.length,
        cycles: 1,
        m1Outputs: outputs,
      };
    }

    if (workload.kind === 'independent-batch' && workload.rv32Programs && workload.rv32Programs.length > 0) {
      const progs = workload.rv32Programs;
      this.getOperatingPlan('independent-batch', progs.length);
      const specs = progs.map((p) => ({
        id: p.id,
        workloadKind: 'independent-batch' as const,
        priority: 'normal' as const,
        serialPrimaryState: false,
        estimatedWorkUnits: p.maxInstructions,
        payload: { kind: 'independent-batch' as const, rv32Programs: [p] },
      }));
      const batchOut = await this.jobQueue.submitBatch(specs);
      this.spec = { ...this.spec, independentEngines: 1 + this.workerPool.length };
      const rv32BatchOutputs: NonNullable<RuntimeWorkloadResult['rv32BatchOutputs']> = [];
      let totalInsns = 0;
      let totalCycles = 0;
      for (const rec of batchOut.records) {
        const item = rec.result?.rv32BatchOutputs?.[0];
        if (item) {
          totalInsns += item.instructions;
          totalCycles += item.cycles;
          rv32BatchOutputs.push(item);
        }
      }
      const elapsed = performance.now() - t0;
      this.telemetry.recordRealWork({
        backend: this.backendReport.computeBackend,
        codecFamily: this.codecFamily,
        scheduleMode: 'coordinate',
        workloadKind: 'independent-batch',
        engineCount: Math.max(1, batchOut.peakConcurrentEngines),
        usefulWorkUnits: totalInsns,
        elapsedMs: elapsed,
      });
      this.capacityController.recordUsefulWorkObservation({
        engineCount: Math.max(1, batchOut.peakConcurrentEngines),
        usefulWorkUnits: totalInsns,
        elapsedMs: Math.max(0.05, elapsed),
        allocatedBytes: this.capacityController.getLedger().snapshot().totalReservedBytes,
        verified: true,
      });
      return {
        kind: workload.kind,
        elapsedMs: elapsed,
        syncMs: 0,
        instructions: totalInsns,
        cycles: totalCycles,
        rv32BatchOutputs,
        stateSha256: this.computeStateSha256(),
      };
    }

    if (workload.kind === 'uart-shell-command') {
      this.readUart();
      const cmd = workload.command ?? '';
      const withNl = cmd.endsWith('\n') ? cmd : `${cmd}\n`;
      this.writeUart(withNl);
      const promptRe = workload.promptPattern ?? /(?:^|[\r\n])(?:~|\/) # $|(?:^|[\r\n])\$ $/;
      const maxInsns = workload.budget?.maxInstructions ?? 500_000;
      const maxWallMs = workload.budget?.maxWallMs ?? 15_000;
      let totalInsns = 0;
      let totalCycles = 0;
      let out = '';
      const startWall = performance.now();
      while (totalInsns < maxInsns && performance.now() - startWall < maxWallMs) {
        const stepInsns = Math.min(256, maxInsns - totalInsns);
        const r = this.advance({ maxInstructions: stepInsns });
        this.readUart();
        totalInsns += r.instructions;
        totalCycles += r.cycles;
        if (r.uartTxBytes.length > 0) {
          out += new TextDecoder().decode(r.uartTxBytes);
          if (promptRe.test(out)) {
            this.bootPhase = 'interactive';
            break;
          }
        }
        if (r.cancelled || r.sysconWritten || r.cycles === 0) break;
      }
      return {
        kind: workload.kind,
        elapsedMs: performance.now() - t0,
        syncMs: 0,
        instructions: totalInsns,
        cycles: totalCycles,
        uartOutput: out,
        stateSha256: this.computeStateSha256(),
      };
    }

    const r = this.advance(workload.budget ?? { maxInstructions: 256 });
    const drained = this.readUart();
    return {
      kind: workload.kind,
      elapsedMs: r.elapsedMs,
      syncMs: 0,
      instructions: r.instructions,
      cycles: r.cycles,
      uartOutput: drained.length > 0 ? new TextDecoder().decode(drained) : '',
      stateSha256: this.computeStateSha256(),
    };
  }

  readUart(): Uint8Array {
    this.ensureLive();
    return this.machine.readUart();
  }

  writeUart(bytes: Uint8Array | string): void {
    this.ensureLive();
    const raw = typeof bytes === 'string' ? new TextEncoder().encode(bytes) : bytes;
    if (raw.length > 0) {
      this.machine.writeUart(raw);
      this.hostMutationEpoch += 1;
    }
  }

  readMemory(physAddr: number, length: number): Uint8Array {
    this.ensureLive();
    const out = new Uint8Array(length);
    const ofsBase = (physAddr >>> 0) - RV32_RAM_BASE;
    for (let i = 0; i < length; i++) {
      out[i] = this.machine.mem.loadBytes(ofsBase + i, 1) & 0xff;
    }
    return out;
  }

  writeMemory(physAddr: number, data: Uint8Array): void {
    this.ensureLive();
    if (data.length > 0) {
      this.machine.writeMemory(physAddr, data);
      this.hostMutationEpoch += 1;
    }
  }

  growMemory(newGuestBytes: number): { oldBytes: number; newBytes: number; addrBits: number } {
    this.ensureLive();
    const res = this.machine.mem.growGuestRam(newGuestBytes);
    if (res.newBytes !== res.oldBytes) {
      this.hostMutationEpoch += 1;
    }
    return res;
  }

  snapshot(): Rv32ArchState {
    this.ensureLive();
    return this.machine.snapshot();
  }

  computeStateSha256(): string {
    this.ensureLive();
    if (this.cachedStateSha256 !== null && this.cachedSha256Epoch === this.hostMutationEpoch) {
      return this.cachedStateSha256;
    }
    const sha = this.machine.computeStateSha256();
    this.cachedStateSha256 = sha;
    this.cachedSha256Epoch = this.hostMutationEpoch;
    this.cachedSha256Instructions = this.machine.totalInstructions;
    return sha;
  }

  getStateSha256Status(): StateSha256Freshness {
    this.ensureLive();
    const isFresh =
      this.cachedStateSha256 !== null && this.cachedSha256Epoch === this.hostMutationEpoch;
    return {
      sha256: this.cachedStateSha256,
      isFresh,
      computedAtInstructions: this.cachedSha256Instructions,
      currentInstructions: this.machine.totalInstructions,
      mutationEpoch: this.hostMutationEpoch,
      computedAtEpoch: this.cachedSha256Epoch,
    };
  }

  exportAuthoritativeCoreParticles(): AuthoritativeCoreParticleExport {
    this.ensureLive();
    const core = this.machine.exportCoreParticlesReadOnly();
    const snap = this.machine.snapshot();
    return {
      codecFamily: this.codecFamily,
      actualMode: this.codec.mode,
      computeBackend: this.backendReport.computeBackend,
      isGpuCompute: this.backendReport.isGpuCompute,
      floatsPerWord: core.floatsPerWord,
      wordCount: core.wordCount,
      coreWords32: core.coreWords32,
      coreCoords: core.coreCoords,
      coreWordSteps: core.coreWordSteps,
      instructions: this.machine.totalInstructions,
      cycles: this.machine.totalCycles,
      pc: snap.pc >>> 0,
      x10: snap.x[10] >>> 0,
      stateMutationSeq: core.stateMutationSeq,
      codec: this.codec,
    };
  }

  observe(): RuntimeObservation {
    this.ensureLive();
    const dagLevels =
      this.ir.levels.comb_fetch.num_levels +
      this.ir.levels.comb_pre.num_levels +
      this.ir.levels.comb_post.num_levels;

    const resetToPrefix = this.totalExecMs;
    const overhead = this.fetchMs + this.compileMs + this.allocateMs + this.loadMs + this.resetMs;
    const resetToPrompt = this.promptReached ? this.resetToPromptMs : null;
    const clickToPrompt = resetToPrompt === null ? null : overhead + resetToPrompt;
    const clickToPrefix = overhead + resetToPrefix;

    const pObs = this.machine.observe();
    const mem = pObs.memory;
    const committedBytes = mem.allocatedWords * 4;
    const availBytes = Math.max(0, mem.logicalGuestBytes - committedBytes);
    const totalAllocatedParticles = pObs.counts.coreAllocatedParticles + mem.allocatedParticles;

    const margin: RuntimeErrorMargin =
      this.codecFamily === 'pass_h'
        ? {
            minSafetyMargin: 11.84,
            marginPsi: 13.02,
            marginLam: 11.84,
            marginShell: 11.95,
            observedErrors: 0,
          }
        : {
            minSafetyMargin: 16.0,
            marginPsi: 16.0,
            marginLam: 16.0,
            marginShell: 16.0,
            observedErrors: 0,
          };

    const rwBytes = Number(mem.totalWordReads + mem.totalWordWrites) * 4;
    const bw = this.totalExecMs > 0.05 ? Math.round(rwBytes / (this.totalExecMs / 1000)) : null;

    return {
      contractVersion: AQUARIUS_RUNTIME_CONTRACT_VERSION,
      adapter: pObs.adapter,
      backend: this.backendReport.computeBackend,
      isGpuCompute: this.backendReport.isGpuCompute,
      renderBackendHint: this.backendReport.renderBackendHint,
      deviceName: this.backendReport.deviceName,
      actualMode: this.backendReport.actualMode,
      bufferOwnership: this.backendReport.bufferOwnership,
      bootPhase: this.bootPhase,
      coldBootDefault: true,
      promptReached: this.promptReached,
      fallbackReason: this.backendReport.fallbackReason,
      allocation: {
        isa: this.spec.isa,
        independentEngines: this.spec.independentEngines ?? 1,
        intraMachineWorkgroups: this.spec.intraMachineWorkgroups ?? 1,
      },
      counts: {
        coreLogicalJunctions: pObs.counts.coreJunctions,
        ramLogicalJunctions: pObs.counts.ramLogicalJunctions,
        totalLogicalJunctions: pObs.counts.totalLogicalJunctions,
        dagCriticalPathLevels: dagLevels,
        instructions: pObs.counts.instructions,
        cycles: pObs.counts.cycles,
        coreStructuralEvals: pObs.counts.coreStructuralEvals,
        coreRelaxEvals: pObs.counts.coreRelaxEvals,
        ramJunctionEvals: mem.totalJunctionEvals,
        coreAllocatedParticles: pObs.counts.coreAllocatedParticles,
        totalAllocatedParticles,
        particleEncodeOps: pObs.counts.coreParticleEncodeOps + mem.particleEncodeOps,
        particleDecodeOps: pObs.counts.coreParticleDecodeOps + mem.particleDecodeOps,
        particleRoundtripOps: pObs.counts.coreParticleRoundtripOps + mem.particleRoundtripOps,
        totalParticleOps: pObs.counts.totalParticleOps,
        coreDiscardedBits: pObs.counts.coreDiscardedBits,
      },
      memory: {
        requestedGuestBytes: mem.logicalGuestBytes,
        committedGuestBytes: committedBytes,
        availableGuestBytes: availBytes,
        guestMeminfoTotalKb: this.guestMemTotalKb,
        guestMeminfoAvailableKb: this.guestMemAvailKb,
        addrBits: mem.addrBits,
        allocatedPages: mem.allocatedPages,
        dirtyPages: mem.dirtyPages,
        allocatedParticles: mem.allocatedParticles,
        particlesPerPage: mem.particlesPerPage,
        packingMode: mem.packingMode,
        bitsPerParticle: mem.bitsPerParticle,
        usableIntegerBitsPerParticle: mem.usableIntegerBitsPerParticle,
        usableGuestPayloadBitsPerParticle: mem.usableGuestPayloadBitsPerParticle,
        usableGuestPayloadBytesPerParticle: mem.usableGuestPayloadBytesPerParticle,
        effectiveParticlesPerWord32: mem.effectiveParticlesPerWord32,
        logicalEncodedBits: Math.round(totalAllocatedParticles * mem.bitsPerParticle),
        logicalRamJunctions: mem.logicalRamJunctions,
        evalsPerWordRead: mem.evalsPerWordRead,
        measuredResidentHostBytes: mem.measuredResidentHostBytes,
        measuredGpuBufferBytes: 0,
        sharedTableBytes: mem.sharedTableBytes,
        erasureMode: mem.erasureMode,
        retainedAncillaBits: mem.retainedAncillaBits,
        discardedBits: mem.discardedBits,
        bandwidthBytesPerSec: bw,
        accounting: mem.accounting,
      },
      timings: {
        fetchMs: this.fetchMs,
        compileMs: this.compileMs,
        allocateMs: this.allocateMs,
        loadMs: this.loadMs,
        resetMs: this.resetMs,
        resetToPrefixMs: resetToPrefix,
        resetToPromptMs: resetToPrompt,
        syncOverheadMs: this.syncOverheadMs,
        clickToPrefixMs: clickToPrefix,
        clickToPromptMs: clickToPrompt,
        totalExecMs: this.totalExecMs,
      },
      errorMargin: margin,
      sampleCoords: pObs.lastCoreCoords,
      stateSha256Status: this.getStateSha256Status(),
      schedule: {
        scheduleMode: 'levelized-nand',
        combOpsPerCycle: this.ir.manifest.counts.combinational_junctions,
        combLevelsPerCycle: dagLevels,
        combBarriersPerCycle: dagLevels,
        baselineRawBarriers: 503,
        barrierReductionVs503: 1,
        workgroupSize: 1,
        workgroupSramBytes: 0,
        zeroAtomicSram: true,
        isSoftwareFallback: false,
        measurementClass: 'cpu-reference',
        warmBufferReuseHits: 0,
        warmBufferAllocations: 0,
      },
      operatingPolicy: {
        policy: 'peak-sustained-useful-throughput',
        workloadKind: this.operatingPlan.workloadKind,
        chosenProfileId: `${this.backendReport.computeBackend}:${this.codecFamily}:coordinate`,
        codecFamily: this.codecFamily,
        economicKneeEngines: this.operatingPlan.engineSizing.economicKneeEngines,
        throughputOptimumEngines: this.operatingPlan.engineSizing.throughputOptimumEngines,
        warmPoolWorkers: this.workerPool.length,
        idleBackgroundLoops: 0,
        fakeSeedWorkItems: 0,
        densitySelectionReason: this.operatingPlan.reason,
        queueStats: this.jobQueue.stats(),
        capacityTelemetry: this.capacityController.snapshot(),
      },
    };
  }

  getCapacityTelemetry(): CapacityTelemetrySnapshot {
    return this.capacityController.snapshot();
  }

  setOperatingPoint(point: PerformanceOperatingPoint): CapacityTelemetrySnapshot {
    if (point === 'lowline') {
      this.prewarmScheduler.cancel();
      this.capacityController.setOperatingPoint('lowline');
      this.reclaimIdleWorkers();
      this.getOperatingPlan('session-default', 1);
      return this.capacityController.snapshot();
    }
    this.capacityController.setOperatingPoint('midpoint-elastic');
    this.getOperatingPlan('session-default', 1);
    if (this.policy.progressivePrewarm && !this.disposed) {
      void this.prewarmScheduler.start();
    }
    return this.capacityController.snapshot();
  }

  setThermalState(thermalState: ThermalPressureState): CapacityTelemetrySnapshot {
    this.capacityController.setThermalState(thermalState);
    if (thermalState === 'critical' || thermalState === 'serious') {
      if (thermalState === 'critical') this.prewarmScheduler.cancel();
      this.reclaimIdleWorkers({ idlePressure: true });
    }
    this.getOperatingPlan('session-default', 1);
    return this.capacityController.snapshot();
  }

  reclaimIdleWorkers(opts?: { idlePressure?: boolean }): {
    reclaimed: number;
    remainingWarmWorkers: number;
    snapshot: CapacityTelemetrySnapshot;
  } {
    this.capacityController.setLiveCounts({ readyWorkers: this.workerPool.length });
    const plan = this.capacityController.computeIdleReclaimCount(this.workerPool.length, opts);
    const reclaimed = plan.reclaimCount > 0 ? this.reclaimWorkerCount(plan.reclaimCount) : 0;
    return {
      reclaimed,
      remainingWarmWorkers: this.workerPool.length,
      snapshot: this.capacityController.snapshot(),
    };
  }

  cancel(): void {
    if (!this.disposed) {
      this.prewarmScheduler.cancel();
      this.jobQueue.cancelAll();
      this.machine.cancel();
      for (const w of this.workerPool) w.machine.cancel();
    }
  }

  dispose(): void {
    if (!this.disposed) {
      this.disposed = true;
      this.prewarmScheduler.cancel();
      this.jobQueue.dispose();
      for (const w of this.workerPool) {
        this.capacityController.getLedger().release(w.ledgerId);
        w.machine.dispose();
      }
      this.workerPool.length = 0;
      this.capacityController.setLiveCounts({ activeWorkers: 0, readyWorkers: 0 });
      this.machine.dispose();
    }
  }

  private ensureLive(): void {
    if (this.disposed) {
      throw new Error('BrowserAquariusEngineInstance has been disposed');
    }
  }
}

// ============================================================================
// Public Browser Runtime Entrypoint (`browserRuntime.create(...)`)
// ============================================================================

// Auto-register the Wave 007 WebGPU WGSL RV32 GPU-private compute driver
registerBrowserGpuRv32Driver(createWebGpuRv32Driver());

export interface BrowserRuntimeFactory {
  readonly version: typeof AQUARIUS_RUNTIME_CONTRACT_VERSION;
  create(
    device: BrowserRuntimeDeviceSpec & { backend: 'cpu-particle' | 'cpu-reference' },
    policy?: RuntimePolicy
  ): Promise<SyncBrowserAquariusEngineInstance>;
  create(
    device?: BrowserRuntimeDeviceSpec,
    policy?: RuntimePolicy
  ): Promise<BrowserAquariusEngineInstance>;
}

export const browserRuntime: BrowserRuntimeFactory = {
  version: AQUARIUS_RUNTIME_CONTRACT_VERSION,

  async create(
    device: BrowserRuntimeDeviceSpec = {},
    policy: RuntimePolicy = {}
  ): Promise<any> {
    const tCompile0 = performance.now();
    const fullPolicy: Required<RuntimePolicy> = {
      erasureMode: policy.erasureMode ?? 'discard-labeled',
      defaultGuestRamBytes: policy.defaultGuestRamBytes ?? 16 * 1024 * 1024,
      // Flagship default: bounded by RV32 addressing & actual device limits (not an artificial 64 MiB cap)
      maxGuestRamBytes: policy.maxGuestRamBytes ?? 1024 * 1024 * 1024,
      // Bounded dynamically by WebGPU maxComputeWorkgroupsPerDimension (65,535) & device memory headroom
      maxIndependentEngines: policy.maxIndependentEngines ?? 65535,
      stepBudgetMs: policy.stepBudgetMs ?? 32,
      allowFallback: policy.allowFallback ?? true,
      allowLabeledRestore: policy.allowLabeledRestore ?? false,
      maxQueueDepth: policy.maxQueueDepth ?? 1024,
      backpressureMode: policy.backpressureMode ?? 'reject',
      prewarmWorkers: policy.prewarmWorkers ?? -1,
      operatingPoint: policy.operatingPoint ?? 'midpoint-elastic',
      progressivePrewarm: policy.progressivePrewarm ?? (policy.prewarmWorkers === undefined),
      callerBudgetBytes: policy.callerBudgetBytes ?? 0,
    };

    const assets =
      device.preloadedAssets ??
      (await loadRuntimeFixturesViaLoader(
        device.assetLoader ?? createFetchAssetLoader(device.baseUrl),
        { verifyIrHashes: device.verifyIrHashes ?? true }
      ));

    const pref = device.backend ?? 'auto';
    let driverFailureDetail: string | null = null;

    if (pref === 'auto' || pref === 'webgpu') {
      for (const drv of registeredBrowserGpuDrivers) {
        let supported = false;
        try {
          supported = await drv.isSupported(device);
        } catch (err) {
          driverFailureDetail = err instanceof Error ? err.message : String(err);
          supported = false;
        }
        if (!supported) {
          if (drv.probeReason) {
            const reason = drv.probeReason(device);
            if (reason) driverFailureDetail = reason;
          }
          continue;
        }
        try {
          const hwCoresWg =
            typeof navigator !== 'undefined' && navigator.hardwareConcurrency
              ? navigator.hardwareConcurrency
              : 8;
          const hostMemGbWg =
            typeof navigator !== 'undefined' && (navigator as Navigator & { deviceMemory?: number }).deviceMemory
              ? (navigator as Navigator & { deviceMemory?: number }).deviceMemory!
              : 8;
          const wgPlan = selectWorkloadOperatingPlan({
            workloadKind: device.workloadKind ?? 'session-default',
            availableBackends: ['webgpu-wgsl', 'cpu-fp32-particle'],
            explicitCodecFamily: device.codecFamily,
            requestedGuestRamBytes: fullPolicy.defaultGuestRamBytes,
            safeResidentBudgetBytes: Math.max(128 * 1024 * 1024, Math.floor(hostMemGbWg * 1024 * 1024 * 1024 * 0.75)),
            logicalCpuCores: hwCoresWg,
          });
          const compileMs = performance.now() - tCompile0;
          return await drv.createInstance(
            {
              ...device,
              codecFamily: device.codecFamily ?? wgPlan.chosenCodecFamily,
              scheduleMode: device.scheduleMode ?? 'auto',
              preloadedAssets: assets,
            },
            fullPolicy,
            assets.ir,
            assets.geometry,
            compileMs
          );
        } catch (err) {
          driverFailureDetail = err instanceof Error ? err.message : String(err);
          if (pref === 'webgpu' && !fullPolicy.allowFallback) {
            throw err;
          }
        }
      }
      if (pref === 'webgpu' && !fullPolicy.allowFallback) {
        throw new Error(
          `Requested GPU compute backend 'webgpu' is unavailable${
            driverFailureDetail ? ` (${driverFailureDetail})` : ''
          } and allowFallback=false`
        );
      }
    }

    const backendReport = await probeBrowserComputeBackend({
      ...device,
      backend: pref === 'webgpu' ? 'cpu-particle' : pref,
    });
    const finalReport: BrowserBackendReport =
      driverFailureDetail && pref === 'webgpu'
        ? {
            ...backendReport,
            fallbackReason: `Requested 'webgpu' driver unavailable (${driverFailureDetail}); fell back to ${backendReport.label}`,
          }
        : backendReport;
    const hwCores =
      typeof navigator !== 'undefined' && navigator.hardwareConcurrency
        ? navigator.hardwareConcurrency
        : 8;
    const hostMemGb =
      typeof navigator !== 'undefined' && (navigator as Navigator & { deviceMemory?: number }).deviceMemory
        ? (navigator as Navigator & { deviceMemory?: number }).deviceMemory!
        : undefined;
    const operatingPlan = selectWorkloadOperatingPlan({
      workloadKind: device.workloadKind ?? 'session-default',
      operatingPoint: fullPolicy.operatingPoint,
      availableBackends: [finalReport.computeBackend],
      explicitCodecFamily: device.codecFamily,
      requestedGuestRamBytes: fullPolicy.defaultGuestRamBytes,
      safeResidentBudgetBytes: fullPolicy.callerBudgetBytes > 0 ? fullPolicy.callerBudgetBytes : undefined,
      logicalCpuCores: hwCores,
      deviceName: finalReport.deviceName,
      deviceMemoryGb: hostMemGb,
    });
    const codecFamily = operatingPlan.chosenCodecFamily;
    const codecMode: 'coordinate' | 'packed-coordinate-roundtrip' =
      finalReport.actualMode === 'packed-coordinate-roundtrip'
        ? 'packed-coordinate-roundtrip'
        : 'coordinate';

    const codec: BrowserParticleWordCodec =
      codecFamily === 'pass_d'
        ? createBrowserPassDWordCodec(assets.geometry.passD, { mode: codecMode })
        : createBrowserPassHWordCodec(assets.geometry.passH, {
            bp: 18,
            bl: 20,
            ks: 65536,
            useVessel: true,
            mode: codecMode,
          });

    const compileMs = performance.now() - tCompile0;
    return new BrowserUnifiedRuntimeInstance({
      ir: assets.ir,
      codec,
      codecFamily,
      initialWorkloadKind: device.workloadKind ?? 'session-default',
      policy: fullPolicy,
      compileMs,
      fetchMs: assets.fetchMs ?? 0,
      backendReport: finalReport,
    });
  },
};
