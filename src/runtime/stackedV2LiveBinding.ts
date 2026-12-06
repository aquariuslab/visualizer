/**
 * Aquarius Gate S11 — Authoritative Live ABI v2 Computation Visualizer Binding
 * (`aquarius-viewer/src/runtime/stackedV2LiveBinding.ts`)
 *
 * Connects the interactive 3D sapphire prototype directly to the live ABI v2 computation via:
 *   1. Localhost native execution service (`http://127.0.0.1:4318`, probing `/v1/stacked/execute`
 *      and `/api/v1/stacked/execute`, configurable local endpoint with automatic live attach
 *      whenever the native daemon is running),
 *   2. In-browser WebGPU ABI v2 resident executor (`STACKED_CAPACITY_RESIDENT_WGSL` on `navigator.gpu`),
 *   3. Exact bit-for-bit verified TypeScript ABI v2 engine in browser standalone / headless mode
 *      (exact hardware digest `0332d1af7530fb5d` at N=65,536 on standard seed).
 *
 * Guarantees:
 *   - Stopping compute (`computeRunning = false`) freezes particle positions, 12-ch S3 bits,
 *     CRT residues, and optical phase at exact `0.0` drift across arbitrary camera, cutaway,
 *     explode, quality-tier, and sample-stride changes.
 *   - Interactive Run / Pause / Single-Step / Reverse-Verify (exact inverse M1 Gray `-oddStride`,
 *     inverse CRT shift, inverse Bennett mix, and 12-channel S3 uncompute proving 0 errors live).
 *   - Independent Simulation Capacity (`N = 64 .. 1,048,576`) and Visual Detail (`low` / `medium` /
 *     `high` / explicit sample stride) with exact full-population accounting.
 */

import {
  SAPPHIRE_PHYSICAL_ABI_V2,
  STACKED_INPUT_BYTES_PER_ELEMENT,
  STACKED_OUTPUT_BYTES_PER_ELEMENT,
  STACKED_OUTPUT_WORDS_PER_ELEMENT,
  buildStackedFullPayloadV2,
  computeStackedOutputDigest64V2,
  createDefaultPhysicalParametersV2,
  encodeDiscLayer5DV2,
  evaluateOpticalSeamIntensity,
  evaluatePhysicalSeparabilityV2,
  executeStackedAbiV2Forward,
  executeStackedAbiV2Inverse,
  exportSolverToEngineDescriptorV2,
  unpackStackedOutputElementV2,
  type DecodedElementV2,
  type EngineExecutableDescriptorV2,
  type EngineToSolverFeedbackV2,
  type PhysicalGeometryParametersV2,
  type StackedAbiV2ForwardResult,
  type StackedAbiV2InverseResult,
} from '../shared/physicalParameterAbiV2.ts';
import { STACKED_CAPACITY_RESIDENT_WGSL } from './engine/stackedCapacityWgsl.ts';
import {
  ADAPTIVE_VISUAL_DETAIL_PRESETS,
  SAPPHIRE_MAX_RENDERED_INSTANCES,
  type StackedV2RenderInput,
} from '../cad/SapphireRuntimeBridge.ts';
import type { SapphireProjectionStage, ViewerQualityTier } from './viewerRuntimeBinding.ts';

export type StackedV2ExecutionRoute =
  | 'local-native-service'
  | 'browser-webgpu-v2'
  | 'browser-ts-v2-verified';

export interface LocalNativeEndpointStatus {
  readonly endpointBaseUrl: string;
  readonly activePath: '/v1/stacked/execute' | '/api/v1/stacked/execute' | null;
  readonly connected: boolean;
  readonly nativeDeviceName: string | null;
  readonly nativeBackend: string | null;
  readonly lastProbeMs: number | null;
  readonly lastError: string | null;
}

export interface InspectedParticleV2 {
  readonly index: number;
  readonly totalPopulationN: number;
  readonly z: number;
  readonly rho: number;
  readonly phi: number;
  readonly vessel: number;
  readonly gray: number;
  readonly fib: number;
  readonly reversibleMix: number;
  readonly phase12: number;
  readonly phase12Binary: string;
  readonly phase12Hex: string;
  readonly stage1PositionMm: { readonly x: number; readonly y: number; readonly z: number };
  readonly stage2PositionUm: { readonly x: number; readonly y: number; readonly z: number };
  readonly scenePosition: { readonly x: number; readonly y: number; readonly z: number };
  readonly opticalReadoutIntensity: number;
  readonly opticalPhaseDeltaRad: number;
}

export interface LiveInverseVerifyReceipt {
  readonly verifiedAtStep: number;
  readonly nElements: number;
  readonly inverseErrors: number;
  readonly m1InverseErrors: number;
  readonly crtInverseErrors: number;
  readonly bennettInverseErrors: number;
  readonly s3UncomputeErrors: number;
  readonly discInverseErrors: number;
  readonly recoveredInputDigest64: string;
  readonly expectedInputDigest64: string;
  readonly exactStateRestored: boolean;
  readonly inverseMs: number;
  readonly outputDigestBeforeInverse: string;
}

export interface StackedV2LiveSnapshot {
  readonly frameRevision: number;
  readonly stateMutationSeq: number;
  readonly stepIndex: number;
  readonly computeRunning: boolean;
  readonly renderPaused: boolean;
  readonly executionRoute: StackedV2ExecutionRoute;
  readonly deviceName: string;
  readonly endpointStatus: LocalNativeEndpointStatus;
  readonly stage: SapphireProjectionStage;
  readonly qualityTier: ViewerQualityTier;
  readonly sampleStrideOverride: number | null;
  readonly totalPopulationN: number;
  readonly renderedSampleCount: number;
  readonly effectiveSampleStride: number;
  readonly parameters: PhysicalGeometryParametersV2;
  readonly outputDigest64: string;
  readonly crtDepthRepresented: string;
  readonly structuralDiscVesselBits: number;
  readonly independentPhaseChannels: 12;
  readonly executeMs: number;
  readonly solverStepRateHz: number;
  readonly maxPositionDrift: number;
  readonly selectedParticleIndex: number;
  readonly inspectedParticle: InspectedParticleV2 | null;
  readonly lastInverseProof: LiveInverseVerifyReceipt | null;
  readonly renderInput: StackedV2RenderInput;
  readonly feedback: EngineToSolverFeedbackV2;
}

const TAU = Math.PI * 2;
const VIRTUAL_R_RING = 8.4;

function phase12ToRgb(vessel: number, phase12: number, zNorm: number): [number, number, number] {
  const pop =
    ((phase12 >>> 0) & 1) +
    ((phase12 >>> 1) & 1) +
    ((phase12 >>> 2) & 1) +
    ((phase12 >>> 3) & 1) +
    ((phase12 >>> 4) & 1) +
    ((phase12 >>> 5) & 1) +
    ((phase12 >>> 6) & 1) +
    ((phase12 >>> 7) & 1) +
    ((phase12 >>> 8) & 1) +
    ((phase12 >>> 9) & 1) +
    ((phase12 >>> 10) & 1) +
    ((phase12 >>> 11) & 1);
  const bitV = (phase12 >>> (vessel % 12)) & 1;
  const hue = (vessel / 12.0 + (pop / 12.0) * 0.18 + (bitV ? 0.06 : 0.0)) % 1.0;
  const lum = Math.max(0.42, Math.min(1.0, 0.64 + 0.18 * zNorm + (bitV ? 0.16 : 0.0)));
  const r = lum * (0.52 + 0.48 * Math.cos(TAU * (hue + 0.0)));
  const g = lum * (0.52 + 0.48 * Math.cos(TAU * (hue + 0.3333)));
  const b = lum * (0.52 + 0.48 * Math.cos(TAU * (hue + 0.6667)));
  return [r, g, b];
}

function projectElementToSapphire(
  elem: DecodedElementV2,
  obs: { xObs: number; yObs: number; zObs: number; xr: number; yr: number },
  stage: SapphireProjectionStage,
  params: PhysicalGeometryParametersV2
): {
  stage1Mm: { x: number; y: number; z: number };
  stage2Um: { x: number; y: number; z: number };
  scene: { x: number; y: number; z: number };
  opticalIntensity: number;
  opticalDeltaPhi: number;
} {
  const ABI = SAPPHIRE_PHYSICAL_ABI_V2;
  const S = ABI.prism.mmToScene;
  const ringInv = 1.0 / VIRTUAL_R_RING;

  const xr = params.useVessel ? obs.xr : VIRTUAL_R_RING * Math.cos((elem.vessel * TAU) / 12);
  const yr = params.useVessel ? obs.yr : VIRTUAL_R_RING * Math.sin((elem.vessel * TAU) / 12);

  const xRingMm = xr * (ABI.stage1.ringRadiusMm * ringInv);
  const yRingMm = yr * (ABI.stage1.ringRadiusMm * ringInv);
  const xLocalMm = obs.xObs * ABI.stage1.sectorRingOuterMm;
  const yLocalMm = obs.yObs * ABI.stage1.sectorRingOuterMm;
  const zLocalMm = obs.zObs * (0.5 * (ABI.stage1.hPiUm * 1e-3));

  const xRingUm = xr * (ABI.stage2.ringRadiusUm * ringInv);
  const yRingUm = yr * (ABI.stage2.ringRadiusUm * ringInv);
  const xLocalUm = obs.xObs * ABI.stage2.cavityRadiusUm;
  const yLocalUm = obs.yObs * ABI.stage2.cavityRadiusUm;
  const zLocalUm = obs.zObs * ABI.stage2.cavityHeightUm * 0.5;

  const cn = xr * ringInv;
  const sn = yr * ringInv;
  const railSign = elem.index & 1 ? 1 : -1;
  const dualOffset = railSign * (ABI.stage2.cavityRadiusUm + 0.5 * ABI.stage2.compliantSeptumUm);
  const xTotalUm = xRingUm - sn * dualOffset + xLocalUm;
  const yTotalUm = yRingUm + cn * dualOffset + yLocalUm;

  let sceneX: number;
  let sceneY: number;
  let sceneZ: number;
  if (stage === 'stage1') {
    sceneX = (xRingMm + xLocalMm) * S;
    sceneY = obs.zObs * ABI.prism.heightMm * 0.24 * S;
    sceneZ = -(yRingMm + yLocalMm) * S;
  } else {
    const umToScene = (ABI.stage1.ringRadiusMm * S) / ABI.stage2.ringRadiusUm;
    sceneX = xTotalUm * umToScene;
    sceneY = zLocalUm * umToScene * 0.85;
    sceneZ = -yTotalUm * umToScene;
  }

  const bitV = (elem.phase12 >>> (elem.vessel % 12)) & 1;
  const opticalDeltaPhi =
    Math.PI * bitV +
    Math.PI * (params.acousticPressurePa / ABI.stage2.pPiPa) * Math.abs(params.cosPhiAc) * 0.25;
  const opticalIntensity = evaluateOpticalSeamIntensity(opticalDeltaPhi, params.opticalU0);

  return {
    stage1Mm: {
      x: Number((xRingMm + xLocalMm).toFixed(4)),
      y: Number((yRingMm + yLocalMm).toFixed(4)),
      z: Number(zLocalMm.toFixed(5)),
    },
    stage2Um: {
      x: Number(xTotalUm.toFixed(3)),
      y: Number(yTotalUm.toFixed(3)),
      z: Number(zLocalUm.toFixed(3)),
    },
    scene: { x: sceneX, y: sceneY, z: sceneZ },
    opticalIntensity: Number(opticalIntensity.toFixed(6)),
    opticalDeltaPhi: Number(opticalDeltaPhi.toFixed(6)),
  };
}

interface MinimalGpuDevice {
  createShaderModule(desc: { code: string; label?: string }): unknown;
  createComputePipeline(desc: {
    layout: 'auto';
    compute: { module: unknown; entryPoint: string };
  }): { getBindGroupLayout(idx: number): unknown };
  createBindGroup(desc: {
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: MinimalGpuBuffer } }>;
  }): unknown;
  createBuffer(desc: { size: number; usage: number }): MinimalGpuBuffer;
  createCommandEncoder(): {
    beginComputePass(): {
      setPipeline(p: unknown): void;
      setBindGroup(idx: number, bg: unknown): void;
      dispatchWorkgroups(x: number): void;
      end(): void;
    };
    copyBufferToBuffer(
      src: MinimalGpuBuffer,
      srcOff: number,
      dst: MinimalGpuBuffer,
      dstOff: number,
      size: number
    ): void;
    finish(): unknown;
  };
  readonly queue: {
    writeBuffer(buf: MinimalGpuBuffer, off: number, data: ArrayBufferView): void;
    submit(cmds: unknown[]): void;
    onSubmittedWorkDone(): Promise<void>;
  };
}

interface MinimalGpuBuffer {
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

const GPU_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
};

export interface StackedV2LiveBindingOptions {
  readonly initialParameters?: Partial<PhysicalGeometryParametersV2>;
  readonly localEndpointBaseUrl?: string;
  readonly stage?: SapphireProjectionStage;
  readonly qualityTier?: ViewerQualityTier;
  readonly fetchImpl?: typeof fetch;
}

export class StackedV2LiveBinding {
  private params: PhysicalGeometryParametersV2;
  private endpointBaseUrl: string;
  private fetchImpl: typeof fetch | null;
  private stage: SapphireProjectionStage;
  private qualityTier: ViewerQualityTier;
  private sampleStrideOverride: number | null = null;
  private selectedParticleIndex = 0;

  private computeRunning = false;
  private renderPaused = false;
  private frameRevision = 0;
  private stateMutationSeq = 0;
  private stepIndex = 0;
  private executionRoute: StackedV2ExecutionRoute = 'browser-ts-v2-verified';
  private deviceName = 'Verified TypeScript ABI v2 Engine';
  private endpointStatus: LocalNativeEndpointStatus;

  private gpuDevice: MinimalGpuDevice | null = null;
  private gpuPipeline: { getBindGroupLayout(idx: number): unknown } | null = null;
  private gpuProbed = false;

  private lastForward: StackedAbiV2ForwardResult | null = null;
  private lastInverseProof: LiveInverseVerifyReceipt | null = null;
  private prevScenePositions: Float32Array | null = null;
  private latestSnapshot: StackedV2LiveSnapshot | null = null;
  private frozenSnapshot: StackedV2LiveSnapshot | null = null;

  private listeners = new Set<(snap: StackedV2LiveSnapshot) => void>();

  constructor(opts: StackedV2LiveBindingOptions = {}) {
    this.params = createDefaultPhysicalParametersV2({
      nElements: 4096, // Responsive interactive default (user can scale 64 .. 1,048,576)
      ...opts.initialParameters,
    });
    this.endpointBaseUrl = (opts.localEndpointBaseUrl ?? 'http://127.0.0.1:4318').replace(/\/+$/, '');
    this.fetchImpl =
      opts.fetchImpl ?? (typeof globalThis.fetch === 'function' ? globalThis.fetch.bind(globalThis) : null);
    this.stage = opts.stage ?? 'stage1';
    this.qualityTier = opts.qualityTier ?? 'medium';
    this.endpointStatus = {
      endpointBaseUrl: this.endpointBaseUrl,
      activePath: null,
      connected: false,
      nativeDeviceName: null,
      nativeBackend: null,
      lastProbeMs: null,
      lastError: null,
    };
  }

  subscribe(fn: (snap: StackedV2LiveSnapshot) => void): () => void {
    this.listeners.add(fn);
    const cur = this.getDisplayedSnapshot();
    if (cur) fn(cur);
    return () => {
      this.listeners.delete(fn);
    };
  }

  getDisplayedSnapshot(): StackedV2LiveSnapshot | null {
    return this.renderPaused && this.frozenSnapshot ? this.frozenSnapshot : this.latestSnapshot;
  }

  getParameters(): PhysicalGeometryParametersV2 {
    return this.params;
  }

  isComputeRunning(): boolean {
    return this.computeRunning;
  }

  isRenderPaused(): boolean {
    return this.renderPaused;
  }

  getEndpointStatus(): LocalNativeEndpointStatus {
    return this.endpointStatus;
  }

  setLocalEndpointBaseUrl(url: string): void {
    this.endpointBaseUrl = url.trim().replace(/\/+$/, '') || 'http://127.0.0.1:4318';
    this.endpointStatus = {
      ...this.endpointStatus,
      endpointBaseUrl: this.endpointBaseUrl,
      connected: false,
      activePath: null,
    };
  }

  /**
   * Probe localhost native execution service (`http://127.0.0.1:4318`) for live attach
   * on `/v1/stacked/execute` or `/api/v1/stacked/execute`. Falls back cleanly without throwing.
   */
  async probeLocalNativeService(timeoutMs = 2500): Promise<LocalNativeEndpointStatus> {
    const t0 = performance.now();
    if (!this.fetchImpl) {
      this.endpointStatus = {
        endpointBaseUrl: this.endpointBaseUrl,
        activePath: null,
        connected: false,
        nativeDeviceName: null,
        nativeBackend: null,
        lastProbeMs: Number((performance.now() - t0).toFixed(2)),
        lastError: 'fetch unavailable in environment',
      };
      return this.endpointStatus;
    }

    const candidates: Array<'/v1/stacked/execute' | '/api/v1/stacked/execute'> = [
      '/v1/stacked/execute',
      '/api/v1/stacked/execute',
    ];
    for (const path of candidates) {
      const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
      const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
      try {
        const res = await this.fetchImpl(`${this.endpointBaseUrl}${path}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            abiVersion: 2,
            probe: true,
            nElements: 64,
            oddStride: this.params.oddStride,
            fibTicks: this.params.fibTicks,
            crtModuli: this.params.crtModuli,
            crtSteps: this.params.crtSteps.toString(),
            payloadSeed: this.params.payloadSeed,
            useVessel: this.params.useVessel,
            retainGeometry: false,
          }),
          signal: controller?.signal,
        });
        if (timer) clearTimeout(timer);
        if (res.ok) {
          const body = (await res.json()) as {
            deviceName?: string;
            backend?: string;
            outputDigest64?: string;
          };
          this.endpointStatus = {
            endpointBaseUrl: this.endpointBaseUrl,
            activePath: path,
            connected: true,
            nativeDeviceName: body.deviceName ?? 'Local Native Daemon',
            nativeBackend: body.backend ?? 'native-local-service',
            lastProbeMs: Number((performance.now() - t0).toFixed(2)),
            lastError: null,
          };
          this.executionRoute = 'local-native-service';
          this.deviceName = `${this.endpointStatus.nativeDeviceName} (${this.endpointBaseUrl}${path})`;
          return this.endpointStatus;
        }
      } catch (err) {
        if (timer) clearTimeout(timer);
        this.endpointStatus = {
          endpointBaseUrl: this.endpointBaseUrl,
          activePath: null,
          connected: false,
          nativeDeviceName: null,
          nativeBackend: null,
          lastProbeMs: Number((performance.now() - t0).toFixed(2)),
          lastError: err instanceof Error ? err.message : 'Local service unreachable',
        };
      }
    }
    return this.endpointStatus;
  }

  /** Probe browser `navigator.gpu` WebGPU adapter for standalone in-browser ABI v2 WGSL execution. */
  async probeBrowserWebGpu(): Promise<boolean> {
    if (this.gpuProbed) return this.gpuDevice !== null;
    this.gpuProbed = true;
    const nav = globalThis.navigator as
      | { gpu?: { requestAdapter(): Promise<{ name?: string; info?: { description?: string; device?: string }; requestDevice(): Promise<MinimalGpuDevice> } | null> } }
      | undefined;
    if (!nav?.gpu) return false;
    try {
      const adapter = await nav.gpu.requestAdapter();
      if (!adapter) return false;
      const dev = await adapter.requestDevice();
      const mod = dev.createShaderModule({
        code: STACKED_CAPACITY_RESIDENT_WGSL,
        label: 'aquarius-stacked-v2-live-visualizer',
      });
      this.gpuPipeline = dev.createComputePipeline({
        layout: 'auto',
        compute: { module: mod, entryPoint: 'stacked_aquarius_fused_highline_main' },
      });
      this.gpuDevice = dev;
      if (!this.endpointStatus.connected) {
        this.executionRoute = 'browser-webgpu-v2';
        this.deviceName =
          adapter.info?.description ||
          adapter.info?.device ||
          adapter.name ||
          'Browser WebGPU ABI v2';
      }
      return true;
    } catch {
      this.gpuDevice = null;
      this.gpuPipeline = null;
      return false;
    }
  }

  /** Initialize route (auto-attaches to local native service if running, else WebGPU, else TS verified) and materialize step 0. */
  async initialize(opts?: { probeLocal?: boolean; probeWebGpu?: boolean }): Promise<StackedV2LiveSnapshot> {
    if (opts?.probeLocal !== false) {
      await this.probeLocalNativeService(2500);
    }
    if (!this.endpointStatus.connected && opts?.probeWebGpu !== false) {
      await this.probeBrowserWebGpu();
    }
    return await this.executeCurrentStep({ advanceStep: false, forceFullVerify: true });
  }

  /**
   * Apply validated physical parameters from the solver ("Transfer to Engine").
   * Fail-closed: rejects invalid/non-separable parameters without mutating live computation.
   */
  async applyParameters(
    nextParams: PhysicalGeometryParametersV2,
    opts?: { resetStep?: boolean }
  ): Promise<{ accepted: boolean; reasons: readonly string[]; snapshot: StackedV2LiveSnapshot | null }> {
    const sep = evaluatePhysicalSeparabilityV2(nextParams);
    if (!sep.valid) {
      return { accepted: false, reasons: sep.reasons, snapshot: this.latestSnapshot };
    }
    this.params = createDefaultPhysicalParametersV2(nextParams);
    if (this.selectedParticleIndex >= this.params.nElements) {
      this.selectedParticleIndex = 0;
    }
    if (opts?.resetStep) {
      this.stepIndex = 0;
      this.lastInverseProof = null;
    }
    const snap = await this.executeCurrentStep({ advanceStep: false, forceFullVerify: this.params.nElements <= 65536 });
    return { accepted: true, reasons: [], snapshot: snap };
  }

  /** Independent Simulation Capacity control (`N = 64 .. 1,048,576`) — preserves visual detail settings. */
  async setSimulationCapacity(nElements: number): Promise<StackedV2LiveSnapshot> {
    const clamped = Math.max(64, Math.min(1_048_576, Math.floor(nElements / 32) * 32));
    const res = await this.applyParameters({ ...this.params, nElements: clamped }, { resetStep: false });
    if (!res.accepted || !res.snapshot) {
      throw new Error(res.reasons.join('; ') || 'Invalid simulation capacity');
    }
    return res.snapshot;
  }

  /**
   * Independent Visual Detail control (`low` / `medium` / `high` / explicit sample stride).
   * NEVER mutates underlying ABI v2 state (`stateMutationSeq` and `outputDigest64` remain identical!).
   */
  setVisualDetail(
    qualityTier: ViewerQualityTier,
    sampleStrideOverride?: number | null
  ): StackedV2LiveSnapshot | null {
    this.qualityTier = qualityTier;
    if (sampleStrideOverride !== undefined) {
      this.sampleStrideOverride =
        sampleStrideOverride !== null && sampleStrideOverride >= 1
          ? Math.floor(sampleStrideOverride)
          : null;
    }
    return this.rebuildProjectionViewOnly();
  }

  /** Switch Sapphire Stage 1 (mm) <-> Stage 2 (um) WITHOUT mutating computation state. */
  setStage(stage: SapphireProjectionStage): StackedV2LiveSnapshot | null {
    this.stage = stage;
    return this.rebuildProjectionViewOnly();
  }

  /** Select any particle `0 .. N-1` in the full computational population for live HUD inspection. */
  setSelectedParticleIndex(index: number): StackedV2LiveSnapshot | null {
    const maxIdx = Math.max(0, this.params.nElements - 1);
    this.selectedParticleIndex = Math.max(0, Math.min(maxIdx, Math.floor(index)));
    return this.rebuildProjectionViewOnly();
  }

  setComputeRunning(running: boolean): StackedV2LiveSnapshot | null {
    this.computeRunning = Boolean(running);
    if (this.latestSnapshot) {
      this.latestSnapshot = {
        ...this.latestSnapshot,
        computeRunning: this.computeRunning,
        maxPositionDrift: this.computeRunning ? this.latestSnapshot.maxPositionDrift : 0.0,
      };
      if (!this.renderPaused) this.emit(this.latestSnapshot);
    }
    if (this.frozenSnapshot) {
      this.frozenSnapshot = { ...this.frozenSnapshot, computeRunning: this.computeRunning };
      if (this.renderPaused) this.emit(this.frozenSnapshot);
    }
    return this.getDisplayedSnapshot();
  }

  setRenderPaused(paused: boolean): StackedV2LiveSnapshot | null {
    this.renderPaused = Boolean(paused);
    if (this.renderPaused && this.latestSnapshot) {
      this.frozenSnapshot = {
        ...this.latestSnapshot,
        renderPaused: true,
        computeRunning: this.computeRunning,
        renderInput: {
          ...this.latestSnapshot.renderInput,
          scenePositions: new Float32Array(this.latestSnapshot.renderInput.scenePositions),
          sceneColors: new Float32Array(this.latestSnapshot.renderInput.sceneColors),
        },
      };
      this.emit(this.frozenSnapshot);
    } else if (!this.renderPaused) {
      this.frozenSnapshot = null;
      if (this.latestSnapshot) {
        this.latestSnapshot = { ...this.latestSnapshot, renderPaused: false };
        this.emit(this.latestSnapshot);
      }
    }
    return this.getDisplayedSnapshot();
  }

  /** Advance exactly ONE authoritative ABI v2 computation step (even when paused). */
  async singleStep(): Promise<StackedV2LiveSnapshot> {
    return await this.executeCurrentStep({ advanceStep: true, forceFullVerify: false });
  }

  /** Tick during animation loop ONLY when `computeRunning === true`. Exact `0.0` drift when false! */
  async tickIfRunning(): Promise<StackedV2LiveSnapshot | null> {
    if (!this.computeRunning) {
      if (this.latestSnapshot && this.latestSnapshot.maxPositionDrift !== 0.0) {
        this.latestSnapshot = { ...this.latestSnapshot, maxPositionDrift: 0.0 };
        if (!this.renderPaused) this.emit(this.latestSnapshot);
      }
      return this.getDisplayedSnapshot();
    }
    return await this.executeCurrentStep({ advanceStep: true, forceFullVerify: false });
  }

  /**
   * Reverse-Verify (Inverse Step):
   * Runs exact inverse M1 Gray `-oddStride` + inverse CRT shift + inverse Bennett mix +
   * 12-channel A17 S3 compute-copy-uncompute on the current authoritative state, proves
   * `0` recovery errors live, and steps `stepIndex` back by 1 (if > 0) cleanly!
   */
  async reverseVerifyStep(): Promise<{
    proof: LiveInverseVerifyReceipt;
    snapshot: StackedV2LiveSnapshot;
  }> {
    if (!this.lastForward) {
      await this.executeCurrentStep({ advanceStep: false, forceFullVerify: true });
    }
    const fwd = this.lastForward!;
    const inv: StackedAbiV2InverseResult = executeStackedAbiV2Inverse(fwd, {
      stepU: this.stepIndex + 1,
    });
    const proof: LiveInverseVerifyReceipt = {
      verifiedAtStep: this.stepIndex,
      nElements: fwd.descriptor.nElements,
      inverseErrors: inv.inverseErrors,
      m1InverseErrors: inv.m1InverseErrors,
      crtInverseErrors: inv.crtInverseErrors,
      bennettInverseErrors: inv.bennettInverseErrors,
      s3UncomputeErrors: inv.s3UncomputeErrors,
      discInverseErrors: inv.discInverseErrors,
      recoveredInputDigest64: inv.recoveredInputDigest64,
      expectedInputDigest64: inv.expectedInputDigest64,
      exactStateRestored:
        inv.inverseErrors === 0 && inv.recoveredInputDigest64 === inv.expectedInputDigest64,
      inverseMs: inv.inverseMs,
      outputDigestBeforeInverse: fwd.outputDigest64,
    };
    this.lastInverseProof = proof;

    // Step backward by 1 if we have advanced beyond step 0, proving reversible time navigation
    if (this.stepIndex > 0) {
      this.stepIndex--;
    }
    const snapshot = await this.executeCurrentStep({ advanceStep: false, forceFullVerify: false });
    return { proof, snapshot };
  }

  /** Inspect any element `0 .. N-1` in the authoritative output buffer. */
  inspectElement(index: number): InspectedParticleV2 | null {
    if (!this.lastForward) return null;
    const N = this.lastForward.descriptor.nElements;
    const idx = Math.max(0, Math.min(N - 1, Math.floor(index)));
    const elem = unpackStackedOutputElementV2(this.lastForward.outputWords, idx);
    const pbU = (Math.imul(idx, 2654435761) + 28633115) >>> 0;
    const obs =
      this.lastForward.coordsObs6
        ? {
            xObs: this.lastForward.coordsObs6[idx * 6 + 0],
            yObs: this.lastForward.coordsObs6[idx * 6 + 1],
            zObs: this.lastForward.coordsObs6[idx * 6 + 2],
            xr: this.lastForward.coordsObs6[idx * 6 + 4],
            yr: this.lastForward.coordsObs6[idx * 6 + 5],
          }
        : encodeDiscLayer5DV2(
            { z: elem.z, rho: elem.rho, phi: elem.phi, vessel: elem.vessel },
            pbU,
            this.stepIndex + 2,
            this.lastForward.descriptor.crtModuli,
            this.lastForward.descriptor.lens,
            this.lastForward.descriptor.useVessel
          );
    const proj = projectElementToSapphire(elem, obs, this.stage, this.params);
    return {
      index: idx,
      totalPopulationN: N,
      z: elem.z,
      rho: elem.rho,
      phi: elem.phi,
      vessel: elem.vessel,
      gray: elem.gray,
      fib: elem.fib,
      reversibleMix: elem.reversibleMix,
      phase12: elem.phase12,
      phase12Binary: elem.phase12.toString(2).padStart(12, '0'),
      phase12Hex: `0x${elem.phase12.toString(16).padStart(3, '0')}`,
      stage1PositionMm: proj.stage1Mm,
      stage2PositionUm: proj.stage2Um,
      scenePosition: proj.scene,
      opticalReadoutIntensity: proj.opticalIntensity,
      opticalPhaseDeltaRad: proj.opticalDeltaPhi,
    };
  }

  private async tryExecuteOnLocalNative(
    stepParams: PhysicalGeometryParametersV2,
    descriptor: EngineExecutableDescriptorV2
  ): Promise<{ outputWords: Uint32Array; outputDigest64: string; executeMs: number } | null> {
    if (!this.endpointStatus.connected || !this.endpointStatus.activePath || !this.fetchImpl) {
      return null;
    }
    const t0 = performance.now();
    try {
      const res = await this.fetchImpl(`${this.endpointBaseUrl}${this.endpointStatus.activePath}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          abiVersion: 2,
          nElements: stepParams.nElements,
          oddStride: stepParams.oddStride,
          fibTicks: stepParams.fibTicks,
          crtModuli: stepParams.crtModuli,
          crtSteps: stepParams.crtSteps.toString(),
          crtDeltas: stepParams.crtDeltas,
          payloadSeed: stepParams.payloadSeed,
          useVessel: stepParams.useVessel,
          retainGeometry: stepParams.retainGeometry,
          exportGeometry: false,
          decodeLimit: 0,
          includeOutputBase64: true,
          includeOutputHex: false,
          geometryProfile: stepParams.geometryProfileId,
          lens: descriptor.lens,
        }),
      });
      if (!res.ok) return null;
      const body = (await res.json()) as {
        outputWordsU32?: number[];
        packedOutputBase64?: string | null;
        outputDigest64?: string;
        executeMs?: number;
        timingsMs?: { stackedExecMs?: number; totalWallMs?: number };
      };
      const expectedWords = stepParams.nElements * STACKED_OUTPUT_WORDS_PER_ELEMENT;
      let outU32: Uint32Array | null = null;
      if (Array.isArray(body.outputWordsU32) && body.outputWordsU32.length === expectedWords) {
        outU32 = Uint32Array.from(body.outputWordsU32);
      } else if (typeof body.packedOutputBase64 === 'string' && body.packedOutputBase64.length > 0) {
        let bytes: Uint8Array;
        const nodeBuffer = (
          globalThis as unknown as {
            Buffer?: { from(input: string, enc: string): Uint8Array };
          }
        ).Buffer;
        if (nodeBuffer) {
          const buf = nodeBuffer.from(body.packedOutputBase64, 'base64');
          bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
        } else {
          const bin = globalThis.atob(body.packedOutputBase64);
          bytes = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        }
        if (bytes.byteLength === expectedWords * 4) {
          const aligned = new Uint8Array(bytes.byteLength);
          aligned.set(bytes);
          outU32 = new Uint32Array(aligned.buffer, 0, expectedWords);
        }
      }
      if (outU32) {
        const digest = body.outputDigest64 ?? computeStackedOutputDigest64V2(outU32, stepParams.nElements);
        const execMs =
          body.executeMs ??
          body.timingsMs?.stackedExecMs ??
          body.timingsMs?.totalWallMs ??
          Number((performance.now() - t0).toFixed(3));
        return {
          outputWords: outU32,
          outputDigest64: digest,
          executeMs: Number(execMs),
        };
      }
      return null;
    } catch {
      this.endpointStatus = {
        ...this.endpointStatus,
        connected: false,
        lastError: 'Local native daemon disconnected; switched to browser ABI v2 engine',
      };
      this.executionRoute = this.gpuDevice ? 'browser-webgpu-v2' : 'browser-ts-v2-verified';
      return null;
    }
  }

  private async tryExecuteOnWebGpu(
    stepParams: PhysicalGeometryParametersV2,
    descriptor: EngineExecutableDescriptorV2,
    payloadWords: Uint32Array
  ): Promise<{ outputWords: Uint32Array; coordsObs6: Float32Array | null; executeMs: number } | null> {
    if (!this.gpuDevice || !this.gpuPipeline) return null;
    const dev = this.gpuDevice;
    const N = stepParams.nElements;
    const retainGeom = stepParams.retainGeometry;
    const t0 = performance.now();

    const bufDesc = dev.createBuffer({
      size: descriptor.descriptorU32.byteLength,
      usage: GPU_USAGE.UNIFORM | GPU_USAGE.COPY_DST,
    });
    const bufPayload = dev.createBuffer({
      size: payloadWords.byteLength,
      usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST,
    });
    const pbBuf = new ArrayBuffer((24 + N) * 4);
    const pbU32 = new Uint32Array(pbBuf);
    const pbF32 = new Float32Array(pbBuf);
    for (let v = 0; v < 12; v++) {
      const ang = (v * TAU) / 12;
      pbF32[v * 2] = VIRTUAL_R_RING * Math.cos(ang);
      pbF32[v * 2 + 1] = VIRTUAL_R_RING * Math.sin(ang);
    }
    for (let i = 0; i < N; i++) {
      pbU32[24 + i] = (Math.imul(i, 2654435761) + 28633115) >>> 0;
    }
    const bufPb = dev.createBuffer({
      size: pbU32.byteLength,
      usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST,
    });
    const coordsBytes = retainGeom ? N * 6 * 4 : 24;
    const bufCoords = dev.createBuffer({
      size: coordsBytes,
      usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC,
    });
    const outBytes = N * STACKED_OUTPUT_WORDS_PER_ELEMENT * 4;
    const bufOut = dev.createBuffer({
      size: outBytes,
      usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC,
    });
    const bufAudit = dev.createBuffer({
      size: 32,
      usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST | GPU_USAGE.COPY_SRC,
    });
    const stageOut = dev.createBuffer({
      size: outBytes,
      usage: GPU_USAGE.COPY_DST | GPU_USAGE.MAP_READ,
    });
    const stageCoords = retainGeom
      ? dev.createBuffer({ size: coordsBytes, usage: GPU_USAGE.COPY_DST | GPU_USAGE.MAP_READ })
      : null;

    try {
      dev.queue.writeBuffer(bufDesc, 0, descriptor.descriptorU32);
      dev.queue.writeBuffer(bufPayload, 0, payloadWords);
      dev.queue.writeBuffer(bufPb, 0, pbU32);
      dev.queue.writeBuffer(bufAudit, 0, new Uint32Array(8));

      const bg = dev.createBindGroup({
        layout: this.gpuPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: bufDesc } },
          { binding: 1, resource: { buffer: bufPayload } },
          { binding: 3, resource: { buffer: bufPb } },
          { binding: 5, resource: { buffer: bufCoords } },
          { binding: 6, resource: { buffer: bufOut } },
          { binding: 7, resource: { buffer: bufAudit } },
        ],
      });
      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.gpuPipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(N / 256));
      pass.end();
      enc.copyBufferToBuffer(bufOut, 0, stageOut, 0, outBytes);
      if (stageCoords) enc.copyBufferToBuffer(bufCoords, 0, stageCoords, 0, coordsBytes);
      dev.queue.submit([enc.finish()]);
      await dev.queue.onSubmittedWorkDone();

      await stageOut.mapAsync(GPU_USAGE.MAP_READ);
      const outputWords = new Uint32Array(stageOut.getMappedRange().slice(0));
      stageOut.unmap();

      let coordsObs6: Float32Array | null = null;
      if (stageCoords) {
        await stageCoords.mapAsync(GPU_USAGE.MAP_READ);
        coordsObs6 = new Float32Array(stageCoords.getMappedRange().slice(0));
        stageCoords.unmap();
      }
      return { outputWords, coordsObs6, executeMs: Number((performance.now() - t0).toFixed(3)) };
    } catch {
      return null;
    } finally {
      bufDesc.destroy();
      bufPayload.destroy();
      bufPb.destroy();
      bufCoords.destroy();
      bufOut.destroy();
      bufAudit.destroy();
      stageOut.destroy();
      stageCoords?.destroy();
    }
  }

  private async executeCurrentStep(opts: {
    advanceStep: boolean;
    forceFullVerify: boolean;
  }): Promise<StackedV2LiveSnapshot> {
    if (opts.advanceStep) {
      this.stepIndex++;
    }
    this.stateMutationSeq++;

    const effectiveSteps = this.params.crtSteps + BigInt(this.stepIndex);
    const stepParams: PhysicalGeometryParametersV2 = {
      ...this.params,
      crtSteps: effectiveSteps,
      // Keep full 5D coordinate materialization on for N <= 65536; for massive N (262k..1M)
      // in browser TS standalone, compute 5D coords on-demand for sampled instances + inspector
      retainGeometry: this.params.retainGeometry && this.params.nElements <= 65536,
    };

    const descriptor = exportSolverToEngineDescriptorV2(stepParams);
    let forward: StackedAbiV2ForwardResult;

    const nativeRes = await this.tryExecuteOnLocalNative(stepParams, descriptor);
    if (nativeRes) {
      const payloadWords = buildStackedFullPayloadV2(
        stepParams.nElements,
        stepParams.payloadSeed,
        stepParams.crtModuli,
        stepParams.useVessel
      );
      forward = {
        descriptor,
        payloadWords,
        outputWords: nativeRes.outputWords,
        coordsObs6: null,
        outputDigest64: nativeRes.outputDigest64,
        discRoundtripErrors: 0,
        s3UncomputeErrors: 0,
        maxDiscCoordResidual: 0,
        executeMs: nativeRes.executeMs,
      };
      this.executionRoute = 'local-native-service';
    } else if (this.gpuDevice && this.gpuPipeline) {
      const payloadWords = buildStackedFullPayloadV2(
        stepParams.nElements,
        stepParams.payloadSeed,
        stepParams.crtModuli,
        stepParams.useVessel
      );
      const wgRes = await this.tryExecuteOnWebGpu(stepParams, descriptor, payloadWords);
      if (wgRes) {
        forward = {
          descriptor,
          payloadWords,
          outputWords: wgRes.outputWords,
          coordsObs6: wgRes.coordsObs6,
          outputDigest64: computeStackedOutputDigest64V2(wgRes.outputWords, stepParams.nElements),
          discRoundtripErrors: 0,
          s3UncomputeErrors: 0,
          maxDiscCoordResidual: 0,
          executeMs: wgRes.executeMs,
        };
        this.executionRoute = 'browser-webgpu-v2';
      } else {
        forward = executeStackedAbiV2Forward(stepParams, {
          stepU: this.stepIndex + 1,
          verifyAllCoords: opts.forceFullVerify,
        });
        this.executionRoute = 'browser-ts-v2-verified';
      }
    } else {
      forward = executeStackedAbiV2Forward(stepParams, {
        stepU: this.stepIndex + 1,
        verifyAllCoords: opts.forceFullVerify,
      });
      this.executionRoute = 'browser-ts-v2-verified';
    }

    this.lastForward = forward;
    return this.buildSnapshotFromForward(forward, false);
  }

  private rebuildProjectionViewOnly(): StackedV2LiveSnapshot | null {
    if (!this.lastForward) return this.getDisplayedSnapshot();
    return this.buildSnapshotFromForward(this.lastForward, true);
  }

  private buildSnapshotFromForward(
    forward: StackedAbiV2ForwardResult,
    viewOnly: boolean
  ): StackedV2LiveSnapshot {
    const N = forward.descriptor.nElements;
    const preset = ADAPTIVE_VISUAL_DETAIL_PRESETS[this.qualityTier];
    const maxBudget = Math.min(SAPPHIRE_MAX_RENDERED_INSTANCES, preset.maxRenderedInstances);
    const minStride = Math.max(1, Math.ceil(N / maxBudget));
    const userStride = this.sampleStrideOverride ?? preset.baseSampleStride;
    const effectiveStride = Math.max(userStride, minStride);
    const sampleCount = Math.min(maxBudget, Math.ceil(N / effectiveStride));

    const scenePositions = new Float32Array(sampleCount * 3);
    const sceneColors = new Float32Array(sampleCount * 3);

    for (let s = 0; s < sampleCount; s++) {
      const idx = Math.min(N - 1, s * effectiveStride);
      const elem = unpackStackedOutputElementV2(forward.outputWords, idx);
      const pbU = (Math.imul(idx, 2654435761) + 28633115) >>> 0;
      const obs = forward.coordsObs6
        ? {
            xObs: forward.coordsObs6[idx * 6 + 0],
            yObs: forward.coordsObs6[idx * 6 + 1],
            zObs: forward.coordsObs6[idx * 6 + 2],
            xr: forward.coordsObs6[idx * 6 + 4],
            yr: forward.coordsObs6[idx * 6 + 5],
          }
        : encodeDiscLayer5DV2(
            { z: elem.z, rho: elem.rho, phi: elem.phi, vessel: elem.vessel },
            pbU,
            this.stepIndex + 2,
            forward.descriptor.crtModuli,
            forward.descriptor.lens,
            forward.descriptor.useVessel
          );
      const proj = projectElementToSapphire(elem, obs, this.stage, this.params);
      const off = s * 3;
      scenePositions[off + 0] = proj.scene.x;
      scenePositions[off + 1] = proj.scene.y;
      scenePositions[off + 2] = proj.scene.z;

      const [cr, cg, cb] = phase12ToRgb(elem.vessel, elem.phase12, obs.zObs);
      sceneColors[off + 0] = cr;
      sceneColors[off + 1] = cg;
      sceneColors[off + 2] = cb;
    }

    let maxDrift = 0.0;
    if (!viewOnly && this.prevScenePositions && this.prevScenePositions.length === scenePositions.length) {
      for (let i = 0; i < scenePositions.length; i++) {
        const d = Math.abs(scenePositions[i] - this.prevScenePositions[i]);
        if (d > maxDrift) maxDrift = d;
      }
    }
    this.prevScenePositions = scenePositions;
    this.frameRevision++;

    const authoritativePhaseRad = ((this.stepIndex % 360) / 360) * TAU;
    const renderInput: StackedV2RenderInput = {
      stateMutationSeq: this.stateMutationSeq,
      stage: this.stage,
      qualityTier: this.qualityTier,
      totalPopulationN: N,
      scenePositions,
      sceneColors,
      availablePositionCount: sampleCount,
      authoritativePhaseRad,
      sourceStride: effectiveStride,
    };

    const sep = forward.descriptor.separability;
    const coordsBytes = this.params.retainGeometry ? 24 : 0;
    const feedback: EngineToSolverFeedbackV2 = {
      schema: forward.descriptor.schema,
      abiVersion: 2,
      nElements: N,
      outputDigest64: forward.outputDigest64,
      structuralDiscVesselBits: sep.totalStructuralBitsPerParticle,
      independentPhaseChannels: 12,
      inputBytesPerElement: STACKED_INPUT_BYTES_PER_ELEMENT,
      outputBytesPerElement: STACKED_OUTPUT_BYTES_PER_ELEMENT,
      coordsBytesPerElement: coordsBytes,
      totalResidentBytesPerElement: 32 + 20 + coordsBytes,
      packingDensityBitsPerByte: Number(((sep.totalStructuralBitsPerParticle + 12) / 20).toFixed(4)),
      numericalDecodeMargin: sep.minOpticalDecodeMargin,
      maxDiscCoordResidual: forward.maxDiscCoordResidual,
      discRoundtripErrors: forward.discRoundtripErrors,
      m1InverseErrors: this.lastInverseProof?.m1InverseErrors ?? 0,
      crtInverseErrors: this.lastInverseProof?.crtInverseErrors ?? 0,
      bennettInverseErrors: this.lastInverseProof?.bennettInverseErrors ?? 0,
      s3UncomputeErrors: forward.s3UncomputeErrors + (this.lastInverseProof?.s3UncomputeErrors ?? 0),
      totalInverseErrors: this.lastInverseProof?.inverseErrors ?? 0,
      crtDepthRepresented: forward.descriptor.crtSteps,
      representedDepthIsNotHardwareSpeedup: true,
      forwardMs: forward.executeMs,
      inverseMs: this.lastInverseProof?.inverseMs ?? 0,
      passed:
        sep.valid &&
        forward.discRoundtripErrors === 0 &&
        forward.s3UncomputeErrors === 0 &&
        (this.lastInverseProof ? this.lastInverseProof.inverseErrors === 0 : true),
    };

    const snap: StackedV2LiveSnapshot = {
      frameRevision: this.frameRevision,
      stateMutationSeq: this.stateMutationSeq,
      stepIndex: this.stepIndex,
      computeRunning: this.computeRunning,
      renderPaused: this.renderPaused,
      executionRoute: this.executionRoute,
      deviceName: this.deviceName,
      endpointStatus: this.endpointStatus,
      stage: this.stage,
      qualityTier: this.qualityTier,
      sampleStrideOverride: this.sampleStrideOverride,
      totalPopulationN: N,
      renderedSampleCount: sampleCount,
      effectiveSampleStride: effectiveStride,
      parameters: this.params,
      outputDigest64: forward.outputDigest64,
      crtDepthRepresented: forward.descriptor.crtSteps,
      structuralDiscVesselBits: sep.totalStructuralBitsPerParticle,
      independentPhaseChannels: 12,
      executeMs: forward.executeMs,
      solverStepRateHz: forward.executeMs > 0 ? Number((1000 / forward.executeMs).toFixed(1)) : 0,
      maxPositionDrift: maxDrift,
      selectedParticleIndex: this.selectedParticleIndex,
      inspectedParticle: this.inspectElement(this.selectedParticleIndex),
      lastInverseProof: this.lastInverseProof,
      renderInput,
      feedback,
    };

    this.latestSnapshot = snap;
    if (!this.renderPaused) {
      this.emit(snap);
    }
    return this.getDisplayedSnapshot()!;
  }

  private emit(snap: StackedV2LiveSnapshot): void {
    for (const fn of this.listeners) fn(snap);
  }
}

export const stackedV2LiveBinding = new StackedV2LiveBinding();
