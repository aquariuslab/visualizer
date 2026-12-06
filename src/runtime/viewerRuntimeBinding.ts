/**
 * R08 Authoritative Single Visual Computer Runtime Binding
 * (`aquarius-viewer/src/runtime/viewerRuntimeBinding.ts`)
 *
 * Wave 008 Async WebGPU Integration:
 *   - Integrates the registered WebGPU WGSL RV32 GPU-private compute driver (`webgpuRv32Driver.ts`)
 *     and awaits all async `BrowserAquariusEngineInstance` operations cleanly.
 *   - Strictly ONE bounded RV32IMA instance (`allocatedEngines === 1`, `maxIndependentEngines: 1`)
 *     bound directly to the c-plane sapphire shadow-core form factor (`30.0 x 15.0 mm` hexagonal
 *     prism, 12 vessels, Stage 1 ring `10.5 mm`, Stage 2 SLE ring `850 um`) via Theorem A18(c).
 *   - Distinguishes hardware WebGPU (`isHardwareGpuCompute=true`) vs software WebGPU fallback
 *     (`isSoftwareWebGpuFallback=true`, e.g. SwiftShader) vs CPU FP32 (`isGpuCompute=false`).
 *   - Particle positions & spectral colors derive 100% from executed Pass H (57.585 b/p 5D)
 *     or Pass D (16 b/p 3D) particle coordinates — ZERO decorative time-driven simulation.
 *   - Pausing render (`renderPaused = true`) freezes projected frame updates while compute advances.
 *   - Stopping compute (`computeRunning = false`) freezes projected coordinates at exact `0.0` drift.
 *   - Adaptive quality tiers (`low`, `medium`, `high`) alter visual sampling independently of state.
 */

import {
  browserRuntime,
  createFetchAssetLoader,
  loadRuntimeFixturesViaLoader,
  probeBrowserComputeBackend,
  probeWebGpuRv32Capabilities,
  type AuthoritativeCoreParticleExport,
  type BrowserAquariusEngineInstance,
  type BrowserAssetLoader,
  type BufferOwnership,
  type ComputeBackendKind,
  type PreloadedRuntimeAssets,
  type RenderBackendHint,
  type RuntimeMode,
  type RuntimeScheduleTelemetry,
  type WebGpuScheduleMode,
} from './engine/browserRuntimeAdapter.ts';
import {
  decodeVesselSec,
  type BrowserParticleWordCodec,
} from './engine/browserGeometryCodec.ts';

const f32 = Math.fround;
const TAU = Math.PI * 2;
const VIRTUAL_R_RING = 8.4;

/** Frozen sapphire shadow-core form-factor constants matching `runtime/src/physicalProjection.ts` & `sapphire_shadow_core.scad`. */
export const VIEWER_SAPPHIRE_GEOMETRY = Object.freeze({
  prismFlatToFlatMm: 30.0,
  prismHeightMm: 15.0,
  vesselCount: 12,
  stage1RingRadiusMm: 10.5,
  stage1SectorRingOuterMm: 1.6,
  stage1PiVoxelDepthMm: 0.1773,
  stage2RingRadiusUm: 850.0,
  stage2CavityRadiusUm: 100.0,
  stage2CavityHeightUm: 200.0,
  stage2SeptumThicknessUm: 15.0,
  /** Matches `AQUARIUS_SAPPHIRE_PARAMS.mmToScene` in `aquarius-viewer/src/cad/benchLedger.ts`. */
  mmToScene: 0.16,
});

export type ViewerQualityTier = 'low' | 'medium' | 'high';
export type SapphireProjectionStage = 'stage1' | 'stage2';
export type ViewerAdapterTier =
  | 'hardware-webgpu'
  | 'software-webgpu-fallback'
  | 'cpu-fp32-particle'
  | 'cpu-ir-reference';

export interface ViewerQualitySettings {
  readonly tier: ViewerQualityTier;
  readonly visualSampleStride: number;
  readonly postFxBloom: boolean;
  readonly dprMax: number;
}

export const VIEWER_QUALITY_TIERS: Record<ViewerQualityTier, ViewerQualitySettings> = {
  low: { tier: 'low', visualSampleStride: 2, postFxBloom: false, dprMax: 1.0 },
  medium: { tier: 'medium', visualSampleStride: 1, postFxBloom: true, dprMax: 1.5 },
  high: { tier: 'high', visualSampleStride: 1, postFxBloom: true, dprMax: 1.75 },
};

export interface SapphireProjectedParticle {
  readonly wordIndex: number;
  readonly slotIndex: number;
  readonly step: number;
  readonly sector: number;
  readonly originalWord32: number;
  readonly stage1PrismMm: {
    readonly xRingMm: number;
    readonly yRingMm: number;
    readonly xLocalMm: number;
    readonly yLocalMm: number;
    readonly zLocalMm: number;
  };
  readonly stage2SleUm: {
    readonly xRingUm: number;
    readonly yRingUm: number;
    readonly xLocalUm: number;
    readonly yLocalUm: number;
    readonly zLocalUm: number;
    readonly xTotalUm: number;
    readonly yTotalUm: number;
    readonly zTotalUm: number;
  };
  /** Three.js scene position inside the 30.0 x 15.0 mm SapphireShadowCore prism. */
  readonly sceneX: number;
  readonly sceneY: number;
  readonly sceneZ: number;
  /** Deterministic color derived from executed sector + meridional/swirl phase (no wall-clock drift). */
  readonly colorR: number;
  readonly colorG: number;
  readonly colorB: number;
}

export interface QuotientDecodeParityReport {
  readonly codecFamily: 'pass_h' | 'pass_d';
  readonly wordsChecked: number;
  readonly bitMismatches: number;
  readonly maxStage2CoordDiff: number;
  readonly passed: boolean;
}

export interface ViewerProjectionFrame {
  readonly frameRevision: number;
  readonly stateMutationSeq: number;
  readonly stage: SapphireProjectionStage;
  readonly qualityTier: ViewerQualityTier;
  readonly codecFamily: 'pass_h' | 'pass_d';
  readonly bitsPerParticle: number;
  readonly computeRunning: boolean;
  readonly renderPaused: boolean;
  readonly allocatedEngines: 1;
  readonly computeBackend: ComputeBackendKind;
  readonly adapterTier: ViewerAdapterTier;
  readonly isGpuCompute: boolean;
  readonly isHardwareGpuCompute: boolean;
  readonly isSoftwareWebGpuFallback: boolean;
  readonly deviceName: string;
  readonly bufferOwnership: BufferOwnership;
  readonly renderBackend: RenderBackendHint;
  readonly actualMode: RuntimeMode;
  readonly instructions: string;
  readonly cycles: string;
  readonly pc: number;
  readonly x10: number;
  readonly stateSha256: string;
  /** True iff `stateSha256` was freshly computed at this exact `(instructions, stateMutationSeq)` cursor. */
  readonly stateSha256Fresh: boolean;
  /** Instruction count at which `stateSha256` was last computed (null before first hash). */
  readonly stateSha256Instructions: string | null;
  /** State mutation sequence at which `stateSha256` was last computed (null before first hash). */
  readonly stateSha256MutationSeq: number | null;
  readonly particleCount: number;
  /** Interleaved (x, y, z) scene coordinates inside the sapphire core. */
  readonly scenePositions: Float32Array;
  /** Interleaved (r, g, b) phase colors derived purely from executed state. */
  readonly sceneColors: Float32Array;
  readonly particles: readonly SapphireProjectedParticle[];
  readonly maxDriftFromPreviousFrame: number;
  readonly schedule: RuntimeScheduleTelemetry | null;
  readonly parity: QuotientDecodeParityReport;
}

export interface ViewerRuntimeBindingOptions {
  readonly baseUrl?: string;
  readonly assetLoader?: BrowserAssetLoader;
  readonly preloadedAssets?: PreloadedRuntimeAssets;
  readonly codecFamily?: 'pass_h' | 'pass_d';
  readonly scheduleMode?: 'auto' | WebGpuScheduleMode;
  readonly webgpuWorkgroupSize?: 32 | 64 | 128 | 256;
  readonly renderBackend?: RenderBackendHint;
  readonly stage?: SapphireProjectionStage;
  readonly qualityTier?: ViewerQualityTier;
  readonly allowSoftwareWebGpu?: boolean;
  readonly gpuDevice?: unknown;
  readonly webgpuDeviceName?: string;
  readonly isFallbackAdapter?: boolean;
}

function phaseRgbFromExecutedParticle(
  sector: number,
  xv: number,
  yv: number,
  zv: number
): [number, number, number] {
  const hue = (sector / 12.0 + (Math.atan2(yv, xv) / TAU + 1.0) * 0.25) % 1.0;
  const lum = Math.max(0.45, Math.min(1.0, 0.72 + 0.22 * Math.tanh(zv)));
  const r = lum * (0.52 + 0.48 * Math.cos(TAU * (hue + 0.0)));
  const g = lum * (0.52 + 0.48 * Math.cos(TAU * (hue + 0.3333)));
  const b = lum * (0.52 + 0.48 * Math.cos(TAU * (hue + 0.6667)));
  return [r, g, b];
}

/**
 * Project executed Pass H 5D or Pass D 3D core latch particle coordinates onto
 * the c-plane sapphire shadow-core geometry via Theorem A18(c) quotient mapping,
 * and verify exact quotient decode back to the executed 32-bit state words.
 */
export function buildSapphireQuotientProjection(
  exported: AuthoritativeCoreParticleExport,
  stage: SapphireProjectionStage,
  qualityTier: ViewerQualityTier,
  prevPositions: Float32Array | null,
  meta: {
    frameRevision: number;
    computeRunning: boolean;
    renderPaused: boolean;
    renderBackend: RenderBackendHint;
    stateSha256: string;
    stateSha256Fresh?: boolean;
    stateSha256Instructions?: string | null;
    stateSha256MutationSeq?: number | null;
    isHardwareGpuCompute: boolean;
    isSoftwareWebGpuFallback: boolean;
    adapterTier: ViewerAdapterTier;
    deviceName: string;
    bufferOwnership: BufferOwnership;
    schedule?: RuntimeScheduleTelemetry | null;
  }
): ViewerProjectionFrame {
  const G = VIEWER_SAPPHIRE_GEOMETRY;
  const S = G.mmToScene;
  const ringInv = 1.0 / VIRTUAL_R_RING;
  const nWords = exported.wordCount;
  const stride = exported.floatsPerWord;
  const codec = exported.codec;

  const particles: SapphireProjectedParticle[] = [];
  const scenePositions = new Float32Array(nWords * 3);
  const sceneColors = new Float32Array(nWords * 3);

  let bitMismatches = 0;
  let maxStage2CoordDiff = 0;

  for (let w = 0; w < nWords; w++) {
    const slot = 0x70000000 + w;
    const step = exported.coreWordSteps[w] || 1;
    const origWord = exported.coreWords32[w] >>> 0;
    const off = w * stride;

    let xv: number;
    let yv: number;
    let zv: number;
    let xr: number;
    let yr: number;
    let sec: number;

    if (exported.codecFamily === 'pass_h') {
      xv = exported.coreCoords[off + 0];
      yv = exported.coreCoords[off + 1];
      zv = exported.coreCoords[off + 2];
      xr = stride >= 5 ? exported.coreCoords[off + 3] : VIRTUAL_R_RING;
      yr = stride >= 5 ? exported.coreCoords[off + 4] : 0;
      sec = stride >= 5 ? decodeVesselSec(xr, yr) : w % 12;
    } else {
      const xw = exported.coreCoords[off + 0];
      const yw = exported.coreCoords[off + 1];
      const zl = exported.coreCoords[off + 2];
      sec = w % 12;
      const ang = (sec * TAU) / 12;
      xr = f32(Math.cos(ang) * VIRTUAL_R_RING);
      yr = f32(Math.sin(ang) * VIRTUAL_R_RING);
      xv = f32((xw - xr) / 1.6);
      yv = f32((yw - yr) / 1.6);
      zv = f32(zl / 0.96);
    }

    const xRingMm = xr * (G.stage1RingRadiusMm * ringInv);
    const yRingMm = yr * (G.stage1RingRadiusMm * ringInv);
    const xLocalMm = xv * G.stage1SectorRingOuterMm;
    const yLocalMm = yv * G.stage1SectorRingOuterMm;
    const zLocalMm = zv * (0.5 * G.stage1PiVoxelDepthMm);

    const xRingUm = xr * (G.stage2RingRadiusUm * ringInv);
    const yRingUm = yr * (G.stage2RingRadiusUm * ringInv);
    const xLocalUm = xv * G.stage2CavityRadiusUm;
    const yLocalUm = yv * G.stage2CavityRadiusUm;
    const zLocalUm = zv * G.stage2CavityHeightUm;

    const cn = xr * ringInv;
    const sn = yr * ringInv;
    const railSign = w & 1 ? 1 : -1;
    const dualRailOffset = railSign * (G.stage2CavityRadiusUm + 0.5 * G.stage2SeptumThicknessUm);
    const xTotalUm = xRingUm - sn * dualRailOffset + xLocalUm;
    const yTotalUm = yRingUm + cn * dualRailOffset + yLocalUm;
    const zTotalUm = zLocalUm;

    let sceneX: number;
    let sceneY: number;
    let sceneZ: number;
    if (stage === 'stage1') {
      sceneX = (xRingMm + xLocalMm) * S;
      sceneY = zLocalMm * S * 12.0;
      sceneZ = -(yRingMm + yLocalMm) * S;
    } else {
      const umToScene = (G.stage1RingRadiusMm * S) / G.stage2RingRadiusUm;
      sceneX = xTotalUm * umToScene;
      sceneY = zTotalUm * umToScene * 0.5;
      sceneZ = -yTotalUm * umToScene;
    }

    scenePositions[w * 3 + 0] = sceneX;
    scenePositions[w * 3 + 1] = sceneY;
    scenePositions[w * 3 + 2] = sceneZ;

    const [cr, cg, cb] = phaseRgbFromExecutedParticle(sec, xv, yv, zv);
    sceneColors[w * 3 + 0] = cr;
    sceneColors[w * 3 + 1] = cg;
    sceneColors[w * 3 + 2] = cb;

    if (codec) {
      if (exported.codecFamily === 'pass_h') {
        const recXv = f32(xLocalUm / G.stage2CavityRadiusUm);
        const recYv = f32(yLocalUm / G.stage2CavityRadiusUm);
        const recZv = f32(zLocalUm / G.stage2CavityHeightUm);
        const recXr = f32(xRingUm * (VIRTUAL_R_RING / G.stage2RingRadiusUm));
        const recYr = f32(yRingUm * (VIRTUAL_R_RING / G.stage2RingRadiusUm));
        const diff = Math.max(
          Math.abs(recXv - xv),
          Math.abs(recYv - yv),
          Math.abs(recZv - zv)
        );
        if (diff > maxStage2CoordDiff) maxStage2CoordDiff = diff;
        const decoded = codec.decodeWord32(
          new Float32Array([recXv, recYv, recZv, recXr, recYr]),
          slot,
          step
        );
        if ((decoded >>> 0) !== origWord) bitMismatches++;
      } else {
        const slice = exported.coreCoords.subarray(off, off + stride);
        const decoded = codec.decodeWord32(slice, slot, step);
        if ((decoded >>> 0) !== origWord) bitMismatches++;
      }
    }

    particles.push({
      wordIndex: w,
      slotIndex: slot,
      step,
      sector: sec,
      originalWord32: origWord,
      stage1PrismMm: { xRingMm, yRingMm, xLocalMm, yLocalMm, zLocalMm },
      stage2SleUm: {
        xRingUm,
        yRingUm,
        xLocalUm,
        yLocalUm,
        zLocalUm,
        xTotalUm,
        yTotalUm,
        zTotalUm,
      },
      sceneX,
      sceneY,
      sceneZ,
      colorR: cr,
      colorG: cg,
      colorB: cb,
    });
  }

  let maxDrift = 0.0;
  if (prevPositions && prevPositions.length === scenePositions.length) {
    for (let i = 0; i < scenePositions.length; i++) {
      const d = Math.abs(scenePositions[i] - prevPositions[i]);
      if (d > maxDrift) maxDrift = d;
    }
  }

  return {
    frameRevision: meta.frameRevision,
    stateMutationSeq: exported.stateMutationSeq,
    stage,
    qualityTier,
    codecFamily: exported.codecFamily,
    bitsPerParticle: exported.codecFamily === 'pass_h' ? 57.584962500721154 : 16,
    computeRunning: meta.computeRunning,
    renderPaused: meta.renderPaused,
    allocatedEngines: 1,
    computeBackend: exported.computeBackend,
    adapterTier: meta.adapterTier,
    isGpuCompute: exported.isGpuCompute,
    isHardwareGpuCompute: meta.isHardwareGpuCompute,
    isSoftwareWebGpuFallback: meta.isSoftwareWebGpuFallback,
    deviceName: meta.deviceName,
    bufferOwnership: meta.bufferOwnership,
    renderBackend: meta.renderBackend,
    actualMode: exported.actualMode,
    instructions: exported.instructions.toString(),
    cycles: exported.cycles.toString(),
    pc: exported.pc,
    x10: exported.x10,
    stateSha256: meta.stateSha256,
    stateSha256Fresh: meta.stateSha256Fresh ?? meta.stateSha256.length > 0,
    stateSha256Instructions:
      meta.stateSha256Instructions !== undefined
        ? meta.stateSha256Instructions
        : meta.stateSha256.length > 0
          ? exported.instructions.toString()
          : null,
    stateSha256MutationSeq:
      meta.stateSha256MutationSeq !== undefined
        ? meta.stateSha256MutationSeq
        : meta.stateSha256.length > 0
          ? exported.stateMutationSeq
          : null,
    particleCount: nWords,
    scenePositions,
    sceneColors,
    particles,
    maxDriftFromPreviousFrame: maxDrift,
    schedule: meta.schedule ?? null,
    parity: {
      codecFamily: exported.codecFamily,
      wordsChecked: nWords,
      bitMismatches,
      maxStage2CoordDiff,
      passed: bitMismatches === 0,
    },
  };
}

export class ViewerRuntimeBinding {
  private readonly baseUrl: string;
  private readonly assetLoader?: BrowserAssetLoader;
  private readonly codecFamily: 'pass_h' | 'pass_d';
  private scheduleModePref: 'auto' | WebGpuScheduleMode;
  private webgpuWorkgroupSize?: 32 | 64 | 128 | 256;
  private allowSoftwareWebGpu: boolean;
  private readonly gpuDevice?: unknown;
  private readonly webgpuDeviceName?: string;
  private readonly injectedFallbackAdapter?: boolean;

  private assetCache: PreloadedRuntimeAssets | null;
  private instance: BrowserAquariusEngineInstance | null = null;
  private renderBackend: RenderBackendHint;
  private stage: SapphireProjectionStage;
  private qualityTier: ViewerQualityTier;

  private isHardwareGpuCompute = false;
  private isSoftwareWebGpuFallback = false;
  private adapterTier: ViewerAdapterTier = 'cpu-fp32-particle';
  private deviceName = 'Uninitialized';
  private bufferOwnership: BufferOwnership = 'host-typed-array';

  private computeRunning = true;
  private renderPaused = false;
  private frameRevision = 0;
  private uartTranscript = '';
  private latestFrame: ViewerProjectionFrame | null = null;
  private frozenRenderFrame: ViewerProjectionFrame | null = null;

  // SHA freshness cursor (avoids hashing full 16+ MiB RAM on every 60fps frame)
  private lastStateSha256 = '';
  private stateSha256Fresh = false;
  private stateSha256Instructions: string | null = null;
  private stateSha256MutationSeq: number | null = null;

  // Coherent single-instance transaction gate (prevents RAF export/advance colliding with stop/program/stage)
  private viewerOpQueue: Promise<void> = Promise.resolve();
  private viewerOpActive = false;
  private exclusivePendingCount = 0;

  private frameListeners = new Set<(frame: ViewerProjectionFrame) => void>();
  private uartListeners = new Set<(chunk: string, full: string) => void>();

  constructor(opts: ViewerRuntimeBindingOptions = {}) {
    this.baseUrl = opts.baseUrl ?? '/runtime/fixtures';
    this.assetLoader = opts.assetLoader;
    this.assetCache = opts.preloadedAssets ?? null;
    this.codecFamily = opts.codecFamily ?? 'pass_h';
    this.scheduleModePref = opts.scheduleMode ?? 'auto';
    this.webgpuWorkgroupSize = opts.webgpuWorkgroupSize;
    this.renderBackend = opts.renderBackend ?? 'none';
    this.stage = opts.stage ?? 'stage1';
    this.qualityTier = opts.qualityTier ?? 'high';
    this.allowSoftwareWebGpu = Boolean(opts.allowSoftwareWebGpu);
    this.gpuDevice = opts.gpuDevice;
    this.webgpuDeviceName = opts.webgpuDeviceName;
    this.injectedFallbackAdapter = opts.isFallbackAdapter;
  }

  subscribeFrame(fn: (frame: ViewerProjectionFrame) => void): () => void {
    this.frameListeners.add(fn);
    const cur = this.getDisplayedFrame();
    if (cur) fn(cur);
    return () => {
      this.frameListeners.delete(fn);
    };
  }

  subscribeUart(fn: (chunk: string, full: string) => void): () => void {
    this.uartListeners.add(fn);
    if (this.uartTranscript.length > 0) fn(this.uartTranscript, this.uartTranscript);
    return () => {
      this.uartListeners.delete(fn);
    };
  }

  setRenderBackend(backend: RenderBackendHint): void {
    this.renderBackend = backend;
  }

  isTransactionPending(): boolean {
    return this.exclusivePendingCount > 0;
  }

  isOperationActive(): boolean {
    return this.viewerOpActive || this.exclusivePendingCount > 0;
  }

  private runViewerTransaction<T>(fn: () => Promise<T>): Promise<T> {
    this.exclusivePendingCount++;
    const prev = this.viewerOpQueue;
    let release!: () => void;
    this.viewerOpQueue = new Promise<void>((resolve) => {
      release = resolve;
    });
    return (async () => {
      await prev;
      this.viewerOpActive = true;
      try {
        return await fn();
      } finally {
        this.viewerOpActive = false;
        this.exclusivePendingCount = Math.max(0, this.exclusivePendingCount - 1);
        release();
      }
    })();
  }

  private runViewerBackgroundSlice<T>(fn: () => Promise<T>, skippedValue: T): Promise<T> {
    if (this.exclusivePendingCount > 0 || this.viewerOpActive) {
      return Promise.resolve(skippedValue);
    }
    const prev = this.viewerOpQueue;
    let release!: () => void;
    this.viewerOpQueue = new Promise<void>((resolve) => {
      release = resolve;
    });
    this.viewerOpActive = true;
    return (async () => {
      try {
        await prev;
        if (this.exclusivePendingCount > 0 || !this.computeRunning || !this.instance) {
          return skippedValue;
        }
        return await fn();
      } finally {
        this.viewerOpActive = false;
        release();
      }
    })();
  }

  async setStage(stage: SapphireProjectionStage): Promise<ViewerProjectionFrame | null> {
    this.stage = stage;
    if (!this.instance || this.renderPaused) {
      return this.getDisplayedFrame();
    }
    return await this.runViewerTransaction(async () => {
      if (this.instance && !this.renderPaused) {
        return await this.refreshProjectionFrameUnlocked({ includeSha: false });
      }
      return this.getDisplayedFrame();
    });
  }

  /**
   * Adaptive renderer quality tier changes visual sampling/post-FX independently of computation.
   * Never resets, steps, or mutates the authoritative RV32IMA state!
   */
  setQualityTier(tier: ViewerQualityTier): ViewerQualitySettings {
    this.qualityTier = tier;
    if (this.latestFrame) {
      this.latestFrame = { ...this.latestFrame, qualityTier: tier };
      if (!this.renderPaused) this.emitFrame(this.latestFrame);
    }
    return VIEWER_QUALITY_TIERS[tier];
  }

  getQualitySettings(): ViewerQualitySettings {
    return VIEWER_QUALITY_TIERS[this.qualityTier];
  }

  /**
   * Pause or resume frame projection independently of compute.
   * When `renderPaused = true`, `tickCompute()` continues advancing RV32IMA state while
   * `getDisplayedFrame()` keeps returning the frozen render frame.
   */
  async setRenderPaused(paused: boolean): Promise<void> {
    const nextPaused = Boolean(paused);
    await this.runViewerTransaction(async () => {
      this.renderPaused = nextPaused;
      if (this.renderPaused && this.latestFrame) {
        this.frozenRenderFrame = {
          ...this.latestFrame,
          renderPaused: true,
          computeRunning: this.computeRunning,
          scenePositions: new Float32Array(this.latestFrame.scenePositions),
          sceneColors: new Float32Array(this.latestFrame.sceneColors),
        };
        this.emitFrame(this.frozenRenderFrame);
      } else if (!this.renderPaused) {
        this.frozenRenderFrame = null;
        if (this.instance) {
          await this.refreshProjectionFrameUnlocked({ includeSha: false });
        }
      }
    });
  }

  /**
   * Stop or resume RV32IMA computation coherently.
   * Synchronously flips `computeRunning` so RAF stops immediately, awaits any in-flight
   * compute/export slice to settle, and refreshes the settled frame so stopped coordinates
   * freeze at exact `0.0` drift with zero late-arriving RAF frames.
   */
  async setComputeRunning(running: boolean): Promise<void> {
    this.computeRunning = Boolean(running);
    await this.runViewerTransaction(async () => {
      if (this.instance && !this.renderPaused) {
        await this.refreshProjectionFrameUnlocked({ includeSha: false });
      } else if (this.frozenRenderFrame) {
        this.frozenRenderFrame = { ...this.frozenRenderFrame, computeRunning: this.computeRunning };
        this.emitFrame(this.frozenRenderFrame);
      }
    });
  }

  isComputeRunning(): boolean {
    return this.computeRunning;
  }

  isRenderPaused(): boolean {
    return this.renderPaused;
  }

  isBooted(): boolean {
    return this.instance !== null;
  }

  isHardwareGpuActive(): boolean {
    return this.isHardwareGpuCompute;
  }

  isPromptReached(): boolean {
    return Boolean(this.instance?.observe().promptReached);
  }

  getUartTranscript(): string {
    return this.uartTranscript;
  }

  getDisplayedFrame(): ViewerProjectionFrame | null {
    return this.renderPaused && this.frozenRenderFrame ? this.frozenRenderFrame : this.latestFrame;
  }

  getAuthoritativeObservation() {
    return this.instance ? this.instance.observe() : null;
  }

  /**
   * Cold-boot ONE bounded RV32IMA instance (`independentEngines: 1`) from frozen `Image` + `DTB`
   * over the registered WebGPU WGSL RV32 compute driver (or honest CPU FP32 fallback).
   */
  async bootSingleInstance(opts?: {
    guestRamBytes?: number;
    warmupInstructions?: number;
    backend?: 'auto' | 'webgpu' | 'cpu-particle' | 'cpu-reference';
    scheduleMode?: 'auto' | WebGpuScheduleMode;
    webgpuWorkgroupSize?: 32 | 64 | 128 | 256;
    allowSoftwareWebGpu?: boolean;
    customImage?: Uint8Array | null;
    customDtb?: Uint8Array | null;
    customInitrd?: Uint8Array | null;
    initrdLoadAddressPhys?: number | null;
  }): Promise<ViewerProjectionFrame> {
    return await this.runViewerTransaction(async () => {
      if (!this.assetCache) {
        const loader = this.assetLoader ?? createFetchAssetLoader(this.baseUrl);
        this.assetCache = await loadRuntimeFixturesViaLoader(loader, {
          verifyIrHashes: true,
          includeBootAssets: true,
        });
      }

      if (opts?.allowSoftwareWebGpu !== undefined) {
        this.allowSoftwareWebGpu = Boolean(opts.allowSoftwareWebGpu);
      }
      if (opts?.scheduleMode !== undefined) {
        this.scheduleModePref = opts.scheduleMode;
      }
      if (opts?.webgpuWorkgroupSize !== undefined) {
        this.webgpuWorkgroupSize = opts.webgpuWorkgroupSize;
      }

      if (this.instance) {
        await this.instance.dispose();
        this.instance = null;
      }

      const backendPref = opts?.backend ?? 'auto';
      const ramBytes = opts?.guestRamBytes ?? 16 * 1024 * 1024;
      const gpuProbe = await probeWebGpuRv32Capabilities({
        backend: backendPref,
        allowSoftwareWebGpu: this.allowSoftwareWebGpu,
        gpuDevice: this.gpuDevice,
        webgpuDeviceName: this.webgpuDeviceName,
        isFallbackAdapter: this.injectedFallbackAdapter,
      });
      const probe = await probeBrowserComputeBackend({
        backend: backendPref,
        codecFamily: this.codecFamily,
        mode: 'coordinate',
        renderBackendHint: this.renderBackend,
        allowSoftwareWebGpu: this.allowSoftwareWebGpu,
        gpuDevice: this.gpuDevice,
        webgpuDeviceName: this.webgpuDeviceName,
        isFallbackAdapter: this.injectedFallbackAdapter,
      });

      const inst = await browserRuntime.create(
        {
          backend: backendPref,
          codecFamily: this.codecFamily,
          scheduleMode: this.scheduleModePref,
          webgpuWorkgroupSize: this.webgpuWorkgroupSize,
          mode: 'coordinate',
          preloadedAssets: this.assetCache,
          renderBackendHint: probe.renderBackendHint,
          allowSoftwareWebGpu: this.allowSoftwareWebGpu,
          gpuDevice: this.gpuDevice,
          webgpuDeviceName: this.webgpuDeviceName,
          isFallbackAdapter: this.injectedFallbackAdapter,
        },
        {
          defaultGuestRamBytes: ramBytes,
          maxGuestRamBytes: 1024 * 1024 * 1024,
          maxIndependentEngines: 1, // Strict single bounded visual computer!
          erasureMode: 'discard-labeled',
          allowLabeledRestore: false,
        }
      );

      const alloc = await inst.allocate({ isa: 'rv32ima', independentEngines: 1 }, ramBytes);
      if (alloc.allocatedEngines !== 1) {
        throw new Error(
          `R08 single visual computer must allocate exactly 1 engine, got ${alloc.allocatedEngines}`
        );
      }

      const bootImage = opts?.customImage ?? this.assetCache.bootImage;
      const bootDtb = opts?.customDtb ?? this.assetCache.bootDtb;
      if (bootImage && bootDtb) {
        await inst.loadKernel(bootImage, bootDtb, this.assetCache.fetchMs ?? 0);
      } else if (bootImage) {
        await inst.writeMemory(0x80000000, bootImage);
      }
      if (opts?.customInitrd && opts.customInitrd.byteLength > 0) {
        const initrdAddr =
          (opts.initrdLoadAddressPhys ??
            0x80000000 +
              Math.floor((ramBytes - 8192 - opts.customInitrd.byteLength) / 4096) * 4096) >>>
          0;
        await inst.writeMemory(initrdAddr, opts.customInitrd);
      }
      await inst.resetCold();
      this.instance = inst;

      const obs = inst.observe();
      const isFallback =
        obs.isGpuCompute &&
        (gpuProbe.isFallbackAdapter ||
          (obs.fallbackReason ?? '').toLowerCase().includes('fallback') ||
          obs.deviceName.toLowerCase().includes('fallback') ||
          obs.deviceName.toLowerCase().includes('swiftshader'));

      this.isHardwareGpuCompute = obs.isGpuCompute && !isFallback;
      this.isSoftwareWebGpuFallback = obs.isGpuCompute && isFallback;
      this.adapterTier = this.isHardwareGpuCompute
        ? 'hardware-webgpu'
        : this.isSoftwareWebGpuFallback
          ? 'software-webgpu-fallback'
          : obs.backend === 'cpu-ir-reference'
            ? 'cpu-ir-reference'
            : 'cpu-fp32-particle';
      this.deviceName = obs.deviceName;
      this.bufferOwnership = obs.bufferOwnership;

      this.uartTranscript = '';
      this.computeRunning = true;
      this.renderPaused = false;
      this.frozenRenderFrame = null;
      this.lastStateSha256 = '';
      this.stateSha256Fresh = false;
      this.stateSha256Instructions = null;
      this.stateSha256MutationSeq = null;

      if (opts?.warmupInstructions && opts.warmupInstructions > 0) {
        // Internal unlocked step prevents self-deadlock and skips redundant intermediate export/SHA.
        await this.tickComputeUnlocked(opts.warmupInstructions, {
          includeSha: false,
          refreshFrame: false,
        });
      }
      return await this.refreshProjectionFrameUnlocked({ includeSha: true });
    });
  }

  private async tickComputeUnlocked(
    maxInstructions = 16,
    opts?: { includeSha?: boolean; refreshFrame?: boolean; stopAtPrompt?: boolean; batchSize?: number }
  ): Promise<{
    stepped: boolean;
    instructions: number;
    cycles: number;
    uartText: string;
    frame: ViewerProjectionFrame | null;
    skippedForTransaction?: boolean;
  }> {
    const inst = this.requireInstance();
    if (!this.computeRunning) {
      const frame =
        opts?.refreshFrame === false
          ? this.getDisplayedFrame()
          : this.renderPaused
            ? this.getDisplayedFrame()
            : await this.refreshProjectionFrameUnlocked({ includeSha: opts?.includeSha === true });
      return { stepped: false, instructions: 0, cycles: 0, uartText: '', frame };
    }

    const res = await inst.advance({
      maxInstructions,
      stopAtPrompt: opts?.stopAtPrompt,
      batchSize: opts?.batchSize,
    });
    if (res.instructions > 0) {
      this.stateSha256Fresh = false;
    }
    const uartText =
      res.uartTxBytes.length > 0 ? new TextDecoder().decode(res.uartTxBytes) : '';
    if (uartText) {
      this.uartTranscript += uartText;
      if (this.uartTranscript.length > 32768) {
        this.uartTranscript = this.uartTranscript.slice(-24576);
      }
      for (const fn of this.uartListeners) fn(uartText, this.uartTranscript);
    }

    // If render is paused, DO NOT overwrite `frozenRenderFrame`!
    const frame =
      opts?.refreshFrame === false
        ? this.getDisplayedFrame()
        : this.renderPaused
          ? this.getDisplayedFrame()
          : await this.refreshProjectionFrameUnlocked({ includeSha: opts?.includeSha === true });
    return {
      stepped: res.instructions > 0,
      instructions: res.instructions,
      cycles: res.cycles,
      uartText,
      frame,
    };
  }

  /**
   * Advance the authoritative RV32IMA instance when `computeRunning === true`.
   * Continues advancing even when `renderPaused === true`!
   * When `computeRunning === false`, performs ZERO steps and produces `0.0` drift.
   * When `opts.background === true` (render-loop tick), skips immediately while an exclusive
   * transaction (`setComputeRunning`, `runGuestProgram`, `setStage`, `bootSingleInstance`) is pending.
   * Never hashes full 16+ MiB RAM on per-frame ticks unless `opts.includeSha === true`.
   */
  async tickCompute(
    maxInstructions = 16,
    opts?: {
      background?: boolean;
      includeSha?: boolean;
      refreshFrame?: boolean;
      stopAtPrompt?: boolean;
      batchSize?: number;
    }
  ): Promise<{
    stepped: boolean;
    instructions: number;
    cycles: number;
    uartText: string;
    frame: ViewerProjectionFrame | null;
    skippedForTransaction?: boolean;
  }> {
    if (opts?.background === true) {
      if (!this.instance || !this.computeRunning) {
        return {
          stepped: false,
          instructions: 0,
          cycles: 0,
          uartText: '',
          frame: this.getDisplayedFrame(),
        };
      }
      return await this.runViewerBackgroundSlice(
        () =>
          this.tickComputeUnlocked(maxInstructions, {
            includeSha: opts?.includeSha === true,
            refreshFrame: opts?.refreshFrame,
            stopAtPrompt: opts?.stopAtPrompt,
            batchSize: opts?.batchSize,
          }),
        {
          stepped: false,
          instructions: 0,
          cycles: 0,
          uartText: '',
          frame: this.getDisplayedFrame(),
          skippedForTransaction: true,
        }
      );
    }
    return await this.runViewerTransaction(() =>
      this.tickComputeUnlocked(maxInstructions, {
        includeSha: opts?.includeSha === true,
        refreshFrame: opts?.refreshFrame,
        stopAtPrompt: opts?.stopAtPrompt,
        batchSize: opts?.batchSize,
      })
    );
  }

  /**
   * Execute an RV32 binary or UART-producing guest command on the single bounded instance
   * so tests & interactive shell observe real state mutation -> sapphire projection -> decode.
   */
  async runGuestProgram(
    programBytes: Uint8Array,
    opts?: { entryPc?: number; maxInstructions?: number; stdinText?: string }
  ): Promise<{
    uartText: string;
    x10: number;
    instructions: number;
    frame: ViewerProjectionFrame;
  }> {
    return await this.runViewerTransaction(async () => {
      const inst = this.requireInstance();
      const entryPc = (opts?.entryPc ?? 0x80e00000) >>> 0;
      await inst.resetCold(entryPc);
      await inst.writeMemory(entryPc, programBytes);
      this.stateSha256Fresh = false;
      if (opts?.stdinText) await inst.writeUart(opts.stdinText);
      const step = await inst.advance({
        maxInstructions: opts?.maxInstructions ?? 256,
        stopOnSyscon: true,
      });
      const uartText =
        step.uartTxBytes.length > 0 ? new TextDecoder().decode(step.uartTxBytes) : '';
      if (uartText) {
        this.uartTranscript += uartText;
        for (const fn of this.uartListeners) fn(uartText, this.uartTranscript);
      }
      const snap = await inst.snapshot();
      const frame = await this.refreshProjectionFrameUnlocked({ includeSha: true });
      return { uartText, x10: snap.x[10] >>> 0, instructions: step.instructions, frame };
    });
  }

  async writeUart(input: string): Promise<void> {
    await this.runViewerTransaction(async () => {
      await this.requireInstance().writeUart(input);
    });
  }

  /**
   * Explicitly compute a fresh exact SHA-256 over the single bounded instance inside
   * a coherent transaction and update the displayed frame metadata.
   */
  async computeStateSha256(): Promise<string> {
    return await this.runViewerTransaction(async () => {
      const frame = await this.refreshProjectionFrameUnlocked({ includeSha: true });
      return frame.stateSha256;
    });
  }

  private async refreshProjectionFrameUnlocked(opts?: {
    includeSha?: boolean;
  }): Promise<ViewerProjectionFrame> {
    const inst = this.requireInstance();
    const exported = await inst.exportAuthoritativeCoreParticles();
    const curInsns = exported.instructions.toString();
    const curSeq = exported.stateMutationSeq;
    if (opts?.includeSha === true) {
      this.lastStateSha256 = await inst.computeStateSha256();
      this.stateSha256Fresh = true;
      this.stateSha256Instructions = curInsns;
      this.stateSha256MutationSeq = curSeq;
    } else {
      this.stateSha256Fresh =
        this.lastStateSha256.length > 0 &&
        this.stateSha256Instructions === curInsns &&
        this.stateSha256MutationSeq === curSeq;
    }
    const obs = inst.observe();
    const prevPositions = this.latestFrame ? this.latestFrame.scenePositions : null;
    this.frameRevision++;
    const frame = buildSapphireQuotientProjection(
      exported,
      this.stage,
      this.qualityTier,
      prevPositions,
      {
        frameRevision: this.frameRevision,
        computeRunning: this.computeRunning,
        renderPaused: this.renderPaused,
        renderBackend: this.renderBackend,
        stateSha256: this.lastStateSha256,
        stateSha256Fresh: this.stateSha256Fresh,
        stateSha256Instructions: this.stateSha256Instructions,
        stateSha256MutationSeq: this.stateSha256MutationSeq,
        isHardwareGpuCompute: this.isHardwareGpuCompute,
        isSoftwareWebGpuFallback: this.isSoftwareWebGpuFallback,
        adapterTier: this.adapterTier,
        deviceName: this.deviceName,
        bufferOwnership: this.bufferOwnership,
        schedule: obs.schedule ?? null,
      }
    );
    this.latestFrame = frame;
    if (!this.renderPaused) {
      this.emitFrame(frame);
    }
    return frame;
  }

  async refreshProjectionFrame(opts?: { includeSha?: boolean }): Promise<ViewerProjectionFrame> {
    return await this.runViewerTransaction(() => this.refreshProjectionFrameUnlocked(opts));
  }

  private emitFrame(frame: ViewerProjectionFrame): void {
    for (const fn of this.frameListeners) fn(frame);
  }

  async dispose(): Promise<void> {
    this.computeRunning = false;
    await this.runViewerTransaction(async () => {
      if (this.instance) {
        await this.instance.dispose();
        this.instance = null;
      }
      this.latestFrame = null;
      this.frozenRenderFrame = null;
      this.lastStateSha256 = '';
      this.stateSha256Fresh = false;
      this.stateSha256Instructions = null;
      this.stateSha256MutationSeq = null;
    });
  }

  private requireInstance(): BrowserAquariusEngineInstance {
    if (!this.instance) {
      throw new Error('ViewerRuntimeBinding is not booted; call bootSingleInstance() first');
    }
    return this.instance;
  }
}

export const viewerRuntimeBinding = new ViewerRuntimeBinding();
export type { BrowserParticleWordCodec };
export {
  StackedV2LiveBinding,
  stackedV2LiveBinding,
  type InspectedParticleV2,
  type LiveInverseVerifyReceipt,
  type LocalNativeEndpointStatus,
  type StackedV2ExecutionRoute,
  type StackedV2LiveBindingOptions,
  type StackedV2LiveSnapshot,
} from './stackedV2LiveBinding.ts';
