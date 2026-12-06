/**
 * Aquarius Gate S09 / S11 — Sapphire Shadow-Core Adaptive Authoritative Particle Bridge
 * (`aquarius-viewer/src/cad/SapphireRuntimeBridge.ts`)
 *
 * Lifts the previous 64-particle display cap to adaptive instanced rendering up to
 * 16,384–65,536 rendered instances while supporting full computational populations
 * `N = 64 .. 1,048,576` with exact full-population accounting and zero alteration of
 * underlying ABI v2 or RV32 computation:
 *   - Independent controls for Simulation Capacity (`N = 64 .. 1,048,576`) and
 *     Visual Detail (`low` / `medium` / `high` / explicit `sampleStrideOverride`).
 *   - Deterministic uniform-stride sampling across the authoritative population,
 *     always ensuring the user-selected inspected particle is included.
 *   - Zero decorative wall-clock drift: optical/hologram phase derives strictly from
 *     executed `stateMutationSeq` or solver/engine phase, yielding exact `0.0` delta
 *     whenever computation is stopped across arbitrary camera/cutaway/quality changes.
 */

import {
  VIEWER_QUALITY_TIERS,
  type ViewerProjectionFrame,
  type ViewerQualityTier,
} from '../runtime/viewerRuntimeBinding.ts';

export const SAPPHIRE_DEFAULT_RENDERED_INSTANCES = 16_384 as const;
export const SAPPHIRE_MAX_RENDERED_INSTANCES = 65_536 as const;
export const SAPPHIRE_MIN_SIMULATION_CAPACITY = 64 as const;
export const SAPPHIRE_MAX_SIMULATION_CAPACITY = 1_048_576 as const;

export const SAPPHIRE_SIMULATION_CAPACITY_PRESETS = Object.freeze([
  64,
  256,
  1_024,
  4_096,
  16_384,
  65_536,
  262_144,
  1_048_576,
] as const);

export interface AdaptiveVisualDetailPreset {
  readonly tier: ViewerQualityTier;
  readonly maxRenderedInstances: number;
  readonly baseSampleStride: number;
}

export const ADAPTIVE_VISUAL_DETAIL_PRESETS: Record<ViewerQualityTier, AdaptiveVisualDetailPreset> = {
  low: { tier: 'low', maxRenderedInstances: 2_048, baseSampleStride: 4 },
  medium: { tier: 'medium', maxRenderedInstances: 16_384, baseSampleStride: 2 },
  high: { tier: 'high', maxRenderedInstances: 65_536, baseSampleStride: 1 },
};

export interface AdaptiveSamplingOptions {
  /** Optional explicit visual sample stride (>= 1). Overrides tier base stride without touching compute. */
  readonly sampleStrideOverride?: number | null;
  /** Optional explicit cap on rendered instances (clamped to [64, 65536]). */
  readonly maxRenderedOverride?: number | null;
  /** Optional particle index [0 .. N-1] that is guaranteed to be included in rendered sample. */
  readonly selectedParticleIndex?: number | null;
}

export interface StackedV2RenderInput {
  readonly stateMutationSeq: number;
  readonly stage: 'stage1' | 'stage2';
  readonly qualityTier: ViewerQualityTier;
  /** Total authoritative computational particle population N (64 .. 1,048,576). */
  readonly totalPopulationN: number;
  /** Interleaved (x, y, z) scene coordinates of the active sampled/full buffer. */
  readonly scenePositions: Float32Array;
  /** Interleaved (r, g, b) spectral/phase colors derived from 12-ch S3 + CRT state. */
  readonly sceneColors: Float32Array;
  /** How many particles are materialized in `scenePositions` (<= totalPopulationN). */
  readonly availablePositionCount: number;
  /** Authoritative optical phase (rad) derived from executed computation/solver (NEVER wall-clock). */
  readonly authoritativePhaseRad: number;
  /** Optional source stride if `scenePositions` was already strided from `totalPopulationN`. */
  readonly sourceStride?: number;
}

export interface SapphireBufferSyncResult {
  readonly renderedParticleCount: number;
  readonly totalAuthoritativeParticles: number;
  readonly effectiveSampleStride: number;
  readonly maxRenderedCapacity: number;
  readonly populationCoverageRatio: number;
  readonly authoritativePhaseRad: number;
  readonly maxPositionDelta: number;
  readonly stateMutationSeq: number;
  readonly qualityTier: ViewerQualityTier;
  readonly selectedParticleRenderedSlot: number | null;
}

/**
 * Pure Three.js-compatible typed-array host for the sapphire shadow core's adaptive instanced
 * particle buffer. Supports dynamic sizing up to 65,536 rendered instances while tracking
 * authoritative populations up to 1,048,576 particles with zero per-frame allocations once sized.
 */
export class SapphireAuthoritativeParticleBuffer {
  private capacity: number;
  /** Interleaved `(x, y, z)` scene positions inside the `30.0 x 15.0 mm` sapphire prism. */
  positionArray: Float32Array;
  /** Interleaved `(r, g, b)` phase/spectral colors derived from executed coordinates & 12-ch S3 phase. */
  colorArray: Float32Array;
  /** Maps each rendered instance index -> its authoritative source particle index in `[0 .. N-1]`. */
  sourceIndexArray: Uint32Array;

  private lastMutationSeq = -1;
  private lastStage = '';
  private lastTier: ViewerQualityTier | '' = '';
  private lastEffectiveStride = 0;
  private lastPhaseRad = 0.0;
  private renderedCount = 0;
  private totalAuthoritativeCount = 0;
  private resizedRevision = 0;

  constructor(initialCapacity: number = SAPPHIRE_DEFAULT_RENDERED_INSTANCES) {
    const clamped = Math.max(
      64,
      Math.min(SAPPHIRE_MAX_RENDERED_INSTANCES, Math.floor(initialCapacity))
    );
    this.capacity = clamped;
    this.positionArray = new Float32Array(clamped * 3);
    this.colorArray = new Float32Array(clamped * 3);
    this.sourceIndexArray = new Uint32Array(clamped);
  }

  get maxParticles(): number {
    return this.capacity;
  }

  getResizedRevision(): number {
    return this.resizedRevision;
  }

  /**
   * Dynamically grow backing typed arrays up to `SAPPHIRE_MAX_RENDERED_INSTANCES` (65,536)
   * when higher visual detail is requested, preserving zero per-frame heap allocation in steady state.
   */
  ensureCapacity(requiredInstances: number): boolean {
    const target = Math.max(
      64,
      Math.min(SAPPHIRE_MAX_RENDERED_INSTANCES, Math.ceil(requiredInstances))
    );
    if (target <= this.capacity) return false;
    this.capacity = target;
    this.positionArray = new Float32Array(target * 3);
    this.colorArray = new Float32Array(target * 3);
    this.sourceIndexArray = new Uint32Array(target);
    this.renderedCount = 0;
    this.lastMutationSeq = -1;
    this.resizedRevision++;
    return true;
  }

  /**
   * Compute adaptive stride so rendered instances fit cleanly within the visual detail budget
   * while faithfully representing the entire computational population `totalN`.
   */
  computeAdaptivePlan(
    totalN: number,
    qualityTier: ViewerQualityTier,
    opts?: AdaptiveSamplingOptions
  ): { maxBudget: number; effectiveStride: number; expectedRendered: number } {
    const preset = ADAPTIVE_VISUAL_DETAIL_PRESETS[qualityTier];
    const requestedCap =
      opts?.maxRenderedOverride && opts.maxRenderedOverride > 0
        ? Math.min(SAPPHIRE_MAX_RENDERED_INSTANCES, Math.max(64, Math.floor(opts.maxRenderedOverride)))
        : preset.maxRenderedInstances;

    const minStrideForBudget = Math.max(1, Math.ceil(totalN / requestedCap));
    const userOrTierStride =
      opts?.sampleStrideOverride && opts.sampleStrideOverride >= 1
        ? Math.floor(opts.sampleStrideOverride)
        : preset.baseSampleStride;

    // For small populations (e.g., RV32 51 core particles), honor legacy VIEWER_QUALITY_TIERS stride
    // directly without starving the display; for large N, adapt stride to stay within requestedCap.
    const effectiveStride =
      totalN <= 64
        ? opts?.sampleStrideOverride && opts.sampleStrideOverride >= 1
          ? Math.floor(opts.sampleStrideOverride)
          : VIEWER_QUALITY_TIERS[qualityTier].visualSampleStride
        : Math.max(userOrTierStride, minStrideForBudget);

    const expectedRendered = Math.min(requestedCap, Math.ceil(totalN / effectiveStride));
    return { maxBudget: requestedCap, effectiveStride, expectedRendered };
  }

  /**
   * Synchronize GPU/WebGL2 instance arrays directly from an authoritative RV32 `ViewerProjectionFrame`.
   * Preserves exact `0.0` drift whenever compute is stopped.
   */
  syncFromProjectionFrame(
    frame: ViewerProjectionFrame,
    opts?: AdaptiveSamplingOptions
  ): SapphireBufferSyncResult {
    const phaseRad =
      frame.stateMutationSeq === this.lastMutationSeq
        ? this.lastPhaseRad
        : ((frame.stateMutationSeq % 3600) / 3600) * Math.PI * 2;

    return this.syncFromStackedV2Frame(
      {
        stateMutationSeq: frame.stateMutationSeq,
        stage: frame.stage,
        qualityTier: frame.qualityTier,
        totalPopulationN: frame.particleCount,
        scenePositions: frame.scenePositions,
        sceneColors: frame.sceneColors,
        availablePositionCount: frame.particleCount,
        authoritativePhaseRad: phaseRad,
        sourceStride: 1,
      },
      opts
    );
  }

  /**
   * Synchronize adaptive instanced arrays from an ABI v2 live computation frame
   * (supporting `totalPopulationN` up to 1,048,576 and rendered instances up to 65,536).
   */
  syncFromStackedV2Frame(
    frame: StackedV2RenderInput,
    opts?: AdaptiveSamplingOptions
  ): SapphireBufferSyncResult {
    const plan = this.computeAdaptivePlan(frame.totalPopulationN, frame.qualityTier, opts);
    this.ensureCapacity(Math.max(plan.expectedRendered, plan.maxBudget));

    const sourceStride = Math.max(1, frame.sourceStride ?? 1);
    const avail = Math.min(
      frame.availablePositionCount,
      Math.floor(frame.scenePositions.length / 3),
      Math.floor(frame.sceneColors.length / 3)
    );
    const localStride = Math.max(1, Math.ceil(plan.effectiveStride / sourceStride));
    const renderLimit = Math.min(this.capacity, plan.maxBudget);

    const phaseRad =
      frame.stateMutationSeq === this.lastMutationSeq
        ? this.lastPhaseRad
        : frame.authoritativePhaseRad;

    const canCompareDelta =
      this.lastMutationSeq >= 0 &&
      this.lastStage === frame.stage &&
      this.lastTier === frame.qualityTier &&
      this.lastEffectiveStride === plan.effectiveStride;

    let writeIdx = 0;
    let maxDelta = 0.0;
    let selectedSlot: number | null = null;
    const selectedIdx =
      opts?.selectedParticleIndex !== null && opts?.selectedParticleIndex !== undefined
        ? Math.max(0, Math.min(frame.totalPopulationN - 1, Math.floor(opts.selectedParticleIndex)))
        : null;

    for (let i = 0; i < avail && writeIdx < renderLimit; i += localStride) {
      const srcOff = i * 3;
      const dstOff = writeIdx * 3;
      const nx = frame.scenePositions[srcOff + 0];
      const ny = frame.scenePositions[srcOff + 1];
      const nz = frame.scenePositions[srcOff + 2];

      if (canCompareDelta && writeIdx < this.renderedCount) {
        const dx = Math.abs(nx - this.positionArray[dstOff + 0]);
        const dy = Math.abs(ny - this.positionArray[dstOff + 1]);
        const dz = Math.abs(nz - this.positionArray[dstOff + 2]);
        const d = Math.max(dx, dy, dz);
        if (d > maxDelta) maxDelta = d;
      }

      this.positionArray[dstOff + 0] = nx;
      this.positionArray[dstOff + 1] = ny;
      this.positionArray[dstOff + 2] = nz;

      this.colorArray[dstOff + 0] = frame.sceneColors[srcOff + 0];
      this.colorArray[dstOff + 1] = frame.sceneColors[srcOff + 1];
      this.colorArray[dstOff + 2] = frame.sceneColors[srcOff + 2];

      const globalIdx = i * sourceStride;
      this.sourceIndexArray[writeIdx] = globalIdx;
      if (selectedIdx !== null && globalIdx === selectedIdx) {
        selectedSlot = writeIdx;
      }
      writeIdx++;
    }

    // Guarantee user-selected particle is always visible if present in available buffer
    if (selectedIdx !== null && selectedSlot === null && avail > 0 && writeIdx > 0) {
      const localTarget = Math.min(avail - 1, Math.floor(selectedIdx / sourceStride));
      const slot = writeIdx < renderLimit ? writeIdx++ : writeIdx - 1;
      const srcOff = localTarget * 3;
      const dstOff = slot * 3;
      this.positionArray[dstOff + 0] = frame.scenePositions[srcOff + 0];
      this.positionArray[dstOff + 1] = frame.scenePositions[srcOff + 1];
      this.positionArray[dstOff + 2] = frame.scenePositions[srcOff + 2];
      this.colorArray[dstOff + 0] = frame.sceneColors[srcOff + 0];
      this.colorArray[dstOff + 1] = frame.sceneColors[srcOff + 1];
      this.colorArray[dstOff + 2] = frame.sceneColors[srcOff + 2];
      this.sourceIndexArray[slot] = selectedIdx;
      selectedSlot = slot;
    }

    this.renderedCount = writeIdx;
    this.totalAuthoritativeCount = frame.totalPopulationN;
    this.lastMutationSeq = frame.stateMutationSeq;
    this.lastStage = frame.stage;
    this.lastTier = frame.qualityTier;
    this.lastEffectiveStride = plan.effectiveStride;
    this.lastPhaseRad = phaseRad;

    const coverage =
      frame.totalPopulationN > 0 ? Number((writeIdx / frame.totalPopulationN).toFixed(6)) : 0;

    return {
      renderedParticleCount: writeIdx,
      totalAuthoritativeParticles: frame.totalPopulationN,
      effectiveSampleStride: plan.effectiveStride,
      maxRenderedCapacity: this.capacity,
      populationCoverageRatio: coverage,
      authoritativePhaseRad: phaseRad,
      maxPositionDelta: maxDelta,
      stateMutationSeq: frame.stateMutationSeq,
      qualityTier: frame.qualityTier,
      selectedParticleRenderedSlot: selectedSlot,
    };
  }

  getRenderedCount(): number {
    return this.renderedCount;
  }

  getTotalAuthoritativeCount(): number {
    return this.totalAuthoritativeCount;
  }

  getAuthoritativePhaseRad(): number {
    return this.lastPhaseRad;
  }
}
