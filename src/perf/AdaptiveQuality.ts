import type { QualityTier, WatchdogReason } from '../state/store';

export interface DeviceSignals {
  readonly hasWebGPU: boolean;
  readonly isFallbackAdapter: boolean;
  readonly mobile: boolean;
  readonly deviceMemoryGb: number | undefined;
  readonly hardwareConcurrency: number;
  readonly dpr: number;
  readonly maxStorageBufferBindingSize: number | undefined;
  readonly maxComputeInvocationsPerWorkgroup: number | undefined;
  readonly reducedMotion: boolean;
  readonly batterySaver: boolean;
  readonly saveData: boolean;
}

export interface ProbeResult {
  tier: QualityTier;
  maxAutoTier: QualityTier;
  preferWebGPU: boolean;
  score: number;
  lowEnd: boolean;
  reducedMotion: boolean;
  batterySaver: boolean;
  reason: string;
}

interface AdapterLimitsLike {
  readonly maxStorageBufferBindingSize?: number;
  readonly maxComputeInvocationsPerWorkgroup?: number;
}

interface AdapterLike {
  readonly limits?: AdapterLimitsLike;
  readonly isFallbackAdapter?: boolean;
}

interface GpuLike {
  requestAdapter: () => Promise<AdapterLike | null>;
}

interface BatteryManagerLike {
  readonly charging?: boolean;
  readonly level?: number;
}

const MIB = 1024 * 1024;
const BATTERY_PROBE_TIMEOUT_MS = 250;

export const WATCHDOG_FRAME_MS = 100;
export const WATCHDOG_CONSECUTIVE_FRAMES = 3;

export function isMobileDevice(uaOverride?: string): boolean {
  if (typeof navigator === 'undefined' && uaOverride === undefined) return false;

  const ua = uaOverride ?? (typeof navigator !== 'undefined' ? navigator.userAgent || '' : '');
  const mobileUa = /Mobi|Android|iPhone|iPad|iPod/i.test(ua);
  const narrowTouch =
    uaOverride === undefined &&
    typeof window !== 'undefined' &&
    window.innerWidth <= 820 &&
    ('ontouchstart' in window || (typeof navigator !== 'undefined' && navigator.maxTouchPoints > 0));

  return mobileUa || narrowTouch;
}

function finiteLimit(value: number | undefined): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value > 0
    ? value
    : undefined;
}

function detectReducedMotion(): boolean {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return false;
  try {
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  } catch {
    return false;
  }
}

async function detectBatterySaver(): Promise<boolean> {
  if (typeof navigator === 'undefined') return false;
  const nav = navigator as Navigator & {
    getBattery?: () => Promise<BatteryManagerLike>;
    connection?: { saveData?: boolean };
  };
  if (nav.connection?.saveData) return true;
  if (typeof nav.getBattery !== 'function') return false;
  try {
    const battery = await Promise.race([
      nav.getBattery(),
      new Promise<null>((resolve) => setTimeout(() => resolve(null), BATTERY_PROBE_TIMEOUT_MS)),
    ]);
    if (!battery) return false;
    const lowUnplugged =
      battery.charging === false &&
      typeof battery.level === 'number' &&
      Number.isFinite(battery.level) &&
      battery.level <= 0.25;
    return lowUnplugged;
  } catch {
    return false;
  }
}

/**
 * Pure tier classifier from pre-collected hardware/browser signals.
 * Enforces "start light, grow only on measured headroom":
 * - Never starts on 'high' on cold load (highest cold-start tier is 'medium').
 * - Any low-end, mobile, WebGL2-only, reduced-motion, battery-saver, low-memory,
 *   few-core, or constrained-adapter profile starts on 'low'.
 */
export function classifyDeviceProfile(signals: DeviceSignals): ProbeResult {
  const memGb =
    typeof signals.deviceMemoryGb === 'number' &&
    Number.isFinite(signals.deviceMemoryGb) &&
    signals.deviceMemoryGb > 0
      ? signals.deviceMemoryGb
      : undefined;
  const cores =
    Number.isFinite(signals.hardwareConcurrency) && signals.hardwareConcurrency > 0
      ? signals.hardwareConcurrency
      : 4;
  const dpr = Number.isFinite(signals.dpr) && signals.dpr > 0 ? signals.dpr : 1;
  const storageLimit = finiteLimit(signals.maxStorageBufferBindingSize);
  const invocationLimit = finiteLimit(signals.maxComputeInvocationsPerWorkgroup);

  const weakAdapter =
    signals.isFallbackAdapter ||
    (storageLimit !== undefined && storageLimit < 128 * MIB) ||
    (invocationLimit !== undefined && invocationLimit < 256);

  const lowMemory = memGb !== undefined && memGb <= 4;
  const veryLowMemory = memGb !== undefined && memGb <= 2;
  const fewCores = cores <= 4;
  const veryFewCores = cores <= 2;
  const constrainedPower = signals.reducedMotion || signals.batterySaver || signals.saveData;

  const lowEnd =
    !signals.hasWebGPU ||
    signals.mobile ||
    weakAdapter ||
    lowMemory ||
    fewCores ||
    constrainedPower;

  let score = signals.hasWebGPU ? 36 : 12;
  if (signals.hasWebGPU && !signals.isFallbackAdapter) {
    if (storageLimit !== undefined) {
      if (storageLimit >= 256 * MIB) score += 12;
      else if (storageLimit >= 128 * MIB) score += 7;
      else score -= 6;
    }
    if (invocationLimit !== undefined) {
      if (invocationLimit >= 512) score += 8;
      else if (invocationLimit >= 256) score += 4;
      else score -= 6;
    }
  }
  if (memGb !== undefined) {
    if (memGb >= 8) score += 18;
    else if (memGb >= 4) score += 8;
    else score -= 8;
  } else {
    score += signals.mobile ? 4 : 10;
  }
  if (cores >= 8) score += 16;
  else if (cores >= 6) score += 10;
  else if (cores >= 4) score += 4;
  else score -= 8;

  if (dpr >= 3) score -= 8;
  else if (dpr > 2) score -= 4;
  if (signals.mobile) score -= 22;
  if (signals.isFallbackAdapter) score -= 24;
  if (constrainedPower) score -= 20;

  score = Math.max(0, Math.min(100, Math.round(score)));

  // Start light: NEVER allocate at 'high' on load. Grow only on measured headroom.
  const tier: QualityTier = lowEnd || score < 62 ? 'low' : 'medium';

  // Cap auto-promotion ceiling on constrained devices so headroom spikes cannot destabilize them.
  let maxAutoTier: QualityTier = 'high';
  if (constrainedPower || veryLowMemory || veryFewCores || signals.isFallbackAdapter) {
    maxAutoTier = 'low';
  } else if (!signals.hasWebGPU || signals.mobile || lowMemory || weakAdapter) {
    maxAutoTier = 'medium';
  }

  const storageReason =
    storageLimit === undefined ? 'n/a' : `${Math.round(storageLimit / MIB)}MiB`;

  return {
    tier,
    maxAutoTier,
    preferWebGPU: signals.hasWebGPU && !signals.isFallbackAdapter,
    score,
    lowEnd,
    reducedMotion: signals.reducedMotion,
    batterySaver: signals.batterySaver || signals.saveData,
    reason:
      `webgpu=${signals.hasWebGPU} fallback=${signals.isFallbackAdapter} storage=${storageReason} ` +
      `invocations=${invocationLimit ?? 'n/a'} mem=${memGb ?? 'n/a'}GB cores=${cores} ` +
      `dpr=${dpr.toFixed(2)} mobile=${signals.mobile} reducedMotion=${signals.reducedMotion} ` +
      `batterySaver=${signals.batterySaver || signals.saveData}`,
  };
}

export async function probeInitialTier(): Promise<ProbeResult> {
  const params =
    typeof window !== 'undefined' ? new URLSearchParams(window.location.search) : null;
  const forcedTier = params?.get('tier');
  const forcedBackend = params?.get('backend');

  let adapter: AdapterLike | null = null;

  if (forcedBackend !== 'webgl2' && typeof navigator !== 'undefined' && 'gpu' in navigator) {
    try {
      const gpu = (navigator as Navigator & { gpu?: GpuLike }).gpu;
      adapter = gpu ? await gpu.requestAdapter() : null;
    } catch {
      adapter = null;
    }
  }

  const hasWebGPU = Boolean(adapter) && forcedBackend !== 'webgl2';
  const mobile = isMobileDevice();
  const reducedMotion = detectReducedMotion();
  const batterySaver = await detectBatterySaver();
  const nav =
    typeof navigator !== 'undefined'
      ? (navigator as Navigator & {
          deviceMemory?: number;
          connection?: { saveData?: boolean };
        })
      : undefined;

  const classified = classifyDeviceProfile({
    hasWebGPU,
    isFallbackAdapter: Boolean(adapter?.isFallbackAdapter),
    mobile,
    deviceMemoryGb: nav?.deviceMemory,
    hardwareConcurrency: nav?.hardwareConcurrency ?? 4,
    dpr: typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1,
    maxStorageBufferBindingSize: adapter?.limits?.maxStorageBufferBindingSize,
    maxComputeInvocationsPerWorkgroup: adapter?.limits?.maxComputeInvocationsPerWorkgroup,
    reducedMotion,
    batterySaver,
    saveData: Boolean(nav?.connection?.saveData),
  });

  if (forcedTier === 'high' || forcedTier === 'medium' || forcedTier === 'low') {
    return {
      ...classified,
      tier: forcedTier,
      maxAutoTier: forcedTier,
      preferWebGPU: forcedBackend === 'webgl2' ? false : hasWebGPU,
      score: forcedTier === 'high' ? 100 : forcedTier === 'medium' ? 60 : 25,
      reason: `query override tier=${forcedTier} (${classified.reason})`,
    };
  }

  return classified;
}

const TIER_ORDER: readonly QualityTier[] = ['low', 'medium', 'high'];

const INITIAL_WARMUP_SEC = 2.0;
export const MIN_DPR_SCALE = 0.6;
const DPR_SCALE_STEP = 0.15;

export interface FrameWatchdogOptions {
  /** Maximum tier allowed for automatic upward promotion (respects low-end/battery caps). */
  maxAutoTier?: QualityTier;
  /** Called immediately when >100 ms frames persist for 3 frames and the monitor steps down. */
  onWatchdogStepDown?: (nextTier: QualityTier, nextDprScale: number) => void;
  /** Called when frame time stays >100 ms for 3 frames even at the lowest tier & DPR. */
  onWatchdogPause?: (reason: WatchdogReason) => void;
}

export class FrameTimeMonitor {
  private readonly isMobile: boolean;
  private ewmaMs = 16.67;
  private lowAccumSec = 0;
  private highAccumSec = 0;
  private cooldownSec = 0;
  private reportAccumSec = 0;
  private warmupRemainingSec = INITIAL_WARMUP_SEC;
  private ignoreNextVisibleDelta = false;
  private dprScaleValue = 1;
  private consecutiveSlowFrames = 0;

  constructor(isMobileOverride?: boolean, initialDprScale = 1) {
    this.isMobile = isMobileOverride ?? isMobileDevice();
    this.dprScaleValue = Math.max(MIN_DPR_SCALE, Math.min(1, initialDprScale));
  }

  /** Current multiplier for the renderer's base DPR. */
  get dprScale(): number {
    return this.dprScaleValue;
  }

  /** Current consecutive slow-frame (>100 ms) streak count. */
  get slowFrameStreak(): number {
    return this.consecutiveSlowFrames;
  }

  /** Mark next visible frame as returning from hidden/paused state so resume delta is ignored once. */
  markHiddenOrPaused(): void {
    this.ignoreNextVisibleDelta = true;
    this.lowAccumSec = 0;
    this.highAccumSec = 0;
    this.consecutiveSlowFrames = 0;
  }

  /** Reset watchdog counters after user clicks Resume. */
  resetAfterResume(): void {
    this.ignoreNextVisibleDelta = true;
    this.consecutiveSlowFrames = 0;
    this.lowAccumSec = 0;
    this.highAccumSec = 0;
    this.ewmaMs = 16.67;
    this.cooldownSec = 4.0;
    this.warmupRemainingSec = 1.0;
  }

  /**
   * Immediate step-down / pause handler for WebGPU `device.lost` or WebGL2 context loss.
   */
  handleDeviceLost(
    currentTier: QualityTier,
    onTierChange: (next: QualityTier) => void,
    onDprScaleChange?: (scale: number) => void,
    onWatchdogPause?: (reason: WatchdogReason) => void
  ): void {
    this.consecutiveSlowFrames = 0;
    this.lowAccumSec = 0;
    this.highAccumSec = 0;
    this.cooldownSec = 10.0;
    this.dprScaleValue = MIN_DPR_SCALE;
    onDprScaleChange?.(MIN_DPR_SCALE);
    if (currentTier !== 'low') {
      onTierChange('low');
    }
    onWatchdogPause?.('device-lost');
  }

  /**
   * Monitors EWMA frame times + hard >100 ms / 3-frame watchdog with hidden-tab spike immunity,
   * 2s shader-compile warmup grace for gentle scaling, progressive DPR scaling, and bi-directional hysteresis.
   */
  step(
    deltaSec: number,
    currentTier: QualityTier,
    tierLocked: boolean,
    onTierChange: (next: QualityTier) => void,
    onFpsReport: (fps: number) => void,
    onDprScaleChange?: (scale: number) => void,
    watchdog?: FrameWatchdogOptions
  ): void {
    const hidden = typeof document !== 'undefined' && document.hidden;

    if (hidden) {
      this.markHiddenOrPaused();
      return;
    }

    if (this.ignoreNextVisibleDelta || !Number.isFinite(deltaSec) || deltaSec <= 0) {
      this.ignoreNextVisibleDelta = false;
      this.lowAccumSec = 0;
      this.highAccumSec = 0;
      this.reportAccumSec = 0;
      this.consecutiveSlowFrames = 0;
      return;
    }

    const rawMs = deltaSec * 1000;

    // Watchdog: >100 ms for 3 consecutive frames steps down AT ONCE (even during warmup/cooldown/tierLocked).
    // If already at the lowest tier & DPR floor and it stays >100 ms for 3 frames, pause cleanly.
    if (rawMs > WATCHDOG_FRAME_MS) {
      this.consecutiveSlowFrames++;
      if (this.consecutiveSlowFrames >= WATCHDOG_CONSECUTIVE_FRAMES) {
        this.consecutiveSlowFrames = 0;
        this.lowAccumSec = 0;
        this.highAccumSec = 0;

        const idx = TIER_ORDER.indexOf(currentTier);
        const canDropTier = idx > 0;
        const canDropDpr = this.dprScaleValue > MIN_DPR_SCALE + 0.001;

        if (canDropTier || canDropDpr) {
          const nextTier = canDropTier ? TIER_ORDER[idx - 1] : currentTier;
          if (canDropDpr) {
            this.dprScaleValue = MIN_DPR_SCALE;
            onDprScaleChange?.(this.dprScaleValue);
          }
          if (canDropTier) {
            onTierChange(nextTier);
          }
          this.cooldownSec = 8.0;
          watchdog?.onWatchdogStepDown?.(nextTier, this.dprScaleValue);
        } else {
          watchdog?.onWatchdogPause?.('slow-frames');
        }
        return;
      }
    } else {
      this.consecutiveSlowFrames = 0;
    }

    const dt = Math.min(Math.max(deltaSec, 0.001), 0.25);
    const ms = dt * 1000;
    this.ewmaMs = this.ewmaMs * 0.92 + ms * 0.08;
    const fps = 1000 / this.ewmaMs;

    this.reportAccumSec += dt;
    if (this.reportAccumSec >= 0.45) {
      this.reportAccumSec = 0;
      onFpsReport(Math.round(fps));
    }

    if (this.warmupRemainingSec > 0) {
      this.warmupRemainingSec = Math.max(0, this.warmupRemainingSec - dt);
      this.lowAccumSec = 0;
      this.highAccumSec = 0;
      return;
    }

    if (tierLocked) {
      this.lowAccumSec = 0;
      this.highAccumSec = 0;
      return;
    }

    if (this.cooldownSec > 0) {
      this.cooldownSec = Math.max(0, this.cooldownSec - dt);
      this.lowAccumSec = 0;
      this.highAccumSec = 0;
      return;
    }

    const downThreshold = this.isMobile ? 25 : 44;
    const upThreshold = this.isMobile ? 38 : 57;
    const maxTierIdx = TIER_ORDER.indexOf(watchdog?.maxAutoTier ?? 'high');
    const canReduceDpr =
      onDprScaleChange !== undefined && this.dprScaleValue > MIN_DPR_SCALE + 0.001;
    const canRestoreDpr = onDprScaleChange !== undefined && this.dprScaleValue < 0.999;

    if (fps < downThreshold) {
      this.lowAccumSec += dt;
      this.highAccumSec = 0;

      const requiredSec = canReduceDpr ? 1.25 : 2.5;

      if (this.lowAccumSec >= requiredSec) {
        if (canReduceDpr && onDprScaleChange) {
          const nextScale = Math.max(
            MIN_DPR_SCALE,
            this.dprScaleValue - DPR_SCALE_STEP
          );
          this.dprScaleValue = Math.round(nextScale * 100) / 100;
          onDprScaleChange(this.dprScaleValue);
          this.cooldownSec = 2.0;
        } else {
          const idx = TIER_ORDER.indexOf(currentTier);
          if (idx > 0) {
            onTierChange(TIER_ORDER[idx - 1]);
            this.cooldownSec = 5.5;
          }
        }
        this.lowAccumSec = 0;
      }
    } else if (fps > upThreshold) {
      this.highAccumSec += dt;
      this.lowAccumSec = 0;

      const requiredSec = canRestoreDpr ? 4.0 : 6.0;

      if (this.highAccumSec >= requiredSec) {
        if (canRestoreDpr && onDprScaleChange) {
          const nextScale = Math.min(1, this.dprScaleValue + DPR_SCALE_STEP);
          this.dprScaleValue = Math.round(nextScale * 100) / 100;
          onDprScaleChange(this.dprScaleValue);
          this.cooldownSec = 3.0;
        } else {
          const idx = TIER_ORDER.indexOf(currentTier);
          if (idx >= 0 && idx < maxTierIdx) {
            onTierChange(TIER_ORDER[idx + 1]);
            this.cooldownSec = 6.5;
          }
        }
        this.highAccumSec = 0;
      }
    } else {
      this.lowAccumSec = Math.max(0, this.lowAccumSec - dt * 0.5);
      this.highAccumSec = Math.max(0, this.highAccumSec - dt * 0.5);
    }
  }
}
