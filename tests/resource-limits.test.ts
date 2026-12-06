import { describe, expect, it, beforeEach } from 'vitest';
import {
  FrameTimeMonitor,
  MIN_DPR_SCALE,
  WATCHDOG_CONSECUTIVE_FRAMES,
  WATCHDOG_FRAME_MS,
  classifyDeviceProfile,
} from '../src/perf/AdaptiveQuality';
import { AQ8R_JUNCTIONS_PER_CYCLE, TIER_CONFIGS, useAquariusStore } from '../src/state/store';
import { Aq8rMachine3D } from '../src/scene/Aq8rMachine3D';
import aquariusSceneSrc from '../src/scene/AquariusScene.tsx?raw';
import liveViewportSrc from '../src/scene/LiveViewport.tsx?raw';
import controlBarSrc from '../src/ui/ControlBar.tsx?raw';
import unifiedNetlistSrc from '../src/computer/unifiedNetlist.ts?raw';

describe('Job 51 — Visualizer resource limits, watchdog, low-end detection & lazy Compute', () => {
  beforeEach(() => {
    useAquariusStore.setState({
      systemState: 'vessel',
      view: 'pole',
      tier: 'low',
      tierLocked: false,
      maxAutoTier: 'high',
      dprScale: 1,
      playing: true,
      watchdogPaused: false,
      watchdogReason: null,
      watchdogResumeToken: 0,
      deviceLost: false,
      canvasVisible: true,
    });
  });

  it('classifies low-end, mobile, WebGL2-only, reduced-motion, and battery-saver profiles safely before heavy work', () => {
    // Capable WebGPU desktop still starts light ('medium'), NEVER 'high' on cold load
    const desktop = classifyDeviceProfile({
      hasWebGPU: true,
      isFallbackAdapter: false,
      mobile: false,
      deviceMemoryGb: 16,
      hardwareConcurrency: 10,
      dpr: 2,
      maxStorageBufferBindingSize: 512 * 1024 * 1024,
      maxComputeInvocationsPerWorkgroup: 512,
      reducedMotion: false,
      batterySaver: false,
      saveData: false,
    });
    expect(desktop.tier).toBe('medium');
    expect(desktop.maxAutoTier).toBe('high');
    expect(desktop.lowEnd).toBe(false);

    // WebGL2-only browser starts at 'low'
    const webglOnly = classifyDeviceProfile({
      hasWebGPU: false,
      isFallbackAdapter: false,
      mobile: false,
      deviceMemoryGb: 8,
      hardwareConcurrency: 8,
      dpr: 1,
      maxStorageBufferBindingSize: undefined,
      maxComputeInvocationsPerWorkgroup: undefined,
      reducedMotion: false,
      batterySaver: false,
      saveData: false,
    });
    expect(webglOnly.tier).toBe('low');
    expect(webglOnly.preferWebGPU).toBe(false);
    expect(webglOnly.maxAutoTier).toBe('medium');

    // Low-memory (2 GB) & few-core (2 cores) laptop starts and stays at 'low'
    const lowMem = classifyDeviceProfile({
      hasWebGPU: true,
      isFallbackAdapter: false,
      mobile: false,
      deviceMemoryGb: 2,
      hardwareConcurrency: 2,
      dpr: 1,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      maxComputeInvocationsPerWorkgroup: 256,
      reducedMotion: false,
      batterySaver: false,
      saveData: false,
    });
    expect(lowMem.tier).toBe('low');
    expect(lowMem.maxAutoTier).toBe('low');
    expect(lowMem.lowEnd).toBe(true);

    // Mobile phone starts at 'low'
    const phone = classifyDeviceProfile({
      hasWebGPU: true,
      isFallbackAdapter: false,
      mobile: true,
      deviceMemoryGb: 4,
      hardwareConcurrency: 6,
      dpr: 3,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      maxComputeInvocationsPerWorkgroup: 256,
      reducedMotion: false,
      batterySaver: false,
      saveData: false,
    });
    expect(phone.tier).toBe('low');
    expect(phone.maxAutoTier).toBe('medium');

    // prefers-reduced-motion and battery saver both cap at 'low'
    const reduced = classifyDeviceProfile({
      hasWebGPU: true,
      isFallbackAdapter: false,
      mobile: false,
      deviceMemoryGb: 16,
      hardwareConcurrency: 8,
      dpr: 1,
      maxStorageBufferBindingSize: 256 * 1024 * 1024,
      maxComputeInvocationsPerWorkgroup: 512,
      reducedMotion: true,
      batterySaver: false,
      saveData: false,
    });
    expect(reduced.tier).toBe('low');
    expect(reduced.maxAutoTier).toBe('low');

    const battery = classifyDeviceProfile({
      hasWebGPU: true,
      isFallbackAdapter: false,
      mobile: false,
      deviceMemoryGb: 16,
      hardwareConcurrency: 8,
      dpr: 1,
      maxStorageBufferBindingSize: 256 * 1024 * 1024,
      maxComputeInvocationsPerWorkgroup: 512,
      reducedMotion: false,
      batterySaver: true,
      saveData: false,
    });
    expect(battery.tier).toBe('low');
    expect(battery.maxAutoTier).toBe('low');
  });

  it('caps DPR <= 1.5 on low/medium tiers and caps particles and AQ-8R junction evals per frame by tier', () => {
    expect(TIER_CONFIGS.low.dprMax).toBeLessThanOrEqual(1.5);
    expect(TIER_CONFIGS.medium.dprMax).toBeLessThanOrEqual(1.5);
    expect(TIER_CONFIGS.low.flowPerVessel).toBeLessThan(TIER_CONFIGS.medium.flowPerVessel);
    expect(TIER_CONFIGS.medium.flowPerVessel).toBeLessThan(TIER_CONFIGS.high.flowPerVessel);
    expect(TIER_CONFIGS.low.aq8rCyclesPerFrame).toBeLessThan(TIER_CONFIGS.medium.aq8rCyclesPerFrame);
    expect(TIER_CONFIGS.medium.aq8rCyclesPerFrame).toBeLessThan(TIER_CONFIGS.high.aq8rCyclesPerFrame);
    expect(TIER_CONFIGS.low.aq8rMaxJunctionEvalsPerFrame).toBe(
      TIER_CONFIGS.low.aq8rBurstCyclesPerFrame * AQ8R_JUNCTIONS_PER_CYCLE
    );
    expect(TIER_CONFIGS.low.planarReflection).toBe(false);
    expect(TIER_CONFIGS.medium.planarReflection).toBe(false);
    expect(TIER_CONFIGS.high.planarReflection).toBe(false);
  });

  it('watchdog steps down at once after 3 consecutive >100 ms frames, then pauses at floor and resumes cleanly', () => {
    const monitor = new FrameTimeMonitor(false);
    let tier: 'low' | 'medium' | 'high' = 'medium';
    let dprScale = 1.0;
    const stepDowns: Array<{ tier: string; dpr: number }> = [];
    const pauses: string[] = [];

    const tick = (deltaSec: number) => {
      monitor.step(
        deltaSec,
        tier,
        false,
        (next) => {
          tier = next;
        },
        () => {},
        (s) => {
          dprScale = s;
        },
        {
          onWatchdogStepDown: (nextTier, nextDpr) => stepDowns.push({ tier: nextTier, dpr: nextDpr }),
          onWatchdogPause: (reason) => pauses.push(reason),
        }
      );
    };

    // 2 slow frames followed by a fast frame must reset streak without tripping
    tick((WATCHDOG_FRAME_MS + 25) / 1000);
    tick((WATCHDOG_FRAME_MS + 30) / 1000);
    expect(monitor.slowFrameStreak).toBe(2);
    expect(stepDowns).toHaveLength(0);
    tick(0.016);
    expect(monitor.slowFrameStreak).toBe(0);

    // 3 consecutive >100 ms frames (even >500 ms!) step down IMMEDIATELY during warmup
    for (let i = 0; i < WATCHDOG_CONSECUTIVE_FRAMES; i++) {
      tick(0.16);
    }
    expect(tier).toBe('low');
    expect(dprScale).toBe(MIN_DPR_SCALE);
    expect(stepDowns).toHaveLength(1);
    expect(pauses).toHaveLength(0);

    // If frames STAY >100 ms for 3 more frames at floor ('low' + MIN_DPR_SCALE), pause cleanly
    for (let i = 0; i < WATCHDOG_CONSECUTIVE_FRAMES; i++) {
      tick(0.65);
    }
    expect(pauses).toEqual(['slow-frames']);

    // Store pause & resume lifecycle
    const st = useAquariusStore.getState();
    st.pauseByWatchdog('slow-frames');
    expect(useAquariusStore.getState().watchdogPaused).toBe(true);
    expect(useAquariusStore.getState().playing).toBe(false);
    expect(useAquariusStore.getState().tier).toBe('low');

    useAquariusStore.getState().resumeFromWatchdog();
    monitor.resetAfterResume();
    expect(useAquariusStore.getState().watchdogPaused).toBe(false);
    expect(useAquariusStore.getState().playing).toBe(true);
    expect(useAquariusStore.getState().watchdogResumeToken).toBe(1);
    expect(monitor.slowFrameStreak).toBe(0);
  });

  it('handles GPU device loss immediately with step-down and pause', () => {
    const monitor = new FrameTimeMonitor(false);
    let tier: 'low' | 'medium' | 'high' = 'high';
    let dprScale = 1.0;
    const pauses: string[] = [];

    monitor.handleDeviceLost(
      tier,
      (next) => {
        tier = next;
      },
      (s) => {
        dprScale = s;
      },
      (reason) => pauses.push(reason)
    );

    expect(tier).toBe('low');
    expect(dprScale).toBe(MIN_DPR_SCALE);
    expect(pauses).toEqual(['device-lost']);
  });

  it('promotes tier upward on sustained headroom while honoring maxAutoTier cap', () => {
    const monitor = new FrameTimeMonitor(false);
    let tier: 'low' | 'medium' | 'high' = 'low';

    // Run 15s at steady 60 fps -> promotes low -> medium, capped at maxAutoTier = 'medium'
    for (let i = 0; i < 950; i++) {
      monitor.step(
        1 / 60,
        tier,
        false,
        (next) => {
          tier = next;
        },
        () => {},
        undefined,
        { maxAutoTier: 'medium' }
      );
    }
    expect(tier).toBe('medium');

    // Allowing maxAutoTier = 'high' promotes medium -> high after cooldown + hysteresis
    for (let i = 0; i < 900; i++) {
      monitor.step(
        1 / 60,
        tier,
        false,
        (next) => {
          tier = next;
        },
        () => {},
        undefined,
        { maxAutoTier: 'high' }
      );
    }
    expect(tier).toBe('high');
  });

  it('preserves exact 4,679 AQ-8R junction count across low, medium, and high tiers while scaling particles only', () => {
    const mLow = new Aq8rMachine3D(null, 'low');
    const mMed = new Aq8rMachine3D(null, 'medium');
    const mHigh = new Aq8rMachine3D(null, 'high');
    try {
      expect(mLow.totalJunctions).toBe(4679);
      expect(mMed.totalJunctions).toBe(4679);
      expect(mHigh.totalJunctions).toBe(4679);
      expect(mLow.totalParticles).toBeLessThan(mMed.totalParticles);
      expect(mMed.totalParticles).toBeLessThan(mHigh.totalParticles);
    } finally {
      mLow.dispose();
      mMed.dispose();
      mHigh.dispose();
    }
  });

  it('enforces lazy Compute AQ-8R kernel start/stop, lazy netlist, visibility/off-screen pause, device.lost, and quiet pause line', () => {
    // Unified 180,737-junction netlist is lazily compiled, never eagerly on import
    expect(unifiedNetlistSrc).toContain('export function getUnifiedAq8rNetlist()');
    expect(unifiedNetlistSrc).not.toContain('export const UNIFIED_AQ8R_NETLIST: UnifiedAq8rNetlist = buildUnifiedAq8rNetlist()');

    // AQ-8R kernel starts ONLY when Compute or Particles live program opens (inside useEffect, never during render) and stops on exit
    expect(aquariusSceneSrc).toContain('if (!isAq8rNeeded || deviceLost)');
    expect(aquariusSceneSrc).toContain('if (!isParticlesOpen || deviceLost)');
    expect(aquariusSceneSrc).toContain('const kernel = Aq8rGpuKernel.create(renderer)');
    expect(aquariusSceneSrc).toContain('aq8rBridge.stopWorker()');
    expect(aquariusSceneSrc).toContain('{isComputeOpen && !deviceLost && (');

    // Visibility, off-screen IntersectionObserver, frameloop pause ('never' on pause/loss, 'demand' when hidden), and device.lost
    expect(liveViewportSrc).toContain('IntersectionObserver');
    expect(liveViewportSrc).toContain('visibilitychange');
    expect(liveViewportSrc).toContain("watchdogPaused || deviceLost ? 'never' : shouldRunLoop ? 'always' : 'demand'");
    expect(liveViewportSrc).toContain('backend?.device?.lost');
    expect(liveViewportSrc).toContain('webglcontextlost');

    // Quiet pause line & Resume control
    expect(controlBarSrc).toContain('paused to keep this device responsive');
    expect(controlBarSrc).toContain('resumeFromWatchdog');

    // FrameTimeMonitor preserves synced initialDprScale across remounts after device-lost
    const remounted = new FrameTimeMonitor(false, MIN_DPR_SCALE);
    expect(remounted.dprScale).toBe(MIN_DPR_SCALE);
  });
});
