import { create } from 'zustand';
import type { Bit } from '../math/junction';
import { THETA_NAND_OPTIMAL } from '../math/junction';
import type { CadGateView, CadHardwareKind, SapphireStageKind } from '../cad/types';
import { U3_CANONICAL_PROGRAMS } from '../math/computeMachine';
import type { ComputeBackendKind } from '../runtime/engine/browserRuntimeAdapter.ts';

export type SystemState = 'vessel' | 'field' | 'ring' | 'junction' | 'program' | 'compute' | 'particles' | 'cad';
export type ComputeSubMode = 'aq8r' | 'fib' | 'u3';
export type ViewPreset = 'ring' | 'equator' | 'pole' | 'oblique' | 'free';
export type QualityTier = 'high' | 'medium' | 'low';
export type SceneMode = 'aquarius' | 'cad';
export type IntroPhase = 'poster' | 'hold' | 'glide' | 'done';

export type WatchdogReason = 'slow-frames' | 'device-lost';
export type VisualizerEngineMode = 'stacked-v2' | 'rv32-compat';

export const AQ8R_JUNCTIONS_PER_CYCLE = 180_737;

export interface TierConfig {
  tier: QualityTier;
  /** Equal full flow trails per vessel across all 12 vessels (no hero dimming). */
  flowPerVessel: number;
  /** Equal reciprocal twin pairs per vessel across all 12 vessels. */
  twinPairsPerVessel: number;
  trailPoints: number;
  dprMax: number;
  physicalGlass: boolean;
  planarReflection: boolean;
  bloom: boolean;
  dof: boolean;
  grainVignette: boolean;
  /** Steady AQ-8R cycles per frame in Compute view (keeps GPU dispatch <= 8 ms). */
  aq8rCyclesPerFrame: number;
  /** Burst AQ-8R cycles per frame during interactive terminal commands. */
  aq8rBurstCyclesPerFrame: number;
  /** Firm cap on AQ-8R junction evaluations per frame for this tier. */
  aq8rMaxJunctionEvalsPerFrame: number;
}

export const TIER_CONFIGS: Record<QualityTier, TierConfig> = {
  high: {
    tier: 'high',
    flowPerVessel: 2200,
    twinPairsPerVessel: 28,
    trailPoints: 9,
    dprMax: 1.75,
    physicalGlass: true,
    planarReflection: false,
    bloom: true,
    dof: true,
    grainVignette: true,
    aq8rCyclesPerFrame: 5,
    aq8rBurstCyclesPerFrame: 12,
    aq8rMaxJunctionEvalsPerFrame: 12 * AQ8R_JUNCTIONS_PER_CYCLE,
  },
  medium: {
    tier: 'medium',
    flowPerVessel: 1000,
    twinPairsPerVessel: 14,
    trailPoints: 7,
    dprMax: 1.5,
    physicalGlass: false,
    planarReflection: false,
    bloom: true,
    dof: false,
    grainVignette: true,
    aq8rCyclesPerFrame: 3,
    aq8rBurstCyclesPerFrame: 8,
    aq8rMaxJunctionEvalsPerFrame: 8 * AQ8R_JUNCTIONS_PER_CYCLE,
  },
  low: {
    tier: 'low',
    flowPerVessel: 360,
    twinPairsPerVessel: 6,
    trailPoints: 5,
    dprMax: 1.0,
    physicalGlass: false,
    planarReflection: false,
    bloom: false,
    dof: false,
    grainVignette: false,
    aq8rCyclesPerFrame: 2,
    aq8rBurstCyclesPerFrame: 4,
    aq8rMaxJunctionEvalsPerFrame: 4 * AQ8R_JUNCTIONS_PER_CYCLE,
  },
};

export interface AquariusState {
  // Flowing paper system state (States 1..5 + CAD)
  systemState: SystemState;

  // View & camera
  view: ViewPreset;
  focusedVessel: number; // default 10 (Aquarius)
  cinemaLoop: boolean;
  cameraTransitionId: number;

  // Time (0..30s exact closed loop)
  timeSec: number;
  playing: boolean;

  // Interactive dissection
  explode: number; // 0..1 target
  sectionEnabled: boolean;
  sectionAngle: number;

  // State 4 (Theorem A10 Junction) interactive inputs & Kelvin field bias
  junctionA: Bit;
  junctionB: Bit;
  junctionTheta: number; // 0.05..0.80 (NOR: (0, 1/3], NAND: (1/3, 2/3])
  junctionManual: boolean;

  // State 5 (Theorem A13 Universal Network U_2) interactive program & inputs
  programBits: [Bit, Bit, Bit, Bit]; // p_00, p_01, p_10, p_11
  programA0: Bit;
  programA1: Bit;
  programManual: boolean;

  // State 6 (Compute — 200-junction Fibonacci processor & 36-junction U_3 network)
  computeSubMode: ComputeSubMode;
  computeStepToken: number;
  computeResetToken: number;
  u3ProgramBits: [Bit, Bit, Bit, Bit, Bit, Bit, Bit, Bit];
  u3Inputs: [Bit, Bit, Bit];
  u3Manual: boolean;

  // Particles view (multi-channel frequency state: bench pattern vs live AQ-8R program)
  particlesProgramActive: boolean;

  // Scene mode (kept synchronized with systemState === 'cad')
  mode: SceneMode;
  cadAssetUrl: string | null;
  cadHardware: CadHardwareKind;
  sapphireStage: SapphireStageKind;
  cadGateView: CadGateView;
  cadIsolatedPartId: string | null;
  cadHiddenPartIds: string[];

  // Opening sequence & quiet inspector drawer
  introPhase: IntroPhase;
  inspectorOpen: boolean;

  // Rendering & adaptive performance
  tier: QualityTier;
  tierLocked: boolean;
  maxAutoTier: QualityTier;
  dprScale: number;
  backend: 'webgpu' | 'webgl2' | 'pending';
  fps: number;
  sceneReady: boolean;
  watchdogPaused: boolean;
  watchdogReason: WatchdogReason | null;
  watchdogResumeToken: number;
  deviceLost: boolean;
  canvasVisible: boolean;

  // R08 / S11 Authoritative live computation visualizer state (ABI v2 + optional RV32 compat)
  allocatedEngines: 1;
  visualizerEngineMode: VisualizerEngineMode;
  simulationCapacityN: number;
  visualSampleStrideOverride: number | null;
  selectedParticleIndex: number;
  localNativeEndpoint: string;
  computeRunning: boolean;
  renderPaused: boolean;
  computeBackend: ComputeBackendKind;
  isGpuCompute: boolean;
  isHardwareGpuCompute: boolean;
  isSoftwareWebGpuFallback: boolean;
  sapphireCodecFamily: 'pass_h' | 'pass_d';

  // Actions
  beginIntroHold: () => void;
  beginIntroGlide: () => void;
  finishIntro: () => void;
  toggleInspector: () => void;
  setInspectorOpen: (open: boolean) => void;
  setSystemState: (next: SystemState) => void;
  setView: (view: ViewPreset) => void;
  focusVessel: (index: number) => void;
  setCinemaLoop: (enabled: boolean) => void;
  setTimeSec: (t: number) => void;
  advanceTime: (dt: number) => void;
  togglePlaying: () => void;
  setPlaying: (playing: boolean) => void;
  setExplode: (value: number) => void;
  toggleExplode: () => void;
  toggleSection: () => void;
  setSectionEnabled: (enabled: boolean) => void;
  setSectionAngle: (rad: number) => void;
  toggleJunctionA: () => void;
  toggleJunctionB: () => void;
  setJunctionTheta: (theta: number) => void;
  setJunctionAuto: (auto: boolean) => void;
  toggleProgramBit: (idx: 0 | 1 | 2 | 3) => void;
  setProgramPreset: (bits: [Bit, Bit, Bit, Bit]) => void;
  setProgramAuto: (auto: boolean) => void;
  toggleProgramInput: (which: 0 | 1) => void;
  setComputeSubMode: (sub: ComputeSubMode) => void;
  stepComputeFib: (steps?: number) => void;
  resetComputeFib: () => void;
  setU3Preset: (presetIdx: number) => void;
  setU3Auto: (auto: boolean) => void;
  toggleU3ProgramBit: (idx: number) => void;
  toggleU3Input: (which: 0 | 1 | 2) => void;
  setParticlesProgramActive: (active: boolean) => void;
  setMode: (mode: SceneMode) => void;
  setCadAssetUrl: (url: string | null) => void;
  setCadHardware: (hw: CadHardwareKind) => void;
  setSapphireStage: (stage: SapphireStageKind) => void;
  setCadGateView: (gate: CadGateView) => void;
  setCadIsolatedPartId: (id: string | null) => void;
  toggleCadHiddenPart: (id: string) => void;
  resetCadVisibility: () => void;
  setTier: (tier: QualityTier, lock?: boolean) => void;
  setMaxAutoTier: (tier: QualityTier) => void;
  setDprScale: (scale: number) => void;
  setBackend: (backend: 'webgpu' | 'webgl2') => void;
  setFps: (fps: number) => void;
  setSceneReady: (ready: boolean) => void;
  pauseByWatchdog: (reason: WatchdogReason) => void;
  resumeFromWatchdog: () => void;
  setDeviceLost: (lost: boolean) => void;
  setCanvasVisible: (visible: boolean) => void;
  setComputeRunning: (running: boolean) => void;
  setRenderPaused: (paused: boolean) => void;
  setComputeBackendInfo: (info: {
    computeBackend: ComputeBackendKind;
    isGpuCompute: boolean;
    isHardwareGpuCompute?: boolean;
    isSoftwareWebGpuFallback?: boolean;
  }) => void;
  setSapphireCodecFamily: (family: 'pass_h' | 'pass_d') => void;
  setVisualizerEngineMode: (mode: VisualizerEngineMode) => void;
  setSimulationCapacityN: (n: number) => void;
  setVisualSampleStrideOverride: (stride: number | null) => void;
  setSelectedParticleIndex: (index: number) => void;
  setLocalNativeEndpoint: (url: string) => void;
}

export const T_LOOP_SEC = 30.0;

export const useAquariusStore = create<AquariusState>((set) => ({
  systemState: 'cad',

  view: 'pole',
  focusedVessel: 10,
  cinemaLoop: false,
  cameraTransitionId: 0,

  timeSec: 17.5,
  playing: true,

  explode: 0,
  sectionEnabled: false,
  sectionAngle: 0,

  junctionA: 0,
  junctionB: 1,
  junctionTheta: THETA_NAND_OPTIMAL,
  junctionManual: false,

  programBits: [0, 1, 1, 0], // XOR default
  programA0: 1,
  programA1: 0,
  programManual: false,

  computeSubMode: 'aq8r',
  computeStepToken: 0,
  computeResetToken: 0,
  u3ProgramBits: [...U3_CANONICAL_PROGRAMS[0].truthTable] as [Bit, Bit, Bit, Bit, Bit, Bit, Bit, Bit],
  u3Inputs: [1, 1, 0],
  u3Manual: false,
  particlesProgramActive: false,

  mode: 'cad',
  cadAssetUrl: null,
  cadHardware: 'sapphire',
  sapphireStage: 'stage1',
  cadGateView: 'overview',
  cadIsolatedPartId: null,
  cadHiddenPartIds: [],

  introPhase: 'poster',
  inspectorOpen: false,

  tier: 'low',
  tierLocked: false,
  maxAutoTier: 'high',
  dprScale: 1,
  backend: 'pending',
  fps: 60,
  sceneReady: false,
  watchdogPaused: false,
  watchdogReason: null,
  watchdogResumeToken: 0,
  deviceLost: false,
  canvasVisible: true,

  allocatedEngines: 1,
  visualizerEngineMode: 'stacked-v2',
  simulationCapacityN: 4096,
  visualSampleStrideOverride: null,
  selectedParticleIndex: 0,
  localNativeEndpoint: 'http://127.0.0.1:4318',
  computeRunning: true,
  renderPaused: false,
  computeBackend: 'cpu-fp32-particle',
  isGpuCompute: false,
  isHardwareGpuCompute: false,
  isSoftwareWebGpuFallback: false,
  sapphireCodecFamily: 'pass_h',

  beginIntroHold: () =>
    set((s) => (s.introPhase === 'poster' ? { introPhase: 'hold' } : s)),

  beginIntroGlide: () =>
    set((s) =>
      s.introPhase === 'hold'
        ? {
            introPhase: 'glide',
            view: 'equator',
            cameraTransitionId: s.cameraTransitionId + 1,
          }
        : s
    ),

  finishIntro: () => set({ introPhase: 'done' }),

  toggleInspector: () => set((s) => ({ inspectorOpen: !s.inspectorOpen })),
  setInspectorOpen: (inspectorOpen) => set({ inspectorOpen }),

  setSystemState: (next) =>
    set((s) => {
      const nextMode: SceneMode = next === 'cad' ? 'cad' : 'aquarius';
      let nextView = s.view;
      if (next === 'ring') nextView = 'ring';
      else if (next === 'field') nextView = 'oblique';
      else if (next === 'particles') {
        nextView = s.systemState === 'particles' ? s.view : 'equator';
      } else if (next === 'vessel' && (s.systemState === 'ring' || s.systemState === 'junction' || s.systemState === 'program' || s.systemState === 'compute' || s.systemState === 'particles' || s.systemState === 'cad')) {
        nextView = 'equator';
      }
      return {
        systemState: next,
        mode: nextMode,
        view: nextView,
        cinemaLoop: false,
        introPhase: 'done',
        cameraTransitionId: s.cameraTransitionId + 1,
      };
    }),

  setView: (view) =>
    set((s) => ({
      view,
      systemState:
        s.systemState === 'particles'
          ? 'particles'
          : view === 'ring'
            ? 'ring'
            : s.systemState === 'ring' || s.systemState === 'junction' || s.systemState === 'program' || s.systemState === 'compute' || s.systemState === 'cad'
              ? 'vessel'
              : s.systemState,
      mode: 'aquarius',
      cinemaLoop: false,
      introPhase: 'done',
      cameraTransitionId: s.cameraTransitionId + 1,
    })),

  focusVessel: (index) =>
    set((s) => ({
      focusedVessel: ((index % 12) + 12) % 12,
      systemState:
        s.systemState === 'field'
          ? 'field'
          : s.systemState === 'particles'
            ? 'particles'
            : 'vessel',
      mode: 'aquarius',
      view: s.view === 'ring' ? 'oblique' : s.view,
      cinemaLoop: false,
      introPhase: 'done',
      cameraTransitionId: s.cameraTransitionId + 1,
    })),

  setCinemaLoop: (cinemaLoop) =>
    set((s) => ({
      cinemaLoop,
      playing: cinemaLoop ? true : s.playing,
      introPhase: 'done',
      cameraTransitionId: s.cameraTransitionId + 1,
    })),

  setTimeSec: (t) =>
    set({
      timeSec: ((t % T_LOOP_SEC) + T_LOOP_SEC) % T_LOOP_SEC,
      introPhase: 'done',
    }),

  advanceTime: (dt) =>
    set((s) =>
      s.playing && s.introPhase !== 'poster'
        ? { timeSec: (((s.timeSec + dt) % T_LOOP_SEC) + T_LOOP_SEC) % T_LOOP_SEC }
        : s
    ),

  togglePlaying: () => set((s) => ({ playing: !s.playing })),
  setPlaying: (playing) => set({ playing }),

  setExplode: (value) => set({ explode: Math.max(0, Math.min(1, value)) }),
  toggleExplode: () => set((s) => ({ explode: s.explode > 0.5 ? 0 : 1 })),

  toggleSection: () => set((s) => ({ sectionEnabled: !s.sectionEnabled })),
  setSectionEnabled: (sectionEnabled) => set({ sectionEnabled }),
  setSectionAngle: (sectionAngle) => set({ sectionAngle }),

  toggleJunctionA: () =>
    set((s) => ({ junctionA: (s.junctionA === 1 ? 0 : 1) as Bit, junctionManual: true })),
  toggleJunctionB: () =>
    set((s) => ({ junctionB: (s.junctionB === 1 ? 0 : 1) as Bit, junctionManual: true })),
  setJunctionTheta: (theta) =>
    set({ junctionTheta: Math.max(0.05, Math.min(0.80, theta)), junctionManual: true }),
  setJunctionAuto: (auto) => set({ junctionManual: !auto }),

  toggleProgramBit: (idx) =>
    set((s) => {
      const next: [Bit, Bit, Bit, Bit] = [...s.programBits];
      next[idx] = (next[idx] === 1 ? 0 : 1) as Bit;
      return { programBits: next, programManual: true };
    }),
  setProgramPreset: (bits) =>
    set({ programBits: [...bits] as [Bit, Bit, Bit, Bit], programManual: true }),
  setProgramAuto: (auto) => set({ programManual: !auto }),
  toggleProgramInput: (which) =>
    set((s) =>
      which === 0
        ? { programA0: (s.programA0 === 1 ? 0 : 1) as Bit, programManual: true }
        : { programA1: (s.programA1 === 1 ? 0 : 1) as Bit, programManual: true }
    ),

  setComputeSubMode: (computeSubMode) => set({ computeSubMode }),
  stepComputeFib: (steps = 1) =>
    set((s) => ({ computeStepToken: s.computeStepToken + steps })),
  resetComputeFib: () =>
    set((s) => ({ computeResetToken: s.computeResetToken + 1 })),
  setU3Preset: (presetIdx) => {
    const p = U3_CANONICAL_PROGRAMS[((presetIdx % U3_CANONICAL_PROGRAMS.length) + U3_CANONICAL_PROGRAMS.length) % U3_CANONICAL_PROGRAMS.length];
    set({
      u3ProgramBits: [...p.truthTable] as [Bit, Bit, Bit, Bit, Bit, Bit, Bit, Bit],
      u3Manual: true,
    });
  },
  setU3Auto: (auto) => set({ u3Manual: !auto }),
  toggleU3ProgramBit: (idx) =>
    set((s) => {
      const next = [...s.u3ProgramBits] as [Bit, Bit, Bit, Bit, Bit, Bit, Bit, Bit];
      if (idx >= 0 && idx < 8) next[idx] = (next[idx] === 1 ? 0 : 1) as Bit;
      return { u3ProgramBits: next, u3Manual: true };
    }),
  toggleU3Input: (which) =>
    set((s) => {
      const next: [Bit, Bit, Bit] = [...s.u3Inputs];
      next[which] = (next[which] === 1 ? 0 : 1) as Bit;
      return { u3Inputs: next, u3Manual: true };
    }),
  setParticlesProgramActive: (particlesProgramActive) => set({ particlesProgramActive }),

  setMode: (mode) =>
    set((s) => ({
      mode,
      systemState: mode === 'cad' ? 'cad' : s.systemState === 'cad' ? 'vessel' : s.systemState,
      cameraTransitionId: s.cameraTransitionId + 1,
    })),
  setCadAssetUrl: (cadAssetUrl) => set({ cadAssetUrl }),
  setCadHardware: (cadHardware) =>
    set({ cadHardware, cadIsolatedPartId: null, cadHiddenPartIds: [] }),
  setSapphireStage: (sapphireStage) =>
    set({ sapphireStage, cadIsolatedPartId: null, cadHiddenPartIds: [] }),
  setCadGateView: (cadGateView) => set({ cadGateView }),
  setCadIsolatedPartId: (cadIsolatedPartId) => set({ cadIsolatedPartId }),
  toggleCadHiddenPart: (id) =>
    set((s) => ({
      cadHiddenPartIds: s.cadHiddenPartIds.includes(id)
        ? s.cadHiddenPartIds.filter((x) => x !== id)
        : [...s.cadHiddenPartIds, id],
    })),
  resetCadVisibility: () => set({ cadIsolatedPartId: null, cadHiddenPartIds: [] }),

  setTier: (tier, lock = false) =>
    set((s) => ({ tier, tierLocked: lock ? true : s.tierLocked })),
  setMaxAutoTier: (maxAutoTier) => set({ maxAutoTier }),
  setDprScale: (dprScale) => set({ dprScale: Math.max(0.5, Math.min(1, dprScale)) }),
  setBackend: (backend) => set({ backend }),
  setFps: (fps) => set({ fps }),
  setSceneReady: (sceneReady) => set({ sceneReady }),
  pauseByWatchdog: (reason) =>
    set((s) => ({
      watchdogPaused: true,
      watchdogReason: reason,
      playing: false,
      tier: 'low',
      dprScale: 0.6,
      deviceLost: reason === 'device-lost' ? true : s.deviceLost,
    })),
  resumeFromWatchdog: () =>
    set((s) => ({
      watchdogPaused: false,
      watchdogReason: null,
      playing: true,
      watchdogResumeToken: s.watchdogResumeToken + 1,
    })),
  setDeviceLost: (deviceLost) => set({ deviceLost }),
  setCanvasVisible: (canvasVisible) => set({ canvasVisible }),
  setComputeRunning: (computeRunning) => set({ computeRunning }),
  setRenderPaused: (renderPaused) => set({ renderPaused }),
  setComputeBackendInfo: ({
    computeBackend,
    isGpuCompute,
    isHardwareGpuCompute = false,
    isSoftwareWebGpuFallback = false,
  }) =>
    set({ computeBackend, isGpuCompute, isHardwareGpuCompute, isSoftwareWebGpuFallback }),
  setSapphireCodecFamily: (sapphireCodecFamily) => set({ sapphireCodecFamily }),
  setVisualizerEngineMode: (visualizerEngineMode) => set({ visualizerEngineMode }),
  setSimulationCapacityN: (n) =>
    set({ simulationCapacityN: Math.max(64, Math.min(1_048_576, Math.floor(n / 32) * 32)) }),
  setVisualSampleStrideOverride: (stride) =>
    set({
      visualSampleStrideOverride: stride !== null && stride >= 1 ? Math.floor(stride) : null,
    }),
  setSelectedParticleIndex: (index) =>
    set((s) => ({
      selectedParticleIndex: Math.max(0, Math.min(s.simulationCapacityN - 1, Math.floor(index))),
    })),
  setLocalNativeEndpoint: (localNativeEndpoint) => set({ localNativeEndpoint }),
}));
