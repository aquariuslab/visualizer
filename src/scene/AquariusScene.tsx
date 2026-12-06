import { useEffect, useMemo, useRef, useState } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { uniform } from 'three/tsl';
import {
  AQUARIUS_INDEX,
  N_VESSELS,
  R_RING,
  STREAM_TORUS_INDICES,
  Z_GROUND,
  getAquariusMathBundle,
  vesselAngle,
} from '../math/aquarius';
import {
  buildCoreRingGeometry,
  buildGlassHemisphereGeometry,
  buildStreamTorusGeometry,
} from './geometry';
import {
  createCoreFilamentMaterial,
  createCoreHaloMaterial,
  createGlassMaterial,
  createGlassSpecularCoatMaterial,
  createObsidianFloorMaterial,
  createSectionUniforms,
  createStreamTorusMaterial,
  createStudioEnvironment,
} from './Materials';
import { AquariusFlowSystem } from './FlowParticles';
import {
  ChannelParticlesSystem,
  type ChannelLiveParity,
} from './ChannelParticles';
import {
  buildBenchPatternBytes,
  packAq8rStateBytes,
} from '../math/particleChannels';
import { AquariusRingCouplingSystem } from './RingCoupling';
import { FieldHeatSystem } from './FieldHeatState';
import { JunctionState } from './JunctionState';
import { ProgramState } from './ProgramState';
import { ComputeState } from './ComputeState';
import { ComputeGpuParityRunner } from './ComputeGpuParity';
import type { Aq8rMachine3D } from './Aq8rMachine3D';
import { aq8rBridge } from '../computer/aq8rBridge';
import { Aq8rGpuKernel } from '../computer/aq8rGpuKernel';
import { assembleAq8r } from '../computer/assembler';
import { MONITOR_ROM_WORDS } from '../computer/monitorRom';
import { Aq8rJunctionMachine } from '../computer/netlist';
import {
  VESSEL_BREATH_SCALE,
  evalRingModeQ,
  ringOrdinal,
} from '../math/ringCoupling';
import {
  ExplodeSpring,
  computeRingVesselTransform,
  computeVesselExplode,
} from './ExplodeSystem';
import { createPostFX, type PostFXController } from './PostFX';
import { CameraRig } from './CameraRig';
import { FrameTimeMonitor } from '../perf/AdaptiveQuality';
import {
  getComputeBoundingPoints,
  measureComputeFreeRect,
  measureProjectedFraming,
  type ComputeFramingMetrics,
} from '../math/computeFraming';
import { useAquariusStore, TIER_CONFIGS, type SystemState, type ViewPreset } from '../state/store';
import type { CadGateView, CadHardwareKind, SapphireStageKind } from '../cad/types';

declare global {
  interface Window {
    __aquariusDebug?: {
      isReady: () => boolean;
      getState: () => ReturnType<typeof useAquariusStore.getState>;
      setState: (patch: Partial<ReturnType<typeof useAquariusStore.getState>>) => void;
      snapView: (
        view: ViewPreset,
        opts?: { explode?: number; sectionEnabled?: boolean; timeSec?: number; systemState?: SystemState }
      ) => void;
      snapState: (
        systemState: SystemState,
        opts?: { view?: ViewPreset; explode?: number; sectionEnabled?: boolean; timeSec?: number }
      ) => void;
      snapCadGate?: (gate: CadGateView, explode?: number) => void;
      snapCadHardware?: (
        hardware: CadHardwareKind,
        opts?: { gate?: CadGateView; stage?: SapphireStageKind; explode?: number; sectionEnabled?: boolean }
      ) => void;
      snapCamera?: (pos: [number, number, number], target: [number, number, number]) => void;
      typeTerminal?: (cmd: string) => void;
      getTerminalText?: () => string;
      getAq8rEngineInfo?: () => {
        mode: 'webgpu-kernel' | 'webgl2-worker' | 'inactive';
        kernelActive: boolean;
        junctionsOnGpu: number;
        zeroCpuRenderCopy: boolean;
        renderedJunctions: number;
        particleCount: number;
      };
      benchmarkGpuCycles?: (cycles?: number) => Promise<unknown>;
      runGpuDifferentialGate?: (programCount?: number, cyclesPerProgram?: number) => Promise<unknown>;
      verifyComputeParticleParity?: () => Promise<unknown>;
      verifyParticlesChannelParity?: () => Promise<unknown>;
      getParticlesChannelInfo?: () => {
        active: boolean;
        source: 'bench' | 'program';
        totalParticles: number;
        byteSlots: number;
        particlesPerByte: number;
        parity: ChannelLiveParity | null;
      };
      getComputeFramingMetrics?: () => ComputeFramingMetrics | null;
      verifyGpuReadback: () => Promise<unknown>;
    };
  }
}

const VESSEL_INDICES = Array.from({ length: N_VESSELS }, (_, i) => i);
const _camToFocusScratch = new THREE.Vector2();

export function AquariusScene() {
  const { gl, scene, camera, setDpr } = useThree();
  const renderer = gl as unknown as WebGPURenderer;

  const tier = useAquariusStore((s) => s.tier);
  const dprScale = useAquariusStore((s) => s.dprScale);
  const isComputeOpen = useAquariusStore((s) => s.systemState === 'compute');
  const isParticlesOpen = useAquariusStore((s) => s.systemState === 'particles');
  const particlesProgramActive = useAquariusStore((s) => s.particlesProgramActive);
  const isJunctionOpen = useAquariusStore((s) => s.systemState === 'junction');
  const isProgramOpen = useAquariusStore((s) => s.systemState === 'program');
  const deviceLost = useAquariusStore((s) => s.deviceLost);
  const watchdogResumeToken = useAquariusStore((s) => s.watchdogResumeToken);
  const focusVessel = useAquariusStore((s) => s.focusVessel);
  const isAq8rNeeded = isComputeOpen || (isParticlesOpen && particlesProgramActive);

  // Sync effective DPR immediately whenever tier or watchdog dprScale changes
  useEffect(() => {
    const nativeDpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
    const baseDpr = Math.min(nativeDpr, TIER_CONFIGS[tier].dprMax);
    setDpr(Math.max(0.75, Math.round(baseDpr * dprScale * 100) / 100));
  }, [tier, dprScale, setDpr]);

  const mathBundle = useMemo(() => getAquariusMathBundle(2048), []);
  const sectionUniforms = useMemo(() => createSectionUniforms(), []);
  const uTorusOpacity = useMemo(() => uniform(0.05), []);
  const uCoreBoost = useMemo(() => uniform(1.0), []);

  // Studio PMREM environment matching the 4 reference plates
  useEffect(() => {
    const envTex = createStudioEnvironment(renderer);
    scene.environment = envTex;
    return () => {
      if (scene.environment === envTex) scene.environment = null;
      envTex.dispose();
    };
  }, [renderer, scene]);

  // Shared exact procedural geometries — identical crisp core filament & glass on all 12 vessels
  const geos = useMemo(() => {
    const segAz = tier === 'high' ? 96 : tier === 'medium' ? 64 : 44;
    const segEl = tier === 'high' ? 48 : tier === 'medium' ? 32 : 24;
    const upperGlass = buildGlassHemisphereGeometry('upper', segAz, segEl, false);
    const lowerGlass = buildGlassHemisphereGeometry('lower', segAz, segEl, false);
    const coreRing = buildCoreRingGeometry(0.0020, 224, 14);
    const haloRing = buildCoreRingGeometry(0.0068, 160, 12);
    const streamTori = STREAM_TORUS_INDICES.map((sIdx) =>
      buildStreamTorusGeometry(mathBundle.shells[sIdx].a, tier === 'low' ? 36 : 56, tier === 'low' ? 64 : 96)
    );
    return { upperGlass, lowerGlass, coreRing, haloRing, streamTori };
  }, [mathBundle, tier]);

  useEffect(() => {
    return () => {
      geos.upperGlass.dispose();
      geos.lowerGlass.dispose();
      geos.coreRing.dispose();
      geos.haloRing.dispose();
      geos.streamTori.forEach((g) => g.dispose());
    };
  }, [geos]);

  // Tiered TSL materials — all 12 vessels at equal full brilliance (zero hero dimming)
  const mats = useMemo(() => {
    const glass = createGlassMaterial(tier, true, sectionUniforms);
    const coat = tier === 'high' ? createGlassSpecularCoatMaterial(true, sectionUniforms) : null;
    const core = createCoreFilamentMaterial(true, sectionUniforms, uCoreBoost);
    const halo = createCoreHaloMaterial(true, sectionUniforms, uCoreBoost);
    const streamTori = STREAM_TORUS_INDICES.map((_, i) =>
      createStreamTorusMaterial(i, uTorusOpacity, sectionUniforms)
    );
    const floor = createObsidianFloorMaterial(tier);
    return { glass, coat, core, halo, streamTori, floor };
  }, [tier, sectionUniforms, uTorusOpacity, uCoreBoost]);

  useEffect(() => {
    return () => {
      mats.glass.dispose();
      mats.coat?.dispose();
      mats.core.dispose();
      mats.halo.dispose();
      mats.streamTori.forEach((m) => m.dispose());
      mats.floor.dispose();
    };
  }, [mats]);

  // GPU-evaluated exact TSL trail & particle system
  const flowSystem = useMemo(
    () => new AquariusFlowSystem(tier, sectionUniforms),
    [tier, sectionUniforms]
  );

  // Theorem A9 GPU ring coupling: 12 slender clear-glass equatorial channels + signed luminous exchange flow
  const ringCoupling = useMemo(
    () => new AquariusRingCouplingSystem(sectionUniforms),
    [sectionUniforms]
  );

  // State 2 (Theorems A6–A8): axial magnetic field lines, crossed thermal gradient, mirror-odd Lorentz torsion
  const fieldHeat = useMemo(() => new FieldHeatSystem(sectionUniforms), [sectionUniforms]);

  // State 6 (Compute): WebGPU TSL compute-shader parity runner for the 200-junction Fibonacci processor
  const computeGpu = useMemo(() => new ComputeGpuParityRunner(), []);

  // State 6 (Compute -> AQ-8R) & Particles live program: Full 180,737-junction native WebGPU compute kernel.
  // Created inside useEffect (never impure during render) ONLY when Compute or a Particles live program opens,
  // and stopped/disposed as soon as another view opens or GPU device is lost!
  const [aq8rGpuKernel, setAq8rGpuKernel] = useState<Aq8rGpuKernel | null>(null);
  const [channelParticles, setChannelParticles] = useState<ChannelParticlesSystem | null>(null);
  const channelParticlesRef = useRef<ChannelParticlesSystem | null>(null);

  useEffect(() => {
    const isWebGPU = Boolean(
      (renderer as unknown as { backend?: { isWebGPUBackend?: boolean } }).backend?.isWebGPUBackend
    );
    aq8rBridge.setPreferGpuKernel(isWebGPU);
  }, [renderer]);

  useEffect(() => {
    if (!isAq8rNeeded || deviceLost) {
      setAq8rGpuKernel(null);
      aq8rBridge.attachGpuKernel(null);
      aq8rBridge.stopWorker();
      return;
    }
    const kernel = Aq8rGpuKernel.create(renderer);
    if (kernel) {
      kernel.setDeviceLostListener(() => {
        const st = useAquariusStore.getState();
        monitorRef.current.handleDeviceLost(
          st.tier,
          (next) => st.setTier(next, false),
          (scale) => st.setDprScale(scale),
          (reason) => st.pauseByWatchdog(reason)
        );
      });
    } else {
      aq8rBridge.setPreferGpuKernel(false);
    }
    aq8rBridge.attachGpuKernel(kernel);
    setAq8rGpuKernel(kernel);
    return () => {
      setAq8rGpuKernel(null);
      aq8rBridge.attachGpuKernel(null);
      aq8rBridge.stopWorker();
      kernel?.dispose();
    };
  }, [renderer, isAq8rNeeded, deviceLost]);

  // Lazy-allocate Particles view frequency-channel particle system ONLY when Particles opens
  useEffect(() => {
    if (!isParticlesOpen || deviceLost) {
      channelParticlesRef.current = null;
      setChannelParticles(null);
      return;
    }
    const sys = new ChannelParticlesSystem(renderer, tier, sectionUniforms);
    channelParticlesRef.current = sys;
    setChannelParticles(sys);
    return () => {
      if (channelParticlesRef.current === sys) channelParticlesRef.current = null;
      setChannelParticles(null);
      sys.dispose();
    };
  }, [renderer, tier, sectionUniforms, isParticlesOpen, deviceLost]);

  // Reset watchdog slow-frame streak cleanly after user clicks Resume
  useEffect(() => {
    if (watchdogResumeToken > 0) {
      monitorRef.current.resetAfterResume();
    }
  }, [watchdogResumeToken]);

  useEffect(() => {
    return () => {
      flowSystem.dispose();
    };
  }, [flowSystem]);

  useEffect(() => {
    return () => {
      ringCoupling.dispose();
    };
  }, [ringCoupling]);

  useEffect(() => {
    return () => {
      fieldHeat.dispose();
    };
  }, [fieldHeat]);

  // Tiered TSL PostProcessing (bloom + grain + vignette + top-tier DOF)
  const postFxRef = useRef<PostFXController | null>(null);
  useEffect(() => {
    const fx = createPostFX(renderer, scene, camera, tier);
    postFxRef.current = fx;
    return () => {
      fx.dispose();
      postFxRef.current = null;
    };
  }, [renderer, scene, camera, tier]);

  // Refs for vessel groups, hemispheres, and stream tori for smooth 60fps animation without React rerenders
  const ringWorldGroupRef = useRef<THREE.Group | null>(null);
  const floorMeshRef = useRef<THREE.Mesh | null>(null);
  const aq8rMachineRef = useRef<Aq8rMachine3D | null>(null);
  const vesselGroupRefs = useRef<(THREE.Group | null)[]>([]);
  const upperGlassRefs = useRef<(THREE.Mesh | null)[]>([]);
  const lowerGlassRefs = useRef<(THREE.Mesh | null)[]>([]);
  const toriRefs = useRef<(THREE.Mesh | null)[][]>(
    VESSEL_INDICES.map(() => [null, null, null])
  );

  const springRef = useRef(new ExplodeSpring());
  const monitorRef = useRef(
    new FrameTimeMonitor(undefined, useAquariusStore.getState().dprScale)
  );
  const vesselDeltasRef = useRef(new Float32Array(N_VESSELS * 4));
  const vesselCentersYUpRef = useRef(new Float32Array(N_VESSELS * 3));
  const vesselQModesRef = useRef(new Float32Array(N_VESSELS));
  const flowParamsRef = useRef({
    timeSec: 17.5,
    slabWeight: 0,
    viewDirLocalXY: [1, 0] as [number, number],
    cameraLocalPos: [25.8, 0, 0] as [number, number, number],
    vesselDeltas: vesselDeltasRef.current,
    explode: 0,
    poleMode: 0,
    focusVesselLocal: [R_RING, 0, 0] as [number, number, number],
    focusAttenWeight: 0,
  });
  const snapViewRef = useRef<((view: ViewPreset, systemState?: SystemState) => void) | null>(null);
  const snapPoseRef = useRef<
    ((pos: [number, number, number], target: [number, number, number]) => void) | null
  >(null);
  const focusDistRef = useRef(11.4);
  const fieldWeightRef = useRef(0.0);

  // Attach Aquarius-specific snapView, snapState & GPU readback onto the persistent debug bridge
  useEffect(() => {
    const bridge = window.__aquariusDebug;
    if (bridge) {
      bridge.snapView = (view, opts) => {
        const nextState: SystemState =
          opts?.systemState ?? (view === 'ring' ? 'ring' : 'vessel');
        const patch: Partial<ReturnType<typeof useAquariusStore.getState>> = {
          systemState: nextState,
          mode: nextState === 'cad' ? 'cad' : 'aquarius',
          view,
          cinemaLoop: false,
          introPhase: 'done',
          playing: false,
        };
        if (opts?.explode !== undefined) {
          patch.explode = opts.explode;
          springRef.current.snap(opts.explode);
        }
        if (opts?.sectionEnabled !== undefined) {
          patch.sectionEnabled = opts.sectionEnabled;
        }
        if (opts?.timeSec !== undefined) {
          patch.timeSec = opts.timeSec;
        }
        fieldWeightRef.current = nextState === 'field' ? 1.0 : 0.0;
        useAquariusStore.setState(patch);
        snapViewRef.current?.(view, nextState);
      };
      bridge.snapState = (systemState, opts) => {
        const defaultView: ViewPreset =
          opts?.view ??
          (systemState === 'ring'
            ? 'ring'
            : systemState === 'field'
              ? 'oblique'
              : 'equator');
        const patch: Partial<ReturnType<typeof useAquariusStore.getState>> = {
          systemState,
          mode: systemState === 'cad' ? 'cad' : 'aquarius',
          view: defaultView,
          cinemaLoop: false,
          introPhase: 'done',
          playing: false,
        };
        if (opts?.explode !== undefined) {
          patch.explode = opts.explode;
          springRef.current.snap(opts.explode);
        }
        if (opts?.sectionEnabled !== undefined) {
          patch.sectionEnabled = opts.sectionEnabled;
        }
        if (opts?.timeSec !== undefined) {
          patch.timeSec = opts.timeSec;
        }
        fieldWeightRef.current = systemState === 'field' ? 1.0 : 0.0;
        useAquariusStore.setState(patch);
        if (systemState !== 'cad') {
          snapViewRef.current?.(defaultView, systemState);
        }
      };
      bridge.snapCamera = (pos, target) => {
        snapPoseRef.current?.(pos, target);
      };
      bridge.getAq8rEngineInfo = () => ({
        mode: !isAq8rNeeded
          ? 'inactive'
          : aq8rGpuKernel && !aq8rGpuKernel.isDeviceLost()
            ? 'webgpu-kernel'
            : 'webgl2-worker',
        kernelActive: Boolean(isAq8rNeeded && aq8rGpuKernel && !aq8rGpuKernel.isDeviceLost()),
        junctionsOnGpu: aq8rGpuKernel && !aq8rGpuKernel.isDeviceLost() ? aq8rGpuKernel.net.totalJunctions : 0,
        zeroCpuRenderCopy: Boolean(aq8rGpuKernel && !aq8rGpuKernel.isDeviceLost()),
        renderedJunctions: aq8rMachineRef.current?.totalJunctions ?? 0,
        particleCount: aq8rMachineRef.current?.totalParticles ?? 0,
      });
      bridge.getParticlesChannelInfo = () => {
        const sys = channelParticlesRef.current;
        const st = useAquariusStore.getState();
        return {
          active: Boolean(sys && st.systemState === 'particles'),
          source: st.particlesProgramActive ? 'program' : 'bench',
          totalParticles: sys?.totalParticles ?? 0,
          byteSlots: sys?.byteSlots ?? 0,
          particlesPerByte: sys?.particlesPerByte ?? 0,
          parity: sys ? sys.getLiveParity() : null,
        };
      };
      bridge.getComputeFramingMetrics = () => {
        if (!(camera instanceof THREE.PerspectiveCamera)) return null;
        const st = useAquariusStore.getState();
        const vw = typeof window !== 'undefined' ? window.innerWidth : 1280;
        const vh = typeof window !== 'undefined' ? window.innerHeight : 768;
        const freeRect = measureComputeFreeRect(vw, vh, st.computeSubMode);
        const pts = getComputeBoundingPoints(st.computeSubMode, st.explode);
        return measureProjectedFraming(camera, pts, freeRect);
      };
      bridge.benchmarkGpuCycles = async (cycles = 256) => {
        const tempKernel = aq8rGpuKernel ? null : Aq8rGpuKernel.create(renderer);
        const target = aq8rGpuKernel ?? tempKernel;
        if (!target) return { backend: 'webgl2-worker', skipped: true };
        try {
          return await target.benchmarkThroughput(cycles);
        } finally {
          tempKernel?.dispose();
        }
      };
      bridge.runGpuDifferentialGate = async (programCount = 1000, cyclesPerProgram = 24) => {
        const tempKernel = aq8rGpuKernel ? null : Aq8rGpuKernel.create(renderer);
        const target = aq8rGpuKernel ?? tempKernel;
        if (!target) return { backend: 'webgl2-worker', skipped: true };
        try {
          return await target.runDifferentialGate(programCount, cyclesPerProgram);
        } finally {
          tempKernel?.dispose();
        }
      };
      bridge.verifyComputeParticleParity = async () => {
        const machine3d = aq8rMachineRef.current;
        if (!aq8rGpuKernel || !machine3d) {
          return { backend: 'webgl2-worker', skipped: true, passed: true };
        }
        const prevPlaying = useAquariusStore.getState().playing;
        useAquariusStore.setState({ playing: false });
        aq8rBridge.clearBurst();
        try {
          const drainDeadline = performance.now() + 2000;
          while (aq8rGpuKernel.isDispatchInFlight() && performance.now() < drainDeadline) {
            await new Promise((r) => setTimeout(r, 4));
          }
          aq8rGpuKernel.reset(MONITOR_ROM_WORDS);
          const cpuRef = new Aq8rJunctionMachine(MONITOR_ROM_WORDS);
          let cpuTx = '';
          cpuRef.bus.onTxByte = (b) => {
            cpuTx += String.fromCharCode(b);
          };
          let gpuTx = '';

          const asmUser = assembleAq8r(
            "ldi r0, 'O'\nst r0, [0xF0]\nldi r0, 'K'\nst r0, [0xF0]\nldi r0, 10\nst r0, [0xF0]\nret",
            0x800
          );
          const hexLine = Array.from(asmUser.words, (w) =>
            w.toString(16).toUpperCase().padStart(4, '0')
          ).join(' ');

          const stages: { label: string; cmd: string | null; steps: number[] }[] = [
            { label: 'boot', cmd: null, steps: [600] },
            { label: 'poke', cmd: 'poke 0x10 42\n', steps: [600, 1400] },
            { label: 'peek', cmd: 'peek 0x10\n', steps: [600, 1400] },
            { label: 'fib10', cmd: 'fib 10\n', steps: [400, 1000, 1800] },
            { label: 'run', cmd: `run ${hexLine}\n`, steps: [800, 2200] },
          ];

          const samples: unknown[] = [];
          let totalMismatches = 0;
          let totalColorMismatches = 0;
          let maxPressureError = 0;
          let maxSpeedError = 0;
          let maxDensityError = 0;
          let maxColorRgbError = 0;
          let cpuDisagreements = 0;

          for (const stg of stages) {
            if (stg.cmd) {
              aq8rGpuKernel.enqueueRxText(stg.cmd);
              for (let i = 0; i < stg.cmd.length; i++) {
                cpuRef.bus.rxQueue.push(stg.cmd.charCodeAt(i) & 0xff);
              }
            }
            for (const stepCount of stg.steps) {
              for (let c = 0; c < stepCount; c++) cpuRef.stepCycle();
              const rb = await aq8rGpuKernel.stepExactAndReadback(stepCount);
              gpuTx += rb.txChunk;
              const audit = await machine3d.runParticleParityAudit(renderer, rb);
              const cpuSnap = cpuRef.snapshot();

              const cpuMatch =
                rb.telemetry.cycles === cpuSnap.cycles &&
                rb.telemetry.pc === cpuSnap.pc &&
                rb.telemetry.regs[0] === cpuSnap.regs[0] &&
                rb.telemetry.regs[1] === cpuSnap.regs[1] &&
                rb.telemetry.regs[2] === cpuSnap.regs[2] &&
                rb.telemetry.regs[3] === cpuSnap.regs[3] &&
                gpuTx === cpuTx;
              if (!cpuMatch) cpuDisagreements++;

              totalMismatches += audit.mismatches;
              totalColorMismatches += audit.colorMismatches;
              maxPressureError = Math.max(maxPressureError, audit.maxPressureError);
              maxSpeedError = Math.max(maxSpeedError, audit.maxSpeedError);
              maxDensityError = Math.max(maxDensityError, audit.maxDensityError);
              maxColorRgbError = Math.max(maxColorRgbError, audit.maxColorRgbError);
              samples.push({
                stage: stg.label,
                cycle: audit.cycle,
                pc: rb.telemetry.pc,
                romFetchAddr: audit.romFetchAddr,
                ramAccessAddr: audit.ramAccessAddr,
                sampledJunctions: audit.sampledJunctions,
                mismatches: audit.mismatches,
                colorMismatches: audit.colorMismatches,
                cpuMatch,
              });
            }
          }

          return {
            backend: 'webgpu',
            sampledCycles: samples.length,
            renderedJunctionsPerCycle: machine3d.totalJunctions,
            totalMismatches,
            totalColorMismatches,
            cpuDisagreements,
            maxPressureError,
            maxSpeedError,
            maxDensityError,
            maxColorRgbError,
            transcriptMatch: gpuTx === cpuTx,
            fibPresent: gpuTx.includes('0 1 1 2 3 5 8 13 21 34'),
            peekPresent: gpuTx.includes('0x2A (42)'),
            runPresent: gpuTx.includes('OK'),
            samples,
            passed:
              totalMismatches === 0 &&
              totalColorMismatches === 0 &&
              cpuDisagreements === 0 &&
              gpuTx === cpuTx &&
              gpuTx.includes('0 1 1 2 3 5 8 13 21 34') &&
              gpuTx.includes('0x2A (42)') &&
              gpuTx.includes('OK'),
          };
        } finally {
          aq8rBridge.reset();
          useAquariusStore.setState({ playing: prevPlaying });
        }
      };
      bridge.verifyParticlesChannelParity = async () => {
        const prevPlaying = useAquariusStore.getState().playing;
        useAquariusStore.setState({ playing: false });
        aq8rBridge.clearBurst();

        const tempSys = channelParticlesRef.current
          ? null
          : new ChannelParticlesSystem(renderer, useAquariusStore.getState().tier, sectionUniforms);
        const sys = channelParticlesRef.current ?? tempSys!;
        const tempKernel = aq8rGpuKernel ? null : Aq8rGpuKernel.create(renderer);
        const gpuTarget = aq8rGpuKernel ?? tempKernel;

        try {
          if (gpuTarget) {
            const drainDeadline = performance.now() + 2000;
            while (gpuTarget.isDispatchInFlight() && performance.now() < drainDeadline) {
              await new Promise((r) => setTimeout(r, 4));
            }
          }

          // 1. Audit bench pattern across all N particles
          const benchAudit = await sys.runFullParityAudit(buildBenchPatternBytes(), 17.5, 'bench');

          // 2. Audit live AQ-8R program stages (boot, poke, peek, fib 10, run OK)
          const cpuRef = new Aq8rJunctionMachine(MONITOR_ROM_WORDS);
          let cpuTx = '';
          cpuRef.bus.onTxByte = (b) => {
            cpuTx += String.fromCharCode(b);
          };
          let gpuTx = '';
          if (gpuTarget) {
            gpuTarget.reset(MONITOR_ROM_WORDS);
          }

          const asmUser = assembleAq8r(
            "ldi r0, 'O'\nst r0, [0xF0]\nldi r0, 'K'\nst r0, [0xF0]\nldi r0, 10\nst r0, [0xF0]\nret",
            0x800
          );
          const hexLine = Array.from(asmUser.words, (w) =>
            w.toString(16).toUpperCase().padStart(4, '0')
          ).join(' ');

          const stages: { label: string; cmd: string | null; steps: number[] }[] = [
            { label: 'boot', cmd: null, steps: [600] },
            { label: 'poke', cmd: 'poke 0x10 42\n', steps: [600, 1400] },
            { label: 'peek', cmd: 'peek 0x10\n', steps: [600, 1400] },
            { label: 'fib10', cmd: 'fib 10\n', steps: [400, 1000, 1800] },
            { label: 'run', cmd: `run ${hexLine}\n`, steps: [800, 2200] },
          ];

          const programSamples: unknown[] = [];
          let totalMismatches = benchAudit.totalMismatches;
          let totalRamMismatches = benchAudit.ramMismatches;
          let totalRegMismatches = benchAudit.regMismatches;
          let totalColorMismatches = benchAudit.colorMismatches;
          let maxColorRgbError = benchAudit.maxColorRgbError;
          let cpuDisagreements = 0;
          let minPsiMargin = benchAudit.margins.psiMarginRatio;
          let minLamMargin = benchAudit.margins.lamMarginRatio;
          let minShellMargin = benchAudit.margins.shellMarginRatio;
          let min3dMargin = benchAudit.margins.dist3dMarginRatio;

          let sampleIdx = 0;
          for (const stg of stages) {
            if (stg.cmd) {
              gpuTarget?.enqueueRxText(stg.cmd);
              for (let i = 0; i < stg.cmd.length; i++) {
                cpuRef.bus.rxQueue.push(stg.cmd.charCodeAt(i) & 0xff);
              }
            }
            for (const stepCount of stg.steps) {
              for (let c = 0; c < stepCount; c++) cpuRef.stepCycle();
              const cpuSnap = cpuRef.snapshot();

              let stateBytes: Uint8Array;
              let cpuMatch = true;

              if (gpuTarget) {
                const rb = await gpuTarget.stepExactAndReadback(stepCount);
                gpuTx += rb.txChunk;
                let ramEq = true;
                for (let r = 0; r < 240; r++) {
                  if (rb.telemetry.ramBytes[r] !== cpuSnap.ram[r]) {
                    ramEq = false;
                    break;
                  }
                }
                cpuMatch =
                  ramEq &&
                  rb.telemetry.cycles === cpuSnap.cycles &&
                  rb.telemetry.pc === cpuSnap.pc &&
                  rb.telemetry.regs[0] === cpuSnap.regs[0] &&
                  rb.telemetry.regs[1] === cpuSnap.regs[1] &&
                  rb.telemetry.regs[2] === cpuSnap.regs[2] &&
                  rb.telemetry.regs[3] === cpuSnap.regs[3] &&
                  rb.telemetry.z === cpuSnap.z &&
                  rb.telemetry.c === cpuSnap.c &&
                  rb.telemetry.halt === cpuSnap.halt &&
                  gpuTx === cpuTx;
                if (!cpuMatch) cpuDisagreements++;
                stateBytes = packAq8rStateBytes(
                  rb.telemetry.ramBytes,
                  rb.telemetry.regs,
                  rb.telemetry.pc,
                  rb.telemetry.z,
                  rb.telemetry.c,
                  rb.telemetry.halt
                );
              } else {
                gpuTx = cpuTx;
                stateBytes = packAq8rStateBytes(
                  cpuSnap.ram,
                  cpuSnap.regs,
                  cpuSnap.pc,
                  cpuSnap.z,
                  cpuSnap.c,
                  cpuSnap.halt
                );
              }

              const tSample = (1.5 + sampleIdx * 2.75) % 30.0;
              sampleIdx++;
              const audit = await sys.runFullParityAudit(stateBytes, tSample, 'program');
              totalMismatches += audit.totalMismatches;
              totalRamMismatches += audit.ramMismatches;
              totalRegMismatches += audit.regMismatches;
              totalColorMismatches += audit.colorMismatches;
              maxColorRgbError = Math.max(maxColorRgbError, audit.maxColorRgbError);
              minPsiMargin = Math.min(minPsiMargin, audit.margins.psiMarginRatio);
              minLamMargin = Math.min(minLamMargin, audit.margins.lamMarginRatio);
              minShellMargin = Math.min(minShellMargin, audit.margins.shellMarginRatio);
              min3dMargin = Math.min(min3dMargin, audit.margins.dist3dMarginRatio);

              programSamples.push({
                stage: stg.label,
                cycle: cpuSnap.cycles,
                tSec: tSample,
                pc: cpuSnap.pc,
                totalParticles: audit.totalParticles,
                mismatches: audit.totalMismatches,
                ramMismatches: audit.ramMismatches,
                regMismatches: audit.regMismatches,
                colorMismatches: audit.colorMismatches,
                cpuMatch,
              });
            }
          }

          return {
            backend: sys.isWebGPU ? 'webgpu' : 'webgl2-cpu',
            totalParticles: sys.totalParticles,
            byteSlots: sys.byteSlots,
            particlesPerByte: sys.particlesPerByte,
            sampledCycles: programSamples.length,
            benchAudit: {
              totalParticles: benchAudit.totalParticles,
              totalMismatches: benchAudit.totalMismatches,
              colorMismatches: benchAudit.colorMismatches,
              passed: benchAudit.passed,
            },
            totalMismatches,
            totalRamMismatches,
            totalRegMismatches,
            totalColorMismatches,
            maxColorRgbError,
            cpuDisagreements,
            transcriptMatch: gpuTx === cpuTx,
            fibPresent: gpuTx.includes('0 1 1 2 3 5 8 13 21 34'),
            peekPresent: gpuTx.includes('0x2A (42)'),
            runPresent: gpuTx.includes('OK'),
            worstMargins: {
              psiMarginRatio: minPsiMargin,
              lamMarginRatio: minLamMargin,
              shellMarginRatio: minShellMargin,
              dist3dMarginRatio: min3dMargin,
            },
            samples: programSamples,
            passed:
              benchAudit.passed &&
              totalMismatches === 0 &&
              totalColorMismatches === 0 &&
              cpuDisagreements === 0 &&
              gpuTx === cpuTx &&
              gpuTx.includes('0 1 1 2 3 5 8 13 21 34') &&
              gpuTx.includes('0x2A (42)') &&
              gpuTx.includes('OK'),
          };
        } finally {
          tempKernel?.dispose();
          tempSys?.dispose();
          if (aq8rGpuKernel) aq8rBridge.reset();
          useAquariusStore.setState({ playing: prevPlaying });
        }
      };
      bridge.verifyGpuReadback = async () => {
        const [particles, coupling, computeFib] = await Promise.all([
          flowSystem.runGpuParityReadback(renderer, 17.5),
          ringCoupling.runGpuParityReadback(renderer, 17.5),
          computeGpu.runParityAudit(renderer, 24),
        ]);
        return {
          ...particles,
          ringCoupling: coupling,
          computeFibonacci: computeFib,
          passed: particles.passed && coupling.passed && computeFib.passed,
        };
      };
    }
  }, [flowSystem, ringCoupling, computeGpu, aq8rGpuKernel, isComputeOpen, isAq8rNeeded, sectionUniforms, renderer, camera]);

  // Main per-frame update + PostFX render (priority 1 takes over rendering from R3F default)
  useFrame((state, delta) => {
    const st = useAquariusStore.getState();

    // Pause GPU/simulation work cleanly when tab is hidden, canvas is off-screen, or watchdog paused
    if (
      (typeof document !== 'undefined' && document.hidden) ||
      !st.canvasVisible ||
      st.watchdogPaused
    ) {
      monitorRef.current.markHiddenOrPaused();
      return;
    }

    // 1. Advance 30s exact loop time & adaptive quality monitor + >100 ms watchdog
    st.advanceTime(delta);
    monitorRef.current.step(
      delta,
      st.tier,
      st.tierLocked,
      (next) => st.setTier(next, false),
      (fps) => st.setFps(fps),
      (nextScale) => {
        st.setDprScale(nextScale);
        const nativeDpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
        const baseDpr = Math.min(nativeDpr, TIER_CONFIGS[useAquariusStore.getState().tier].dprMax);
        setDpr(Math.max(0.75, Math.round(baseDpr * nextScale * 100) / 100));
      },
      {
        maxAutoTier: st.maxAutoTier,
        onWatchdogPause: (reason) => {
          st.pauseByWatchdog(reason);
          aq8rBridge.setPaused(true);
        },
      }
    );

    // If the watchdog just paused on this frame, stop before dispatching any GPU render work
    if (useAquariusStore.getState().watchdogPaused) return;

    // 2. Step critically-damped explode spring
    const e = springRef.current.step(st.explode, delta);
    const inCompute = st.systemState === 'compute';
    const inParticles = st.systemState === 'particles';
    if (ringWorldGroupRef.current) {
      // Keep Theorems A1-A5 flow particles strictly isolated from Compute view (zero mixing!)
      ringWorldGroupRef.current.visible = !inCompute;
    }
    if (floorMeshRef.current) {
      // Pure obsidian ground in Compute view; avoids redundant planar-reflection pass on high tier
      floorMeshRef.current.visible = !inCompute;
    }
    flowSystem.group.visible = !inParticles;
    ringCoupling.group.visible = !inParticles;

    const nowTime = useAquariusStore.getState().timeSec;

    if (!inCompute) {
      const vExp = computeVesselExplode(e);
      uTorusOpacity.value = vExp.torusOpacity;
      uCoreBoost.value = vExp.coreBoost;

      // 3. Update all 12 vessels (Theorem A9 harmonic breathing q_j(t) + explode) & record ring deltas + floor pools
      const deltas = vesselDeltasRef.current;
      const centersYUp = vesselCentersYUpRef.current;
      const qModes = vesselQModesRef.current;
      for (let i = 0; i < N_VESSELS; i++) {
        const tr = computeRingVesselTransform(i, e, st.view);
        deltas[i * 4 + 0] = tr.delta[0];
        deltas[i * 4 + 1] = tr.delta[1];
        deltas[i * 4 + 2] = tr.delta[2];

        const qj = inParticles ? 0.0 : evalRingModeQ(ringOrdinal(i), nowTime);
        const breathScale = 1.0 + qj * VESSEL_BREATH_SCALE;

        // Store world Y-up center (x, z, -y) & q_j(t) for analytic obsidian floor reflection pools
        centersYUp[i * 3 + 0] = tr.center[0];
        centersYUp[i * 3 + 1] = tr.center[2];
        centersYUp[i * 3 + 2] = -tr.center[1];
        qModes[i] = qj;

        const grp = vesselGroupRefs.current[i];
        if (grp) {
          grp.position.set(tr.center[0], tr.center[1], tr.center[2]);
          grp.scale.setScalar(breathScale);
        }

        const isFocused = i === st.focusedVessel;
        const localGlassScale = isFocused ? vExp.glassScale : 1 + (vExp.glassScale - 1) * 0.4;
        const localZ = isFocused ? vExp.upperGlassZ : vExp.upperGlassZ * 0.45;

        const uMesh = upperGlassRefs.current[i];
        if (uMesh) {
          uMesh.position.z = localZ;
          uMesh.scale.setScalar(localGlassScale);
        }
        const lMesh = lowerGlassRefs.current[i];
        if (lMesh) {
          lMesh.position.z = -localZ;
          lMesh.scale.setScalar(localGlassScale);
        }

        const row = toriRefs.current[i];
        if (row) {
          for (let tIdx = 0; tIdx < 3; tIdx++) {
            const tm = row[tIdx];
            if (tm) {
              tm.position.z = isFocused ? vExp.torusZ[tIdx] : vExp.torusZ[tIdx] * 0.45;
              tm.scale.setScalar(isFocused ? vExp.torusScale[tIdx] : 1.0);
              tm.visible = e > 0.015 || i === AQUARIUS_INDEX;
            }
          }
        }
      }

      // Update obsidian floor analytic reflection pools (suppressed in straight-down Pole view)
      const floorPresence =
        st.view === 'pole' && (st.systemState === 'vessel' || st.systemState === 'field')
          ? 0.0
          : st.systemState === 'program'
            ? 0.45
            : 1.0;
      mats.floor.updateVessels(centersYUp, qModes, floorPresence);

      // 4. Update meridional section clipping plane centered on focused vessel
      sectionUniforms.uSectionEnabled.value = st.sectionEnabled ? 1.0 : 0.0;
      const fTr = computeRingVesselTransform(st.focusedVessel, e, st.view);
      sectionUniforms.uSectionOrigin.value.set(fTr.center[0], fTr.center[2], -fTr.center[1]);
      _camToFocusScratch.set(
        camera.position.x - fTr.center[0],
        camera.position.z - -fTr.center[1]
      );
      if (_camToFocusScratch.lengthSq() > 1e-6) {
        _camToFocusScratch.normalize();
        sectionUniforms.uSectionNormal.value.set(_camToFocusScratch.x, 0, _camToFocusScratch.y);
      }

      // 5. Update GPU trail shader uniforms (zero per-frame heap allocations!)
      const aqWorldX = R_RING;
      const vxW = camera.position.x - aqWorldX;
      const vzW = camera.position.z;
      const vLen = Math.hypot(vxW, vzW) || 1;

      const slabWeight =
        st.view === 'equator'
          ? 0.92
          : st.view === 'ring'
            ? 0.72
            : st.view === 'oblique'
              ? 0.42
              : 0.0;
      const poleMode = st.view === 'pole' ? 1.0 : 0.0;
      const focusAttenWeight =
        (st.systemState === 'vessel' || st.systemState === 'field') &&
        (st.view === 'equator' || st.view === 'oblique')
          ? 1.0
          : 0.0;

      const fp = flowParamsRef.current;
      fp.timeSec = nowTime;
      fp.slabWeight = slabWeight;
      fp.viewDirLocalXY[0] = vxW / vLen;
      fp.viewDirLocalXY[1] = -vzW / vLen;
      fp.cameraLocalPos[0] = camera.position.x;
      fp.cameraLocalPos[1] = -camera.position.z;
      fp.cameraLocalPos[2] = camera.position.y;
      fp.vesselDeltas = deltas;
      fp.explode = e;
      fp.poleMode = poleMode;
      fp.focusVesselLocal[0] = fTr.center[0];
      fp.focusVesselLocal[1] = fTr.center[1];
      fp.focusVesselLocal[2] = fTr.center[2];
      fp.focusAttenWeight = focusAttenWeight;

      if (inParticles) {
        // Step live AQ-8R program (if active) within strict tier & 8 ms GPU budget, then update frequency-channel particles!
        if (st.particlesProgramActive) {
          if (aq8rGpuKernel && !aq8rGpuKernel.isDeviceLost()) {
            const burst = aq8rBridge.isBurstActive();
            if ((st.playing || burst) && !aq8rGpuKernel.isDispatchInFlight()) {
              const cfg = TIER_CONFIGS[st.tier];
              let cyclesThisFrame = burst ? cfg.aq8rBurstCyclesPerFrame : cfg.aq8rCyclesPerFrame;
              const lastMs = aq8rGpuKernel.getLastDispatchMs();
              if (lastMs > 8) {
                cyclesThisFrame = Math.max(1, Math.floor(cyclesThisFrame * (8 / lastMs)));
              }
              const maxByCap = Math.max(
                1,
                Math.floor(cfg.aq8rMaxJunctionEvalsPerFrame / aq8rGpuKernel.net.totalJunctions)
              );
              cyclesThisFrame = Math.min(cyclesThisFrame, maxByCap);
              aq8rGpuKernel.stepInteractive(cyclesThisFrame);
            }
          } else {
            aq8rBridge.ensureStarted();
            aq8rBridge.setPaused(!st.playing && !aq8rBridge.isBurstActive());
          }
        }
        channelParticlesRef.current?.update({
          timeSec: nowTime,
          cameraLocalPos: fp.cameraLocalPos,
          vesselDeltas: deltas,
          explode: e,
          source: st.particlesProgramActive ? 'program' : 'bench',
          gpuKernel: aq8rGpuKernel,
          telemetry: aq8rBridge.getTelemetry(),
        });
      } else {
        flowSystem.update(fp);
        ringCoupling.update(nowTime, e, deltas);
      }

      // State 2 (Theorems A6–A8): smooth cross-fade of axial magnetic field, thermal gradient & Lorentz torsion
      const targetFieldW = st.systemState === 'field' ? 1.0 : 0.0;
      fieldWeightRef.current += (targetFieldW - fieldWeightRef.current) * (1 - Math.exp(-8.0 * Math.min(delta, 0.05)));
      fieldHeat.update(nowTime, fieldWeightRef.current, fTr.center);
    } else {
      // Pure obsidian floor in Compute view (zero background vessel reflection pools)
      mats.floor.updateVessels(vesselCentersYUpRef.current, vesselQModesRef.current, 0.0);
    }

    // 6. Render via TSL PostProcessing
    const fx = postFxRef.current;
    if (fx) {
      fx.uTime.value = state.clock.elapsedTime;
      fx.uFocusDistance.value = focusDistRef.current;
      // Delicate cinema DOF in Equator / Oblique vessel views (off in Ring, Junction & Program so every node stays razor-sharp)
      const isVesselFocus = st.systemState === 'vessel' || st.systemState === 'field';
      fx.uBokehScale.value =
        isVesselFocus && st.view === 'equator'
          ? 0.18
          : isVesselFocus && st.view === 'oblique'
            ? 0.12
            : 0.0;
      fx.render();
    } else {
      renderer.render(scene, camera);
    }
  }, 1);

  return (
    <>
      <CameraRig
        onFocusDistance={(d) => {
          focusDistRef.current = d;
        }}
        snapRef={snapViewRef}
        snapPoseRef={snapPoseRef}
      />

      {/* Restrained internal warm glow inside hero Aquarius; glass highlights are driven purely by single-lobe TSL studio rig */}
      <pointLight position={[R_RING, 0, 0]} intensity={0.6} distance={6} decay={2} color="#ff8c2e" />

      {/* Dark satin obsidian floor at y = Z_GROUND (-1.30) */}
      <mesh
        ref={floorMeshRef}
        position={[0, Z_GROUND, 0]}
        rotation={[-Math.PI / 2, 0, 0]}
        material={mats.floor.material}
      >
        <circleGeometry args={[68, 96]} />
      </mesh>
      {mats.floor.reflectorTarget && (
        <primitive object={mats.floor.reflectorTarget} position={[0, Z_GROUND + 0.001, 0]} />
      )}

      {/* States 4 (Junction), 5 (Program U_2) & 6 (Compute: 180,737-j WebGPU AQ-8R + Fibonacci + U_3)
          Mounted lazily ONLY when their view is open so initial load stays light. */}
      {isJunctionOpen && <JunctionState section={sectionUniforms} />}
      {isProgramOpen && <ProgramState />}
      {isComputeOpen && !deviceLost && (
        <ComputeState gpuKernel={aq8rGpuKernel} tier={tier} aq8rMachineRef={aq8rMachineRef} />
      )}

      {/* Canonical Aquarius Z-up mathematical space rotated -90 deg around X -> Three.js Y-up */}
      <group ref={ringWorldGroupRef} rotation={[-Math.PI / 2, 0, 0]}>
        {/* Exact GPU TSL coherent trails (flow + reciprocal twins across all 12 vessels) */}
        <primitive object={flowSystem.group} />
        {/* Particles view: live frequency-channel particles decoded from 3D position every frame */}
        {channelParticles && <primitive object={channelParticles.group} />}
        {/* Theorem A9 GPU equatorial clear-glass coupling channels + signed luminous exchange flow */}
        <primitive object={ringCoupling.group} />
        {/* State 2 (Theorems A6–A8) GPU axial B-field, crossed thermal gradient & mirror-odd Lorentz torsion */}
        <primitive object={fieldHeat.group} />

        {/* Twelve active blown-glass vessels on Z/12Z (all equal full brightness & flow) */}
        {VESSEL_INDICES.map((idx) => {
          const phi = vesselAngle(idx);
          const cx = R_RING * Math.cos(phi);
          const cy = R_RING * Math.sin(phi);
          return (
            <group
              key={idx}
              ref={(el) => {
                vesselGroupRefs.current[idx] = el;
              }}
              position={[cx, cy, 0]}
              rotation={[0, 0, phi]}
              onDoubleClick={(ev) => {
                ev.stopPropagation();
                focusVessel(idx);
              }}
            >
              {/* Core ring r* = R/sqrt(2): razor-thin white-hot filament + tight warm amber halo */}
              <mesh
                geometry={geos.coreRing}
                material={mats.core}
                renderOrder={3}
              />
              <mesh
                geometry={geos.haloRing}
                material={mats.halo}
                renderOrder={3}
              />

              {/* Three nested exact stream tori (emerge cleanly on explode) */}
              {STREAM_TORUS_INDICES.map((_, tIdx) => (
                <mesh
                  key={tIdx}
                  ref={(el) => {
                    toriRefs.current[idx][tIdx] = el;
                  }}
                  geometry={geos.streamTori[tIdx]}
                  material={mats.streamTori[tIdx]}
                  renderOrder={1}
                />
              ))}

              {/* Upper & lower optical glass hemispheres (part cleanly across z = 0 on explode) */}
              <group
                ref={(el) => {
                  upperGlassRefs.current[idx] = el as unknown as THREE.Mesh | null;
                }}
              >
                <mesh
                  geometry={geos.upperGlass}
                  material={mats.glass}
                  renderOrder={4}
                />
                {mats.coat && (
                  <mesh
                    geometry={geos.upperGlass}
                    material={mats.coat}
                    renderOrder={5}
                  />
                )}
              </group>
              <group
                ref={(el) => {
                  lowerGlassRefs.current[idx] = el as unknown as THREE.Mesh | null;
                }}
              >
                <mesh
                  geometry={geos.lowerGlass}
                  material={mats.glass}
                  renderOrder={4}
                />
                {mats.coat && (
                  <mesh
                    geometry={geos.lowerGlass}
                    material={mats.coat}
                    renderOrder={5}
                  />
                )}
              </group>
            </group>
          );
        })}
      </group>
    </>
  );
}
